"""Log-Dense Attention LM — O(log L) per token.

Each position attends to:
  1. Local window of W tokens (fine-grained context)
  2. Log-spaced past tokens at offsets 1, 2, 4, 8, ... (coarse long-range)

Total attention per position: W + log₂(L) = O(log L).
Standard softmax attention over this sparse set.
"""

from __future__ import annotations

import argparse
import math
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from shakespeare import make_loader as shk_loader_fn, evaluate as shk_evaluate


def build_log_mask(L: int, window: int, base: int = 2) -> mx.array:
    """Build causal log-sparse attention mask (L, L)."""
    mask = mx.full((L, L), -float("inf"))
    for i in range(L):
        start = max(0, i - window + 1)
        for j in range(start, i + 1):
            mask[i, j] = 0.0
        offset = 1
        while offset <= i:
            j = i - offset
            if j < start:
                mask[i, j] = 0.0
            offset *= base
    return mask


class LogDenseAttention(nn.Module):
    """Multi-head softmax attention with log-sparse causal mask."""

    def __init__(self, dim: int, n_heads: int = 4, window: int = 64, base: int = 2):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.window = window
        self.base = base

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self._mask: mx.array | None = None

    def mask(self, L: int) -> mx.array:
        if self._mask is None or self._mask.shape[0] < L:
            self._mask = build_log_mask(L, self.window, self.base)
        return self._mask[:L, :L]

    def __call__(self, x):
        B, L, D = x.shape
        H = self.n_heads
        Dh = self.head_dim

        q = self.q_proj(x).reshape(B, L, H, Dh).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, H, Dh).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, H, Dh).transpose(0, 2, 1, 3)

        scores = q @ k.transpose(0, 1, 3, 2) * self.scale
        scores = scores + self.mask(L)[None, None, :, :]
        attn = mx.softmax(scores, axis=-1)
        out = (attn @ v).transpose(0, 2, 1, 3).reshape(B, L, D)
        return self.out_proj(out)


class LogDenseBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int = 4, mlp_ratio: int = 4,
                 window: int = 64, base: int = 2):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = LogDenseAttention(dim, n_heads, window, base)
        self.ln2 = nn.LayerNorm(dim)
        ffn_dim = mlp_ratio * dim
        self.gate = nn.Linear(dim, ffn_dim, bias=False)
        self.up = nn.Linear(dim, ffn_dim, bias=False)
        self.down = nn.Linear(ffn_dim, dim, bias=False)

    def __call__(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.down(nn.silu(self.gate(x)) * self.up(x))
        return x


class LogDenseLM(nn.Module):
    def __init__(self, vocab_size, seq_len=512, dim=64, n_layers=4,
                 n_heads=4, mlp_ratio=4, window=64, base=2):
        super().__init__()
        self.dim = dim
        self.seq_len = seq_len
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.pos_embed = nn.Embedding(seq_len, dim)
        self.blocks = [
            LogDenseBlock(dim, n_heads, mlp_ratio, window, base)
            for _ in range(n_layers)
        ]
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)

    def __call__(self, tokens):
        B, L = tokens.shape
        x = self.token_embedding(tokens) * math.sqrt(self.dim)
        pos = mx.arange(L)[None, :]
        x = x + self.pos_embed(pos)
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))


def train(args):
    mx.random.seed(args.seed)
    loader = shk_loader_fn("train", batch_size=1, seq_len=64, seed=args.seed)
    vocab_size = loader.vocab_size

    model = LogDenseLM(vocab_size=vocab_size, seq_len=args.seq_len,
                       dim=args.dim, n_layers=args.layers,
                       n_heads=args.n_heads, mlp_ratio=args.mlp_ratio,
                       window=args.window, base=args.base)
    params = sum(v.size for _, v in tree_flatten(model.parameters()))
    total_attn = args.layers * args.n_heads * args.seq_len * (args.window + int(math.log(args.seq_len, args.base)) + 1)
    full_attn = args.layers * args.n_heads * args.seq_len ** 2
    print(f"logdense LM dim={args.dim} L={args.layers} H={args.n_heads} "
          f"vocab={vocab_size} params={params} window={args.window} base={args.base} "
          f"attn_density={total_attn/full_attn*100:.1f}%")

    opt = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)
    train_loader = shk_loader_fn("train", batch_size=args.batch_size,
                                 seq_len=args.seq_len, seed=args.seed)

    warmup = 200
    total_steps = int(args.time_budget * 2000 / 300)

    def lr_sched(s):
        if s < warmup:
            return args.lr * (s / warmup)
        p = (s - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.1 + (args.lr - args.lr * 0.1) * 0.5 * (1 + math.cos(math.pi * min(1, p)))

    start = time.time()
    step = 0

    while step == 0 or time.time() - start < args.time_budget:
        tokens, _, epoch = next(train_loader)

        def loss_fn(m):
            logits = m(tokens)
            return nn.losses.cross_entropy(logits[:, :-1], tokens[:, 1:], reduction="mean")

        loss, grads = nn.value_and_grad(model, loss_fn)(model)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)
        step += 1
        opt.learning_rate = lr_sched(step)

        if step % args.log_interval == 0:
            print(f"step={step} epoch={epoch} train_loss={float(loss.item()):.4f} "
                  f"elapsed={time.time() - start:.1f}s")

    val_bpc = shk_evaluate(model, args.batch_size, args.seq_len, "val")["bpc"]
    print(f"final: steps={step} elapsed={time.time() - start:.1f}s val_bpc={val_bpc:.3f} "
          f"attended_per_token={args.window + int(math.log(args.seq_len, args.base)) + 1}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--window", type=int, default=64)
    p.add_argument("--base", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--time-budget", type=float, default=300.0)
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--weight-decay", type=float, default=0.0)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
