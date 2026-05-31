"""Adaptive Computation Time character LM.

Each token learns when to "halt" (stop processing) through a gated residual.
Easy/common tokens use fewer layers, rare/surprising tokens use more.
Ponder cost discourages unnecessary computation.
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


class ACTAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, max_seq_len: int = 512) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        freqs = 1.0 / (10000 ** (mx.arange(0, self.head_dim, 2, dtype=mx.float32) / self.head_dim))
        self._freqs = mx.outer(mx.arange(max_seq_len, dtype=mx.float32), freqs)

    def _rope(self, x):
        B, H, L, D = x.shape
        p = x.reshape(B, H, L, -1, 2)
        c = mx.cos(self._freqs[:L]).reshape(1, 1, L, -1, 1)
        s = mx.sin(self._freqs[:L]).reshape(1, 1, L, -1, 1)
        return mx.stack([p[..., 0]*c[..., 0]-p[..., 1]*s[..., 0],
                         p[..., 0]*s[..., 0]+p[..., 1]*c[..., 0]], -1).reshape(B, H, L, D)

    def __call__(self, x):
        B, L, D = x.shape
        q, k, v = mx.split(self.qkv(x), 3, -1)
        q = q.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        q = self.q_norm(q); k = self.k_norm(k)
        q = self._rope(q); k = self._rope(k)
        s = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(self.head_dim)
        s = mx.where(mx.triu(mx.ones((L, L), dtype=mx.bool_), k=1), -1e9, s)
        w = mx.softmax(s, -1)
        return self.proj((w @ v).transpose(0, 2, 1, 3).reshape(B, L, D))


class ACTBlock(nn.Module):
    """Transformer block with per-token halting gate."""

    def __init__(self, dim: int, n_heads: int, mlp_ratio: int, max_seq_len: int = 512):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = ACTAttention(dim, n_heads, max_seq_len)
        self.ln2 = nn.LayerNorm(dim)
        ffn_dim = mlp_ratio * dim
        self.gate = nn.Linear(dim, ffn_dim, bias=False)
        self.up = nn.Linear(dim, ffn_dim, bias=False)
        self.down = nn.Linear(ffn_dim, dim, bias=False)

        # Halting gate: predicts whether this token should stop
        self.halt_proj = nn.Linear(dim, 1, bias=False)

    def __call__(self, x: mx.array, halt_mask: mx.array | None = None, soft: bool = False) -> tuple[mx.array, mx.array, mx.array]:
        """Returns (updated_x, halt_scores_for_this_block, updated_halt_mask)."""
        x = x + self.attn(self.ln1(x))
        x = x + self.down(nn.silu(self.gate(x)) * self.up(x))

        halt = mx.sigmoid(self.halt_proj(x))

        if halt_mask is not None:
            sg_mask = mx.stop_gradient(halt_mask)
            if not soft:
                x = mx.where(sg_mask.astype(mx.bool_)[..., None], 0.0, x)
            new_halted = sg_mask.astype(mx.bool_) | (mx.stop_gradient(halt).squeeze(-1) > 0.5)
            return x, halt.squeeze(-1), new_halted.astype(mx.float32)
        else:
            return x, halt.squeeze(-1), (mx.stop_gradient(halt).squeeze(-1) > 0.5).astype(mx.float32)


class ACTLM(nn.Module):
    """Adaptive Computation Time LM.

    Each token position independently decides when to halt.
    Halting is learned: easy tokens halt early, hard tokens go deeper.
    """

    def __init__(self, vocab_size, seq_len=512, dim=64, layers=4, heads=2, mlp_ratio=4, ponder_lambda=0.01):
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.num_layers = layers
        self.ponder_lambda = ponder_lambda

        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.blocks = [ACTBlock(dim, heads, mlp_ratio, seq_len) for _ in range(layers)]
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)

    def __call__(self, tokens):
        """Forward pass returning logits (for evaluation)."""
        B, L = tokens.shape
        x = self.token_embedding(tokens) * math.sqrt(self.dim)
        halt_mask = mx.zeros((B, L), dtype=mx.float32)

        for block in self.blocks:
            x, halt, halt_mask = block(x, halt_mask)

        return self.head(self.ln_f(x))

    def compute_loss(self, tokens):
        """Compute training loss with ponder cost."""
        B, L = tokens.shape
        x = self.token_embedding(tokens) * math.sqrt(self.dim)
        halt_mask = mx.zeros((B, L), dtype=mx.float32)
        total_halt_scores = mx.zeros((B, L), dtype=mx.float32)

        for block in self.blocks:
            old_mask = halt_mask
            x, halt, halt_mask = block(x, halt_mask)
            total_halt_scores = total_halt_scores + halt * (1.0 - old_mask)

        logits = self.head(self.ln_f(x))
        pred_loss = nn.losses.cross_entropy(logits[:, :-1], tokens[:, 1:], reduction="mean")
        avg_halt = total_halt_scores.mean()
        ponder_loss = self.ponder_lambda * (1.0 - avg_halt / self.num_layers)
        return pred_loss + ponder_loss

    def compute_depth(self, tokens):
        """Compute the effective depth per token (how many blocks each uses)."""
        B, L = tokens.shape
        x = self.token_embedding(tokens) * math.sqrt(self.dim)
        halt_mask = mx.zeros((B, L), dtype=mx.float32)
        depths = mx.zeros((B, L), dtype=mx.int32)

        for block in self.blocks:
            depths = depths + (1 - halt_mask.astype(mx.int32))
            x, halt, halt_mask = block(x, halt_mask)

        return depths


def train(args):
    mx.random.seed(args.seed)
    loader = shk_loader_fn("train", batch_size=1, seq_len=64, seed=args.seed)
    vocab_size = loader.vocab_size

    model = ACTLM(vocab_size=vocab_size, seq_len=args.seq_len, dim=args.dim,
                  layers=args.layers, heads=args.heads, mlp_ratio=args.mlp_ratio,
                  ponder_lambda=args.ponder_lambda)
    params = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"act_lm seq_len={args.seq_len} batch_size={args.batch_size} "
          f"dim={args.dim} layers={args.layers} heads={args.heads} "
          f"ponder_lambda={args.ponder_lambda} vocab={vocab_size} params={params}")

    opt = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)
    train_loader = shk_loader_fn("train", batch_size=args.batch_size, seq_len=args.seq_len, seed=args.seed)

    warmup = 200
    total_steps = int(args.time_budget * 2000 / 300)

    def lr_sched(s):
        if s < warmup:
            return args.lr * (s / warmup)
        p = (s - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.1 + (args.lr - args.lr * 0.1) * 0.5 * (1 + math.cos(math.pi * min(1, p)))

    start = time.time()
    step = 0
    last_loss = None

    while step == 0 or time.time() - start < args.time_budget:
        tokens, _, epoch = next(train_loader)

        def loss_fn(m):
            return m.compute_loss(tokens)

        loss, grads = nn.value_and_grad(model, loss_fn)(model)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)
        step += 1
        opt.learning_rate = lr_sched(step)
        last_loss = float(loss.item())

        if step % args.log_interval == 0:
            print(f"step={step} epoch={epoch} train_loss={last_loss:.4f} "
                  f"tokens={step * args.batch_size * args.seq_len} "
                  f"elapsed={time.time() - start:.1f}s")

    # Final evaluation
    val_bpc = shk_evaluate(model, args.batch_size, args.seq_len, "val")["bpc"]

    # Measure average depth on a batch
    val_loader = shk_loader_fn("val", batch_size=args.batch_size, seq_len=args.seq_len, seed=args.seed)
    val_tokens, _, _ = next(val_loader)
    avg_depth = float(model.compute_depth(val_tokens).mean().item())

    print(f"final: steps={step} elapsed={time.time() - start:.1f}s "
          f"val_bpc={val_bpc:.3f} avg_depth={avg_depth:.2f}/{args.layers}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--ponder-lambda", type=float, default=0.01)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--time-budget", type=float, default=300.0)
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--weight-decay", type=float, default=0.0)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
