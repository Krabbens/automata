"""gMLP / MLP-Mixer for character LM.

No attention. Spatial Gating Unit mixes across positions (learned L×L transform).
Channel mixing via standard SwiGLU FFN.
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


class SpatialGatingUnit(nn.Module):
    """Learned lower-triangular linear mixing along the sequence dimension."""

    def __init__(self, seq_len: int, causal: bool = True, mode: str = "learned", conv_kernel: int = 3):
        super().__init__()
        self.causal = causal
        self.mode = mode
        self.seq_len = seq_len
        if mode == "conv":
            self.conv = nn.Conv1d(1, 1, conv_kernel, padding=conv_kernel - 1, bias=False)
        elif mode != "identity":
            self.W = nn.Linear(seq_len, seq_len, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        B, L, D = x.shape
        half = D // 2
        u = x[:, :, :half]
        v = x[:, :, half:2*half] if D % 2 == 0 else x[:, :, :half]

        if self.mode == "conv":
            v_2d = v.reshape(-1, L, 1)
            s = self.conv(v_2d)[:, :L, 0]
            s = s.reshape(B, half, L).transpose(0, 2, 1)
            return u * s

        if self.mode == "identity":
            W = mx.eye(L)
        else:
            W = self.W.weight
        if self.causal:
            mask = mx.triu(mx.ones((L, L), dtype=mx.bool_), k=1)
            W = mx.where(mask, 0.0, W)

        v_t = v.transpose(0, 2, 1)
        s = v_t @ W.T
        s = s.transpose(0, 2, 1)

        return u * s


class MixerBlock(nn.Module):
    """Channel mixing (FFN) → spatial mixing (SGU)."""

    def __init__(self, dim: int, seq_len: int, mlp_ratio: int, causal: bool = True,
                 mode: str = "learned", conv_kernel: int = 3):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.channel_gate = nn.Linear(dim, mlp_ratio * dim, bias=False)
        self.channel_up = nn.Linear(dim, mlp_ratio * dim, bias=False)
        self.channel_down = nn.Linear(mlp_ratio * dim, dim, bias=False)

        self.ln2 = nn.LayerNorm(dim)
        self.sgu = SpatialGatingUnit(seq_len, causal=causal, mode=mode, conv_kernel=conv_kernel)
        self.spatial_proj = nn.Linear(dim // 2, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.channel_down(nn.silu(self.channel_gate(x)) * self.channel_up(x))
        x = x + self.spatial_proj(self.sgu(self.ln2(x)))
        return x


class MixerLM(nn.Module):
    def __init__(self, vocab_size, seq_len=512, dim=64, layers=4, mlp_ratio=4,
                 mode="learned", conv_kernel=3):
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.pos_embedding = nn.Embedding(seq_len, dim)
        self.blocks = [MixerBlock(dim, seq_len, mlp_ratio, mode=mode, conv_kernel=conv_kernel)
                       for _ in range(layers)]
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)

    def __call__(self, tokens):
        B, L = tokens.shape
        positions = mx.arange(L)[None, :]
        x = self.token_embedding(tokens) * math.sqrt(self.dim) + self.pos_embedding(positions)
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))


def train(args):
    mx.random.seed(args.seed)
    loader = shk_loader_fn("train", batch_size=1, seq_len=64, seed=args.seed)
    vocab_size = loader.vocab_size

    model = MixerLM(vocab_size=vocab_size, seq_len=args.seq_len, dim=args.dim,
                    layers=args.layers, mlp_ratio=args.mlp_ratio,
                    mode=args.mode, conv_kernel=args.conv_kernel)
    params = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"mixer_lm seq_len={args.seq_len} batch_size={args.batch_size} "
          f"dim={args.dim} layers={args.layers} mode={args.mode} "
          f"vocab={vocab_size} params={params}")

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
            logits = m(tokens)
            return nn.losses.cross_entropy(logits[:, :-1], tokens[:, 1:], reduction="mean")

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

    val_bpc = shk_evaluate(model, args.batch_size, args.seq_len, "val")["bpc"]
    print(f"final: steps={step} elapsed={time.time() - start:.1f}s val_bpc={val_bpc:.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--mode", type=str, default="learned",
                    choices=["learned", "identity", "conv"])
    p.add_argument("--conv-kernel", type=int, default=3)
    p.add_argument("--time-budget", type=float, default=300.0)
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--weight-decay", type=float, default=0.0)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
