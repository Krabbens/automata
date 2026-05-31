"""Flat Linearized Attention LM — no hierarchy.

Feature map φ(x) = elu(x) + 1 (Linear Transformer style).
Causal via cumulative outer products S_t = Σ_{i≤t} φ(k_i)⊗v_i.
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


class LinearizedAttention(nn.Module):
    """Causal linear attention, φ(x) = elu(x) + 1."""

    def __init__(self, dim: int):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        B, L, D = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # φ(x) = elu(x) + 1  — positive, smooth, preserves sign info
        phi_q = nn.elu(q) + 1.0
        phi_k = nn.elu(k) + 1.0

        # S_t = Σ_{i≤t} φ(k_i) ⊗ v_i   (B, L, D, D)
        outer = phi_k[:, :, :, None] * v[:, :, None, :]
        S = mx.cumsum(outer, axis=1)

        # z_t = Σ_{i≤t} φ(k_i)  (B, L, D)
        z = mx.cumsum(phi_k, axis=1)

        # y_t = φ(q_t)^T S_t / (φ(q_t)^T z_t + ε)
        num = (phi_q[:, :, :, None] * S).sum(axis=2)
        den = (phi_q * z).sum(axis=-1, keepdims=True) + 1e-6
        return num / den


class FlatAttnBlock(nn.Module):
    def __init__(self, dim: int, mlp_ratio: int = 4):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = LinearizedAttention(dim)
        self.ln2 = nn.LayerNorm(dim)
        ffn_dim = mlp_ratio * dim
        self.gate = nn.Linear(dim, ffn_dim, bias=False)
        self.up = nn.Linear(dim, ffn_dim, bias=False)
        self.down = nn.Linear(ffn_dim, dim, bias=False)

    def __call__(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.down(nn.silu(self.gate(x)) * self.up(x))
        return x


class FlatAttnLM(nn.Module):
    def __init__(self, vocab_size, seq_len=512, dim=64, n_layers=4, mlp_ratio=4):
        super().__init__()
        self.dim = dim
        self.seq_len = seq_len
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.pos_embed = nn.Embedding(seq_len, dim)
        self.blocks = [FlatAttnBlock(dim, mlp_ratio) for _ in range(n_layers)]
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

    model = FlatAttnLM(vocab_size=vocab_size, seq_len=args.seq_len,
                       dim=args.dim, n_layers=args.layers, mlp_ratio=args.mlp_ratio)
    params = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"flat_attn lm dim={args.dim} L={args.layers} mlp_ratio={args.mlp_ratio} "
          f"vocab={vocab_size} params={params} "
          f"seq_len={args.seq_len} batch_size={args.batch_size}")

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
    print(f"final: steps={step} elapsed={time.time() - start:.1f}s val_bpc={val_bpc:.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--time-budget", type=float, default=300.0)
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--weight-decay", type=float, default=0.0)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
