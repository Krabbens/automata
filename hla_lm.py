"""Hierarchical Linearized Attention (HLA) LM.

Linearized attention: O(L) causal via cumulative outer products of φ(k)⊗v.
Feature map φ(x) = ReLU(x) + ε replaces softmax.

Hierarchical U-Net: three resolution levels (stride 1, 2, 4).
- Down: stride 1 → stride 2 → stride 4 (encoder)
- Up: stride 4 → combine → stride 2 → combine → stride 1 (decoder)
Each level: linearized attention + SwiGLU FFN.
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
    """Causal linear attention via φ(q)·Σ(φ(k)⊗v) / (φ(q)·Σφ(k)).

    φ(x) = ReLU(x) + ε. O(L) by caching cumulative outer product.
    """

    def __init__(self, dim: int, feature_ratio: float = 0.5):
        super().__init__()
        self.feat_dim = max(1, int(dim * feature_ratio))
        self.q_proj = nn.Linear(dim, self.feat_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.feat_dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        B, L, D = x.shape
        F = self.feat_dim

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        eps = 1e-6
        phi_q = mx.maximum(q, 0) + eps
        phi_k = mx.maximum(k, 0) + eps

        # Cumulative outer products: S_t = Σ_{i≤t} φ(k_i) ⊗ v_i
        # (B, L, F, 1) * (B, L, 1, D) → (B, L, F, D)
        outer = phi_k[:, :, :, None] * v[:, :, None, :]
        S = mx.cumsum(outer, axis=1)  # (B, L, F, D)

        # z_t = Σ_{i≤t} φ(k_i)
        z = mx.cumsum(phi_k, axis=1)  # (B, L, F)

        # y_t = φ(q_t)^T S_t / (φ(q_t)^T z_t + ε)
        num = (phi_q[:, :, :, None] * S).sum(axis=2)  # (B, L, D)
        den = (phi_q * z).sum(axis=-1, keepdims=True) + 1e-6  # (B, L, 1)
        return num / den


class HLAEncoderBlock(nn.Module):
    """Linearized attention + SwiGLU FFN at a given resolution."""

    def __init__(self, dim: int, mlp_ratio: int = 4, feature_ratio: float = 0.5):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = LinearizedAttention(dim, feature_ratio)
        self.ln2 = nn.LayerNorm(dim)
        ffn_dim = mlp_ratio * dim
        self.gate = nn.Linear(dim, ffn_dim, bias=False)
        self.up = nn.Linear(dim, ffn_dim, bias=False)
        self.down = nn.Linear(ffn_dim, dim, bias=False)

    def __call__(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.down(nn.silu(self.gate(x)) * self.up(x))
        return x


class HLALM(nn.Module):
    """Hierarchical Linearized Attention LM.

    U-Net structure: enc0 → pool → enc1 → pool → enc2 → up → dec1 → up → dec0
    """

    def __init__(self, vocab_size, seq_len=512, dim=64, mlp_ratio=4, feature_ratio=0.5):
        super().__init__()
        self.dim = dim
        self.seq_len = seq_len

        self.token_embedding = nn.Embedding(vocab_size, dim)
        # Per-level position embeddings (learned absolute, helps hierarchical)
        self.pos_embed_0 = nn.Embedding(seq_len, dim)
        self.pos_embed_1 = nn.Embedding(seq_len // 2, dim)
        self.pos_embed_2 = nn.Embedding(seq_len // 4, dim)

        # Encoder: three levels
        self.enc0 = HLAEncoderBlock(dim, mlp_ratio, feature_ratio)  # stride 1
        self.enc1 = HLAEncoderBlock(dim, mlp_ratio, feature_ratio)  # stride 2
        self.enc2 = HLAEncoderBlock(dim, mlp_ratio, feature_ratio)  # stride 4

        # Decoder: two levels (with skip connections)
        self.dec1 = HLAEncoderBlock(dim, mlp_ratio, feature_ratio)  # process combined
        self.dec0 = HLAEncoderBlock(dim, mlp_ratio, feature_ratio)  # process combined

        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)

    @staticmethod
    def pool(x: mx.array, stride: int) -> mx.array:
        """Causal: take first element of each stride block."""
        B, L, D = x.shape
        L_aligned = L - (L % stride)
        if L_aligned < L:
            x = x[:, :L_aligned, :]
        return x[:, 0::stride, :]  # (B, L//stride, D)

    @staticmethod
    def unpool(x: mx.array, stride: int, target_len: int) -> mx.array:
        """Causal: repeat each element stride times."""
        B, Lp, D = x.shape
        x_up = mx.repeat(x[:, :, None, :], stride, axis=2)
        result = x_up.reshape(B, Lp * stride, D)
        if result.shape[1] < target_len:
            pad = mx.zeros((B, target_len - result.shape[1], D))
            result = mx.concatenate([result, pad], axis=1)
        return result[:, :target_len, :]

    def __call__(self, tokens):
        B, L = tokens.shape
        x = self.token_embedding(tokens) * math.sqrt(self.dim)

        # --- Encoder ---
        # Level 0 (stride 1, full resolution)
        pos0 = mx.arange(L)[None, :]
        h0 = self.enc0(x + self.pos_embed_0(pos0))

        # Level 1 (stride 2)
        L1 = L // 2
        h1 = self.pool(h0, 2)
        pos1 = mx.arange(L1)[None, :]
        h1 = self.enc1(h1 + self.pos_embed_1(pos1))

        # Level 2 (stride 4)
        L2 = L // 4
        h2 = self.pool(h1, 2)
        pos2 = mx.arange(L2)[None, :]
        h2 = self.enc2(h2 + self.pos_embed_2(pos2))

        # --- Decoder ---
        # Level 1 (upsample and combine with skip)
        h2_up = self.unpool(h2, 2, L1)
        d1 = self.dec1(h1 + h2_up)

        # Level 0 (upsample and combine with skip)
        d1_up = self.unpool(d1, 2, L)
        d0 = self.dec0(h0 + d1_up)

        return self.head(self.ln_f(d0))


def train(args):
    mx.random.seed(args.seed)
    loader = shk_loader_fn("train", batch_size=1, seq_len=64, seed=args.seed)
    vocab_size = loader.vocab_size

    model = HLALM(vocab_size=vocab_size, seq_len=args.seq_len, dim=args.dim,
                  mlp_ratio=args.mlp_ratio, feature_ratio=args.feature_ratio)
    params = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"hla_lm seq_len={args.seq_len} batch_size={args.batch_size} "
          f"dim={args.dim} mlp_ratio={args.mlp_ratio} feat_ratio={args.feature_ratio} "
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
                  f"tokens={step * args.batch_size * args.seq_len} "
                  f"elapsed={time.time() - start:.1f}s")

    val_bpc = shk_evaluate(model, args.batch_size, args.seq_len, "val")["bpc"]
    print(f"final: steps={step} elapsed={time.time() - start:.1f}s val_bpc={val_bpc:.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--feature-ratio", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--time-budget", type=float, default=300.0)
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--weight-decay", type=float, default=0.0)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
