"""Chunked FLASH-style attention LM.

Softmax attention within chunks (exact, high quality for local context).
Linearized attention between chunks (efficient, O(1) memory for long-range).

Feature map φ(x) = elu(x) + 1 for inter-chunk linear attention.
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


class ChunkedAttention(nn.Module):
    """Hybrid chunked attention: softmax intra-chunk, linear inter-chunk."""

    def __init__(self, dim: int, n_heads: int = 4, chunk_size: int = 64):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.chunk_size = chunk_size
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        # Gated combination of intra + inter
        self.intra_gate = nn.Linear(dim, dim, bias=False)
        self.inter_gate = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def __call__(self, x):
        B, L, D = x.shape
        H = self.n_heads
        Dh = self.head_dim
        C = self.chunk_size

        # Pad to chunk boundary
        orig_L = L
        if L % C != 0:
            pad_len = C - (L % C)
            x = mx.pad(x, ((0, 0), (0, pad_len), (0, 0)))
            L = x.shape[1]
        nc = L // C

        q = self.q_proj(x).reshape(B, L, H, Dh).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, H, Dh).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, H, Dh).transpose(0, 2, 1, 3)

        # Chunk views: (B, H, nc, C, Dh)
        q_chunks = q.reshape(B, H, nc, C, Dh)
        k_chunks = k.reshape(B, H, nc, C, Dh)
        v_chunks = v.reshape(B, H, nc, C, Dh)

        # Feature maps
        phi_q = nn.elu(q_chunks) + 1.0
        phi_k = nn.elu(k_chunks) + 1.0

        out_chunks = []
        S = mx.zeros((B, H, Dh, Dh))
        z_cum = mx.zeros((B, H, Dh))

        for t in range(nc):
            q_t = q_chunks[:, :, t]   # (B, H, C, Dh)
            k_t = k_chunks[:, :, t]
            v_t = v_chunks[:, :, t]
            phi_q_t = phi_q[:, :, t]
            phi_k_t = phi_k[:, :, t]

            # ---- Intra-chunk: causal softmax attention ----
            scores = q_t @ k_t.transpose(0, 1, 3, 2) * self.scale
            mask = mx.triu(mx.ones((C, C), dtype=mx.bool_), k=1)
            scores = mx.where(mask, -float("inf"), scores)
            intra = mx.softmax(scores, axis=-1) @ v_t  # (B, H, C, Dh)

            # ---- Inter-chunk: linear attention over cumulative state ----
            # φ(q_t) @ S / (φ(q_t) · z_cum + ε)
            inter = phi_q_t @ S  # (B, H, C, Dh)
            denom = (phi_q_t * z_cum[:, :, None, :]).sum(axis=-1, keepdims=True) + 1e-6
            inter = inter / denom  # (B, H, C, Dh)

            # ---- Gated combination ----
            intra_r = intra.transpose(0, 2, 1, 3).reshape(B, C, H * Dh)
            inter_r = inter.transpose(0, 2, 1, 3).reshape(B, C, H * Dh)

            gate_intra = mx.sigmoid(self.intra_gate(intra_r))
            gate_inter = mx.sigmoid(self.inter_gate(inter_r))
            combined = gate_intra * intra_r + gate_inter * inter_r
            out_chunks.append(combined)

            # ---- Update cumulative state with this chunk ----
            # Σ φ(k_i) ⊗ v_i = φ(K)^T V
            chunk_S = phi_k_t.transpose(0, 1, 3, 2) @ v_t  # (B, H, Dh, Dh)
            S = S + chunk_S
            z_cum = z_cum + phi_k_t.sum(axis=2)  # (B, H, Dh)

        out = mx.concatenate(out_chunks, axis=1)  # (B, L, D)
        out = out[:, :orig_L, :]
        return self.out_proj(out)


class FlashBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int = 4, mlp_ratio: int = 4, chunk_size: int = 64):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = ChunkedAttention(dim, n_heads, chunk_size)
        self.ln2 = nn.LayerNorm(dim)
        ffn_dim = mlp_ratio * dim
        self.gate = nn.Linear(dim, ffn_dim, bias=False)
        self.up = nn.Linear(dim, ffn_dim, bias=False)
        self.down = nn.Linear(ffn_dim, dim, bias=False)

    def __call__(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.down(nn.silu(self.gate(x)) * self.up(x))
        return x


class FlashLM(nn.Module):
    def __init__(self, vocab_size, seq_len=512, dim=64, n_layers=4,
                 n_heads=4, mlp_ratio=4, chunk_size=64):
        super().__init__()
        self.dim = dim
        self.seq_len = seq_len
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.pos_embed = nn.Embedding(seq_len, dim)
        self.blocks = [
            FlashBlock(dim, n_heads, mlp_ratio, chunk_size)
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

    model = FlashLM(vocab_size=vocab_size, seq_len=args.seq_len,
                    dim=args.dim, n_layers=args.layers,
                    n_heads=args.n_heads, mlp_ratio=args.mlp_ratio,
                    chunk_size=args.chunk_size)
    params = sum(v.size for _, v in tree_flatten(model.parameters()))
    nc = args.seq_len // args.chunk_size
    print(f"flash_lm dim={args.dim} L={args.layers} H={args.n_heads} "
          f"vocab={vocab_size} params={params} "
          f"chunk_size={args.chunk_size} num_chunks={nc}")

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
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--time-budget", type=float, default=300.0)
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--weight-decay", type=float, default=0.0)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
