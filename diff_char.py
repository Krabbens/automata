"""Masked diffusion character language model — non-autoregressive.

Train a bidirectional transformer to denoise masked text, then
iteratively decode by progressively unmasking confident predictions.
"""

from __future__ import annotations

import argparse
import math
import os
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from shakespeare import SHAKESPEARE_DIR
from shakespeare import make_loader as shk_loader_fn


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, max_seq_len: int = 512) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)

        rope_theta = 10000.0
        freqs = 1.0 / (rope_theta ** (mx.arange(0, self.head_dim, 2, dtype=mx.float32) / self.head_dim))
        t = mx.arange(max_seq_len, dtype=mx.float32)
        self._freqs = mx.outer(t, freqs)

    def _apply_rope(self, x: mx.array) -> mx.array:
        B, H, L, D = x.shape
        x_pair = x.reshape(B, H, L, -1, 2)
        cos = mx.cos(self._freqs[:L]).reshape(1, 1, L, -1, 1)
        sin = mx.sin(self._freqs[:L]).reshape(1, 1, L, -1, 1)
        x_rot = mx.stack([
            x_pair[..., 0] * cos[..., 0] - x_pair[..., 1] * sin[..., 0],
            x_pair[..., 0] * sin[..., 0] + x_pair[..., 1] * cos[..., 0],
        ], axis=-1)
        return x_rot.reshape(B, H, L, D)

    def __call__(self, x: mx.array) -> mx.array:
        B, L, D = x.shape
        qkv = self.qkv(x)
        q, k, v = mx.split(qkv, 3, axis=-1)

        q = q.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q = self._apply_rope(q)
        k = self._apply_rope(k)

        scores = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(self.head_dim)
        weights = mx.softmax(scores, axis=-1)
        out = (weights @ v).transpose(0, 2, 1, 3).reshape(B, L, D)
        return self.proj(out)


class BiTransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_ratio: int, max_seq_len: int = 512):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, n_heads, max_seq_len)
        self.ln2 = nn.LayerNorm(dim)
        ffn_dim = mlp_ratio * dim
        self.gate = nn.Linear(dim, ffn_dim, bias=False)
        self.up = nn.Linear(dim, ffn_dim, bias=False)
        self.down = nn.Linear(ffn_dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attn(self.ln1(x))
        x = x + self.down(nn.silu(self.gate(x)) * self.up(x))
        return x


class DiffChar(nn.Module):
    """Masked diffusion character LM with bidirectional attention."""

    def __init__(self, vocab_size, seq_len=512, dim=64, layers=4, heads=4, mlp_ratio=4):
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.mask_id = vocab_size
        self.token_embedding = nn.Embedding(vocab_size + 1, dim)
        self.blocks = [BiTransformerBlock(dim, heads, mlp_ratio, seq_len) for _ in range(layers)]
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)

    def __call__(self, tokens, targets=None, mask=None):
        x = self.token_embedding(tokens) * math.sqrt(self.dim)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits
        loss = nn.losses.cross_entropy(logits, targets, reduction="none")
        if mask is not None:
            loss = loss * mask
            return loss.sum() / (mask.sum() + 1e-8)
        return loss.mean()

    def sample(self, batch_size=8, steps=64, temperature=0.9):
        n = self.seq_len
        tokens = mx.full((batch_size, n), self.mask_id, dtype=mx.int32)
        mask = mx.ones((batch_size, n), dtype=mx.float32)
        mask_step = n // steps

        for t in range(steps):
            logits = self(tokens)
            probs = mx.softmax(logits / temperature, axis=-1)
            preds = mx.argmax(probs, axis=-1).astype(mx.int32)

            if t < steps - 1:
                remaining = int(mask.sum().item()) if mask.sum() > 0 else 0
                unmask_k = max(1, remaining // (steps - t))

                log_probs = mx.log(probs + 1e-8)
                token_probs = mx.take_along_axis(log_probs, preds[..., None], axis=-1).squeeze(-1)
                token_probs = mx.where(mask == 1.0, token_probs, -1e9)

                flat_probs = token_probs.flatten()
                _, indices = mx.topk(flat_probs, min(unmask_k, flat_probs.size))
                rows = indices // n
                cols = indices % n

                for b in range(batch_size):
                    for i in range(len(indices)):
                        if rows[i] == b:
                            tokens = tokens.at[b, cols[i]].set(preds[b, cols[i]])

                mask = mx.where(tokens != self.mask_id, 0.0, 1.0)
            else:
                tokens = preds

        return tokens


def train_diff(args):
    mx.random.seed(args.seed)

    loader = shk_loader_fn("train", batch_size=1, seq_len=64, seed=args.seed, cache_dir=SHAKESPEARE_DIR)
    vocab_size = loader.vocab_size

    model = DiffChar(vocab_size=vocab_size, seq_len=args.seq_len, dim=args.dim,
                     layers=args.layers, heads=args.heads, mlp_ratio=args.mlp_ratio)
    opt = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)

    train_loader = shk_loader_fn("train", batch_size=args.batch_size, seq_len=args.seq_len,
                                 seed=args.seed, cache_dir=SHAKESPEARE_DIR)

    warmup = 200
    total_steps = int(args.time_budget * 2000 / 300)

    def lr_sched(s):
        if s < warmup:
            return args.lr * (s / warmup)
        p = (s - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.1 + (args.lr - args.lr * 0.1) * 0.5 * (1 + math.cos(math.pi * min(1, p)))

    print(f"diff_char seq_len={args.seq_len} batch_size={args.batch_size} "
          f"dim={args.dim} layers={args.layers} heads={args.heads} "
          f"vocab={vocab_size} params={sum(v.size for _, v in tree_flatten(model.parameters()))}")

    start = time.time()
    step = 0
    last_loss = None

    rng = mx.random.key(args.seed)

    while step == 0 or time.time() - start < args.time_budget:
        tokens, _, epoch = next(train_loader)
        B, L = tokens.shape

        rng, mask_key = mx.random.split(rng)
        if args.schedule == "cosine":
            t = mx.random.uniform(shape=(B,), key=mask_key)
            mask_ratios = 1.0 - mx.cos(t * math.pi * 0.5)
        else:
            mask_ratios = mx.random.uniform(shape=(B,), key=mask_key)
        rng, mask_key = mx.random.split(rng)
        masks = mx.random.uniform(shape=(B, L), key=mask_key) < mask_ratios[:, None]
        masks = masks.astype(mx.float32)

        masked_tokens = mx.where(masks.astype(mx.bool_), model.mask_id, tokens)

        def loss_fn(m):
            return m(masked_tokens, tokens, masks)

        loss, grads = nn.value_and_grad(model, loss_fn)(model)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)
        step += 1
        opt.learning_rate = lr_sched(step)
        last_loss = float(loss.item())

        if step % args.log_interval == 0:
            elapsed = time.time() - start
            print(f"step={step} epoch={epoch} train_loss={last_loss:.4f} "
                  f"tokens={step * B * L} elapsed={elapsed:.1f}s")

    elapsed = time.time() - start

    # Evaluate on val set with 50% fixed mask
    from shakespeare import evaluate as shk_evaluate, load_text, build_vocab
    val_loader = shk_loader_fn("val", batch_size=1, seq_len=args.seq_len,
                                seed=args.seed, cache_dir=SHAKESPEARE_DIR)
    total_loss = 0.0
    total_masked = 0
    for _ in range(200):
        tokens, _, _ = next(val_loader)
        B, L = tokens.shape
        masks = (mx.arange(L)[None, :] < (L // 2)).astype(mx.float32)
        rng, shuffle_key = mx.random.split(rng)
        masks = mx.take_along_axis(masks, mx.argsort(mx.random.uniform(shape=(1, L), key=shuffle_key), axis=-1), axis=-1)
        masked_tokens = mx.where(masks.astype(mx.bool_), model.mask_id, tokens)
        loss_val = float(model(masked_tokens, tokens, masks).item())
        total_loss += loss_val * masks.sum().item()
        total_masked += int(masks.sum().item())

    avg_loss = total_loss / max(1, total_masked)
    bpc = avg_loss / math.log(2)
    print(f"final: val_bpc={bpc:.6f} steps={step} elapsed={elapsed:.1f}s")
    return {"val_bpc": bpc, "steps": step, "elapsed": elapsed}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--time-budget", type=float, default=300.0)
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--sample", action="store_true")
    p.add_argument("--schedule", choices=["cosine", "uniform"], default="cosine")
    p.add_argument("--big", action="store_true", help="Scale up: dim=128 layers=6 heads=8")
    args = p.parse_args()
    if args.big:
        args.dim = 128
        args.layers = 6
        args.heads = 8
    train_diff(args)


if __name__ == "__main__":
    main()
