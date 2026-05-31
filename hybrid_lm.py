"""Unified autoregressive + masked diffusion LM.

A single bidirectional transformer trained jointly on:
  1) Causal next-token prediction (like GPT)
  2) Random-mask denoising (like diffusion LM)

Inference: auto-regressive decode, then diffusion refine.
"""

from __future__ import annotations

import argparse
import math
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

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

    def __call__(self, x: mx.array, causal: bool = False) -> mx.array:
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

        if causal:
            mask = mx.triu(mx.ones((L, L), dtype=mx.bool_), k=1)
            scores = mx.where(mask, -1e9, scores)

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

    def __call__(self, x: mx.array, causal: bool = False) -> mx.array:
        x = x + self.attn(self.ln1(x), causal=causal)
        x = x + self.down(nn.silu(self.gate(x)) * self.up(x))
        return x


class UnifiedLM(nn.Module):
    """Trains jointly on causal next-token and masked diffusion objectives."""

    def __init__(self, vocab_size, seq_len=512, dim=64, layers=4, heads=4, mlp_ratio=4):
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.mask_id = vocab_size
        self.token_embedding = nn.Embedding(vocab_size + 1, dim)
        self.blocks = [BiTransformerBlock(dim, heads, mlp_ratio, seq_len) for _ in range(layers)]
        self.ln_f = nn.LayerNorm(dim)
        # Separate heads for each task
        self.ar_head = nn.Linear(dim, vocab_size)
        self.diff_head = nn.Linear(dim, vocab_size)

    def forward_causal(self, tokens):
        """Autoregressive next-token prediction with causal mask."""
        x = self.token_embedding(tokens) * math.sqrt(self.dim)
        for block in self.blocks:
            x = block(x, causal=True)
        return self.ar_head(self.ln_f(x))

    def __call__(self, tokens, rng_key):
        """Alternate between causal and diffusion each step."""
        rng1, rng2 = mx.random.split(rng_key)
        do_causal = mx.random.uniform(shape=(1,), key=rng1).item() < 0.5

        if do_causal:
            logits = self.forward_causal(tokens)
            loss = nn.losses.cross_entropy(logits[:, :-1], tokens[:, 1:], reduction="mean")
        else:
            B, L = tokens.shape
            rng2, mask_key = mx.random.split(rng2)
            mask_ratios = mx.random.uniform(shape=(B,), key=mask_key)
            rng2, mask_key2 = mx.random.split(rng2)
            masks = mx.random.uniform(shape=(B, L), key=mask_key2) < mask_ratios[:, None]
            masks = masks.astype(mx.float32)

            masked = mx.where(masks.astype(mx.bool_), self.mask_id, tokens)
            x = self.token_embedding(masked) * math.sqrt(self.dim)
            for block in self.blocks:
                x = block(x, causal=False)
            diff_logits = self.diff_head(self.ln_f(x))

            loss = nn.losses.cross_entropy(diff_logits, tokens, reduction="none")
            loss = (loss * masks).sum() / (masks.sum() + 1e-8)

        return loss

    def sample_causal(self, batch_size=8, prompt_len=32, temperature=0.9):
        """Pure autoregressive generation."""
        n = self.seq_len
        rng = mx.random.key(0)
        tokens = mx.randint(0, self.vocab_size, (batch_size, 1), key=rng)
        for pos in range(n - 1):
            logits = self.forward_causal(tokens)
            next_logits = logits[:, -1, :] / temperature
            probs = mx.softmax(next_logits, axis=-1)
            next_token = mx.random.categorical(probs, key=rng)
            tokens = mx.concatenate([tokens, next_token[:, None]], axis=1)
            rng, _ = mx.random.split(rng)
        return tokens

    def sample(self, batch_size=8, prompt_len=32, refine_steps=16, temperature=0.9):
        """Autoregressive decode prefix, then diffusion refine remainder."""
        n = self.seq_len

        # Phase 1: autoregressive decode the full sequence
        tokens = mx.full((batch_size, n), self.mask_id, dtype=mx.int32)
        # First prompt_len tokens are random starts
        rng = mx.random.key(0)
        tokens[:, :prompt_len] = mx.random.randint(0, self.vocab_size, (batch_size, prompt_len), key=rng)

        for pos in range(prompt_len, n):
            causal_logits = self.forward_causal(tokens[:, :pos])
            next_logits = causal_logits[:, -1, :] / temperature
            probs = mx.softmax(next_logits, axis=-1)
            next_token = mx.random.categorical(probs, key=rng)
            tokens = tokens.at[:, pos].set(next_token)
            rng, _ = mx.random.split(rng)

        # Phase 2: iterative diffusion refinement
        for t in range(refine_steps):
            fwd = mx.arange(1, dtype=mx.float32).item()
            mask_ratio = (1.0 - t / refine_steps) * (refine_steps / (refine_steps + 1))
            mask_ratio = min(0.95, mask_ratio)
            mask_k = max(4, int(n * mask_ratio))

            rng, mask_key = mx.random.split(rng)
            all_pos = mx.arange(n)
            perm = mx.random.permutation(all_pos, key=mask_key)
            mask_pos = perm[:mask_k]

            masks = mx.zeros((batch_size, n), dtype=mx.float32)
            masks = masks.at[:, mask_pos].set(1.0)

            masked_tokens = mx.where(masks.astype(mx.bool_), self.mask_id, tokens)
            diff_x = self.token_embedding(masked_tokens) * math.sqrt(self.dim)
            for block in self.blocks:
                diff_x = block(diff_x, causal=False)
            diff_logits = self.diff_head(self.ln_f(diff_x))
            probs = mx.softmax(diff_logits / temperature, axis=-1)
            preds = mx.argmax(probs, axis=-1).astype(mx.int32)

            # Unmask only high-confidence positions
            log_probs = mx.log(probs + 1e-8)
            token_probs = mx.take_along_axis(log_probs, preds[..., None], axis=-1).squeeze(-1)
            token_probs = mx.where(masks == 1.0, token_probs, -1e9)

            flat_probs = token_probs.flatten()
            _, idx = mx.topk(flat_probs, min(mask_k // 2, n))
            for b in range(batch_size):
                for i in idx.tolist():
                    if i // n == b:
                        tokens = tokens.at[b, i % n].set(preds[b, i % n])

        return tokens


def make_ar_loss(model, tokens):
    logits = model.forward_causal(tokens)
    return nn.losses.cross_entropy(logits[:, :-1], tokens[:, 1:], reduction="mean")


def make_diff_loss(model, tokens, rng_key):
    B, L = tokens.shape
    rng1, rng2 = mx.random.split(rng_key)
    mask_ratios = mx.random.uniform(shape=(B,), key=rng1)
    rng2, mask_key = mx.random.split(rng2)
    masks = mx.random.uniform(shape=(B, L), key=mask_key) < mask_ratios[:, None]
    masks = masks.astype(mx.float32)

    masked = mx.where(masks.astype(mx.bool_), model.mask_id, tokens)
    x = model.token_embedding(masked) * math.sqrt(model.dim)
    for block in model.blocks:
        x = block(x, causal=False)
    diff_logits = model.diff_head(model.ln_f(x))

    loss = nn.losses.cross_entropy(diff_logits, tokens, reduction="none")
    return (loss * masks).sum() / (masks.sum() + 1e-8)


def eval_bpc(model, split="val", seq_len=512, seed=1337, max_tokens=262_144, kind="causal"):
    val_loader = shk_loader_fn(split, batch_size=1, seq_len=seq_len, seed=seed)
    val_nats = 0.0
    val_count = 0
    for sample in val_loader:
        val_tokens = sample[0]
        B, L = val_tokens.shape
        if kind == "causal":
            logits = model.forward_causal(val_tokens)
            loss = nn.losses.cross_entropy(logits[:, :-1], val_tokens[:, 1:], reduction="none")
        else:
            masks = mx.ones((B, L), dtype=mx.float32)
            masked = mx.where(masks.astype(mx.bool_), model.mask_id, val_tokens)
            x = model.token_embedding(masked) * math.sqrt(model.dim)
            for block in model.blocks:
                x = block(x, causal=False)
            logits = model.diff_head(model.ln_f(x))
            loss = nn.losses.cross_entropy(logits, val_tokens, reduction="none")
        val_nats += float(loss.sum().item())
        val_count += int(B * L) if kind != "causal" else int(B * (L - 1))
        if val_count >= max_tokens:
            break
    return val_nats / (math.log(2.0) * val_count)


def train(args):
    mx.random.seed(args.seed)

    loader = shk_loader_fn("train", batch_size=1, seq_len=64, seed=args.seed)
    vocab_size = loader.vocab_size
    params = sum(v.size for _, v in tree_flatten(model.parameters())) if False else 0

    model = UnifiedLM(vocab_size=vocab_size, seq_len=args.seq_len, dim=args.dim,
                      layers=args.layers, heads=args.heads, mlp_ratio=args.mlp_ratio)
    params = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"unified_lm seq_len={args.seq_len} batch_size={args.batch_size} "
          f"dim={args.dim} layers={args.layers} heads={args.heads} "
          f"vocab={vocab_size} params={params}")

    train_loader = shk_loader_fn("train", batch_size=args.batch_size, seq_len=args.seq_len, seed=args.seed)

    # Phase 1: pure autoregressive (200s)
    ar_budget = int(args.time_budget * 2 / 3)
    opt = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)
    step = 0
    rng = mx.random.key(args.seed)
    start = time.time()
    last_loss = None

    def ar_sched(s):
        warmup = 200
        total = int(ar_budget * 2000 / 300)
        if s < warmup:
            return args.lr * (s / warmup)
        p = (s - warmup) / max(1, total - warmup)
        return args.lr * 0.1 + (args.lr - args.lr * 0.1) * 0.5 * (1 + math.cos(math.pi * min(1, p)))

    while time.time() - start < ar_budget:
        tokens, _, epoch = next(train_loader)

        loss, grads = nn.value_and_grad(model, make_ar_loss)(model, tokens)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)
        step += 1
        opt.learning_rate = ar_sched(step)
        last_loss = float(loss.item())

        if step % args.log_interval == 0:
            elapsed = time.time() - start
            print(f"[AR] step={step} epoch={epoch} train_loss={last_loss:.4f} "
                  f"tokens={step * args.batch_size * args.seq_len} elapsed={elapsed:.1f}s")

    # Phase 2: fine-tune with diffusion (remaining budget)
    ar_elapsed = time.time() - start
    opt = optim.AdamW(learning_rate=args.lr * 0.1, weight_decay=args.weight_decay)
    step = 0

    while time.time() - start < args.time_budget:
        tokens, _, epoch = next(train_loader)
        rng, step_key = mx.random.split(rng)

        loss, grads = nn.value_and_grad(model, make_diff_loss)(model, tokens, step_key)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)
        step += 1
        last_loss = float(loss.item())

        if step % args.log_interval == 0:
            elapsed = time.time() - start
            print(f"[D] step={step} epoch={epoch} train_loss={last_loss:.4f} "
                  f"tokens={step * args.batch_size * args.seq_len} elapsed={elapsed:.1f}s")

    # Final evaluation
    ar_bpc = eval_bpc(model, "val", args.seq_len, args.seed, kind="causal")
    # Uncomment to also measure diffusion BPC:
    # d_bpc = eval_bpc(model, "val", args.seq_len, args.seed, kind="diff")
    elapsed = time.time() - start
    print(f"final: steps={step} elapsed={elapsed:.1f}s ar_bpc={ar_bpc:.3f}")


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
    args = p.parse_args()

    if args.sample:
        mx.random.seed(args.seed)
        loader = shk_loader_fn("train", batch_size=1, seq_len=64, seed=args.seed, cache_dir="shakespeare")
        model = UnifiedLM(vocab_size=loader.vocab_size, seq_len=args.seq_len, dim=args.dim,
                          layers=args.layers, heads=args.heads, mlp_ratio=args.mlp_ratio)
        samples = model.sample(batch_size=4, prompt_len=64, refine_steps=16)
        for i in range(4):
            text = "".join([loader.vocab.id_to_token(int(t)) for t in samples[i].tolist() if int(t) < loader.vocab_size])
            print(f"\n--- sample {i} ---\n{text}")
    else:
        train(args)


if __name__ == "__main__":
    main()
