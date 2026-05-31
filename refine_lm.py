"""Confidence-based iterative refinement for AR LM.

AR generate → rank by confidence → resample low-confidence → repeat (inference-only).
"""

from __future__ import annotations

import argparse
import math
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from shakespeare import make_loader as shk_loader_fn, load_text, build_vocab, evaluate as shk_evaluate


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
        mask = mx.triu(mx.ones((L, L), dtype=mx.bool_), k=1)
        scores = mx.where(mask, -1e9, scores)
        weights = mx.softmax(scores, axis=-1)
        out = (weights @ v).transpose(0, 2, 1, 3).reshape(B, L, D)
        return self.proj(out)


class TransformerBlock(nn.Module):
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


class ARTransformer(nn.Module):
    def __init__(self, vocab_size, seq_len=512, dim=64, layers=3, heads=2, mlp_ratio=4):
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.blocks = [TransformerBlock(dim, heads, mlp_ratio, seq_len) for _ in range(layers)]
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)

    def __call__(self, tokens):
        x = self.token_embedding(tokens) * math.sqrt(self.dim)
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))


def generate_ar(model, batch_size, length, temperature=0.9, prompt=None):
    rng = mx.random.key(0)
    if prompt is not None:
        tokens = prompt
    else:
        tokens = mx.random.randint(0, model.vocab_size, (batch_size, 1), key=rng)
    for _ in range(length - tokens.shape[1]):
        logits = model(tokens)
        probs = mx.softmax(logits[:, -1, :] / temperature, axis=-1)
        next_token = mx.random.categorical(probs, key=rng)
        tokens = mx.concatenate([tokens, next_token[:, None]], axis=1)
        rng, _ = mx.random.split(rng)
    return tokens


def generate_with_refinement(model, batch_size, length, temperature=0.9,
                              refine_steps=3, refine_frac=0.25, prompt=None):
    tokens = generate_ar(model, batch_size, length, temperature, prompt)

    for step in range(refine_steps):
        logits = model(tokens)
        probs = mx.softmax(logits / temperature, axis=-1)

        batch_conf = []
        for b in range(batch_size):
            confs = []
            for i in range(length - 1):
                p = float(probs[b, i, tokens[b, i + 1]].item())
                confs.append(p)
            batch_conf.append(confs)

        for b in range(batch_size):
            n_low = max(2, int(length * refine_frac))
            indices = list(range(length - 1))
            indices.sort(key=lambda i: batch_conf[b][i])
            low_idx = indices[:n_low]
            first = min(low_idx) + 1

            # Extract single row, regenerate from first low-confidence position
            prefix = tokens[b:b+1, :first]
            new_part = generate_ar(model, 1, length - first, temperature, prefix)[0]
            row = mx.concatenate([tokens[b, :first], new_part])
            # Update tokens row-by-row
            rows = [tokens[i] if i != b else row for i in range(batch_size)]
            tokens = mx.stack(rows, axis=0)

    return tokens


def eval_bpc(model, split="val", seq_len=512, seed=1337, max_tokens=262_144):
    val_loader = shk_loader_fn(split, batch_size=1, seq_len=seq_len, seed=seed)
    val_nats = 0.0
    val_count = 0
    for sample in val_loader:
        val_tokens = sample[0]
        B, L = val_tokens.shape
        logits = model(val_tokens)
        loss = nn.losses.cross_entropy(logits[:, :-1], val_tokens[:, 1:], reduction="none")
        mx.eval(loss)
        val_nats += float(loss.sum().item())
        val_count += int(B * (L - 1))
        if val_count >= max_tokens:
            break
    return val_nats / (math.log(2.0) * val_count)


def train_and_eval(args):
    mx.random.seed(args.seed)
    loader = shk_loader_fn("train", batch_size=1, seq_len=64, seed=args.seed)
    vocab_size = loader.vocab_size

    model = ARTransformer(vocab_size=vocab_size, seq_len=args.seq_len, dim=args.dim,
                          layers=args.layers, heads=args.heads, mlp_ratio=args.mlp_ratio)
    params = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"transformer seq_len={args.seq_len} batch_size={args.batch_size} "
          f"dim={args.dim} layers={args.layers} heads={args.heads} "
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
            elapsed = time.time() - start
            print(f"step={step} epoch={epoch} train_loss={last_loss:.4f} "
                  f"tokens={step * args.batch_size * args.seq_len} elapsed={elapsed:.1f}s")

    val_bpc = shk_evaluate(model, args.batch_size, args.seq_len, "val", cache_dir="shakespeare")["bpc"]
    elapsed = time.time() - start
    print(f"final: steps={step} elapsed={elapsed:.1f}s val_bpc={val_bpc:.3f}")

    text = load_text()
    _, _, itos = build_vocab(text)
    if args.sample:
        print("\n--- Standard AR ---")
        samples = generate_ar(model, 4, args.seq_len, temperature=0.8)
        for i in range(4):
            text = "".join([itos[int(t)] for t in samples[i].tolist() if int(t) < model.vocab_size])
            print(f" [{i}]: {text[:160]}")
        print("\n--- Refined ---")
        refined = generate_with_refinement(model, 4, args.seq_len, temperature=0.8,
                                            refine_steps=3, refine_frac=0.25)
        for i in range(4):
            text = "".join([itos[int(t)] for t in refined[i].tolist() if int(t) < model.vocab_size])
            print(f" [{i}]: {text[:160]}")

    if args.count_flips:
        print("\n--- Token change analysis ---")
        initial = generate_ar(model, 2, args.seq_len, temperature=0.9)
        final = generate_with_refinement(model, 2, args.seq_len, temperature=0.9,
                                          refine_steps=args.refine_steps, refine_frac=args.refine_frac)
        for b in range(2):
            flips = sum(1 for i in range(args.seq_len) if initial[b, i].item() != final[b, i].item())
            print(f" batch {b}: {flips}/{args.seq_len} changed ({100*flips/args.seq_len:.1f}%)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--time-budget", type=float, default=300.0)
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--sample", action="store_true")
    p.add_argument("--count-flips", action="store_true")
    p.add_argument("--refine-steps", type=int, default=3)
    p.add_argument("--refine-frac", type=float, default=0.25)
    args = p.parse_args()
    train_and_eval(args)


if __name__ == "__main__":
    main()
