"""Baseline MLX trainer for autoregressive Game of Life bit prediction.

Autoresearch experiments should modify this file only.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from prepare import CACHE_DIR, evaluate_bpc, make_dataloader


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, max_seq_len: int = 512) -> None:
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by n_heads={n_heads}")
        self.dim = dim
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

    def _apply_rope(self, x: mx.array, pos: int = 0) -> mx.array:
        batch, n_heads, seq_len, head_dim = x.shape
        x_pair = x.reshape(batch, n_heads, seq_len, -1, 2)
        cos = mx.cos(self._freqs[pos:pos+seq_len]).reshape(1, 1, seq_len, -1, 1)
        sin = mx.sin(self._freqs[pos:pos+seq_len]).reshape(1, 1, seq_len, -1, 1)
        x_rot = mx.stack([
            x_pair[..., 0] * cos[..., 0] - x_pair[..., 1] * sin[..., 0],
            x_pair[..., 0] * sin[..., 0] + x_pair[..., 1] * cos[..., 0],
        ], axis=-1)
        return x_rot.reshape(batch, n_heads, seq_len, head_dim)

    def __call__(self, x: mx.array, start_pos: int = 0) -> mx.array:
        batch, seq_len, dim = x.shape
        qkv = self.qkv(x)
        query, key, value = mx.split(qkv, 3, axis=-1)

        query = query.reshape(batch, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        key = key.reshape(batch, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        value = value.reshape(batch, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        query = self.q_norm(query)
        key = self.k_norm(key)

        query = self._apply_rope(query, start_pos)
        key = self._apply_rope(key, start_pos)

        scores = (query @ key.transpose(0, 1, 3, 2)) / math.sqrt(self.head_dim)
        mask = mx.triu(mx.ones((seq_len, seq_len), dtype=mx.bool_), k=1)
        scores = mx.where(mask, -1e9, scores)
        weights = mx.softmax(scores, axis=-1)
        out = (weights @ value).transpose(0, 2, 1, 3).reshape(batch, seq_len, dim)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_ratio: int, max_seq_len: int = 512) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, n_heads, max_seq_len)
        self.ln2 = nn.LayerNorm(dim)
        ffn_dim = mlp_ratio * dim
        self.gate = nn.Linear(dim, ffn_dim, bias=False)
        self.up = nn.Linear(dim, ffn_dim, bias=False)
        self.down = nn.Linear(ffn_dim, dim, bias=False)

    def __call__(self, x: mx.array, start_pos: int = 0) -> mx.array:
        x = x + self.attn(self.ln1(x), start_pos)
        x = x + self.down(nn.silu(self.gate(x)) * self.up(x))
        return x


class BinaryTransformer(nn.Module):
    def __init__(
        self,
        seq_len: int,
        dim: int = 64,
        layers: int = 2,
        heads: int = 4,
        mlp_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.dim = dim
        self.token_embedding = nn.Embedding(2, dim)
        self.drop = nn.Dropout(0.1)
        self.blocks = [TransformerBlock(dim, heads, mlp_ratio, seq_len) for _ in range(layers)]
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)

    def __call__(self, tokens: mx.array, targets: mx.array | None = None, reduction: str = "mean") -> mx.array:
        _, seq_len = tokens.shape
        if seq_len > self.seq_len:
            raise ValueError(f"input seq_len={seq_len} exceeds model seq_len={self.seq_len}")

        x = self.token_embedding(tokens) * math.sqrt(self.dim)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x)).squeeze(-1)

        if targets is None:
            return logits
        return nn.losses.binary_cross_entropy(logits, targets, with_logits=True, reduction=reduction)


def parameter_count(model: nn.Module) -> int:
    total = 0
    for _, value in tree_flatten(model.parameters()):
        total += int(value.size)
    return total


def current_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def append_result(
    results_path: str,
    commit: str,
    val_bpc: float,
    hard_val_bpc: float,
    val_acc: float,
    status: str,
    description: str,
) -> None:
    if not os.path.exists(results_path):
        with open(results_path, "w", encoding="utf-8") as handle:
            handle.write("commit\tval_bpc\thard_val_bpc\tval_acc\tstatus\tdescription\n")

    with open(results_path, "a", encoding="utf-8") as handle:
        handle.write(
            f"{commit}\t{val_bpc:.6f}\t{hard_val_bpc:.6f}\t{val_acc:.6f}\t"
            f"{status}\t{description}\n"
        )


def train(args: argparse.Namespace) -> dict[str, Any]:
    mx.random.seed(args.seed)

    model = BinaryTransformer(
        seq_len=args.seq_len,
        dim=args.dim,
        layers=args.layers,
        heads=args.heads,
        mlp_ratio=args.mlp_ratio,
    )
    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)

    lr_init = args.lr
    lr_final = args.lr * 0.1
    warmup_steps = 200
    total_steps_estimate = int(args.time_budget * 5500 / 300)

    def lr_schedule(step: int) -> float:
        if step < warmup_steps:
            return lr_init * (step / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps_estimate - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return lr_final + (lr_init - lr_final) * cosine

    train_loader = make_dataloader(
        "train",
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        cache_dir=args.cache_dir,
        small=args.small,
        seed=args.seed,
    )

    def loss_fn(model: BinaryTransformer, inputs: mx.array, targets: mx.array) -> mx.array:
        return model(inputs, targets, reduction="mean")

    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)
    start = time.time()
    step = 0
    last_loss = None

    print(
        "config: "
        f"small={args.small} seq_len={args.seq_len} batch_size={args.batch_size} "
        f"dim={args.dim} layers={args.layers} heads={args.heads} "
        f"params={parameter_count(model)} seed={args.seed}"
    )

    while step == 0 or time.time() - start < args.time_budget:
        inputs, targets, epoch = next(train_loader)
        loss, grads = loss_and_grad_fn(model, inputs, targets)
        grads, _ = optim.clip_grad_norm(grads, 0.5)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss)

        step += 1
        optimizer.learning_rate = lr_schedule(step)
        last_loss = float(loss.item())
        if step % args.log_interval == 0:
            elapsed = time.time() - start
            tokens = step * args.batch_size * args.seq_len
            print(
                f"step={step} epoch={epoch} train_bpc={last_loss / math.log(2.0):.4f} "
                f"tokens={tokens} elapsed={elapsed:.1f}s"
            )

    elapsed = time.time() - start
    val = evaluate_bpc(
        model,
        batch_size=args.eval_batch_size,
        seq_len=args.seq_len,
        split="val",
        eval_tokens=args.eval_tokens,
        cache_dir=args.cache_dir,
        small=args.small,
    )
    hard_val = evaluate_bpc(
        model,
        batch_size=args.eval_batch_size,
        seq_len=args.seq_len,
        split="hard_val",
        eval_tokens=args.eval_tokens,
        cache_dir=args.cache_dir,
        small=args.small,
    )

    commit = current_commit()
    description = (
        f"heads=2 RoPE SwiGLU emb-sqrt(dim) QK-norm clip0.5; steps={step}; elapsed={elapsed:.1f}s; "
        f"train_bpc={(last_loss or 0.0) / math.log(2.0):.4f}"
    )
    append_result(
        args.results,
        commit=commit,
        val_bpc=val["bpc"],
        hard_val_bpc=hard_val["bpc"],
        val_acc=val["acc"],
        status=args.status,
        description=description,
    )

    print(
        "final: "
        f"val_bpc={val['bpc']:.6f} hard_val_bpc={hard_val['bpc']:.6f} "
        f"val_acc={val['acc']:.6f} steps={step} elapsed={elapsed:.1f}s"
    )
    return {
        "val_bpc": val["bpc"],
        "hard_val_bpc": hard_val["bpc"],
        "val_acc": val["acc"],
        "steps": step,
        "elapsed": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Game of Life autoregressive MLX model.")
    parser.add_argument("--cache-dir", default=CACHE_DIR, help="Dataset cache directory.")
    parser.add_argument("--small", action="store_true", help="Use the small debug dataset.")
    parser.add_argument("--time-budget", type=float, default=300.0, help="Training wall-clock seconds.")
    parser.add_argument("--seq-len", type=int, default=512, help="Causal window length.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--eval-batch-size", type=int, default=32, help="Evaluation batch size.")
    parser.add_argument("--eval-tokens", type=int, default=262_144, help="Evaluation target tokens.")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed.")
    parser.add_argument("--dim", type=int, default=64, help="Transformer width.")
    parser.add_argument("--layers", type=int, default=3, help="Transformer depth.")
    parser.add_argument("--heads", type=int, default=2, help="Attention heads.")
    parser.add_argument("--mlp-ratio", type=int, default=4, help="MLP expansion ratio.")
    parser.add_argument("--lr", type=float, default=1e-3, help="AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="AdamW weight decay.")
    parser.add_argument("--log-interval", type=int, default=20, help="Training log interval.")
    parser.add_argument("--results", default="results.tsv", help="Results TSV path.")
    parser.add_argument("--status", default="baseline", help="Status value appended to results.tsv.")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
