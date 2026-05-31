"""MLX trainer — CA and Shakespeare with weight transfer."""

from __future__ import annotations

import argparse
import math
import os
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from prepare import CACHE_DIR as CA_CACHE_DIR
from prepare import evaluate_bpc as ca_evaluate
from prepare import make_dataloader as ca_loader_fn

from shakespeare import SHAKESPEARE_DIR
from shakespeare import evaluate as shk_evaluate
from shakespeare import make_loader as shk_loader_fn

from bit_text import evaluate_bpc as bit_evaluate
from bit_text import make_dataloader as bit_loader_fn


class CausalConvBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size, dilation=dilation, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.pad = dilation * (kernel_size - 1)

    def __call__(self, x: mx.array) -> mx.array:
        res = x
        x = self.norm(x)
        if self.pad > 0:
            x = mx.pad(x, [(0, 0), (self.pad, 0), (0, 0)])
        x = nn.silu(self.conv(x))
        return res + x


class BinaryCNN(nn.Module):
    def __init__(self, dim=64, kernel_size=3, num_blocks=10):
        super().__init__()
        self.dim = dim
        self.token_embedding = nn.Embedding(2, dim)
        dilations = [2**i for i in range(num_blocks)]
        self.blocks = [CausalConvBlock(dim, kernel_size, d) for d in dilations]
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)

    def __call__(self, tokens, targets=None, reduction="mean"):
        x = self.token_embedding(tokens) * math.sqrt(self.dim)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x)).squeeze(-1)
        if targets is None:
            return logits
        return nn.losses.binary_cross_entropy(logits, targets, with_logits=True, reduction=reduction)


class CharCNN(nn.Module):
    def __init__(self, vocab_size, dim=64, kernel_size=3, num_blocks=10):
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, dim)
        dilations = [2**i for i in range(num_blocks)]
        self.blocks = [CausalConvBlock(dim, kernel_size, d) for d in dilations]
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)

    def __call__(self, tokens, targets=None, reduction="mean"):
        x = self.token_embedding(tokens) * math.sqrt(self.dim)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits
        return nn.losses.cross_entropy(logits, targets, reduction=reduction)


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

    def __call__(self, x: mx.array) -> mx.array:
        batch, seq_len, dim = x.shape
        qkv = self.qkv(x)
        query, key, value = mx.split(qkv, 3, axis=-1)

        query = query.reshape(batch, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        key = key.reshape(batch, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        value = value.reshape(batch, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        query = self.q_norm(query)
        key = self.k_norm(key)
        query = self._apply_rope(query)
        key = self._apply_rope(key)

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

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attn(self.ln1(x))
        x = x + self.down(nn.silu(self.gate(x)) * self.up(x))
        return x


class BinaryTransformer(nn.Module):
    def __init__(self, seq_len: int, dim=64, layers=3, heads=2, mlp_ratio=4):
        super().__init__()
        self.dim = dim
        self.token_embedding = nn.Embedding(2, dim)
        self.blocks = [TransformerBlock(dim, heads, mlp_ratio, seq_len) for _ in range(layers)]
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)

    def __call__(self, tokens, targets=None, reduction="mean"):
        x = self.token_embedding(tokens) * math.sqrt(self.dim)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x)).squeeze(-1)
        if targets is None:
            return logits
        return nn.losses.binary_cross_entropy(logits, targets, with_logits=True, reduction=reduction)


class CharTransformer(nn.Module):
    def __init__(self, vocab_size, seq_len: int, dim=64, layers=3, heads=2, mlp_ratio=4):
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.blocks = [TransformerBlock(dim, heads, mlp_ratio, seq_len) for _ in range(layers)]
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)

    def __call__(self, tokens, targets=None, reduction="mean"):
        x = self.token_embedding(tokens) * math.sqrt(self.dim)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits
        return nn.losses.cross_entropy(logits, targets, reduction=reduction)


class DCAUpdate(nn.Module):
    def __init__(self, dim, kernel, hidden_mult=4):
        super().__init__()
        self.kernel = kernel
        self.net = nn.Sequential(
            nn.Linear(kernel * dim, hidden_mult * dim),
            nn.LayerNorm(hidden_mult * dim),
            nn.SiLU(),
            nn.Linear(hidden_mult * dim, dim),
        )

    def __call__(self, cells):
        B, L, D = cells.shape
        padded = mx.pad(cells, [(0, 0), (self.kernel - 1, 0), (0, 0)])
        neighbors = [padded[:, i:i + L] for i in range(self.kernel)]
        ctx = mx.concatenate(neighbors[::-1], axis=-1)
        return self.net(ctx)


class DCALayer(nn.Module):
    def __init__(self, dim, timesteps=4, kernel=2, hidden_mult=4):
        super().__init__()
        self.timesteps = timesteps
        self.update_fn = DCAUpdate(dim, kernel, hidden_mult)
        self.norm = nn.LayerNorm(dim)

    def __call__(self, x):
        cells = self.norm(x)
        for _ in range(self.timesteps):
            cells = cells + self.update_fn(cells)
        return cells


class BinaryDCA(nn.Module):
    def __init__(self, dim=64, n_layers=4, timesteps=4, kernel=2, hidden_mult=4):
        super().__init__()
        self.dim = dim
        self.token_embedding = nn.Embedding(2, dim)
        self.layers = [DCALayer(dim, timesteps, kernel, hidden_mult) for _ in range(n_layers)]
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)

    def __call__(self, tokens, targets=None, reduction="mean"):
        x = self.token_embedding(tokens) * math.sqrt(self.dim)
        for layer in self.layers:
            x = x + layer(x)
        logits = self.head(self.ln_f(x)).squeeze(-1)
        if targets is None:
            return logits
        return nn.losses.binary_cross_entropy(logits, targets, with_logits=True, reduction=reduction)


class CharDCA(nn.Module):
    def __init__(self, vocab_size, dim=64, n_layers=4, timesteps=4, kernel=2, hidden_mult=4):
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.layers = [DCALayer(dim, timesteps, kernel, hidden_mult) for _ in range(n_layers)]
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)

    def __call__(self, tokens, targets=None, reduction="mean"):
        x = self.token_embedding(tokens) * math.sqrt(self.dim)
        for layer in self.layers:
            x = x + layer(x)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits
        return nn.losses.cross_entropy(logits, targets, reduction=reduction)


class CharHybrid(nn.Module):
    def __init__(self, vocab_size, seq_len, dim=64, n_dca=3, timesteps=3,
                 kernel=2, hidden_mult=4, n_attn=1, heads=2, mlp_ratio=4):
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.dca_layers = [DCALayer(dim, timesteps, kernel, hidden_mult) for _ in range(n_dca)]
        self.attn_layers = [TransformerBlock(dim, heads, mlp_ratio, seq_len) for _ in range(n_attn)]
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)

    def __call__(self, tokens, targets=None, reduction="mean"):
        x = self.token_embedding(tokens) * math.sqrt(self.dim)
        for layer in self.dca_layers:
            x = x + layer(x)
        for layer in self.attn_layers:
            x = x + layer(x)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits
        return nn.losses.cross_entropy(logits, targets, reduction=reduction)


class CharInterleaved(nn.Module):
    def __init__(self, vocab_size, seq_len, dim=64, n_dca=3, timesteps=3,
                 kernel=2, hidden_mult=4, n_attn=3, heads=2, mlp_ratio=4):
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab_size
        self.n_dca = n_dca
        self.n_attn = n_attn
        self.token_embedding = nn.Embedding(vocab_size, dim)
        for i in range(n_dca):
            setattr(self, f"dca_{i}", DCALayer(dim, timesteps, kernel, hidden_mult))
        for i in range(n_attn):
            setattr(self, f"attn_{i}", TransformerBlock(dim, heads, mlp_ratio, seq_len))
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)

    def __call__(self, tokens, targets=None, reduction="mean"):
        x = self.token_embedding(tokens) * math.sqrt(self.dim)
        for i in range(max(self.n_dca, self.n_attn)):
            if i < self.n_dca:
                x = x + getattr(self, f"dca_{i}")(x)
            if i < self.n_attn:
                x = x + getattr(self, f"attn_{i}")(x)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits
        return nn.losses.cross_entropy(logits, targets, reduction=reduction)


def param_count(model):
    return sum(v.size for _, v in tree_flatten(model.parameters()))


def transfer_ca_to_char(ca_model, char_model):
    ca_params = dict(tree_flatten(ca_model.parameters()))
    char_flat = dict(tree_flatten(char_model.parameters()))
    copied = 0
    skipped = 0
    for k in char_flat:
        if k in ca_params and ca_params[k].shape == char_flat[k].shape:
            char_flat[k] = ca_params[k]
            copied += 1
        else:
            skipped += 1
    print(f"weight transfer: {copied} layers copied, {skipped} skipped (embed/head)")
    char_model.update(tree_unflatten(list(char_flat.items())))


def train(args):
    mx.random.seed(args.seed)

    if args.task in ("ca", "bit_text"):
        if args.arch == "cnn":
            model = BinaryCNN(dim=args.dim, kernel_size=args.kernel_size, num_blocks=args.num_blocks)
        elif args.arch == "transformer":
            model = BinaryTransformer(seq_len=args.seq_len, dim=args.dim, layers=args.num_blocks,
                                      heads=args.heads, mlp_ratio=args.mlp_ratio)
        elif args.arch == "dca":
            model = BinaryDCA(dim=args.dim, n_layers=args.num_blocks, timesteps=args.timesteps,
                              kernel=args.dca_kernel, hidden_mult=args.hidden_mult)
        else:
            raise ValueError(f"arch={args.arch} not supported for task={args.task}")
        evaluate_fn = ca_evaluate if args.task == "ca" else bit_evaluate
        cache_dir = args.cache_dir or (CA_CACHE_DIR if args.task == "ca" else SHAKESPEARE_DIR)
        vocab_size = 2
    elif args.task == "shakespeare":
        loader = shk_loader_fn("train", batch_size=1, seq_len=64, seed=args.seed, cache_dir=SHAKESPEARE_DIR)
        if args.arch == "cnn":
            model = CharCNN(vocab_size=loader.vocab_size, dim=args.dim,
                            kernel_size=args.kernel_size, num_blocks=args.num_blocks)
        elif args.arch == "transformer":
            model = CharTransformer(vocab_size=loader.vocab_size, seq_len=args.seq_len,
                                    dim=args.dim, layers=args.num_blocks,
                                    heads=args.heads, mlp_ratio=args.mlp_ratio)
        elif args.arch == "hybrid":
            model = CharHybrid(vocab_size=loader.vocab_size, seq_len=args.seq_len,
                               dim=args.dim, n_dca=args.n_dca, timesteps=args.timesteps,
                               kernel=args.dca_kernel, hidden_mult=args.hidden_mult,
                               n_attn=args.n_attn, heads=args.heads, mlp_ratio=args.mlp_ratio)
        elif args.arch == "dca":
            model = CharDCA(vocab_size=loader.vocab_size, dim=args.dim, n_layers=args.num_blocks,
                            timesteps=args.timesteps, kernel=args.dca_kernel,
                            hidden_mult=args.hidden_mult)
        elif args.arch == "interleaved":
            model = CharInterleaved(vocab_size=loader.vocab_size, seq_len=args.seq_len,
                                    dim=args.dim, n_dca=args.n_dca, timesteps=args.timesteps,
                                    kernel=args.dca_kernel, hidden_mult=args.hidden_mult,
                                    n_attn=args.n_attn, heads=args.heads, mlp_ratio=args.mlp_ratio)
        else:
            raise ValueError(f"unknown arch: {args.arch}")
        make_loader = shk_loader_fn
        evaluate_fn = shk_evaluate
        cache_dir = SHAKESPEARE_DIR
        vocab_size = loader.vocab_size
        if args.load:
            if args.arch == "cnn":
                ca_model = BinaryCNN(dim=args.dim, kernel_size=args.kernel_size, num_blocks=args.num_blocks)
            elif args.arch == "transformer":
                ca_model = BinaryTransformer(seq_len=args.seq_len, dim=args.dim, layers=args.num_blocks,
                                             heads=args.heads, mlp_ratio=args.mlp_ratio)
            elif args.arch == "dca":
                ca_model = BinaryDCA(dim=args.dim, n_layers=args.num_blocks, timesteps=args.timesteps,
                                     kernel=args.dca_kernel, hidden_mult=args.hidden_mult)
            else:
                raise ValueError(f"load not supported for arch={args.arch}")
            ca_params = mx.load(args.load)
            ca_model.update(tree_unflatten(list(ca_params.items())))
            transfer_ca_to_char(ca_model, model)
    else:
        raise ValueError(f"unknown task: {args.task}")

    frozen_param_keys: set[str] = set()
    if args.freeze and args.task == "shakespeare" and args.load:
        all_flat = tree_flatten(model.parameters())
        frozen_param_keys = {k for k, _ in all_flat if k.startswith("blocks.")}
        frozen_size = sum(v.size for k, v in all_flat if k.startswith("blocks."))
        trainable_size = sum(v.size for k, v in all_flat if not k.startswith("blocks."))
        print(f"freeze: blocks frozen ({frozen_size}), trainable={trainable_size}")

    opt = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)
    lr_init, lr_final = args.lr, args.lr * 0.1
    warmup = 200
    total_steps = int(args.time_budget * 5500 / 300)

    def lr_sched(s):
        if s < warmup:
            return lr_init * (s / warmup)
        p = (s - warmup) / max(1, total_steps - warmup)
        return lr_final + (lr_init - lr_final) * 0.5 * (1 + math.cos(math.pi * min(1, p)))

    if args.task == "ca":
        train_loader = ca_loader_fn("train", batch_size=args.batch_size, seq_len=args.seq_len,
                                    cache_dir=cache_dir, small=args.small, seed=args.seed)
    elif args.task == "bit_text":
        train_loader = bit_loader_fn("train", batch_size=args.batch_size, seq_len=args.seq_len,
                                     seed=args.seed, cache_dir=cache_dir)
    else:
        train_loader = shk_loader_fn("train", batch_size=args.batch_size, seq_len=args.seq_len,
                                     seed=args.seed, cache_dir=cache_dir)

    def loss_fn(m, inp, tgt):
        return m(inp, tgt, reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    start = time.time()
    step = 0
    last_loss = None

    extra = f"kernel={args.kernel_size}" if args.arch == "cnn" else ""
    if args.arch == "dca":
        extra = f"timesteps={args.timesteps} dca_kernel={args.dca_kernel} hidden_mult={args.hidden_mult}"
    if args.arch == "hybrid":
        extra = f"n_dca={args.n_dca} n_attn={args.n_attn} timesteps={args.timesteps} dca_kernel={args.dca_kernel}"
    if args.arch == "interleaved":
        extra = f"n_dca={args.n_dca} n_attn={args.n_attn} timesteps={args.timesteps} dca_kernel={args.dca_kernel}"
    print(f"task={args.task} arch={args.arch} seq_len={args.seq_len} batch_size={args.batch_size} "
          f"dim={args.dim} blocks={args.num_blocks} {extra} "
          f"vocab={vocab_size} params={param_count(model)} seed={args.seed} "
          f"{'loaded=' + args.load if args.load else ''}")

    while step == 0 or time.time() - start < args.time_budget:
        inp, tgt, epoch = next(train_loader)
        loss, grads = loss_and_grad(model, inp, tgt)
        if frozen_param_keys:
            flat_grads = tree_flatten(grads)
            flat_grads = [(k, mx.zeros_like(v) if k in frozen_param_keys else v) for k, v in flat_grads]
            grads = tree_unflatten(flat_grads)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)
        step += 1
        opt.learning_rate = lr_sched(step)
        last_loss = float(loss.item())
        if step % args.log_interval == 0:
            elapsed = time.time() - start
            tok = step * args.batch_size * args.seq_len
            print(f"step={step} epoch={epoch} train_bpc={last_loss / math.log(2):.4f} "
                  f"tokens={tok} elapsed={elapsed:.1f}s")

    elapsed = time.time() - start
    val = evaluate_fn(model, batch_size=args.eval_batch_size, seq_len=args.seq_len,
                      split="val", eval_tokens=args.eval_tokens, cache_dir=cache_dir)

    if args.save:
        mx.save_safetensors(args.save, dict(tree_flatten(model.parameters())))
        print(f"saved weights to {args.save}")

    desc = (f"task={args.task} dim={args.dim} blocks={args.num_blocks} "
            f"seq_len={args.seq_len} {'load=' + args.load + ' ' if args.load else ''}"
            f"steps={step} train_bpc={last_loss / math.log(2):.4f}")
    print(f"final: task={args.task} val_bpc={val['bpc']:.6f} steps={step} elapsed={elapsed:.1f}s")
    return {"val_bpc": val["bpc"], "steps": step, "elapsed": elapsed}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="ca", choices=["ca", "shakespeare", "bit_text"])
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--small", action="store_true")
    p.add_argument("--time-budget", type=float, default=300.0)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=1)
    p.add_argument("--eval-tokens", type=int, default=262144)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--num-blocks", type=int, default=10)
    p.add_argument("--n-dca", type=int, default=3, help="DCA layers in hybrid")
    p.add_argument("--n-attn", type=int, default=1, help="Attention layers in hybrid")
    p.add_argument("--kernel-size", type=int, default=3)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--timesteps", type=int, default=4, help="DCA timesteps per layer")
    p.add_argument("--hidden-mult", type=int, default=4, help="DCA hidden multiplier")
    p.add_argument("--dca-kernel", type=int, default=2, help="DCA update kernel width")
    p.add_argument("--arch", default="cnn", choices=["cnn", "transformer", "dca", "hybrid", "interleaved"])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--save", default=None, help="Save weights to path")
    p.add_argument("--load", default=None, help="Load CA weights from path")
    p.add_argument("--freeze", action="store_true", help="Freeze conv blocks during fine-tuning")
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
