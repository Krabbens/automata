"""N-gram frontend + windowed attention + persistent memory."""
from __future__ import annotations
import argparse, math, time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from shakespeare import make_loader as shk_loader_fn, evaluate as shk_evaluate


class WindowedAttention(nn.Module):
    def __init__(self, dim, n_heads=4, max_seq_len=512, window=32):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.window = window
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm, self.k_norm = nn.LayerNorm(self.head_dim), nn.LayerNorm(self.head_dim)
        freqs = 1.0 / (10000.0 ** (mx.arange(0, self.head_dim, 2, dtype=mx.float32) / self.head_dim))
        self._freqs = mx.outer(mx.arange(max_seq_len, dtype=mx.float32), freqs)
    def _rope(self, x):
        B, H, L, D = x.shape; f = self._freqs[:L].reshape(1, 1, L, -1)
        xp = x.reshape(B, H, L, -1, 2); c, s = mx.cos(f), mx.sin(f)
        xr = mx.stack([xp[..., 0]*c - xp[..., 1]*s, xp[..., 0]*s + xp[..., 1]*c], -1)
        return xr.reshape(B, H, L, D)
    def __call__(self, x):
        B, L, D = x.shape
        q, k, v = mx.split(self.qkv(x), 3, -1)
        q = q.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        q, k = self.q_norm(q), self.k_norm(k); q, k = self._rope(q), self._rope(k)
        s = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(self.head_dim)
        if self.window < L:
            r = mx.arange(L)[:, None] - mx.arange(L)[None, :]
            s = mx.where((r >= 0) & (r < self.window), s, -float('inf'))
        else:
            s = mx.where(mx.triu(mx.ones((L, L), dtype=mx.bool_), k=1), -float('inf'), s)
        return self.proj((mx.softmax(s, -1) @ v).transpose(0, 2, 1, 3).reshape(B, L, D))


class CrossAttention(nn.Module):
    def __init__(self, dim, n_heads=4):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.q = nn.Linear(dim, dim, False)
        self.kv = nn.Linear(dim, 2 * dim, False)
        self.proj = nn.Linear(dim, dim, False)
    def __call__(self, qx, kvx):
        B, Lq, D = qx.shape; _, Lkv, _ = kvx.shape
        q = self.q(qx).reshape(B, Lq, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.kv(kvx).reshape(B, Lkv, self.n_heads, 2 * self.head_dim).transpose(0, 2, 1, 3)
        k, v = mx.split(k, 2, -1)
        s = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(self.head_dim)
        return self.proj((mx.softmax(s, -1) @ v).transpose(0, 2, 1, 3).reshape(B, Lq, D))


class InputDepPersistent(nn.Module):
    def __init__(self, dim, n_slots=8):
        super().__init__()
        self.n_slots = n_slots
        self.net = nn.Sequential(nn.Linear(2*dim, dim), nn.SiLU(), nn.Linear(dim, n_slots*dim))
    def __call__(self, x):
        B, L, D = x.shape
        ctx = mx.concatenate([x.mean(1), mx.max(x, 1)], -1)
        return self.net(ctx).reshape(B, self.n_slots, D)


class FFN(nn.Module):
    def __init__(self, dim, mlp_ratio=4):
        super().__init__()
        f = mlp_ratio * dim
        self.gate, self.up, self.down = nn.Linear(dim, f, False), nn.Linear(dim, f, False), nn.Linear(f, dim, False)
    def __call__(self, x):
        return self.down(nn.silu(self.gate(x)) * self.up(x))


class AttnBlock(nn.Module):
    def __init__(self, dim, n_heads, seq_len, window, n_persistent=0, memory_mode=None, mlp_ratio=4):
        super().__init__()
        self.n_persistent = n_persistent
        if n_persistent > 0 and memory_mode == "static":
            self.slots = nn.Embedding(n_persistent, dim)
            self.cross_attn = CrossAttention(dim, n_heads)
        elif n_persistent > 0 and memory_mode == "inputdep":
            self.gen = InputDepPersistent(dim, n_persistent)
            self.cross_attn = CrossAttention(dim, n_heads)
        self.ln1 = nn.LayerNorm(dim)
        self.self_attn = WindowedAttention(dim, n_heads, seq_len, window)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = FFN(dim, mlp_ratio)
    def __call__(self, x):
        B, L, D = x.shape
        y = self.self_attn(self.ln1(x))
        if self.n_persistent > 0:
            xn = self.ln1(x)
            if hasattr(self, 'slots'):
                slots = mx.broadcast_to(self.slots.weight[None], (B, self.n_persistent, D))
            else:
                slots = self.gen(xn)
            y = y + self.cross_attn(xn, slots)
        return x + y + self.ffn(self.ln2(x))


class NgramFrontend(nn.Module):
    """Char embedding + n-gram convolutional features (channels_last)."""
    def __init__(self, vocab_size, dim, ngram=2):
        super().__init__()
        self.ngram = ngram
        self.char_embed = nn.Embedding(vocab_size, dim)
        if ngram > 1:
            self.ngram_conv = nn.Conv1d(dim, dim, kernel_size=ngram, bias=False)
    def __call__(self, tokens):
        x = self.char_embed(tokens)  # (B, L, D) — channels_last for Conv1d
        if self.ngram > 1:
            xp = mx.pad(x, [(0,0), (self.ngram-1, 0), (0,0)])
            ngram = self.ngram_conv(xp)
            x = x + ngram
        return x * math.sqrt(x.shape[-1])


class NgramLM(nn.Module):
    def __init__(self, vocab_size, seq_len=512, dim=64, n_layers=4, n_heads=4,
                 mlp_ratio=4, attn_window=32, n_persistent=0, persistent_last=False,
                 memory_mode="static", ngram=2):
        super().__init__()
        self.dim = dim
        self.frontend = NgramFrontend(vocab_size, dim, ngram)
        self.blocks = []
        for i in range(n_layers):
            np = n_persistent if not persistent_last or i == n_layers - 1 else 0
            self.blocks.append(AttnBlock(dim, n_heads, seq_len, attn_window, np, memory_mode, mlp_ratio))
        self.ln_f, self.head = nn.LayerNorm(dim), nn.Linear(dim, vocab_size)
    def __call__(self, tokens, targets=None, reduction="mean"):
        x = self.frontend(tokens)
        for b in self.blocks: x = b(x)
        logits = self.head(self.ln_f(x))
        if targets is None: return logits
        return nn.losses.cross_entropy(logits[:, :-1], targets[:, :-1], reduction=reduction)


def train(args):
    import warnings; warnings.filterwarnings("ignore")
    mx.random.seed(args.seed)
    loader = shk_loader_fn("train", 1, 64, args.seed)
    model = NgramLM(loader.vocab_size, args.seq_len, args.dim, args.n_layers, args.n_heads,
                    args.mlp_ratio, args.attn_window, args.n_persistent, args.persistent_last,
                    args.memory_mode, args.ngram)
    p = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"NgramLM N={args.ngram} dim={args.dim} "
          f"L={args.n_layers} slots={args.n_persistent}({args.memory_mode}) params={p}")

    opt = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)
    def lr_sched(s):
        if s < 200: return args.lr * s / 200
        p = (s - 200) / max(1, int(args.time_budget * 5500 / 300) - 200)
        return args.lr * 0.1 + args.lr * 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, p)))

    loader = shk_loader_fn("train", args.batch_size, args.seq_len, args.seed)
    lg = nn.value_and_grad(model, lambda m, i, t: m(i, t, "mean"))
    start, step = time.time(), 0
    while step == 0 or time.time() - start < args.time_budget:
        inp, tgt, epoch = next(loader)
        loss, grads = lg(model, inp, tgt)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads); mx.eval(model.parameters(), opt.state, loss)
        step += 1; opt.learning_rate = lr_sched(step)
        if step % 20 == 0:
            print(f"step={step} loss={float(loss):.4f} elapsed={time.time()-start:.1f}s")
    val = shk_evaluate(model, args.batch_size, args.seq_len, "val")
    print(f"final: steps={step} val_bpc={val['bpc']:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ngram", type=int, default=2)

    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--attn-window", type=int, default=32)
    p.add_argument("--n-persistent", type=int, default=0)
    p.add_argument("--persistent-last", action="store_true")
    p.add_argument("--memory-mode", default="static", choices=["static", "inputdep"])
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--time-budget", type=float, default=300)
    p.add_argument("--seed", type=int, default=1337)
    train(p.parse_args())
