"""Universal Transformer: weight-tied layers with iterative refinement on ClimbMix."""
from __future__ import annotations
import argparse, math, time, os
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten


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


class UniversalBlock(nn.Module):
    """Single block, applied N times with time-step embeddings."""
    def __init__(self, dim, n_heads, max_seq_len, window, mlp_ratio=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.self_attn = WindowedAttention(dim, n_heads, max_seq_len, window)
        self.ln2 = nn.LayerNorm(dim)
        f = mlp_ratio * dim
        self.gate, self.up, self.down = nn.Linear(dim, f, False), nn.Linear(dim, f, False), nn.Linear(f, dim, False)
    def ffn(self, x):
        return self.down(nn.silu(self.gate(x)) * self.up(x))
    def __call__(self, x):
        return x + self.self_attn(self.ln1(x)) + self.ffn(self.ln2(x))


class CrossAttention(nn.Module):
    def __init__(self, dim, n_heads=4):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.q = nn.Linear(dim, dim, False)
        self.kv = nn.Linear(dim, 2 * dim, False)
        self.proj = nn.Linear(dim, dim, False)
    def __call__(self, qx, kvx):
        B, Lq, D = qx.shape
        q = self.q(qx).reshape(B, Lq, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.kv(kvx).reshape(B, -1, self.n_heads, 2 * self.head_dim).transpose(0, 2, 1, 3)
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


class UniversalTransformer(nn.Module):
    """Universal Transformer with weight-tied blocks, time-step embeddings, and optional persistent memory."""
    def __init__(self, vocab_size, seq_len=512, dim=64, n_heads=4, mlp_ratio=4,
                 attn_window=32, n_iters=4, n_persistent=0):
        super().__init__()
        self.n_iters = n_iters
        self.token_embedding = nn.Embedding(vocab_size, dim)
        # Per-iteration learned time-step embedding
        self.time_emb = nn.Embedding(n_iters, dim)
        # Weight-tied block
        self.block = UniversalBlock(dim, n_heads, seq_len, attn_window, mlp_ratio)
        self.n_persistent = n_persistent
        if n_persistent > 0:
            self.gen = InputDepPersistent(dim, n_persistent)
            self.cross_attn = CrossAttention(dim, n_heads)
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)

    def __call__(self, tokens, targets=None, reduction="mean"):
        B, L = tokens.shape
        x = self.token_embedding(tokens) * math.sqrt(64)
        for t in range(self.n_iters):
            h = self.block(x + self.time_emb(mx.full((B, L), t, dtype=mx.int32)))
            if t == self.n_iters - 1 and self.n_persistent > 0:
                h = self.cross_attn(self.block.ln1(x + self.time_emb(mx.full((B, L), t, dtype=mx.int32))),
                                    self.gen(x))
            x = x + h
        logits = self.head(self.ln_f(x))
        if targets is None: return logits
        return nn.losses.cross_entropy(logits[:, :-1], targets[:, :-1], reduction=reduction)


def load_text(path, max_chars=None):
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        text = f.read(max_chars) if max_chars else f.read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    return text, stoi, len(chars)


def train(args):
    import warnings; warnings.filterwarnings("ignore")
    mx.random.seed(args.seed)

    t_start = time.time()
    sz = min(os.path.getsize(args.data_path), args.max_data_bytes)
    data_str, stoi, V = load_text(args.data_path, sz)
    print(f"data: {len(data_str)} chars, vocab={V}, {time.time()-t_start:.1f}s")

    data = mx.array([stoi[c] for c in data_str], dtype=mx.int32)
    n = len(data); split = int(n * 0.9)
    train_data, val_data = data[:split], data[split:]

    model = UniversalTransformer(V, args.seq_len, args.dim, args.n_heads,
                                 args.mlp_ratio, args.attn_window, args.n_iters,
                                 args.n_persistent)
    p = sum(v.size for _, v in tree_flatten(model.parameters()))
    # Effective params if layers were unrolled (for comparison)
    unrolled = p + (args.n_iters - 1) * sum(
        v.size for _, v in tree_flatten(model.block.parameters()))
    print(f"UT dim={args.dim} H={args.n_heads} iters={args.n_iters} W={args.attn_window} "
          f"slots={args.n_persistent} params={p} (unrolled={unrolled})")

    opt = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, int(args.time_budget * 4000 / 300))

    def lr_sched(s):
        warmup = 200
        if s < warmup: return args.lr * s / warmup
        pct = (s - warmup) / (total_steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, pct))))

    def get_batch():
        idx = mx.random.randint(0, len(train_data) - args.seq_len - 1, (args.batch_size,))
        batch = mx.stack([train_data[i:i + args.seq_len + 1] for i in idx.tolist()])
        return batch[:, :-1], batch[:, 1:]

    lg = nn.value_and_grad(model, lambda m, i, t: m(i, t, "mean"))
    start, step = time.time(), 0
    while time.time() - start < args.time_budget:
        inp, tgt = get_batch()
        loss, grads = lg(model, inp, tgt)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads); mx.eval(model.parameters(), opt.state, loss)
        step += 1; opt.learning_rate = lr_sched(step)
        if step % 25 == 0:
            print(f"step={step} loss={float(loss):.4f} tok={step*args.batch_size*args.seq_len/1e6:.1f}M "
                  f"elapsed={time.time()-start:.1f}s", flush=True)

    val_loss = 0.0; val_count = 0
    for _ in range(50):
        idx = mx.random.randint(0, len(val_data) - args.seq_len - 1, (args.batch_size,))
        batch = mx.stack([val_data[i:i + args.seq_len + 1] for i in idx.tolist()])
        logits = model(batch[:, :-1])
        loss = nn.losses.cross_entropy(logits, batch[:, 1:], reduction="mean")
        mx.eval(loss)
        vloss = float(loss.item())
        val_loss += vloss * 100; val_count += 100
    val_bpc = val_loss / (math.log(2) * val_count) if val_count > 0 else 0
    print(f"final: steps={step} val_loss={val_loss/val_count:.4f} val_bpc={val_bpc:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-path", default="/tmp/climbmix_c6.txt")
    p.add_argument("--max-data-bytes", type=int, default=200_000_000)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=16)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--attn-window", type=int, default=32)
    p.add_argument("--n-iters", type=int, default=4)
    p.add_argument("--n-persistent", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--time-budget", type=float, default=300)
    p.add_argument("--seed", type=int, default=1337)
    train(p.parse_args())
