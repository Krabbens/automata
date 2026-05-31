"""ClimbMix with GQA + MoE — efficient scaling via grouped query attn + sparse FFN."""
from __future__ import annotations
import argparse, math, time, os
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np


class GQA(nn.Module):
    """Grouped Query Attention with RoPE, causal mask, optional window."""
    def __init__(self, dim, n_heads=16, n_kv_heads=4, max_seq_len=512, window=32):
        super().__init__()
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.head_dim = dim // n_heads
        self.window = window
        self.groups = n_heads // n_kv_heads

        self.q_proj = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(n_heads * self.head_dim, dim, bias=False)

        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)

        freqs = 1.0 / (10000.0 ** (mx.arange(0, self.head_dim, 2, dtype=mx.float32) / self.head_dim))
        self._freqs = mx.outer(mx.arange(max_seq_len, dtype=mx.float32), freqs)

    def _rope(self, x):
        B, H, L, D = x.shape
        f = self._freqs[:L].reshape(1, 1, L, -1)
        xp = x.reshape(B, H, L, -1, 2)
        c, s = mx.cos(f), mx.sin(f)
        xr = mx.stack([xp[..., 0]*c - xp[..., 1]*s, xp[..., 0]*s + xp[..., 1]*c], -1)
        return xr.reshape(B, H, L, D)

    def __call__(self, x):
        B, L, D = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q, k = self.q_norm(q), self.k_norm(k)
        q, k = self._rope(q), self._rope(k)

        # Expand KV heads to match Q heads
        k = mx.repeat(k, self.groups, axis=1)
        v = mx.repeat(v, self.groups, axis=1)

        s = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(self.head_dim)
        if self.window and self.window < L:
            r = mx.arange(L)[:, None] - mx.arange(L)[None, :]
            s = mx.where((r >= 0) & (r < self.window), s, -float('inf'))
        else:
            s = mx.where(mx.triu(mx.ones((L, L), dtype=mx.bool_), k=1), -float('inf'), s)

        return self.out_proj((mx.softmax(s, -1) @ v).transpose(0, 2, 1, 3).reshape(B, L, D))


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


class MoE(nn.Module):
    """Mixture of Experts via stacked einsum. All experts computed, weighted by soft routing."""
    def __init__(self, dim, hidden_dim, n_experts=8):
        super().__init__()
        self.n_experts = n_experts
        self.router = nn.Linear(dim, n_experts, bias=False)
        self.gate_w = mx.random.uniform(-0.1, 0.1, (n_experts, dim, hidden_dim))
        self.gate_b = mx.zeros((n_experts, hidden_dim))
        self.up_w = mx.random.uniform(-0.1, 0.1, (n_experts, dim, hidden_dim))
        self.up_b = mx.zeros((n_experts, hidden_dim))
        self.down_w = mx.random.uniform(-0.1, 0.1, (n_experts, hidden_dim, dim))
        self.down_b = mx.zeros((n_experts, dim))

    def __call__(self, x):
        B, L, D = x.shape
        E = self.n_experts
        routing = mx.softmax(self.router(x), -1)  # (B, L, E)

        # Compute all expert gate/up outputs via einsum
        # x: (B, L, D), gate_w: (E, D, H) → (B, L, E, H)
        g = mx.einsum('bld,edh->bleh', x, self.gate_w) + self.gate_b.reshape(1, 1, E, -1)
        u = mx.einsum('bld,edh->bleh', x, self.up_w) + self.up_b.reshape(1, 1, E, -1)
        h = nn.silu(g) * u  # (B, L, E, H)

        # Per-expert down projection: (B, L, E, D)
        out_per = mx.einsum('bleh,ehd->bled', h, self.down_w) + self.down_b.reshape(1, 1, E, -1)

        # Combine with routing: (B, L, E, D) × (B, L, E, 1) → (B, L, D)
        return (out_per * routing[:, :, :, None]).sum(-2)


class AttnBlock(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads, max_seq_len, window,
                 mlp_ratio=4, n_experts=0, n_persistent=0):
        super().__init__()
        self.n_persistent = n_persistent
        if n_persistent > 0:
            self.gen = InputDepPersistent(dim, n_persistent)
            self.cross_attn = CrossAttention(dim, n_heads if n_kv_heads > n_heads else n_heads)
        self.ln1 = nn.LayerNorm(dim)
        self.self_attn = GQA(dim, n_heads, n_kv_heads, max_seq_len, window)
        self.ln2 = nn.LayerNorm(dim)
        if n_experts > 0:
            self.ffn = MoE(dim, mlp_ratio * dim, n_experts)
        else:
            f = mlp_ratio * dim
            self.gate, self.up, self.down = nn.Linear(dim, f, False), nn.Linear(dim, f, False), nn.Linear(f, dim, False)

    def ffn_dense(self, x):
        return self.down(nn.silu(self.gate(x)) * self.up(x))

    def __call__(self, x):
        B, L, D = x.shape
        xn = self.ln1(x)
        y = self.self_attn(xn)
        if self.n_persistent > 0:
            y = y + self.cross_attn(xn, self.gen(xn))
        x = x + y
        if hasattr(self, 'ffn') and self.ffn is not None:
            x = x + self.ffn(self.ln2(x))
        else:
            x = x + self.ffn_dense(self.ln2(x))
        return x


class ClimbLM(nn.Module):
    def __init__(self, vocab_size, seq_len=512, dim=64, n_layers=4, n_heads=4,
                 n_kv_heads=None, mlp_ratio=4, attn_window=32, n_experts=0,
                 n_persistent=0):
        super().__init__()
        if n_kv_heads is None: n_kv_heads = n_heads
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.blocks = [
            AttnBlock(dim, n_heads, n_kv_heads, seq_len, attn_window,
                      mlp_ratio, n_experts,
                      n_persistent if i == n_layers - 1 else 0)
            for i in range(n_layers)
        ]
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)

    def __call__(self, tokens, targets=None, reduction="mean"):
        x = self.token_embedding(tokens) * math.sqrt(tokens.shape[-1] ** 0.5)
        for b in self.blocks: x = b(x)
        logits = self.head(self.ln_f(x))
        if targets is None: return logits
        return nn.losses.cross_entropy(logits[:, :-1], targets[:, :-1], reduction=reduction)


def load_text(path, max_bytes):
    """Load & tokenize; cache as .npy for fast reload."""
    cache_dir = "/tmp/climbmix_cache"
    os.makedirs(cache_dir, exist_ok=True)
    cache_key = f"{os.path.basename(path)}.{max_bytes}"
    npy_path = f"{cache_dir}/{cache_key}.npy"
    meta_path = f"{cache_dir}/{cache_key}.pkl"

    if os.path.exists(npy_path) and os.path.exists(meta_path):
        import pickle
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)
        data = np.load(npy_path)
        return data, meta['stoi'], meta['itos'], meta['V']

    sz = os.path.getsize(path)
    maxb = min(sz, max_bytes)  # max bytes to read

    # Pass 1: stream-build full char set
    chars = set()
    with open(path, 'rb') as f:
        remaining = maxb
        while remaining > 0:
            b = f.read(min(10_000_000, remaining))
            if not b: break
            chars.update(b.decode('utf-8', errors='replace'))
            remaining -= len(b)
    chars = sorted(chars)
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    V = len(chars)

    # Pass 2: tokenize in chunks
    chunks = []
    with open(path, 'rb') as f:
        remaining = maxb
        while remaining > 0:
            b = f.read(min(10_000_000, remaining))
            if not b: break
            idx = np.array([stoi[c] for c in b.decode('utf-8', errors='replace')], dtype=np.int32)
            chunks.append(idx)
            remaining -= len(b)

    data_np = np.concatenate(chunks)
    np.save(npy_path, data_np)

    import pickle
    with open(meta_path, 'wb') as f:
        pickle.dump({'V': V, 'stoi': stoi, 'itos': itos}, f)

    return data_np, stoi, itos, V


def train(args):
    import warnings; warnings.filterwarnings("ignore")
    mx.random.seed(args.seed)

    t_start = time.time()
    print(f"loading {args.data_path}...", end=' ', flush=True)
    data_np, stoi, itos, V = load_text(args.data_path, args.max_data_bytes)
    n = len(data_np)
    split = int(n * 0.9)
    train_data, val_data = data_np[:split], data_np[split:]
    print(f"loaded: {n} chars (train={len(train_data)}) vocab={V} {time.time()-t_start:.1f}s")

    model = ClimbLM(V, args.seq_len, args.dim, args.n_layers, args.n_heads,
                    args.n_kv_heads, args.mlp_ratio, args.attn_window,
                    args.n_experts, args.n_persistent)
    p = sum(v.size for _, v in tree_flatten(model.parameters()))
    nk = args.n_kv_heads if args.n_kv_heads != args.n_heads else "full"
    print(f"ClimbLM dim={args.dim} L={args.n_layers} H={args.n_heads} "
          f"KV={nk} W={args.attn_window} experts={args.n_experts} "
          f"slots={args.n_persistent} params={p}")

    opt = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, int(args.time_budget * 4000 / 300))

    def lr_sched(s):
        warmup = 200
        if s < warmup: return args.lr * s / warmup
        pct = (s - warmup) / (total_steps - warmup)
        coeff = 0.5 * (1 + math.cos(math.pi * min(1, pct)))
        return args.lr * 0.1 + args.lr * 0.9 * coeff

    def get_batch():
        idx = np.random.randint(0, len(train_data) - args.seq_len - 1, size=(args.batch_size,))
        batch = np.stack([train_data[i:i + args.seq_len + 1] for i in idx])
        return mx.array(batch[:, :-1]), mx.array(batch[:, 1:])

    lg = nn.value_and_grad(model, lambda m, i, t: m(i, t, "mean"))
    start, step = time.time(), 0
    while time.time() - start < args.time_budget:
        inp, tgt = get_batch()
        loss, grads = lg(model, inp, tgt)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads); mx.eval(model.parameters(), opt.state, loss)
        step += 1; opt.learning_rate = lr_sched(step)
        if step % 25 == 0:
            tok = step * args.batch_size * args.seq_len
            print(f"step={step} loss={float(loss):.4f} tok={tok/1e6:.1f}M "
                  f"elapsed={time.time()-start:.1f}s", flush=True)

    # Validation
    val_loss = 0.0; val_count = 0
    for _ in range(50):
        idx = np.random.randint(0, len(val_data) - args.seq_len - 1, size=(args.batch_size,))
        b = np.stack([val_data[i:i + args.seq_len + 1] for i in idx])
        inp, tgt = mx.array(b[:, :-1]), mx.array(b[:, 1:])
        logits = model(inp)
        loss = nn.losses.cross_entropy(logits, tgt, reduction="mean")
        mx.eval(loss)
        vloss = float(loss.item())
        val_loss += vloss * 100
        val_count += 100
    val_bpc = val_loss / (math.log(2) * val_count) if val_count > 0 else 0
    print(f"final: steps={step} val_loss={val_loss/val_count:.4f} val_bpc={val_bpc:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-path", default="/tmp/climbmix_c6.txt")
    p.add_argument("--max-data-bytes", type=int, default=200_000_000)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=16)
    p.add_argument("--n-kv-heads", type=int, default=None)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--attn-window", type=int, default=32)
    p.add_argument("--n-experts", type=int, default=0)
    p.add_argument("--n-persistent", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--time-budget", type=float, default=300)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()
    if args.n_kv_heads is None: args.n_kv_heads = args.n_heads
    train(args)
