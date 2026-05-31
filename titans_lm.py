"""Titans Neural Memory LM — vectorized cumulative outer-product memory."""
from __future__ import annotations
import argparse, math, time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from shakespeare import make_loader as shk_loader_fn, evaluate as shk_evaluate


class CausalSelfAttention(nn.Module):
    """Windowed softmax attention with RoPE."""
    def __init__(self, dim: int, n_heads: int = 4, max_seq_len: int = 512, window: int = 32):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.window = window
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        freqs = 1.0 / (10000.0 ** (mx.arange(0, self.head_dim, 2, dtype=mx.float32) / self.head_dim))
        self._freqs = mx.outer(mx.arange(max_seq_len, dtype=mx.float32), freqs)
    def _apply_rope(self, x):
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
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = self._apply_rope(q), self._apply_rope(k)
        s = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(self.head_dim)
        if self.window < L:
            r = mx.arange(L)[:, None] - mx.arange(L)[None, :]
            s = mx.where((r >= 0) & (r < self.window), s, -float('inf'))
        else:
            s = mx.where(mx.triu(mx.ones((L, L), dtype=mx.bool_), k=1), -float('inf'), s)
        return self.proj((mx.softmax(s, -1) @ v).transpose(0, 2, 1, 3).reshape(B, L, D))


class NeuralMemory(nn.Module):
    """Vectorized gated cumulative-outer-product memory (Titans simplified).

    S_t = S_{t-1} + α_t * v_t ⊗ k_t   [cumulative, no surprise correction]
    y_t = S_{t-1} @ q_t / scale        [exclusive read — causal]

    Fully vectorized via mx.cumsum on outer products.
    """
    def __init__(self, dim: int, n_heads: int = 4):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.scale = math.sqrt(self.head_dim)
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.out_gate = nn.Linear(dim, dim)

    def __call__(self, x):
        B, L, D = x.shape
        q = self.query(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.key(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.value(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        alpha = mx.sigmoid(self.gate(x)).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        # Cumulative outer product: S_t = sum_{i<=t} α_i * v_i ⊗ k_i
        av = alpha * v
        outer = av[..., None] * k[..., None, :]  # (B, H, L, d, d)
        S = mx.cumsum(outer, axis=2)

        # Exclusive read: y_t = S_{t-1} @ q_t  (S_0 = 0)
        S_prev = mx.pad(S[:, :, :-1], [(0,0),(0,0),(1,0),(0,0),(0,0)])
        y = (S_prev @ q[..., None]).squeeze(-1) / self.scale
        y = y.transpose(0, 2, 1, 3).reshape(B, L, D)
        return self.proj(y) * mx.sigmoid(self.out_gate(x))


class FFN(nn.Module):
    def __init__(self, dim, mlp_ratio=4):
        super().__init__()
        f = mlp_ratio * dim
        self.gate, self.up, self.down = nn.Linear(dim, f, False), nn.Linear(dim, f, False), nn.Linear(f, dim, False)
    def __call__(self, x):
        return self.down(nn.silu(self.gate(x)) * self.up(x))


class MemoryBlock(nn.Module):
    def __init__(self, dim, n_heads, mlp_ratio=4):
        super().__init__()
        self.ln1, self.mem = nn.LayerNorm(dim), NeuralMemory(dim, n_heads)
        self.ln2, self.ffn = nn.LayerNorm(dim), FFN(dim, mlp_ratio)
    def __call__(self, x):
        return x + self.mem(self.ln1(x)) + self.ffn(self.ln2(x))


class AttnBlock(nn.Module):
    def __init__(self, dim, n_heads, seq_len, window, mlp_ratio=4):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(dim), CausalSelfAttention(dim, n_heads, seq_len, window)
        self.ln2, self.ffn = nn.LayerNorm(dim), FFN(dim, mlp_ratio)
    def __call__(self, x):
        return x + self.attn(self.ln1(x)) + self.ffn(self.ln2(x))


class InputDepPersistent(nn.Module):
    """Input-dependent persistent memory: pool(x) → MLP → N slot vectors."""
    def __init__(self, dim: int, n_slots: int = 8):
        super().__init__()
        self.n_slots = n_slots
        self.net = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.SiLU(),
            nn.Linear(dim, n_slots * dim),
        )

    def __call__(self, x):
        B, L, D = x.shape
        ctx = mx.concatenate([x.mean(1), mx.max(x, 1)], -1)
        return self.net(ctx).reshape(B, self.n_slots, D)


class GlobalContext(nn.Module):
    """Cheapest global context: pool(x) → project → add to every position."""
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def __call__(self, x):
        return self.proj(x.mean(1))[:, None]


class RecurrentPersistent(nn.Module):
    """Chunk-recurrent persistent memory: update slots per chunk via GRU-like gating."""
    def __init__(self, dim: int, n_slots: int = 8, n_chunks: int = 8):
        super().__init__()
        self.n_slots, self.n_chunks = n_slots, n_chunks
        self.init_mlp = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.SiLU(), nn.Linear(dim, n_slots * dim),
        )
        self.gate_h = nn.Linear(dim + n_slots * dim, n_slots * dim)
        self.upd_h = nn.Linear(dim + n_slots * dim, n_slots * dim)

    def __call__(self, x):
        B, L, D = x.shape
        ctx = mx.concatenate([x.mean(1), mx.max(x, 1)], -1)
        slots = mx.tanh(self.init_mlp(ctx)).reshape(B, self.n_slots, D)

        chunk_size = L // self.n_chunks
        for i in range(self.n_chunks):
            chunk = x[:, i*chunk_size:(i+1)*chunk_size].mean(1)
            inp = mx.concatenate([chunk, slots.reshape(B, -1)], -1)
            g = mx.sigmoid(self.gate_h(inp)).reshape(B, self.n_slots, D)
            u = mx.tanh(self.upd_h(inp)).reshape(B, self.n_slots, D)
            slots = (1 - g) * slots + g * u
        return slots


class CrossAttention(nn.Module):
    """Standard cross-attention (query attends to key/value). No RoPE."""
    def __init__(self, dim: int, n_heads: int = 4):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, 2 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def __call__(self, qx, kvx):
        B, Lq, D = qx.shape
        _, Lkv, _ = kvx.shape
        q = self.q(qx).reshape(B, Lq, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.kv(kvx).reshape(B, Lkv, self.n_heads, 2 * self.head_dim).transpose(0, 2, 1, 3)
        k, v = mx.split(k, 2, axis=-1)
        s = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(self.head_dim)
        return self.proj((mx.softmax(s, -1) @ v).transpose(0, 2, 1, 3).reshape(B, Lq, D))


class PersistentAttnBlock(nn.Module):
    """Self-attn + persistent memory cross-attn + FFN."""
    def __init__(self, dim, n_heads, seq_len, window, n_persistent=0,
                 mlp_ratio=4, memory_mode="static"):
        super().__init__()
        self.n_persistent, self.memory_mode = n_persistent, memory_mode
        if n_persistent > 0:
            if memory_mode == "static":
                self.slots = nn.Embedding(n_persistent, dim)
            elif memory_mode == "inputdep":
                self.slot_gen = InputDepPersistent(dim, n_persistent)
            elif memory_mode == "globalctx":
                self.ctx = GlobalContext(dim)
            elif memory_mode == "recurrent":
                self.slot_gen = RecurrentPersistent(dim, n_persistent)
            self.cross_attn = CrossAttention(dim, n_heads)
        self.ln1 = nn.LayerNorm(dim)
        self.self_attn = CausalSelfAttention(dim, n_heads, seq_len, window)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = FFN(dim, mlp_ratio)

    def __call__(self, x):
        B, L, D = x.shape
        y = self.self_attn(self.ln1(x))
        if self.n_persistent > 0:
            if self.memory_mode == "static":
                slots = mx.broadcast_to(self.slots.weight[None], (B, self.n_persistent, D))
                y_c = self.cross_attn(self.ln1(x), slots)
            elif self.memory_mode == "inputdep":
                slots = self.slot_gen(self.ln1(x))
                y_c = self.cross_attn(self.ln1(x), slots)
            elif self.memory_mode == "globalctx":
                y_c = self.ctx(self.ln1(x))
            elif self.memory_mode == "recurrent":
                slots = self.slot_gen(self.ln1(x))
                y_c = self.cross_attn(self.ln1(x), slots)
            y = y + y_c
        x = x + y
        return x + self.ffn(self.ln2(x))


class TitansLM(nn.Module):
    def __init__(self, vocab_size, seq_len=512, dim=64, pattern="MAMA",
                 n_heads=4, mlp_ratio=4, attn_window=32, n_persistent=0,
                 persistent_on_last_only=False, memory_mode="static"):
        super().__init__()
        self.dim = dim
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.blocks = []
        for i, ch in enumerate(pattern):
            if ch == 'A':
                n_p = n_persistent if not persistent_on_last_only or i == len(pattern) - 1 else 0
                self.blocks.append(PersistentAttnBlock(dim, n_heads, seq_len, attn_window,
                                                       n_p, mlp_ratio, memory_mode))
            elif ch == 'M':
                self.blocks.append(MemoryBlock(dim, n_heads, mlp_ratio))
            elif ch == 'F':
                self.blocks.append(nn.Sequential(nn.LayerNorm(dim), FFN(dim, mlp_ratio)))
        self.ln_f, self.head = nn.LayerNorm(dim), nn.Linear(dim, vocab_size)

    def __call__(self, tokens, targets=None, reduction="mean"):
        x = self.token_embedding(tokens) * math.sqrt(self.dim)
        for b in self.blocks: x = b(x)
        logits = self.head(self.ln_f(x))
        if targets is None: return logits
        return nn.losses.cross_entropy(logits[:, :-1], targets[:, :-1], reduction=reduction)


def train(args):
    import warnings; warnings.filterwarnings("ignore")
    mx.random.seed(args.seed)
    loader = shk_loader_fn("train", 1, 64, args.seed)
    model = TitansLM(loader.vocab_size, args.seq_len, args.dim, args.pattern,
                     args.heads, args.mlp_ratio, args.attn_window, args.n_persistent,
                     args.persistent_last, args.memory_mode)
    p = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"Titans pattern={args.pattern} mem={args.memory_mode} "
          f"dim={args.dim} H={args.heads} slots={args.n_persistent} params={p}")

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
    p.add_argument("--pattern", default="MAMA")
    p.add_argument("--attn-window", type=int, default=32)
    p.add_argument("--n-persistent", type=int, default=0)
    p.add_argument("--persistent-last", action="store_true")
    p.add_argument("--memory-mode", default="static", choices=["static", "inputdep", "globalctx", "recurrent"])
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--time-budget", type=float, default=300)
    p.add_argument("--seed", type=int, default=1337)
    train(p.parse_args())
