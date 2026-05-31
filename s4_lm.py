"""S4 with diagonal state_dim>1, parallel scan via cumsum/cumprod."""
from __future__ import annotations
import argparse, math, time, os
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten


class S4Layer(nn.Module):
    """Diagonal SSM with (D, N) state. Parallel scan via cumsum/cumprod.
    h[t,d,n] = a[d,n] * h[t-1,d,n] + B[d,n] * u[t,d]
    y[t,d] = Σ_n C[d,n] * h[t,d,n] + D[d] * u[t,d]
    """
    def __init__(self, dim, state_dim=16):
        super().__init__()
        self.dim, self.state_dim = dim, state_dim
        # a = sigmoid(A_log) ∈ (0,1); init near 0.99 for long-range stability
        self.A_log = mx.full((dim, state_dim), 5.0)
        self.D = mx.ones((dim,))
        # B, C: diagonal per (channel, state) — 4D weight resized to (state_dim, dim, dim)
        # Output dim = state_dim * dim; no bias
        self.B = nn.Linear(dim, state_dim * dim, bias=False)
        self.C = nn.Linear(dim, state_dim * dim, bias=False)

    def __call__(self, u):
        B, L, D = u.shape
        N = self.state_dim
        a = mx.sigmoid(self.A_log)  # (D, N), in (0,1)

        # Extract per-(channel,state) diagonal from B, C: reshape to (N, D, D) and take diag
        B_mat = self.B.weight.reshape(N, D, D)  # (N, D, D)
        C_mat = self.C.weight.reshape(N, D, D)
        B_diag = B_mat.diagonal(axis1=-2, axis2=-1)  # (N, D)
        C_diag = C_mat.diagonal(axis1=-2, axis2=-1)  # (N, D)

        # Parallel scan for all (D, N) pairs simultaneously
        # a_pow[t,d,n] = a[d,n]^t
        a_pow = a.reshape(1, D, N) ** mx.arange(L, dtype=mx.float32).reshape(L, 1, 1)  # (L, D, N)

        # b_u[t,d,n] = B[d,n] * u[t,d]
        b_u = B_diag.reshape(1, 1, N, D) * u[:, :, None, :]  # (B, L, N, D)
        b_u = b_u.transpose(0, 1, 3, 2)  # (B, L, D, N)

        # Exclusive prefix sum of b_u / a_pow
        eps = 1e-12
        b_scaled = b_u / (a_pow.reshape(1, L, D, N) + eps)  # (B, L, D, N)
        prefix = mx.cumsum(b_scaled, 1)
        # Shift to make exclusive: prefix[t] = sum_{k=0}^{t-1} ...
        prefix = mx.concatenate([mx.zeros_like(prefix[:, :1]), prefix[:, :-1]], 1)

        h = a_pow.reshape(1, L, D, N) * prefix  # (B, L, D, N)

        # Output: y[t,d] = Σ_n C[d,n] * h[t,d,n] + D[d] * u[t,d]
        y = (C_diag.reshape(1, 1, N, D) * h.transpose(0, 1, 3, 2)).sum(-1)  # (B, L, D)
        # Wait, h is (B, L, D, N), C is (N, D). Need C[n,d] * h[...,d,n]
        # Let me be explicit:
        y = (C_diag.T.reshape(1, 1, D, N) * h).sum(-1)  # (B, L, D)
        y = y + self.D.reshape(1, 1, D) * u
        return y


class S4Block(nn.Module):
    def __init__(self, dim, state_dim=16, expand=2, conv_width=4):
        super().__init__()
        self.dim, self.edim = dim, dim * expand
        self.in_proj = nn.Linear(dim, 2 * self.edim, bias=False)
        self.conv = nn.Conv1d(self.edim, self.edim, conv_width, groups=self.edim)
        self.conv_width = conv_width
        self.ssm = S4Layer(self.edim, state_dim)
        self.out_proj = nn.Linear(self.edim, dim, bias=False)

    def __call__(self, x):
        B, L, D = x.shape
        xz = self.in_proj(x)
        u, z = mx.split(xz, 2, -1)
        u = mx.pad(u, [(0, 0), (self.conv_width - 1, 0), (0, 0)])
        u = self.conv(u)[:, :L, :]
        u = nn.silu(u)
        y = self.ssm(u)
        out = y * nn.silu(z)
        return self.out_proj(out)


class S4LM(nn.Module):
    def __init__(self, vocab_size, seq_len=512, dim=64, n_layers=4, state_dim=16, expand=2, conv_width=4):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.blocks = [S4Block(dim, state_dim, expand, conv_width) for _ in range(n_layers)]
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)

    def __call__(self, tokens, targets=None, reduction="mean"):
        x = self.token_embedding(tokens) * math.sqrt(64)
        for b in self.blocks: x = b(x)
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

    model = S4LM(V, args.seq_len, args.dim, args.n_layers, args.state_dim, args.expand, args.conv_width)
    p = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"S4 dim={args.dim} L={args.n_layers} N={args.state_dim} expand={args.expand} params={p}")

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
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--state-dim", type=int, default=16)
    p.add_argument("--expand", type=int, default=2)
    p.add_argument("--conv-width", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--time-budget", type=float, default=300)
    p.add_argument("--seed", type=int, default=1337)
    train(p.parse_args())
