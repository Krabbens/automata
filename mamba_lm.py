"""Mamba with custom Metal SSM scan kernel on ClimbMix."""
from __future__ import annotations
import argparse, math, time, os, functools
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten


# Custom Metal kernel for selective SSM scan
_SSM_KERNEL_SRC = '''
    uint gid = thread_position_in_grid.x;
    int total = B_v * D_v * N_v;
    if (gid >= total) return;

    int n_idx = gid % N_v;
    int d_idx = (gid / N_v) % D_v;
    int b_idx = gid / (D_v * N_v);

    int stride_l = D_v * N_v;
    int base = b_idx * L_v * stride_l + d_idx * N_v + n_idx;

    float state = 0.0f;
    for (int t = 0; t < L_v; t++) {
        int idx = base + t * stride_l;
        float a_val = a[idx];
        float b_val = b[idx];
        state = a_val * state + b_val;
        h[idx] = state;
    }
'''


@functools.lru_cache(maxsize=32)
def get_ssm_kernel(B, L, D, N):
    kernel = mx.fast.metal_kernel(
        name=f'ssm_scan_{B}_{L}_{D}_{N}',
        input_names=['a', 'b'],
        output_names=['h'],
        source=_SSM_KERNEL_SRC,
        ensure_row_contiguous=True,
    )
    return kernel


def _metal_ssm_scan(a, b):
    """Raw Metal kernel call. h[t] = a[t] * h[t-1] + b[t]."""
    B, L, D, N = a.shape
    kernel = get_ssm_kernel(B, L, D, N)
    out = kernel(
        inputs=[a, b],
        output_shapes=[(B, L, D, N)],
        output_dtypes=[mx.float32],
        grid=(B * D * N, 1, 1),
        threadgroup=(256, 1, 1),
        template=[('B_v', B), ('L_v', L), ('D_v', D), ('N_v', N)],
    )
    return out[0]


@mx.custom_function
def ssm_scan(a, b):
    """Selective SSM scan with custom gradient."""
    return _metal_ssm_scan(a, b)


@ssm_scan.vjp
def ssm_scan_vjp(primals, cotangent, h):
    a, b = primals
    dh = cotangent  # dl/dh[t] for all t
    B, L, D, N = a.shape

    # g_b[t] = adj[t] = dh[t] + a[t+1]*adj[t+1] (backward adjoint scan)
    # g_a[t] = h[t-1] * adj[t]

    # Compute adjoint via reverse + forward scan
    # rev_adj[t] = rev_a_shifted[t] * rev_adj[t-1] + rev_dh[t]
    rev_a = a[:, ::-1]
    rev_dh = dh[:, ::-1]
    rev_a_shifted = mx.concatenate([mx.zeros_like(rev_a[:, :1]), rev_a[:, :-1]], 1)
    rev_adj = _metal_ssm_scan(rev_a_shifted, rev_dh)
    adj = rev_adj[:, ::-1]  # (B, L, D, N) — adj[t]

    # h[t-1] for the g_a computation
    h_prev = mx.concatenate([mx.zeros_like(h[:, :1]), h[:, :-1]], 1)

    g_a = h_prev * adj  # dl/da[t] = h[t-1] * adj[t]
    g_b = adj  # dl/db[t] = adj[t]
    return g_a, g_b


class MambaSSM(nn.Module):
    """Selective SSM with input-dependent A, B, C, Δ, using custom Metal scan."""
    def __init__(self, dim, state_dim=16):
        super().__init__()
        self.dim, self.state_dim = dim, state_dim
        # A: log-spaced timescales [1, 16] in continuous, then negated
        self.A_log = mx.log(mx.random.uniform(1, 16, (dim, state_dim)))
        self.D = mx.ones((dim,))
        # Input-dependent projections
        dt_linear = nn.Linear(dim, dim)
        # bias init → softplus(bias) ∈ [0.001, 0.1]
        dt_linear.bias = mx.log(mx.random.uniform(0.001, 0.1, (dim,)))
        self.dt_proj = nn.Sequential(dt_linear, nn.Softplus())
        self.B = nn.Linear(dim, state_dim * dim, bias=False)
        self.C = nn.Linear(dim, state_dim * dim, bias=False)

    def __call__(self, u):
        """u: (B, L, D). Returns y: (B, L, D)."""
        B, L, D = u.shape
        N = self.state_dim
        A = -mx.exp(self.A_log)  # (D, N), negative

        # Input-dependent Δ, B, C
        delta = self.dt_proj(u)  # (B, L, D), positive (softplus)
        B_proj = self.B(u).reshape(B, L, N, D).transpose(0, 1, 3, 2)  # (B, L, D, N)
        C_proj = self.C(u).reshape(B, L, N, D).transpose(0, 1, 3, 2)  # (B, L, D, N)

        # Discretize: a = exp(Δ * A), b = Δ * B * u
        # a[t,d,n] = exp(delta[t,d] * A[d,n])
        a = mx.exp(delta[:, :, :, None] * A.reshape(1, 1, D, N))  # (B, L, D, N)
        # Wait, B_proj already includes the input projection
        # b[t,d,n] = delta[t,d] * B_proj[t,d,n] * u[t,d]
        # Hmm, B_proj already maps input to (N,) per (B,L,D).
        # Actually: b[t,d,n] = delta[t,d] * B_proj[t,d,n]  (B includes u)
        # The standard is: b = delta * (B_proj @ u), where B_proj maps u[t,:] to N dim per channel
        # B_proj weight: (N*D, D). Output: (B, L, N*D). Reshape: (B, L, D, N) 
        # Then: b[t,d,n] = delta[t,d] * B_proj[t,d,n] where B_proj already encodes u

        # But B_proj maps from D-dim input to N per channel:
        # B_proj[t,d,:] = B.weight[d*N:(d+1)*N, :] @ u[t,:]
        # This is (N,) vector per channel d
        # So b[t,d,n] = delta[t,d] * B_proj[t,d,n]

        b = delta[:, :, :, None] * B_proj  # (B, L, D, N)

        # Run custom Metal scan
        h = ssm_scan(a, b)  # (B, L, D, N)

        # Output: y[t,d] = Σ_n C[t,d,n] * h[t,d,n] + D[d] * u[t,d]
        y = (C_proj * h).sum(-1) + self.D.reshape(1, 1, D) * u  # (B, L, D)
        return y


class MambaBlock(nn.Module):
    def __init__(self, dim, state_dim=16, expand=2, conv_width=4):
        super().__init__()
        self.dim, self.edim = dim, dim * expand
        self.in_proj = nn.Linear(dim, 2 * self.edim, bias=False)
        self.conv = nn.Conv1d(self.edim, self.edim, conv_width, groups=self.edim)
        self.conv_width = conv_width
        self.ssm = MambaSSM(self.edim, state_dim)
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


class MambaLM(nn.Module):
    def __init__(self, vocab_size, seq_len=512, dim=64, n_layers=4,
                 state_dim=16, expand=2, conv_width=4):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.blocks = [MambaBlock(dim, state_dim, expand, conv_width) for _ in range(n_layers)]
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

    model = MambaLM(V, args.seq_len, args.dim, args.n_layers, args.state_dim, args.expand, args.conv_width)
    p = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"Mamba (Metal SSM) dim={args.dim} L={args.n_layers} N={args.state_dim} expand={args.expand} params={p}")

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
