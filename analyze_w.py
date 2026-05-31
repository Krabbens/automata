#!/usr/bin/env python3
"""Analyze learned W matrices from trained gMLP model."""
import argparse, math, time, numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mixer_lm import MixerLM
from shakespeare import make_loader as shk_loader_fn, evaluate as shk_evaluate

def analyze_W(model):
    for i, block in enumerate(model.blocks):
        w = block.sgu.W.weight  # (seq_len, seq_len)
        w_np = np.array(w)
        L = w_np.shape[0]
        
        # Causal mask applied in forward pass
        mask = np.triu(np.ones((L, L), dtype=bool), k=1)
        w_masked = w_np.copy()
        w_masked[mask] = 0.0
        
        # Statistics
        diag = np.diag(w_masked)
        off_diag = w_masked[~np.eye(L, dtype=bool) & ~mask]
        active_count = np.count_nonzero(w_masked)
        total_count = L * L
        sparsity = 1.0 - active_count / total_count
        
        # Diagonal dominance
        diag_norm = np.linalg.norm(diag)
        full_norm = np.linalg.norm(w_masked)
        diag_ratio = diag_norm / full_norm if full_norm > 0 else 0
        
        # Row analysis: how many previous positions does each row attend to
        row_weights = np.abs(w_masked).sum(axis=1)
        
        # Check for n-gram patterns (banded structure)
        band_sums = []
        for k in range(L):
            band = np.diag(w_masked, k=-k)
            band_sums.append(np.abs(band).sum())
        band_sums = np.array(band_sums)
        band_energy = band_sums / band_sums.sum() if band_sums.sum() > 0 else band_sums
        
        # Top-k heaviest bands
        top_bands = np.argsort(-band_sums)[:10]
        
        print(f"\nLayer {i} SGU W:")
        print(f"  Shape: {L}x{L}")
        print(f"  Sparsity (causal): {sparsity:.4f} ({active_count}/{total_count} non-zero)")
        print(f"  Diag norm ratio: {diag_ratio:.4f}")
        print(f"  Mean abs diag: {np.abs(diag).mean():.6f}")
        print(f"  Mean abs off-diag: {np.abs(off_diag).mean():.6f}")
        print(f"  Mean row |w|: {row_weights.mean():.6f}")
        print(f"  Row |w| std: {row_weights.std():.6f}")
        print(f"  Top-5 band energies: {band_energy[:5].tolist()}")
        print(f"  Top-10 band indices (by weight): {top_bands.tolist()}")
        
        # Check if recent positions are weighted more
        for lag in [1, 2, 3, 5, 10, 20, 50]:
            if lag < L:
                band = np.diag(w_masked, k=-lag)
                print(f"  Band lag={lag}: mean |w| = {np.abs(band).mean():.6f}")

def train_and_analyze(args):
    mx.random.seed(args.seed)
    loader = shk_loader_fn("train", batch_size=1, seq_len=64, seed=args.seed)
    vocab_size = loader.vocab_size
    
    model = MixerLM(vocab_size=vocab_size, seq_len=args.seq_len, dim=args.dim,
                    layers=args.layers, mlp_ratio=args.mlp_ratio)
    params = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"W analysis: dim={args.dim} layers={args.layers} seq={args.seq_len} params={params}")
    
    opt = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)
    train_loader = shk_loader_fn("train", batch_size=args.batch_size, seq_len=args.seq_len, seed=args.seed)
    
    warmup, total_steps = 200, int(args.time_budget * 2000 / 300)
    def lr_sched(s):
        if s < warmup: return args.lr * (s / warmup)
        p = (s - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.1 + (args.lr - args.lr * 0.1) * 0.5 * (1 + math.cos(math.pi * min(1, p)))
    
    start, step = time.time(), 0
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
        if step % args.log_interval == 0:
            print(f"step={step} epoch={epoch} train_loss={float(loss.item()):.4f} elapsed={time.time()-start:.1f}s")
    
    val_bpc = shk_evaluate(model, args.batch_size, args.seq_len, "val")["bpc"]
    print(f"final: steps={step} elapsed={time.time()-start:.1f}s val_bpc={val_bpc:.3f}")
    
    analyze_W(model)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--time-budget", type=float, default=300.0)
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--weight-decay", type=float, default=0.0)
    args = p.parse_args()
    train_and_analyze(args)
