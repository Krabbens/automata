#!/usr/bin/env python3
"""Train and evaluate CharTransformer with given parameters."""
import argparse, math, time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from train import CharTransformer as Model
from shakespeare import make_loader as shk_loader_fn, evaluate as shk_evaluate

def train(args):
    mx.random.seed(args.seed)
    loader = shk_loader_fn("train", batch_size=1, seq_len=64, seed=args.seed)
    vocab_size = loader.vocab_size
    model = Model(vocab_size=vocab_size, seq_len=args.seq_len, dim=args.dim,
                  layers=args.layers, heads=args.heads, mlp_ratio=args.mlp_ratio)
    params = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"transformer_lm seq_len={args.seq_len} batch_size={args.batch_size} "
          f"dim={args.dim} layers={args.layers} heads={args.heads} "
          f"vocab={vocab_size} params={params}")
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
            print(f"step={step} epoch={epoch} train_loss={float(loss.item()):.4f} "
                  f"elapsed={time.time() - start:.1f}s")
    val_bpc = shk_evaluate(model, args.batch_size, args.seq_len, "val")["bpc"]
    print(f"final: steps={step} elapsed={time.time()-start:.1f}s val_bpc={val_bpc:.3f}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--time-budget", type=float, default=300.0)
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--weight-decay", type=float, default=0.0)
    args = p.parse_args()
    train(args)
