"""Analyze CA-to-Shakespeare transfer — filter similarity + progressive freezing."""

from __future__ import annotations

import argparse
import math
import time

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from train import BinaryCNN, CharCNN, param_count, transfer_ca_to_char

from prepare import CACHE_DIR as CA_CACHE_DIR
from prepare import evaluate_bpc as ca_evaluate

from shakespeare import SHAKESPEARE_DIR
from shakespeare import evaluate as shk_evaluate
from shakespeare import make_loader as shk_loader_fn


def load_model_flat(path: str):
    return dict(mx.load(path))


def cosine_sim(a: mx.array, b: mx.array) -> float:
    a_f = a.flatten().astype(mx.float32)
    b_f = b.flatten().astype(mx.float32)
    return float((a_f * b_f).sum() / (mx.linalg.norm(a_f) * mx.linalg.norm(b_f)))


def filter_analysis():
    print("=" * 60)
    print("FILTER SIMILARITY: CA vs Shakespeare scratch")
    print("=" * 60)

    ca_flat = load_model_flat("ca_weights.safetensors")
    shk_flat = load_model_flat("shk_scratch.safetensors")

    common_keys = sorted(set(ca_flat) & set(shk_flat))
    block_keys = [k for k in common_keys if k.startswith("blocks.")]

    ca_total = sum(1 for k in common_keys)
    print(f"Shared weight tensors: {ca_total} ({len(block_keys)} conv block)")

    for k in block_keys:
        ca_w = ca_flat[k]
        shk_w = shk_flat[k]
        diff = float(mx.mean(mx.abs(ca_w - shk_w)))
        cs = cosine_sim(ca_w, shk_w)
        ca_norm = float(mx.linalg.norm(ca_w.flatten().astype(mx.float32)))
        shk_norm = float(mx.linalg.norm(shk_w.flatten().astype(mx.float32)))
        print(f"  {k:40s}  cos_sim={cs:+.4f}  mean|Δ|={diff:.4f}  |ca|={ca_norm:.2f}  |shk|={shk_norm:.2f}")

    # embed/head not shared but check norms
    print()
    print("Embed/head norms (not transferred):")
    for k in common_keys:
        if k in block_keys:
            continue
        ca_norm = float(mx.linalg.norm(ca_flat[k].flatten().astype(mx.float32)))
        shk_norm = float(mx.linalg.norm(shk_flat[k].flatten().astype(mx.float32)))
        print(f"  {k:40s}  |ca|={ca_norm:.2f}  |shk|={shk_norm:.2f}")


def freeze_experiment(args):
    """Run progressive freezing: freeze first N blocks, train remaining on Shakespeare."""
    results = []
    base_config = dict(
        task="shakespeare", dim=64, kernel_size=3, num_blocks=10,
        batch_size=32, seq_len=2048, lr=1e-3, weight_decay=0.0,
        seed=1337, time_budget=300, eval_batch_size=1, eval_tokens=262144,
        small=False, cache_dir=None, load="ca_weights.safetensors",
    )

    for freeze_blocks in range(0, 11):  # 0 = none frozen, 10 = all frozen
        # build model with CA init
        loader = shk_loader_fn("train", batch_size=1, seq_len=64, seed=1337, cache_dir=SHAKESPEARE_DIR)
        model = CharCNN(vocab_size=loader.vocab_size, dim=64, kernel_size=3, num_blocks=10)

        ca_model = BinaryCNN(dim=64, kernel_size=3, num_blocks=10)
        ca_params = mx.load("ca_weights.safetensors")
        ca_model.update(tree_unflatten(list(ca_params.items())))
        transfer_ca_to_char(ca_model, model)

        # freeze specified blocks
        all_flat = tree_flatten(model.parameters())
        if freeze_blocks > 0:
            frozen = set()
            for k, _ in all_flat:
                for i in range(freeze_blocks):
                    if k.startswith(f"blocks.{i}."):
                        frozen.add(k)
            print(f"freeze {freeze_blocks}/10 blocks ({len(frozen)} tensors)")

        opt = optim.AdamW(learning_rate=base_config["lr"], weight_decay=base_config["weight_decay"])
        lr_init, lr_final = base_config["lr"], base_config["lr"] * 0.1
        warmup = 200
        total_steps = int(base_config["time_budget"] * 5500 / 300)

        def lr_sched(s):
            if s < warmup:
                return lr_init * (s / warmup)
            p = (s - warmup) / max(1, total_steps - warmup)
            return lr_final + (lr_init - lr_final) * 0.5 * (1 + math.cos(math.pi * min(1, p)))

        train_loader = shk_loader_fn("train", batch_size=base_config["batch_size"],
                                     seq_len=base_config["seq_len"], seed=base_config["seed"],
                                     cache_dir=SHAKESPEARE_DIR)

        def loss_fn(m, inp, tgt):
            return m(inp, tgt, reduction="mean")

        loss_and_grad = nn.value_and_grad(model, loss_fn)
        start = time.time()
        step = 0
        last_loss = None
        train_log = []

        while step == 0 or time.time() - start < base_config["time_budget"]:
            inp, tgt, epoch = next(train_loader)
            loss, grads = loss_and_grad(model, inp, tgt)
            if freeze_blocks > 0:
                flat_grads = tree_flatten(grads)
                flat_grads = [(k, mx.zeros_like(v) if k in frozen else v) for k, v in flat_grads]
                grads = tree_unflatten(flat_grads)
            grads, _ = optim.clip_grad_norm(grads, 1.0)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state, loss)
            step += 1
            opt.learning_rate = lr_sched(step)
            last_loss = float(loss.item())
            if step % 20 == 0:
                train_log.append((step, last_loss / math.log(2)))

        elapsed = time.time() - start
        val = shk_evaluate(model, batch_size=base_config["eval_batch_size"],
                           seq_len=base_config["seq_len"], split="val",
                           eval_tokens=base_config["eval_tokens"], cache_dir=SHAKESPEARE_DIR)
        val_bpc = val["bpc"]
        results.append((freeze_blocks, val_bpc, step, elapsed, train_log))
        print(f"  freeze={freeze_blocks}/10  val_bpc={val_bpc:.6f}  steps={step}  elapsed={elapsed:.1f}s")

    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--filter-only", action="store_true", help="Only run filter similarity")
    p.add_argument("--freeze-only", action="store_true", help="Only run freeze experiments")
    args = p.parse_args()

    if not args.freeze_only:
        filter_analysis()

    if not args.filter_only:
        print()
        print("=" * 60)
        print("PROGRESSIVE FREEZING")
        print("=" * 60)
        results = freeze_experiment(args)
        print()
        print("Summary:")
        print(f"{'Freeze':>8s}  {'Val BPC':>10s}  {'Steps':>8s}  {'Elapsed':>8s}")
        print("-" * 40)
        for f, b, s, e, _ in results:
            print(f"{f:>8d}  {b:>10.6f}  {s:>8d}  {e:>8.1f}")


if __name__ == "__main__":
    from mlx import nn as nn  # noqa: needed for freeze_experiment
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten
    main()
