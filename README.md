# Game of Life Autoresearch MLX

This project adapts the `autoresearch-mlx` pattern to Conway's Game of Life.
Instead of text tokens, the model sees flattened binary Game of Life
trajectories and learns to predict the next `0` or `1` autoregressively.

## Files

- `prepare.py`: fixed dataset generation, dataloaders, evaluators, and sanity checks.
- `train.py`: mutable MLX baseline used by the autoresearch loop.
- `program.md`: instructions for autonomous experiments.
- `results.tsv`: experiment history.
- `tests/`: lightweight correctness checks.

## Quick Start

Generate a small dataset and run checks:

```bash
python3 prepare.py --small --overwrite --sanity
python3 -m unittest discover
```

Run a short smoke training pass:

```bash
python3 train.py --small --time-budget 5 --eval-tokens 8192
```

Generate the default benchmark data:

```bash
python3 prepare.py
```

Run the default autoresearch baseline:

```bash
python3 train.py
```

The primary metric is `val_bpc`: binary cross entropy in bits per predicted
cell. Lower is better.
