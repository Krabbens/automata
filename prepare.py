"""Game of Life data and evaluation for autoresearch-style MLX experiments.

This file is benchmark infrastructure. The autoresearch loop should treat it as
fixed and modify only train.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Dict, Iterator, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

BOARD_SIZE = 32
BITS_PER_BOARD = BOARD_SIZE * BOARD_SIZE
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "gol-autoresearch-mlx")

TRAIN_COUNT = 4096
VAL_COUNT = 512
HARD_VAL_COUNT = 512
BOARDS_PER_TRAJECTORY = 64

SMALL_TRAIN_COUNT = 16
SMALL_VAL_COUNT = 8
SMALL_HARD_VAL_COUNT = 8
SMALL_BOARDS_PER_TRAJECTORY = 8

TRAIN_SEED_START = 0
VAL_SEED_START = 1_000_000
HARD_VAL_SEED_START = 2_000_000

DEFAULT_DENSITY = 0.5
HARD_VAL_DENSITIES = (0.15, 0.30, 0.70, 0.85)
SPLITS = ("train", "val", "hard_val")


@dataclass(frozen=True)
class SplitSpec:
    name: str
    count: int
    seed_start: int
    densities: Tuple[float, ...]


@dataclass(frozen=True)
class DatasetConfig:
    board_size: int
    boards_per_trajectory: int
    train_count: int
    val_count: int
    hard_val_count: int
    train_seed_start: int
    val_seed_start: int
    hard_val_seed_start: int
    default_density: float
    hard_val_densities: Tuple[float, ...]
    small: bool
    boundary: str = "toroidal"

    @property
    def bits_per_board(self) -> int:
        return self.board_size * self.board_size

    @property
    def bits_per_trajectory(self) -> int:
        return self.bits_per_board * self.boards_per_trajectory


def build_config(small: bool = False) -> DatasetConfig:
    if small:
        return DatasetConfig(
            board_size=BOARD_SIZE,
            boards_per_trajectory=SMALL_BOARDS_PER_TRAJECTORY,
            train_count=SMALL_TRAIN_COUNT,
            val_count=SMALL_VAL_COUNT,
            hard_val_count=SMALL_HARD_VAL_COUNT,
            train_seed_start=TRAIN_SEED_START,
            val_seed_start=VAL_SEED_START,
            hard_val_seed_start=HARD_VAL_SEED_START,
            default_density=DEFAULT_DENSITY,
            hard_val_densities=HARD_VAL_DENSITIES,
            small=True,
        )

    return DatasetConfig(
        board_size=BOARD_SIZE,
        boards_per_trajectory=BOARDS_PER_TRAJECTORY,
        train_count=TRAIN_COUNT,
        val_count=VAL_COUNT,
        hard_val_count=HARD_VAL_COUNT,
        train_seed_start=TRAIN_SEED_START,
        val_seed_start=VAL_SEED_START,
        hard_val_seed_start=HARD_VAL_SEED_START,
        default_density=DEFAULT_DENSITY,
        hard_val_densities=HARD_VAL_DENSITIES,
        small=False,
    )


def split_specs(config: DatasetConfig) -> Dict[str, SplitSpec]:
    return {
        "train": SplitSpec(
            name="train",
            count=config.train_count,
            seed_start=config.train_seed_start,
            densities=(config.default_density,),
        ),
        "val": SplitSpec(
            name="val",
            count=config.val_count,
            seed_start=config.val_seed_start,
            densities=(config.default_density,),
        ),
        "hard_val": SplitSpec(
            name="hard_val",
            count=config.hard_val_count,
            seed_start=config.hard_val_seed_start,
            densities=config.hard_val_densities,
        ),
    }


def dataset_dir(cache_dir: str = CACHE_DIR, small: bool = False) -> str:
    return os.path.join(cache_dir, "small" if small else "default")


def split_path(split: str, cache_dir: str = CACHE_DIR, small: bool = False) -> str:
    if split not in SPLITS:
        raise ValueError(f"Invalid split {split!r}; expected one of {SPLITS}")
    return os.path.join(dataset_dir(cache_dir, small), f"{split}.npy")


def metadata_path(cache_dir: str = CACHE_DIR, small: bool = False) -> str:
    return os.path.join(dataset_dir(cache_dir, small), "metadata.json")


def game_of_life_step(board: np.ndarray) -> np.ndarray:
    """Return one toroidal Conway's Game of Life step for a 2D uint8 board."""

    if board.ndim != 2:
        raise ValueError(f"board must be 2D, got shape {board.shape}")

    b = board.astype(np.uint8, copy=False)
    neighbors = np.zeros_like(b, dtype=np.uint8)
    for row_shift in (-1, 0, 1):
        for col_shift in (-1, 0, 1):
            if row_shift == 0 and col_shift == 0:
                continue
            neighbors += np.roll(np.roll(b, row_shift, axis=0), col_shift, axis=1)

    survives = (b == 1) & ((neighbors == 2) | (neighbors == 3))
    born = (b == 0) & (neighbors == 3)
    return (survives | born).astype(np.uint8)


def make_initial_board(seed: int, density: float, board_size: int = BOARD_SIZE) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.random((board_size, board_size)) < density).astype(np.uint8)


def make_trajectory(
    seed: int,
    density: float,
    boards_per_trajectory: int,
    board_size: int = BOARD_SIZE,
) -> np.ndarray:
    trajectory = np.empty((boards_per_trajectory, board_size, board_size), dtype=np.uint8)
    board = make_initial_board(seed, density, board_size)
    trajectory[0] = board
    for index in range(1, boards_per_trajectory):
        board = game_of_life_step(board)
        trajectory[index] = board
    return trajectory


def _split_density(spec: SplitSpec, index: int) -> float:
    return spec.densities[index % len(spec.densities)]


def generate_split(
    spec: SplitSpec,
    config: DatasetConfig,
    cache_dir: str = CACHE_DIR,
    overwrite: bool = False,
) -> str:
    path = split_path(spec.name, cache_dir, config.small)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    expected_shape = (
        spec.count,
        config.boards_per_trajectory,
        config.board_size,
        config.board_size,
    )
    if os.path.exists(path) and not overwrite:
        existing = np.load(path, mmap_mode="r")
        if existing.shape == expected_shape and existing.dtype == np.uint8:
            print(f"{spec.name}: already generated at {path}")
            return path
        raise ValueError(
            f"{spec.name}: existing data has shape {existing.shape} and dtype "
            f"{existing.dtype}; expected {expected_shape} uint8. Use --overwrite."
        )

    print(f"{spec.name}: generating {spec.count} trajectories at {path}")
    data = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=expected_shape)
    for index in range(spec.count):
        seed = spec.seed_start + index
        density = _split_density(spec, index)
        data[index] = make_trajectory(
            seed=seed,
            density=density,
            boards_per_trajectory=config.boards_per_trajectory,
            board_size=config.board_size,
        )
    data.flush()
    return path


def generate_dataset(
    cache_dir: str = CACHE_DIR,
    small: bool = False,
    overwrite: bool = False,
) -> DatasetConfig:
    config = build_config(small)
    os.makedirs(dataset_dir(cache_dir, small), exist_ok=True)
    specs = split_specs(config)

    for split in SPLITS:
        generate_split(specs[split], config, cache_dir=cache_dir, overwrite=overwrite)

    metadata = asdict(config)
    metadata["splits"] = {name: asdict(spec) for name, spec in specs.items()}
    metadata["hard_val_densities"] = list(config.hard_val_densities)
    for spec in metadata["splits"].values():
        spec["densities"] = list(spec["densities"])

    with open(metadata_path(cache_dir, small), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(f"metadata: saved to {metadata_path(cache_dir, small)}")
    return config


def load_split(split: str, cache_dir: str = CACHE_DIR, small: bool = False) -> np.ndarray:
    path = split_path(split, cache_dir, small)
    if not os.path.exists(path):
        mode = "--small " if small else ""
        raise FileNotFoundError(f"Missing {split} data at {path}. Run: python3 prepare.py {mode}")
    return np.load(path, mmap_mode="r")


class RandomWindowDataloader:
    def __init__(
        self,
        split: str,
        batch_size: int,
        seq_len: int,
        cache_dir: str = CACHE_DIR,
        small: bool = False,
        seed: int = 0,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")

        self.data = load_split(split, cache_dir=cache_dir, small=small)
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)
        self.step = 0

        self.num_trajectories = int(self.data.shape[0])
        self.bits_per_trajectory = int(np.prod(self.data.shape[1:]))
        self.max_start = self.bits_per_trajectory - (seq_len + 1)
        if self.max_start < 0:
            raise ValueError(
                f"seq_len={seq_len} is too long for trajectory length "
                f"{self.bits_per_trajectory}"
            )

    def __iter__(self) -> "RandomWindowDataloader":
        return self

    def __next__(self) -> Tuple[mx.array, mx.array, int]:
        rows = np.empty((self.batch_size, self.seq_len + 1), dtype=np.uint8)
        trajectory_indices = self.rng.integers(0, self.num_trajectories, size=self.batch_size)
        starts = self.rng.integers(0, self.max_start + 1, size=self.batch_size)

        for row_index, (trajectory_index, start) in enumerate(zip(trajectory_indices, starts)):
            flat = self.data[int(trajectory_index)].reshape(-1)
            rows[row_index] = flat[int(start) : int(start) + self.seq_len + 1]

        self.step += 1
        tokens_seen = self.step * self.batch_size * self.seq_len
        epoch = 1 + tokens_seen // (self.num_trajectories * self.bits_per_trajectory)
        inputs = mx.array(rows[:, :-1].astype(np.int32))
        targets = mx.array(rows[:, 1:].astype(np.float32))
        return inputs, targets, int(epoch)


def make_dataloader(
    split: str,
    batch_size: int,
    seq_len: int,
    cache_dir: str = CACHE_DIR,
    small: bool = False,
    seed: int = 0,
) -> RandomWindowDataloader:
    return RandomWindowDataloader(
        split=split,
        batch_size=batch_size,
        seq_len=seq_len,
        cache_dir=cache_dir,
        small=small,
        seed=seed,
    )


def _eval_rows(
    split: str,
    seq_len: int,
    eval_tokens: int,
    cache_dir: str,
    small: bool,
) -> Iterator[np.ndarray]:
    data = load_split(split, cache_dir=cache_dir, small=small)
    bits_per_trajectory = int(np.prod(data.shape[1:]))
    max_start = bits_per_trajectory - (seq_len + 1)
    if max_start < 0:
        raise ValueError(f"seq_len={seq_len} is too long for trajectory length {bits_per_trajectory}")

    yielded_tokens = 0
    for trajectory_index in range(data.shape[0]):
        flat = data[trajectory_index].reshape(-1)
        for start in range(0, max_start + 1, seq_len):
            if yielded_tokens + seq_len > eval_tokens:
                return
            yielded_tokens += seq_len
            yield flat[start : start + seq_len + 1]


def eval_batches(
    split: str,
    batch_size: int,
    seq_len: int,
    eval_tokens: int,
    cache_dir: str = CACHE_DIR,
    small: bool = False,
) -> Iterator[Tuple[mx.array, mx.array, int]]:
    if eval_tokens < batch_size * seq_len:
        raise ValueError("eval_tokens must be at least batch_size * seq_len")

    rows: List[np.ndarray] = []
    batch_index = 0
    for row in _eval_rows(split, seq_len, eval_tokens, cache_dir, small):
        rows.append(row)
        if len(rows) == batch_size:
            batch = np.stack(rows, axis=0)
            rows = []
            inputs = mx.array(batch[:, :-1].astype(np.int32))
            targets = mx.array(batch[:, 1:].astype(np.float32))
            yield inputs, targets, batch_index
            batch_index += 1


def evaluate_bpc(
    model,
    batch_size: int,
    seq_len: int,
    split: str = "val",
    eval_tokens: int = 262_144,
    cache_dir: str = CACHE_DIR,
    small: bool = False,
) -> Dict[str, float]:
    total_nats = 0.0
    total_correct = 0
    total_count = 0
    batches = 0

    for inputs, targets, _ in eval_batches(
        split=split,
        batch_size=batch_size,
        seq_len=seq_len,
        eval_tokens=eval_tokens,
        cache_dir=cache_dir,
        small=small,
    ):
        logits = model(inputs)
        loss = nn.losses.binary_cross_entropy(logits, targets, with_logits=True, reduction="sum")
        predictions = logits >= 0
        labels = targets >= 0.5
        correct = mx.sum((predictions == labels).astype(mx.int32))

        mx.eval(loss, correct)
        total_nats += float(loss.item())
        total_correct += int(correct.item())
        total_count += int(targets.size)
        batches += 1

    if batches == 0 or total_count == 0:
        raise ValueError(
            f"No evaluation batches for split={split}, batch_size={batch_size}, "
            f"seq_len={seq_len}, eval_tokens={eval_tokens}"
        )

    return {
        "bpc": total_nats / (math.log(2.0) * total_count),
        "acc": total_correct / total_count,
        "tokens": float(total_count),
        "batches": float(batches),
    }


def one_step_oracle_accuracy(
    split: str = "val",
    cache_dir: str = CACHE_DIR,
    small: bool = False,
    max_pairs: int = 1024,
) -> float:
    data = load_split(split, cache_dir=cache_dir, small=small)
    correct = 0
    total = 0
    for trajectory in data:
        for index in range(min(trajectory.shape[0] - 1, max_pairs - total)):
            predicted = game_of_life_step(np.asarray(trajectory[index]))
            target = np.asarray(trajectory[index + 1])
            correct += int(np.sum(predicted == target))
            total += 1
        if total >= max_pairs:
            break
    if total == 0:
        raise ValueError("No board pairs available for oracle check")
    return correct / (total * BOARD_SIZE * BOARD_SIZE)


def run_sanity_checks(cache_dir: str = CACHE_DIR, small: bool = False) -> None:
    block = np.zeros((6, 6), dtype=np.uint8)
    block[2:4, 2:4] = 1
    assert np.array_equal(game_of_life_step(block), block), "stable block failed"

    blinker = np.zeros((7, 7), dtype=np.uint8)
    blinker[3, 2:5] = 1
    assert np.array_equal(game_of_life_step(game_of_life_step(blinker)), blinker), (
        "blinker period-2 check failed"
    )

    specs = split_specs(build_config(small))
    train_seeds = set(range(specs["train"].seed_start, specs["train"].seed_start + specs["train"].count))
    val_seeds = set(range(specs["val"].seed_start, specs["val"].seed_start + specs["val"].count))
    hard_seeds = set(
        range(specs["hard_val"].seed_start, specs["hard_val"].seed_start + specs["hard_val"].count)
    )
    assert train_seeds.isdisjoint(val_seeds)
    assert train_seeds.isdisjoint(hard_seeds)
    assert val_seeds.isdisjoint(hard_seeds)

    for split in SPLITS:
        data = load_split(split, cache_dir=cache_dir, small=small)
        values = np.unique(np.asarray(data))
        assert set(values.tolist()).issubset({0, 1}), f"{split} contains non-binary values"

    loader = make_dataloader("train", batch_size=4, seq_len=64, cache_dir=cache_dir, small=small, seed=123)
    inputs, targets, _ = next(loader)
    assert np.array_equal(np.asarray(inputs[:, 1:]), np.asarray(targets[:, :-1])), (
        "dataloader target shift failed"
    )

    oracle_acc = one_step_oracle_accuracy("val", cache_dir=cache_dir, small=small, max_pairs=32)
    assert oracle_acc == 1.0, f"oracle accuracy expected 1.0, got {oracle_acc}"
    print("sanity: all checks passed")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Game of Life autoresearch data.")
    parser.add_argument("--cache-dir", default=CACHE_DIR, help="Dataset cache directory.")
    parser.add_argument("--small", action="store_true", help="Generate the small debug dataset.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing generated data.")
    parser.add_argument("--sanity", action="store_true", help="Run sanity checks after generation.")
    args = parser.parse_args()

    config = generate_dataset(cache_dir=args.cache_dir, small=args.small, overwrite=args.overwrite)
    print(
        "done: "
        f"small={config.small} board={config.board_size}x{config.board_size} "
        f"boards_per_trajectory={config.boards_per_trajectory}"
    )

    if args.sanity:
        run_sanity_checks(cache_dir=args.cache_dir, small=args.small)


if __name__ == "__main__":
    main()

