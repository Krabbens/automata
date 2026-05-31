"""TinyShakespeare character-level dataset for MLX."""

from __future__ import annotations

import math
import os
import urllib.request
from typing import Dict, Iterator, List, Tuple

import mlx.core as mx
import numpy as np

SHAKESPEARE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "tinyshakespeare")
SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

TRAIN_RATIO = 0.9


def download(path: str = SHAKESPEARE_DIR) -> str:
    os.makedirs(path, exist_ok=True)
    filepath = os.path.join(path, "input.txt")
    if not os.path.exists(filepath):
        print(f"downloading TinyShakespeare to {filepath}")
        urllib.request.urlretrieve(SHAKESPEARE_URL, filepath)
    return filepath


def load_text(path: str = SHAKESPEARE_DIR) -> str:
    filepath = download(path)
    with open(filepath, "r") as f:
        return f.read()


def build_vocab(text: str) -> Tuple[List[str], Dict[str, int], Dict[int, str]]:
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    return chars, stoi, itos


class ShakespeareDataloader:
    def __init__(
        self,
        split: str,
        batch_size: int,
        seq_len: int,
        seed: int = 0,
        cache_dir: str = SHAKESPEARE_DIR,
    ) -> None:
        text = load_text(cache_dir)
        chars, stoi, _ = build_vocab(text)
        self.vocab_size = len(chars)
        self.stoi = stoi
        self.batch_size = batch_size
        self.seq_len = seq_len

        data = np.array([stoi[ch] for ch in text], dtype=np.int64)
        split_idx = int(len(data) * TRAIN_RATIO)
        if split == "train":
            self.data = data[:split_idx]
        else:
            self.data = data[split_idx:]

        self.max_start = len(self.data) - seq_len - 1
        if self.max_start < 0:
            raise ValueError(f"seq_len={seq_len} too long for data of length {len(self.data)}")

        self.rng = np.random.default_rng(seed)
        self.step = 0

    def __iter__(self) -> "ShakespeareDataloader":
        return self

    def __next__(self) -> Tuple[mx.array, mx.array, int]:
        rows = np.empty((self.batch_size, self.seq_len + 1), dtype=np.int64)
        starts = self.rng.integers(0, self.max_start + 1, size=self.batch_size)
        for i, start in enumerate(starts):
            rows[i] = self.data[start:start + self.seq_len + 1]

        self.step += 1
        tokens_seen = self.step * self.batch_size * self.seq_len
        epoch = 1 + tokens_seen // len(self.data)
        inputs = mx.array(rows[:, :-1])
        targets = mx.array(rows[:, 1:])
        return inputs, targets, int(epoch)


def make_loader(
    split: str,
    batch_size: int,
    seq_len: int,
    seed: int = 0,
    cache_dir: str = SHAKESPEARE_DIR,
) -> ShakespeareDataloader:
    return ShakespeareDataloader(split, batch_size, seq_len, seed, cache_dir)


def evaluate(
    model,
    batch_size: int,
    seq_len: int,
    split: str = "val",
    eval_tokens: int = 262_144,
    cache_dir: str = SHAKESPEARE_DIR,
) -> Dict[str, float]:
    text = load_text(cache_dir)
    _, stoi, _ = build_vocab(text)
    split_idx = int(len(text) * TRAIN_RATIO)
    if split == "train":
        data_slice = text[:split_idx]
    else:
        data_slice = text[split_idx:]

    data = np.array([stoi[ch] for ch in data_slice], dtype=np.int64)
    max_start = len(data) - seq_len - 1
    total_nats = 0.0
    total_count = 0

    for start in range(0, min(max_start + 1, eval_tokens // seq_len), seq_len):
        chunk = data[start:start + seq_len + 1]
        if len(chunk) < seq_len + 1:
            break
        inputs = mx.array(chunk[:seq_len].reshape(1, -1))
        targets = mx.array(chunk[1:].reshape(1, -1))
        logits = model(inputs)
        loss = mx.mean(nn.losses.cross_entropy(logits, targets, reduction="none"))
        mx.eval(loss)
        total_nats += float(loss.item()) * int(targets.size)
        total_count += int(targets.size)

    bpc = total_nats / (math.log(2.0) * total_count) if total_count > 0 else 0.0
    return {"bpc": bpc, "tokens": float(total_count)}


import mlx.nn as nn
