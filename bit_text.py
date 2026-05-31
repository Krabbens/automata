"""Binary text pre-training — encode Shakespeare as bit sequences."""

from __future__ import annotations

import math
import os
import urllib.request
from typing import Iterator

import mlx.core as mx

SHAKESPEARE_DIR = "shakespeare"
SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def download(path: str = SHAKESPEARE_DIR) -> str:
    os.makedirs(path, exist_ok=True)
    fpath = os.path.join(path, "input.txt")
    if not os.path.exists(fpath):
        print(f"downloading TinyShakespeare to {fpath}")
        urllib.request.urlretrieve(SHAKESPEARE_URL, fpath)
    return fpath


def text_to_bits(text: str) -> list[int]:
    bits = []
    for ch in text:
        byte = ord(ch) & 0xFF
        for i in range(8):
            bits.append((byte >> (7 - i)) & 1)
    return bits


class BitTextDataset:
    def __init__(self, split: str = "train", seed: int = 1337):
        fpath = download()
        with open(fpath) as f:
            text = f.read()

        n = len(text)
        n_train = int(n * 0.9)
        if split == "train":
            text = text[:n_train]
        else:
            text = text[n_train:]

        self.raw_text = text
        self.bits = text_to_bits(text)
        self.num_bits = len(self.bits)
        self.vocab_size = 2
        print(f"[bit_text] {split}: {len(text)} chars → {self.num_bits} bits")


def make_dataloader(
    split: str,
    batch_size: int = 32,
    seq_len: int = 2048,
    seed: int = 1337,
    cache_dir: str | None = None,
) -> Iterator[tuple[mx.array, mx.array, int]]:
    ds = BitTextDataset(split, seed)
    bits = ds.bits
    num_bits = len(bits)

    rng = mx.random.key(seed)
    offset_key, perm_key = mx.random.split(rng)

    total_seq = batch_size * seq_len
    num_starts = (num_bits - seq_len - 1) // seq_len

    def generator():
        nonlocal offset_key, perm_key
        epoch = 1
        while True:
            starts = mx.random.randint(0, max(1, num_bits - seq_len - 1),
                                       shape=(batch_size,), key=offset_key)
            starts_np = starts.tolist()
            inps = []
            tgts = []
            for s in starts_np:
                inps.append(bits[s:s + seq_len])
                tgts.append(bits[s + 1:s + seq_len + 1])
            inp = mx.array(inps, dtype=mx.int32)
            tgt = mx.array(tgts, dtype=mx.float32)
            yield inp, tgt, epoch
            offset_key, perm_key = mx.random.split(perm_key)

    return generator()


def evaluate_bpc(
    model,
    batch_size: int = 1,
    seq_len: int = 2048,
    split: str = "val",
    eval_tokens: int = 262144,
    cache_dir: str | None = None,
    small: bool = False,
) -> dict:
    ds = BitTextDataset(split)
    bits = ds.bits
    num_bits = len(bits)

    total_loss = 0.0
    total_count = 0
    pos = 0
    while pos + seq_len + 1 < num_bits and total_count < eval_tokens:
        chunk = bits[pos:pos + seq_len + 1]
        inp = mx.array([chunk[:-1]], dtype=mx.int32)
        tgt = mx.array([chunk[1:]], dtype=mx.float32)
        loss = model(inp, tgt, reduction="sum")
        total_loss += float(loss.item())
        n = len(chunk) - 1
        total_count += n
        pos += seq_len

    avg_bce = total_loss / max(1, total_count)
    bpc = avg_bce / math.log(2)
    acc = math.exp(-avg_bce) if avg_bce < 20 else 0.0
    return {"bpc": bpc, "acc": acc, "loss": avg_bce}
