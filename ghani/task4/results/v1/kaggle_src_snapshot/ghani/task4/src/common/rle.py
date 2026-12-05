"""Uncompressed COCO RLE encode/decode — bit-exact with Kaggle spec.

Wire format (per docs/TASK-4.md):
  counts = run-lengths of the column-major flattened mask
           (mask > 0).astype(uint8).T.reshape(-1),
           ALWAYS starting with a run of 0s (background).
  counts[0::2] = 0-runs, counts[1::2] = 1-runs (foreground).
  sum(counts) == H * W.
"""
from __future__ import annotations

import json

import numpy as np


def encode_rle(mask: np.ndarray) -> list[int]:
    """Vectorized uncompressed COCO RLE encoder.

    Bit-exact equivalent of Kaggle's verbatim loop:
        pixels = (mask > 0).astype(np.uint8).T.reshape(-1)
        counts, previous, run_length = [], 0, 0
        for pixel in pixels:
            if pixel == previous: run_length += 1
            else: counts.append(run_length); run_length = 1; previous = int(pixel)
        counts.append(run_length)
    """
    mask = np.asarray(mask)
    pixels = (mask > 0).astype(np.uint8).T.reshape(-1)
    n = pixels.size
    if n == 0:
        return []
    # boundaries where pixel value changes
    change = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))
    counts = (ends - starts).astype(np.int64).tolist()
    # Kaggle loop starts with previous=0: a mask whose first pixel is 1
    # emits a leading 0-run count.
    if pixels[0] != 0:
        counts = [0] + counts
    return counts


def decode_rle(rle, shape=None) -> np.ndarray:
    """Decode uncompressed COCO RLE -> bool mask (H, W).

    Accepts:
      - dict  {"size": [H, W], "counts": [ints]}   (COCO / sample format)
      - tuple (counts_list, size) or (size, counts_list)
      - list  of ints  (counts only; `shape` REQUIRED then)
      - JSON string of any of the above dict forms
    Returns np.bool_ array (H, W).
    """
    if isinstance(rle, str):
        rle = json.loads(rle)
    if isinstance(rle, dict):
        size = rle.get("size") or rle.get("shape")
        counts = rle.get("counts")
        if size is None or counts is None:
            raise ValueError(f"RLE dict missing size/counts: {list(rle)[:5]}")
        H, W = int(size[0]), int(size[1])
        counts = [int(c) for c in counts]
    elif isinstance(rle, (tuple, list)) and len(rle) == 2 and \
            isinstance(rle[0], (list, tuple)) and \
            isinstance(rle[1], (list, tuple)):
        a, b = rle
        # disambiguate (counts, size) vs (size, counts) by validating
        # counts.sum() == H*W for each candidate interpretation
        cands = []
        if len(a) == 2 and all(isinstance(x, (int, np.integer)) for x in a):
            cands.append(([int(c) for c in b], int(a[0]), int(a[1])))
        if len(b) == 2 and all(isinstance(x, (int, np.integer)) for x in b):
            cands.append(([int(c) for c in a], int(b[0]), int(b[1])))
        for counts_c, H_c, W_c in cands:
            if sum(counts_c) == H_c * W_c:
                counts, H, W = counts_c, H_c, W_c
                break
        else:
            raise ValueError(f"cannot parse RLE pair {type(rle)}")
    else:
        counts = [int(c) for c in rle]
        if shape is None:
            raise ValueError("shape required when decoding bare counts")
        H, W = int(shape[0]), int(shape[1])

    counts = np.asarray(counts, dtype=np.int64)
    if counts.size == 0:
        return np.zeros((H, W), dtype=bool)
    if counts.sum() != H * W:
        raise ValueError(
            f"RLE counts sum {counts.sum()} != H*W {H*W}")
    # alternating 0/1 runs starting with 0
    vals = np.zeros(counts.size, dtype=np.uint8)
    vals[1::2] = 1
    flat = np.repeat(vals, counts)              # length H*W, col-major
    return flat.reshape(W, H).T.astype(bool)     # (H, W)


def mask_area(rle_or_mask) -> int:
    """Foreground pixel count of an RLE dict/tuple or ndarray mask."""
    if isinstance(rle_or_mask, np.ndarray):
        return int((rle_or_mask > 0).sum())
    d = rle_or_mask
    if isinstance(d, str):
        d = json.loads(d)
    if isinstance(d, dict):
        counts = d["counts"]
    elif isinstance(d, (tuple, list)) and len(d) == 2:
        counts = d[0] if isinstance(d[0], (list, tuple)) and \
            len(d[0]) > 2 else d[1]
    else:
        counts = d
    return int(sum(int(c) for c in counts[1::2]))
