"""100% real-data episode packer for v1 training.

Each dataset item = one machine episode:
  [BOS] + <IN> inp <OUT> out <END> + ...  (all machine sentences, order varies)

Pools: long_pool = first 8 pairs (idx 0..7), short_pool = remaining pairs
(idx 8..12 for 13-row machines; idx 8..9 for 10-row val_TR machines).

Episode order variants (per __getitem__, deterministic RNG seeded by
(epoch, idx)):
  60% : 6 sampled long + all short (shuffled) + remaining 2 long (shuffled)
  25% : all long (shuffled) + all short (shuffled)
  15% : 4-5 sampled long + all short (shuffled) + remaining long (shuffled)

Loss weights (aligned to targets = seq[1:]):
  input-side tokens (<BOS>, <IN>..text..<OUT>) -> 0.0
  output chars + <END> of sentence at episode position s_idx:
      s_idx == 0      -> 0.0   (0-shot, no machine context yet)
      1 <= s_idx <= 5 -> 0.5
      s_idx >= 6      -> 1.0, except last word chars + <END> of short_pool
                         sentences -> 2.0
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset

_HERE = Path(__file__).resolve()
for _p in (_HERE.parent, _HERE.parent.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common.tokenizer import (  # noqa: E402
    BOS_ID,
    END_ID,
    OUT_ID,
    encode_pair,
    encode_text,
)

SEED = 42
N_LONG = 8


def _sentence_weight(s_idx: int) -> float:
    if s_idx == 0:
        return 0.0
    if s_idx <= 5:
        return 0.5
    return 1.0


def _build_episode_order(
    pairs: list[tuple[str, str]], rng: random.Random
) -> tuple[list[tuple[str, str, bool]], list[tuple[str, str, bool]]]:
    """Return (ordered_pairs_with_is_short_flag)."""
    long_pool = list(pairs[:N_LONG])
    short_pool = list(pairs[N_LONG:])
    r = rng.random()
    if r < 0.60 or len(long_pool) <= 6:
        k = min(6, len(long_pool))
        idxs = rng.sample(range(len(long_pool)), k)
        chosen = set(idxs)
        first = [long_pool[i] for i in idxs]
        rest = [p for i, p in enumerate(long_pool) if i not in chosen]
        shorts = list(short_pool)
        rng.shuffle(shorts)
        rng.shuffle(rest)
        ordered = [(p, False) for p in first] + [(p, True) for p in shorts] + [
            (p, False) for p in rest
        ]
    elif r < 0.85:
        longs = list(long_pool)
        shorts = list(short_pool)
        rng.shuffle(longs)
        rng.shuffle(shorts)
        ordered = [(p, False) for p in longs] + [(p, True) for p in shorts]
    else:
        k = rng.choice([4, 5])
        k = min(k, len(long_pool))
        idxs = rng.sample(range(len(long_pool)), k)
        chosen = set(idxs)
        first = [long_pool[i] for i in idxs]
        rest = [p for i, p in enumerate(long_pool) if i not in chosen]
        shorts = list(short_pool)
        rng.shuffle(shorts)
        rng.shuffle(rest)
        ordered = [(p, False) for p in first] + [(p, True) for p in shorts] + [
            (p, False) for p in rest
        ]
    return ordered


class EpisodeDataset(Dataset):
    def __init__(
        self,
        machines: list[list[tuple[str, str]]],
        max_seq_len: int = 2048,
        seed: int = SEED,
    ):
        self.machines = machines
        self.max_seq_len = max_seq_len
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.machines)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _episode(self, idx: int) -> tuple[list[int], list[float]]:
        rng = random.Random(self.seed * 1_000_003 + self.epoch * 10_007 + idx)
        pairs = self.machines[idx]
        ordered = _build_episode_order(pairs, rng)

        seq: list[int] = [BOS_ID]
        weights: list[float] = [0.0]
        for s_idx, (pair, is_short) in enumerate(ordered):
            s_in, s_out = pair
            pair_ids = encode_pair(s_in, s_out)
            if len(seq) + len(pair_ids) > self.max_seq_len:
                break  # truncate at a complete-pair boundary
            base_w = _sentence_weight(s_idx)
            # positions within pair_ids that are output-side targets:
            # layout: [IN] enc(in) [OUT] enc(out) [END]
            n_in = 1 + len(encode_text(s_in)) + 1  # IN + text + OUT
            out_ids = encode_text(s_out)
            last_word = s_out.split(" ")[-1]
            n_last = len(encode_text(last_word))
            pair_weights = [0.0] * len(pair_ids)
            for j in range(n_in, len(pair_ids)):
                w = base_w
                if is_short and s_idx >= 6:
                    # last word chars + END -> 2.0
                    pos_in_out = j - n_in  # 0..len(out_ids) (END at len(out_ids))
                    if pos_in_out >= len(out_ids) - n_last:
                        w = 2.0
                pair_weights[j] = w
            seq.extend(pair_ids)
            weights.extend(pair_weights)
        return seq, weights

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        seq, weights = self._episode(idx)
        # shift: input = seq[:-1], target = seq[1:], weight aligned to target
        input_ids = torch.tensor(seq[:-1], dtype=torch.long)
        targets = torch.tensor(seq[1:], dtype=torch.long)
        w = torch.tensor(weights[1:], dtype=torch.float32)
        return {"input_ids": input_ids, "targets": targets, "weights": w}


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    max_len = max(b["input_ids"].numel() for b in batch)
    pad = (-max_len) % 64
    L = max_len + pad
    B = len(batch)
    input_ids = torch.full((B, L), 0, dtype=torch.long)  # PAD_ID = 0
    targets = torch.full((B, L), -100, dtype=torch.long)
    weights = torch.zeros((B, L), dtype=torch.float32)
    for i, b in enumerate(batch):
        n = b["input_ids"].numel()
        input_ids[i, :n] = b["input_ids"]
        targets[i, :n] = b["targets"]
        weights[i, :n] = b["weights"]
    return {"input_ids": input_ids, "targets": targets, "weights": weights}
