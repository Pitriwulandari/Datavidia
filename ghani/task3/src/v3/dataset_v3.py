"""v3 dataset — episode packing, prefix truncation, collate, sampler."""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from featurizer_v3 import (pack_episode, MAX_OUT_SLOTS, N_CLASSES, N_DIFF,
                           N_PHON, N_SHIFT, N_VSHIFT, N_DLEN, N_REL,
                           MAX_WLEN, MAX_WPOS, MAX_CPOS, MAX_RCPOS, MAX_ROPE,
                           VOCAB_SIZE)
from common.splits import load_split, find_data_dir, build_pairs_by_tid

INT_KEYS = ["ids", "role", "wpos", "cpos", "rcpos", "wlen", "af", "ar",
            "afc", "alv", "arp", "fsh", "rsh", "rgsh", "vsh", "dlen"]
FEAT_KEYS = INT_KEYS + ["cnt_word", "cnt_char", "dflags"]

_PB = None


def _pairs_by_tid():
    global _PB
    if _PB is None:
        df = pd.read_csv(find_data_dir() / "train.csv", keep_default_na=False)
        _PB = build_pairs_by_tid(df)
    return _PB


def _truncate(pair, rng, prob=0.35, min_keep=1):
    """FAQ#13 real prefix truncation words[:k] on both input & output."""
    if rng.random() > prob:
        return pair
    iw = pair[0].split(" "); ow = pair[1].split(" ")
    if len(iw) <= min_keep:
        return pair
    k = rng.randint(min_keep, len(iw))
    ow_t = ow[:k] if len(ow) >= k else ow
    return " ".join(iw[:k]), " ".join(ow_t)


def _prefix_variant(pair, rng):
    """FAQ#13: strict word-prefix variant (k>=1) of a non-support pair."""
    iw = pair[0].split(" "); ow = pair[1].split(" ")
    if len(iw) <= 1:
        return None
    k = rng.randint(1, len(iw) - 1) if len(iw) > 2 else 1
    ow_t = ow[:k] if len(ow) >= k else ow
    return (" ".join(iw[:k]), " ".join(ow_t))


def make_episode(pairs, rng):
    """Compose support + up to Q=8 unique queries. NEVER truncates support."""
    n = len(pairs)
    idx = list(range(n))
    rng.shuffle(idx)
    if n == 13:
        r = rng.random()
        if r < 0.60:                       # T-like: 6 support from first 8
            pool = list(range(8))
            rng.shuffle(pool)
            sup_idx = sorted(pool[:6])
        elif r < 0.85:                     # mid: 8..11 support from all 13
            k_sup = rng.choice([8, 9, 10, 11])
            sup_idx = sorted(idx[:k_sup])
        else:                              # few: 4..5 support from first 8
            pool = list(range(8))
            rng.shuffle(pool)
            sup_idx = sorted(pool[:rng.choice([4, 5])])
    else:                                  # n == 10 (val_TR machines)
        sup_idx = sorted(idx[:rng.choice([5, 6, 7])])
    sup_set = set(sup_idx)
    non_sup = [i for i in idx if i not in sup_set]
    sup = [pairs[i] for i in sup_idx]
    rng.shuffle(sup)                       # FAQ#7 support order shuffle
    seen = set()
    qry = []
    for i in non_sup:                      # all non-support full pairs first
        if len(qry) >= 8:
            break
        key = pairs[i]
        if key not in seen:
            seen.add(key); qry.append(key)
    tries = 0                              # then FAQ#13 prefix variants
    while len(qry) < 8 and tries < 60 and non_sup:
        tries += 1
        v = _prefix_variant(pairs[rng.choice(non_sup)], rng)
        if v is None or v in seen:
            continue
        if any(v[0] == s[0] for s in sup):
            continue
        seen.add(v); qry.append(v)
    return sup, qry[:8]


class Task3V3Dataset(Dataset):
    """Episodes over train_full machines (val_TR-safe via index filter)."""

    def __init__(self, split_name="train_full", seed=42, max_len=1792,
                 smoke_machines=None):
        self.split = load_split()
        self.pairs_by_tid = _pairs_by_tid()
        self.seed = seed
        self.max_len = max_len
        ids = sorted(self.split[split_name]) if split_name != "train_full" \
            else sorted(self.split["train_full"])
        # train_full is dict tid->indices; val_T/val_TR handled separately
        if split_name == "train_full":
            self.machines = sorted(self.split["train_full"].keys())
        else:
            self.machines = sorted(self.split[split_name].keys())
        if smoke_machines:
            self.machines = self.machines[:smoke_machines]
        self.epoch = 0

    def __len__(self):
        return len(self.machines)

    def _pairs(self, tid):
        idxs = self.split["train_full"][tid]
        allp = self.pairs_by_tid[tid]
        return [allp[i] for i in idxs]

    def est_len(self, idx):
        """Estimated episode token length (chars proxy) for bucketing."""
        tid = self.machines[idx]
        pairs = self._pairs(tid)
        chars = sum(len(a) + len(b) for a, b in pairs)
        return int(chars / 3.2)

    def __getitem__(self, idx):
        rng = random.Random(self.seed * 1000003 + idx * 7919 + self.epoch)
        tid = self.machines[idx]
        pairs = self._pairs(tid)
        if self.split_name_is_val():
            sup_idx, q_idx = self._val_indices(tid)
            sup = [pairs[i] for i in sup_idx]          # support NEVER truncated
            qry = [(pairs[i][0], pairs[i][1]) for i in q_idx]
        else:
            sup, qry = make_episode(pairs, rng)
        return self._pack(sup, qry, tid, idx)

    def split_name_is_val(self):
        return getattr(self, "_is_val", False)

    def _val_indices(self, tid):
        raise NotImplementedError

    def _pack(self, sup, qry, tid, idx):
        # pack support once; add queries from the front, drop from the END
        # if token budget exceeded — support tokens are NEVER cut.
        while len(qry) > 3:
            acc, slot_infos, meta = pack_episode(sup, qry)
            d = acc.finalize(self.max_len)
            if slot_infos and slot_infos[-1][0] + 22 <= d["valid_len"]:
                break
            qry = qry[:-1]
        acc, slot_infos, meta = pack_episode(sup, qry)
        d = acc.finalize(self.max_len)
        slot_infos = [(s, y, yw) for s, y, yw in slot_infos if s + 22 <= d["valid_len"]]
        item = {"tid": tid, "midx": idx, "valid_len": d["valid_len"],
                "group_id": meta["group_id"][:d["valid_len"]],
                "rope_pos": meta["rope_pos"][:d["valid_len"]],
                "slot_infos": slot_infos,
                "n_query": len(slot_infos)}
        for k in FEAT_KEYS:
            item[k] = d[k][:d["valid_len"]]
        return item


class TrainV3Dataset(Task3V3Dataset):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._is_val = False


class ValT3Dataset(Task3V3Dataset):
    """val_T: 6 support + up to 5 queries; val_TR: 5-7 support + 3 queries."""

    def __init__(self, split_name="val_T", seed=42, max_len=1664,
                 smoke_machines=None, n_perms=1):
        super().__init__(split_name=split_name, seed=seed, max_len=max_len,
                         smoke_machines=smoke_machines)
        self._is_val = True
        self.n_perms = n_perms

    def _pairs(self, tid):
        # val machines need ALL rows (absolute indices 0..12); val_T tids are
        # not in train_full at all, val_TR queries are idx 10..12.
        return self.pairs_by_tid[tid]

    def _val_indices(self, tid):
        if "val_T" in self.split and tid in self.split["val_T"]:
            info = self.split["val_T"][tid]
            return info["support"], info["query"][:5]
        info = self.split["val_TR"][tid]
        return list(info["context"]), list(info["query"])

    def __getitem__(self, idx):
        # deterministic: optionally permute support order (TTA handled in infer)
        rng = random.Random(self.seed * 977 + idx * 131 + self.epoch)
        tid = self.machines[idx]
        pairs = self._pairs(tid)
        sup_idx, q_idx = self._val_indices(tid)
        sup_idx = list(sup_idx)
        rng.shuffle(sup_idx)
        sup = [pairs[i] for i in sup_idx]          # support NEVER truncated
        qry = [(pairs[i][0], pairs[i][1]) for i in q_idx]
        return self._pack(sup, qry, tid, idx)


def collate_v3(batch, pad_multiple=64):
    """Pad variable-length episodes to [B,T]. Returns model-ready dict."""
    B = len(batch)
    T = max(it["valid_len"] for it in batch)
    T = int(math.ceil(T / pad_multiple) * pad_multiple)
    out = {"B": B, "T": T}
    for k in INT_KEYS:
        t = torch.zeros(B, T, dtype=torch.long)
        for b, it in enumerate(batch):
            n = it["valid_len"]
            t[b, :n] = torch.as_tensor(np.asarray(it[k][:n]), dtype=torch.long)
        out[k] = t
    for k in ["cnt_word", "cnt_char"]:
        t = torch.zeros(B, T, N_CLASSES, dtype=torch.float32)
        for b, it in enumerate(batch):
            n = it["valid_len"]
            t[b, :n] = torch.as_tensor(np.asarray(it[k][:n]), dtype=torch.float32)
        out[k] = t
    t = torch.zeros(B, T, N_DIFF, dtype=torch.float32)
    for b, it in enumerate(batch):
        n = it["valid_len"]
        t[b, :n] = torch.as_tensor(np.asarray(it["dflags"][:n]), dtype=torch.float32)
    out["dflags"] = t
    out["ids"] = out.pop("ids")
    gid = torch.full((B, T), -1, dtype=torch.long)
    rpos = torch.zeros(B, T, dtype=torch.long)
    for b, it in enumerate(batch):
        n = it["valid_len"]
        gid[b, :n] = torch.as_tensor(it["group_id"], dtype=torch.long)
        rpos[b, :n] = torch.as_tensor(it["rope_pos"], dtype=torch.long)
    out["group_id"] = gid
    out["rope_pos"] = rpos.clamp(0, MAX_ROPE - 1)
    out["pad_mask"] = torch.zeros(B, T, dtype=torch.bool)
    # slot tensors: flatten all queries
    slot_idx, slot_batch, ys, yws = [], [], [], []
    for b, it in enumerate(batch):
        for s, y, yw in it["slot_infos"]:
            slot_idx.append(s); slot_batch.append(b)
            if y is not None:
                ys.append(y); yws.append(yw)
    out["slot_idx"] = torch.as_tensor(slot_idx, dtype=torch.long)
    out["slot_batch"] = torch.as_tensor(slot_batch, dtype=torch.long)
    n_y = len(ys)
    out["y"] = (torch.stack([torch.as_tensor(y) for y in ys])
                if n_y else torch.zeros(0, MAX_OUT_SLOTS, dtype=torch.long))
    out["yw"] = (torch.stack([torch.as_tensor(yw) for yw in yws])
                 if n_y else torch.zeros(0, MAX_OUT_SLOTS))
    out["meta"] = batch
    return out


class BucketBatchSampler:
    def __init__(self, dataset, batch_size, seed=42, drop_last=True,
                 rank=0, world_size=1):
        self.ds = dataset
        self.bs = batch_size
        self.seed = seed
        self.drop_last = drop_last
        self.rank = rank
        self.world_size = world_size
        self.epoch = 0

    def set_epoch(self, e):
        self.epoch = e
        if hasattr(self.ds, "epoch"):
            self.ds.epoch = e

    def _batches(self):
        idx = list(range(len(self.ds)))
        rng = random.Random(self.seed + self.epoch)
        rng.shuffle(idx)
        mega = self.bs * 32
        batches = []
        for i in range(0, len(idx), mega):
            chunk = idx[i:i + mega]
            chunk.sort(key=lambda j: self.ds.est_len(j))
            for t in range(0, len(chunk), self.bs):
                b = chunk[t:t + self.bs]
                if self.drop_last and len(b) < self.bs:
                    continue
                batches.append(b)
        rng2 = random.Random(self.seed + 991 + self.epoch)
        rng2.shuffle(batches)
        return batches

    def __iter__(self):
        batches = self._batches()
        for i, b in enumerate(batches):
            if i % self.world_size == self.rank:
                yield b

    def __len__(self):
        n = len(self._batches())
        return n // self.world_size + (1 if n % self.world_size > self.rank else 0) \
            if self.world_size > 1 else n
