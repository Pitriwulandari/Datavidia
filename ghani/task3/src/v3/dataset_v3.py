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


def _truncate(pair, rng, prob=0.35, min_keep=3):
    """FAQ#13 real prefix truncation words[:k] on both input & output."""
    if rng.random() > prob:
        return pair
    iw = pair[0].split(" "); ow = pair[1].split(" ")
    if len(iw) <= min_keep:
        return pair
    k = rng.randint(min_keep, len(iw))
    return " ".join(iw[:k]), " ".join(ow[:k]) if len(ow) >= k else pair[1]


def make_episode(pairs, rng, mode):
    """mode: (n_sup, n_q). Returns (support_rows, query_rows)."""
    idx = list(range(len(pairs)))
    rng.shuffle(idx)
    n_sup, n_q = mode
    n_sup = min(n_sup, len(idx) - 1)
    n_q = min(n_q, len(idx) - n_sup, 8)
    sup_idx = sorted(idx[:n_sup])
    q_idx = sorted(idx[n_sup:n_sup + n_q])
    rng.shuffle(sup_idx)                     # FAQ#7 support order shuffle
    sup = [_truncate(pairs[i], rng) for i in sup_idx]
    qry = [(pairs[i][0], pairs[i][1]) for i in q_idx]
    return sup, qry


class Task3V3Dataset(Dataset):
    """Episodes over train_full machines. 60/25/15 support composition."""

    MODES = [(10, 3), (6, 5), (7, 6)]       # weights .60/.25/.15
    MODE_W = [0.60, 0.25, 0.15]

    def __init__(self, split_name="train_full", seed=42, max_len=1664,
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
        return self.pairs_by_tid[tid]

    def __getitem__(self, idx):
        rng = random.Random(self.seed * 1000003 + idx * 7919 + self.epoch)
        tid = self.machines[idx]
        pairs = self._pairs(tid)
        if self.split_name_is_val():
            sup_idx, q_idx = self._val_indices(tid)
            sup = [_truncate(pairs[i], rng) for i in sup_idx]
            qry = [(pairs[i][0], pairs[i][1]) for i in q_idx]
        else:
            r = rng.random()
            cum = 0.0; mode = self.MODES[-1]
            for m, w in zip(self.MODES, self.MODE_W):
                cum += w
                if r < cum:
                    mode = m; break
            sup, qry = make_episode(pairs, rng, mode)
        return self._pack(sup, qry, tid, idx)

    def split_name_is_val(self):
        return getattr(self, "_is_val", False)

    def _val_indices(self, tid):
        raise NotImplementedError

    def _pack(self, sup, qry, tid, idx):
        acc, slot_infos, meta = pack_episode(sup, qry)
        d = acc.finalize(self.max_len)
        # truncate slot_infos beyond max_len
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

    def _val_indices(self, tid):
        if "val_T" in self.split and tid in self.split["val_T"]:
            info = self.split["val_T"][tid]
            return info["support"], info["query"][:5]
        info = self.split["val_TR"][tid]
        ctx = info["context"]
        k = min(len(ctx), 7)
        return ctx[:k], info["query"]

    def __getitem__(self, idx):
        # deterministic: optionally permute support order (TTA handled in infer)
        rng = random.Random(self.seed * 977 + idx * 131 + self.epoch)
        tid = self.machines[idx]
        pairs = self._pairs(tid)
        sup_idx, q_idx = self._val_indices(tid)
        sup_idx = list(sup_idx)
        rng.shuffle(sup_idx)
        sup = [_truncate(pairs[i], rng, prob=0.0) for i in sup_idx]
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
        out = []
        for i in range(0, len(idx), self.bs):
            b = idx[i:i + self.bs]
            if self.drop_last and len(b) < self.bs:
                continue
            out.append(b)
        return out

    def __iter__(self):
        batches = self._batches()
        for i, b in enumerate(batches):
            if i % self.world_size == self.rank:
                yield b

    def __len__(self):
        n = len(self._batches())
        return n // self.world_size + (1 if n % self.world_size > self.rank else 0) \
            if self.world_size > 1 else n
