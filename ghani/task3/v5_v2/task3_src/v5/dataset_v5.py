"""v5 dataset — (idx,epoch) anti-frozen sampler, chain packing, profile."""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from featurizer_v5 import (pack_episode_v5, compute_machine_profile,
                           MAX_OUT_SLOTS, N_CLASSES, N_DIFF,
                           N_PHON, N_SHIFT, N_VSHIFT, N_DLEN, N_REL,
                           MAX_WLEN, MAX_WPOS, MAX_CPOS, MAX_RCPOS, MAX_ROPE,
                           VOCAB_SIZE)
from common.splits import load_split, find_data_dir, build_pairs_by_tid

INT_KEYS = ["ids", "role", "wpos", "cpos", "rcpos", "wlen",
            "af", "ar", "am1", "am2", "ap1", "afc", "alv", "arp",
            "fsh", "rsh", "rgsh", "m1sh", "m2sh", "p1sh", "vsh", "dlen"]
FEAT_KEYS = INT_KEYS + ["cnt_word", "cnt_char", "dflags"]
Q_MAX = 6

_PB = None


def _pairs_by_tid():
    global _PB
    if _PB is None:
        df = pd.read_csv(find_data_dir() / "train.csv", keep_default_na=False)
        _PB = build_pairs_by_tid(df)
    return _PB


def _truncate(pair, rng, prob=0.35, min_keep=1):
    if rng.random() > prob:
        return pair
    iw = pair[0].split(" "); ow = pair[1].split(" ")
    if len(iw) <= min_keep:
        return pair
    k = rng.randint(min_keep, len(iw))
    ow_t = ow[:k] if len(ow) >= k else ow
    return " ".join(iw[:k]), " ".join(ow_t)


def _prefix_variant(pair, rng):
    iw = pair[0].split(" "); ow = pair[1].split(" ")
    if len(iw) <= 1:
        return None
    k = rng.randint(1, len(iw) - 1) if len(iw) > 2 else 1
    ow_t = ow[:k] if len(ow) >= k else ow
    return (" ".join(iw[:k]), " ".join(ow_t))


def make_episode(pairs, rng):
    """Compose support + up to Q_MAX unique queries. NEVER truncates support."""
    n = len(pairs)
    idx = list(range(n))
    rng.shuffle(idx)
    if n == 13:
        r = rng.random()
        if r < 0.60:
            pool = list(range(8))
            rng.shuffle(pool)
            sup_idx = sorted(pool[:6])
        elif r < 0.85:
            k_sup = rng.choice([8, 9, 10, 11])
            sup_idx = sorted(idx[:k_sup])
        else:
            pool = list(range(8))
            rng.shuffle(pool)
            sup_idx = sorted(pool[:rng.choice([4, 5])])
    else:                                  # n == 10 (val_TR machines)
        sup_idx = sorted(idx[:rng.choice([5, 6, 7])])
    sup_set = set(sup_idx)
    non_sup = [i for i in idx if i not in sup_set]
    sup = [pairs[i] for i in sup_idx]
    rng.shuffle(sup)
    seen = set()
    qry = []
    for i in non_sup:
        if len(qry) >= Q_MAX:
            break
        key = pairs[i]
        if key not in seen:
            seen.add(key); qry.append(key)
    tries = 0
    while len(qry) < Q_MAX and tries < 90 and non_sup:
        tries += 1
        v = _prefix_variant(pairs[rng.choice(non_sup)], rng)
        if v is None or v in seen:
            continue
        if any(v[0] == s[0] for s in sup):
            continue
        seen.add(v); qry.append(v)
    return sup, qry[:Q_MAX]


class Task3V5Dataset(Dataset):
    """Episodes over train_full machines (val_TR-safe via index filter).

    __getitem__ accepts either idx or (idx, epoch) tuple — the tuple form
    defeats persistent_workers freezing ds.epoch (T17)."""

    def __init__(self, split_name="train_full", seed=42, max_len=1920,
                 smoke_machines=None, only_last_slot_meta=False):
        self.split = load_split()
        self.pairs_by_tid = _pairs_by_tid()
        self.seed = seed
        self.max_len = max_len
        self.only_last = only_last_slot_meta
        if split_name == "train_full":
            self.machines = sorted(self.split["train_full"].keys())
        else:
            self.machines = sorted(self.split[split_name].keys())
        if smoke_machines:
            self.machines = self.machines[:smoke_machines]
        self.epoch = 0
        self._is_val = False

    def __len__(self):
        return len(self.machines)

    def _pairs(self, tid):
        idxs = self.split["train_full"][tid]
        allp = self.pairs_by_tid[tid]
        return [allp[i] for i in idxs]

    def est_len(self, idx):
        tid = self.machines[idx]
        pairs = self._pairs(tid)
        chars = sum(len(a) + len(b) for a, b in pairs)
        return int(chars / 3.2)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            idx, epoch = key
        else:
            idx, epoch = key, self.epoch
        rng = random.Random(self.seed * 1000003 + idx * 7919 + epoch)
        tid = self.machines[idx]
        pairs = self._pairs(tid)
        if self._is_val:
            sup_idx, q_idx = self._val_indices(tid)
            sup = [pairs[i] for i in sup_idx]
            qry = [(pairs[i][0], pairs[i][1]) for i in q_idx]
        else:
            sup, qry = make_episode(pairs, rng)
        return self._pack(sup, qry, tid, idx)

    def _val_indices(self, tid):
        raise NotImplementedError

    def _pack(self, sup, qry, tid, idx):
        acc, wrecs, meta = pack_episode_v5(
            sup, qry, max_len=self.max_len,
            only_last_slot_meta=self.only_last)
        d = acc.finalize(self.max_len)
        T = d["valid_len"]
        # finalize() may truncate at max_len — sanitize every absolute
        # position reference so nothing indexes beyond valid_len.
        kept = []
        for w in wrecs:
            if w["slot_start"] + MAX_OUT_SLOTS > T:
                continue
            w = dict(w)
            if w["qin_start"] >= T:
                w["qin_start"], w["qin_len"] = -1, 0
            elif w["qin_start"] >= 0:
                w["qin_len"] = min(w["qin_len"], T - w["qin_start"])
            if w["qm_pos"] >= T:
                w["qm_pos"] = -1
            kept.append(w)
        wrecs = kept
        q_m_pos = [[p if 0 <= p < T else -1 for p in row]
                   for row in meta["q_m_pos"]]
        sup_m = [m if 0 <= m < T else -1 for m in meta["sup_m_idx"]]
        prof = compute_machine_profile(sup)
        item = {"tid": tid, "midx": idx, "valid_len": T,
                "group_id": meta["group_id"][:T],
                "rope_pos": meta["rope_pos"][:T],
                "word_records": wrecs,
                "n_query": len(meta["q_ends"]),
                "q_m_pos": q_m_pos,
                "machine_profile": prof,
                "sup_m_idx": np.asarray(sup_m, dtype=np.int64),
                "sup_m_mask": np.asarray([m >= 0 for m in sup_m],
                                         dtype=bool)}
        for k in FEAT_KEYS:
            item[k] = d[k][:T]
        return item


class TrainV5Dataset(Task3V5Dataset):
    pass


class ValT5Dataset(Task3V5Dataset):
    """val_T: support + up to 5 queries; val_TR: context + full queries."""

    def __init__(self, split_name="val_T", seed=42, max_len=1920,
                 smoke_machines=None, n_perms=1):
        super().__init__(split_name=split_name, seed=seed, max_len=max_len,
                         smoke_machines=smoke_machines,
                         only_last_slot_meta=True)
        self._is_val = True
        self.n_perms = n_perms

    def _pairs(self, tid):
        return self.pairs_by_tid[tid]

    def _val_indices(self, tid):
        if "val_T" in self.split and tid in self.split["val_T"]:
            info = self.split["val_T"][tid]
            return info["support"], info["query"][:5]
        info = self.split["val_TR"][tid]
        return list(info["context"]), list(info["query"])

    def __getitem__(self, key):
        if isinstance(key, tuple):
            idx, epoch = key
        else:
            idx, epoch = key, self.epoch
        rng = random.Random(self.seed * 977 + idx * 131 + epoch)
        tid = self.machines[idx]
        pairs = self._pairs(tid)
        sup_idx, q_idx = self._val_indices(tid)
        sup_idx = list(sup_idx)
        rng.shuffle(sup_idx)
        sup = [pairs[i] for i in sup_idx]
        qry = [(pairs[i][0], pairs[i][1]) for i in q_idx]
        return self._pack(sup, qry, tid, idx)


def collate_v5(batch, pad_multiple=64):
    """Pad variable-length episodes to [B,T]; flatten all supervised words.

    Training: N_words >= B (every chain word supervised).
    Inference (only_last_slot_meta=True): N_words == B (final word only)."""
    B = len(batch)
    T = max(it["valid_len"] for it in batch)
    T = int(math.ceil(T / pad_multiple) * pad_multiple)
    out = {"B": B, "T": T}
    for k in INT_KEYS:
        t = torch.zeros(B, T, dtype=torch.long)
        for b, it in enumerate(batch):
            n = it["valid_len"]
            t[b, :n] = torch.as_tensor(np.asarray(it[k][:n]),
                                       dtype=torch.long)
        out[k] = t
    for k in ["cnt_word", "cnt_char"]:
        t = torch.zeros(B, T, N_CLASSES, dtype=torch.float32)
        for b, it in enumerate(batch):
            n = it["valid_len"]
            t[b, :n] = torch.as_tensor(np.asarray(it[k][:n]),
                                       dtype=torch.float32)
        out[k] = t
    t = torch.zeros(B, T, N_DIFF, dtype=torch.float32)
    for b, it in enumerate(batch):
        n = it["valid_len"]
        t[b, :n] = torch.as_tensor(np.asarray(it["dflags"][:n]),
                                   dtype=torch.float32)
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
    out["machine_profile"] = torch.stack(
        [torch.as_tensor(it["machine_profile"], dtype=torch.float32)
         for it in batch])
    out["sup_m_idx"] = torch.stack(
        [torch.as_tensor(it["sup_m_idx"], dtype=torch.long) for it in batch])
    out["sup_m_mask"] = torch.stack(
        [torch.as_tensor(it["sup_m_mask"], dtype=torch.bool) for it in batch])
    # flatten supervised word records
    slot_idx, slot_batch, qin_start, qin_len = [], [], [], []
    qm_idx, qm_mask, is_final, word_w = [], [], [], []
    ys, yws, ylens = [], [], []
    for b, it in enumerate(batch):
        for w in it["word_records"]:
            slot_idx.append(w["slot_start"])
            slot_batch.append(b)
            qin_start.append(w["qin_start"] if w["qin_start"] >= 0 else 0)
            qin_len.append(w["qin_len"])
            qmp = it["q_m_pos"][w["query_idx"]]
            qm_idx.append(qmp)
            qm_mask.append([p >= 0 for p in qmp])
            is_final.append(w["is_final"])
            word_w.append(w["word_w"])
            ys.append(w["y"]); yws.append(w["yw"]); ylens.append(w["y_len"])
    n_y = len(ys)
    out["slot_idx"] = torch.as_tensor(slot_idx, dtype=torch.long)
    out["slot_batch"] = torch.as_tensor(slot_batch, dtype=torch.long)
    out["qin_start"] = torch.as_tensor(qin_start, dtype=torch.long)
    out["qin_len"] = torch.as_tensor(qin_len, dtype=torch.long)
    out["q_m_idx"] = torch.as_tensor(qm_idx, dtype=torch.long)
    out["q_m_mask"] = torch.as_tensor(qm_mask, dtype=torch.bool)
    out["is_final"] = torch.as_tensor(is_final, dtype=torch.bool)
    out["word_w"] = torch.as_tensor(word_w, dtype=torch.float32)
    out["y"] = (torch.stack([torch.as_tensor(y) for y in ys])
                if n_y else torch.zeros(0, MAX_OUT_SLOTS, dtype=torch.long))
    out["yw"] = (torch.stack([torch.as_tensor(yw) for yw in yws])
                 if n_y else torch.zeros(0, MAX_OUT_SLOTS))
    out["y_len"] = (torch.as_tensor(ylens, dtype=torch.long)
                    if n_y else torch.zeros(0, dtype=torch.long))
    out["meta"] = batch
    return out


class BucketBatchSampler:
    """Yields (idx, epoch) tuples — epoch baked into every index so
    persistent_workers can never freeze ds.epoch (T17)."""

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
        for i, b in enumerate(self._batches()):
            if i % self.world_size == self.rank:
                yield [(j, self.epoch) for j in b]

    def __len__(self):
        n = len(self._batches())
        return n // self.world_size + (1 if n % self.world_size > self.rank else 0) \
            if self.world_size > 1 else n
