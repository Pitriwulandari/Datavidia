"""v2 dataset: encoder/decoder episode split + real-prefix truncation.

Uses split_v1_seed42.json (train_full: 29,750 machines; val_TR machines have
10 context rows). Each __getitem__ returns one machine: encoder support
block + list of decoder queries.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from tokenizer_v2 import encode_sentence_interleaved
from common.splits import load_split, find_data_dir, build_pairs_by_tid

TASK3 = Path(__file__).resolve().parents[2]  # ghani/task3
MAX_ENC_LEN = 2048
MAX_DEC_LEN = 256
ENC_PAD_MULT = 64
DEC_PAD_MULT = 32
_SPLIT_CACHE = TASK3 / "cache" / "split_v1_seed42.json"

_pairs_cache: dict[str, list] = {}


def _load_pairs_by_tid() -> dict[str, list[tuple[str, str]]]:
    if "p" not in _pairs_cache:
        df = pd.read_csv(find_data_dir() / "train.csv", keep_default_na=False)
        _pairs_cache["p"] = build_pairs_by_tid(df)
    return _pairs_cache["p"]


class MachinePairs:
    """Ordered machine list for a split + allowed row indices per machine."""

    def __init__(self, split_name: str = "train_full", seed: int = 42,
                 max_enc_len: int = MAX_ENC_LEN, max_dec_len: int = MAX_DEC_LEN,
                 limit: int | None = None):
        self.split_name = split_name
        sp = load_split(_SPLIT_CACHE)
        info = sp[split_name]
        if split_name == "train_full":
            self.tids = list(info.keys())
            self.row_idx = {t: info[t] for t in self.tids}
        elif split_name == "val_T":
            self.tids = sorted(info.keys())
            # support rows -> encoder-side pool, query rows -> decoder queries
            self.row_idx = {t: list(range(13)) for t in self.tids}
            self.val_T_info = info
        elif split_name == "val_TR":
            self.tids = sorted(info.keys())
            self.row_idx = {t: info[t]["context"] for t in self.tids}
            self.val_TR_info = info
        else:
            raise ValueError(split_name)
        if limit is not None:
            self.tids = self.tids[:limit]
            self.row_idx = {t: self.row_idx[t] for t in self.tids}
        self.n = len(self.tids)
        self._pairs_by_tid = _load_pairs_by_tid()
        self._est = [0] * self.n

    def pairs(self, idx: int) -> list[tuple[str, str]]:
        tid = self.tids[idx]
        rows = self.row_idx[tid]
        allp = self._pairs_by_tid[tid]
        return [allp[i] for i in rows]

    def est_enc_len(self, idx: int) -> int:
        if self._est[idx] == 0:
            tot = 0
            for s_in, s_out in self.pairs(idx):
                tot += len(s_in) + len(s_out) + 16
            self._est[idx] = max(tot, 1)
        return self._est[idx]


def _truncate_prefix(pair, min_keep: int, prob: float, rng):
    s_in, s_out = pair
    wi = s_in.split(" ")
    if len(wi) >= min_keep + 1 and rng.random() < prob:
        lnew = rng.randint(min_keep, len(wi) - 1)
        return (" ".join(wi[:lnew]), " ".join(s_out.split(" ")[:lnew]))
    return pair


def make_episode(pairs, seed, epoch, idx,
                 max_enc_len=MAX_ENC_LEN, max_dec_len=MAX_DEC_LEN):
    """One machine -> {enc_*, queries:[dec_*]}. Index-based selection."""
    rng = random.Random(seed * 1_000_003 + epoch * 10_007 + idx)
    n = len(pairs)
    long_pool = list(range(8)) if n >= 13 else list(range(n))
    short_pool = list(range(8, n)) if n >= 13 else []

    if n == 13:
        r = rng.random()
        if r < 0.60:
            sup_i = set(rng.sample(long_pool, 6))
            rest_long = [i for i in long_pool if i not in sup_i]
            extra_i = rng.choice(rest_long)
            query_i = short_pool + [extra_i]
        elif r < 0.85:
            k_sup = rng.choice([8, 9, 10, 11])
            sup_i = set(rng.sample(range(n), k_sup))
            query_i = [i for i in range(n) if i not in sup_i]
        else:
            k_sup = rng.choice([4, 5])
            sup_i = set(rng.sample(long_pool, k_sup))
            rest_long = [i for i in long_pool if i not in sup_i]
            extra_i = rng.choice(rest_long)
            query_i = short_pool + [extra_i]
    elif n == 10:
        k_sup = rng.choice([5, 6, 7])
        sup_i = set(rng.sample(range(n), k_sup))
        query_i = [i for i in range(n) if i not in sup_i]
    else:
        k_sup = max(1, n // 2)
        sup_i = set(rng.sample(range(n), k_sup))
        query_i = [i for i in range(n) if i not in sup_i]

    sup_order = list(sup_i)
    rng.shuffle(sup_order)
    sup_pairs = [_truncate_prefix(pairs[i], 4, 0.20, rng)
                 for i in sup_order]
    query_pairs = [_truncate_prefix(pairs[i], 1, 0.30, rng)
                   for i in query_i]

    # encode support sentences; drop from the end at sentence boundary
    enc_ids: list[int] = [1]          # BOS_ID
    enc_role: list[int] = [0]
    enc_wpos: list[int] = [0]
    enc_cpos: list[int] = [0]
    enc_rcpos: list[int] = [0]
    for s_in, s_out in sup_pairs:
        d = encode_sentence_interleaved(s_in, s_out)
        if len(enc_ids) + len(d["ids"]) > max_enc_len:
            break
        enc_ids += d["ids"]; enc_role += d["role"]; enc_wpos += d["wpos"]
        enc_cpos += d["cpos"]; enc_rcpos += d["rcpos"]

    decs = []
    for q_in, q_out in query_pairs:
        d = encode_sentence_interleaved(q_in, q_out)
        if len(d["ids"]) - 1 > max_dec_len:
            d = {k: v[: max_dec_len + 1] for k, v in d.items()}
        ids = d["ids"]
        decs.append({
            "dec_ids": ids[:-1],
            "dec_role": d["role"][:-1],
            "dec_wpos": d["wpos"][:-1],
            "dec_cpos": d["cpos"][:-1],
            "dec_rcpos": d["rcpos"][:-1],
            "dec_targets": [t if w > 0 else -100
                            for t, w in zip(ids[1:], d["loss_weights"][1:])],
            "dec_weights": d["loss_weights"][1:],
        })

    return {
        "enc_ids": enc_ids, "enc_role": enc_role, "enc_wpos": enc_wpos,
        "enc_cpos": enc_cpos, "enc_rcpos": enc_rcpos,
        "queries": decs,
    }


class Task3V2Dataset(Dataset):
    def __init__(self, split_name: str = "train_full", seed: int = 42,
                 max_enc_len: int = MAX_ENC_LEN, max_dec_len: int = MAX_DEC_LEN,
                 limit: int | None = None):
        self.mp = MachinePairs(split_name, limit=limit)
        self.seed = seed
        self.epoch = 0
        self.max_enc_len = max_enc_len
        self.max_dec_len = max_dec_len

    def __len__(self):
        return self.mp.n

    def est_enc_len(self, idx):
        return self.mp.est_enc_len(idx)

    def __getitem__(self, idx):
        return make_episode(self.mp.pairs(idx), self.seed, self.epoch, idx,
                            self.max_enc_len, self.max_dec_len)


def collate_v2(batch):
    """batch: list of machine dicts -> padded tensors + enc_idx."""
    B_enc = len(batch)
    enc_len = max(len(m["enc_ids"]) for m in batch)
    enc_len = int(math.ceil(enc_len / ENC_PAD_MULT) * ENC_PAD_MULT)
    enc_ids = torch.zeros(B_enc, enc_len, dtype=torch.long)
    enc_role = torch.zeros(B_enc, enc_len, dtype=torch.long)
    enc_wpos = torch.zeros(B_enc, enc_len, dtype=torch.long)
    enc_cpos = torch.zeros(B_enc, enc_len, dtype=torch.long)
    enc_rcpos = torch.zeros(B_enc, enc_len, dtype=torch.long)
    enc_pad = torch.zeros(B_enc, enc_len, dtype=torch.bool)
    for i, m in enumerate(batch):
        n = len(m["enc_ids"])
        for key, t in (("enc_ids", enc_ids), ("enc_role", enc_role),
                       ("enc_wpos", enc_wpos), ("enc_cpos", enc_cpos),
                       ("enc_rcpos", enc_rcpos)):
            t[i, :n] = torch.tensor(m[key], dtype=torch.long)
        enc_pad[i, :n] = True

    dec_items, enc_idx_list = [], []
    for i, m in enumerate(batch):
        for q in m["queries"]:
            dec_items.append(q)
            enc_idx_list.append(i)
    B_dec = len(dec_items)
    dec_len = max(len(q["dec_ids"]) for q in dec_items)
    dec_len = int(math.ceil(dec_len / DEC_PAD_MULT) * DEC_PAD_MULT)
    dec_ids = torch.zeros(B_dec, dec_len, dtype=torch.long)
    dec_role = torch.zeros(B_dec, dec_len, dtype=torch.long)
    dec_wpos = torch.zeros(B_dec, dec_len, dtype=torch.long)
    dec_cpos = torch.zeros(B_dec, dec_len, dtype=torch.long)
    dec_rcpos = torch.zeros(B_dec, dec_len, dtype=torch.long)
    dec_tgt = torch.full((B_dec, dec_len), -100, dtype=torch.long)
    dec_w = torch.zeros(B_dec, dec_len, dtype=torch.float32)
    for i, q in enumerate(dec_items):
        n = len(q["dec_ids"])
        for key, t in (("dec_ids", dec_ids), ("dec_role", dec_role),
                       ("dec_wpos", dec_wpos), ("dec_cpos", dec_cpos),
                       ("dec_rcpos", dec_rcpos)):
            t[i, :n] = torch.tensor(q[key], dtype=torch.long)
        tn = len(q["dec_targets"])
        dec_tgt[i, :tn] = torch.tensor(q["dec_targets"], dtype=torch.long)
        dec_w[i, :tn] = torch.tensor(q["dec_weights"], dtype=torch.float32)

    return {
        "enc_ids": enc_ids, "enc_role": enc_role, "enc_wpos": enc_wpos,
        "enc_cpos": enc_cpos, "enc_rcpos": enc_rcpos, "enc_pad_mask": enc_pad,
        "dec_ids": dec_ids, "dec_role": dec_role, "dec_wpos": dec_wpos,
        "dec_cpos": dec_cpos, "dec_rcpos": dec_rcpos,
        "dec_targets": dec_tgt, "dec_weights": dec_w,
        "enc_idx": torch.tensor(enc_idx_list, dtype=torch.long),
    }


class BucketBatchSampler:
    """Length-bucketed batches; block-shuffle 512, sort by est enc len,
    split to batch_size, shard across ranks, drop_last for equal steps."""

    def __init__(self, dataset: Task3V2Dataset, batch_size: int,
                 world_size: int = 1, rank: int = 0, seed: int = 42):
        self.ds = dataset
        self.bs = batch_size
        self.world = world_size
        self.rank = rank
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, e: int):
        self.epoch = e
        self.ds.epoch = e

    def _batches(self):
        n = len(self.ds)
        rng = random.Random(self.seed * 7919 + self.epoch * 104729)
        order = list(range(n))
        rng.shuffle(order)
        batches = []
        BLOCK = 512
        for b0 in range(0, n, BLOCK):
            block = order[b0:b0 + BLOCK]
            block.sort(key=self.ds.est_enc_len)
            for i in range(0, len(block) - self.bs + 1, self.bs):
                batches.append(block[i:i + self.bs])
        return batches

    def __iter__(self):
        batches = self._batches()
        usable = (len(batches) // self.world) * self.world
        batches = batches[:usable]
        for i in range(self.rank, len(batches), self.world):
            yield batches[i]

    def __len__(self):
        return len(self._batches()) // self.world
