"""v2 dataset: encoder/decoder episode split + real-prefix truncation.

Uses split_v1_seed42.json train_full (29,750 machines). Each __getitem__
returns one machine: encoder support block + list of decoder queries.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from tokenizer_v2 import (PAD_ID, encode_sentence_interleaved,
                          encode_support_block, VOCAB_SIZE)
from common.splits import TASK3, load_split

MAX_ENC_LEN = 2048
MAX_DEC_LEN = 256
ENC_PAD_MULT = 64
DEC_PAD_MULT = 32

_CACHE = TASK3 / "cache" / "split_v1_seed42.json"


def _pairs_for_machine(pairs_df_slice):
    return [(r.input_sentence, r.output_sentence)
            for r in pairs_df_slice.itertuples()]


def build_machine_pairs(split_name: str = "train_full") -> list[list[tuple[str, str]]]:
    """Return list over machines of [(in,out), ...] preserving row order."""
    sp = load_split(_CACHE)
    out = []
    for m in sp[split_name]["machines"]:
        df = m["pairs"] if isinstance(m, dict) and "pairs" in m else None
        out.append(df)
    return out


class MachinePairs:
    """Lazily materialize per-machine pair lists from the split cache."""

    def __init__(self, split_name: str = "train_full"):
        self.split_name = split_name
        sp = load_split(_CACHE)
        self.machines = sp[split_name]["machines"]
        self.n = len(self.machines)
        self._est = None

    def pairs(self, idx: int):
        m = self.machines[idx]
        if isinstance(m, dict):
            return m["pairs"]
        return m

    def est_enc_len(self, idx: int) -> int:
        if self._est is None:
            self._est = [0] * self.n
        if self._est[idx] == 0:
            tot = 0
            for s_in, s_out in self.pairs(idx):
                tot += len(s_in) + len(s_out) + 16
            self._est[idx] = tot
        return self._est[idx]


def _truncate_prefix(pair: tuple[str, str], min_keep: int,
                     prob: float, rng: random.Random):
    s_in, s_out = pair
    wi = s_in.split(" ")
    wo = s_out.split(" ")
    if len(wi) >= min_keep + 1 and rng.random() < prob:
        lnew = rng.randint(min_keep, len(wi) - 1)
        return (" ".join(wi[:lnew]), " ".join(wo[:lnew]))
    return pair


def make_episode(pairs: list[tuple[str, str]], seed: int, epoch: int, idx: int,
                 max_enc_len: int = MAX_ENC_LEN, max_dec_len: int = MAX_DEC_len if False else MAX_DEC_LEN):
    rng = random.Random(seed * 1_000_003 + epoch * 10_007 + idx)
    long_pool = pairs[:8]
    short_pool = pairs[8:]
    n = len(pairs)
    if n == 13:
        r = rng.random()
        if r < 0.60:
            sup = rng.sample(long_pool, 6)
            rest_long = [p for p in long_pool if p not in sup]
            # decoder: 5 short + 1 of remaining long
            extra = [rng.choice(rest_long)]
            queries = short_pool + extra
        elif r < 0.85:
            k_sup = rng.choice([8, 9, 10, 11])
            sup = rng.sample(pairs, k_sup)
            sup_set = set(map(id, sup))
            queries = [p for p in pairs if id(p) not in sup_set]
        else:
            k_sup = rng.choice([4, 5])
            sup = rng.sample(long_pool, k_sup)
            rest_long = [p for p in long_pool if p not in sup]
            extra = [rng.choice(rest_long)]
            queries = short_pool + extra
    elif n == 10:
        k_sup = rng.choice([5, 6, 7])
        sup = rng.sample(pairs, k_sup)
        sup_ids = set(map(id, sup))
        queries = [p for p in pairs if id(p) not in sup_ids]
    else:
        # fallback: half/half
        k_sup = max(1, n // 2)
        sup = rng.sample(pairs, k_sup)
        sup_ids = set(map(id, sup))
        queries = [p for p in pairs if id(p) not in sup_ids]

    # real-prefix truncation (deterministic left-to-right -> 100% legal)
    queries = [_truncate_prefix(q, 2, 0.30, rng) for q in queries]
    sup = [_truncate_prefix(s, 4, 0.20, rng) for s in sup]

    # encode support, drop from the end if over max_enc_len
    sup_dicts = [encode_sentence_interleaved(a, b) for a, b in sup]
    # strip loss_weights (not needed for encoder)
    enc_ids: list[int] = []
    enc_role: list[int] = []
    enc_wpos: list[int] = []
    enc_cpos: list[int] = []
    enc_rcpos: list[int] = []

    def _emit(d):
        nonlocal enc_ids, enc_role, enc_wpos, enc_cpos, enc_rcpos
        enc_ids += d["ids"]; enc_role += d["role"]; enc_wpos += d["wpos"]
        enc_cpos += d["cpos"]; enc_rcpos += d["rcpos"]

    _emit({"ids": [1], "role": [0], "wpos": [0], "cpos": [0], "rcpos": [0]})  # BOS
    for d in sup_dicts:
        if len(enc_ids) + len(d["ids"]) > max_enc_len:
            break  # drop support from the end at sentence boundary
        _emit(d)

    decs = []
    for q_in, q_out in queries:
        d = encode_sentence_interleaved(q_in, q_out)
        n_in = len(d["ids"]) - 1
        if n_in > max_dec_len:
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
                 max_enc_len: int = MAX_ENC_LEN, max_dec_len: int = MAX_DEC_LEN):
        self.mp = MachinePairs(split_name)
        self.seed = seed
        self.epoch = 0
        self.max_enc_len = max_enc_len
        self.max_dec_len = max_dec_len

    def __len__(self):
        return self.mp.n

    def est_enc_len(self, idx):
        return self.mp.est_enc_len(idx)

    def __getitem__(self, idx):
        pairs = self.mp.pairs(idx)
        return make_episode(pairs, self.seed, self.epoch, idx,
                            self.max_enc_len, self.max_dec_len)


def _pad_to(x, mult, fill):
    n = len(x)
    pad = (-n) % mult
    return x + [fill] * pad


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
        enc_ids[i, :n] = torch.tensor(m["enc_ids"], dtype=torch.long)
        enc_role[i, :n] = torch.tensor(m["enc_role"], dtype=torch.long)
        enc_wpos[i, :n] = torch.tensor(m["enc_wpos"], dtype=torch.long)
        enc_cpos[i, :n] = torch.tensor(m["enc_cpos"], dtype=torch.long)
        enc_rcpos[i, :n] = torch.tensor(m["enc_rcpos"], dtype=torch.long)
        enc_pad[i, :n] = True

    dec_items = []
    enc_idx_list = []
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
        dec_ids[i, :n] = torch.tensor(q["dec_ids"], dtype=torch.long)
        dec_role[i, :n] = torch.tensor(q["dec_role"], dtype=torch.long)
        dec_wpos[i, :n] = torch.tensor(q["dec_wpos"], dtype=torch.long)
        dec_cpos[i, :n] = torch.tensor(q["dec_cpos"], dtype=torch.long)
        dec_rcpos[i, :n] = torch.tensor(q["dec_rcpos"], dtype=torch.long)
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
        "B_enc": B_enc, "B_dec": B_dec,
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

    def __iter__(self):
        n = len(self.ds)
        rng = random.Random(self.seed * 7919 + self.epoch * 104729 + self.rank)
        order = list(range(n))
        rng.shuffle(order)
        batches = []
        BLOCK = 512
        for b0 in range(0, n, BLOCK):
            block = order[b0:b0 + BLOCK]
            block.sort(key=self.ds.est_enc_len)
            for i in range(0, len(block) - self.bs + 1, self.bs):
                batches.append(block[i:i + self.bs])
        # shard: equal steps per rank, drop remainder
        usable = (len(batches) // self.world) * self.world
        batches = batches[:usable]
        for i in range(self.rank, len(batches), self.world):
            yield batches[i]

    def __len__(self):
        n = len(self.ds)
        BLOCK = 512
        total = 0
        for b0 in range(0, n, BLOCK):
            total += max(0, (min(BLOCK, n - b0) - self.bs + 1) // self.bs * self.bs)
        nb = total // self.bs
        return nb // self.world
