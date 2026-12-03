"""v5_chain inference — single-forward-pass multi-hypothesis top-2 + perm TTA.

ZERO autoregressive decoding: all 22 slot positions scored in one pass.
Candidates = per-hyp greedy slot paths + single-position runner-up flips,
marginalized (logsumexp) over K=4 hyps and support permutations.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_SRC = Path(__file__).resolve().parents[1]
for _p in [_SRC, _SRC / "v5", _SRC / "common"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import splits as splits_mod          # noqa: E402
from common import submission as submission_mod  # noqa: E402
from common.metrics import classify_machine_family, evaluate_records  # noqa: E402
from featurizer_v5 import (pack_episode_v5, compute_machine_profile,
                           EOS_ID, MAX_OUT_SLOTS,  # noqa: E402
                           OI2A)
from dataset_v5 import collate_v5, FEAT_KEYS       # noqa: E402
from model_v5 import V5Model, CONFIGS              # noqa: E402

SEED = 123
MAX_LEN = 2048


def _sanitize_pack(d, wrecs, meta):
    vl = d["valid_len"]
    kept = []
    for w in wrecs:
        if w["slot_start"] + MAX_OUT_SLOTS > vl:
            continue
        w = dict(w)
        if w["qin_start"] >= vl:
            w["qin_start"], w["qin_len"] = -1, 0
        elif w["qin_start"] >= 0:
            w["qin_len"] = min(w["qin_len"], vl - w["qin_start"])
        if w["qm_pos"] >= vl:
            w["qm_pos"] = -1
        kept.append(w)
    q_m_pos = [[p if 0 <= p < vl else -1 for p in row]
               for row in meta["q_m_pos"]]
    sup_m = [m if 0 <= m < vl else -1 for m in meta["sup_m_idx"]]
    return kept, q_m_pos, sup_m


def load_checkpoint(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", CONFIGS["v5_chain"])
    model = V5Model(**{k: v for k, v in cfg.items()})
    state = ck.get("model", ck.get("state_dict", ck))
    model.load_state_dict(state)
    model.to(device).eval()
    return model, ck


@torch.no_grad()
def _forward_machine(model, support_pairs, query_inputs, device,
                     perm_idx=None, seed=SEED):
    """One forward pass for all queries of a machine.

    Returns (logits_np [N,K,22,27], mix_np [N,K])."""
    pairs = list(support_pairs)
    if perm_idx is not None:
        rng = random.Random(seed * 131 + perm_idx)
        order = list(range(len(pairs)))
        rng.shuffle(order)
        pairs = [pairs[i] for i in order]
    acc, wrecs, meta = pack_episode_v5(
        pairs, [(q, None) for q in query_inputs],
        max_len=MAX_LEN, only_last_slot_meta=True)
    d = acc.finalize(MAX_LEN)
    vl = d["valid_len"]
    wrecs, q_m_pos, sup_m = _sanitize_pack(d, wrecs, meta)
    item = {"tid": "", "midx": 0, "valid_len": vl,
            "group_id": meta["group_id"][:vl],
            "rope_pos": meta["rope_pos"][:vl],
            "word_records": wrecs,
            "q_m_pos": q_m_pos,
            "n_query": len(meta["q_ends"]),
            "machine_profile": compute_machine_profile(pairs),
            "sup_m_idx": np.asarray(sup_m, dtype=np.int64),
            "sup_m_mask": np.asarray(
                [m >= 0 for m in sup_m], dtype=bool)}
    for k in FEAT_KEYS:
        item[k] = d[k][:vl]
    batch = collate_v5([item], pad_multiple=64)
    dev = {k: (v.to(device) if torch.is_tensor(v) else v)
           for k, v in batch.items() if k != "meta"}
    amp_dtype = (torch.bfloat16
                 if (device.type == "cuda" and torch.cuda.is_bf16_supported()
                     and torch.cuda.get_device_capability(device)[0] >= 8)
                 else torch.float16)
    with torch.autocast(device_type="cuda", dtype=amp_dtype,
                        enabled=device.type == "cuda"):
        logits, mix, _, _ = model(dev)
    return logits.float().cpu().numpy(), mix.float().cpu().numpy()


def _decode_candidates(logits_q, mix_q):
    """logits_q [K,22,27], mix_q [K]. -> dict str->score (log-space)."""
    K, L, V = logits_q.shape
    logp = F.log_softmax(torch.as_tensor(logits_q), -1)      # [K,22,27]
    mix_lp = F.log_softmax(torch.as_tensor(mix_q), -1)       # [K]
    cands = {}
    for k in range(K):
        # greedy path: pos0 cannot be EOS
        path = []
        ll = []
        eos_lp = 0.0
        for j in range(L):
            row = logp[k, j].clone()
            if j == 0:
                row[EOS_ID] = -1e9
            c = int(row.argmax())
            if c == EOS_ID:
                eos_lp = float(row[EOS_ID])
                break
            path.append(c)
            ll.append(float(row[c]))
        if not path:
            continue
        base = float(mix_lp[k]) + sum(ll) + eos_lp   # EOS logp included
        s = "".join(OI2A[c] for c in path)
        cands[s] = max(cands.get(s, -1e18), base)
        # single-position runner-up flips
        for j in range(len(path)):
            row = logp[k, j]
            top2 = row.topk(2)
            alt = int(top2.indices[1])
            if alt == EOS_ID or alt == path[j]:
                continue
            var = path.copy()
            var[j] = alt
            vs = "".join(OI2A[c] for c in var)
            delta = float(row[alt]) - ll[j]
            cands[vs] = max(cands.get(vs, -1e18), base + delta)
        # optional L-1 truncation candidate (off-by-one length errors)
        if 1 < len(path) < L:
            j = len(path)
            trunc = path[:-1]
            ts = "".join(OI2A[c] for c in trunc)
            # score: drop last char ll[-1], EOS moves from pos j to j-1
            t_base = (base - ll[-1]
                      - float(logp[k, j, EOS_ID])
                      + float(logp[k, j - 1, EOS_ID]))
            cands[ts] = max(cands.get(ts, -1e18), t_base)
    return cands


def _top2(cands):
    """cands: str->logscore aggregated. Returns (p1,p2,top_list)."""
    if not cands:
        return "a", "a", []
    items = sorted(cands.items(), key=lambda kv: -kv[1])
    mx = items[0][1]
    probs = [(s, math.exp(min(0.0, v - mx))) for s, v in items]
    p1 = probs[0][0]
    p2 = next((s for s, _ in probs[1:] if s != p1), p1)
    top = [{"w": s, "p": round(p, 6)} for s, p in probs[:10]]
    return p1, p2, top


def _perm_items(support_pairs, query_inputs, n_perms, seed):
    """Build collate-ready items for each support permutation.

    only_last_slot_meta=True -> token seq identical to training chain,
    one supervised (final-word) record per query -> bit-aligned logits."""
    prof = compute_machine_profile(support_pairs)
    items = []
    for pi in range(n_perms):
        pairs = list(support_pairs)
        if n_perms > 1:
            rng = random.Random(seed * 131 + pi)
            order = list(range(len(pairs)))
            rng.shuffle(order)
            pairs = [pairs[i] for i in order]
        acc, wrecs, meta = pack_episode_v5(
            pairs, [(q, None) for q in query_inputs],
            max_len=MAX_LEN, only_last_slot_meta=True)
        d = acc.finalize(MAX_LEN)
        vl = d["valid_len"]
        wrecs, q_m_pos, sup_m = _sanitize_pack(d, wrecs, meta)
        item = {"tid": "", "midx": pi, "valid_len": vl,
                "group_id": meta["group_id"][:vl],
                "rope_pos": meta["rope_pos"][:vl],
                "word_records": wrecs,
                "q_m_pos": q_m_pos,
                "n_query": len(meta["q_ends"]),
                "machine_profile": prof,
                "sup_m_idx": np.asarray(sup_m, dtype=np.int64),
                "sup_m_mask": np.asarray(
                    [m >= 0 for m in sup_m], dtype=bool)}
        for k in FEAT_KEYS:
            item[k] = d[k][:vl]
        items.append(item)
    return items


def _forward_items(model, items, device, chunk=8):
    """Batched forward over perm items. Returns list of
    (logits [R,K,22,27], mix [R,K], sub_items) where R = total
    supervised word rows across the chunk."""
    amp_dtype = (torch.bfloat16
                 if (device.type == "cuda" and torch.cuda.is_bf16_supported()
                     and torch.cuda.get_device_capability(device)[0] >= 8)
                 else torch.float16)
    outs = []
    for s in range(0, len(items), chunk):
        sub = items[s:s + chunk]
        batch = collate_v5(sub, pad_multiple=64)
        dev = {k: (v.to(device) if torch.is_tensor(v) else v)
               for k, v in batch.items() if k != "meta"}
        with torch.no_grad(), torch.autocast(
                device_type="cuda", dtype=amp_dtype,
                enabled=device.type == "cuda"):
            logits, mix, _, _ = model(dev)
        outs.append((logits.float().cpu().numpy(),
                     mix.float().cpu().numpy(), sub))
    return outs


def predict_machine_v5(model, support_pairs, query_inputs, device,
                       n_perms=8, seed=SEED):
    """-> list of (p1, p2, info) per query. Batched TTA forward.

    With only_last_slot_meta=True each item yields exactly one row per
    query (its final chain word); rows map back via word_records."""
    n_q = len(query_inputs)
    items = _perm_items(support_pairs, query_inputs, n_perms, seed)
    chunks = _forward_items(model, items, device)
    agg = [dict() for _ in range(n_q)]
    for logits, mix, sub in chunks:
        ptr = 0
        for item in sub:
            wrecs = item["word_records"]
            n_w = len(wrecs)
            if n_w == 0:
                continue
            for r in range(n_w):
                qi = wrecs[r]["query_idx"]
                c = _decode_candidates(logits[ptr + r], mix[ptr + r])
                for st, sc in c.items():
                    agg[qi].setdefault(st, []).append(sc)
            ptr += n_w
    out = []
    for qi in range(n_q):
        merged = {st: float(np.logaddexp.reduce(v)) for st, v in agg[qi].items()}
        p1, p2, top = _top2(merged)
        out.append((p1, p2, {"top10": top, "n_cands": len(merged)}))
    return out


def records_from_probs(probs, split, pairs_by_tid):
    """Reconstruct evaluate_records-compatible records from a merged
    val probs dict {tid#qi: {p1,p2,top10,bucket}}.

    Replays the exact _iter_val_machines ordering (sorted val_T then
    val_TR, query[:5] for T) so (tid, qi) keys map to ground truth."""
    records = []
    for bucket, sname in (("T", "val_T"), ("TR", "val_TR")):
        for tid in sorted(split[sname].keys()):
            info = split[sname][tid]
            allp = pairs_by_tid.get(tid, [])
            if bucket == "T":
                sup_idx = info["support"]
                qidx = info["query"][:5]
            else:
                sup_idx = list(info["context"])
                qidx = list(info["query"])
            sup = [allp[i] for i in sup_idx if i < len(allp)]
            fam = (classify_machine_family(sup) if sup else "unknown")
            for qi, j in enumerate(qidx):
                rec = probs.get(f"{tid}#{qi}")
                if not rec:
                    continue
                inp = allp[j][0] if j < len(allp) else ""
                outp = allp[j][1] if j < len(allp) else ""
                records.append({
                    "bucket": bucket, "family": fam,
                    "m_words": len(inp.split()),
                    "y": outp.split(" ")[-1] if outp.split() else "",
                    "p1": rec["p1"], "p2": rec["p2"]})
    return records


def eval_probs_files(prob_paths, weights, split, pairs_by_tid):
    """Ensemble probs files -> exact evaluate_records report."""
    if weights is None:
        raw_w = [1.0] * len(prob_paths)
    else:
        raw_w = [float(x) for x in weights]
    sw = sum(raw_w)
    if sw <= 0.0:
        norm_w = [1.0 / max(1, len(prob_paths))] * len(prob_paths)
    else:
        norm_w = [x / sw for x in raw_w]
    probs = ensemble_probs_files(prob_paths, norm_w)
    records = records_from_probs(probs, split, pairs_by_tid)
    rep = evaluate_records(records)
    rep["n_keys"] = len(probs)
    rep["n_records"] = len(records)
    rep["weights"] = [round(x, 6) for x in norm_w]
    return rep, probs


# ------------------------------------------------------------- eval / test
def _machine_pairs_for_eval(pairs_by_tid, tid, indices):
    allp = pairs_by_tid[tid]
    return [allp[i] for i in indices]


def _iter_val_machines(split, pairs_by_tid, max_t=None, max_tr=None):
    out = []
    tids_T = sorted(split["val_T"].keys())
    if max_t is not None:
        tids_T = tids_T[:max_t]
    for i, tid in enumerate(tids_T):
        info = split["val_T"][tid]
        allp = pairs_by_tid[tid]
        sup = _machine_pairs_for_eval(pairs_by_tid, tid, info["support"])
        qidx = info["query"]
        q_in = [allp[j][0] for j in qidx]
        ys = [allp[j][1].split(" ")[-1] for j in qidx]
        mws = [len(q.split(" ")) for q in q_in]
        out.append(("T", tid, sup, q_in, ys, mws, i))
    tids_TR = sorted(split["val_TR"].keys())
    if max_tr is not None:
        tids_TR = tids_TR[:max_tr]
    for i, tid in enumerate(tids_TR):
        info = split["val_TR"][tid]
        allp = pairs_by_tid[tid]
        sup = _machine_pairs_for_eval(pairs_by_tid, tid, info["context"])
        qidx = info["query"]
        q_in = [allp[j][0] for j in qidx]
        ys = [allp[j][1].split(" ")[-1] for j in qidx]
        mws = [len(q.split(" ")) for q in q_in]
        out.append(("TR", tid, sup, q_in, ys, mws, i))
    return out


def _records_and_probs(model, machines, device, n_perms,
                       shard_idx, num_shards):
    records, probs = [], {}
    t0 = time.time()
    for mi, (bucket, tid, sup, q_in, ys, mws, midx) in enumerate(machines):
        if midx % num_shards != shard_idx:
            continue
        if mi and mi % 50 == 0:
            print(f"[{bucket}] {mi}/{len(machines)} machines "
                  f"{time.time()-t0:.0f}s", flush=True)
        preds = predict_machine_v5(model, sup, q_in, device,
                                   n_perms=n_perms, seed=SEED)
        fam = classify_machine_family(sup)
        for qi, ((p1, p2, info), y, m) in enumerate(zip(preds, ys, mws)):
            records.append({"bucket": bucket, "family": fam, "m_words": m,
                            "y": y, "p1": p1, "p2": p2, "_midx": midx,
                            "_qi": qi, "_bucket_i": mi})
            probs[f"{tid}#{qi}"] = {
                "p1": p1, "p2": p2, "top10": info.get("top10", []),
                "bucket": bucket}
    return records, probs


def run_eval_val_shard(model, split, train_df, device, n_perms,
                       shard_idx, num_shards, max_val_t, max_val_tr,
                       out_json):
    pairs_by_tid = splits_mod.build_pairs_by_tid(train_df)
    machines = _iter_val_machines(split, pairs_by_tid, max_val_t, max_val_tr)
    records, probs = _records_and_probs(model, machines, device,
                                        n_perms, shard_idx, num_shards)
    payload = {"records": records, "probs": probs,
               "shard_idx": shard_idx, "num_shards": num_shards,
               "n_perms": n_perms}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(payload))
    return payload


def run_eval_val(model, split, train_df, data_dir, device,
                 n_perms=1, max_val_machines=None, max_val_tr_machines=None,
                 out_path=None, out_probs=None):
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        shard = Path(td) / "shard_0_eval.json"
        run_eval_val_shard(model, split, train_df, device, n_perms,
                           0, 1, max_val_machines, max_val_tr_machines, shard)
        met = Path(out_path) if out_path else Path("val_metrics_v5.json")
        pr = Path(out_probs) if out_probs else Path(str(met).replace(
            "metrics", "probs"))
        report = merge_eval_shards([shard], met, pr)
    return report


def merge_eval_shards(shard_paths, out_metrics, out_probs):
    records, probs = [], {}
    for sp in shard_paths:
        d = json.loads(Path(sp).read_text())
        records.extend(d["records"])
        probs.update(d["probs"])
    records.sort(key=lambda r: (r["bucket"], r["_midx"], r["_qi"]))
    for r in records:
        for k in ("_midx", "_qi", "_bucket_i"):
            r.pop(k, None)
    report = evaluate_records(records)
    report["n_perms"] = json.loads(Path(shard_paths[0]).read_text()).get("n_perms")
    Path(out_metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(out_metrics).write_text(json.dumps(report, indent=2))
    Path(out_probs).write_text(json.dumps(probs, indent=2))
    return report




def ensemble_probs_files(prob_paths, weights=None):
    """Merge probs JSON files (top10 {w,p}) into one probs dict.

    p_ens(w) = sum_k wk * p_k(w) over union of candidates (missing -> 0),
    renormalized; p1/p2/top10 recomputed."""
    if weights is None:
        weights = [1.0] * len(prob_paths)
    weights = [float(w) for w in weights]
    sw = sum(weights) or 1.0
    weights = [w / sw for w in weights]
    files = [json.loads(Path(fp).read_text()) for fp in prob_paths]
    keys = set()
    for f in files:
        keys.update(f.keys())
    out = {}
    for key in keys:
        agg = {}
        for f, w in zip(files, weights):
            rec = f.get(key)
            if not rec:
                continue
            top10 = rec.get("top10", [])
            z = sum(float(c["p"]) for c in top10) or 1.0
            for c in top10:
                agg[c["w"]] = agg.get(c["w"], 0.0) + w * (float(c["p"]) / z)
        if not agg:
            continue
        items = sorted(agg.items(), key=lambda kv: -kv[1])
        tot = sum(v for _, v in items) or 1.0
        top = [{"w": w_, "p": round(v / tot, 6)} for w_, v in items[:10]]
        ranked = [w_ for w_, _ in items]
        p1 = ranked[0]
        p2 = next((w_ for w_ in ranked[1:] if w_ != p1), p1)
        out[key] = {"p1": p1, "p2": p2, "top10": top}
    return out


def write_submission_from_probs(probs, data_dir, out_csv, out_probs=None):
    import pandas as pd
    data_dir = Path(data_dir)
    sample_sub = pd.read_csv(data_dir / "sample_submission.csv",
                             keep_default_na=False)
    rows = []
    for rid in sample_sub["row_id"]:
        rec = probs.get(rid)
        if rec:
            rows.append({"row_id": rid, "pred_1": rec["p1"],
                         "pred_2": rec["p2"]})
        else:
            rows.append({"row_id": rid, "pred_1": "a", "pred_2": "a"})
    df = pd.DataFrame(rows)
    stats = submission_mod.save_and_validate_submission(
        df, data_dir / "sample_submission.csv", out_csv)
    if out_probs:
        Path(out_probs).write_text(json.dumps(probs, indent=2))
    return df, stats


# ------------------------------------------------------------- test predict
def _test_machine_groups(test_df):
    groups = []
    cur, sup, queries = None, [], []
    for _, r in test_df.iterrows():
        tid = r["task_id"]
        if tid != cur:
            if cur is not None:
                groups.append((cur, sup if sup else None, queries))
            cur, sup, queries = tid, [], []
        if r["role"] == "support":
            sup.append((r["input"], r["output"]))
        else:
            queries.append((r["row_id"], r["input"]))
    if cur is not None:
        groups.append((cur, sup if sup else None, queries))
    return groups


def run_predict_test_shard(model, split, train_df, data_dir, device,
                           n_perms, shard_idx, num_shards,
                           max_test_machines, out_json):
    import pandas as pd
    data_dir = Path(data_dir)
    test_df = pd.read_csv(data_dir / "test.csv", keep_default_na=False)
    pairs_by_tid = splits_mod.build_pairs_by_tid(train_df)
    groups = _test_machine_groups(test_df)
    if max_test_machines:
        groups = groups[:max_test_machines]
    preds_out, probs = {}, {}
    t0 = time.time()
    for gi, (tid, sup, queries) in enumerate(groups):
        if gi % num_shards != shard_idx:
            continue
        if gi and gi % 50 == 0:
            print(f"[predict_test] {gi}/{len(groups)} {time.time()-t0:.0f}s",
                  flush=True)
        if sup is None:
            sup = pairs_by_tid[tid]
        q_in = [q for _, q in queries]
        preds = predict_machine_v5(model, sup, q_in, device,
                                   n_perms=n_perms, seed=SEED)
        for (row_id, _), (p1, p2, info) in zip(queries, preds):
            preds_out[row_id] = [p1, p2]
            probs[row_id] = {"p1": p1, "p2": p2,
                             "top10": info.get("top10", [])}
    payload = {"preds": preds_out, "probs": probs, "shard_idx": shard_idx,
               "num_shards": num_shards, "n_perms": n_perms}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(payload))
    return payload


def merge_test_shards(shard_paths, data_dir, out_csv, out_probs):
    import pandas as pd
    data_dir = Path(data_dir)
    sample_sub = pd.read_csv(data_dir / "sample_submission.csv",
                             keep_default_na=False)
    preds, probs = {}, {}
    for sp in shard_paths:
        d = json.loads(Path(sp).read_text())
        preds.update(d["preds"])
        probs.update(d["probs"])
    rows = []
    for rid in sample_sub["row_id"]:
        p1, p2 = preds.get(rid, ["a", "a"])
        rows.append({"row_id": rid, "pred_1": p1, "pred_2": p2})
    df = pd.DataFrame(rows)
    stats = submission_mod.save_and_validate_submission(
        df, data_dir / "sample_submission.csv", out_csv)
    Path(out_probs).write_text(json.dumps(probs, indent=2))
    return df, stats


# -------------------------------------------------------------------- cli
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--eval-val", action="store_true")
    p.add_argument("--predict-test", action="store_true")
    p.add_argument("--mode", choices=["eval-val", "predict-test"],
                   default=None)
    p.add_argument("--merge-shards", default=None)
    p.add_argument("--ensemble-probs", nargs="+", default=None,
                   help="probs JSON files to ensemble (with --merge-shards)")
    p.add_argument("--ensemble-weights", nargs="+", type=float, default=None)
    p.add_argument("--sweep-weights", action="store_true",
                   help="grid-search ensemble weights on --eval-val")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--n-perms", type=int, default=8)
    p.add_argument("--max-val-machines", type=int, default=None)
    p.add_argument("--max-val-tr-machines", type=int, default=None)
    p.add_argument("--max-test-machines", type=int, default=None)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--out-probs", default=None)
    p.add_argument("--work-dir", default=".")
    args = p.parse_args()
    if args.mode == "eval-val":
        args.eval_val = True
    elif args.mode == "predict-test":
        args.predict_test = True

    if args.ensemble_probs and not args.merge_shards:
        data_dir = Path(args.data_dir) if args.data_dir else splits_mod.find_data_dir()
        train_df = __import__("pandas").read_csv(
            data_dir / "train.csv", keep_default_na=False)
        split = splits_mod.load_split(data_dir=data_dir)
        pairs_by_tid = splits_mod.build_pairs_by_tid(train_df)
        paths = args.ensemble_probs
        weights = args.ensemble_weights
        if args.eval_val:
            if args.sweep_weights and len(paths) == 2 and weights is None:
                best = None
                for w in np.arange(0.0, 1.001, 0.05):
                    rep, _ = eval_probs_files(paths, [float(w), 1.0 - float(w)],
                                              split, pairs_by_tid)
                    comp = rep.get("composite") or 0.0
                    print(f"[sweep] w={float(w):.2f} composite={comp:.5f} "
                          f"T={rep['T'].get('acc2')} TR={rep['TR'].get('acc2')}",
                          flush=True)
                    if best is None or comp > best[0]:
                        best = (comp, float(w))
                weights = [best[1], 1.0 - best[1]]
                print(f"[sweep] best w={weights} composite={best[0]:.5f}",
                      flush=True)
            rep, probs = eval_probs_files(paths, weights, split, pairs_by_tid)
            out_m = args.out or "val_metrics_ens.json"
            out_p = args.out_probs or "val_probs_ens.json"
            Path(out_m).parent.mkdir(parents=True, exist_ok=True)
            Path(out_m).write_text(json.dumps(rep, indent=2))
            Path(out_p).write_text(json.dumps(probs, indent=2))
            print(json.dumps({k: rep.get(k) for k in
                              ("composite", "acc1", "acc2", "n_records")},
                             indent=2))
            print(json.dumps({"T": rep["T"], "TR": rep["TR"]}, indent=2)[:4000])
            print(f"[ensemble-eval] -> {out_m} / {out_p}")
        elif args.predict_test:
            probs = ensemble_probs_files(paths, weights)
            out_csv = args.out or "sub_v5_ens.csv"
            out_probs = args.out_probs or "test_probs_ens.json"
            df, stats = write_submission_from_probs(
                probs, data_dir, out_csv, out_probs)
            print(f"[ensemble] wrote {out_csv} rows={len(df)} "
                  f"sha256={stats['sha256'][:16]}")
        return

    if args.merge_shards:
        d = Path(args.merge_shards)
        if args.ensemble_probs:
            if args.eval_val:
                data_dir = Path(args.data_dir) if args.data_dir else splits_mod.find_data_dir()
                train_df = __import__("pandas").read_csv(
                    data_dir / "train.csv", keep_default_na=False)
                split = splits_mod.load_split(data_dir=data_dir)
                pairs_by_tid = splits_mod.build_pairs_by_tid(train_df)
                if args.sweep_weights and len(args.ensemble_probs) == 2 \
                        and args.ensemble_weights is None:
                    best = None
                    for w in np.arange(0.0, 1.001, 0.05):
                        rep, _ = eval_probs_files(
                            args.ensemble_probs, [float(w), 1.0 - float(w)],
                            split, pairs_by_tid)
                        comp = rep.get("composite") or 0.0
                        print(f"[sweep] w={float(w):.2f} composite={comp:.5f}",
                              flush=True)
                        if best is None or comp > best[0]:
                            best = (comp, float(w))
                    w_ens = [best[1], 1.0 - best[1]]
                    print(f"[sweep] best w={w_ens} composite={best[0]:.5f}",
                          flush=True)
                else:
                    w_ens = args.ensemble_weights
                rep, probs = eval_probs_files(args.ensemble_probs, w_ens,
                                              split, pairs_by_tid)
                out_probs = args.out_probs or "val_probs_v5_ens.json"
                out_met = args.out or "val_metrics_v5_ens.json"
                Path(out_probs).parent.mkdir(parents=True, exist_ok=True)
                Path(out_probs).write_text(json.dumps(probs, indent=2))
                Path(out_met).write_text(json.dumps(rep, indent=2))
                print(json.dumps({k: rep.get(k) for k in
                                  ("composite", "acc1", "acc2", "n_records")},
                                 indent=2))
                print(f"[ensemble] wrote {out_probs} + {out_met}")
            elif args.predict_test:
                probs = ensemble_probs_files(
                    args.ensemble_probs, args.ensemble_weights)
                out_csv = args.out or "sub_v5_task3.csv"
                out_probs = args.out_probs or "test_probs_v5.json"
                df, stats = write_submission_from_probs(
                    probs, args.data_dir or ".", out_csv, out_probs)
                print(f"[ensemble] wrote {out_csv} rows={len(df)} "
                      f"sha256={stats['sha256'][:16]}")
        elif args.eval_val:
            paths = sorted(d.glob("shard_*_eval.json"))
            assert paths, f"no shard_*_eval.json in {d}"
            rep = merge_eval_shards(paths, args.out or "val_metrics_v5.json",
                                    args.out_probs or "val_probs_v5.json")
            print(json.dumps({k: rep[k] for k in ("acc1", "acc2", "composite")
                              if k in rep}, indent=2))
        elif args.predict_test:
            paths = sorted(d.glob("shard_*_test.json"))
            assert paths, f"no shard_*_test.json in {d}"
            out_csv = args.out or "sub_v5_task3.csv"
            out_probs = args.out_probs or "test_probs_v5.json"
            df, stats = merge_test_shards(paths, args.data_dir or ".",
                                          out_csv, out_probs)
            print(f"[merge] wrote {out_csv} rows={len(df)} "
                  f"sha256={stats['sha256'][:16]}")
        return

    if not args.checkpoint:
        p.error("--checkpoint required unless --merge-shards")

    data_dir = Path(args.data_dir) if args.data_dir else splits_mod.find_data_dir()
    train_df = __import__("pandas").read_csv(data_dir / "train.csv",
                                             keep_default_na=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(args.checkpoint, device)
    split = splits_mod.load_split(data_dir=data_dir)
    work = Path(args.work_dir)

    if args.eval_val:
        out_json = work / f"shard_{args.shard_idx}_eval.json"
        run_eval_val_shard(model, split, train_df, device, args.n_perms,
                           args.shard_idx, args.num_shards,
                           args.max_val_machines, args.max_val_tr_machines,
                           out_json)
        print(f"[eval_val] shard {args.shard_idx}/{args.num_shards} -> {out_json}")
    elif args.predict_test:
        out_json = work / f"shard_{args.shard_idx}_test.json"
        run_predict_test_shard(model, split, train_df, data_dir, device,
                               args.n_perms, args.shard_idx, args.num_shards,
                               args.max_test_machines, out_json)
        print(f"[predict_test] shard {args.shard_idx}/{args.num_shards} -> {out_json}")


if __name__ == "__main__":
    main()
