"""v2 inference: word-interleaved joint beam search + 2-GPU sharding.

predict_machine_v2(model, support_pairs, query_inputs, ...) -> [(p1,p2,info)]
Zero hardcode of task_ids. Encoder runs once per support permutation; decoder
uses per-word beam search with compact (unpadded) KV rows.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve()
for _p in (_HERE.parent, _HERE.parent.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import splits as splits_mod  # noqa: E402
from common import submission as submission_mod  # noqa: E402
from common.metrics import (accuracy_at_2, classify_machine_family,  # noqa: E402
                            evaluate_records)
from model_v2 import ModelConfigV2, ModelV2, CONFIGS  # noqa: E402
from tokenizer_v2 import (BOS_ID, E_ID, LETTER_OFFSET, M_ID, PAD_ID, S_ID,  # noqa: E402
                          VOCAB_SIZE, W_ID, decode_word_ids,
                          encode_query_word_prefix, encode_support_block)

SEED = 42
LETTER_IDS = list(range(LETTER_OFFSET, VOCAB_SIZE))
MAX_WORD_LEN = 22


# ---------------------------------------------------------------- palindrome
def _is_odd_pal_pair(w, o):
    return len(w) >= 1 and len(o) == 2 * len(w) - 1 and o == o[::-1]


def detect_palindrome_support(support_pairs) -> bool:
    tot = hit = 0
    for s_in, s_out in support_pairs:
        for w, o in zip(s_in.split(" "), s_out.split(" ")):
            tot += 1
            hit += _is_odd_pal_pair(w, o)
    return tot > 0 and hit / tot >= 0.90


def unwrap_palindrome_pairs(support_pairs):
    out = []
    for s_in, s_out in support_pairs:
        wo = []
        for w, o in zip(s_in.split(" "), s_out.split(" ")):
            wo.append(o[: len(w)] if _is_odd_pal_pair(w, o) else o)
        out.append((s_in, " ".join(wo)))
    return out


def mirror_half(h):
    return h + h[:-1][::-1] if h else h


# ---------------------------------------------------------------- model io
def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ModelConfigV2(**{k: v for k, v in ckpt["config"].items()
                           if k in ModelConfigV2.__dataclass_fields__})
    model = ModelV2(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt


def _amp_autocast(device):
    import contextlib
    if device.type != "cuda":
        return contextlib.nullcontext()
    if torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cuda", dtype=torch.float16)


def _permute_pairs(pairs, perm_idx, seed):
    pairs = list(pairs)
    if perm_idx > 0:
        random.Random(seed + perm_idx).shuffle(pairs)
    return pairs


# ------------------------------------------------------- compact KV helpers
# kv_rows: list over batch of tuple-per-layer (k,v), each [H,T_i,D] UNPADDED
# lens: LongTensor [B] true lengths.

def _kv_to_batch(kv_rows, lens, device):
    """Pad compact rows -> (tuple per layer (k,v) [B,H,Tmax,D], lens)."""
    B = len(kv_rows)
    Tmax = int(max(lens).item())
    n_layers = len(kv_rows[0])
    ks, vs = [], []
    for li in range(n_layers):
        k0 = kv_rows[0][li][0]
        H, D = k0.shape[0], k0.shape[2]
        kp = torch.zeros(B, H, Tmax, D, device=device, dtype=k0.dtype)
        vp = torch.zeros(B, H, Tmax, D, device=device, dtype=k0.dtype)
        for b in range(B):
            L = int(lens[b].item())
            kp[b, :, :L] = kv_rows[b][li][0][:, :L]
            vp[b, :, :L] = kv_rows[b][li][1][:, :L]
        ks.append(kp); vs.append(vp)
    return tuple(zip(ks, vs)), lens


def _kv_from_batch(new_kv, lens_old, td, device):
    """Compact padded decode output back to per-row unpadded lists."""
    B = len(lens_old)
    Tpad = new_kv[0][0].shape[2] - td  # padded input length (uniform)
    out_rows = [[] for _ in range(B)]
    for li, (k, v) in enumerate(new_kv):
        for b in range(B):
            L = int(lens_old[b].item())
            kc = torch.cat([k[b, :, :L], k[b, :, Tpad:Tpad + td]], dim=1)
            vc = torch.cat([v[b, :, :L], v[b, :, Tpad:Tpad + td]], dim=1)
            out_rows[b].append((kc, vc))
    return [tuple(r) for r in out_rows], lens_old + td


def _expand_xkv(cross_kv, enc_pad_mask, b, device):
    ck = tuple((k.repeat(b, 1, 1, 1), v.repeat(b, 1, 1, 1)) for k, v in cross_kv)
    pm = enc_pad_mask.repeat(b, 1)
    return ck, pm


def _struct_batch(d: dict, b: int, device):
    def col(key):
        t = torch.tensor(d[key], dtype=torch.long, device=device)
        return t.unsqueeze(0).repeat(b, 1)
    ids = torch.tensor(d["ids"], dtype=torch.long, device=device)
    ids = ids.unsqueeze(0).repeat(b, 1)
    return ids, {k: col(k) for k in ("role", "wpos", "cpos", "rcpos")}


@torch.inference_mode()
def _prefill_dec(model, d, cross_kv, enc_pad_mask, device,
                 kv_rows=None, lens=None):
    """Prefeed a feature dict; returns (last_logits [B,V] f32, kv_rows, lens)."""
    B = len(kv_rows) if kv_rows is not None else 1
    ids, feats = _struct_batch(d, B, device)
    ck, pm = _expand_xkv(cross_kv, enc_pad_mask, B, device)
    if kv_rows is not None:
        kv_pad, _ = _kv_to_batch(kv_rows, lens, device)
        with _amp_autocast(device):
            logits, new_kv = model.decode(
                ids, feats["role"], feats["wpos"], feats["cpos"], feats["rcpos"],
                ck, pm, self_kv=kv_pad, self_kv_len=lens, use_cache=True)
    else:
        with _amp_autocast(device):
            logits, new_kv = model.decode(
                ids, feats["role"], feats["wpos"], feats["cpos"], feats["rcpos"],
                ck, pm, use_cache=True)
        # unwrap single-row kv to compact rows
        td = ids.shape[1]
        kv_rows = [[(k[0], v[0]) for k, v in new_kv]] if B == 1 else None
        if kv_rows is None:
            kv_rows = [[(new_kv[li][0][b], new_kv[li][1][b])
                        for li in range(len(new_kv))] for b in range(B)]
        lens = torch.full((B,), td, dtype=torch.long, device=device)
        return logits[:, -1].float(), kv_rows, lens
    td = ids.shape[1]
    rows, new_lens = _kv_from_batch(new_kv, lens, td, device)
    return logits[:, -1].float(), rows, new_lens


# ------------------------------------------------------------- word beam
def _word_mask(logp, step, term_tok, other_term):
    b, V = logp.shape
    dev = logp.device
    mask = torch.full((b, V), float("-inf"), device=dev, dtype=logp.dtype)
    mask[:, LETTER_IDS] = 0.0
    mask[:, term_tok] = 0.0
    mask[:, other_term] = float("-inf")
    if step == 0:
        mask[:, term_tok] = float("-inf")          # word cannot be empty
    if step >= MAX_WORD_LEN:
        mask[:, LETTER_IDS] = float("-inf")        # force terminator
    return mask


@torch.inference_mode()
def _beam_word(model, cross_kv, enc_pad_mask, first_logits, kv_rows, lens,
               scores, word_idx, term_tok, beam_size, device, keep_kv):
    """Decode one output word for `len(kv_rows)` beams.

    Returns finished list: (score, word_str) or (score, word_str, kv_rows_b, len_b)
    when keep_kv=True (non-last word).
    """
    other_term = E_ID if term_tok == W_ID else W_ID
    wpos_k = min(word_idx + 1, 15)
    b = len(kv_rows)
    finished = []

    # active state
    scores_t = scores.clone()
    last_tok = None
    beam_letter_ids = [[] for _ in range(b)]
    cur_kv_rows = kv_rows
    cur_lens = lens

    max_steps = MAX_WORD_LEN + 2
    for step in range(max_steps):
        if step == 0:
            logits_last = first_logits.float()
        else:
            ids_in = last_tok.unsqueeze(1)                      # [b,1]
            role = torch.full((b, 1), 2, dtype=torch.long, device=device)
            wpos = torch.full((b, 1), wpos_k, dtype=torch.long, device=device)
            cpos = torch.full((b, 1), min(step, 31), dtype=torch.long, device=device)
            rcpos = torch.zeros((b, 1), dtype=torch.long, device=device)
            ck, pm = _expand_xkv(cross_kv, enc_pad_mask, b, device)
            kv_pad, _ = _kv_to_batch(cur_kv_rows, cur_lens, device)
            with _amp_autocast(device):
                logits, new_kv = model.decode(
                    ids_in, role, wpos, cpos, rcpos, ck, pm,
                    self_kv=kv_pad, self_kv_len=cur_lens, use_cache=True)
            logits_last = logits[:, -1].float()
            td = 1
            all_rows, all_lens = _kv_from_batch(new_kv, cur_lens, td, device)

        logp = F.log_softmax(logits_last, dim=-1)                # [b,V]
        mask = _word_mask(logp, step, term_tok, other_term)
        cand = scores_t.unsqueeze(1) + logp + mask
        flat = cand.reshape(-1)
        k = min(2 * beam_size, flat.numel())
        top_scores, top_idx = torch.topk(flat, k)
        ts_l, ti_l = top_scores.tolist(), top_idx.tolist()

        # kv snapshot source: post-forward rows (include last fed letter)
        snap_rows, snap_lens = (all_rows, all_lens) if step > 0 else (cur_kv_rows, cur_lens)

        new_scores, new_last, new_ids, new_parent = [], [], [], []
        for j in range(k):
            p = ti_l[j] // VOCAB_SIZE
            t = ti_l[j] % VOCAB_SIZE
            sc = ts_l[j]
            if sc == float("-inf"):
                continue
            if t == term_tok:
                wstr = decode_word_ids(beam_letter_ids[p])
                if keep_kv:
                    finished.append((sc, wstr, snap_rows[p], int(snap_lens[p])))
                else:
                    finished.append((sc, wstr))
                continue
            if len(new_scores) >= beam_size:
                continue
            new_scores.append(sc)
            new_last.append(t)
            new_ids.append(beam_letter_ids[p] + [t])
            new_parent.append(p)

        # snapshot kv for finished hyps must reflect state AFTER last letter.
        # cur_kv_rows already includes all fed letters (compact after each step).
        if step == 0:
            # no forward happened; active beams share kv_rows (b==1 at word0,
            # or per-beam rows already). Expand rows to chosen parents.
            if new_parent:
                cur_kv_rows = [cur_kv_rows[p] for p in new_parent]
                cur_lens = cur_lens[new_parent]
        else:
            if new_parent:
                sel = torch.tensor(new_parent, device=device)
                cur_kv_rows = [all_rows[int(i)] for i in sel.tolist()]
                cur_lens = all_lens[sel]

        # prune finished (non-last): keep top beam_size (scores are final)
        if keep_kv and len(finished) > beam_size:
            finished = sorted(finished, key=lambda x: -x[0])[:beam_size]

        if not new_scores:
            break
        scores_t = torch.tensor(new_scores, device=device)
        last_tok = torch.tensor(new_last, dtype=torch.long, device=device)
        beam_letter_ids = new_ids

        # early stop (non-last words only; last word collects all hyps)
        if keep_kv and len(finished) >= beam_size:
            fs = sorted(finished, key=lambda x: -x[0])
            thresh = fs[beam_size - 1][0]
            if new_scores[0] <= thresh:
                break

    return finished


# ------------------------------------------------------------- per query
def _decode_query(model, cross_kv, enc_pad_mask, q_inp, device,
                  beam_size, max_dec_len=4096, return_path=False):
    """Joint word-interleaved beam search for one query sentence.
    Returns dict {last_word: prob}; with return_path also (path_info)."""
    words = q_inp.split(" ")
    M = len(words)
    d0 = encode_query_word_prefix(words[0], 0, True)
    first_logits, kv_rows, lens = _prefill_dec(model, d0, cross_kv,
                                             enc_pad_mask, device)
    scores = torch.zeros(1, device=device)
    word_logps = defaultdict(list)
    path_words = []
    path_score = None

    for k in range(M):
        term_tok = W_ID if k < M - 1 else E_ID
        keep_kv = k < M - 1
        finished = _beam_word(model, cross_kv, enc_pad_mask, first_logits,
                              kv_rows, lens, scores, k, term_tok,
                              beam_size, device, keep_kv)
        if keep_kv:
            top = sorted(finished, key=lambda x: -x[0])[:beam_size]
            if not top:
                break
            path_words.append(top[0][1])
            scores = torch.tensor([t[0] for t in top], device=device)
            kv_rows = [t[2] for t in top]
            lens = torch.tensor([t[3] for t in top], dtype=torch.long,
                                device=device)
            dnext = encode_query_word_prefix(words[k + 1], k + 1, False)
            first_logits, kv_rows, lens = _prefill_dec(
                model, dnext, cross_kv, enc_pad_mask, device,
                kv_rows=kv_rows, lens=lens)
        else:
            for f in finished:
                sc, wstr = f[0], f[1]
                if wstr:
                    word_logps[wstr].append(sc)
            if finished:
                bf = max(finished, key=lambda x: x[0])
                path_words.append(bf[1])
                path_score = bf[0]
    # logsumexp per last word -> normalized probs
    if not word_logps:
        return ({}, {"words": path_words, "score": path_score}) if return_path else {}
    logps = {}
    for w, ss in word_logps.items():
        m = max(ss)
        logps[w] = m + math.log(sum(math.exp(x - m) for x in ss))
    m = max(logps.values())
    exps = {w: math.exp(v - m) for w, v in logps.items()}
    z = sum(exps.values())
    probs = {w: v / z for w, v in exps.items()}
    if return_path:
        return probs, {"words": path_words, "score": path_score}
    return probs


# ------------------------------------------------------------- public API
def _fallback_second(cands, pred1):
    for w in sorted(cands, key=lambda x: -cands[x]):
        if w != pred1 and w:
            return w
    if pred1:
        nxt = chr(ord("a") + (ord(pred1[-1]) - ord("a") + 1) % 26)
        alt = pred1[:-1] + nxt
        if alt and alt != pred1:
            return alt
    return pred1


def predict_machine_v2(model, support_pairs, query_inputs, device,
                       beam_size=6, n_perms=8, max_word_len=MAX_WORD_LEN,
                       seed=SEED, top_k=10):
    """-> [(pred_1, pred_2, info)] with info['top10'] = [(word, prob)]."""
    support_pairs = [(str(a), str(b)) for a, b in support_pairs]
    query_inputs = [str(q) for q in query_inputs]
    pal = detect_palindrome_support(support_pairs)
    work_pairs = unwrap_palindrome_pairs(support_pairs) if pal else support_pairs

    n_q = len(query_inputs)
    combined = [defaultdict(float) for _ in range(n_q)]
    model.eval()
    with torch.inference_mode():
        for perm_idx in range(n_perms):
            pairs = _permute_pairs(work_pairs, perm_idx, seed)
            blk = encode_support_block(pairs)
            enc_ids = torch.tensor([blk["ids"]], dtype=torch.long, device=device)
            B, T = enc_ids.shape
            def col(key):
                return torch.tensor(blk[key], dtype=torch.long,
                                    device=device).unsqueeze(0)
            enc_pad = torch.ones(B, T, dtype=torch.bool, device=device)
            with _amp_autocast(device):
                memory, cross_kv = model.encode(
                    enc_ids, col("role"), col("wpos"), col("cpos"),
                    col("rcpos"), enc_pad)
            for qi, qinp in enumerate(query_inputs):
                probs = _decode_query(model, cross_kv, enc_pad, qinp,
                                      device, beam_size)
                for w, p in probs.items():
                    combined[qi][w] += p / n_perms

    results = []
    for cands in combined:
        if pal:
            merged = defaultdict(float)
            for h, p in cands.items():
                full = mirror_half(h)
                if full:
                    merged[full] += p
            z = sum(merged.values())
            cands = {w: v / z for w, v in merged.items()} if z > 0 else {}
        ranked = sorted(cands.items(), key=lambda kv: (-kv[1], kv[0]))
        valid = [(w, p) for w, p in ranked
                 if w and all("a" <= c <= "z" for c in w)]
        if not valid:
            results.append(("a", "b", {"palindrome": pal, "n_candidates": 0,
                                       "fallback": "empty", "top10": []}))
            continue
        p1 = valid[0][0]
        p2 = valid[1][0] if len(valid) > 1 else _fallback_second(cands, p1)
        if p2 == p1:
            p2 = _fallback_second(cands, p1)
        top10 = [(w, round(p, 6)) for w, p in valid[:top_k]]
        info = {"palindrome": pal, "n_candidates": len(valid),
                "top_prob": valid[0][1], "top10": top10}
        results.append((p1, p2, info))
    return results


# ------------------------------------------------------------- eval / test
def _machine_pairs_for_eval(pairs_by_tid, tid, indices):
    allp = pairs_by_tid[tid]
    return [allp[i] for i in indices]


def _iter_val_machines(split, pairs_by_tid, max_t=None, max_tr=None):
    """Yield (bucket, tid, support_pairs, query_inputs, ys, mws, mach_idx)."""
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


def _records_and_probs(model, machines, device, beam_size, n_perms,
                       shard_idx, num_shards):
    records, probs = [], {}
    t0 = time.time()
    for mi, (bucket, tid, sup, q_in, ys, mws, midx) in enumerate(machines):
        if midx % num_shards != shard_idx:
            continue
        if mi and mi % 50 == 0:
            print(f"[{bucket}] {mi}/{len(machines)} machines "
                  f"{time.time()-t0:.0f}s", flush=True)
        preds = predict_machine_v2(model, sup, q_in, device,
                                   beam_size=beam_size, n_perms=n_perms,
                                   seed=SEED)
        fam = classify_machine_family(sup)
        for qi, ((p1, p2, info), y, m) in enumerate(zip(preds, ys, mws)):
            records.append({"bucket": bucket, "family": fam, "m_words": m,
                            "y": y, "p1": p1, "p2": p2, "_midx": midx,
                            "_qi": qi, "_bucket_i": mi})
            probs[f"{tid}#{qi}"] = {
                "p1": p1, "p2": p2, "top10": info.get("top10", []),
                "bucket": bucket}
    return records, probs


def run_eval_val_shard(model, split, train_df, device, beam_size, n_perms,
                       shard_idx, num_shards, max_val_t, max_val_tr,
                       out_json):
    pairs_by_tid = splits_mod.build_pairs_by_tid(train_df)
    machines = _iter_val_machines(split, pairs_by_tid, max_val_t, max_val_tr)
    records, probs = _records_and_probs(model, machines, device,
                                        beam_size, n_perms,
                                        shard_idx, num_shards)
    payload = {"records": records, "probs": probs,
               "shard_idx": shard_idx, "num_shards": num_shards,
               "beam_size": beam_size, "n_perms": n_perms}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(payload))
    return payload


def run_eval_val(model, split, train_df, data_dir, device,
                 beam_size=6, n_perms=8, max_val_machines=None,
                 max_val_tr_machines=None, out_path=None, out_probs=None):
    """Single-process full validation (used by --smoke-test in train_v2)."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        shard = Path(td) / "shard_0_eval.json"
        run_eval_val_shard(model, split, train_df, device, beam_size, n_perms,
                           0, 1, max_val_machines, max_val_tr_machines, shard)
        met = Path(out_path) if out_path else Path("val_metrics_v2.json")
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
        r.pop("_midx", None); r.pop("_qi", None); r.pop("_bucket_i", None)
    report = evaluate_records(records)
    report["beam_size"] = json.loads(Path(shard_paths[0]).read_text()).get("beam_size")
    report["n_perms"] = json.loads(Path(shard_paths[0]).read_text()).get("n_perms")
    Path(out_metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(out_metrics).write_text(json.dumps(report, indent=2))
    Path(out_probs).write_text(json.dumps(probs, indent=2))
    return report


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
                           beam_size, n_perms, shard_idx, num_shards,
                           max_test_machines, out_json):
    import pandas as pd
    data_dir = Path(data_dir)
    test_df = pd.read_csv(data_dir / "test.csv", keep_default_na=False)
    pairs_by_tid = splits_mod.build_pairs_by_tid(train_df)
    groups = _test_machine_groups(test_df)
    if max_test_machines:
        groups = groups[:max_test_machines]
    preds_out, probs = {}, {}
    pal_count = 0
    t0 = time.time()
    for gi, (tid, sup, queries) in enumerate(groups):
        if gi % num_shards != shard_idx:
            continue
        if gi and gi % 50 == 0:
            print(f"[predict_test] {gi}/{len(groups)} {time.time()-t0:.0f}s",
                  flush=True)
        if sup is None:
            sup = pairs_by_tid[tid]
        if detect_palindrome_support(sup):
            pal_count += 1
        q_in = [q for _, q in queries]
        preds = predict_machine_v2(model, sup, q_in, device,
                                   beam_size=beam_size, n_perms=n_perms,
                                   seed=SEED)
        for qi, ((row_id, _), (p1, p2, info)) in enumerate(zip(queries, preds)):
            preds_out[row_id] = [p1, p2]
            probs[row_id] = {"p1": p1, "p2": p2,
                             "top10": info.get("top10", [])}
    payload = {"preds": preds_out, "probs": probs, "shard_idx": shard_idx,
               "num_shards": num_shards, "pal_count": pal_count,
               "beam_size": beam_size, "n_perms": n_perms}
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
    p.add_argument("--merge-shards", default=None,
                   help="directory containing shard_*.json to merge")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--beam-size", type=int, default=6)
    p.add_argument("--n-perms", type=int, default=8)
    p.add_argument("--max-val-machines", type=int, default=None)
    p.add_argument("--max-val-tr-machines", type=int, default=None)
    p.add_argument("--max-test-machines", type=int, default=None)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--out-probs", default=None)
    p.add_argument("--work-dir", default=".")
    args = p.parse_args()

    if args.merge_shards:
        d = Path(args.merge_shards)
        if args.eval_val:
            paths = sorted(d.glob("shard_*_eval.json"))
            assert paths, f"no shard_*_eval.json files found in {d}"
            rep = merge_eval_shards(
                paths, args.out or "val_metrics_v2.json",
                args.out_probs or "val_probs_v2.json")
            print(json.dumps({k: rep[k] for k in ("acc1", "acc2", "composite")
                              if k in rep}, indent=2))
        elif args.predict_test:
            paths = sorted(d.glob("shard_*_test.json"))
            assert paths, f"no shard_*_test.json files found in {d}"
            out_csv = args.out or "sub_v2_task3.csv"
            out_probs = args.out_probs or "test_probs_v2.json"
            df, stats = merge_test_shards(paths, args.data_dir or ".",
                                          out_csv, out_probs)
            print(f"[merge] wrote {out_csv} rows={len(df)} sha256={stats['sha256'][:16]}")
        return

    if not args.checkpoint:
        p.error("--checkpoint is required unless --merge-shards is set")

    data_dir = Path(args.data_dir) if args.data_dir else splits_mod.find_data_dir()
    train_df = __import__("pandas").read_csv(data_dir / "train.csv",
                                             keep_default_na=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(args.checkpoint, device)
    split = splits_mod.load_split(data_dir=data_dir)
    work = Path(args.work_dir)

    if args.eval_val:
        out_json = work / f"shard_{args.shard_idx}_eval.json"
        run_eval_val_shard(model, split, train_df, device, args.beam_size,
                           args.n_perms, args.shard_idx, args.num_shards,
                           args.max_val_machines, args.max_val_tr_machines,
                           out_json)
        print(f"[eval_val] shard {args.shard_idx}/{args.num_shards} -> {out_json}")
    elif args.predict_test:
        out_json = work / f"shard_{args.shard_idx}_test.json"
        run_predict_test_shard(model, split, train_df, data_dir, device,
                               args.beam_size, args.n_perms, args.shard_idx,
                               args.num_shards, args.max_test_machines, out_json)
        print(f"[predict_test] shard {args.shard_idx}/{args.num_shards} -> {out_json}")


if __name__ == "__main__":
    main()
