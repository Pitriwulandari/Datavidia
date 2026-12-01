"""v1 inference: generic (support_pairs, query_inputs) -> top-2 last-word predictions.

Zero hardcode of test task_ids. Features:
  - Generic odd-palindrome unwrapper (>=90% support words are odd palindromes).
  - Support-order permutation TTA (n_perms, deterministic seeds).
  - Word-count-constrained full-sentence beam search with KV-cache.
  - Last-word probability marginalization (logsumexp) + cross-permutation
    probability averaging.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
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
from common.metrics import (  # noqa: E402
    accuracy_at_1,
    accuracy_at_2,
    classify_machine_family,
    composite_score,
    evaluate_records,
    length_breakdown,
)
from common.tokenizer import (  # noqa: E402
    BOS_ID,
    END_ID,
    OUT_ID,
    SPACE_ID,
    VOCAB_SIZE,
    decode_ids,
    encode_episode,
    encode_pair,
    encode_query_prefix,
    encode_text,
)
from model import ModelConfig, Task3Transformer  # noqa: E402

SEED = 42
LETTER_IDS = list(range(6, 32))
VALID_IDS = [SPACE_ID, END_ID] + LETTER_IDS
MAX_WORD_LEN = 22


# ---------------------------------------------------------------- palindrome

def _is_odd_pal_pair(w: str, o: str) -> bool:
    return len(w) >= 1 and len(o) == 2 * len(w) - 1 and o == o[::-1]


def detect_palindrome_support(support_pairs) -> bool:
    """True if >=90% of support output words are odd palindromes of their input."""
    tot = 0
    hit = 0
    for s_in, s_out in support_pairs:
        wi, wo = s_in.split(" "), s_out.split(" ")
        for w, o in zip(wi, wo):
            tot += 1
            if _is_odd_pal_pair(w, o):
                hit += 1
    return tot > 0 and hit / tot >= 0.90


def unwrap_palindrome_pairs(support_pairs):
    """Return support pairs with each output word cut to its left half o[:len(w)]."""
    out = []
    for s_in, s_out in support_pairs:
        wi, wo = s_in.split(" "), s_out.split(" ")
        new_out = []
        for w, o in zip(wi, wo):
            if _is_odd_pal_pair(w, o):
                new_out.append(o[: len(w)])
            else:
                new_out.append(o)
        out.append((s_in, " ".join(new_out)))
    return out


def mirror_half(h: str) -> str:
    """h -> h + h[:-1][::-1]  (e.g. 'opa' -> 'opapo')."""
    if not h:
        return h
    return h + h[:-1][::-1]


# ------------------------------------------------------------------ model io

def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = Task3Transformer(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt


def _amp_autocast(device):
    """CUDA autocast context: bf16 on sm>=80, else fp16; None-context on CPU."""
    import contextlib
    if device.type != "cuda":
        return contextlib.nullcontext()
    if torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cuda", dtype=torch.float16)


def _prefill(model, ids: list[int], device, past_kv=None):
    """Prefill `ids` (with optional past_kv). Returns (last_logits [1,V] float32, kv)."""
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        with _amp_autocast(device):
            logits, kv = model(x, past_kv=past_kv, use_cache=True)
    return logits[:, -1, :].float(), kv


def _permute_pairs(pairs, perm_idx: int, seed: int):
    pairs = list(pairs)
    if perm_idx > 0:
        random.Random(seed + perm_idx).shuffle(pairs)
    return pairs


# ---------------------------------------------------------------- beam search

def _apply_beam_mask(logp: torch.Tensor, n_spaces: torch.Tensor,
                     cur_len: torch.Tensor, prev_tok: torch.Tensor,
                     step: int, M: int) -> torch.Tensor:
    """Vectorized additive mask [b,V] (0 keep / -inf forbid). No .item(), no loops."""
    b = logp.shape[0]
    dev = logp.device
    mask = torch.full((b, VOCAB_SIZE), float("-inf"), device=dev, dtype=logp.dtype)
    mask[:, VALID_IDS] = 0.0
    need_more = n_spaces < (M - 1)
    mask[need_more, END_ID] = float("-inf")
    mask[~need_more, SPACE_ID] = float("-inf")
    if step == 0:
        mask[:, SPACE_ID] = float("-inf")
        mask[:, END_ID] = float("-inf")
    else:
        at_start = prev_tok == SPACE_ID
        mask[at_start, SPACE_ID] = float("-inf")
        mask[at_start, END_ID] = float("-inf")
    too_long = cur_len >= MAX_WORD_LEN
    mask[too_long, 6:32] = float("-inf")
    return mask


@torch.inference_mode()
def _beam_decode(model, first_logits, kv, query_inp: str, device,
                 beam_size: int, max_out_len: int) -> list[tuple[float, list[int]]]:
    """Constrained beam search driven by prefill logits (NO double-<OUT>).

    first_logits: [1,V] logits predicting the first output token (position right
    after the query prefix's <OUT>). kv: [1,H,T,D] cache through that <OUT>.
    Returns finished hypotheses (score, generated_ids incl. END).
    """
    M = len(query_inp.split(" "))
    finished: list[tuple[float, list[int]]] = []

    # ---------------- step 0: expand single prefill row into <=beam_size beams
    n_spaces = torch.zeros(1, dtype=torch.long, device=device)
    cur_len = torch.zeros(1, dtype=torch.long, device=device)
    prev_tok = torch.full((1,), OUT_ID, dtype=torch.long, device=device)
    scores = torch.zeros(1, device=device)
    beam_ids: list[list[int]] = [[]]

    logp = F.log_softmax(first_logits.reshape(1, -1).float(), dim=-1)  # [1,V]
    mask = _apply_beam_mask(logp, n_spaces, cur_len, prev_tok, 0, M)
    cand = scores.unsqueeze(1) + logp + mask
    flat = cand.reshape(-1)
    k = min(beam_size, flat.numel())
    top_scores, top_idx = torch.topk(flat, k)
    ts_l = top_scores.tolist()
    ti_l = top_idx.tolist()
    new_scores_l, new_ns_l, new_cl_l, new_pt_l, new_ids_l = [], [], [], [], []
    for j in range(k):
        t = ti_l[j] % VOCAB_SIZE
        sc = ts_l[j]
        if sc == float("-inf"):
            continue  # topk padding when fewer finite candidates than k
        ids = [t]
        if t == END_ID:
            finished.append((sc, ids))
            continue
        new_scores_l.append(sc)
        new_ns_l.append(0)
        new_cl_l.append(1)
        new_pt_l.append(t)
        new_ids_l.append(ids)
    if not new_scores_l:
        return finished

    nact = len(new_scores_l)
    kv = tuple((kk.repeat(nact, 1, 1, 1), vv.repeat(nact, 1, 1, 1)) for kk, vv in kv)
    scores = torch.tensor(new_scores_l, device=device)
    n_spaces = torch.tensor(new_ns_l, dtype=torch.long, device=device)
    cur_len = torch.tensor(new_cl_l, dtype=torch.long, device=device)
    prev_tok = torch.tensor(new_pt_l, dtype=torch.long, device=device)
    beam_ids = new_ids_l
    last_tok = prev_tok.clone()

    # ---------------- steps >= 1
    max_steps = min(max_out_len, M * (MAX_WORD_LEN + 1) + 2)
    for step in range(1, max_steps):
        if scores.numel() == 0:
            break
        with _amp_autocast(device):
            logits, new_kv = model(last_tok.unsqueeze(1), past_kv=kv, use_cache=True)
        logp = F.log_softmax(logits[:, -1].float(), dim=-1)  # [b,V]
        mask = _apply_beam_mask(logp, n_spaces, cur_len, prev_tok, step, M)
        cand = scores.unsqueeze(1) + logp + mask
        flat = cand.reshape(-1)
        k = min(2 * beam_size, flat.numel())
        top_scores, top_idx = torch.topk(flat, k)
        ts_l = top_scores.tolist()
        ti_l = top_idx.tolist()
        ns_l = n_spaces.tolist()
        cl_l = cur_len.tolist()

        new_scores_l, new_ns_l, new_cl_l, new_pt_l = [], [], [], []
        new_ids_l, kv_parent_idx = [], []
        for j in range(k):
            p = ti_l[j] // VOCAB_SIZE
            t = ti_l[j] % VOCAB_SIZE
            sc = ts_l[j]
            if sc == float("-inf"):
                continue  # topk padding when fewer finite candidates than k
            ids = beam_ids[p] + [t]
            if t == END_ID:
                finished.append((sc, ids))
                continue
            if len(new_scores_l) >= beam_size:
                continue  # keep at most beam_size active beams (top-scored first)
            ns = ns_l[p] + (1 if t == SPACE_ID else 0)
            cl = 0 if t == SPACE_ID else cl_l[p] + 1
            kv_parent_idx.append(p)
            new_scores_l.append(sc)
            new_ns_l.append(ns)
            new_cl_l.append(cl)
            new_pt_l.append(t)
            new_ids_l.append(ids)

        # early stopping: enough finished and no active beam can beat the
        # beam_size-th best finished hypothesis
        if len(finished) >= beam_size:
            fs = sorted(finished, key=lambda x: -x[0])
            thresh = fs[beam_size - 1][0]
            best_active = new_scores_l[0] if new_scores_l else float("-inf")
            if best_active <= thresh:
                break

        if not new_scores_l:
            break
        pidx = torch.tensor(kv_parent_idx, device=device)
        kv = tuple((kk.index_select(0, pidx), vv.index_select(0, pidx)) for kk, vv in new_kv)
        scores = torch.tensor(new_scores_l, device=device)
        n_spaces = torch.tensor(new_ns_l, dtype=torch.long, device=device)
        cur_len = torch.tensor(new_cl_l, dtype=torch.long, device=device)
        prev_tok = torch.tensor(new_pt_l, dtype=torch.long, device=device)
        beam_ids = new_ids_l
        last_tok = prev_tok.clone()

    return finished


# ------------------------------------------------------- candidate aggregation

def _last_word_probs(finished: list[tuple[float, list[int]]]) -> dict[str, float]:
    """Marginalize beam scores per last word -> normalized probabilities (logsumexp)."""
    if not finished:
        return {}
    terms: dict[str, list[float]] = defaultdict(list)
    for s, ids in finished:
        text = decode_ids(ids, stop_at_end=True).strip()
        words = text.split(" ") if text else []
        lw = words[-1] if words else ""
        if lw:
            terms[lw].append(s)
    logps = {}
    for w, ss in terms.items():
        m = max(ss)
        logps[w] = m + math.log(sum(math.exp(x - m) for x in ss))
    m = max(logps.values())
    exps = {w: math.exp(v - m) for w, v in logps.items()}
    z = sum(exps.values())
    return {w: v / z for w, v in exps.items()}


def _decode_candidates(model, support_pairs, query_inputs, device,
                       beam_size: int, n_perms: int, max_out_len: int,
                       seed: int) -> list[dict[str, float]]:
    """Return per-query dict {last_word: mean_prob across permutations}."""
    n_q = len(query_inputs)
    combined = [defaultdict(float) for _ in range(n_q)]
    for perm_idx in range(n_perms):
        pairs = _permute_pairs(support_pairs, perm_idx, seed)
        sup_ids = encode_episode(pairs)
        _, sup_kv = _prefill(model, sup_ids, device)
        for qi, qinp in enumerate(query_inputs):
            q_ids = encode_query_prefix(qinp)
            first_logits, q_kv = _prefill(model, q_ids, device, past_kv=sup_kv)
            finished = _beam_decode(model, first_logits, q_kv, qinp, device,
                                    beam_size, max_out_len)
            probs = _last_word_probs(finished)
            for w, p in probs.items():
                combined[qi][w] += p / n_perms
    return [dict(c) for c in combined]


def _fallback_second(cands: dict[str, float], pred1: str) -> str:
    """Ensure a distinct valid pred_2 if possible."""
    for w in sorted(cands, key=lambda x: -cands[x]):
        if w != pred1 and w:
            return w
    # deterministic last-resort: mutate last char of pred1
    if pred1:
        last = pred1[-1]
        nxt = chr(ord("a") + (ord(last) - ord("a") + 1) % 26)
        alt = pred1[:-1] + nxt
        if alt and alt != pred1:
            return alt
    return pred1


def predict_machine(model, support_pairs, query_inputs, device,
                    beam_size: int = 6, n_perms: int = 4,
                    max_out_len: int = 140, seed: int = SEED):
    """Generic entry point: support_pairs + query_inputs -> [(pred_1, pred_2, info)]."""
    support_pairs = [(str(a), str(b)) for a, b in support_pairs]
    query_inputs = [str(q) for q in query_inputs]

    pal = detect_palindrome_support(support_pairs)
    work_pairs = unwrap_palindrome_pairs(support_pairs) if pal else support_pairs

    cands_per_query = _decode_candidates(
        model, work_pairs, query_inputs, device, beam_size, n_perms, max_out_len, seed
    )

    results = []
    for cands in cands_per_query:
        if pal:
            merged: dict[str, float] = defaultdict(float)
            for h, p in cands.items():
                full = mirror_half(h)
                if full:
                    merged[full] += p
            # renormalize
            z = sum(merged.values())
            cands = {w: v / z for w, v in merged.items()} if z > 0 else {}
        ranked = sorted(cands.items(), key=lambda kv: (-kv[1], kv[0]))
        valid = [(w, p) for w, p in ranked if w and all("a" <= c <= "z" for c in w)]
        if not valid:
            # last-resort: emit first letter variants so submission stays valid
            p1, p2 = "a", "b"
            info = {"palindrome": pal, "n_candidates": 0, "fallback": "empty"}
            results.append((p1, p2, info))
            continue
        p1 = valid[0][0]
        p2 = valid[1][0] if len(valid) > 1 else _fallback_second(cands, p1)
        if p2 == p1:
            p2 = _fallback_second(cands, p1)
        info = {
            "palindrome": pal,
            "n_candidates": len(valid),
            "top_prob": valid[0][1],
        }
        results.append((p1, p2, info))
    return results


# -------------------------------------------------------------------- eval val

def _val_records(model, split, pairs_by_tid, data_dir, device,
                 beam_size, n_perms, max_val_t=None, max_val_tr=None):
    import time
    records = []
    tids_T = sorted(split["val_T"].keys())
    if max_val_t:
        tids_T = tids_T[:max_val_t]
    t0 = time.time()
    for mi, tid in enumerate(tids_T):
        if mi and mi % 100 == 0:
            print(f"[eval_val_T] {mi}/{len(tids_T)} machines, {time.time()-t0:.0f}s", flush=True)
        info = split["val_T"][tid]
        all_pairs = pairs_by_tid[tid]
        sup = [all_pairs[i] for i in info["support"]]
        q_in = [all_pairs[i][0] for i in info["query"]]
        ys = [all_pairs[i][1].split(" ")[-1] for i in info["query"]]
        mws = [len(q.split(" ")) for q in q_in]
        preds = predict_machine(model, sup, q_in, device, beam_size=beam_size,
                                n_perms=n_perms, seed=SEED)
        fam = classify_machine_family(sup)
        for (p1, p2, _), y, m in zip(preds, ys, mws):
            records.append({"bucket": "T", "family": fam, "m_words": m,
                            "y": y, "p1": p1, "p2": p2})
    tids_TR = sorted(split["val_TR"].keys())
    if max_val_tr:
        tids_TR = tids_TR[:max_val_tr]
    t0 = time.time()
    for mi, tid in enumerate(tids_TR):
        if mi and mi % 100 == 0:
            print(f"[eval_val_TR] {mi}/{len(tids_TR)} machines, {time.time()-t0:.0f}s", flush=True)
        info = split["val_TR"][tid]
        all_pairs = pairs_by_tid[tid]
        sup = [all_pairs[i] for i in info["context"]]
        q_in = [all_pairs[i][0] for i in info["query"]]
        ys = [all_pairs[i][1].split(" ")[-1] for i in info["query"]]
        mws = [len(q.split(" ")) for q in q_in]
        preds = predict_machine(model, sup, q_in, device, beam_size=beam_size,
                                n_perms=n_perms, seed=SEED)
        fam = classify_machine_family(sup)
        for (p1, p2, _), y, m in zip(preds, ys, mws):
            records.append({"bucket": "TR", "family": fam, "m_words": m,
                            "y": y, "p1": p1, "p2": p2})
    return records


def run_eval_val(model, split, train_df, data_dir, device,
                 beam_size=6, n_perms=4, max_val_machines=None,
                 max_val_tr_machines=None, out_path=None):
    pairs_by_tid = splits_mod.build_pairs_by_tid(train_df)
    records = _val_records(model, split, pairs_by_tid, data_dir, device,
                           beam_size, n_perms, max_val_machines, max_val_tr_machines)
    report = evaluate_records(records)
    # palindrome machine count over evaluated val_T machines
    tids_T = sorted(split["val_T"].keys())
    if max_val_machines:
        tids_T = tids_T[:max_val_machines]
    n_pal = 0
    for tid in tids_T:
        info = split["val_T"][tid]
        sup = [pairs_by_tid[tid][i] for i in info["support"]]
        if detect_palindrome_support(sup):
            n_pal += 1
    report["n_palindrome_machines_valT"] = n_pal
    report["n_val_T_machines"] = len(tids_T)
    report["beam_size"] = beam_size
    report["n_perms"] = n_perms
    report["seed"] = SEED
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(report, indent=2))
    return report


# ------------------------------------------------------------------ predict test

def _test_machine_groups(test_df):
    """Return ordered list of (task_id, support_pairs_or_None, [(row_id, input)])."""
    groups = []
    cur_tid = None
    sup, queries = [], []
    for _, r in test_df.iterrows():
        tid = r["task_id"]
        if tid != cur_tid:
            if cur_tid is not None:
                groups.append((cur_tid, sup if sup else None, queries))
            cur_tid, sup, queries = tid, [], []
        if r["role"] == "support":
            sup.append((r["input"], r["output"]))
        else:
            queries.append((r["row_id"], r["input"]))
    if cur_tid is not None:
        groups.append((cur_tid, sup if sup else None, queries))
    return groups


def run_predict_test(model, split, train_df, data_dir, device,
                     beam_size=6, n_perms=4, max_test_machines=None,
                     out_path=None, sample_sub_path=None, strict=True):
    import pandas as pd

    data_dir = Path(data_dir)
    test_df = pd.read_csv(data_dir / "test.csv", keep_default_na=False)
    sample_sub_path = Path(sample_sub_path) if sample_sub_path else data_dir / "sample_submission.csv"
    sample_sub = pd.read_csv(sample_sub_path, keep_default_na=False)

    pairs_by_tid = splits_mod.build_pairs_by_tid(train_df)
    groups = _test_machine_groups(test_df)
    if max_test_machines:
        groups = groups[:max_test_machines]

    import time
    pred_by_row = {}
    pal_count = 0
    t0 = time.time()
    for mi, (tid, sup, queries) in enumerate(groups):
        if mi and mi % 100 == 0:
            print(f"[predict_test] {mi}/{len(groups)} machines, {time.time()-t0:.0f}s", flush=True)
        if sup is None:
            # TR machine: use all 13 train.csv rows as support
            sup = pairs_by_tid[tid]
        if detect_palindrome_support(sup):
            pal_count += 1
        q_in = [q for _, q in queries]
        preds = predict_machine(model, sup, q_in, device,
                                beam_size=beam_size, n_perms=n_perms, seed=SEED)
        for (row_id, _), (p1, p2, _) in zip(queries, preds):
            pred_by_row[row_id] = (p1, p2)

    rows = []
    for rid in sample_sub["row_id"]:
        if rid in pred_by_row:
            p1, p2 = pred_by_row[rid]
        else:
            p1 = p2 = "a"  # only reachable in non-strict (smoke) mode
        rows.append({"row_id": rid, "pred_1": p1, "pred_2": p2})
    df_sub = pd.DataFrame(rows, columns=["row_id", "pred_1", "pred_2"])

    if strict:
        stats = submission_mod.save_and_validate_submission(df_sub, sample_sub_path, out_path)
    else:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_sub.to_csv(out_path, index=False)
        stats = {"n_rows": len(df_sub), "note": "non-strict smoke output", "out_path": str(out_path)}
    stats["n_machines"] = len(groups)
    stats["n_palindrome_machines"] = pal_count
    return stats


# ------------------------------------------------------------------------ cli

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--eval-val", action="store_true")
    ap.add_argument("--predict-test", action="store_true")
    ap.add_argument("--beam-size", type=int, default=6)
    ap.add_argument("--n-perms", type=int, default=4)
    ap.add_argument("--max-val-machines", type=int, default=None)
    ap.add_argument("--max-val-tr-machines", type=int, default=None)
    ap.add_argument("--max-test-machines", type=int, default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ckpt = load_checkpoint(args.checkpoint, device)
    data_dir = splits_mod.find_data_dir() if args.data_dir is None else Path(args.data_dir)
    split = splits_mod.load_split(data_dir=data_dir)
    import pandas as pd
    train_df = pd.read_csv(data_dir / "train.csv", keep_default_na=False)

    if args.eval_val:
        out = Path(args.out) if args.out else Path(_HERE).resolve().parents[2] / "models" / "v1" / "val_metrics_v1.json"
        report = run_eval_val(model, split, train_df, data_dir, device,
                              beam_size=args.beam_size, n_perms=args.n_perms,
                              max_val_machines=args.max_val_machines,
                              max_val_tr_machines=args.max_val_tr_machines,
                              out_path=out)
        print(json.dumps(report, indent=2))
    if args.predict_test:
        strict = args.max_test_machines is None
        default_out = (Path(_HERE).resolve().parents[3] / "submissions" / "task3" / "sub_v1_task3.csv"
                       if strict else Path(_HERE).resolve().parents[2] / "models" / "v1" / "smoke_sub_v1.csv")
        out = Path(args.out) if args.out else default_out
        stats = run_predict_test(model, split, train_df, data_dir, device,
                                 beam_size=args.beam_size, n_perms=args.n_perms,
                                 max_test_machines=args.max_test_machines,
                                 out_path=out,
                                 strict=strict)
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
