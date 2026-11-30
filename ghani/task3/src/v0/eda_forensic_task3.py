"""Task-3 Forensic Empirical Data Audit (Read-Only EDA on train.csv, test.csv, sample_submission.csv)."""
from __future__ import annotations

import collections
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "Task-3-Datavidia-11.0"

def main():
    tr = pd.read_csv(DATA_DIR / "train.csv", keep_default_na=False)
    te = pd.read_csv(DATA_DIR / "test.csv", keep_default_na=False)
    sub = pd.read_csv(DATA_DIR / "sample_submission.csv", keep_default_na=False)

    print("=== 1. SCHEMA & INTEGRITY ===")
    print(f"train: {tr.shape} cols={list(tr.columns)} | unique task_id={tr['task_id'].nunique()}")
    print(f"test : {te.shape} cols={list(te.columns)} | unique task_id={te['task_id'].nunique()}")
    print(f"sub  : {sub.shape} cols={list(sub.columns)}")
    print("test role counts:", te["role"].value_counts().to_dict())

    te_tids = set(te["task_id"])
    tr_tids = set(tr["task_id"])
    ov_tids = sorted(te_tids & tr_tids)
    new_tids = sorted(te_tids - tr_tids)
    print(f"test task_ids: in_train(TR)={len(ov_tids)}, unseen(T)={len(new_tids)}")
    assert all(t.startswith("TR") for t in ov_tids)
    assert all(t.startswith("T") and not t.startswith("TR") for t in new_tids)

    tr_per_tid = tr.groupby("task_id").size()
    print(f"train rows per task_id: min={tr_per_tid.min()}, max={tr_per_tid.max()}")
    te_sup = te[te["role"] == "support"]
    te_qry = te[te["role"] == "query"]
    print(f"test support per task_id: min={te_sup.groupby('task_id').size().min()}, max={te_sup.groupby('task_id').size().max()}")
    print(f"test query for T: {te_qry[te_qry['task_id'].isin(new_tids)].groupby('task_id').size().unique().tolist()}")
    print(f"test query for TR: {te_qry[te_qry['task_id'].isin(ov_tids)].groupby('task_id').size().unique().tolist()}")
    assert te_qry["row_id"].tolist() == sub["row_id"].tolist() or set(te_qry["row_id"]) == set(sub["row_id"])
    print("Exact query row_id == sample_submission order?", te_qry["row_id"].tolist() == sub["row_id"].tolist())

    print("\n=== 2. ALPHABET, CASE, SPACES & WORD COUNTS ===")
    in_chars = set("".join(tr["input"])) | set("".join(te["input"]))
    out_chars = set("".join(tr["output"])) | set("".join(te_sup["output"]))
    print("Input unique chars sorted :", "".join(sorted(in_chars)), f"(count={len(in_chars)})")
    print("Output unique chars sorted:", "".join(sorted(out_chars)), f"(count={len(out_chars)})")
    print("Sample_sub pred_1 top 10:", sub["pred_1"].value_counts().head(10).to_dict())

    tr_in_w = [s.split(" ") for s in tr["input"]]
    tr_out_w = [s.split(" ") for s in tr["output"]]
    same_nw = sum(len(a) == len(b) for a, b in zip(tr_in_w, tr_out_w))
    print(f"train word count match: {same_nw}/{len(tr)} ({same_nw/len(tr)*100:.4f}%)")
    sup_in_w = [s.split(" ") for s in te_sup["input"]]
    sup_out_w = [s.split(" ") for s in te_sup["output"]]
    same_nw_sup = sum(len(a) == len(b) for a, b in zip(sup_in_w, sup_out_w))
    print(f"test support word count match: {same_nw_sup}/{len(te_sup)}")

    nw_tr = [len(a) for a in tr_in_w]
    nw_q = [len(s.split(" ")) for s in te_qry["input"]]
    print("train sentence word-count value counts:", dict(sorted(collections.Counter(nw_tr).items())))
    print("test query sentence word-count value counts:", dict(sorted(collections.Counter(nw_q).items())))

    # Word length & word length diff
    in_lens = []
    out_lens = []
    len_diffs = []
    in_vocab = collections.Counter()
    out_vocab = collections.Counter()
    for a, b in zip(tr_in_w, tr_out_w):
        for w1, w2 in zip(a, b):
            in_lens.append(len(w1))
            out_lens.append(len(w2))
            len_diffs.append(len(w2) - len(w1))
            in_vocab[w1] += 1
            out_vocab[w2] += 1
    te_in_vocab = set(w for s in te["input"] for w in s.split(" "))
    print(f"Input vocab size train={len(in_vocab)}, test={len(te_in_vocab)}, overlap={len(te_in_vocab & set(in_vocab))}/{len(te_in_vocab)}")
    print(f"Output vocab size train={len(out_vocab)}")
    print("Top 10 input words train:", in_vocab.most_common(10))
    print("Top 10 output words train:", out_vocab.most_common(10))
    print("Input word len counts :", dict(sorted(collections.Counter(in_lens).items())))
    print("Output word len counts:", dict(sorted(collections.Counter(out_lens).items())))
    print("len(out)-len(in) counts:", dict(sorted(collections.Counter(len_diffs).items())))

    # Check if sample_submission predictions are just random words from train input/output vocab
    sub_set = set(sub["pred_1"])
    print(f"Sample_sub unique words={len(sub_set)} | in train in_vocab={len(sub_set & set(in_vocab))} | in train out_vocab={len(sub_set & set(out_vocab))}")

    print("\n=== 3. SAMPLE MACHINES VERBATIM (3 train machines + 2 test T + 1 test TR) ===")
    for tid in tr["task_id"].unique()[:3]:
        print(f"\n--- Machine {tid} (train) ---")
        sub_df = tr[tr["task_id"] == tid]
        for _, r in sub_df.iterrows():
            print(f"  {r['row_id']:12s} | IN : {r['input']}")
            print(f"  {'':12s} | OUT: {r['output']}")

    for tid in new_tids[:2]:
        print(f"\n--- Machine {tid} (test NEW T) ---")
        sub_df = te[te["task_id"] == tid]
        for _, r in sub_df.iterrows():
            print(f"  {r['row_id']:12s} [{r['role']:7s}] | IN : {r['input']} | OUT: {r['output']}")

    for tid in ov_tids[:1]:
        print(f"\n--- Machine {tid} (test SEEN TR) ---")
        print("  [In train]:")
        for _, r in tr[tr["task_id"] == tid].iterrows():
            print(f"    {r['row_id']:12s} | IN : {r['input']} | OUT: {r['output']}")
        print("  [In test]:")
        for _, r in te[te["task_id"] == tid].iterrows():
            print(f"    {r['row_id']:12s} [{r['role']:7s}] | IN : {r['input']}")

    print("\n=== 4. DETERMINISM & CONTEXT DEPENDENCE TESTS ON TRAIN ===")
    # A. Is (task_id, full_left_prefix, target_word) 100% deterministic in train?
    prefix_map = collections.defaultdict(set)
    w1_map = collections.defaultdict(set)
    word_any_pos_map = collections.defaultdict(set)
    pos_word_map = collections.defaultdict(set)
    prev_word_map = collections.defaultdict(set)

    # Also test: within a single machine, how many times is word_last of test queries seen anywhere in support, at same prefix, etc.?
    # First scan first 5000 machines for fast exact determinism tests
    tr5k = tr.iloc[: 5000 * 13]
    for tid, inp, outp in zip(tr5k["task_id"], tr5k["input"], tr5k["output"]):
        wi = inp.split(" ")
        wo = outp.split(" ")
        for k in range(len(wi)):
            word_any_pos_map[(tid, wi[k])].add(wo[k])
            pos_word_map[(tid, k, wi[k])].add(wo[k])
            prefix = " ".join(wi[:k])
            prefix_map[(tid, prefix, wi[k])].add(wo[k])
            prev = "<BOS>" if k == 0 else wi[k - 1]
            prev_word_map[(tid, prev, wi[k])].add(wo[k])
            if k == 0:
                w1_map[(tid, wi[0])].add(wo[0])

    def conflict_rate(d):
        multi = [k for k, v in d.items() if len(v) > 1]
        tot_ge2 = 0
        return len(d), len(multi)

    # Specifically count groups with >= 2 occurrences
    def repeat_determinism(pairs_iter):
        cnt = collections.Counter()
        outs = collections.defaultdict(set)
        for key, val in pairs_iter:
            cnt[key] += 1
            outs[key].add(val)
        rep_keys = [k for k, c in cnt.items() if c >= 2]
        if not rep_keys:
            return 0, 0, 0.0
        det = sum(1 for k in rep_keys if len(outs[k]) == 1)
        return len(rep_keys), det, det / len(rep_keys) * 100.0

    # Fast re-pass on 5000 machines
    p_any, p_w0, p_pref, p_pos, p_prev, p_prev_out = [], [], [], [], [], []
    for tid, inp, outp in zip(tr5k["task_id"], tr5k["input"], tr5k["output"]):
        wi = inp.split(" ")
        wo = outp.split(" ")
        for k in range(len(wi)):
            p_any.append(((tid, wi[k]), wo[k]))
            p_pos.append(((tid, k, wi[k]), wo[k]))
            p_pref.append(((tid, tuple(wi[:k]), wi[k]), wo[k]))
            p_prev.append(((tid, "<BOS>" if k == 0 else wi[k - 1], wi[k]), wo[k]))
            p_prev_out.append(((tid, "<BOS>" if k == 0 else wo[k - 1], wi[k]), wo[k]))
            if k == 0:
                p_w0.append(((tid, wi[0]), wo[0]))

    for label, plist in [
        ("(tid, word) [any position/context]", p_any),
        ("(tid, word_pos_0) [position 0 only]", p_w0),
        ("(tid, word_pos_k, word) [word index k]", p_pos),
        ("(tid, prev_in_word, word)", p_prev),
        ("(tid, prev_out_word, word)", p_prev_out),
        ("(tid, full_in_prefix, word)", p_pref),
    ]:
        n_rep, n_det, pct = repeat_determinism(plist)
        print(f"  Determinism {label:38s}: {n_det:6d}/{n_rep:6d} identical ({pct:6.2f}%)")

    # Check sentence & query word coverage inside test support / TR train!
    print("\n=== 5. QUERY TARGET OVERLAP WITH MACHINE SUPPORT / TRAIN ===")
    # For T machines (850)
    sup_by_t = collections.defaultdict(list)
    for tid, inp, outp in zip(te_sup["task_id"], te_sup["input"], te_sup["output"]):
        sup_by_t[tid].append((inp.split(" "), outp.split(" ")))

    q_t = te_qry[te_qry["task_id"].isin(new_tids)]
    seen_target_word_t = 0
    seen_last_char_match = 0
    tot_qt = len(q_t)
    unigram_top2_hits = 0
    for tid, inp in zip(q_t["task_id"], q_t["input"]):
        wi = inp.split(" ")
        tgt = wi[-1]
        sup_words = [w for s_in, _ in sup_by_t[tid] for w in s_in]
        if tgt in sup_words:
            seen_target_word_t += 1
        # Check last words or char coverage
        sup_chars = set("".join(sup_words))
        if set(tgt).issubset(sup_chars):
            seen_last_char_match += 1
    print(f"T query target word seen ANYWHERE in 6 support sentences: {seen_target_word_t}/{tot_qt} ({seen_target_word_t/tot_qt*100:.2f}%)")
    print(f"T query target chars 100% covered in 6 support chars    : {seen_last_char_match}/{tot_qt} ({seen_last_char_match/tot_qt*100:.2f}%)")

    # Check sentence uniqueness / overlap in train and test
    tr_by_t = collections.defaultdict(list)
    for tid, inp, outp in zip(tr[tr["task_id"].isin(ov_tids)]["task_id"], tr[tr["task_id"].isin(ov_tids)]["input"], tr[tr["task_id"].isin(ov_tids)]["output"]):
        tr_by_t[tid].append((inp.split(" "), outp.split(" ")))
    q_tr = te_qry[te_qry["task_id"].isin(ov_tids)]
    seen_target_word_tr = 0
    for tid, inp in zip(q_tr["task_id"], q_tr["input"]):
        tgt = inp.split(" ")[-1]
        sup_words = {w for s_in, _ in tr_by_t[tid] for w in s_in}
        if tgt in sup_words:
            seen_target_word_tr += 1
    print(f"TR query target word seen ANYWHERE in 13 train sentences: {seen_target_word_tr}/{len(q_tr)} ({seen_target_word_tr/len(q_tr)*100:.2f}%)")

    # Quick check on a single machine: look at ALL word pairs (in -> out) with positions for first 2 machines
    print("\n=== 6. MICRO-ANATOMY OF SINGLE MACHINE WORD PAIRS ===")
    for tid in tr["task_id"].unique()[:2]:
        print(f"\nMachine {tid} word-by-word:")
        sub_df = tr[tr["task_id"] == tid]
        # Track repeated input words across all 13 sentences
        by_word = collections.defaultdict(list)
        for r_i, (_, r) in enumerate(sub_df.iterrows()):
            wi, wo = r["input"].split(" "), r["output"].split(" ")
            for k, (w1, w2) in enumerate(zip(wi, wo)):
                by_word[w1].append((r_i, k, wi[:k], w2, wo[:k]))
        for w1, occs in sorted(by_word.items(), key=lambda kv: -len(kv[1])):
            if len(occs) >= 2:
                print(f"  IN '{w1}' (count={len(occs)}):")
                for r_i, k, pin, w2, pout in occs:
                    print(f"    row={r_i:2d} pos={k} left_in={' '.join(pin):28s} -> OUT='{w2}' (left_out={' '.join(pout)})")


if __name__ == "__main__":
    main()
