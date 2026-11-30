"""Task-3 Deep Forensic Structural Audit: state triggers, cipher families, & within-machine laws."""
from __future__ import annotations

import collections
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "Task-3-Datavidia-11.0"
VOWELS = set("aeiou")


def is_pal(w: str) -> bool:
    return len(w) >= 3 and w == w[::-1]


def repeat_det(pairs_iter):
    cnt = collections.Counter()
    outs = collections.defaultdict(set)
    for k, v in pairs_iter:
        cnt[k] += 1
        outs[k].add(v)
    reps = [k for k, c in cnt.items() if c >= 2]
    if not reps:
        return 0, 0, 0.0
    det = sum(1 for k in reps if len(outs[k]) == 1)
    return len(reps), det, det / len(reps) * 100.0


def main():
    tr = pd.read_csv(DATA_DIR / "train.csv", keep_default_na=False)
    te = pd.read_csv(DATA_DIR / "test.csv", keep_default_na=False)
    te_sup = te[te["role"] == "support"]

    # 1. Inspect 5,000 machines for EXACT state trigger hypotheses!
    print("=== 1. HYPOTHESIS TESTING: WHAT DETERMINES MACHINE STATE FOR WORD w_k? ===")
    tr5k = tr.iloc[: 5000 * 13]

    hyp = collections.defaultdict(list)
    for tid, inp, outp in zip(tr5k["task_id"], tr5k["input"], tr5k["output"]):
        wi = inp.split(" ")
        wo = outp.split(" ")
        c_in = 0
        v_in = 0
        cons_in = 0
        c_out = 0
        v_out = 0
        pref_in_str = ""
        pref_out_str = ""
        for k in range(len(wi)):
            w = wi[k]
            o = wo[k]
            last_ch_in = "<B>" if k == 0 else pref_in_str[-1]
            last_ch_out = "<B>" if k == 0 else pref_out_str[-1]
            prev_w = "<B>" if k == 0 else wi[k - 1]
            prev_o = "<B>" if k == 0 else wo[k - 1]
            prev_w_len = 0 if k == 0 else len(prev_w)
            prev_o_len = 0 if k == 0 else len(prev_o)

            hyp["prev_in_last_ch"].append(((tid, last_ch_in, w), o))
            hyp["prev_in_first_ch"].append(((tid, "<B>" if k == 0 else prev_w[0], w), o))
            hyp["prev_out_last_ch"].append(((tid, last_ch_out, w), o))
            hyp["prev_out_first_ch"].append(((tid, "<B>" if k == 0 else prev_o[0], w), o))
            hyp["prev_in_last_2ch"].append(((tid, "<B>" if k == 0 else prev_w[-2:], w), o))
            hyp["prev_out_last_2ch"].append(((tid, "<B>" if k == 0 else prev_o[-2:], w), o))
            hyp["prev_in_last_is_vowel"].append(((tid, -1 if k == 0 else int(last_ch_in in VOWELS), w), o))
            hyp["pos_k"].append(((tid, k, w), o))
            hyp["pos_mod2"].append(((tid, k % 2, w), o))
            hyp["pos_mod3"].append(((tid, k % 3, w), o))
            hyp["c_in_mod2"].append(((tid, c_in % 2, w), o))
            hyp["c_in_mod3"].append(((tid, c_in % 3, w), o))
            hyp["c_in_mod4"].append(((tid, c_in % 4, w), o))
            hyp["c_in_mod5"].append(((tid, c_in % 5, w), o))
            hyp["c_in_plus_sp_mod2"].append(((tid, (c_in + k) % 2, w), o))
            hyp["c_in_plus_sp_mod3"].append(((tid, (c_in + k) % 3, w), o))
            hyp["c_in_plus_sp_mod4"].append(((tid, (c_in + k) % 4, w), o))
            hyp["v_in_mod2"].append(((tid, v_in % 2, w), o))
            hyp["v_in_mod3"].append(((tid, v_in % 3, w), o))
            hyp["v_in_mod4"].append(((tid, v_in % 4, w), o))
            hyp["cons_in_mod2"].append(((tid, cons_in % 2, w), o))
            hyp["c_out_mod2"].append(((tid, c_out % 2, w), o))
            hyp["c_out_mod3"].append(((tid, c_out % 3, w), o))
            hyp["c_out_mod4"].append(((tid, c_out % 4, w), o))
            hyp["prev_in_len"].append(((tid, prev_w_len, w), o))
            hyp["prev_out_len"].append(((tid, prev_o_len, w), o))
            hyp["prev_in_v_cnt"].append(((tid, 0 if k == 0 else sum(ch in VOWELS for ch in prev_w), w), o))
            hyp["prev_in_last_ch_and_pos0"].append(((tid, k == 0, last_ch_in, w), o))
            hyp["last_char_of_entire_prev_word_or_sum"].append(((tid, sum(ord(ch) for ch in pref_in_str) % 4, w), o))

            c_in += len(w)
            v_in += sum(ch in VOWELS for ch in w)
            cons_in += sum(ch not in VOWELS for ch in w)
            c_out += len(o)
            v_out += sum(ch in VOWELS for ch in o)
            pref_in_str = (pref_in_str + " " + w) if pref_in_str else w
            pref_out_str = (pref_out_str + " " + o) if pref_out_str else o

    for name, plist in sorted(hyp.items(), key=lambda kv: -repeat_det(kv[1])[2]):
        nr, nd, pct = repeat_det(plist)
        print(f"  {name:38s}: {nd:6d}/{nr:6d} ({pct:6.2f}%)")

    # 2. Check cross-sentence & structural patterns per machine on ALL 30,600 train + 850 test T!
    print("\n=== 2. MACHINE-LEVEL STRUCTURAL SIGNATURES (30,600 train & 850 test T) ===")
    def machine_stats(df, is_train=True):
        m_pal = 0
        m_same_len = 0
        m_all_suf_n = 0
        m_id_any = 0
        m_len_diff_vals = collections.Counter()
        n_m = 0
        for tid, g in df.groupby("task_id"):
            n_m += 1
            in_ws, out_ws = [], []
            for inp, outp in zip(g["input"], g["output"]):
                wi, wo = inp.split(" "), outp.split(" ")
                in_ws.extend(wi)
                out_ws.extend(wo)
            pal_frac = sum(is_pal(o) for o in out_ws) / len(out_ws)
            same_len_frac = sum(len(a) == len(b) for a, b in zip(in_ws, out_ws)) / len(out_ws)
            id_frac = sum(a == b for a, b in zip(in_ws, out_ws)) / len(out_ws)
            end_ch_frac = collections.Counter(o[-1] for o in out_ws).most_common(1)[0][1] / len(out_ws)
            if pal_frac >= 0.90:
                m_pal += 1
            if same_len_frac == 1.0:
                m_same_len += 1
            if end_ch_frac >= 0.95:
                m_all_suf_n += 1
            if id_frac > 0.05:
                m_id_any += 1
            for a, b in zip(in_ws, out_ws):
                m_len_diff_vals[len(b) - len(a)] += 1
        print(f"  Machines={n_m}: all_same_len={m_same_len} ({m_same_len/n_m*100:.1f}%), "
              f"palindrome>=90%={m_pal} ({m_pal/n_m*100:.1f}%), "
              f"single_end_char>=95%={m_all_suf_n} ({m_all_suf_n/n_m*100:.1f}%), "
              f"has>5%_identity={m_id_any} ({m_id_any/n_m*100:.1f}%)")

    print("Train machines:")
    machine_stats(tr.iloc[: 5000 * 13])
    print("Test T support machines:")
    machine_stats(te_sup)

    # 3. Inspect TR00017 (seen in Kaggle Description!) & 8 more random T machines (2 rows each)
    print("\n=== 3. VERBATIM CHECK: TR00017 (from Kaggle Description) & DIVERSE MACHINES ===")
    for tid in ["TR00017", "TR00003", "TR00004", "TR00005", "TR00006", "TR00007"]:
        print(f"\n--- {tid} ---")
        for _, r in tr[tr["task_id"] == tid].head(4).iterrows():
            print(f"  IN : {r['input']}")
            print(f"  OUT: {r['output']}")

    # 4. Also inspect 100% deterministic check on TR00000..TR00002 to find EXACT state rule for TR00000!
    print("\n=== 4. INSPECT ALL 13 ROWS OF TR00000 WITH CUMULATIVE COUNTS FOR WORD 'ora' & 'nobelatde' ===")
    for target in ["ora", "nobelatde", "nipu"]:
        print(f"\nTarget word '{target}' in TR00000:")
        for _, r in tr[tr["task_id"] == "TR00000"].iterrows():
            wi, wo = r["input"].split(" "), r["output"].split(" ")
            c_in, v_in, k_sp, c_out = 0, 0, 0, 0
            for k, (w, o) in enumerate(zip(wi, wo)):
                if w == target:
                    prev_w = "<B>" if k == 0 else wi[k - 1]
                    prev_o = "<B>" if k == 0 else wo[k - 1]
                    print(f"  {r['row_id']} pos={k} c_in={c_in:2d} c_in+k={c_in+k:2d} v_in={v_in:2d} c_out={c_out:2d} prev_in={prev_w:10s} prev_out={prev_o:10s} -> OUT={o}")
                c_in += len(w)
                v_in += sum(ch in VOWELS for ch in w)
                c_out += len(o)


if __name__ == "__main__":
    main()
