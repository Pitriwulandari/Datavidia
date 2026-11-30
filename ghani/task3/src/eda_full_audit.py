"""Task-3 FULL 30,600 Machine Deep Audit — state hypotheses, cipher families, test coverage."""
from __future__ import annotations
import collections, sys, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "Task-3-Datavidia-11.0"
VOWELS = set("aeiou")

def repeat_det(pairs):
    cnt = collections.Counter()
    outs = collections.defaultdict(set)
    for k, v in pairs:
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
    te_qry = te[te["role"] == "query"]
    
    # === PART 1: State Hypothesis Testing on ALL 30,600 machines ===
    print("=" * 80)
    print("PART 1: STATE HYPOTHESIS TESTING — ALL 30,600 MACHINES (397,800 rows)")
    print("=" * 80)

    hyp = collections.defaultdict(list)
    for tid, inp, outp in zip(tr["task_id"], tr["input"], tr["output"]):
        wi = inp.split(" ")
        wo = outp.split(" ")
        c_in = 0; v_in = 0; cons_in = 0; c_out = 0; v_out = 0
        pref_in_str = ""; pref_out_str = ""
        for k in range(len(wi)):
            w, o = wi[k], wo[k]
            last_ch_in = "<B>" if k == 0 else pref_in_str[-1]
            last_ch_out = "<B>" if k == 0 else pref_out_str[-1]
            prev_w = "<B>" if k == 0 else wi[k-1]
            prev_o = "<B>" if k == 0 else wo[k-1]
            prev_w_len = 0 if k == 0 else len(prev_w)
            prev_o_len = 0 if k == 0 else len(prev_o)

            hyp["(tid,word) [context-free]"].append(((tid, w), o))
            hyp["(tid,pos_k,word)"].append(((tid, k, w), o))
            hyp["(tid,pos%2,word)"].append(((tid, k%2, w), o))
            hyp["(tid,pos%3,word)"].append(((tid, k%3, w), o))
            hyp["(tid,pos%4,word)"].append(((tid, k%4, w), o))
            hyp["(tid,prev_in_word,word)"].append(((tid, prev_w, w), o))
            hyp["(tid,prev_out_word,word)"].append(((tid, prev_o, w), o))
            hyp["(tid,prev_in_last_ch,word)"].append(((tid, last_ch_in, w), o))
            hyp["(tid,prev_out_last_ch,word)"].append(((tid, last_ch_out, w), o))
            hyp["(tid,prev_in_last_2ch,word)"].append(((tid, "<B>" if k==0 else prev_w[-2:], w), o))
            hyp["(tid,prev_out_last_2ch,word)"].append(((tid, "<B>" if k==0 else prev_o[-2:], w), o))
            hyp["(tid,c_in%2,word)"].append(((tid, c_in%2, w), o))
            hyp["(tid,c_in%3,word)"].append(((tid, c_in%3, w), o))
            hyp["(tid,c_in%4,word)"].append(((tid, c_in%4, w), o))
            hyp["(tid,c_in%5,word)"].append(((tid, c_in%5, w), o))
            hyp["(tid,c_in%6,word)"].append(((tid, c_in%6, w), o))
            hyp["(tid,c_out%2,word)"].append(((tid, c_out%2, w), o))
            hyp["(tid,c_out%3,word)"].append(((tid, c_out%3, w), o))
            hyp["(tid,c_out%4,word)"].append(((tid, c_out%4, w), o))
            hyp["(tid,(c_in+k)%2,word)"].append(((tid, (c_in+k)%2, w), o))
            hyp["(tid,(c_in+k)%3,word)"].append(((tid, (c_in+k)%3, w), o))
            hyp["(tid,(c_in+k)%4,word)"].append(((tid, (c_in+k)%4, w), o))
            hyp["(tid,v_in%2,word)"].append(((tid, v_in%2, w), o))
            hyp["(tid,v_in%3,word)"].append(((tid, v_in%3, w), o))
            hyp["(tid,v_in%4,word)"].append(((tid, v_in%4, w), o))
            hyp["(tid,cons_in%2,word)"].append(((tid, cons_in%2, w), o))
            hyp["(tid,cons_in%3,word)"].append(((tid, cons_in%3, w), o))
            hyp["(tid,prev_in_len,word)"].append(((tid, prev_w_len, w), o))
            hyp["(tid,prev_out_len,word)"].append(((tid, prev_o_len, w), o))
            hyp["(tid,prev_in_vcount,word)"].append(((tid, 0 if k==0 else sum(ch in VOWELS for ch in prev_w), w), o))
            hyp["(tid,prev_out_vcount,word)"].append(((tid, 0 if k==0 else sum(ch in VOWELS for ch in prev_o), w), o))
            hyp["(tid,full_in_prefix,word)"].append(((tid, tuple(wi[:k]), w), o))

            c_in += len(w); v_in += sum(ch in VOWELS for ch in w)
            cons_in += sum(ch not in VOWELS for ch in w); c_out += len(o)
            v_out += sum(ch in VOWELS for ch in o)
            pref_in_str = (pref_in_str + " " + w) if pref_in_str else w
            pref_out_str = (pref_out_str + " " + o) if pref_out_str else o

    print(f"\n{'Hypothesis':50s} | {'Determ':>8s}/{'Repeats':>8s} | {'Det %':>8s}")
    print("-" * 85)
    results = []
    for name, plist in sorted(hyp.items(), key=lambda kv: -repeat_det(kv[1])[2]):
        nr, nd, pct = repeat_det(plist)
        print(f"  {name:48s} | {nd:8d}/{nr:8d} | {pct:7.2f}%")
        results.append((name, nd, nr, pct))

    # === PART 2: Per-machine perfect state hypothesis identification ===
    print("\n" + "=" * 80)
    print("PART 2: PER-MACHINE PERFECT STATE — which single state function perfectly explains EACH machine?")
    print("=" * 80)

    # For each machine, test which minimal state hypothesis achieves 100% determinism
    state_fns = {
        "context-free": lambda tid, wi, wo, k: (),
        "pos_k": lambda tid, wi, wo, k: (k,),
        "pos%2": lambda tid, wi, wo, k: (k%2,),
        "pos%3": lambda tid, wi, wo, k: (k%3,),
        "pos%4": lambda tid, wi, wo, k: (k%4,),
        "prev_out_word": lambda tid, wi, wo, k: (wo[k-1] if k>0 else "<B>",),
        "prev_in_word": lambda tid, wi, wo, k: (wi[k-1] if k>0 else "<B>",),
        "prev_out_last_ch": lambda tid, wi, wo, k: (wo[k-1][-1] if k>0 else "<B>",),
        "prev_in_last_ch": lambda tid, wi, wo, k: (wi[k-1][-1] if k>0 else "<B>",),
        "prev_out_last_2ch": lambda tid, wi, wo, k: (wo[k-1][-2:] if k>0 else "<B>",),
        "prev_in_last_2ch": lambda tid, wi, wo, k: (wi[k-1][-2:] if k>0 else "<B>",),
        "c_in%2": None,  # will compute cumulative below
        "c_in%3": None,
        "c_in%4": None,
        "c_in%5": None,
        "c_in%6": None,
        "c_out%2": None,
        "c_out%3": None,
        "c_out%4": None,
        "v_in%2": None,
        "v_in%3": None,
        "v_in%4": None,
    }

    per_machine_state = {}
    state_fn_counts = collections.Counter()
    no_repeat_machines = 0
    ambig_machines = 0
    
    priority_order = [
        "context-free",
        "pos%2", "pos%3", "pos%4",
        "prev_out_last_ch", "prev_in_last_ch",
        "prev_out_last_2ch", "prev_in_last_2ch",
        "prev_out_word", "prev_in_word",
        "c_in%2", "c_in%3", "c_in%4", "c_in%5", "c_in%6",
        "c_out%2", "c_out%3", "c_out%4",
        "v_in%2", "v_in%3", "v_in%4",
        "pos_k",
    ]
    
    for tid, g in tr.groupby("task_id"):
        # Build per-word map: (state_key, input_word) -> set of outputs
        maps = {sfn: collections.defaultdict(set) for sfn in priority_order}
        counts = {sfn: collections.Counter() for sfn in priority_order}
        
        for inp, outp in zip(g["input"], g["output"]):
            wi, wo = inp.split(" "), outp.split(" ")
            c_in = 0; v_in = 0; c_out = 0
            for k in range(len(wi)):
                w, o = wi[k], wo[k]
                # Compute all state keys
                keys = {}
                keys["context-free"] = ()
                keys["pos_k"] = (k,)
                keys["pos%2"] = (k%2,)
                keys["pos%3"] = (k%3,)
                keys["pos%4"] = (k%4,)
                keys["prev_out_word"] = (wo[k-1] if k>0 else "<B>",)
                keys["prev_in_word"] = (wi[k-1] if k>0 else "<B>",)
                keys["prev_out_last_ch"] = (wo[k-1][-1] if k>0 else "<B>",)
                keys["prev_in_last_ch"] = (wi[k-1][-1] if k>0 else "<B>",)
                keys["prev_out_last_2ch"] = (wo[k-1][-2:] if k>0 else "<B>",)
                keys["prev_in_last_2ch"] = (wi[k-1][-2:] if k>0 else "<B>",)
                keys["c_in%2"] = (c_in%2,)
                keys["c_in%3"] = (c_in%3,)
                keys["c_in%4"] = (c_in%4,)
                keys["c_in%5"] = (c_in%5,)
                keys["c_in%6"] = (c_in%6,)
                keys["c_out%2"] = (c_out%2,)
                keys["c_out%3"] = (c_out%3,)
                keys["c_out%4"] = (c_out%4,)
                keys["v_in%2"] = (v_in%2,)
                keys["v_in%3"] = (v_in%3,)
                keys["v_in%4"] = (v_in%4,)
                
                for sfn in priority_order:
                    sk = keys[sfn]
                    maps[sfn][(sk, w)].add(o)
                    counts[sfn][(sk, w)] += 1
                
                c_in += len(w); v_in += sum(ch in VOWELS for ch in w); c_out += len(o)
        
        # For each state fn, check if ALL repeated (word,state) keys have single output
        perfect_states = []
        has_repeats = False
        for sfn in priority_order:
            reps = [(k,v) for k,v in maps[sfn].items() if counts[sfn][k] >= 2]
            if reps:
                has_repeats = True
                if all(len(v) == 1 for _,v in reps):
                    perfect_states.append(sfn)
        
        if not has_repeats:
            no_repeat_machines += 1
            per_machine_state[tid] = "no_repeats"
        elif perfect_states:
            best = perfect_states[0]  # simplest in priority order
            per_machine_state[tid] = best
            state_fn_counts[best] += 1
        else:
            per_machine_state[tid] = "NONE_PERFECT"
            ambig_machines += 1

    print(f"\nTotal machines: {len(per_machine_state)}")
    print(f"No repeated (state,word) pairs (can't test): {no_repeat_machines}")
    print(f"No single perfect state fn found: {ambig_machines}")
    print(f"\nPerfect state function distribution:")
    for sfn, cnt in state_fn_counts.most_common():
        print(f"  {sfn:30s}: {cnt:6d} ({cnt/len(per_machine_state)*100:.2f}%)")

    # === PART 3: Character-level transformation analysis ===
    print("\n" + "=" * 80)
    print("PART 3: CHARACTER-LEVEL TRANSFORMATION PATTERNS (sample 1000 machines)")
    print("=" * 80)

    # For same-length machines, is it a simple char substitution?
    same_len_machines = []
    for tid, g in tr.groupby("task_id"):
        all_same = True
        for inp, outp in zip(g["input"], g["output"]):
            wi, wo = inp.split(" "), outp.split(" ")
            if any(len(a) != len(b) for a, b in zip(wi, wo)):
                all_same = False
                break
        if all_same:
            same_len_machines.append(tid)
    
    print(f"Same-length machines: {len(same_len_machines)}/{len(per_machine_state)} ({len(same_len_machines)/len(per_machine_state)*100:.1f}%)")
    
    # For same-length context-free machines, check if char substitution is consistent
    n_pure_subst = 0
    n_positional_subst = 0
    sample_tids = same_len_machines[:2000]
    for tid in sample_tids:
        g = tr[tr["task_id"] == tid]
        # Build char map across all words at pos 0 (context-free test)
        char_map_global = collections.defaultdict(set)
        char_map_per_charpos = collections.defaultdict(set)
        for inp, outp in zip(g["input"], g["output"]):
            wi, wo = inp.split(" "), outp.split(" ")
            for w, o in zip(wi, wo):
                for ci, (c1, c2) in enumerate(zip(w, o)):
                    char_map_global[c1].add(c2)
                    char_map_per_charpos[(ci, c1)].add(c2)
        
        if all(len(v) == 1 for v in char_map_global.values()):
            n_pure_subst += 1
        elif all(len(v) == 1 for v in char_map_per_charpos.values()):
            n_positional_subst += 1

    print(f"Of {len(sample_tids)} same-len machines sampled: pure char subst={n_pure_subst}, positional char subst={n_positional_subst}")

    # === PART 4: Length change patterns ===
    print("\n" + "=" * 80)
    print("PART 4: WORD LENGTH CHANGE PATTERNS")
    print("=" * 80)
    len_change_dist = collections.Counter()
    len_change_per_machine = collections.defaultdict(set)
    for tid, inp, outp in zip(tr["task_id"], tr["input"], tr["output"]):
        wi, wo = inp.split(" "), outp.split(" ")
        for w, o in zip(wi, wo):
            d = len(o) - len(w)
            len_change_dist[d] += 1
            len_change_per_machine[tid].add(d)
    
    print("Global length change distribution:")
    for d, cnt in sorted(len_change_dist.items()):
        print(f"  delta={d:+3d}: {cnt:8d} ({cnt/sum(len_change_dist.values())*100:.2f}%)")
    
    # Machines with single consistent length change
    single_delta = sum(1 for v in len_change_per_machine.values() if len(v) == 1)
    print(f"\nMachines with single consistent delta: {single_delta}/{len(len_change_per_machine)} ({single_delta/len(len_change_per_machine)*100:.1f}%)")
    if single_delta > 0:
        delta_counts = collections.Counter(next(iter(v)) for v in len_change_per_machine.values() if len(v) == 1)
        for d, cnt in sorted(delta_counts.items()):
            print(f"  all-delta={d:+3d}: {cnt:6d} machines")

    # === PART 5: Test set coverage analysis ===
    print("\n" + "=" * 80)
    print("PART 5: TEST SET COVERAGE & DIFFICULTY ANALYSIS")
    print("=" * 80)
    
    # For T machines (new, 850): only 6 support sentences
    new_tids = set(te["task_id"]) - set(tr["task_id"])
    ov_tids = set(te["task_id"]) & set(tr["task_id"])
    
    # Build support data per T machine
    sup_data = collections.defaultdict(list)
    for _, r in te_sup.iterrows():
        wi = r["input"].split(" ")
        wo = r["output"].split(" ")
        sup_data[r["task_id"]].append((wi, wo))
    
    # For each query, check if we can solve it
    q_analysis = {"T": {"total": 0, "nwords": [], "has_target_word_in_sup": 0, 
                         "char_coverage": 0, "single_word": 0},
                  "TR": {"total": 0, "nwords": [], "has_target_word_in_sup": 0,
                          "char_coverage": 0, "single_word": 0}}
    
    # Build TR data  
    tr_data = collections.defaultdict(list)
    for tid in ov_tids:
        g = tr[tr["task_id"] == tid]
        for inp, outp in zip(g["input"], g["output"]):
            tr_data[tid].append((inp.split(" "), outp.split(" ")))
    
    for _, r in te_qry.iterrows():
        tid = r["task_id"]
        wi = r["input"].split(" ")
        is_T = tid in new_tids
        cat = "T" if is_T else "TR"
        q_analysis[cat]["total"] += 1
        q_analysis[cat]["nwords"].append(len(wi))
        
        if len(wi) == 1:
            q_analysis[cat]["single_word"] += 1
        
        # Data to check against
        ref = sup_data[tid] if is_T else (tr_data[tid] + sup_data.get(tid, []))
        ref_input_words = set(w for s_in, _ in ref for w in s_in)
        ref_output_words = set(w for _, s_out in ref for w in s_out)
        ref_input_chars = set(c for w in ref_input_words for c in w)
        ref_output_chars = set(c for w in ref_output_words for c in w)
        
        tgt = wi[-1]  # target word to predict
        if tgt in ref_input_words:
            q_analysis[cat]["has_target_word_in_sup"] += 1
        
        if set(tgt).issubset(ref_input_chars):
            q_analysis[cat]["char_coverage"] += 1
    
    for cat in ["T", "TR"]:
        qa = q_analysis[cat]
        print(f"\n{cat} queries: {qa['total']}")
        print(f"  Single-word queries: {qa['single_word']} ({qa['single_word']/qa['total']*100:.1f}%)")
        print(f"  Word count dist: {dict(sorted(collections.Counter(qa['nwords']).items()))}")
        print(f"  Target word seen in support/train: {qa['has_target_word_in_sup']}/{qa['total']} ({qa['has_target_word_in_sup']/qa['total']*100:.1f}%)")
        print(f"  Target chars 100% covered: {qa['char_coverage']}/{qa['total']} ({qa['char_coverage']/qa['total']*100:.1f}%)")

    # === PART 6: Can we do verbatim lookup? ===
    print("\n" + "=" * 80)
    print("PART 6: VERBATIM LOOKUP POTENTIAL (exact sentence match)")
    print("=" * 80)
    
    # For TR machines: query sentence might match a train sentence exactly
    exact_match_tr = 0
    prefix_match_tr = 0
    for _, r in te_qry[te_qry["task_id"].isin(ov_tids)].iterrows():
        tid = r["task_id"]
        qinp = r["input"]
        for s_in, s_out in tr_data[tid]:
            if " ".join(s_in) == qinp:
                exact_match_tr += 1
                break
            if " ".join(s_in).startswith(qinp):
                prefix_match_tr += 1
    
    tr_q_total = len(te_qry[te_qry["task_id"].isin(ov_tids)])
    print(f"TR queries with exact sentence match in train: {exact_match_tr}/{tr_q_total}")
    print(f"TR queries with prefix match in train: {prefix_match_tr}/{tr_q_total}")
    
    # For T machines: query might match support exactly
    exact_match_t = 0
    for _, r in te_qry[te_qry["task_id"].isin(new_tids)].iterrows():
        tid = r["task_id"]
        qinp = r["input"]
        for s_in, s_out in sup_data[tid]:
            if " ".join(s_in) == qinp:
                exact_match_t += 1
                break
    
    t_q_total = len(te_qry[te_qry["task_id"].isin(new_tids)])
    print(f"T queries with exact sentence match in support: {exact_match_t}/{t_q_total}")

    # === PART 7: GPU check ===
    print("\n" + "=" * 80)
    print("PART 7: HARDWARE & FRAMEWORK CHECK")
    print("=" * 80)
    import torch
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
    import sys
    print(f"Python: {sys.version}")
    import os
    print(f"CPU cores: {os.cpu_count()}")
    
    print("\n\nDONE — Full audit complete.")

if __name__ == "__main__":
    main()
