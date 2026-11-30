"""Task-3 v1 verification suite (CPU-safe): Tests 1-7 per planner blueprint."""
from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve()
SRC = HERE.parent
TASK3 = HERE.parents[2]  # ghani/task3
for p in (str(SRC), str(SRC.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import splits as splits_mod  # noqa: E402
from common import submission as submission_mod  # noqa: E402
from common.metrics import classify_machine_family  # noqa: E402
from common.tokenizer import (  # noqa: E402
    BOS_ID, END_ID, IN_ID, OUT_ID, PAD_ID, SPACE_ID, VOCAB_SIZE,
    decode_ids, encode_episode, encode_pair, encode_query_prefix, encode_text,
)
from model import ModelConfig, Task3Transformer  # noqa: E402
import dataset as ds_mod  # noqa: E402
import infer_v1  # noqa: E402

PASS = []


def check(name, cond, extra=""):
    status = "PASS" if cond else "FAIL"
    PASS.append((name, bool(cond)))
    print(f"[{status}] {name} {extra}")
    return bool(cond)


# ------------------------------------------------------------------ Test 1
def test1_tokenizer():
    print("\n=== Test 1: Tokenizer round-trip & error guard ===")
    check("VOCAB_SIZE == 32", VOCAB_SIZE == 32)
    tr = pd.read_csv(splits_mod.find_data_dir() / "train.csv", keep_default_na=False)
    sample = tr.sample(200, random_state=42)
    for inp, outp in zip(sample["input"], sample["output"]):
        encode_pair(inp, outp)
        encode_query_prefix(inp)
    # encode/decode round-trips
    for s in ["ora teklore", "nobelatde ora ora", "a b c"]:
        check(f"roundtrip {s!r}", decode_ids(encode_text(s)) == s)
    pairs = [(r["input"], r["output"]) for _, r in tr.head(8).iterrows()]
    ep = encode_episode(pairs, query_inp="ora teklore")
    txt = decode_ids(ep, stop_at_end=False)
    expect = "".join(i + o for i, o in pairs) + "ora teklore"
    check("episode decodes to concatenated text", txt == expect)
    # encode_pair / query_prefix shapes
    p = encode_pair("ab cd", "ef gh")
    check("encode_pair layout", p[0] == IN_ID and p[-1] == END_ID and OUT_ID in p)
    qp = encode_query_prefix("ab cd")
    check("query_prefix ends with OUT", qp[-1] == OUT_ID)
    check("episode starts BOS", ep[0] == BOS_ID)
    # illegal char raises
    try:
        encode_text("hello!")
        check("illegal char raises ValueError", False)
    except ValueError:
        check("illegal char raises ValueError", True)
    try:
        encode_text("ABC")
        check("uppercase raises ValueError", False)
    except ValueError:
        check("uppercase raises ValueError", True)


# ------------------------------------------------------------------ Test 2
def test2_splits():
    print("\n=== Test 2: Split integrity & zero leakage ===")
    cache = TASK3 / "cache" / "split_v1_seed42.json"
    split = splits_mod.load_split(cache, rebuild=True)
    n_train = len(split["train_full"])
    n_full13 = sum(1 for v in split["train_full"].values() if len(v) == 13)
    n_part10 = sum(1 for v in split["train_full"].values() if len(v) == 10)
    print(f"train_full machines={n_train} (13-row={n_full13}, 10-row={n_part10}) "
          f"val_T={len(split['val_T'])} val_TR={len(split['val_TR'])} test_TR={len(split['test_TR_tids'])}")
    check("train_full == 29750", n_train == 29750)
    check("val_T == 850", len(split["val_T"]) == 850)
    check("val_TR == 150", len(split["val_TR"]) == 150)
    check("test_TR == 150", len(split["test_TR_tids"]) == 150)
    check("13-row machines == 29600", n_full13 == 29600)
    check("10-row machines == 150", n_part10 == 150)
    # reload from cache validates again
    split2 = splits_mod.load_split(cache)
    check("cache reload identical", split2["train_full"] == split["train_full"])
    # val_T support indices: 6 distinct within 0..7, queries 8..12
    ok_sup = all(sorted(v["support"]) == v["support"] and len(v["support"]) == 6
                 and all(0 <= i < 8 for i in v["support"]) for v in split["val_T"].values())
    ok_q = all(v["query"] == [8, 9, 10, 11, 12] for v in split["val_T"].values())
    check("val_T support=6-of-8, query=8..12", ok_sup and ok_q)


# ------------------------------------------------------------------ Test 3
def test3_kv_equivalence():
    print("\n=== Test 3: KV-cache numerical equivalence (tiny, ~120 tokens) ===")
    torch.manual_seed(0)
    model = Task3Transformer(ModelConfig.tiny()).eval()
    pairs = [("ora teklore", "opapo awa"), ("nobelatde ora", "xufifux loue"),
             ("kiwo ora ora", "tetoulaqaluotet awuk")]
    seq = encode_episode(pairs)[:120]
    if len(seq) < 100:
        seq = (seq * 3)[:120]
    x = torch.tensor([seq])
    with torch.inference_mode():
        logits_full, _ = model(x, use_cache=False)
        k = len(seq) // 2
        _, kv = model(x[:, :k], use_cache=True)
        logits_step = []
        cur = x[:, k:]
        for t in range(cur.shape[1]):
            lg, kv = model(cur[:, t:t+1], past_kv=kv, use_cache=True)
            logits_step.append(lg[:, -1])
        logits_step = torch.stack(logits_step, dim=1)
    # Step t feeds seq[k+t] and its last-position logits equal full_logits[k+t]
    # (full logits index i predicts seq[i+1]).
    ref = logits_full[0, k:]  # [L-k, V]
    got = logits_step[0]      # [L-k, V]
    diff = (ref - got).abs().max().item()
    check(f"max_abs_diff < 1e-4 (got {diff:.3e})", diff < 1e-4)


# ------------------------------------------------------------------ Test 4
def test4_beam_constraints():
    print("\n=== Test 4: Word-count-constrained beam search (tiny random) ===")
    torch.manual_seed(1)
    model = Task3Transformer(ModelConfig.tiny()).eval()
    data_dir = splits_mod.find_data_dir()
    tr = pd.read_csv(data_dir / "train.csv", keep_default_na=False, nrows=200)
    sup = [(r["input"], r["output"]) for _, r in tr.head(6).iterrows()]
    device = torch.device("cpu")
    all_ok = True
    details = []
    for qin in ["ora", "ora teklore nobelatde", "kiwo ora ora eskunla nowegami"]:
        M = len(qin.split(" "))
        q_kv = infer_v1._prefill(model, infer_v1.encode_query_prefix(qin), device,
                                 past_kv=infer_v1._prefill(model, infer_v1.encode_episode(sup), device))
        finished = infer_v1._beam_decode(model, q_kv, qin, device, beam_size=4, max_out_len=140)
        n_words_ok = 0
        for sc, ids in finished:
            text = decode_ids(ids, stop_at_end=True).strip()
            w = text.split(" ") if text else []
            if len(w) == M and all("a" <= c <= "z" for c in "".join(w)):
                n_words_ok += 1
        ok = n_words_ok == len(finished) and len(finished) > 0
        all_ok &= ok
        details.append(f"M={M}: finished={len(finished)} all_M_words={n_words_ok == len(finished) and len(finished)>0}")
    check("all finished beams have exactly M words (M=1,3,5)", all_ok, " | ".join(details))
    # predict_machine end-to-end: preds valid & distinct-ish
    preds = infer_v1.predict_machine(model, sup, ["ora", "ora teklore nobelatde"], device,
                                     beam_size=4, n_perms=2, seed=42)
    okp = all(p1 and p2 and all("a" <= c <= "z" for c in p1 + p2) for p1, p2, _ in preds)
    check("predict_machine preds are non-empty [a-z]", okp)


# ------------------------------------------------------------------ Test 5
def test5_palindrome_unwrap():
    print("\n=== Test 5: Generic odd-palindrome unwrapper (T10081) ===")
    data_dir = splits_mod.find_data_dir()
    te = pd.read_csv(data_dir / "test.csv", keep_default_na=False)
    g = te[te["task_id"] == "T10081"]
    sup = [(r["input"], r["output"]) for _, r in g[g["role"] == "support"].iterrows()]
    check("T10081 has 6 support pairs", len(sup) == 6)
    det = infer_v1.detect_palindrome_support(sup)
    check("detect_palindrome_support(T10081) == True (>=90%)", det)
    un = infer_v1.unwrap_palindrome_pairs(sup)
    # verify halves: every output word o in original with palindrome property -> o[:len(w)]
    ok_half = True
    for (si, so), (ui, uo) in zip(sup, un):
        for w, o, u in zip(si.split(" "), so.split(" "), uo.split(" ")):
            if infer_v1._is_odd_pal_pair(w, o):
                if u != o[: len(w)]:
                    ok_half = False
    check("unwrap cuts palindrome outputs to left half", ok_half)
    # mirror check: opapo -> opa -> opapo exact
    check("mirror_half('opa') == 'opapo'", infer_v1.mirror_half("opa") == "opapo")
    # find a real palindrome word in T10081 support and verify round-trip
    rt_ok = False
    for si, so in sup:
        for w, o in zip(si.split(" "), so.split(" ")):
            if infer_v1._is_odd_pal_pair(w, o):
                h = o[: len(w)]
                rt_ok |= (infer_v1.mirror_half(h) == o)
    check("mirror(unwrap(o)) == o for support palindromes", rt_ok)
    # non-palindrome machine is NOT flagged
    tr = pd.read_csv(data_dir / "train.csv", keep_default_na=False, nrows=260)
    sup2 = [(r["input"], r["output"]) for _, r in tr[tr["task_id"] == tr["task_id"].iloc[0]].head(6).iterrows()]
    check("non-palindrome machine not flagged", not infer_v1.detect_palindrome_support(sup2))


# ------------------------------------------------------------------ Test 6
def test6_smoke():
    print("\n=== Test 6: End-to-end --smoke-test (tiny, CPU) ===")
    t0 = time.time()
    ckpt = TASK3 / "models" / "v1" / "last_v1.pt"
    if not ckpt.exists():
        r = subprocess.run(
            [sys.executable, str(SRC / "train_v1.py"), "--config", "tiny", "--smoke-test",
             "--num-workers", "0", "--eval-every-epochs", "2"],
            cwd=str(SRC), capture_output=True, text=True, timeout=1800)
        print(r.stdout[-3000:])
        if r.returncode != 0:
            print(r.stderr[-3000:])
        check("smoke train returncode == 0", r.returncode == 0)
    else:
        print("(checkpoint exists, skipping retrain)")
    elapsed = time.time() - t0
    print(f"smoke-train wall time: {elapsed:.1f}s")
    check("smoke artifacts exist", (TASK3 / "models" / "v1" / "last_v1.pt").exists())

    device = torch.device("cpu")
    model, _ = infer_v1.load_checkpoint(TASK3 / "models" / "v1" / "last_v1.pt", device)

    # eval-val subset
    data_dir = splits_mod.find_data_dir()
    split = splits_mod.load_split(data_dir=data_dir)
    tr = pd.read_csv(data_dir / "train.csv", keep_default_na=False)
    t1 = time.time()
    rep = infer_v1.run_eval_val(model, split, tr, data_dir, device,
                                beam_size=2, n_perms=1,
                                max_val_machines=5, max_val_tr_machines=3,
                                out_path=TASK3 / "models" / "v1" / "val_metrics_smoke.json")
    print(f"eval-val subset took {time.time()-t1:.1f}s")
    print(json.dumps({k: rep[k] for k in ("T", "TR", "composite") if k in rep}, indent=2)[:1500])
    check("eval-val subset produced metrics", rep.get("T", {}).get("n", 0) > 0)

    # predict-test subset (non-strict)
    t2 = time.time()
    stats = infer_v1.run_predict_test(
        model, split, tr, data_dir, device, beam_size=2, n_perms=1,
        max_test_machines=3, strict=False,
        out_path=TASK3 / "models" / "v1" / "smoke_sub_v1.csv")
    print(f"predict-test subset took {time.time()-t2:.1f}s -> {stats}")
    check("predict-test subset wrote rows", Path(stats["out_path"]).exists())

    # validator on dummy full 4700-row frame
    sample = pd.read_csv(data_dir / "sample_submission.csv", keep_default_na=False)
    dummy = pd.DataFrame({
        "row_id": sample["row_id"],
        "pred_1": ["abc"] * len(sample),
        "pred_2": ["abd"] * len(sample),
    })
    dummy_out = TASK3 / "models" / "v1" / "dummy_sub.csv"
    st = submission_mod.save_and_validate_submission(dummy, data_dir / "sample_submission.csv", dummy_out)
    check("validator accepts 4700-row dummy", st["n_rows"] == 4700 and st["sha256"])
    # validator rejects bad preds
    bad = dummy.copy()
    bad.loc[0, "pred_1"] = "has space"
    try:
        submission_mod.save_and_validate_submission(bad, data_dir / "sample_submission.csv",
                                                    TASK3 / "models" / "v1" / "dummy_bad.csv")
        check("validator rejects space in pred", False)
    except AssertionError:
        check("validator rejects space in pred", True)


# ------------------------------------------------------------------ Test 7
def test7_notebook():
    print("\n=== Test 7: Kaggle notebook validation ===")
    r = subprocess.run([sys.executable, str(SRC / "build_kaggle_notebook_v1.py")],
                       capture_output=True, text=True)
    check("builder returncode == 0", r.returncode == 0, r.stderr[-500:])
    ipynb = TASK3 / "notebooks" / "v1" / "kaggle_train_infer_v1.ipynb"
    nb = json.loads(ipynb.read_text())
    check("nbformat v4 valid", nb.get("nbformat") == 4 and len(nb["cells"]) == 5)
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    for mod in ["tokenizer.py", "splits.py", "metrics.py", "submission.py",
                "model.py", "dataset.py", "train_v1.py", "infer_v1.py"]:
        # sources embedded inside cell-2 json payload
        check(f"embedded {mod}", mod in src)
    check("DDP torchrun present", "torchrun" in src and "nproc_per_node=2" in src)
    check("max-train-hours 9.0 present", "9.0" in src)
    check("no internet installs", "pip install" not in src and "!pip" not in src)
    check("eval-val & predict-test cells", "--eval-val" in src and "--predict-test" in src)


def main():
    test1_tokenizer()
    test2_splits()
    test3_kv_equivalence()
    test4_beam_constraints()
    test5_palindrome_unwrap()
    test6_smoke()
    test7_notebook()
    n_fail = sum(1 for _, ok in PASS if not ok)
    print(f"\n===== {len(PASS)-n_fail}/{len(PASS)} checks passed =====")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
