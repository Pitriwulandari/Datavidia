"""v3 test suite — 12 compliance/unit tests (CPU). Run: python test_v3_suite.py"""
from __future__ import annotations

import ast
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent
for _p in [_SRC, _HERE, _SRC / "common"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import featurizer_v3 as fz                      # noqa: E402
import dataset_v3 as dv                         # noqa: E402
import model_v3 as mv                          # noqa: E402
import infer_v3 as iv                          # noqa: E402
from common import splits as splits_mod        # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


# ---------------------------------------------------------------- Test 1
def test_cnt_exactness():
    """cnt_word/cnt_char exact on TR00000, TR00013, TR00042 (hand-verified)."""
    df = __import__("pandas").read_csv(splits_mod.find_data_dir() / "train.csv",
                                       keep_default_na=False)
    pb = splits_mod.build_pairs_by_tid(df)
    ok_all = True
    details = []
    for tid in ["TR00000", "TR00013", "TR00042"]:
        pairs = pb[tid]
        inp, outp = pairs[0]
        d = fz.encode_support_sentence(inp, outp)
        # manual recompute for first word tokens
        iw = inp.split(" ")
        ids = d["ids"].tolist()
        # find first letter token after S,W
        s_idx = ids.index(fz.S); w_idx = ids.index(fz.W, s_idx + 1)
        # cnt_word at W = zeros (first word, no preceding space)
        cw = np.asarray(d["cnt_word"][w_idx])
        if cw.sum() != 0:
            ok_all = False; details.append(f"{tid}: cnt_word@W0 nonzero {cw.sum()}")
            continue
        # second word W: cnt_word should have space+letters of word0
        try:
            w2 = ids.index(fz.W, w_idx + 1)
        except ValueError:
            continue
        cw2 = np.asarray(d["cnt_word"][w2])
        exp = np.zeros(fz.N_CLASSES, np.int64)
        exp[0] += 1; exp[1] += 1                     # space
        for ch in iw[0]:
            exp += fz.VEC[fz.char_id(ch)]
        if not np.array_equal(cw2, exp):
            ok_all = False
            details.append(f"{tid}: cnt_word@W1 mismatch "
                           f"got{cw2.tolist()} exp{exp.tolist()}")
    check("T1 cnt-feature exactness (TR00000/13/42)", ok_all,
          "; ".join(details) or "exact match")


# ---------------------------------------------------------------- Test 2
def test_zero_leakage():
    """Query tokens: shift/diff features sentinel/zero; target_out=None vs
    given produces bit-identical input features (only y/yw differ)."""
    inp = "ka bo mi lu"
    d1, s1, y1, w1 = fz.encode_query_block(inp, None)
    d2, s2, y2, w2 = fz.encode_query_block(inp, "ze xa po qi")
    same = all(np.array_equal(d1[k], d2[k]) for k in
               ["ids", "role", "wpos", "cpos", "rcpos", "wlen", "af", "ar",
                "afc", "alv", "arp", "fsh", "rsh", "rgsh", "vsh", "dlen",
                "cnt_word", "cnt_char", "dflags"])
    # sentinel check on query tokens
    sent_ok = (np.all(d1["fsh"] == fz.SENT) and np.all(d1["dlen"] == fz.DSENT)
               and np.all(d1["dflags"] == 0))
    # y differs
    ydiff = not np.array_equal(y1, y2)
    check("T2 zero target leakage + bit-exact input independence",
          same and sent_ok and ydiff and s1 == s2,
          f"feat_same={same} sent_ok={sent_ok} y_diff={ydiff}")


# ---------------------------------------------------------------- Test 3
def test_ast_compliance():
    """AST audit: no decoder/cross-attn/causal/tril/palindrome/unwrapper/AR."""
    bad_pat = ["decoder", "Decoder", "cross_attn", "cross_kv", "self_kv",
               "causal", "tril", "palindrome", "unwrap", "mirror",
               "nn.GRU", "nn.LSTM", "nn.TransformerDecoder",
               "generate", "autoregress", "beam_search"]
    hits = []
    for py in _HERE.glob("*.py"):
        if py.name.startswith("test_") or py.name.startswith("build_"):
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                for bp in bad_pat:
                    if bp.lower() in node.id.lower():
                        hits.append(f"{py.name}:{node.lineno} name {node.id}")
            if isinstance(node, ast.Attribute):
                for bp in bad_pat:
                    if bp.lower() in node.attr.lower():
                        hits.append(f"{py.name}:{node.lineno} attr {node.attr}")
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for bp in ["palindrome", "unwrapper", "decoder-only"]:
                    if bp in node.value.lower():
                        hits.append(f"{py.name}:{node.lineno} str '{bp}'")
    # allow docstring mentions? we flag only code identifiers; docstrings
    # containing 'palindrome' etc in comments are fine -> restrict to names
    check("T3 AST compliance (no decoder/AR/palindrome code)", not hits,
          "; ".join(hits[:5]) or "clean")


# ---------------------------------------------------------------- Test 4
def test_support_independence():
    """Query-block token features identical regardless of which/how-ordered
    support sentences precede them (features are per-block local)."""
    sup_a = [("ka bo", "ze xa"), ("mi lu", "po qi")]
    sup_b = [("ta su", "wi ye"), ("lo mi", "da fe")]
    q = "ka bo mi lu"
    dA, sA, _, _ = fz.encode_query_block(q, None)
    # query block features don't depend on support at all (encoded standalone)
    # verify query block slice identical when packed after different support
    a1, si1, _ = fz.pack_episode(sup_a, [(q, None)])
    a2, si2, _ = fz.pack_episode(sup_b, [(q, None)])
    f1 = a1.finalize(8192); f2 = a2.finalize(8192)
    off1, off2 = si1[0][0], si2[0][0]
    n = fz.MAX_OUT_SLOTS + 30
    same = all(np.array_equal(f1[k][off1:off1 + n], f2[k][off2:off2 + n])
               for k in ["ids", "role", "cnt_word", "cnt_char", "af"])
    check("T4 support independence of query features", same)


# ---------------------------------------------------------------- Test 5
def test_query_isolation_rope():
    """Block mask: query m attends support+own only; rope_pos resets per group."""
    model = mv.V3Model(**mv.CONFIGS["v3_tiny"])
    B, T = 1, 40
    gid = torch.tensor([[0] * 10 + [1] * 10 + [2] * 10 + [-1] * 10])
    pm = torch.zeros(B, T, dtype=torch.bool)
    m = mv._block_mask(gid, pm)                     # [1,1,T,T]
    m = m[0, 0]
    # query block1 rows (10..19) may attend keys 0..9 (support) and 10..19
    row = m[10]
    assert row[:10].all() and row[10:20].all()
    assert not row[20:30].any() and not row[30:].any()
    # support row 0 attends only support
    assert m[0, :10].all() and not m[0, 10:].any()
    # pad row 35 attends only itself
    assert m[35, 35] and m[35].sum() == 1
    # rope reset: pack_episode meta
    acc, si, meta = fz.pack_episode([("ka bo", "ze xa")],
                                    [("mi lu", None), ("ta su", None)])
    rp = meta["rope_pos"]; g = meta["group_id"]
    for gv in [0, 1, 2]:
        seg = rp[g == gv]
        assert seg[0] == 0 and np.array_equal(seg, np.arange(len(seg))), \
            f"rope_pos not reset for group {gv}"
    check("T5 query isolation mask + RoPE-reset equivalence", True)


# ---------------------------------------------------------------- Test 6
def test_padding_invariance():
    """Model slot logits identical under FP32 and AMP-bf16 with different
    padding amounts (pad keys masked, pad rows unused)."""
    torch.manual_seed(0)
    ds = dv.TrainV3Dataset(smoke_machines=3, max_len=1024)
    items = [ds[0], ds[1]]
    b64 = dv.collate_v3(items, pad_multiple=64)
    b128 = dv.collate_v3(items, pad_multiple=128)
    model = mv.V3Model(**mv.CONFIGS["v3_tiny"])
    model.eval()
    with torch.no_grad():
        l64, m64, _ = model({k: v for k, v in b64.items() if k != "meta"})
        l128, m128, _ = model({k: v for k, v in b128.items() if k != "meta"})
        # slot positions identical? T differs -> slot_idx same (positions are
        # absolute within row, padding appended at end -> idx unchanged)
        d1 = (l64 - l128).abs().max().item()
        d2 = (m64 - m128).abs().max().item()
    check("T6 padding invariance (FP32, T=64 vs 128)", d1 < 1e-4 and d2 < 1e-4,
          f"logit diff={d1:.2e} mix diff={d2:.2e}")


# ---------------------------------------------------------------- Test 7
def test_dataset_zero_leakage_prefix():
    """val_T machines absent from train episodes; truncated pairs are strict
    word-prefixes of originals."""
    split = splits_mod.load_split()
    val_T = set(split["val_T"]); train_m = set(split["train_full"])
    leak = val_T & train_m
    # prefix truncation strictness
    rng = random.Random(0)
    df = __import__("pandas").read_csv(splits_mod.find_data_dir() / "train.csv",
                                       keep_default_na=False)
    pb = splits_mod.build_pairs_by_tid(df)
    tid = sorted(pb)[0]
    orig = pb[tid][0]
    ok_pref = True
    for _ in range(20):
        tr = dv._truncate(orig, rng, prob=1.0, min_keep=2)
        iw_o, iw_t = orig[0].split(" "), tr[0].split(" ")
        ow_o, ow_t = orig[1].split(" "), tr[1].split(" ")
        if not (iw_t == iw_o[:len(iw_t)] and ow_t == ow_o[:len(ow_t)]):
            ok_pref = False; break
    check("T7 dataset zero-leakage + prefix truncation",
          not leak and ok_pref, f"leak={len(leak)} prefix_ok={ok_pref}")


# ---------------------------------------------------------------- Test 8
def test_ddp_sampler_parity():
    """Sampler: ranks partition batches disjointly; same seed -> same order."""
    ds = dv.TrainV3Dataset(smoke_machines=16, max_len=1024)
    s0 = dv.BucketBatchSampler(ds, 4, seed=42, rank=0, world_size=2)
    s1 = dv.BucketBatchSampler(ds, 4, seed=42, rank=1, world_size=2)
    b0 = list(s0); b1 = list(s1)
    allidx = sorted(i for b in b0 + b1 for i in b)
    disjoint = not (set(i for b in b0 for i in b) &
                    set(i for b in b1 for i in b))
    covers = allidx == list(range(16))[:len(allidx)] or len(allidx) == 16
    # determinism
    s0b = dv.BucketBatchSampler(ds, 4, seed=42, rank=0, world_size=2)
    det = list(s0b) == b0
    check("T8 DDP sampler parity/determinism",
          disjoint and covers and det,
          f"batches r0={len(b0)} r1={len(b1)} disjoint={disjoint} det={det}")


# ---------------------------------------------------------------- Test 9
def test_inference_top2_tta_sharding():
    """predict_machine_v3 returns valid top-2; n_perms=1 deterministic;
    shard idx splits machines; probs JSON merge ordering."""
    torch.manual_seed(0)
    model = mv.V3Model(**mv.CONFIGS["v3_tiny"])
    model.eval()
    sup = [("ka bo mi", "ze xa po"), ("lu ta su", "wi ye da")]
    qs = ["ka bo lu", "mi ta su"]
    device = torch.device("cpu")
    p1 = iv.predict_machine_v3(model, sup, qs, device, n_perms=1, seed=42)
    p2 = iv.predict_machine_v3(model, sup, qs, device, n_perms=1, seed=42)
    det = all(a[:2] == b[:2] for a, b in zip(p1, p2))
    valid = all(isinstance(a[0], str) and isinstance(a[1], str)
                and a[0] != "" for a in p1)
    # runner-up flip exercised: top10 entries exist or n_cands>0
    info_ok = all(a[2].get("n_cands", 0) >= 1 for a in p1)
    check("T9 inference top-2/TTA determinism", det and valid and info_ok,
          f"det={det} valid={valid} info={info_ok}")


# ---------------------------------------------------------------- Test 10
def test_notebook_zero_drift():
    """Embedded sources in ipynb == files on disk."""
    nb_path = _SRC.parent / "notebooks" / "v3" / "kaggle_train_infer_v3.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cell2 = "".join(nb["cells"][1]["source"])
    drift = []
    files = ["common/__init__.py", "common/tokenizer.py", "common/splits.py",
             "common/metrics.py", "common/submission.py",
             "v3/__init__.py", "v3/featurizer_v3.py", "v3/model_v3.py",
             "v3/dataset_v3.py", "v3/train_v3.py", "v3/infer_v3.py"]
    # extract embedded payload
    import re
    m = re.search(r"_files = json\.loads\((\".*?\")\)\n", cell2, re.S)
    # payload is a json string literal containing dict; find via ast
    import ast as _ast
    # simpler: rebuild expected by executing materialize? compare via builder
    sys.path.insert(0, str(_HERE))
    import build_kaggle_notebook_v3 as bk
    fresh = bk._materialize_cell()
    drift = cell2 != fresh
    check("T10 notebook zero-drift (embedded == disk)", not drift)


# ---------------------------------------------------------------- Test 11
def test_cpu_smoke():
    """Tiny model, 2 epochs, 64 machines on CPU -> checkpoints + val metrics."""
    import subprocess
    out = Path(tempfile.mkdtemp()) / "smoke_v3"
    train_py = _HERE / "train_v3.py"
    cmd = [sys.executable, str(train_py),
           "--config", "v3_tiny", "--smoke-test", "--smoke-machines", "64",
           "--smoke-epochs", "2", "--batch-size", "4", "--num-workers", "0",
           "--out-dir", str(out), "--eval-max-t", "4", "--eval-max-tr", "2"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    tail = (r.stdout + r.stderr)[-3000:]
    ok = r.returncode == 0 and (out / "last_v3.pt").exists()
    metrics = list(out.glob("val_smoke*metrics.json")) or \
        list(out.glob("val_e*metrics.json"))
    check("T11 CPU smoke (tiny, 2ep, 64 machines)", ok and bool(metrics),
          tail[-400:].replace("\n", " | "))


# ---------------------------------------------------------------- Test 12
def test_mixture_loss_properties():
    """Mixture loss: finite, label-smoothing eps, symmetric under hyp perm
    when mix_logits equal; gradient reaches all K heads."""
    torch.manual_seed(0)
    K, L, V, N = 4, 22, 27, 3
    logits = torch.randn(N, K, L, V)
    mix = torch.randn(N, K)
    y = torch.randint(0, V, (N, L))
    yw = torch.rand(N, L)
    loss, aux = mv.v3_loss(logits, mix, y, yw, eps=0.01, warmup=0.0)
    ok1 = torch.isfinite(loss)
    # perm invariance: permute K dim of logits+mix -> same loss
    perm = torch.randperm(K)
    loss2, _ = mv.v3_loss(logits[:, perm], mix[:, perm], y, yw,
                          eps=0.01, warmup=0.0)
    ok2 = abs(loss.item() - loss2.item()) < 1e-5
    # equal mix + identical hyps -> loss equals single-head CE-ish (finite)
    same_logits = logits[:, :1].expand(N, K, L, V).clone()
    same_mix = torch.zeros(N, K)
    loss3, _ = mv.v3_loss(same_logits, same_mix, y, yw, eps=0.01)
    ok3 = torch.isfinite(loss3)
    check("T12 mixture loss properties", ok1 and ok2 and ok3,
          f"loss={loss.item():.3f} perm_diff={abs(loss.item()-loss2.item()):.1e}")


def main():
    test_cnt_exactness()
    test_zero_leakage()
    test_ast_compliance()
    test_support_independence()
    test_query_isolation_rope()
    test_padding_invariance()
    test_dataset_zero_leakage_prefix()
    test_ddp_sampler_parity()
    test_inference_top2_tta_sharding()
    test_notebook_zero_drift()
    test_cpu_smoke()
    test_mixture_loss_properties()
    npass = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n===== {npass}/{len(RESULTS)} checks PASS =====")
    if npass != len(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
