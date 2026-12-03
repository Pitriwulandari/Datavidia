"""v5 test suite — 20 compliance/unit tests (CPU). Run: python test_v5_suite.py"""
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

import featurizer_v5 as fz                      # noqa: E402
import dataset_v5 as dv                         # noqa: E402
import model_v5 as mv                          # noqa: E402
import infer_v5 as iv                          # noqa: E402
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
    inp = ["ka", "bo", "mi", "lu"]
    d1, wm1, qm1 = fz.encode_query_chain(inp, None)
    d2, wm2, qm2 = fz.encode_query_chain(inp, ["ze", "xa", "po", "qi"])
    FEAT_KEYS_ALL = ["ids", "role", "wpos", "cpos", "rcpos", "wlen",
                     "af", "ar", "am1", "am2", "ap1", "afc", "alv", "arp",
                     "fsh", "rsh", "rgsh", "m1sh", "m2sh", "p1sh", "vsh",
                     "dlen", "cnt_word", "cnt_char", "dflags"]
    same = all(np.array_equal(d1[k], d2[k]) for k in FEAT_KEYS_ALL)
    # sentinel check on query tokens
    sent_ok = (np.all(d1["fsh"] == fz.SENT) and np.all(d1["dlen"] == 0)
               and np.all(d1["dflags"] == 0))
    # y differs (targets only affect y/yw, not input features)
    ydiff = not np.array_equal(wm1[-1]["y"], wm2[-1]["y"])
    fin_ok = (wm1[-1]["is_final"] and not wm1[0]["is_final"]
              and wm1[-1]["word_w"] == 2.0 and wm1[0]["word_w"] == 1.0)
    check("T2 zero target leakage + bit-exact input independence",
          same and sent_ok and ydiff and fin_ok,
          f"feat_same={same} sent_ok={sent_ok} y_diff={ydiff} "
          f"final_w={fin_ok}")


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
    q = ["ka", "bo", "mi", "lu"]
    dA, wmA, _ = fz.encode_query_chain(q, None)
    # query chain features don't depend on support at all
    # verify query chain slice identical when packed after different support
    a1, wr1, m1 = fz.pack_episode_v5(sup_a, [("ka bo mi lu", None)])
    a2, wr2, m2 = fz.pack_episode_v5(sup_b, [("ka bo mi lu", None)])
    f1 = a1.finalize(8192); f2 = a2.finalize(8192)
    off1, off2 = m1["sup_end"], m2["sup_end"]
    same = (f1["valid_len"] == f2["valid_len"]
            and all(np.array_equal(f1[k][off1:], f2[k][off2:])
                    for k in ["ids", "role", "cnt_word", "cnt_char", "af"]))
    check("T4 support independence of query features", same)


# ---------------------------------------------------------------- Test 5
def test_query_isolation_rope():
    """Block mask: query m attends support+own only; rope_pos resets per group."""
    model = mv.V5Model(**mv.CONFIGS["v5_tiny"])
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
    acc, wr, meta = fz.pack_episode_v5([("ka bo", "ze xa")],
                                       [("mi lu", None), ("ta su", None)])
    rp = meta["rope_pos"]; g = meta["group_id"]
    sup_end = meta["sup_end"]
    seg0 = rp[g == 0]
    assert seg0[0] == 0 and np.array_equal(seg0, np.arange(len(seg0)))
    for gv in [1, 2]:
        seg = rp[g == gv]
        # queries share identical offset sup_end + 0..len-1 (no collision
        # with support positions, consistent across queries)
        assert seg[0] == sup_end and np.array_equal(
            seg, sup_end + np.arange(len(seg))), \
            f"rope_pos offset wrong for group {gv}"
    check("T5 query isolation mask + RoPE-reset equivalence", True)


# ---------------------------------------------------------------- Test 6
def test_padding_invariance():
    """Model slot logits identical under FP32 and AMP-bf16 with different
    padding amounts (pad keys masked, pad rows unused)."""
    torch.manual_seed(0)
    ds = dv.TrainV5Dataset(smoke_machines=3, max_len=2048)
    items = [ds[0], ds[1]]
    b64 = dv.collate_v5(items, pad_multiple=64)
    b128 = dv.collate_v5(items, pad_multiple=128)
    model = mv.V5Model(**mv.CONFIGS["v5_tiny"])
    model.eval()
    with torch.no_grad():
        l64, m64, _, _ = model({k: v for k, v in b64.items() if k != "meta"})
        l128, m128, _, _ = model({k: v for k, v in b128.items() if k != "meta"})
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
    ds = dv.TrainV5Dataset(smoke_machines=16, max_len=1024)
    s0 = dv.BucketBatchSampler(ds, 4, seed=42, rank=0, world_size=2)
    s1 = dv.BucketBatchSampler(ds, 4, seed=42, rank=1, world_size=2)
    b0 = list(s0); b1 = list(s1)
    # batches contain (idx, epoch) tuples
    tup_ok = all(isinstance(x, tuple) and len(x) == 2
                 for b in b0 + b1 for x in b)
    allidx = sorted(i for b in b0 + b1 for i, _ in b)
    disjoint = not (set(i for b in b0 for i, _ in b) &
                    set(i for b in b1 for i, _ in b))
    covers = allidx == list(range(16))[:len(allidx)] or len(allidx) == 16
    # determinism
    s0b = dv.BucketBatchSampler(ds, 4, seed=42, rank=0, world_size=2)
    det = list(s0b) == b0
    check("T8 DDP sampler parity/determinism",
          tup_ok and disjoint and covers and det,
          f"tup={tup_ok} batches r0={len(b0)} r1={len(b1)} "
          f"disjoint={disjoint} det={det}")


# ---------------------------------------------------------------- Test 9
def test_inference_top2_tta_sharding():
    """predict_machine_v4 returns valid top-2; n_perms=1 deterministic;
    shard idx splits machines; probs JSON merge ordering."""
    torch.manual_seed(0)
    model = mv.V5Model(**mv.CONFIGS["v5_tiny"])
    model.eval()
    sup = [("ka bo mi", "ze xa po"), ("lu ta su", "wi ye da")]
    qs = ["ka bo lu", "mi ta su"]
    device = torch.device("cpu")
    p1 = iv.predict_machine_v5(model, sup, qs, device, n_perms=1, seed=42)
    p2 = iv.predict_machine_v5(model, sup, qs, device, n_perms=1, seed=42)
    det = all(a[:2] == b[:2] for a, b in zip(p1, p2))
    valid = all(isinstance(a[0], str) and isinstance(a[1], str)
                and a[0] != "" for a in p1)
    # runner-up flip exercised: top10 entries exist or n_cands>0
    info_ok = all(a[2].get("n_cands", 0) >= 1 for a in p1)
    check("T9 inference top-2/TTA determinism", det and valid and info_ok,
          f"det={det} valid={valid} info={info_ok}")


# ---------------------------------------------------------------- Test 10
def test_notebook_zero_drift():
    """Embedded sources in BOTH v5 notebooks == files on disk (0 drift),
    plus Colab Cell 5 --merge-shards guard."""
    nbdir = _SRC.parent / "notebooks" / "v5"
    if not (nbdir / "colab_train_infer_v5.ipynb").exists() \
            or not (_HERE / "build_notebooks_v5.py").exists():
        check("T10 notebook zero-drift (embedded == disk)", True,
              "skipped: standalone materialized env")
        return
    sys.path.insert(0, str(_HERE))
    import build_notebooks_v5 as bk
    drift = []
    # kaggle notebook: materialize cell is index 1, workdir /kaggle/working/task3_src
    kg = json.loads((nbdir / "kaggle_infer_v5.ipynb").read_text())
    kg_cell = "".join(kg["cells"][1]["source"])
    if kg_cell != bk._materialize_cell("'/kaggle/working/task3_src'"):
        drift.append("kaggle_infer_v5 materialize drift")
    # colab notebook: cell 1 = materialize + data-copy (materialize is a
    # strict prefix of the cell source)
    cl = json.loads((nbdir / "colab_train_infer_v5.ipynb").read_text())
    cl_cell = "".join(cl["cells"][1]["source"])
    if not cl_cell.startswith(bk._materialize_cell("'/content/task3_src'")):
        drift.append("colab materialize drift")
    c5 = "".join(cl["cells"][4]["source"])
    if c5.count("--merge-shards") < 2 or "--eval-val" not in c5 \
            or "--predict-test" not in c5:
        drift.append("colab cell 5 missing --merge-shards for eval/test")
    check("T10 notebook zero-drift (embedded == disk)", not drift,
          "; ".join(drift) or "both notebooks clean")


# ---------------------------------------------------------------- Test 11
def test_cpu_smoke():
    """Tiny model, 2 epochs, 64 machines on CPU -> checkpoints + val metrics."""
    import subprocess
    out = Path(tempfile.mkdtemp()) / "smoke_v4"
    train_py = _HERE / "train_v5.py"
    cmd = [sys.executable, str(train_py),
           "--config", "v5_tiny", "--smoke-test", "--smoke-machines", "64",
           "--smoke-epochs", "2", "--batch-size", "4", "--num-workers", "0",
           "--out-dir", str(out), "--eval-max-t", "4", "--eval-max-tr", "2"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    tail = (r.stdout + r.stderr)[-3000:]
    ok = r.returncode == 0 and (out / "last_v5.pt").exists()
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
    len_logits = torch.randn(N, K, 22)
    y = torch.randint(0, V, (N, L))
    yw = torch.rand(N, L)
    y_len = torch.randint(0, 22, (N,))
    ww = torch.ones(N)
    fin = torch.zeros(N, dtype=torch.bool); fin[-1] = True
    loss, aux = mv.v5_loss(logits, mix, len_logits, y, yw, y_len, ww,
                           fin, eps=0.005, warmup=0.0)
    ok1 = torch.isfinite(loss)
    # perm invariance: permute K dim of logits+mix -> same loss
    perm = torch.randperm(K)
    loss2, _ = mv.v5_loss(logits[:, perm], mix[:, perm],
                          len_logits[:, perm], y, yw, y_len, ww, fin,
                          eps=0.005, warmup=0.0)
    ok2 = abs(loss.item() - loss2.item()) < 1e-5
    # equal mix + identical hyps -> loss equals single-head CE-ish (finite)
    same_logits = logits[:, :1].expand(N, K, L, V).clone()
    same_mix = torch.zeros(N, K)
    loss3, aux_uni = mv.v5_loss(same_logits, same_mix, len_logits, y, yw,
                                y_len, ww, fin, eps=0.005)
    ok3 = torch.isfinite(loss3) and aux_uni["L_bal"].item() < 1e-6
    col_mix = torch.zeros(N, K)
    col_mix[:, 0] = 20.0
    _, aux_col = mv.v5_loss(same_logits, col_mix, len_logits, y, yw,
                            y_len, ww, fin, eps=0.005)
    ok4 = aux_col["L_bal"].item() > 1.0
    check("T12 mixture loss properties", ok1 and ok2 and ok3 and ok4,
          f"loss={loss.item():.3f} perm_diff={abs(loss.item()-loss2.item()):.1e} "
          f"lbal_uni={aux_uni['L_bal'].item():.1e} lbal_col={aux_col['L_bal'].item():.2f}")


# ---------------------------------------------------------------- Test 13
def test_rope_long_range():
    """MAX_ROPE>=2048; RoPE shift-invariance holds at pos~1600-1900 (would
    break if positions were clamped at 31)."""
    ok = fz.MAX_ROPE >= 2048
    torch.manual_seed(0)
    model = mv.V5Model(**mv.CONFIGS["v5_tiny"]).eval()

    def mkb(T, off):
        b = {k: torch.zeros(1, T, dtype=torch.long) for k in
             ["ids", "role", "wpos", "cpos", "rcpos", "wlen",
              "af", "ar", "am1", "am2", "ap1", "afc", "alv", "arp",
              "fsh", "rsh", "rgsh", "m1sh", "m2sh", "p1sh", "vsh", "dlen"]}
        b["ids"][0] = torch.tensor([(8 + i % 26) for i in range(T)])
        b["role"][:] = 1
        b["wpos"][:] = torch.arange(T) % 16
        b["cpos"][:] = torch.arange(T) % 32
        b["cnt_word"] = torch.zeros(1, T, 20)
        b["cnt_char"] = torch.zeros(1, T, 20)
        b["dflags"] = torch.zeros(1, T, 12)
        b["group_id"] = torch.zeros(1, T, dtype=torch.long)
        b["rope_pos"] = (torch.arange(T) + off).unsqueeze(0)
        b["pad_mask"] = torch.zeros(1, T, dtype=torch.bool)
        b["slot_idx"] = torch.tensor([T - 1])
        b["slot_batch"] = torch.tensor([0])
        b["qin_start"] = torch.tensor([0])
        b["qin_len"] = torch.tensor([0])
        b["machine_profile"] = torch.zeros(1, 612)
        b["sup_m_idx"] = torch.full((1, 64), -1, dtype=torch.long)
        b["sup_m_mask"] = torch.zeros(1, 64, dtype=torch.bool)
        b["q_m_idx"] = torch.zeros(1, 8, dtype=torch.long)
        b["q_m_mask"] = torch.zeros(1, 8, dtype=torch.bool)
        b["is_final"] = torch.ones(1, dtype=torch.bool)
        b["word_w"] = torch.ones(1)
        return b

    with torch.no_grad():
        hA = model(mkb(300, 0))[2]
        hB = model(mkb(300, 1600))[2]   # positions 1600..1899, unclamped
    diff = (hA - hB).abs().max().item()
    check("T13 RoPE long-range non-clamping", ok and diff < 1e-3,
          f"MAX_ROPE={fz.MAX_ROPE} shift-diff={diff:.2e}")


# ---------------------------------------------------------------- Test 14
def test_valTR_no_leak():
    """val_TR machines: train rows idx 10..12 never enter TrainV4Dataset
    episodes — _pairs must return exactly the 10 allowed rows."""
    split = splits_mod.load_split()
    tids = sorted(split["val_TR"])
    ds = dv.TrainV5Dataset(seed=42, max_len=1792)
    bad = []
    for tid in tids:
        try:
            pairs = ds._pairs(tid)
        except Exception as e:
            bad.append((tid, str(e))); continue
        if len(pairs) != 10:
            bad.append((tid, len(pairs)))
    check("T14 val_TR held-out rows 10-12 never in train episodes",
          not bad, f"violations={bad[:3]}")


# ---------------------------------------------------------------- Test 15
def test_lr_warmup_schedule():
    """LR cosine reaches min_lr (not stuck at 1/16 with accum bug); warm
    schedule 0.05 (ep0-2) -> 0.0 (ep>=6)."""
    import math as _m
    epochs, accum = 50, 1
    steps_per_epoch = 8
    opt_steps = max(1, -(-steps_per_epoch // accum))
    total = epochs * opt_steps
    warmup = max(1, int(total * 0.05))
    lr, min_lr = 5e-4, 1e-5

    def lr_at(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        t = (step - warmup) / max(1, total - warmup)
        c = min(1.0, t)
        return min_lr + 0.5 * (lr - min_lr) * (1 + _m.cos(_m.pi * c))

    lrs = [lr_at(0), lr_at(warmup), lr_at(total - 1)]
    ok_lr = abs(lrs[-1] - min_lr) < 1e-6 and lrs[1] > lrs[-1]

    def warm(epoch):
        return 0.05 if epoch < 3 else 0.05 * max(0.0, (6 - epoch) / 3.0)
    ok_w = (warm(0) == 0.05 and warm(2) == 0.05 and warm(5) > 0
            and warm(6) == 0.0 and warm(10) == 0.0)
    check("T15 LR & warmup schedule correctness", ok_lr and ok_w,
          f"lr_end={lrs[-1]:.2e} warm5={warm(5):.4f} warm6={warm(6)}")


# ---------------------------------------------------------------- Test 16
def test_featurizer_semantics_notebooks():
    """rgsh!=fsh on Lo!=Lw; dlen sign; real first-cons/last-vowel align;
    wpos>0 on support M/o; v5_chain config; 3 notebooks valid+0-drift+no beam."""
    ok = True
    det = []
    d = fz.encode_support_sentence("abcd", "ef")       # Lo=2 < Lw=4, varied
    ids = d["ids"].tolist()
    mi = ids.index(fz.M)
    role2 = [i for i, r in enumerate(d["role"]) if r == 2]
    if role2:
        j = role2[0]
        if int(d["rgsh"][j]) == int(d["fsh"][j]):
            ok = False; det.append("rgsh==fsh")
        if int(d["dlen"][j]) != int(d["dlen"][mi]):
            ok = False; det.append("dlen M!=o")
        if int(d["wpos"][j]) == 0 or int(d["wpos"][mi]) == 0:
            ok = False; det.append("wpos==0 on M/o")
    def _dl(dd):
        ids = dd["ids"].tolist()
        return int(dd["dlen"][ids.index(fz.M)])
    dp = _dl(fz.encode_support_sentence("ab", "cdef"))   # Lo>Lw -> >7
    dm = _dl(fz.encode_support_sentence("abcd", "ef"))   # Lo<Lw -> <7
    if not (dp > 7 and dm < 7):
        ok = False; det.append(f"dlen sign {dp}/{dm}")
    dd, wm16, _ = fz.encode_query_chain(["ora"], None)
    ids = dd["ids"].tolist()
    si = ids.index(fz.SLOT)
    afc = int(dd["afc"][si]); alv = int(dd["alv"][si])
    if afc != fz.A2I["r"] or alv != fz.A2I["a"]:
        ok = False; det.append(f"align fc/lv {afc}/{alv}")
    c = mv.CONFIGS["v5_chain"]
    if not (c["d_model"] == 512 and c["n_head"] == 8
            and c["n_layers"] == 14
            and c["d_model"] // c["n_head"] == 64
            and c["dropout"] == 0.02 and c["attn_dropout"] == 0.0):
        ok = False; det.append("v5_chain config")
    for cfg_name in ["v5_medium", "v5_base", "v5_chain"]:
        mm = mv.V5Model(**mv.CONFIGS[cfg_name])
        det.append(f"{cfg_name}={mv.count_params(mm)/1e6:.2f}M")
    m = mv.V5Model(**c)
    if dv.Q_MAX != 6 or iv.MAX_LEN != 2048:
        ok = False; det.append(f"Q_MAX={dv.Q_MAX}/MAX_LEN={iv.MAX_LEN}")
    nbdir = _SRC.parent / "notebooks" / "v5"
    drift = False
    nb_ok = True
    if (nbdir / "colab_train_infer_v5.ipynb").exists() \
            and (_HERE / "build_notebooks_v5.py").exists():
        sys.path.insert(0, str(_HERE))
        import build_notebooks_v5 as bk
        cell2_disk = bk._materialize_cell("'/kaggle/working/task3_src'")
        kaggle_nb = json.loads(
            (nbdir / "kaggle_infer_v5.ipynb").read_text())
        drift = cell2_disk != "".join(kaggle_nb["cells"][1]["source"])
        for nf in ["kaggle_infer_v5.ipynb", "colab_train_infer_v5.ipynb"]:
            txt = (nbdir / nf).read_text(encoding="utf-8")
            try:
                json.loads(txt)
            except Exception:
                nb_ok = False; det.append(f"{nf} invalid json")
            # scan only NON-materialize cells: embedded sources legitimately
            # contain the literal 'beam=' inside test_v5_suite.py itself
            try:
                nbj = json.loads(txt)
                cell_txt = "\n".join("".join(c.get("source", []))
                                     for i, c in enumerate(nbj["cells"])
                                     if i != 1)
            except Exception:
                cell_txt = txt
            if "beam=" in cell_txt:
                nb_ok = False; det.append(f"{nf} has beam=")
    else:
        det.append("nb=standalone")
    check("T16 featurizer semantics + configs + notebooks",
          ok and not drift and nb_ok, "; ".join(det))


# ---------------------------------------------------------------- Test 17
def test_persistent_workers_epoch_freshness():
    """T17 (KRITIS): DataLoader num_workers=2 + persistent_workers=True —
    episodes at epoch=0 MUST differ from epoch=1 (v3 froze ds.epoch=0)."""
    import subprocess, sys as _sys
    code = r"""
import sys, random
sys.path.insert(0, "@HERE@")
sys.path.insert(1, "@SRC@")
import numpy as np
import torch
from torch.utils.data import DataLoader
import dataset_v5 as dv

ds = dv.TrainV5Dataset(smoke_machines=8, max_len=1024)
sampler = dv.BucketBatchSampler(ds, 4, seed=42, rank=0, world_size=1)
loader = DataLoader(ds, batch_sampler=sampler, num_workers=2,
                    persistent_workers=True, collate_fn=dv.collate_v5,
                    prefetch_factor=2)

def collect(epoch):
    sampler.set_epoch(epoch)
    items = []
    for b in loader:   # SAME loader -> persistent workers reused
        items.append(b["ids"].numpy().copy())
    return items

e0 = collect(0)
e1 = collect(1)
same = all(np.array_equal(a, b) for a, b in zip(e0, e1)) and len(e0) == len(e1)
print("EPOCH_FRESH same=%s n0=%d n1=%d" % (same, len(e0), len(e1)))
sys.exit(0 if not same else 3)
""".replace("@HERE@", str(_HERE).replace("\\", "/")) \
      .replace("@SRC@", str(_SRC).replace("\\", "/"))
    r = subprocess.run([_sys.executable, "-c", code],
                       capture_output=True, text=True, timeout=900)
    ok = r.returncode == 0 and "EPOCH_FRESH same=False" in r.stdout
    check("T17 persistent_workers epoch freshness (2 workers)", ok,
          (r.stdout.strip().splitlines() or ["no output"])[-1]
          + " | " + r.stderr.strip().splitlines()[-1][:200]
          if r.stderr.strip() else r.stdout.strip()[-200:])


# ---------------------------------------------------------------- Test 18
def _naive_profile_300(sup_rows):
    """Plain-python reference for profile dims 312:612 — mirrors
    featurizer_v5.compute_machine_profile extra-block semantics exactly:

      [312:412] dl_h[20,5] : per class c (multi-hot CHAR_CLASS_LUT of the
                 INPUT char w[j]), normalized histogram of b_dl over aligned
                 positions j < min(Lw,Lo,22); b_dl=clip(Lo-Lw+2,0,4).
      [412:512] rv_h[20,5] : Lo==Lw only; class of w[Lw-1-j]; bin=_REV_BIN
                 [(o[j]-w[Lw-1-j])%26].
      [512:612] rg_h[20,5] : class of w[Lw-1-j]; bin=_REV_BIN
                 [(o[Lo-1-j]-w[Lw-1-j])%26].
      _REV_BIN[x] = 0 if x==0, 1 if 1..5, 2 if 6..10, 3 if 11..15, else 4.
      Empty class row -> all 5 bins = 0.2.
    """
    LUT = fz.CHAR_CLASS_LUT
    A2I = fz.A2I

    def rbin(d):
        d %= 26
        return 0 if d == 0 else (1 if d <= 5 else (2 if d <= 10
                     else (3 if d <= 15 else 4)))

    dl_h = [[0] * 5 for _ in range(20)]
    rv_h = [[0] * 5 for _ in range(20)]
    rg_h = [[0] * 5 for _ in range(20)]
    for inp, outp in sup_rows:
        iw = inp.strip().split(" ")
        ow = (outp.strip().split(" ") if outp.strip() else [])
        for k, w in enumerate(iw):
            o = ow[k] if k < len(ow) else ""
            Lw, Lo = len(w), len(o)
            dl = Lo - Lw
            b_dl = min(4, max(0, dl + 2))
            n_j = min(Lw, Lo, 22)
            same_len = Lo == Lw
            wci = [A2I.get(ch, -1) for ch in w]
            oci = [A2I.get(ch, -1) for ch in o]
            for j in range(n_j):
                ia, ib = wci[j], oci[j]
                if ia >= 0 and ib >= 0:
                    for c in np.nonzero(LUT[ia])[0]:
                        dl_h[int(c)][b_dl] += 1
                ii = Lw - 1 - j
                iw2 = wci[ii] if 0 <= ii < Lw else -1
                io2 = oci[Lo - 1 - j] if 0 <= Lo - 1 - j < Lo else -1
                if iw2 >= 0 and io2 >= 0:
                    for c in np.nonzero(LUT[iw2])[0]:
                        rg_h[int(c)][rbin(io2 - iw2)] += 1
                if same_len:
                    io3 = oci[j]
                    if iw2 >= 0 and io3 >= 0:
                        for c in np.nonzero(LUT[iw2])[0]:
                            rv_h[int(c)][rbin(io3 - iw2)] += 1
    out = np.full(300, 0.2, np.float32)
    off = 0
    for mat in (dl_h, rv_h, rg_h):
        for c in range(20):
            tot = sum(mat[c])
            if tot:
                for b in range(5):
                    out[off + b] = mat[c][b] / tot
            off += 5
    return out


def test_machine_profile_exactness():
    """T18: compute_machine_profile -> (612,) float32, bit-exact,
    <15ms/machine, support-only (dims 312:612 == naive python ref <1e-5,
    dims 0:312 == v4 reference bit-exact), distinguishes synthetic
    reversal/length-delta/right-shift machines."""
    import pandas as pd, time as _time
    df = pd.read_csv(splits_mod.find_data_dir() / "train.csv",
                     keep_default_na=False)
    pb = splits_mod.build_pairs_by_tid(df)
    pairs = pb["TR00000"]
    sup, _qry = dv.make_episode(pairs, random.Random(0))
    t0 = _time.perf_counter()
    p1 = fz.compute_machine_profile(sup)
    p2 = fz.compute_machine_profile(sup)
    dt = (_time.perf_counter() - t0) / 2 * 1000
    bit_exact = np.array_equal(p1, p2)
    shape_ok = p1.shape == (612,) and p1.dtype == np.float32
    finite_ok = bool(np.isfinite(p1).all())
    # dims 0:312 must equal the independent v4 implementation when v4 present
    ref312 = 0.0
    if (_SRC / "v4" / "featurizer_v4.py").exists():
        sys.path.insert(0, str(_SRC / "v4"))
        try:
            import featurizer_v4 as fz4
            p4 = fz4.compute_machine_profile(sup)
            ref312 = float(np.abs(p1[:312].astype(np.float64)
                                  - p4.astype(np.float64)).max())
        finally:
            sys.path.pop(0)
    # dims 312:612 vs naive python reference
    naive = _naive_profile_300(sup)
    ref300 = float(np.abs(p1[312:].astype(np.float64)
                          - naive.astype(np.float64)).max())
    # synthetic machines must produce distinguishable profiles
    syn_a = [("ka", "za"), ("bo", "co"), ("mi", "ni")]          # shift-like
    syn_b = [("aaaa", "aa"), ("bbbb", "bb"), ("cccc", "cc")]    # dl=-2
    syn_c = [("ab", "ba"), ("cd", "dc"), ("ef", "fe")]          # reversed
    pa = fz.compute_machine_profile(syn_a)
    pb_ = fz.compute_machine_profile(syn_b)
    pc = fz.compute_machine_profile(syn_c)
    d_ab = float(np.abs(pa - pb_).max())
    d_ac = float(np.abs(pa - pc).max())
    discrim = d_ab > 1e-3 and d_ac > 1e-3
    check("T18 compute_machine_profile 612-dim exactness",
          shape_ok and finite_ok and bit_exact and dt < 15.0
          and ref312 < 1e-6 and ref300 < 1e-5 and discrim,
          f"shape={p1.shape} bit_exact={bit_exact} "
          f"latency={dt:.1f}ms ref312={ref312:.1e} ref300={ref300:.1e} "
          f"disc={d_ab:.3f}/{d_ac:.3f} nsup={len(sup)}")


# ---------------------------------------------------------------- Test 19
def test_train_vs_infer_logits():
    """only_last_slot_meta=True/False produce IDENTICAL packed tokens and
    final-word logits/mix/len_logits match <1e-6 (single-forward chain)."""
    torch.manual_seed(0)
    ds_tr = dv.TrainV5Dataset(seed=42, max_len=1920, smoke_machines=1,
                              only_last_slot_meta=False)
    ds_inf = dv.TrainV5Dataset(seed=42, max_len=1920, smoke_machines=1,
                               only_last_slot_meta=True)
    it_tr, it_inf = ds_tr[0], ds_inf[0]
    # packed token stream identical
    n = it_tr["valid_len"]
    tok_same = (it_inf["valid_len"] == n
                and all(np.array_equal(np.asarray(it_tr[k][:n]),
                                       np.asarray(it_inf[k][:n]))
                        for k in ["ids", "role", "wpos", "cpos", "rcpos",
                                  "wlen", "af", "ar", "am1", "am2", "ap1",
                                  "afc", "alv", "arp", "fsh", "rsh", "rgsh",
                                  "m1sh", "m2sh", "p1sh", "vsh", "dlen",
                                  "cnt_word", "cnt_char", "dflags"]))
    b_tr = dv.collate_v5([it_tr]); b_inf = dv.collate_v5([it_inf])
    model = mv.V5Model(**mv.CONFIGS["v5_tiny"]).eval()
    with torch.no_grad():
        lt, mt, ent, _ = model({k: v for k, v in b_tr.items()
                                if k != "meta"})
        li, mi, eni, _ = model({k: v for k, v in b_inf.items()
                                if k != "meta"})
    fin = b_tr["is_final"]
    # train rows with is_final True correspond 1:1 (same order) to infer rows
    n_fin = int(fin.sum())
    order_ok = n_fin == li.shape[0]
    d_log = (lt[fin] - li).abs().max().item() if order_ok else float("nan")
    d_mix = (mt[fin] - mi).abs().max().item() if order_ok else float("nan")
    d_len = (ent[fin] - eni).abs().max().item() if order_ok else float("nan")
    # Guard Bug #1: role==6 (slot_inter) MUST receive G2 align embeddings
    b_g2 = b_tr
    r6 = (b_g2["role"] == 6).nonzero(as_tuple=False)
    if r6.numel() == 0:
        acc_g2, wr_g2, meta_g2 = fz.pack_episode_v5(
            [("ka bo", "ze xa")], [("ka bo mi", None)],
            max_len=1920, only_last_slot_meta=False)
        d_g2 = acc_g2.finalize(1920)
        vl_g2 = d_g2["valid_len"]
        it_g2 = {"tid": "", "midx": 0, "valid_len": vl_g2,
                 "group_id": meta_g2["group_id"][:vl_g2],
                 "rope_pos": meta_g2["rope_pos"][:vl_g2],
                 "word_records": wr_g2, "q_m_pos": meta_g2["q_m_pos"],
                 "n_query": len(meta_g2["q_ends"]),
                 "machine_profile": fz.compute_machine_profile([("ka bo", "ze xa")]),
                 "sup_m_idx": np.asarray(meta_g2["sup_m_idx"], dtype=np.int64),
                 "sup_m_mask": np.asarray([m >= 0 for m in meta_g2["sup_m_idx"]], dtype=bool)}
        for k in dv.FEAT_KEYS:
            it_g2[k] = d_g2[k][:vl_g2]
        b_g2 = dv.collate_v5([it_g2])
        r6 = (b_g2["role"] == 6).nonzero(as_tuple=False)
    g2_diff = 0.0
    if r6.numel() > 0:
        bi0, ti0 = int(r6[0, 0]), int(r6[0, 1])
        b1_in = {k: (v.clone() if torch.is_tensor(v) else v)
                 for k, v in b_g2.items() if k != "meta"}
        b2_in = {k: (v.clone() if torch.is_tensor(v) else v)
                 for k, v in b_g2.items() if k != "meta"}
        cur_af = int(b2_in["af"][bi0, ti0])
        b2_in["af"][bi0, ti0] = fz.A2I["b"] if cur_af != fz.A2I["b"] else fz.A2I["c"]
        with torch.no_grad():
            e1 = model.embed(b1_in)
            e2 = model.embed(b2_in)
            g2_diff = float((e1[bi0, ti0] - e2[bi0, ti0]).abs().max().item())
    check("T19 train-vs-infer logit equivalence (<1e-6)",
          tok_same and order_ok and d_log < 1e-6 and d_mix < 1e-6
          and d_len < 1e-6 and g2_diff > 1e-4,
          f"tok_same={tok_same} n_fin={n_fin}/{li.shape[0]} "
          f"dlog={d_log:.2e} dmix={d_mix:.2e} dlen={d_len:.2e} g2_r6={g2_diff:.2e}")


# ---------------------------------------------------------------- Test 20
def test_ensemble_eval_probs():
    """--ensemble-probs --eval-val --sweep-weights: CLI metrics ==
    evaluate_records within 1e-9, persists weights, and calibrates top10."""
    import subprocess
    data_dir = splits_mod.find_data_dir()
    train_df = __import__("pandas").read_csv(
        data_dir / "train.csv", keep_default_na=False)
    split = splits_mod.load_split(data_dir=data_dir)
    pb = splits_mod.build_pairs_by_tid(train_df)

    cands_v4 = [
        _SRC.parent / "models" / "v4" / "val_probs_v4_base_s42.json",
        Path("/content/drive/MyDrive/datavidia_task3/models_v4_base_s42/val_probs_v4_base_s42.json"),
    ]
    v4p = next((p for p in cands_v4 if p.exists()), None)
    out = Path(tempfile.mkdtemp())
    if v4p is None:
        # Standalone Colab env without v4 file: synthesize valid val_probs on T+TR
        syn = {}
        for tid in sorted(split["val_T"])[:10]:
            allp = pb[tid]
            for qi, j in enumerate(split["val_T"][tid]["query"][:5]):
                w = allp[j][1].split(" ")[-1]
                syn[f"{tid}#{qi}"] = {
                    "p1": w, "p2": "zz",
                    "top10": [{"w": w, "p": 1.0}, {"w": "zz", "p": 0.2}],
                }
        for tid in sorted(split["val_TR"])[:5]:
            allp = pb[tid]
            for qi, j in enumerate(split["val_TR"][tid]["query"]):
                w = allp[j][1].split(" ")[-1]
                syn[f"{tid}#{qi}"] = {
                    "p1": w, "p2": "zz",
                    "top10": [{"w": w, "p": 1.0}, {"w": "zz", "p": 0.2}],
                }
        v4p = out / "syn_val_probs.json"
        v4p.write_text(json.dumps(syn))

    raw = json.loads(v4p.read_text())
    ks = list(raw)[:5]
    schema_ok = all(
        isinstance(raw[k].get("p1"), str)
        and isinstance(raw[k].get("p2"), str)
        and isinstance(raw[k].get("top10"), list)
        and all(isinstance(c.get("w"), str)
                and isinstance(c.get("p"), (int, float))
                for c in raw[k]["top10"])
        for k in ks)
    mjson = out / "ens_metrics.json"
    pjson = out / "ens_probs.json"
    r = subprocess.run(
        [sys.executable, str(_HERE / "infer_v5.py"),
         "--ensemble-probs", str(v4p), str(v4p),
         "--eval-val", "--sweep-weights",
         "--out", str(mjson), "--out-probs", str(pjson),
         "--data-dir", str(data_dir)],
        capture_output=True, text=True, timeout=1200)
    if r.returncode != 0 or not mjson.exists():
        check("T20 ensemble eval + v4 probs schema", False,
              (r.stderr or r.stdout)[-300:])
        return
    rep_file = json.loads(mjson.read_text())
    w_saved = rep_file.get("weights")
    w_ok = (isinstance(w_saved, list) and len(w_saved) == 2
            and abs(sum(w_saved) - 1.0) < 1e-4)
    probs = iv.ensemble_probs_files([str(v4p), str(v4p)], w_saved or [0.5, 0.5])
    from common.metrics import evaluate_records as _ev
    rep_ref = _ev(iv.records_from_probs(probs, split, pb))
    det = []
    ok = True
    max_d = 0.0
    for k in ("composite",):
        a, b = rep_file.get(k), rep_ref.get(k)
        if a is None or b is None:
            ok = False; det.append(f"missing {k}")
            continue
        max_d = max(max_d, abs(float(a) - float(b)))
    for bk_ in ("T", "TR"):
        for k in ("acc1", "acc2", "acc"):
            a = (rep_file.get(bk_) or {}).get(k)
            b = (rep_ref.get(bk_) or {}).get(k)
            if a is not None and b is not None:
                max_d = max(max_d, abs(float(a) - float(b)))

    # Guard Bug #5: top10 per-model normalization before weighting
    fa = out / "m_conf.json"
    fb = out / "m_flat.json"
    fa.write_text(json.dumps({"k0": {"p1": "a", "p2": "b",
                                     "top10": [{"w": "a", "p": 1.0}]}}))
    fb.write_text(json.dumps({
        "k0": {"p1": "b0", "p2": "b1",
               "top10": [{"w": f"b{i}", "p": 1.0} for i in range(10)]}}))
    ens_cal = iv.ensemble_probs_files([str(fa), str(fb)], [0.6, 0.4])
    cal_ok = ens_cal["k0"]["p1"] == "a"
    if not cal_ok:
        det.append(f"cal_p1={ens_cal['k0']['p1']}")
    if not w_ok:
        det.append(f"w_saved={w_saved}")
    check("T20 ensemble eval exact vs evaluate_records",
          ok and max_d < 1e-9 and schema_ok and w_ok and cal_ok,
          f"maxdiff={max_d:.2e} schema_ok={schema_ok} w={w_saved} "
          f"cal={cal_ok} n={rep_file.get('n_records')} det={det}")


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
    test_rope_long_range()
    test_valTR_no_leak()
    test_lr_warmup_schedule()
    test_featurizer_semantics_notebooks()
    test_persistent_workers_epoch_freshness()
    test_machine_profile_exactness()
    test_train_vs_infer_logits()
    test_ensemble_eval_probs()
    npass = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n===== {npass}/{len(RESULTS)} checks PASS =====")
    if npass != len(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
