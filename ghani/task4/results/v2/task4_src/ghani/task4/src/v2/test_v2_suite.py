"""Task-4 v2 verification suite (CPU-only, <60s target).

T1  corrupt_val_v2: all 6 buckets produce valid non-overlapping pan,
    cats in {1..4}, <=1 Stuff, B4 -> 1024x1024, deterministic seeds.
T2  fast_pq_work parity vs pq_score(strict=True) diff < 1e-12 +
    oof_sweep_fast on 122 synthetic items < 5.0s.
T3  extract_candidates_fast (tiny model) + detect_mosaic_splits on a
    synthetic jittered 2x2 (420,560) + fuse_candidates_v2 coverage-map
    zero-overlap & <=1 Stuff.
T4  AST banned-word audit over src/common + src/v1 + src/v2.
T5  kaggle_diag_v1_to_v11.ipynb 0-drift + followlinks + standalone.
"""
from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("KERAS_HOME", tempfile.gettempdir())

import numpy as np

HERE = Path(__file__).resolve().parent          # src/v2
SRC = HERE.parent                                # src
TASK4 = SRC.parent                               # ghani/task4
REPO = TASK4.parents[1]                          # datavidia root
for _p in [SRC, SRC / "common", SRC / "v1", HERE]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

RESULTS = []


def check(name, fn):
    t0 = time.time()
    try:
        fn()
        RESULTS.append((name, True, f"{time.time()-t0:.1f}s"))
        print(f"[PASS] {name} ({time.time()-t0:.1f}s)")
    except Exception as e:                                        # noqa: BLE001
        RESULTS.append((name, False, repr(e)))
        print(f"[FAIL] {name}: {e!r}")


def _pick_val_ids(n=5):
    """5 deterministic val-fold image ids (fold0+fold1 mix)."""
    from common.splits import load_or_create_splits, train_val_ids
    folds = load_or_create_splits(seed=42)
    ids = []
    for f in (0, 1):
        _, va = train_val_ids(folds, f)
        ids.extend(va[:3])
        if len(ids) >= n:
            break
    return ids[:n]


_TEMP_CACHE_DIR = None


def _get_test_cache():
    """Full cache if present else tiny temp cache (Kaggle Cell-3 safe)."""
    global _TEMP_CACHE_DIR
    from v1.cache_v1 import build_cache, list_cached_ids
    from common.splits import find_data_dir
    for cand in (TASK4 / "cache" / "v1_1280",
                 Path("/kaggle/working/cache_v1_1280")):
        if cand.exists() and len(list_cached_ids(cand)) >= 5:
            return cand, len(list_cached_ids(cand)) >= 300
    if _TEMP_CACHE_DIR is None:
        picks = set(_pick_val_ids(5))
        d = Path(tempfile.mkdtemp(prefix="t4v2_testcache_"))
        build_cache(find_data_dir(), str(d), max_side=1280,
                    workers=4, only_ids=picks)
        _TEMP_CACHE_DIR = d
        atexit.register(lambda p=d: shutil.rmtree(p, ignore_errors=True))
    return _TEMP_CACHE_DIR, False


def _validate_pan(pan, cats, ohw, im_shape):
    assert pan.shape[:2] == im_shape[:2], (pan.shape, im_shape)
    h0, w0 = int(ohw[0]), int(ohw[1])
    assert h0 >= im_shape[0] and w0 >= im_shape[1], (ohw, im_shape)
    ar0 = h0 / max(1, w0)
    ar1 = im_shape[0] / max(1, im_shape[1])
    assert abs(ar0 - ar1) < 0.02, (ohw, im_shape, ar0, ar1)
    N = int(pan.max()) if pan.size else 0
    ids = set(np.unique(pan[pan > 0]).tolist())
    assert ids <= set(range(1, N + 1)), f"non-contiguous ids {sorted(ids)[:5]}..{N}"
    assert len(cats) >= N, (len(cats), N)
    used = cats[:N]
    assert set(np.unique(used)).issubset({1, 2, 3, 4}), np.unique(used)
    assert int((used == 1).sum()) <= 1, f"stuff segs={int((used==1).sum())}"
    # strict non-overlap is guaranteed by construction (single label map)


# ------------------------------------------------------------------- T1
def t1_corrupt_buckets():
    from v1.cache_v1 import load_cached
    from v2 import corrupt_val_v2 as cv
    cache, _full = _get_test_cache()
    ids = _pick_val_ids(5)
    ids = [i for i in ids if (cache / f"{i}.npz").exists()][:5]
    assert len(ids) >= 3, "need >=3 cached val ids"
    items = []
    for iid in ids:
        it = load_cached(iid, cache)
        it["iid"] = iid
        items.append(it)
    for b in cv.BUCKET_NAMES:
        for it in items:
            iid = it["iid"]
            im, pm, ct, ohw = cv.corrupt_item(it, b, iid=iid,
                                              val_pool=items[1:])
            _validate_pan(pm, ct, ohw, im.shape)
            if b == "B4_mosaic_cutmix":
                assert im.shape[:2] == (1024, 1024), im.shape
                assert ohw == (1024, 1024), ohw
            elif b in ("B0_clean", "B1_noise", "B2_blur", "B3_dark_color"):
                exp = (int(it["orig_hw"][0]), int(it["orig_hw"][1]))
                assert ohw == exp, (b, ohw, exp)

    # Regression #7: _stuff_merge_pass preserves BOTH Stuff IDs (none zeroed)
    span = np.zeros((20, 20), np.int32)
    span[0:5, 0:5] = 1
    span[5:10, 5:10] = 2
    span[10:15, 10:15] = 3
    mp, mc = cv._stuff_merge_pass(span, np.array([1, 2, 1], np.int32))
    stuff_out_ids = np.flatnonzero(mc == 1) + 1
    assert stuff_out_ids.size == 1, mc
    assert int((mp == stuff_out_ids[0]).sum()) == 50, "stuff pixels erased"
    # Even when sid=1 has 0 pixels while sid=3 (cat=1) is present
    span2 = span.copy()
    span2[span2 == 1] = 0
    mp2, mc2 = cv._stuff_merge_pass(span2, np.array([1, 2, 1], np.int32))
    stuff_out2 = np.flatnonzero(mc2 == 1) + 1
    assert stuff_out2.size == 1 and int((mp2 == stuff_out2[0]).sum()) == 25

    # Regression #6: _cutmix_patch clears anchor Thing under mate bg + keeps Stuff
    anch = {
        "img": np.full((64, 64, 3), 120, np.uint8),
        "pan": np.ones((64, 64), np.int32),
        "seg_ids": np.array([1], np.int32),
        "seg_cats": np.array([2], np.int32),
    }
    mate_pan = np.zeros((64, 64), np.int32)
    mate_pan[:, 32:] = 1  # left half bg=0, right half Stuff=1
    mate = {
        "img": np.full((64, 64, 3), 30, np.uint8),
        "pan": mate_pan,
        "seg_ids": np.array([1], np.int32),
        "seg_cats": np.array([1], np.int32),
    }
    anch["_pool"] = [mate]
    cm_im, cm_pm, cm_ct = cv._cutmix_patch(anch, np.random.RandomState(5), T=64)
    # Mate pixels (img==30) where mate was background must be 0 in cm_pm, NOT anchor Thing!
    is_pasted = cm_im[:, :, 0] == 30
    assert is_pasted.any(), "patch did not paste"
    # Every pasted pixel has either cat=0 (bg) or cat=1 (mate stuff), NEVER anchor cat=2
    pasted_ids = set(np.unique(cm_pm[is_pasted]).tolist()) - {0}
    for sid in pasted_ids:
        assert int(cm_ct[sid - 1]) == 1, f"ghost anchor cat={cm_ct[sid-1]}"
    assert any(int(cm_ct[sid - 1]) == 1 for sid in pasted_ids), "mate stuff lost"

    # determinism across two calls
    it = items[0]
    a = cv.corrupt_item(it, "B4_mosaic_cutmix", iid=it["iid"],
                        val_pool=items[1:])
    c = cv.corrupt_item(it, "B4_mosaic_cutmix", iid=it["iid"],
                        val_pool=items[1:])
    assert np.array_equal(a[0], c[0]) and np.array_equal(a[1], c[1])
    # seed helper is crc32-based (stable), not python hash()
    assert cv.bucket_seed("x", "B1_noise") == \
        zlib.crc32(b"x:B1_noise") & 0x7FFFFFFF
    # GT helpers
    pm = a[1]; ct = a[2]
    gp, gc = cv.build_work_gt(pm, ct, (320, 320))
    assert gp.shape == (320, 320) and gc[0] == 0
    segs = cv.build_gt_rle_segments(pm, ct)
    assert len(segs) > 0
    assert all(s["segmentation"]["size"] == [1024, 1024] for s in segs)
    print(f"    T1 detail: {len(ids)} imgs x 6 buckets OK, "
          f"B4={a[0].shape}, stuff+cutmix reg OK, det=True")


# ------------------------------------------------------------------- T2
def _synth_fused_item(rng, hw=(128, 192), n_things=6):
    """One synthetic fused item at work res."""
    from v2.infer_v2 import encode_rle  # re-exported via module imports
    H, W = hw
    things = []
    occupied = np.zeros((H, W), bool)
    for i in range(n_things):
        cat = int(rng.choice([2, 3, 4]))
        sc = float(rng.uniform(0.2, 0.9))
        m = np.zeros((H, W), bool)
        x0 = int(rng.randint(0, W - 24)); y0 = int(rng.randint(0, H - 24))
        ww = int(rng.randint(16, 48)); hh = int(rng.randint(16, 48))
        m[y0:y0 + hh, x0:x0 + ww] = True
        m &= ~occupied
        if not m.any():
            continue
        occupied |= m
        things.append({"cat": cat, "score": sc, "rle": encode_rle(m)})
    stuff = (rng.rand(H, W) < 0.5).astype(np.float32)
    stuff_u8 = np.round(stuff * 255).astype(np.uint8)
    fused = {"work_hw": hw, "orig_hw": hw, "stuff_u8": stuff_u8,
             "things": things}
    # GT label map
    gt = np.zeros((H, W), np.int32)
    cats = [0]
    gid = 0
    for i in range(n_things + 2):
        gid += 1
        c = int(rng.choice([1, 2, 3, 4])) if i else int(rng.choice([2, 3, 4]))
        cats.append(c)
        x0 = int(rng.randint(0, W - 20)); y0 = int(rng.randint(0, H - 20))
        gt[y0:y0 + 18, x0:x0 + 18] = gid
    cats = np.array(cats, np.int32)
    return {"iid": f"syn{i}", "bucket": "B0_clean", "fused": fused,
            "gt_pan": gt, "gt_cats": cats, "weight": 0.15}


def t2_fast_pq_and_sweep():
    from v2.infer_v2 import (fast_pq_work, oof_sweep_fast,
                             _prep_sweep_item, _accumulate_pos,
                             _finalize_acc, _paint_segs_fast,
                             _eval_params_on_sweep)
    from common.pq_metric import pq_score
    from common.rle import encode_rle
    rng = np.random.RandomState(7)
    # --- parity on multi-class scene ---
    H, W = 200, 200
    gt = np.zeros((H, W), np.int32); pr = np.zeros((H, W), np.int32)
    gcats = [0]; pcats = [0]; stuff_g = stuff_p = False
    gid = pid = 0
    for y in range(0, H, 40):
        for x in range(0, W, 40):
            if rng.rand() < 0.1:
                continue
            gid += 1
            c = 1 if (not stuff_g and rng.rand() < 0.25) \
                else int(rng.choice([2, 3, 4]))
            if c == 1:
                stuff_g = True
            gcats.append(c)
            gt[y:y + 36, x:x + 36] = gid
            if rng.rand() < 0.8:
                pid += 1
                c2 = 1 if (not stuff_p and rng.rand() < 0.25) \
                    else int(rng.choice([2, 3, 4]))
                if c2 == 1:
                    stuff_p = True
                pcats.append(c2)
                pr[y + 2:y + 34, x + 2:x + 34] = pid
    gtc = np.array(gcats, np.int32); pct = np.array(pcats, np.int32)
    pq_f, _ = fast_pq_work(gt, gtc, pr, pct)

    def to_segs(pan, cats):
        out = []
        for sid in range(1, len(cats)):
            m = pan == sid
            if m.any():
                out.append({"category_id": int(cats[sid]),
                            "segmentation": {"size": [H, W],
                                             "counts": encode_rle(m)}})
        return out
    r = pq_score({"x": ((H, W), to_segs(gt, gtc))},
                 {"x": ((H, W), to_segs(pr, pct))}, strict=True)
    assert abs(pq_f - r["pq"]) < 1e-12, (pq_f, r["pq"])

    # Regression #2: _accumulate_pos exact parity on gp==0, pp==0, and 0-match
    eh, ew = 64, 64
    eg = np.zeros((eh, ew), np.int32)
    ep = np.zeros((eh, ew), np.int32)
    eg[0:16, 0:16] = 1     # cat 1 matched
    ep[0:16, 0:16] = 1
    eg[20:36, 0:16] = 2    # cat 2 pure FN (gp=1, pp=0)
    ep[20:36, 20:36] = 2   # cat 3 pure FP (gp=0, pp=1)
    eg[40:56, 0:16] = 3    # cat 4 gp=1, pp=1 with IoU=0 (0 matches)
    ep[40:56, 32:48] = 3
    egc = np.array([0, 1, 2, 4], np.int32)
    epc = np.array([0, 1, 3, 4], np.int32)
    ref_edge = pq_score(
        {"e": ((eh, ew), [
            {"category_id": int(egc[s]), "segmentation": {"size": [eh, ew],
             "counts": encode_rle(eg == s)}} for s in (1, 2, 3)])},
        {"e": ((eh, ew), [
            {"category_id": int(epc[s]), "segmentation": {"size": [eh, ew],
             "counts": encode_rle(ep == s)}} for s in (1, 2, 3)])},
        strict=True)
    sw_item = _prep_sweep_item({
        "fused": {"work_hw": (eh, ew), "orig_hw": (eh, ew),
                  "stuff_u8": None, "things": []},
        "gt_pan": eg, "gt_cats": egc, "weight": 1.0}, sweep_max_side=ew)
    agg_e = {c: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for c in (1, 2, 3, 4)}
    psegs = [(int(epc[s]), np.flatnonzero((ep == s).ravel()))
             for s in (1, 2, 3)]
    _accumulate_pos(agg_e, sw_item, psegs, 1.0)
    res_e = _finalize_acc(agg_e)
    assert abs(res_e["pq"] - ref_edge["pq"]) < 1e-12, (res_e, ref_edge)
    for c in (1, 2, 3, 4):
        assert res_e["per_class"][c]["TP"] == ref_edge["per_class"][c]["TP"]
        assert res_e["per_class"][c]["FP"] == ref_edge["per_class"][c]["FP"]
        assert res_e["per_class"][c]["FN"] == ref_edge["per_class"][c]["FN"]

    # Regression #9: _prep_sweep_item area_scale uses orig_hw, NOT work_hw
    as_it = _prep_sweep_item({
        "fused": {"work_hw": (480, 640), "orig_hw": (3000, 4000),
                  "stuff_u8": None, "things": []},
        "gt_pan": np.zeros((480, 640), np.int32),
        "gt_cats": np.zeros(1, np.int32), "weight": 1.0},
        sweep_max_side=224)
    Sh, Sw = as_it["hw"]
    exp_scale = (3000 * 4000) / float(Sh * Sw)
    assert abs(as_it["area_scale"] - exp_scale) < 1e-9, \
        (as_it["area_scale"], exp_scale)

    # --- sweep speed: 122 synthetic items ---
    items = []
    for i in range(122):
        it = _synth_fused_item(np.random.RandomState(1000 + i))
        it["iid"] = f"syn{i}"
        it["bucket"] = ["B0_clean", "B1_noise", "B4_mosaic_cutmix"][i % 3]
        it["weight"] = 0.2
        items.append(it)
    t0 = time.time()
    params, by_bucket, proxy = oof_sweep_fast(items)
    dt = time.time() - t0

    # Bit-exact parity between fast set-subtraction path and reference paint+acc
    sub_p = [_prep_sweep_item(it) for it in items[:12]]
    for st_test in (0.15, 0.30, 0.45):
        s_t = {2: 0.20, 3: 0.28, 4: 0.36}
        a_t = {1: 16, 2: 32, 3: 64, 4: 32}
        fast_r = _eval_params_on_sweep(sub_p, st_test, s_t, a_t)
        agg_ref = {c: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for c in (1, 2, 3, 4)}
        for pit in sub_p:
            segs = _paint_segs_fast(pit, st_test, s_t, a_t)
            _accumulate_pos(agg_ref, pit, segs, pit["weight"])
        ref_r = _finalize_acc(agg_ref)
        assert abs(fast_r["pq"] - ref_r["pq"]) < 1e-12, \
            (st_test, fast_r["pq"], ref_r["pq"])
        for c in (1, 2, 3, 4):
            for k in ("PQ", "TP", "FP", "FN"):
                assert abs(fast_r["per_class"][c][k]
                           - ref_r["per_class"][c][k]) < 1e-12, \
                    (st_test, c, k, fast_r["per_class"][c], ref_r["per_class"][c])

    print(f"    T2 detail: parity diff={abs(pq_f - r['pq']):.2e} "
          f"sweep={dt:.2f}s proxy={proxy['pq']:.4f} params={params}")
    assert dt < 5.0, f"oof_sweep_fast took {dt:.2f}s > 5.0s"
    assert set(by_bucket) == {"B0_clean", "B1_noise", "B4_mosaic_cutmix"}


# ------------------------------------------------------------------- T3
def t3_extract_mosaic_fuse():
    import torch
    from v1.train_v1 import build_model
    from v2.infer_v2 import (extract_candidates_fast, detect_mosaic_splits,
                             fuse_candidates_v2, build_adaptive_variants,
                             paint_work_v2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _proc = build_model(tiny=True, pretrained=False)
    model.to(device).eval()

    rng = np.random.RandomState(3)
    img = rng.randint(0, 255, (512, 768, 3), dtype=np.uint8)
    # synthetic jittered 2x2 mosaic at (420, 560) on a 1024 canvas —
    # solid distinct quadrant colors + tiny noise so seams dominate
    mos = np.zeros((1024, 1024, 3), np.uint8)
    cols = [(210, 30, 30), (30, 200, 40), (30, 40, 210), (210, 200, 30)]
    boxes = [(0, 0, 560, 420), (0, 420, 560, 604),
             (560, 0, 464, 420), (560, 420, 464, 604)]
    for (y0, x0, hh, ww), col in zip(boxes, cols):
        mos[y0:y0 + hh, x0:x0 + ww] = col
    mos = np.minimum(np.maximum(
        mos.astype(np.int16) + rng.normal(0, 3, mos.shape), 0), 255
    ).astype(np.uint8)
    is_mos, xs, ys, ratio = detect_mosaic_splits(mos)
    print(f"    T3 detail: mosaic detect=({is_mos},{xs},{ys},{ratio:.2f})")
    assert is_mos and abs(xs - 420) <= 30 and abs(ys - 560) <= 30 \
        and ratio > 3.0, (is_mos, xs, ys, ratio)
    # non-mosaic image -> False
    nm = rng.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    assert not detect_mosaic_splits(nm)[0]

    # Regression #3: _restore_clahe gamma 0.65 brightens dark images
    from v2 import infer_v2 as iv2
    dark_u8 = np.full((128, 128, 3), 45, dtype=np.uint8)
    dark_res = iv2._restore_clahe(dark_u8)
    assert float(dark_res.mean()) > float(dark_u8.mean()) + 15.0, \
        (dark_u8.mean(), dark_res.mean())

    # Regression #8: fuse_candidates_v2 view_specs counts 0-det + model keys
    vm = np.zeros((60, 60), bool)
    vm[10:40, 10:40] = True
    f_0det = fuse_candidates_v2(
        [{"cat": 2, "mask": vm, "score": 0.80, "view": 0, "model": 0,
          "cov_rect": None}],
        orig_hw=(60, 60),
        view_specs=[(0, k, None) for k in range(4)])
    assert len(f_0det["things"]) == 1
    assert abs(f_0det["things"][0]["score"] - 0.20) < 1e-6, f_0det["things"]
    f_2mod = fuse_candidates_v2(
        [{"cat": 2, "mask": vm, "score": 0.80, "view": 0, "model": 0,
          "cov_rect": None}],
        orig_hw=(60, 60),
        view_specs=[(0, 0, None), (1, 0, None)])
    assert abs(f_2mod["things"][0]["score"] - 0.40) < 1e-6, f_2mod["things"]

    # Regression #1 & #4: CLI _worker default == -1 + parent/child branch
    import types
    src_txt = (HERE / "infer_v2.py").read_text(encoding="utf8")
    assert '"--_worker", type=int, default=-1' in src_txt
    orig_wd, orig_re, orig_wt = (iv2._worker_diag, iv2._run_diag_eval,
                                 iv2._worker_test)
    tmp_dir = Path(tempfile.mkdtemp(prefix="t4v2_branch_"))
    try:
        calls = []
        iv2._worker_diag = lambda a: calls.append(("wd", a._worker, a._nshards))
        iv2._run_diag_eval = lambda a: calls.append(("re", a._nshards)) or {}
        iv2._worker_test = lambda a: calls.append(("wt", a._worker, a._nshards))
        def _mk_args(wk):
            return types.SimpleNamespace(
                out_dir=str(tmp_dir), parallel_gpus=False, n_gpus=2,
                _worker=wk, _nshards=1)
        iv2.run_diag_v1(_mk_args(-1))
        assert calls == [("wd", 0, 1), ("re", 1)], calls
        calls.clear()
        iv2.run_diag_v1(_mk_args(0))
        assert calls == [("wd", 0, 1)], calls
        calls.clear()
        assert iv2.run_test_v2(_mk_args(0)) == {}
        assert calls == [("wt", 0, 1)], calls
    finally:
        iv2._worker_diag = orig_wd
        iv2._run_diag_eval = orig_re
        iv2._worker_test = orig_wt
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # tiny-model extraction produces valid candidates (or empty, no crash)
    cands = extract_candidates_fast(
        model, img, (512, 768), device, T=224,
        variants=[("d4", (0, 0))], score_thr=0.01, mask_thr=0.3,
        topk=8, work_max_side=256)
    for c in cands:
        assert c["mask"].shape[:2] == cands[0]["mask"].shape[:2]
        assert c["cat"] in (1, 2, 3, 4)

    # adaptive variants on dark/noisy image
    dark = (img.astype(np.float32) * 0.3).astype(np.uint8)
    vars_ad = build_adaptive_variants(dark, [("d4", (0, 0))], adaptive=True)
    kinds = [v[0] for v in vars_ad]
    assert "d4" in kinds

    # coverage-aware fusion: global + one quadrant view
    Hc, Wc = 200, 300
    fused_in = []
    # global view candidates
    for i, (cat, box) in enumerate([(2, (10, 10, 60, 60)),
                                    (3, (120, 120, 60, 60)),
                                    (1, (0, 0, Hc, Wc))]):
        m = np.zeros((Hc, Wc), bool)
        y0, x0, hh, ww = box
        m[y0:y0 + hh, x0:x0 + ww] = True
        fused_in.append({"cat": cat, "mask": m, "score": 0.8 - 0.1 * i,
                         "view": i, "cov_rect": None})
    # quadrant view covering right half only, sees an extra chair
    m2 = np.zeros((Hc, Wc), bool)
    m2[50:110, 160:240] = True
    fused_in.append({"cat": 4, "mask": m2, "score": 0.9,
                     "view": 100, "cov_rect": (150, 0, Wc, Hc)})
    fused = fuse_candidates_v2(fused_in, orig_hw=(Hc, Wc))
    assert fused["stuff_u8"] is not None
    # paint + check zero overlap & <=1 stuff
    pan, cats = paint_work_v2(fused, score_thr=0.1, min_area=4,
                              class_min_area={1: 4, 2: 4, 3: 4, 4: 4})
    ids = np.unique(pan[pan > 0])
    assert ids.size == 0 or int(ids.max()) == ids.size, \
        "pan ids not contiguous 1..N"
    assert int((cats[1:len(ids) + 1] == 1).sum()) <= 1
    # quadrant-only chair kept (not penalized): cat-4 thing present
    assert 4 in set(cats[ids].tolist()) or (cats == 4).any()
    print(f"    T3 detail: cands={len(cands)} fused_things="
          f"{len(fused['things'])} pan_ids={len(ids)}")


# ------------------------------------------------------------------- T4
BANNED = ("sam", "clip", "siglip", "oneformer", "groundingdino",
          "llava", "qwen", "gemma", "gpt", "text_encoder", "prompt",
          "automl")


def _ast_banned(path):
    import ast
    tree = ast.parse(Path(path).read_text(encoding="utf8"))
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            hits += [node.id]
        elif isinstance(node, ast.Attribute):
            hits.append(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            hits.append(node.value)
    bad = []
    for h in hits:
        for w in BANNED:
            if h == w or (isinstance(h, str) and w in h.split()):
                bad.append((w, h[:60]))
    return bad


def t4_ast_audit():
    files = []
    for d in ("common", "v1", "v2"):
        for p in sorted((SRC / d).glob("*.py")):
            if p.name.startswith(("test_", "build_")):
                continue
            files.append(p)
    total = 0
    for p in files:
        # np.clip style attribute check
        src = p.read_text(encoding="utf8")
        assert ".clip(" not in src and "np.clip" not in src, \
            f"{p.name}: .clip usage"
        bad = _ast_banned(p)
        assert not bad, f"{p.name}: banned {bad[:3]}"
        total += 1
    print(f"    T4 detail: {total} files audited, 0 violations")


# ------------------------------------------------------------------- T5
def t5_notebook_drift():
    import re
    nb_path = TASK4 / "notebooks" / "v2" / "kaggle_diag_v1_to_v11.ipynb"
    # expected embedded sources (mirror build_notebooks_v2._sources)
    src_files = {}
    for p in sorted((SRC / "common").glob("*.py")):
        if not p.name.startswith("build_"):
            src_files[p.relative_to(TASK4.parents[1]).as_posix()] = \
                p.read_text(encoding="utf8")
    for name in ("__init__.py", "augment_v1.py", "cache_v1.py",
                 "dataset_v1.py", "train_v1.py", "infer_v1.py"):
        p = SRC / "v1" / name
        src_files[p.relative_to(TASK4.parents[1]).as_posix()] = \
            p.read_text(encoding="utf8")
    for p in sorted((SRC / "v2").glob("*.py")):
        if not p.name.startswith("build_"):
            src_files[p.relative_to(TASK4.parents[1]).as_posix()] = \
                p.read_text(encoding="utf8")
    for extra in (SRC / "v0" / "test_task4_common.py",
                  SRC / "v2" / "test_v2_suite.py"):
        if extra.exists():
            src_files[extra.relative_to(TASK4.parents[1]).as_posix()] = \
                extra.read_text(encoding="utf8")
    if nb_path.exists():
        nb = json.loads(nb_path.read_text(encoding="utf8"))
        assert nb["nbformat"] == 4
        cell1 = "".join(nb["cells"][1]["source"])
        assert "followlinks=True" in cell1, "Cell1 missing followlinks"
        assert "rglob('annotation.csv')" not in cell1
        codes = ["".join(c["source"]) for c in nb["cells"]
                 if c["cell_type"] == "code"]
        joined = "\n".join(codes)
        m = re.search(r"FILES = (\{.*?\n\})", joined, re.DOTALL)
        assert m, "FILES dict not found"
        files_dict = eval(m.group(1), {"__builtins__": {}}, {})  # noqa: S307
        assert set(files_dict) == set(src_files), \
            f"embedded set mismatch {set(files_dict) ^ set(src_files)}"
        for rel, content in src_files.items():
            assert files_dict[rel] == content, f"DRIFT in {rel}"
        banned = re.compile(
            r"\b(sam|clip|siglip|oneformer|groundingdino|llava|qwen|"
            r"gemma|gpt|text_encoder|prompt|automl)\b", re.IGNORECASE)
        for c in nb["cells"]:
            if c["cell_type"] != "code":
                continue
            st = "".join(c["source"])
            if "FILES = {" in st:
                continue
            for mm in banned.finditer(st):
                raise AssertionError(f"banned '{mm.group(0)}' in cell")
        print(f"    T5 detail: {len(files_dict)} embedded files, "
              f"{len(nb['cells'])} cells, 0-drift OK")
    else:
        print("    T5 notebook-on-disk check skipped (standalone env)")
    # standalone materialized import compat
    tmp = Path(tempfile.mkdtemp())
    root = tmp / "mat"
    for rel, content in src_files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf8")
    code = (
        "import sys;"
        f"sys.path.insert(0, r'{root / 'ghani/task4/src'}');"
        f"sys.path.insert(0, r'{root / 'ghani/task4/src/common'}');"
        f"sys.path.insert(0, r'{root / 'ghani/task4/src/v1'}');"
        f"sys.path.insert(0, r'{root / 'ghani/task4/src/v2'}');"
        "from common.pq_metric import pq_score;"
        "from v2.corrupt_val_v2 import corrupt_item, BUCKET_NAMES;"
        "from v2.infer_v2 import fast_pq_work, detect_mosaic_splits,"
        " fuse_candidates_v2, oof_sweep_fast;"
        "print('standalone imports OK')")
    r = subprocess.run([sys.executable, "-c", code],
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, f"standalone import failed: {r.stderr[-500:]}"
    print("    T5 detail: standalone materialized imports OK")


def main():
    print("=" * 60)
    print("test_v2_suite.py — Task-4 v2 gates")
    print("=" * 60)
    check("T1 corrupt_val_v2 6-bucket", t1_corrupt_buckets)
    check("T2 fast_pq parity + sweep<5s", t2_fast_pq_and_sweep)
    check("T3 extract/mosaic/fuse coverage", t3_extract_mosaic_fuse)
    check("T4 AST compliance audit", t4_ast_audit)
    check("T5 notebook 0-drift", t5_notebook_drift)
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    print("=" * 60)
    print(f"RESULT: {n_pass}/{len(RESULTS)} PASS")
    for name, ok, info in RESULTS:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {info}")
    print("=" * 60)
    return 0 if n_pass == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
