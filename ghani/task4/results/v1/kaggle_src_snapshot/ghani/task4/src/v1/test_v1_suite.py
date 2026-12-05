"""Task-4 v1 verification suite — 10 checks, CPU-only, < ~90 s.

T1  pq_metric vectorized parity (<1e-12) + <50 ms @1024^2/200 segs
T2  5-fold StratifiedGroupKFold audit (302 ids, dup pair, <=2 ultra/fold)
T3  cache_v1 real round-trip on 5 dense/EXIF/grayscale train images
T4  augment_v1 invariants (shape, non-overlap, <=1 stuff, <=191 segs)
T5  AST competition-rule audit (zero forbidden identifiers)
T6  tiny Mask2Former fwd+bwd, finite grads, fp32 loss guard
T7  TTA/Mask-WBF consensus -> strict zero-overlap, <=1 stuff
T8  oof_sweep threshold tuning improves PQ + valid postproc json
T9  submission validator E2E (401 rows, sample order, sha256)
T10 notebooks 0-drift + standalone materialized compat + no banned refs
"""
from __future__ import annotations

import ast
import atexit
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("KERAS_HOME", tempfile.gettempdir())

import numpy as np

HERE = Path(__file__).resolve().parent          # src/v1
TASK4 = HERE.parents[1]                          # ghani/task4
SRC = TASK4 / "src"
for _p in [SRC, SRC / "common", HERE]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

RESULTS = []


def check(name, fn):
    t0 = time.time()
    try:
        fn()
        RESULTS.append((name, True, f"{time.time()-t0:.1f}s"))
        print(f"[PASS] {name}  ({time.time()-t0:.1f}s)", flush=True)
    except Exception as e:
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))
        print(f"[FAIL] {name}  {type(e).__name__}: {e}", flush=True)


# ---------------------------------------------------------------- T1
def t1_pq_parity_speed():
    from common.pq_metric import pq_score
    rng = np.random.RandomState(0)
    H, W = 1024, 1024
    # tricky multi-class scene: 3 classes, overlapping-free GT & preds
    def make_scene(cats):
        """Flat non-overlapping left-to-right grid; cats[i] per seg."""
        segs = []
        y = x = 8
        row_h = 0
        for c in cats:
            h = rng.randint(20, 90)
            w = rng.randint(20, 90)
            m = np.zeros((H, W), dtype=bool)
            m[y:y + h, x:x + w] = True
            segs.append({"category_id": int(c), "mask": m})
            row_h = max(row_h, h)
            x += w + 6
            if x + 30 > W:
                x = 8
                y += row_h + 6
                row_h = 0
            if y + 30 > H:
                break
        return segs
    # exactly 1 stuff + 180 things -> strict-valid GT & preds
    gt = make_scene([1] + [2, 3, 4] * 60)
    # keep GT/preds in top 700 rows so bottom region is free for FPs
    for s in gt:
        s["mask"][700:] = False
    gt = [s for s in gt if s["mask"].any()]   # drop emptied segs
    # preds: same masks shifted slightly + a few FPs/FNs
    pr = []
    for i, s in enumerate(gt):
        if i % 17 == 0:
            continue                       # FN
        m = np.roll(s["mask"], shift=3, axis=1)
        m[:, :3] = False
        pr.append({"category_id": s["category_id"], "mask": m})
    fy = 730                                # FP grid in free bottom area
    for k in range(20):                     # FP noise segs (disjoint grid)
        m = np.zeros((H, W), dtype=bool)
        yy = fy + (k // 5) * 34
        xx = 20 + (k % 5) * 200
        m[yy:yy + 28, xx:xx + 28] = True
        pr.append({"category_id": int(rng.choice([2, 3, 4])), "mask": m})
    fast = pq_score({"a": ((H, W), gt)}, {"a": ((H, W), pr)},
                    strict=True)["pq"]
    slow = pq_score({"a": ((H, W), gt)}, {"a": ((H, W), pr)},
                    strict=False)["pq"]
    assert abs(fast - slow) < 1e-12, f"parity diff {abs(fast-slow)}"
    # speed: synthetic 200-seg image
    segs200 = []
    yy = xx = 4
    for i in range(200):
        h = w = 28
        m = np.zeros((H, W), dtype=bool)
        m[yy:yy + h, xx:xx + w] = True
        segs200.append({"category_id": 2 + (i % 3), "mask": m})
        xx += w + 4
        if xx + w > W:
            xx = 4
            yy += h + 4
        if yy + h > H:
            break
    # Production format is RLE (GT dicts / submission counts). The timed
    # benchmark therefore uses RLE segments; dense ndarray masks are
    # covered untimed below (flatnonzero path is O(N*HW) by nature).
    from common.rle import encode_rle
    rsegs200 = [{"category_id": s["category_id"],
                 "segmentation": {"size": [H, W],
                                  "counts": encode_rle(s["mask"])}}
                for s in segs200]
    # correctness: RLE batch path == ndarray positions path
    pq_nd = pq_score({"a": ((H, W), segs200)},
                     {"a": ((H, W), segs200)}, strict=True)["pq"]
    pq_rl = pq_score({"a": ((H, W), rsegs200)},
                     {"a": ((H, W), rsegs200)}, strict=True)["pq"]
    assert abs(pq_nd - pq_rl) < 1e-12, f"rle/ndarray diff {pq_nd-pq_rl}"
    dts = []
    for _ in range(3):
        t0 = time.perf_counter()
        pq_score({"a": ((H, W), rsegs200)}, {"a": ((H, W), rsegs200)},
                 strict=True)
        dts.append(time.perf_counter() - t0)
    dt = min(dts)
    print(f"    T1 detail: parity diff={abs(fast-slow):.2e} "
          f"200seg_time={dt*1000:.0f}ms nseg={len(rsegs200)}")
    assert dt < 0.05, f"pq_score {dt*1000:.0f}ms >= 50ms (runs={[round(x*1000) for x in dts]})"


# ---------------------------------------------------------------- T2
def t2_splits():
    from common.splits import (load_or_create_splits, fold_image_ids,
                               train_val_ids, DUPLICATE_PAIR)
    folds = load_or_create_splits(seed=42)
    assert len(folds) == 302, f"{len(folds)} ids != 302"
    assert set(folds.values()) <= {0, 1, 2, 3, 4}
    sizes = {f: len(fold_image_ids(folds, f)) for f in range(5)}
    assert sorted(sizes.values()) == [60, 60, 60, 61, 61], sizes
    # disjoint cover
    allids = [i for f in range(5) for i in fold_image_ids(folds, f)]
    assert len(allids) == len(set(allids)) == 302
    # duplicate pair same fold
    a, b = DUPLICATE_PAIR
    assert a in folds and b in folds
    assert folds[a] == folds[b], f"dup pair split {folds[a]} vs {folds[b]}"
    # ultra-dense (>=200 segs) <= 2 per fold — read counts from splits cache
    import pandas as pd
    from common.splits import _annotation_path, _segments_per_image, \
        find_data_dir
    dd = find_data_dir()
    ann = pd.read_csv(_annotation_path(dd))
    counts, _ = _segments_per_image(ann)
    ultra = {i for i, c in counts.items() if c >= 200}
    per_fold = {f: sum(1 for i in fold_image_ids(folds, f) if i in ultra)
                for f in range(5)}
    assert max(per_fold.values()) <= 2, per_fold
    assert len(ultra) >= 5, f"only {len(ultra)} ultra-dense found"
    # verify train_val_ids orientation (~241 train vs ~60 val)
    for f in range(5):
        tr, va = train_val_ids(folds, f)
        assert len(tr) >= 240, f"fold {f}: tr={len(tr)} too small (inverted?)"
        assert 59 <= len(va) <= 62, f"fold {f}: va={len(va)}"
        assert set(tr).isdisjoint(va)
        assert len(tr) + len(va) == 302
    print(f"    T2 detail: sizes={sizes} dup_fold={folds[a]} "
          f"ultra_per_fold={per_fold}")


_TEMP_CACHE_DIR = None


def _get_test_cache(picks):
    """Return (cache_dir, is_full_cache).
    On standalone Kaggle Cell 3 (before Cell 4), builds a tiny 5-image
    temp cache cleanly once per run so T3 & T4 never crash on missing cache."""
    global _TEMP_CACHE_DIR
    from v1.cache_v1 import build_cache, list_cached_ids
    from common.splits import find_data_dir
    for cand in (TASK4 / "cache" / "v1_1280",
                 Path("/kaggle/working/cache_v1_1280")):
        if cand.exists() and len(list_cached_ids(cand)) == 302:
            return cand, True
    if _TEMP_CACHE_DIR is None:
        d = Path(tempfile.mkdtemp(prefix="t4v1_testcache_"))
        build_cache(find_data_dir(), str(d), max_side=1280,
                    workers=4, only_ids=set(picks))
        _TEMP_CACHE_DIR = d
        atexit.register(lambda p=d: shutil.rmtree(p, ignore_errors=True))
    return _TEMP_CACHE_DIR, False


# ---------------------------------------------------------------- T3
def t3_cache_roundtrip():
    from v1.cache_v1 import list_cached_ids
    from common.splits import find_data_dir, _annotation_path
    import pandas as pd, json as _json
    # picks: EXIF=6 + ultra-dense, grayscale, ultra-dense 408, 2 dense
    picks = [
        "train_05031ddfbd8b394dd21f2064b49f191ad6bdca2f2ee35978528268435ffb883b",  # EXIF6 + 211 segs
        "train_0d9ffdee4785db534831417c4865f1df1377b36eb3e0e65758cdd6fc2aea846c",  # grayscale
        "train_0fd1c8f9a0e618c911710b670ae72e9851bc0a9f5a10ec61952c82a644282ce0",  # 408 segs
        "train_221bfc481d3443af0aeb203fcefadc49b69b4078574bba15d83db6ff885e58c0",  # 356 segs
        "train_0c5eb2c9007172d5126de4c9321a11ea589b705f7fd1f7c86992a5b48749bedb",  # 204 segs
    ]
    cache, is_full = _get_test_cache(picks)
    ids = list_cached_ids(cache)
    if is_full:
        assert len(ids) == 302, f"cache has {len(ids)} != 302"
    else:
        assert len(ids) == len(picks), f"temp cache has {len(ids)} != {len(picks)}"
    for iid in picks:
        assert iid in ids, f"{iid} not cached"
    ann = pd.read_csv(_annotation_path(find_data_dir()))
    amap = dict(zip(ann["image_id"], ann["segments"]))
    for iid in picks:
        with np.load(cache / f"{iid}.npz") as z:
            img, pan = z["img"], z["pan"]
            cats = z["seg_cats"]
            H0, W0 = (int(x) for x in z["orig_hw"])
            seg_ids = z["seg_ids"]
        # pan values contiguous 1..N, single-valued (non-overlap by build)
        assert pan.max() == len(cats), (iid, pan.max(), len(cats))
        assert set(np.unique(cats)).issubset({1, 2, 3, 4})
        # GT seg count matches cached seg count (area>0 filter may drop 0-area)
        gt_segs = _json.loads(amap[iid])
        assert len(gt_segs) >= len(cats)
        # spot check via seg_ids mapping
        from common.rle import decode_rle
        import cv2
        Hc, Wc = pan.shape
        ious = []
        for v in (1, len(cats) // 2, len(cats)):
            if v < 1 or v > len(seg_ids):
                continue
            s = gt_segs[int(seg_ids[v - 1])]
            m = decode_rle({"size": s["segmentation"]["size"],
                            "counts": s["segmentation"]["counts"]})
            if (Hc, Wc) != m.shape:
                m = cv2.resize(m.astype(np.uint8), (Wc, Hc),
                               interpolation=cv2.INTER_NEAREST
                               ).astype(bool)
            pm = pan == v
            iou = float((pm & m).sum() / max(1, (pm | m).sum()))
            ious.append(iou)
        assert ious and min(ious) > 0.9, f"{iid} spot IoUs {ious}"
        print(f"    T3 {iid[:24]}… H0={H0}x{W0} cached={Hc}x{Wc} "
              f"segs={len(cats)} spotIoU={min(ious):.3f}")


# ---------------------------------------------------------------- T4
def t4_augment():
    from v1.augment_v1 import augment, _quad_resize
    from v1.cache_v1 import list_cached_ids
    from v1.dataset_v1 import Task4V1Dataset
    import torch
    picks = [
        "train_05031ddfbd8b394dd21f2064b49f191ad6bdca2f2ee35978528268435ffb883b",
        "train_0d9ffdee4785db534831417c4865f1df1377b36eb3e0e65758cdd6fc2aea846c",
        "train_0fd1c8f9a0e618c911710b670ae72e9851bc0a9f5a10ec61952c82a644282ce0",
        "train_221bfc481d3443af0aeb203fcefadc49b69b4078574bba15d83db6ff885e58c0",
        "train_0c5eb2c9007172d5126de4c9321a11ea589b705f7fd1f7c86992a5b48749bedb",
    ]
    cache, _ = _get_test_cache(picks)
    ids = list_cached_ids(cache)
    rng = np.random.RandomState(0)
    n_checked = 0
    for trial in range(30):
        iid = ids[int(rng.randint(0, len(ids)))]
        with np.load(cache / f"{iid}.npz") as z:
            img, pan, cats = z["img"], z["pan"], z["seg_cats"]
        mosaic_items = None
        if trial % 3 == 0:
            mosaic_items = [(img, pan, cats)]
            for _ in range(3):
                j = ids[int(rng.randint(0, len(ids)))]
                with np.load(cache / f"{j}.npz") as zz:
                    mosaic_items.append((zz["img"], zz["pan"], zz["seg_cats"]))
        im, pm, ct = augment(img, pan, cats, rng, train=True,
                             target=896, mosaic_items=mosaic_items,
                             mosaic_p=1.0 if mosaic_items else 0.0)
        assert im.shape == (896, 896, 3) and im.dtype == np.uint8, im.shape
        assert pm.shape == (896, 896) and pm.dtype == np.int32
        assert int(pm.max()) == len(ct) or pm.max() == 0
        stuff_ids = [i for i, c in enumerate(ct) if c == 1]
        assert len(stuff_ids) <= 1, f"{len(stuff_ids)} stuff segs"
        nthing = sum(1 for c in ct if c in (2, 3, 4))
        assert nthing <= 190 and len(ct) <= 191
        used = set(np.unique(pm[pm > 0]).tolist())
        assert used == set(range(1, int(pm.max()) + 1)) or pm.max() == 0
        n_checked += 1
    # eval path deterministic
    with np.load(cache / f"{ids[0]}.npz") as z:
        z_img, z_pan, z_cats = z["img"], z["pan"], z["seg_cats"]
    r1 = np.random.RandomState(1)
    a = augment(z_img, z_pan, z_cats, r1, train=False, target=896)
    r2 = np.random.RandomState(1)
    b = augment(z_img, z_pan, z_cats, r2, train=False, target=896)
    assert np.array_equal(a[1], b[1]) and np.array_equal(a[0], b[0])
    # _quad_resize centering check (both smaller and larger than box)
    sm_img = np.full((40, 80, 3), 200, dtype=np.uint8)
    sm_pan = np.ones((40, 80), dtype=np.int32)
    qi, qp = _quad_resize(sm_img, sm_pan, 200, 200, np.random.RandomState(2))
    assert qp.shape == (200, 200) and qp[0, 0] == 0 and qp[100, 100] == 1
    lg_img = np.zeros((300, 300, 3), dtype=np.uint8)
    lg_pan = np.zeros((300, 300), dtype=np.int32)
    lg_pan[120:180, 120:180] = 7
    _, qp2 = _quad_resize(lg_img, lg_pan, 120, 120, np.random.RandomState(2))
    assert (qp2 == 7).any()
    # Task4V1Dataset epoch freshness check
    ds = Task4V1Dataset(cache, ids[:4], train=True, img_size=224,
                        mask_lab_size=56, mosaic_p=0.20, seed=7,
                        pool_ids=ids[:4])
    ds.set_epoch(0)
    x0 = ds[0]["pixel_values"].clone()
    ds.set_epoch(1)
    x1 = ds[0]["pixel_values"].clone()
    assert not torch.allclose(x0, x1), "set_epoch did not vary sample"
    print(f"    T4 detail: {n_checked} train augs + centering + epoch OK")


# ---------------------------------------------------------------- T5
def t5_ast_audit():
    banned = re.compile(
        r"\b(sam|clip|siglip|oneformer|groundingdino|llava|qwen|gemma|"
        r"gpt|text_encoder|prompt|automl)\b", re.IGNORECASE)
    files = []
    for d in (SRC / "common", SRC / "v1"):
        for p in sorted(d.glob("*.py")):
            if p.name.startswith(("test_", "build_")):
                continue
            files.append(p)
    assert len(files) >= 8, files
    violations = []
    for p in files:
        tree = ast.parse(p.read_text(encoding="utf8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Name):
                names.append(node.id)
            elif isinstance(node, ast.Attribute):
                names.append(node.attr)
            elif isinstance(node, ast.arg):
                names.append(node.arg)
            elif isinstance(node, ast.keyword) and node.arg:
                names.append(node.arg)
            elif isinstance(node, ast.Constant) and \
                    isinstance(node.value, str):
                # string literals: flag only standalone banned words
                for m in banned.finditer(node.value):
                    violations.append((p.name, node.lineno,
                                       f"str:{m.group(0)}"))
            for n in names:
                if banned.fullmatch(n):
                    violations.append((p.name, getattr(node, "lineno", 0), n))
    assert not violations, violations[:10]
    print(f"    T5 detail: audited {len(files)} files, 0 violations")


# ---------------------------------------------------------------- T6
def t6_tiny_mask2former():
    import torch
    from v1.train_v1 import (build_model, forward_loss_fp32,
                             split_param_groups, _predict_panoptic)
    from common.pq_metric import _validate_image_segments
    model, proc = build_model(tiny=True)
    bb_params, head_params = split_param_groups(model)
    assert len(bb_params) > 0 and len(head_params) > 0
    model.train()
    B, T = 2, 224
    rng = np.random.RandomState(0)
    pv = torch.randn(B, 3, T, T)
    pm = torch.ones(B, T, T)
    mls, cls = [], []
    for b in range(B):
        pan = np.zeros((T, T), np.int32)
        for i in range(1, 7):
            y, x = rng.randint(0, T - 20, 2)
            pan[y:y + 15, x:x + 15] = i
        m = torch.stack([torch.from_numpy(pan == i) for i in range(1, 7)])
        mls.append(m)
        cls.append(torch.tensor([0, 1, 2, 3, 1, 2], dtype=torch.int64))
    batch = {"pixel_values": pv, "pixel_mask": pm,
             "mask_labels": mls, "class_labels": cls}
    loss, ld = forward_loss_fp32(model, batch, torch.device("cpu"))
    assert torch.isfinite(loss), loss
    loss.backward()
    grads_bb, grads_head = [], []
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        assert torch.isfinite(p.grad).all(), f"non-finite grad {n}"
        (grads_bb if "pixel_level_module.encoder" in n else grads_head) \
            .append(p.grad)
    assert grads_bb and grads_head
    assert any(float(g.abs().sum()) > 0 for g in grads_bb)
    assert any(float(g.abs().sum()) > 0 for g in grads_head)
    # fp32 guard: logits fed to criterion are float32
    for k, v in ld.items():
        assert v.dtype == torch.float32, (k, v.dtype)
    # _predict_panoptic un-letterbox + Stuff union validation
    from types import SimpleNamespace
    model.eval()
    preds = _predict_panoptic(model, proc, pv[:1], (300, 500))
    for s in preds:
        assert s["mask"].shape == (300, 500)
    # Deterministic synthetic logits forcing non-empty segments_info with 'label_id'
    c_log = torch.zeros(1, 4, 5)
    c_log[0, 0, 0] = 10.0; c_log[0, 1, 0] = 10.0; c_log[0, 2, 1] = 10.0
    mk_log = torch.full((1, 4, 56, 56), -10.0)
    mk_log[0, 0, 15:25, 5:20] = 10.0
    mk_log[0, 1, 30:40, 35:50] = 10.0
    mk_log[0, 2, 18:36, 22:32] = 10.0
    _stub = lambda pixel_values=None, pixel_mask=None: SimpleNamespace(
        class_queries_logits=c_log, masks_queries_logits=mk_log)
    preds_det = _predict_panoptic(_stub, proc, pv[:1], (300, 500))
    assert len(preds_det) == 2, f"expected 2 segs (1 fused stuff + 1 thing), got {len(preds_det)}"
    assert {s["category_id"] for s in preds_det} == {1, 2}
    for s in preds_det:
        assert s["mask"].shape == (300, 500)
    _validate_image_segments(preds_det, (300, 500), strict=True)
    print(f"    T6 detail: loss={float(loss):.3f} keys={len(ld)} "
          f"bb_params={len(bb_params)} head_params={len(head_params)} "
          f"pred_segs={len(preds_det)}")


# ---------------------------------------------------------------- T7
def t7_consensus():
    from v1.infer_v1 import (mask_wbf, d4_apply, d4_invert, letterbox_eval,
                             fuse_candidates_compact, paint_from_fused,
                             labelmap_to_rle_cell)
    from common.pq_metric import _validate_image_segments
    rng = np.random.RandomState(0)
    H, W = 240, 320
    # synthetic "native" masks: 1 stuff blob + 3 thing blobs + noise
    def blob(y, x, h, w):
        m = np.zeros((H, W), dtype=bool)
        m[y:y + h, x:x + w] = True
        return m
    cands = []
    # multi-view duplicates of same objects (IoU~1) + shifted variants
    base = [(1, blob(10, 10, 120, 200), 0.9),     # stuff-ish big
            (2, blob(20, 30, 60, 60), 0.8),
            (3, blob(120, 200, 50, 50), 0.7),
            (4, blob(150, 20, 40, 90), 0.6)]
    for rep in range(6):                            # fake TTA/fold views
        for cat, m, s in base:
            mm = np.roll(m, rep - 3, axis=0)
            mm[:max(0, rep - 3)] = False
            cands.append({"cat": cat, "mask": mm,
                          "score": s * (1 - 0.03 * rep), "view": rep})
    # noise: tiny + low-score FPs
    for i in range(15):
        y, x = rng.randint(0, H - 12, 2)
        cands.append({"cat": int(rng.choice([2, 3, 4])),
                      "mask": blob(y, x, 8, 8),
                      "score": float(rng.uniform(0.05, 0.4)),
                      "view": i})
    segs = mask_wbf(cands, score_thr=0.30, iou_thr=0.5, min_area=8)
    assert segs, "consensus produced nothing"
    stuff = [s for s in segs if s["category_id"] == 1]
    assert len(stuff) <= 1
    for s in segs:
        assert int(s["mask"].sum()) >= 8
        assert s["mask"].shape == (H, W)
    # strict validation: zero overlap, valid cats, non-empty
    val = _validate_image_segments(
        [{"category_id": s["category_id"], "mask": s["mask"]}
         for s in segs], (H, W), strict=True)
    assert len(val) == len(segs)
    # Stuff union across views + n_views consensus penalty + working-res upscale
    s_cands = [
        {"cat": 1, "mask": blob(0, 0, 80, 120), "score": 0.80, "view": 0},
        {"cat": 1, "mask": blob(0, 0, 80, 120), "score": 0.80, "view": 1},
        {"cat": 1, "mask": blob(120, 180, 80, 120), "score": 0.80, "view": 0},
        {"cat": 1, "mask": blob(120, 180, 80, 120), "score": 0.80, "view": 1},
    ]
    s_out = mask_wbf(s_cands, score_thr=0.50, min_area=8, n_views=2)
    assert len(s_out) == 1 and s_out[0]["category_id"] == 1
    assert s_out[0]["mask"][40, 40] and s_out[0]["mask"][160, 220]
    pen_cands = [
        {"cat": 2, "mask": blob(10, 10, 40, 40), "score": 0.40, "view": 0},
    ] + [
        {"cat": 2, "mask": blob(100, 100, 50, 50), "score": 0.70, "view": v}
        for v in range(4)
    ]
    pen_out = mask_wbf(pen_cands, score_thr=0.25, min_area=8, n_views=4)
    assert len(pen_out) == 1 and pen_out[0]["mask"][125, 125]
    # compact working-res (120,160) -> native (240,320)
    w_m = np.zeros((120, 160), dtype=bool)
    w_m[20:60, 30:80] = True
    f_obj = fuse_candidates_compact(
        [{"cat": 3, "mask": w_m, "score": 0.85, "view": 0, "orig_hw": (240, 320)}],
        n_views=1, orig_hw=(240, 320))
    pan_nat, id_meta = paint_from_fused(f_obj, score_thr=0.30, min_area=8)
    assert pan_nat.shape == (240, 320)
    rle_cells = labelmap_to_rle_cell(pan_nat, id_meta)
    assert len(rle_cells) == 1
    _validate_image_segments(rle_cells, (240, 320), strict=True)
    # D4 round-trip sanity
    img = rng.randint(0, 255, (37, 53, 3), dtype=np.uint8)
    for var in [(0, 0), (1, 0), (2, 1), (3, 1)]:
        v = d4_apply(img, var)
        back = d4_invert(v, var, img.shape[:2])
        assert np.array_equal(back, img), var
    cv, box = letterbox_eval(img, 96)
    assert cv.shape == (96, 96, 3)
    print(f"    T7 detail: {len(cands)} cands -> {len(segs)} segs, "
          f"stuff-union + n_views + compact-upscale OK")


# ---------------------------------------------------------------- T8
def t8_oof_sweep():
    from v1.infer_v1 import (oof_sweep, oof_sweep_per_class,
                             fuse_candidates_compact)
    rng = np.random.RandomState(1)
    H, W = 200, 260
    def blob(y, x, h, w):
        m = np.zeros((H, W), dtype=bool)
        m[y:y + h, x:x + w] = True
        return m
    # GT: stuff + 2 things
    gt = [{"category_id": 1, "mask": blob(0, 0, H, W // 2)},
          {"category_id": 2, "mask": blob(10, 140, 60, 60)},
          {"category_id": 3, "mask": blob(120, 30, 50, 70)}]
    cands = [
        {"cat": 2, "mask": blob(10, 140, 60, 60), "score": 0.85, "view": 0},
        {"cat": 3, "mask": blob(120, 30, 50, 70), "score": 0.80, "view": 0},
        {"cat": 1, "mask": blob(0, 0, H, W // 2), "score": 0.75, "view": 0},
    ]
    # noisy low-score FPs that only a high threshold removes
    for i in range(12):
        y, x = rng.randint(0, H - 25, 2)
        cands.append({"cat": int(rng.choice([2, 3, 4])),
                      "mask": blob(y, x, 20, 20),
                      "score": float(rng.uniform(0.10, 0.38)),
                      "view": i})
    sweep = [(0.05, 4), (0.30, 8), (0.50, 12)]
    results, chosen = oof_sweep({"im1": (cands, gt, (H, W), 0)}, sweep)
    pq_default = results[(0.05, 4)]["pq"]
    pq_chosen = results[chosen]["pq"]
    assert pq_chosen >= pq_default - 1e-9, (pq_chosen, pq_default)
    assert chosen[0] >= 0.30, f"sweep should reject noise: {chosen}"
    # per-class sweep round-trip test (disjoint GT so ideal PQ == 1.0)
    gt_clean = [{"category_id": 1, "mask": blob(0, 0, H, 100)},
                {"category_id": 2, "mask": blob(10, 140, 60, 60)},
                {"category_id": 3, "mask": blob(120, 130, 50, 70)}]
    cands_clean = [
        {"cat": 2, "mask": blob(10, 140, 60, 60), "score": 0.85, "view": 0},
        {"cat": 3, "mask": blob(120, 130, 50, 70), "score": 0.80, "view": 0},
        {"cat": 1, "mask": blob(0, 0, H, 100), "score": 0.75, "view": 0},
        {"cat": 2, "mask": blob(10, 210, 20, 20), "score": 0.20, "view": 0},
        {"cat": 3, "mask": blob(180, 210, 15, 15), "score": 0.22, "view": 0},
    ]
    f_obj = fuse_candidates_compact(cands_clean, n_views=1, orig_hw=(H, W))
    params, best_res = oof_sweep_per_class({"im1": (f_obj, gt_clean, (H, W), 0)})
    assert best_res["pq"] >= 0.99, best_res
    post = {**params, "mask_thr": 0.35, "iou_thr": 0.5,
            "chosen_pq": best_res["pq"]}
    with tempfile.TemporaryDirectory() as td:
        Path(td, "postproc_v1.json").write_text(json.dumps(post))
        back = json.loads(Path(td, "postproc_v1.json").read_text())
        assert "stuff_thr" in back and "class_score_thr" in back
        assert "class_min_area" in back
    print(f"    T8 detail: pq_default={pq_default:.4f} "
          f"pq_chosen={pq_chosen:.4f} per_class_pq={best_res['pq']:.4f}")


# ---------------------------------------------------------------- T9
def t9_submission_e2e():
    import pandas as pd
    from PIL import Image
    from common.submission import save_and_validate_submission
    from v1.infer_v1 import make_row, segs_to_cell
    data_dir = None
    from common.splits import find_data_dir
    data_dir = find_data_dir()
    sample = Path(data_dir) / "sample_submission.csv"
    samp = pd.read_csv(sample)
    test_dir = Path(data_dir) / "test" / "images"
    sizes = {}
    for iid in samp["image_id"]:
        # image_id == file stem
        fp = None
        for ext in (".png", ".jpg", ".jpeg"):
            cand = test_dir / f"{iid}{ext}"
            if cand.exists():
                fp = cand
                break
        if fp is None:
            # fallback glob
            g = list(test_dir.glob(f"{iid}.*"))
            fp = g[0] if g else None
        assert fp is not None, f"missing test image {iid}"
        with Image.open(fp) as im:
            sizes[iid] = im.size[::-1]
    rows = []
    rng = np.random.RandomState(0)
    for k, iid in enumerate(samp["image_id"]):
        H, W = sizes[iid]
        if k % 7 == 0:
            rows.append(make_row(iid, []))       # empty allowed
            continue
        m = np.zeros((H, W), dtype=bool)
        hh = max(4, H // 8)
        ww = max(4, W // 8)
        y = int(rng.randint(0, max(1, H - hh)))
        x = int(rng.randint(0, max(1, W - ww)))
        m[y:y + hh, x:x + ww] = True
        cat = 1 if k % 11 == 0 else int(rng.choice([2, 3, 4]))
        segs = [{"category_id": cat, "mask": m}]
        rows.append(make_row(iid, segs_to_cell(segs, (H, W))))
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "submission_v1.csv"
        df, stats = save_and_validate_submission(rows, sample, sizes, out)
        assert len(df) == 401
        assert stats["total_segments"] > 0
        assert len(stats["sha256"]) == 64
    print(f"    T9 detail: 401 rows validated, "
          f"segs={stats['total_segments']} sha={stats['sha256'][:12]}")


# ---------------------------------------------------------------- T10
def t10_notebooks():
    nb_dir = TASK4 / "notebooks" / "v1"
    nbs = [nb_dir / "kaggle_train_infer_v1.ipynb",
           nb_dir / "kaggle_infer_v1.ipynb"]
    banned = re.compile(
        r"\b(sam|clip|siglip|oneformer|groundingdino|llava|qwen|gemma|"
        r"gpt|text_encoder|prompt|automl)\b", re.IGNORECASE)
    # expected embedded sources (mirror build_notebooks_v1._sources)
    src_files = {}
    for d in (SRC / "common", SRC / "v1"):
        for p in sorted(d.glob("*.py")):
            if p.name.startswith("build_"):
                continue
            rel = p.relative_to(TASK4.parents[1]).as_posix()
            src_files[rel] = p.read_text(encoding="utf8")
    extra = SRC / "v0" / "test_task4_common.py"
    if extra.exists():
        src_files[extra.relative_to(TASK4.parents[1]).as_posix()] = \
            extra.read_text(encoding="utf8")
    if nbs[0].exists():
        for nb_path in nbs:
            assert nb_path.exists(), f"missing {nb_path}"
            nb = json.loads(nb_path.read_text(encoding="utf8"))
            assert nb["nbformat"] == 4
            # regression: Cell 1 must use symlink-safe os.walk
            cell1 = "".join(nb["cells"][1]["source"])
            assert "followlinks=True" in cell1, \
                f"{nb_path.name}: Cell 1 missing followlinks=True"
            assert "rglob('annotation.csv')" not in cell1, \
                f"{nb_path.name}: Cell 1 still uses rglob for annotation.csv"
            codes = ["".join(c["source"]) for c in nb["cells"]
                     if c["cell_type"] == "code"]
            joined = "\n".join(codes)
            # 0-drift: extract FILES dict literal and compare
            m = re.search(r"FILES = (\{.*?\n\})", joined, re.DOTALL)
            assert m, f"{nb_path.name}: FILES dict not found"
            files_dict = ast.literal_eval(m.group(1))
            assert set(files_dict) == set(src_files), \
                f"{nb_path.name}: embedded set mismatch " \
                f"{set(files_dict) ^ set(src_files)}"
            for rel, content in src_files.items():
                assert files_dict[rel] == content, \
                    f"{nb_path.name}: DRIFT in {rel}"
            # no banned refs in non-materialize cells
            for c in nb["cells"]:
                if c["cell_type"] != "code":
                    continue
                src_txt = "".join(c["source"])
                if "FILES = {" in src_txt:
                    continue
                for mm in banned.finditer(src_txt):
                    raise AssertionError(
                        f"{nb_path.name}: banned '{mm.group(0)}'")
            if nb_path.name == "kaggle_train_infer_v1.ipynb":
                assert "--postproc" in joined, \
                    "kaggle_train_infer_v1.ipynb missing --postproc in Cell 6"
            print(f"    T10 {nb_path.name}: {len(nb['cells'])} cells, "
                  f"{len(files_dict)} embedded files, 0-drift OK")
    else:
        print("    T10 notebook-on-disk check skipped (standalone env)")
    # standalone materialized compat: exec one extracted module
    tmp = Path(tempfile.mkdtemp())
    root = tmp / "mat"
    for rel, content in src_files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf8")
    code = ("import sys; sys.path.insert(0, r'%s');"
            "sys.path.insert(0, r'%s');"
            "sys.path.insert(0, r'%s');"
            "from common.pq_metric import pq_score;"
            "from v1.augment_v1 import augment;"
            "from v1.infer_v1 import mask_wbf, make_row;"
            "print('standalone imports OK')"
            % (root / "ghani/task4/src",
               root / "ghani/task4/src/common",
               root / "ghani/task4/src/v1"))
    import subprocess
    r = subprocess.run([sys.executable, "-c", code],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
    print("    T10 standalone materialized import: OK")


# ---------------------------------------------------------------- main
def main():
    tests = [
        ("T1 pq parity+speed", t1_pq_parity_speed),
        ("T2 splits audit", t2_splits),
        ("T3 cache roundtrip", t3_cache_roundtrip),
        ("T4 augment invariants", t4_augment),
        ("T5 AST audit", t5_ast_audit),
        ("T6 tiny mask2former", t6_tiny_mask2former),
        ("T7 consensus", t7_consensus),
        ("T8 oof sweep", t8_oof_sweep),
        ("T9 submission e2e", t9_submission_e2e),
        ("T10 notebooks", t10_notebooks),
    ]
    only = set(sys.argv[1:])
    for name, fn in tests:
        tag = name.split()[0]
        if only and tag not in only:
            continue
        check(name, fn)
    npass = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n==== {npass}/{len(RESULTS)} PASS ====")
    for name, ok, info in RESULTS:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {info}")
    return 0 if npass == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
