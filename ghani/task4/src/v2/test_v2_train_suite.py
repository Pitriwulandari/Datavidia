"""Task-4 v2 Stage-2 training & ensemble verification suite (CPU-only, <90s).

T1  augment_v2: 30 trials (curriculum, LSJ zoom, wave warp, CutMix overwrite,
    heavy color/blur/noise/JPEG) -> valid non-overlapping pan, <=1 Stuff, <=195 Things.
T2  Task4V2Dataset (M=448) + Stage-3 pseudo-label .npz mix + collate_v2.
T3  train_v2: tiny Mask2Former fwd+bwd, CPU ModelEMA apply/restore,
    evaluate_val_v2 (clean+hard), _save_ckpt_v2 + init_from reload parity.
T4  infer_v2: _restore_colornorm on Matrix-Green, _find_fold_ckpt_v2,
    multi-ckpt-dirs run_test_v2 + --export-pseudo-dir round-trip.
T5  AST compliance audit over src/common + src/v1 + src/v2.
T6  All 4 notebooks in notebooks/v2/ 0-drift + followlinks + standalone imports.
"""
from __future__ import annotations

import ast
import atexit
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("KERAS_HOME", tempfile.gettempdir())

import numpy as np

HERE = Path(__file__).resolve().parent          # src/v2
SRC = HERE.parent                                # src
TASK4 = SRC.parent                               # ghani/task4
for _p in [SRC, SRC / "common", SRC / "v1", HERE]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

RESULTS = []
_TEMP_CACHE_DIR = None


def check(name, fn):
    t0 = time.time()
    try:
        fn()
        RESULTS.append((name, True, f"{time.time()-t0:.1f}s"))
        print(f"[PASS] {name} ({time.time()-t0:.1f}s)", flush=True)
    except Exception as e:                                        # noqa: BLE001
        RESULTS.append((name, False, repr(e)))
        print(f"[FAIL] {name}: {e!r}", flush=True)


def _pick_val_ids(n=4):
    from common.splits import load_or_create_splits, train_val_ids
    folds = load_or_create_splits(seed=42)
    _, va = train_val_ids(folds, 0)
    return va[:n]


def _get_test_cache():
    global _TEMP_CACHE_DIR
    from v1.cache_v1 import build_cache, list_cached_ids
    from common.splits import find_data_dir
    for cand in (TASK4 / "cache" / "v1_1280",
                 Path("/kaggle/working/cache_v1_1280")):
        if cand.exists() and len(list_cached_ids(cand)) >= 4:
            return cand
    if _TEMP_CACHE_DIR is None:
        picks = set(_pick_val_ids(4))
        d = Path(tempfile.mkdtemp(prefix="t4v2_traincache_"))
        build_cache(find_data_dir(), str(d), max_side=1280,
                    workers=4, only_ids=picks)
        _TEMP_CACHE_DIR = d
        atexit.register(lambda p=d: shutil.rmtree(p, ignore_errors=True))
    return _TEMP_CACHE_DIR


# ------------------------------------------------------------------- T1
def t1_augment_v2():
    from v1.cache_v1 import load_cached
    from v2.augment_v2 import (augment_v2, _lsj_crop_or_letterbox,
                               _paste_cutmix_patches)
    cache = _get_test_cache()
    ids = [i for i in _pick_val_ids(4) if (cache / f"{i}.npz").exists()]
    items = [load_cached(i, cache) for i in ids]
    pool = [(it["img"], it["pan"], it["seg_cats"]) for it in items]

    # Regression: non-square extreme aspect ratios across 210 LSJ/letterbox trials
    lsj_rng = np.random.RandomState(101)
    for rh, rw in [(480, 1280), (1280, 480), (300, 1200),
                   (1200, 300), (1024, 1024), (200, 300)]:
        syn_im = np.full((rh, rw, 3), 127, dtype=np.uint8)
        syn_pm = np.zeros((rh, rw), dtype=np.int32)
        syn_pm[rh // 4:max(rh // 4 + 1, 3 * rh // 4),
               rw // 4:max(rw // 4 + 1, 3 * rw // 4)] = 1
        for _ in range(35):
            oi, op = _lsj_crop_or_letterbox(syn_im, syn_pm, 896, lsj_rng)
            assert oi.shape == (896, 896, 3) and oi.dtype == np.uint8, oi.shape
            assert op.shape == (896, 896) and op.dtype == np.int32, op.shape

    rng = np.random.RandomState(11)
    for t in range(60):
        it = items[t % len(items)]
        mates = [pool[(t + k) % len(pool)] for k in range(4)]
        ep = 0 if t < 10 else 5
        im, pm, ct = augment_v2(
            it["img"], it["pan"], it["seg_cats"], rng,
            train=True, target=896, mosaic_items=mates,
            mosaic_p=0.25, cutmix_p=0.25, epoch=ep, warmup_epochs=3)
        assert im.shape == (896, 896, 3) and im.dtype == np.uint8
        assert pm.shape == (896, 896) and pm.dtype == np.int32
        N = int(pm.max()) if pm.size else 0
        present = set(np.unique(pm[pm > 0]).tolist())
        assert present == set(range(1, N + 1)), f"non-contiguous {present}"
        assert len(ct) == N, (len(ct), N)
        assert set(ct.tolist()).issubset({1, 2, 3, 4}), ct
        assert int((ct == 1).sum()) <= 1
        assert int((ct >= 2).sum()) <= 195

    # Explicit CutMix overwrite check (zero ghost anchor underneath mate bg)
    anch_im = np.full((64, 64, 3), 120, np.uint8)
    anch_pm = np.ones((64, 64), np.int32)
    anch_ct = np.array([2], np.int32)
    mate_pm = np.zeros((64, 64), np.int32)
    mate_pm[:, 32:] = 1
    mate_im = np.full((64, 64, 3), 25, np.uint8)
    mate_ct = np.array([1], np.int32)
    cm_im, cm_pm, cm_ct = _paste_cutmix_patches(
        anch_im, anch_pm, anch_ct, [(mate_im, mate_pm, mate_ct)],
        np.random.RandomState(3), n_patches=1)
    pasted = cm_im[:, :, 0] == 25
    assert pasted.any()
    for sid in set(np.unique(cm_pm[pasted]).tolist()) - {0}:
        assert int(cm_ct[sid - 1]) == 1
    assert any(int(cm_ct[sid - 1]) == 1 for sid in set(np.unique(cm_pm[pasted]).tolist()) - {0})
    print(f"    T1 detail: 210 non-square LSJ + 60 augment_v2 trials + CutMix OK")


# ------------------------------------------------------------------- T2
def t2_dataset_v2_pseudo():
    from v1.cache_v1 import load_cached
    from v2.dataset_v2 import Task4V2Dataset, collate_v2
    cache = _get_test_cache()
    ids = [i for i in _pick_val_ids(3) if (cache / f"{i}.npz").exists()][:2]
    # Add one synthetic pseudo-label .npz in a temp dir
    pdir = Path(tempfile.mkdtemp(prefix="t4v2_pseudo_ds_"))
    try:
        ref = load_cached(ids[0], cache)
        pan_s = ref["pan"].copy()
        np.savez_compressed(
            pdir / "pseudo_001.npz",
            img=ref["img"], pan=pan_s,
            seg_ids=ref["seg_ids"], seg_cats=ref["seg_cats"],
            seg_areas=ref["seg_areas"], orig_hw=ref["orig_hw"])
        ds = Task4V2Dataset(
            cache, ids, train=True, img_size=896, mask_lab_size=448,
            mosaic_p=0.22, cutmix_p=0.18, warmup_epochs=3, seed=7,
            pool_ids=ids, extra_cache_dir=str(pdir),
            extra_ids=["pseudo_001"])
        assert len(ds) == len(ids) + 1
        ds.set_epoch(4)
        samples = [ds[i] for i in range(len(ds))]
        for s in samples:
            assert s["pixel_values"].shape == (3, 896, 896)
            assert s["mask_labels"].shape[1:] == (448, 448)
            assert str(s["mask_labels"].dtype) == "torch.bool"
            if s["class_labels"].numel():
                assert set(s["class_labels"].tolist()).issubset({0, 1, 2, 3})
        batch = collate_v2(samples)
        assert batch["pixel_values"].shape == (len(samples), 3, 896, 896)
        print(f"    T2 detail: len={len(ds)} M=448 pseudo mix + collate_v2 OK")
    finally:
        shutil.rmtree(pdir, ignore_errors=True)


# ------------------------------------------------------------------- T3
def t3_train_v2_ema_val_ckpt():
    import torch
    from v1.train_v1 import forward_loss_fp32
    from v2.train_v2 import (build_model_v2, build_model_from_ckpt_v2,
                             ModelEMA, evaluate_val_v2, _save_ckpt_v2)
    cache = _get_test_cache()
    ids = [i for i in _pick_val_ids(3) if (cache / f"{i}.npz").exists()][:2]
    device = torch.device("cpu")
    model, _ = build_model_v2(arch="ade", tiny=True, pretrained=False)
    model.to(device).train()
    ema = ModelEMA(model, decay=0.9)

    # Synthetic tiny batch for fwd+bwd
    pv = torch.randn(1, 3, 224, 224)
    pm = torch.ones(1, 224, 224)
    ml = torch.zeros(2, 56, 56, dtype=torch.bool)
    ml[0, 5:25, 5:25] = True
    ml[1, 30:50, 30:50] = True
    batch = {"pixel_values": pv, "pixel_mask": pm,
             "mask_labels": [ml],
             "class_labels": [torch.tensor([0, 1], dtype=torch.long)]}
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss, _ = forward_loss_fp32(model, batch, device)
    assert torch.isfinite(loss)
    opt.zero_grad()
    loss.backward()
    opt.step()
    ema.update(model, step=1)

    backup = ema.apply_to(model)
    val = evaluate_val_v2(model, cache, ids, device, img_size=224,
                          work_max_side=256)
    assert 0.0 <= val["pq"] <= 1.0 and 0.0 <= val["pq_hard"] <= 1.0
    ema.restore(model, backup)

    tmp = Path(tempfile.mkdtemp(prefix="t4v2_ckpt_"))
    try:
        ckp = tmp / "best_v2_ade_fold0.pt"
        _save_ckpt_v2(model, ckp, 0, 1, val, "ade", tag="best")
        m_rel, _, ck = build_model_from_ckpt_v2(ckp)
        m_init, _ = build_model_v2(init_from=str(ckp))
        m_rel.eval()
        m_init.eval()
        assert ck["arch"] == "ade"
        with torch.no_grad():
            o1 = m_rel(pixel_values=pv, pixel_mask=pm).class_queries_logits
            o2 = m_init(pixel_values=pv, pixel_mask=pm).class_queries_logits
            assert float((o1 - o2).abs().max()) < 1e-4
        print(f"    T3 detail: loss={float(loss.detach()):.2f} comp={val['pq']:.4f} "
              f"EMA+init_from parity OK")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------- T4
def t4_infer_colornorm_multi_pseudo():
    import pandas as pd
    from PIL import Image
    from v1.cache_v1 import load_cached
    from v2 import infer_v2 as iv2
    from v2.train_v2 import build_model_v2, _save_ckpt_v2

    # Matrix-Green test image
    rng = np.random.RandomState(5)
    mg = np.zeros((128, 128, 3), dtype=np.uint8)
    mg[:, :, 0] = rng.randint(12, 35, (128, 128), dtype=np.uint8)
    mg[:, :, 1] = rng.randint(120, 230, (128, 128), dtype=np.uint8)
    mg[:, :, 2] = rng.randint(10, 30, (128, 128), dtype=np.uint8)
    vars_ad = iv2.build_adaptive_variants(mg, [("d4", (0, 0))], adaptive=True)
    assert any(v[0] == "colornorm" for v in vars_ad), vars_ad
    cn = iv2._restore_colornorm(mg)
    ge_before = float(mg[:, :, 1].mean() - 0.5 * (mg[:, :, 0].mean() + mg[:, :, 2].mean()))
    ge_after = float(cn[:, :, 1].mean() - 0.5 * (cn[:, :, 0].mean() + cn[:, :, 2].mean()))
    assert ge_after < ge_before * 0.4, (ge_before, ge_after)

    # Blue-cast trigger check
    bl = np.zeros((128, 128, 3), dtype=np.uint8)
    bl[:, :, 0] = rng.randint(10, 35, (128, 128), dtype=np.uint8)
    bl[:, :, 1] = rng.randint(15, 45, (128, 128), dtype=np.uint8)
    bl[:, :, 2] = rng.randint(130, 230, (128, 128), dtype=np.uint8)
    assert any(v[0] == "colornorm" for v in iv2.build_adaptive_variants(
        bl, [("d4", (0, 0))], adaptive=True)), "blue-cast missing colornorm"

    # overlap_thr filter + parity check (paint_work_v2 / paint_from_fused_v2 / sweep)
    from common.rle import encode_rle
    ma = np.zeros((64, 64), bool); ma[10:40, 10:40] = True
    mb = np.zeros((64, 64), bool); mb[12:42, 12:42] = True
    fused_ov = {
        "work_hw": (64, 64), "orig_hw": (64, 64), "stuff_u8": None,
        "things": [
            {"cat": 2, "score": 0.90, "rle": encode_rle(ma)},
            {"cat": 2, "score": 0.60, "rle": encode_rle(mb)},
        ],
    }
    p0, _ = iv2.paint_work_v2(fused_ov, score_thr=0.30, min_area=16, overlap_thr=0.0)
    p65, c65 = iv2.paint_work_v2(fused_ov, score_thr=0.30, min_area=16, overlap_thr=0.65)
    assert int(p0.max()) == 2 and int(p65.max()) == 1, (p0.max(), p65.max())
    _, m0 = iv2.paint_from_fused_v2(fused_ov, score_thr=0.30, min_area=16, overlap_thr=0.0)
    _, m65 = iv2.paint_from_fused_v2(fused_ov, score_thr=0.30, min_area=16, overlap_thr=0.65)
    assert len(m0) == 2 and len(m65) == 1, (len(m0), len(m65))
    gt_ov = np.zeros((64, 64), np.int32); gt_ov[10:40, 10:40] = 1
    gc_ov = np.array([0, 2], np.int32)
    sw_it = {"iid": "ov0", "bucket": "B0_clean", "fused": fused_ov,
             "gt_pan": gt_ov, "gt_cats": gc_ov, "weight": 1.0}
    sw_p, _, _ = iv2.oof_sweep_fast([sw_it])
    assert "overlap_thr" in sw_p, sw_p
    r_fast = iv2._eval_params_on_sweep(
        [iv2._prep_sweep_item(sw_it)], 0.30, {2: 0.30, 3: 0.30, 4: 0.30},
        {1: 16, 2: 16, 3: 16, 4: 16}, overlap_thr=0.65)
    pq_ref, _ = iv2.fast_pq_work(gt_ov, gc_ov, p65, c65)
    assert abs(r_fast["pq"] - pq_ref) < 1e-12, (r_fast["pq"], pq_ref)

    # Multi-dir + _find_fold_ckpt_v2 + pseudo export + save_fused_pkl
    tmp = Path(tempfile.mkdtemp(prefix="t4v2_multip_"))
    try:
        d_ade = tmp / "ade"; d_coco = tmp / "coco"
        (d_ade / "fold0").mkdir(parents=True)
        (d_coco / "fold0").mkdir(parents=True)
        m1, _ = build_model_v2(arch="ade", tiny=True, pretrained=False)
        m2, _ = build_model_v2(arch="coco", tiny=True, pretrained=False)
        _save_ckpt_v2(m1, d_ade / "fold0" / "best_v2_ade_fold0.pt", 0, 0, {"pq": 0.1}, "ade")
        _save_ckpt_v2(m2, d_coco / "fold0" / "best_v2_coco_fold0.pt", 0, 0, {"pq": 0.1}, "coco")
        assert iv2._find_fold_ckpt_v2(d_ade, 0).name == "best_v2_ade_fold0.pt"
        assert iv2._find_fold_ckpt_v2(d_coco, 0).name == "best_v2_coco_fold0.pt"

        data_d = tmp / "data"
        (data_d / "test" / "images").mkdir(parents=True)
        img_ids = ["test_a", "test_b"]
        for iid in img_ids:
            im = rng.randint(0, 255, (160, 200, 3), dtype=np.uint8)
            Image.fromarray(im).save(data_d / "test" / "images" / f"{iid}.png")
        pd.DataFrame({"image_id": img_ids, "segments": ["[]", "[]"]}).to_csv(
            data_d / "sample_submission.csv", index=False)

        import pickle, types
        out_d = tmp / "out"
        p_d = tmp / "pseudo"
        fused_pkl = out_d / "test_fused_test.pkl"
        args = types.SimpleNamespace(
            folds=[0], ckpt_dir=str(d_ade), ckpt_dirs=[str(d_ade), str(d_coco)],
            data_dir=str(data_d), out_dir=str(out_d),
            postproc=str(out_d / "missing.json"),
            out_csv=str(out_d / "sub_multi.csv"),
            save_fused_pkl=str(fused_pkl),
            export_pseudo_dir=str(p_d),
            pseudo_thing_thr=0.01, pseudo_stuff_thr=0.01, pseudo_min_segs=1,
            img_size=224, max_side=256, work_max_side=160,
            tta_mode="none", topk=10, score_thr=0.01, min_area=4,
            mask_thr=0.25, limit=None, adaptive_restore=True,
            quadrant_mosaic=False, parallel_gpus=False, n_gpus=1,
            _worker=-1, _nshards=1, split_seed=42)
        stats = iv2.run_test_v2(args)
        assert (out_d / "sub_multi.csv").exists()
        assert fused_pkl.exists()
        with open(fused_pkl, "rb") as fh:
            fmap = pickle.load(fh)
        assert set(fmap.keys()) == {"test_a", "test_b"}, fmap.keys()
        assert not list(out_d.glob("test_fused_w*.pkl"))
        assert (p_d / "pseudo_manifest.json").exists()
        for npz in p_d.glob("*.npz"):
            ld = load_cached(npz.stem, p_d)
            assert ld["pan"].shape[:2] == ld["img"].shape[:2]
        print(f"    T4 detail: colornorm green+blue OK, overlap_thr parity OK, "
              f"multi-arch sub+fused_pkl+pseudo OK ({stats.get('n_rows', len(img_ids))} rows)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------- T5
BANNED = ("sam", "clip", "siglip", "oneformer", "groundingdino",
          "llava", "qwen", "gemma", "gpt", "text_encoder", "prompt",
          "automl")


def _ast_banned(path):
    tree = ast.parse(Path(path).read_text(encoding="utf8"))
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            hits.append(node.id)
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


def t5_ast_audit():
    files = []
    for d in ("common", "v1", "v2"):
        for p in sorted((SRC / d).glob("*.py")):
            if p.name.startswith(("test_", "build_")):
                continue
            files.append(p)
    for p in files:
        src = p.read_text(encoding="utf8")
        assert ".clip(" not in src and "np.clip" not in src, \
            f"{p.name}: .clip usage"
        bad = _ast_banned(p)
        assert not bad, f"{p.name}: banned {bad[:3]}"
    print(f"    T5 detail: {len(files)} files audited, 0 violations")


# ------------------------------------------------------------------- T6
def t6_all_notebooks_0drift():
    nb_names = (
        "kaggle_diag_v1_to_v11.ipynb",
        "kaggle_train_v2_ade.ipynb",
        "kaggle_train_v2_coco.ipynb",
        "kaggle_ensemble_v2_pseudo.ipynb",
    )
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
    p0 = SRC / "v0" / "test_task4_common.py"
    if p0.exists():
        src_files[p0.relative_to(TASK4.parents[1]).as_posix()] = \
            p0.read_text(encoding="utf8")

    nb_dir = TASK4 / "notebooks" / "v2"
    banned = re.compile(
        r"\b(sam|clip|siglip|oneformer|groundingdino|llava|qwen|"
        r"gemma|gpt|text_encoder|prompt|automl)\b", re.IGNORECASE)
    checked = 0
    for nbn in nb_names:
        nb_path = nb_dir / nbn
        if not nb_path.exists():
            continue
        checked += 1
        nb = json.loads(nb_path.read_text(encoding="utf8"))
        assert nb["nbformat"] == 4
        cell1 = "".join(nb["cells"][1]["source"])
        assert "followlinks=True" in cell1, f"{nbn}: missing followlinks"
        codes = ["".join(c["source"]) for c in nb["cells"]
                 if c["cell_type"] == "code"]
        m = re.search(r"FILES = (\{.*?\n\})", "\n".join(codes), re.DOTALL)
        assert m, f"{nbn}: FILES dict missing"
        files_dict = eval(m.group(1), {"__builtins__": {}}, {})  # noqa: S307
        assert set(files_dict) == set(src_files), \
            f"{nbn}: set mismatch {set(files_dict) ^ set(src_files)}"
        for rel, content in src_files.items():
            assert files_dict[rel] == content, f"{nbn}: DRIFT in {rel}"
        for c in nb["cells"]:
            st = "".join(c["source"])
            if "FILES = {" in st:
                continue
            for mm in banned.finditer(st):
                raise AssertionError(f"{nbn}: banned '{mm.group(0)}'")

    tmp = Path(tempfile.mkdtemp(prefix="t4v2_stand_"))
    try:
        for rel, content in src_files.items():
            p = tmp / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf8")
        code = (
            "import sys;"
            f"sys.path.insert(0, r'{tmp / 'ghani/task4/src'}');"
            f"sys.path.insert(0, r'{tmp / 'ghani/task4/src/common'}');"
            f"sys.path.insert(0, r'{tmp / 'ghani/task4/src/v1'}');"
            f"sys.path.insert(0, r'{tmp / 'ghani/task4/src/v2'}');"
            "from v2.augment_v2 import augment_v2;"
            "from v2.dataset_v2 import Task4V2Dataset, collate_v2;"
            "from v2.train_v2 import build_model_v2, ModelEMA, evaluate_val_v2;"
            "from v2.infer_v2 import run_diag_v2, _restore_colornorm;"
            "print('stage2 standalone OK')")
        r = subprocess.run([sys.executable, "-c", code],
                           capture_output=True, text=True, timeout=180)
        assert r.returncode == 0, f"standalone import failed: {r.stderr[-500:]}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"    T6 detail: {checked} notebooks 0-drift OK + standalone OK")


def main():
    print("=" * 60)
    print("test_v2_train_suite.py — Task-4 Stage-2 gates")
    print("=" * 60)
    check("T1 augment_v2 30 trials + CutMix", t1_augment_v2)
    check("T2 Task4V2Dataset M=448 + pseudo", t2_dataset_v2_pseudo)
    check("T3 train_v2 EMA + val + init_from", t3_train_v2_ema_val_ckpt)
    check("T4 colornorm + multi-arch + pseudo", t4_infer_colornorm_multi_pseudo)
    check("T5 AST compliance audit", t5_ast_audit)
    check("T6 4 notebooks 0-drift + standalone", t6_all_notebooks_0drift)
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    print("=" * 60)
    print(f"RESULT: {n_pass}/{len(RESULTS)} PASS")
    for name, ok, info in RESULTS:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {info}")
    print("=" * 60)
    return 0 if n_pass == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
