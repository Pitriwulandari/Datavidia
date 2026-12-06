"""Task-4 v2 — fast inference engine + ablation diagnostics.

Modes:
  --mode diag-v1 : 6-bucket corrupted-val benchmark on fold0+fold1 OOF
                   ckpts -> per-bucket PQ_testproxy table, Ablations
                   A (retuned thresholds) / B (+adaptive restore) /
                   C (+quadrant mosaic), writes postproc_v1_1.json.
  --mode oof     : clean-val OOF PQ with the v2 fast engine.
  --mode test    : sharded test inference -> submission_v1_1.csv.

Speed tricks vs v1:
  * per-view batched GPU crop + single interpolate + single D2H transfer
  * work_max_side=640 candidates fused once, PQ evaluated on int arrays
    (fast_pq_work) instead of native-res RLE encode/decode
  * oof_sweep_fast coordinate ascent scores ~70 configs in seconds
  * --parallel-gpus shards images across T4s via subprocesses
  * --adaptive-restore adds bilateral-denoise / CLAHE-gamma views only
    when image statistics demand it
  * --quadrant-mosaic re-infers jittered 2x2 splits at T=896 per crop
    with a PER-PIXEL coverage map so fusion stays mathematically exact
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as Fn

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent
for _p in [_SRC, _SRC / "common", _HERE, _SRC / "v1"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from v1 import HF_TO_CAT, CAT_TO_HF                     # noqa: E402
from v1.infer_v1 import (                               # noqa: E402
    TTA_MODES, _work_hw, _find_fold_ckpt, _resolve_variants,
    letterbox_eval, load_image_like_cache, d4_apply, d4_invert,
    _prep_tensor, _small_mask, _iou_small,
    fuse_candidates_compact, paint_from_fused,
    labelmap_to_rle_cell, make_row, segs_to_cell, PQAcc, log)
from v1.train_v1 import build_model_from_ckpt          # noqa: E402
from v1.dataset_v1 import load_gt_map, default_cache_dir, default_data_dir  # noqa: E402
from v1.cache_v1 import load_cached, list_cached_ids   # noqa: E402
from common.splits import load_or_create_splits, train_val_ids  # noqa: E402
from common.rle import encode_rle, decode_rle          # noqa: E402
from common.pq_metric import pq_score                  # noqa: E402
from v2 import corrupt_val_v2 as cv2k                  # noqa: E402

T0 = time.time()
WORK_MAX_SIDE = 640
SWEEP_MAX_SIDE = 224


# ------------------------------------------------------- view transforms
def _norm_variant(v):
    """Accept ("d4",(k,f)) | ("denoise",(0,0)) | ("clahe",(0,0)) | ("colornorm",(0,0)) | (k,f)."""
    if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], str):
        return v[0], tuple(v[1])
    k, f = v
    return "d4", (int(k), int(f))


def _restore_denoise(img):
    return cv2.bilateralFilter(img, 9, 65, 30)


def _restore_clahe(img):
    """CLAHE on L channel (LAB) + gamma 0.65 brighten for dark images."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(np.uint8(np.minimum(np.maximum(
        lab[:, :, 0], 0), 255)))
    L = np.minimum(np.maximum(lab[:, :, 0] / 255.0, 0.0), 1.0)
    lab[:, :, 0] = 255.0 * np.power(L, 0.65)
    out = cv2.cvtColor(np.uint8(np.minimum(np.maximum(lab, 0), 255)),
                       cv2.COLOR_LAB2RGB)
    return out


def _restore_colornorm(img):
    """Neutralize extreme color casts via percentile stretch + best-ch CLAHE."""
    f = img.astype(np.float32)
    lo = np.percentile(f, 2.0, axis=(0, 1))
    hi = np.percentile(f, 98.0, axis=(0, 1))
    norm = np.minimum(np.maximum(
        (f - lo[None, None, :]) / np.maximum((hi - lo)[None, None, :], 12.0),
        0.0), 1.0) * 255.0
    stds = f.reshape(-1, 3).std(axis=0)
    best_ch = img[:, :, int(np.argmax(stds))]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray3 = np.repeat(clahe.apply(best_ch)[:, :, None], 3, axis=2).astype(
        np.float32)
    out = 0.55 * norm + 0.45 * gray3
    return np.uint8(np.minimum(np.maximum(out, 0.0), 255.0))


def _apply_view(img, kind, param):
    if kind == "d4":
        return d4_apply(img, param)
    if kind == "denoise":
        return _restore_denoise(img)
    if kind == "clahe":
        return _restore_clahe(img)
    if kind == "colornorm":
        return _restore_colornorm(img)
    raise ValueError(f"unknown view kind {kind!r}")


def build_adaptive_variants(img_c, base_variants, adaptive=False):
    """Return tagged variant list; appends restore views only if needed."""
    base = [_norm_variant(v) for v in base_variants]
    if not adaptive:
        return base
    small = cv2.resize(img_c, (256, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).astype(np.float32)
    bri = float(gray.mean())
    con = float(gray.std())
    sat = float(hsv[:, :, 1].mean())
    hp = float(np.std(gray - cv2.GaussianBlur(gray, (3, 3), 0)))
    r, g, b = (float(small[:, :, c].mean()) for c in (0, 1, 2))
    green_ex = g - 0.5 * (r + b)
    blue_ex = b - 0.5 * (r + g)
    rg = r / (g + 1e-6)
    out = list(base)
    if hp > 9.0:
        out.append(("denoise", (0, 0)))
    if bri < 75.0 or con < 40.0:
        out.append(("clahe", (0, 0)))
    if sat > 115.0 or green_ex > 15.0 or blue_ex > 15.0 \
            or rg < 0.72 or rg > 1.32:
        out.append(("colornorm", (0, 0)))
    return out


# ------------------------------------------------- fast candidate extract
@torch.no_grad()
def extract_candidates_fast(model, img_c, orig_hw, device, T=896,
                            variants=None, score_thr=0.05, mask_thr=0.35,
                            topk=200, min_area_native=6,
                            work_max_side=WORK_MAX_SIDE, view_offset=0):
    """Batched-GPU variant of v1.extract_candidates.

    Per view: letterbox -> forward -> GPU-side valid/topk select -> ONE
    batched interpolate of all selected query crops -> ONE D2H transfer.
    Returns cands [{cat,mask(bool Hw,Ww),score,view,cov_rect}].
    """
    H0, W0 = int(orig_hw[0]), int(orig_hw[1])
    Hw, Ww = _work_hw((H0, W0), work_max_side)
    min_area_w = max(1, int(round(min_area_native * (Hw * Ww)
                                  / max(1, H0 * W0))))
    if variants is None:
        variants = [("d4", v) for v in TTA_MODES["rot4"]]
    variants = [_norm_variant(v) for v in variants]
    cands = []
    amp = device.type == "cuda"
    for vi, (kind, param) in enumerate(variants):
        im_v = _apply_view(img_c, kind, param)
        canvas, (y0, x0, nHv, nWv) = letterbox_eval(im_v, T)
        pv = _prep_tensor(canvas, device)
        pm = torch.ones(1, T, T, device=device)
        with torch.autocast(device_type="cuda" if amp else "cpu",
                            dtype=torch.float16, enabled=amp):
            out = model(pixel_values=pv, pixel_mask=pm)
        cls_logits = out.class_queries_logits[0].float()
        msk_prob = torch.sigmoid(out.masks_queries_logits[0].float())
        cls_prob = torch.softmax(cls_logits, dim=-1)
        n_labels = cls_prob.shape[-1] - 1
        h, w = msk_prob.shape[-2:]
        best_cls = cls_prob[:, :n_labels].argmax(-1)
        best_prob = cls_prob.gather(1, best_cls[:, None]).squeeze(1)
        valid = (best_prob >= score_thr) & (best_cls < n_labels)
        pre = best_prob * msk_prob.flatten(1).amax(1)
        pre = torch.where(valid, pre, torch.full_like(pre, -1.0))
        k = min(topk, int(valid.sum().item()))
        if k <= 0:
            continue
        sel = torch.topk(pre, k).indices
        # content box in logit coords (same letterbox mapping as v1)
        sy, sx = h / T, w / T
        y0l, x0l = int(round(y0 * sy)), int(round(x0 * sx))
        nHl = max(1, int(round(nHv * sy)))
        nWl = max(1, int(round(nWv * sx)))
        y0l = min(y0l, h - 1); x0l = min(x0l, w - 1)
        nHl = min(nHl, h - y0l); nWl = min(nWl, w - x0l)
        crops = msk_prob[sel][:, y0l:y0l + nHl, x0l:x0l + nWl]  # (K,nHl,nWl)
        up = Fn.interpolate(
            crops[:, None], size=(nHv, nWv),
            mode="bilinear", align_corners=False)[:, 0]      # (K,nHv,nWv)
        up_np = up.cpu().numpy()                             # ONE transfer
        sel_l = sel.tolist()
        for ki, qi in enumerate(sel_l):
            qi = int(qi)
            hf_id = int(best_cls[qi])
            cat = HF_TO_CAT.get(hf_id)
            if cat is None:
                continue
            cprob = float(best_prob[qi])
            mv = up_np[ki] > mask_thr
            if not mv.any():
                continue
            score = cprob * float(up_np[ki][mv].mean())
            if score < score_thr:
                continue
            mvar = mv.astype(np.uint8)
            minv = d4_invert(mvar, param,
                             (im_v.shape[0], im_v.shape[1]))
            if minv.shape[:2] == (Hw, Ww):
                mwork = minv.astype(bool)
            else:
                mwork = cv2.resize(minv.astype(np.uint8), (Ww, Hw),
                                   interpolation=cv2.INTER_NEAREST
                                   ).astype(bool)
            if int(mwork.sum()) < min_area_w:
                continue
            cands.append({"cat": cat, "mask": mwork,
                          "score": float(score),
                          "view": view_offset + vi,
                          "cov_rect": None,
                          "orig_hw": (H0, W0)})
    return cands


# --------------------------------------------------- mosaic / quadrant
def detect_mosaic_splits(img):
    """Detect jittered 2x2 mosaic seams via row/col diff profiles.

    Returns (is_mosaic, x_split, y_split, ratio)."""
    H, W = img.shape[:2]
    if not (0.85 <= H / max(1, W) <= 1.18 and min(H, W) >= 512):
        return False, W // 2, H // 2, 0.0
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    vx = np.abs(g[:, 1:] - g[:, :-1]).mean(axis=0)      # len W-1
    hy = np.abs(g[1:, :] - g[:-1, :]).mean(axis=1)      # len H-1
    # align vx index x to boundary between x and x+1 -> use as split
    q0, q1 = W // 4, 3 * W // 4
    if q1 - q0 < 8:
        return False, W // 2, H // 2, 0.0
    seg = vx[q0:q1]
    xi = q0 + int(np.argmax(seg))
    vx_ratio = float(vx[xi] / (np.median(vx[q0:q1]) + 1e-6))
    p0, p1 = H // 4, 3 * H // 4
    segy = hy[p0:p1]
    yi = p0 + int(np.argmax(segy))
    hy_ratio = float(hy[yi] / (np.median(hy[p0:p1]) + 1e-6))
    ratio = max(vx_ratio, hy_ratio)
    xs = min(max(1, int(xi) + 1), W - 1)
    ys = min(max(1, int(yi) + 1), H - 1)
    return (ratio >= 2.2), xs, ys, ratio


def _quadrant_boxes(Hc, Wc, x_sp, y_sp):
    """Return [(qi, x0, y0, x1, y1)] skipping sub-64px slivers."""
    raw = [(0, 0, x_sp, y_sp), (x_sp, 0, Wc, y_sp),
           (0, y_sp, x_sp, Hc), (x_sp, y_sp, Wc, Hc)]
    out = []
    for qi, (x0, y0, x1, y1) in enumerate(raw):
        if (x1 - x0) >= 64 and (y1 - y0) >= 64:
            out.append((qi, int(x0), int(y0), int(x1), int(y1)))
    return out


def quadrant_view_specs(img_hw, work_hw, x_sp, y_sp, view_offset=1000,
                        model_id=None):
    """Coverage rects in work coords for every quadrant pass executed."""
    Hc, Wc = int(img_hw[0]), int(img_hw[1])
    Hw, Ww = int(work_hw[0]), int(work_hw[1])
    specs = []
    for qi, x0, y0, x1, y1 in _quadrant_boxes(Hc, Wc, x_sp, y_sp):
        qx0 = int(round(x0 / max(1, Wc) * Ww))
        qy0 = int(round(y0 / max(1, Hc) * Hw))
        qx1 = int(round(x1 / max(1, Wc) * Ww))
        qy1 = int(round(y1 / max(1, Hc) * Hw))
        specs.append((model_id, view_offset + qi, (qx0, qy0, qx1, qy1)))
    return specs


def extract_quadrant_candidates(model, img_c, orig_hw, device,
                                x_sp, y_sp, T=896, score_thr=0.05,
                                mask_thr=0.35, topk=200,
                                work_max_side=WORK_MAX_SIDE,
                                view_offset=100):
    """Run unrotated T=896 inference on each mosaic quadrant crop and map
    masks back onto the full work-res canvas with coverage rects."""
    Hc, Wc = img_c.shape[:2]
    H0, W0 = int(orig_hw[0]), int(orig_hw[1])
    Hw, Ww = _work_hw((H0, W0), work_max_side)
    all_cands = []
    for qi, x0, y0, x1, y1 in _quadrant_boxes(Hc, Wc, x_sp, y_sp):
        cw, ch = x1 - x0, y1 - y0
        crop = img_c[y0:y1, x0:x1]
        # crop's own orig dims ~ proportional to full orig
        co_h = max(1, int(round(ch * H0 / max(1, Hc))))
        co_w = max(1, int(round(cw * W0 / max(1, Wc))))
        qc = extract_candidates_fast(
            model, crop, (co_h, co_w), device, T=T,
            variants=[("d4", (0, 0))], score_thr=score_thr,
            mask_thr=mask_thr, topk=topk,
            work_max_side=work_max_side, view_offset=view_offset + qi * 16)
        # work-rect of this quadrant on the full canvas
        qx0 = int(round(x0 / Wc * Ww)); qy0 = int(round(y0 / Hc * Hw))
        qx1 = int(round(x1 / Wc * Ww)); qy1 = int(round(y1 / Hc * Hw))
        qw, qh = max(1, qx1 - qx0), max(1, qy1 - qy0)
        for c in qc:
            m = c["mask"]
            if m.shape[:2] != (qh, qw):
                m = cv2.resize(m.astype(np.uint8), (qw, qh),
                               interpolation=cv2.INTER_NEAREST).astype(bool)
            full = np.zeros((Hw, Ww), dtype=bool)
            full[qy0:qy0 + qh, qx0:qx0 + qw] = m
            c["mask"] = full
            c["view"] = view_offset + qi
            c["cov_rect"] = (qx0, qy0, qx1, qy1)
            c["orig_hw"] = (H0, W0)
            all_cands.append(c)
    return all_cands


# ------------------------------------------------- coverage-aware fusion
def _view_covs(cands, view_specs=None):
    """Unique ((model, view) -> cov_rect) including 0-detection views."""
    seen = {}
    if view_specs:
        for mid, vid, rect in view_specs:
            seen[(mid, vid)] = rect
    for c in cands:
        v = c.get("view")
        if v is None:
            continue
        key = (c.get("model"), v)
        if key not in seen:
            seen[key] = c.get("cov_rect")
    return seen


def _cov_map(cands, Hw, Ww, view_specs=None):
    """Per-pixel count of views covering each pixel (global=+1 everywhere,
    quadrant rects +1 inside)."""
    covs = _view_covs(cands, view_specs=view_specs)
    n_full = sum(1 for r in covs.values() if r is None)
    m = np.full((Hw, Ww), float(n_full), dtype=np.float32)
    for r in covs.values():
        if r is None:
            continue
        x0, y0, x1, y1 = (int(v) for v in r)
        x0 = max(0, x0); y0 = max(0, y0)
        x1 = min(Ww, x1); y1 = min(Hw, y1)
        if x1 > x0 and y1 > y0:
            m[y0:y1, x0:x1] += 1.0
    return m, covs


def _small_mask_v2(mask, max_dim=256):
    h, w = mask.shape
    if max(h, w) <= max_dim:
        return mask.astype(bool)
    sc = max_dim / max(h, w)
    nh, nw = max(1, int(round(h * sc))), max(1, int(round(w * sc)))
    return cv2.resize(mask.astype(np.uint8), (nw, nh),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


def fuse_candidates_v2(cands, orig_hw=None, iou_thr=0.40, view_specs=None):
    """Coverage-aware fusion -> fused_obj {work_hw,orig_hw,stuff_u8,things}.

    Thing cluster score denominator = #views whose coverage contains the
    cluster centroid (global views count everywhere; quadrant views only
    inside their rect) — mathematically exact for arbitrary crops.
    Stuff prob = per-pixel score sum / per-pixel coverage count.
    """
    if not cands:
        hw = tuple(int(x) for x in orig_hw) if orig_hw else (0, 0)
        return {"work_hw": hw, "orig_hw": hw, "stuff_u8": None,
                "things": []}
    Hw, Ww = cands[0]["mask"].shape[:2]
    if orig_hw is not None:
        H0, W0 = int(orig_hw[0]), int(orig_hw[1])
    else:
        ohw = cands[0].get("orig_hw")
        H0, W0 = (int(ohw[0]), int(ohw[1])) if ohw else (Hw, Ww)

    cov_map, covs = _cov_map(cands, Hw, Ww, view_specs=view_specs)
    cov_safe = np.maximum(cov_map, 1.0)

    stuff_acc = np.zeros((Hw, Ww), dtype=np.float32)
    has_stuff = False
    things = []
    for c in cands:
        m = c["mask"]
        if m.shape[:2] != (Hw, Ww):
            m = cv2.resize(m.astype(np.uint8), (Ww, Hw),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
        cat = int(c["cat"]); sc = float(c["score"])
        if cat == 1:
            has_stuff = True
            stuff_acc[m] += sc
        elif cat in (2, 3, 4):
            things.append({"cat": cat, "mask": m, "score": sc,
                           "model": c.get("model"), "view": c.get("view"),
                           "small": _small_mask_v2(m)})

    stuff_u8 = None
    if has_stuff:
        stuff_prob = np.minimum(np.maximum(stuff_acc / cov_safe, 0.0), 1.0)
        stuff_u8 = np.round(stuff_prob * 255.0).astype(np.uint8)

    def _covers(rect, cy, cx):
        if rect is None:
            return True
        x0, y0, x1, y1 = rect
        return x0 <= cx < x1 and y0 <= cy < y1

    things.sort(key=lambda c: -c["score"])
    clusters = []
    for c in things:
        vkey = (c["model"], c["view"]) if c["view"] is not None else None
        placed = False
        for cl in clusters:
            if cl["cat"] != c["cat"]:
                continue
            if vkey is not None and vkey in cl["views"]:
                continue
            for m in cl["members"]:
                if _iou_small(c["small"], m["small"]) > iou_thr:
                    cl["members"].append(c)
                    if vkey is not None:
                        cl["views"].add(vkey)
                    placed = True
                    break
            if placed:
                break
        if not placed:
            vset = {vkey} if vkey is not None else set()
            clusters.append({"cat": c["cat"], "members": [c],
                             "views": vset})

    fused_things = []
    for cl in clusters:
        mem = cl["members"]
        w = np.array([m["score"] for m in mem], dtype=np.float64)
        wsum = float(w.sum())
        if wsum <= 0:
            continue
        w /= wsum
        acc = np.zeros((Hw, Ww), dtype=np.float32)
        for wi, m in zip(w, mem):
            acc[m["mask"]] += float(wi)
        fmask = acc > 0.5
        if not fmask.any():
            continue
        ys, xs = np.nonzero(fmask)
        cy, cx = float(ys.mean()), float(xs.mean())
        denom = float(sum(1 for r in covs.values() if _covers(r, cy, cx)))
        denom = max(1.0, denom)
        cons_score = min(1.0, sum(float(m["score"]) for m in mem) / denom)
        fused_things.append({"cat": int(cl["cat"]),
                             "score": float(cons_score),
                             "rle": encode_rle(fmask)})
    fused_things.sort(key=lambda s: -s["score"])
    return {"work_hw": (Hw, Ww), "orig_hw": (H0, W0),
            "stuff_u8": stuff_u8, "things": fused_things}


def paint_work_v2(fused_obj, score_thr=0.30, min_area=8, max_segs=200,
                  stuff_thr=None, class_score_thr=None,
                  class_min_area=None, scale=1.0, overlap_thr=0.0):
    """Paint fused obj at WORK res -> (pan_w int32, cats_by_id int32).

    cats_by_id[i] = competition cat of segment id i (index 0 unused).
    `scale` downsizes masks+map for the fast sweep (INTER_NEAREST).
    """
    Hw, Ww = fused_obj["work_hw"]
    if Hw == 0 or Ww == 0:
        return np.zeros((0, 0), np.int32), np.zeros(1, np.int32)
    ohw = fused_obj.get("orig_hw", (Hw, Ww))
    H0, W0 = int(ohw[0]), int(ohw[1])
    st_thr, s_thr, a_thr = _resolve_thresholds_v2(
        score_thr, min_area, stuff_thr, class_score_thr, class_min_area)
    ov_thr = float(overlap_thr)
    if scale != 1.0:
        Sh, Sw = max(1, int(round(Hw * scale))), max(1, int(round(Ww * scale)))
    else:
        Sh, Sw = Hw, Ww
    area_scale = (H0 * W0) / float(max(1, Sh * Sw))

    pan = np.zeros((Sh, Sw), dtype=np.int32)
    id_meta = {}
    next_id = 1
    has_stuff = fused_obj.get("stuff_u8") is not None
    max_things = max(0, max_segs - 1) if has_stuff else max_segs

    things = sorted(fused_obj.get("things", []), key=lambda s: -s["score"])
    n_things = 0
    for t in things:
        if n_things >= max_things:
            break
        cat = int(t["cat"]); sc = float(t["score"])
        if sc < s_thr.get(cat, score_thr):
            continue
        if "mask" in t:
            fm = np.asarray(t["mask"], dtype=bool)
        else:
            fm = decode_rle({"size": list(fused_obj["work_hw"]),
                             "counts": t["rle"]})
        if scale != 1.0:
            fm = cv2.resize(fm.astype(np.uint8), (Sw, Sh),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
        orig_a = int(fm.sum())
        if orig_a == 0:
            continue
        keep = fm & (pan == 0)
        ka = int(keep.sum())
        if ka == 0:
            continue
        if ov_thr > 0.0 and (ka / float(orig_a)) < ov_thr:
            continue
        est = ka * area_scale
        if est < 0.8 * a_thr.get(cat, min_area):
            continue
        pan[keep] = next_id
        id_meta[next_id] = (cat, sc)
        next_id += 1
        n_things += 1

    if has_stuff and len(id_meta) < max_segs:
        su = fused_obj["stuff_u8"]
        if scale != 1.0:
            su = cv2.resize(su, (Sw, Sh),
                            interpolation=cv2.INTER_NEAREST)
        prob = su.astype(np.float32) / 255.0
        sk = (prob >= st_thr - 1e-6) & (pan == 0)
        if sk.any() and int(sk.sum()) * area_scale >= 0.8 * a_thr.get(1, min_area):
            pan[sk] = next_id
            id_meta[next_id] = (1, float(prob[sk].mean()))
            next_id += 1

    cats = np.zeros(next_id, dtype=np.int32)
    for sid, (cat, _) in id_meta.items():
        cats[sid] = cat
    return pan.astype(np.int32), cats


def paint_from_fused_v2(fused_obj, score_thr=0.30, min_area=8, max_segs=200,
                        stuff_thr=None, class_score_thr=None,
                        class_min_area=None, overlap_thr=0.0):
    """Paint fused Things (overlap-filtered) + Stuff at work res -> native."""
    Hw, Ww = fused_obj["work_hw"]
    H0, W0 = fused_obj["orig_hw"]
    if Hw == 0 or Ww == 0:
        return np.zeros((0, 0), dtype=np.int32), {}

    st_thr, s_thr, a_thr = _resolve_thresholds_v2(
        score_thr, min_area, stuff_thr, class_score_thr, class_min_area)
    ov_thr = float(overlap_thr)
    area_scale = (H0 * W0) / float(max(1, Hw * Ww))
    pan_w = np.zeros((Hw, Ww), dtype=np.int32)
    id_meta = {}
    next_id = 1
    has_stuff_u8 = fused_obj.get("stuff_u8") is not None
    max_things = max(0, max_segs - 1) if has_stuff_u8 else max_segs

    things = sorted(fused_obj.get("things", []), key=lambda s: -s["score"])
    n_things = 0
    for t in things:
        if n_things >= max_things:
            break
        cat = int(t["cat"])
        sc = float(t["score"])
        if sc < s_thr.get(cat, score_thr):
            continue
        fmask = decode_rle({"size": [Hw, Ww], "counts": t["rle"]})
        orig_a = int(fmask.sum())
        if orig_a == 0:
            continue
        keep = fmask & (pan_w == 0)
        ka = int(keep.sum())
        if ka == 0:
            continue
        if ov_thr > 0.0 and (ka / float(orig_a)) < ov_thr:
            continue
        if ka * area_scale < 0.8 * a_thr.get(cat, min_area):
            continue
        pan_w[keep] = next_id
        id_meta[next_id] = (cat, sc)
        next_id += 1
        n_things += 1

    if has_stuff_u8 and len(id_meta) < max_segs:
        stuff_prob = fused_obj["stuff_u8"].astype(np.float32) / 255.0
        stuff_keep = (stuff_prob >= st_thr - 1e-6) & (pan_w == 0)
        if stuff_keep.any() and int(stuff_keep.sum()) * area_scale >= \
                0.8 * a_thr.get(1, min_area):
            pan_w[stuff_keep] = next_id
            id_meta[next_id] = (1, float(stuff_prob[stuff_keep].mean()))

    if (Hw, Ww) != (H0, W0):
        pan_nat = cv2.resize(pan_w, (W0, H0), interpolation=cv2.INTER_NEAREST)
    else:
        pan_nat = pan_w
    return pan_nat.astype(np.int32), id_meta


def _resolve_thresholds_v2(score_thr=0.30, min_area=8, stuff_thr=None,
                           class_score_thr=None, class_min_area=None):
    st_thr = float(score_thr if stuff_thr is None else stuff_thr)
    s_thr = {2: float(score_thr), 3: float(score_thr), 4: float(score_thr)}
    if class_score_thr:
        for k, v in class_score_thr.items():
            s_thr[int(k)] = float(v)
    a_thr = {1: int(min_area), 2: int(min_area),
             3: int(min_area), 4: int(min_area)}
    if class_min_area:
        for k, v in class_min_area.items():
            a_thr[int(k)] = int(v)
    return st_thr, s_thr, a_thr


# ------------------------------------------------------------- fast PQ
def fast_pq_work(gt_pan, gt_cats, pr_pan, pr_cats):
    """Exact PQ on int32 label maps — equivalent to pq_score(strict=True).

    gt_pan/pr_pan: (H,W) int32 ids 1..N (0=bg, non-overlapping).
    gt_cats/pr_cats: int32 array indexed by seg id (index 0 unused/0).
    Returns (pq, per_class dict) — same aggregation as PQAcc.result.
    """
    gt_pan = np.asarray(gt_pan, dtype=np.int64)
    pr_pan = np.asarray(pr_pan, dtype=np.int64)
    gt_cats = np.asarray(gt_cats, dtype=np.int64)
    pr_cats = np.asarray(pr_cats, dtype=np.int64)
    H, W = gt_pan.shape
    if pr_pan.shape != (H, W):
        pr_pan = cv2.resize(pr_pan.astype(np.float32), (W, H),
                            interpolation=cv2.INTER_NEAREST).astype(np.int64)
    gt_cat = gt_cats[np.minimum(gt_pan, len(gt_cats) - 1)]
    pr_cat = pr_cats[np.minimum(pr_pan, len(pr_cats) - 1)]
    Np_max = int(pr_pan.max()) if pr_pan.size else 0
    Ng_max = int(gt_pan.max()) if gt_pan.size else 0

    iou_sum = {c: 0.0 for c in (1, 2, 3, 4)}
    tp = {c: 0 for c in (1, 2, 3, 4)}
    fp = {c: 0 for c in (1, 2, 3, 4)}
    fn = {c: 0 for c in (1, 2, 3, 4)}
    gp = {c: 0 for c in (1, 2, 3, 4)}
    pp = {c: 0 for c in (1, 2, 3, 4)}

    for c in (1, 2, 3, 4):
        gm = gt_cat == c
        pm = pr_cat == c
        g_ids = np.flatnonzero(gt_cats == c)
        p_ids = np.flatnonzero(pr_cats == c)
        g_ids = g_ids[g_ids <= Ng_max]
        p_ids = p_ids[p_ids <= Np_max]
        gp[c] = int(g_ids.size)
        pp[c] = int(p_ids.size)
        if g_ids.size == 0 and p_ids.size == 0:
            continue
        if g_ids.size == 0 or p_ids.size == 0:
            fn[c] = gp[c]; fp[c] = pp[c]
            continue
        both = gm & pm
        # areas per id (restricted to class-c pixels)
        ag = np.bincount(gt_pan[gm].ravel(), minlength=Ng_max + 1)[1:]
        ap = np.bincount(pr_pan[pm].ravel(), minlength=Np_max + 1)[1:]
        ag_c = ag[g_ids - 1].astype(np.float64)
        ap_c = ap[p_ids - 1].astype(np.float64)
        inter = np.zeros((g_ids.size, p_ids.size), dtype=np.float64)
        if both.any():
            code = gt_pan[both] * (Np_max + 1) + pr_pan[both]
            cnt = np.bincount(code.ravel(),
                              minlength=(Ng_max + 1) * (Np_max + 1))
            mat = cnt.reshape(Ng_max + 1, Np_max + 1)
            inter = mat[np.ix_(g_ids, p_ids)].astype(np.float64)
        union = ag_c[:, None] + ap_c[None, :] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        match = iou > 0.5
        if match.any():
            ys, xs = np.nonzero(match)
            vals = iou[ys, xs]
            order = np.argsort(-vals, kind="stable")
            used_g = np.zeros(g_ids.size, bool)
            used_p = np.zeros(p_ids.size, bool)
            for oi in order.tolist():
                a, b = int(ys[oi]), int(xs[oi])
                if used_g[a] or used_p[b]:
                    continue
                used_g[a] = True; used_p[b] = True
                tp[c] += 1
                iou_sum[c] += float(vals[oi])
        matched_g = int(used_g.sum()) if match.any() else 0
        matched_p = int(used_p.sum()) if match.any() else 0
        fn[c] = gp[c] - matched_g
        fp[c] = pp[c] - matched_p

    per_class = {}
    vals = []
    for c in (1, 2, 3, 4):
        den = tp[c] + 0.5 * fp[c] + 0.5 * fn[c]
        pq = iou_sum[c] / den if den > 0 else 0.0
        per_class[c] = {"PQ": float(pq), "TP": int(tp[c]),
                        "FP": int(fp[c]), "FN": int(fn[c])}
        if gp[c] > 0 or pp[c] > 0:
            vals.append(pq)
    return (float(np.mean(vals)) if vals else 1.0), per_class


# ------------------------------------------------------------- sweep
def _prep_sweep_item(item, sweep_max_side=SWEEP_MAX_SIDE):
    """Downsample fused_obj + gt to sweep res once; cache on item."""
    if "_sweep" in item:
        return item["_sweep"]
    fused = item["fused"]
    Hw, Ww = fused["work_hw"]
    sc = min(1.0, sweep_max_side / max(Hw, Ww))
    Sh, Sw = max(1, int(round(Hw * sc))), max(1, int(round(Ww * sc)))
    # position-based rep: flat pixel indices per thing (cheap paint)
    things = []
    for t in fused.get("things", []):
        fm = decode_rle({"size": list(fused["work_hw"]),
                         "counts": t["rle"]})
        if (Sh, Sw) != (Hw, Ww):
            fm = cv2.resize(fm.astype(np.uint8), (Sw, Sh),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
        things.append({"cat": int(t["cat"]), "score": float(t["score"]),
                       "pos": np.flatnonzero(fm.ravel()),
                       "area": int(fm.sum())})
    things.sort(key=lambda t: -t["score"])
    su = fused.get("stuff_u8")
    stuff_prob = None
    stuff_pos = None
    if su is not None:
        if (Sh, Sw) != (Hw, Ww):
            su = cv2.resize(su, (Sw, Sh), interpolation=cv2.INTER_NEAREST)
        stuff_prob = su.astype(np.float32) / 255.0
        stuff_pos = np.flatnonzero(
            (stuff_prob >= STUFF_GRID[0] - 1e-6).ravel())
    gt_pan = item["gt_pan"]
    gt_cats = item["gt_cats"]
    if gt_pan.shape[:2] != (Sh, Sw):
        gt_pan = cv2.resize(gt_pan.astype(np.float32), (Sw, Sh),
                            interpolation=cv2.INTER_NEAREST).astype(np.int32)
        gt_pan, gt_cats = _reindex_small(gt_pan, gt_cats)
    # precomputed GT-side info (constant across all sweep configs)
    gt_cat = gt_cats[np.minimum(gt_pan, len(gt_cats) - 1)].astype(np.int8)
    Ng = int(gt_pan.max()) if gt_pan.size else 0
    gt_flat = gt_pan.ravel()
    gt_info = {}
    for c in (1, 2, 3, 4):
        gm = gt_cat == c
        g_ids = np.flatnonzero(gt_cats == c)
        g_ids = g_ids[g_ids <= Ng]
        ag = np.bincount(gt_pan[gm].ravel(),
                         minlength=Ng + 1)[1:].astype(np.float64)
        gt_info[c] = (gm, g_ids, ag[g_ids - 1] if g_ids.size else
                      np.zeros(0))
    for t in things:
        _, g_ids_c, _ = gt_info[t["cat"]]
        col = None
        if g_ids_c.size > 0 and t["pos"].size > 0:
            nz = gt_flat[t["pos"]]
            nz = nz[nz > 0]
            if nz.size:
                c_vec = np.bincount(nz, minlength=Ng + 1)[g_ids_c]
                if c_vec.any():
                    col = c_vec
        t["gt_col"] = col
    ohw = fused.get("orig_hw", (Hw, Ww))
    H0, W0 = int(ohw[0]), int(ohw[1])
    area_scale = (H0 * W0) / float(max(1, Sh * Sw))
    occ_buf = np.zeros(Sh * Sw, dtype=bool)
    for t in things:
        pos = t["pos"]
        t["max_area_nat"] = float(pos.size) * area_scale
        if pos.size == 0:
            t["can_occlude"] = False
        else:
            t["can_occlude"] = bool(occ_buf[pos].any())
            occ_buf[pos] = True
    occ_buf.fill(False)
    item["_sweep"] = {"things": things, "stuff_u8": su,
                      "stuff_prob": stuff_prob, "stuff_pos": stuff_pos,
                      "gt_pan": gt_pan, "gt_cats": gt_cats,
                      "gt_flat": gt_flat, "Ng": Ng,
                      "gt_cat": gt_cat, "gt_info": gt_info,
                      "stuff_cache": {},
                      "eval_cache": {},
                      "occ_buf": occ_buf,
                      "hw": (Sh, Sw),
                      "area_scale": area_scale,
                      "weight": float(item.get("weight", 1.0))}
    return item["_sweep"]


def _paint_prepped_fast(it, stuff_thr, s_thr, a_thr):
    """Position-based paint at sweep res -> (pan int32, cats_by_id)."""
    Sh, Sw = it["hw"]
    N = Sh * Sw
    pan = np.zeros(N, np.int32)
    occ = np.zeros(N, bool)
    cats = [0]
    next_id = 1
    n_things = 0
    has_stuff = it["stuff_prob"] is not None
    max_things = 199 if has_stuff else 200
    area_scale = it["area_scale"]
    for t in it["things"]:
        if n_things >= max_things:
            break
        cat = t["cat"]
        if t["score"] < s_thr.get(cat, 0.30):
            continue
        pos = t["pos"]
        if pos.size == 0:
            continue
        free = ~occ[pos]
        if not free.any():
            continue
        keep = pos[free]
        if int(keep.size) * area_scale < 0.8 * a_thr.get(cat, 8):
            continue
        pan[keep] = next_id
        occ[keep] = True
        cats.append(cat)
        next_id += 1
        n_things += 1
    if has_stuff and next_id <= 200:
        sp = it["stuff_prob"].ravel()
        spos = it["stuff_pos"]
        if spos.size:
            vals = sp[spos]
            ok = vals >= stuff_thr - 1e-6
            cand = spos[ok]
            free = ~occ[cand]
            keep = cand[free]
            if keep.size and int(keep.size) * area_scale >= \
                    0.8 * a_thr.get(1, 8):
                pan[keep] = next_id
                cats.append(1)
                next_id += 1
    pan = pan.reshape(Sh, Sw)
    cats_arr = np.zeros(next_id, np.int32)
    cats_arr[1:] = np.asarray(cats[1:], np.int32)
    return pan, cats_arr


def _paint_segs_fast(it, stuff_thr, s_thr, a_thr, overlap_thr=0.0):
    """Position-based paint -> list of (cat, kept_flat_pos). No pan map."""
    Sh, Sw = it["hw"]
    N = Sh * Sw
    occ = it.get("occ_buf")
    if occ is None or occ.size != N:
        occ = np.zeros(N, bool)
    else:
        occ.fill(False)
    segs = []
    area_scale = it["area_scale"]
    ov_thr = float(overlap_thr)
    has_stuff = it["stuff_prob"] is not None
    max_things = 199 if has_stuff else 200
    n_things = 0
    for t in it["things"]:
        if n_things >= max_things:
            break
        cat = t["cat"]
        if t["score"] < s_thr.get(cat, 0.30):
            continue
        pos = t["pos"]
        if pos.size == 0:
            continue
        keep = pos[~occ[pos]]
        if keep.size == 0:
            continue
        if ov_thr > 0.0 and (keep.size / float(pos.size)) < ov_thr:
            continue
        if int(keep.size) * area_scale < 0.8 * a_thr.get(cat, 8):
            continue
        occ[keep] = True
        segs.append((cat, keep))
        n_things += 1
    if has_stuff and n_things < 200:
        sp = it["stuff_prob"].ravel()
        spos = it["stuff_pos"]
        if spos.size:
            cand = spos[sp[spos] >= stuff_thr - 1e-6]
            keep = cand[~occ[cand]]
            if keep.size and int(keep.size) * area_scale >= \
                    0.8 * a_thr.get(1, 8):
                segs.append((1, keep))
    return segs


def _accumulate_pos(agg, it, segs, w):
    """Exact weighted PQ accumulation from (cat,pos) segment lists."""
    gt_flat = it["gt_pan"].ravel()
    Ng = int(it["gt_pan"].max()) if it["gt_pan"].size else 0
    gt_info = it["gt_info"]
    by_cat = {1: [], 2: [], 3: [], 4: []}
    for cat, pos in segs:
        by_cat[int(cat)].append(pos)
    for c in (1, 2, 3, 4):
        _, g_ids, ag_c = gt_info[c]
        gp_ = int(g_ids.size)
        psegs = by_cat[c]
        pp_ = len(psegs)
        agg[c][4] += w * gp_
        agg[c][5] += w * pp_
        if gp_ == 0 and pp_ == 0:
            continue
        if gp_ == 0 or pp_ == 0:
            agg[c][2] += w * pp_
            agg[c][3] += w * gp_
            continue
        inter = np.zeros((gp_, pp_))
        ap = np.zeros(pp_)
        any_hit = False
        for j, pos in enumerate(psegs):
            ap[j] = pos.size
            nz = gt_flat[pos]
            nz = nz[nz > 0]
            if nz.size:
                cnt = np.bincount(nz, minlength=Ng + 1)
                col = cnt[g_ids]
                if col.any():
                    inter[:, j] = col
                    any_hit = True
        if not any_hit:
            agg[c][2] += w * pp_
            agg[c][3] += w * gp_
            continue
        union = ag_c[:, None] + ap[None, :] - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        match = iou > 0.5
        if not match.any():
            agg[c][2] += w * pp_
            agg[c][3] += w * gp_
            continue
        ys, xs = np.nonzero(match)
        vals = iou[ys, xs]
        order = np.argsort(-vals, kind="stable")
        ug = np.zeros(gp_, bool); up = np.zeros(pp_, bool)
        for oi in order.tolist():
            a, b = int(ys[oi]), int(xs[oi])
            if ug[a] or up[b]:
                continue
            ug[a] = True; up[b] = True
            agg[c][0] += w * float(vals[oi])
            agg[c][1] += w
        agg[c][2] += w * (pp_ - int(up.sum()))
        agg[c][3] += w * (gp_ - int(ug.sum()))


def _reindex_small(pan, cats):
    pan = pan.astype(np.int32)
    cats = np.asarray(cats, dtype=np.int32)
    N = int(pan.max()) if pan.size else 0
    if N == 0:
        return pan, np.zeros(1, np.int32)
    present = np.unique(pan[pan > 0])
    lut = np.zeros(N + 1, np.int32)
    nc = []
    for nid, old in enumerate(present.tolist(), 1):
        lut[int(old)] = nid
        nc.append(int(cats[old]) if old < cats.size else 1)
    out = np.zeros(len(nc) + 1, np.int32)
    out[1:] = nc
    return lut[pan].astype(np.int32), out


def _paint_prepped(it, stuff_thr, s_thr, a_thr):
    """Paint one prepped sweep item -> (pan_w, cats_by_id) at sweep res."""
    if it["things"] and "pos" in it["things"][0]:
        return _paint_prepped_fast(it, stuff_thr, s_thr, a_thr)
    masks = [t["mask"] for t in it["things"]]
    return paint_work_v2(
        {"work_hw": it["hw"], "orig_hw": it["hw"],
         "stuff_u8": it["stuff_u8"],
         "things": [{"cat": t["cat"], "score": t["score"], "mask": m}
                    for t, m in zip(it["things"], masks)]},
        score_thr=0.30, min_area=8, max_segs=200,
        stuff_thr=stuff_thr,
        class_score_thr={str(k): v for k, v in s_thr.items()},
        class_min_area={str(k): v for k, v in a_thr.items()})


def _accumulate_fast(agg, it, pan, cats, w):
    """Weighted per-class accumulation using precomputed GT info."""
    pr_pan = np.asarray(pan, dtype=np.int64)
    pr_cats = np.asarray(cats, dtype=np.int64)
    pr_cat = pr_cats[np.minimum(pr_pan, len(pr_cats) - 1)].astype(np.int8)
    Np = int(pr_pan.max()) if pr_pan.size else 0
    gt_pan = it["gt_pan"]
    Ng = int(gt_pan.max()) if gt_pan.size else 0
    gt_info = it["gt_info"]
    for c in (1, 2, 3, 4):
        gm, g_ids, ag_c = gt_info[c]
        pm = pr_cat == c
        p_ids = np.flatnonzero(pr_cats == c)
        p_ids = p_ids[p_ids <= Np]
        gp_, pp_ = int(g_ids.size), int(p_ids.size)
        agg[c][4] += w * gp_
        agg[c][5] += w * pp_
        if gp_ == 0 and pp_ == 0:
            continue
        if gp_ == 0 or pp_ == 0:
            agg[c][2] += w * pp_
            agg[c][3] += w * gp_
            continue
        ap = np.bincount(pr_pan[pm].ravel(), minlength=Np + 1)[1:]
        ap_c = ap[p_ids - 1].astype(np.float64)
        both = gm & pm
        inter = np.zeros((gp_, pp_))
        if both.any():
            code = gt_pan[both] * (Np + 1) + pr_pan[both]
            cnt = np.bincount(code.ravel(),
                              minlength=(Ng + 1) * (Np + 1))
            mat = cnt.reshape(Ng + 1, Np + 1)
            inter = mat[np.ix_(g_ids, p_ids)].astype(np.float64)
        union = ag_c[:, None] + ap_c[None, :] - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        match = iou > 0.5
        if not match.any():
            agg[c][2] += w * pp_
            agg[c][3] += w * gp_
            continue
        ys, xs = np.nonzero(match)
        vals = iou[ys, xs]
        order = np.argsort(-vals, kind="stable")
        ug = np.zeros(gp_, bool); up = np.zeros(pp_, bool)
        for oi in order.tolist():
            a, b = int(ys[oi]), int(xs[oi])
            if ug[a] or up[b]:
                continue
            ug[a] = True; up[b] = True
            agg[c][0] += w * float(vals[oi])
            agg[c][1] += w
        agg[c][2] += w * (pp_ - int(up.sum()))
        agg[c][3] += w * (gp_ - int(ug.sum()))


def _get_stuff_cache(it, stuff_thr):
    """Cached per-stuff_thr mask/area/GT-intersections for exact subtraction."""
    sp = it["stuff_prob"]
    if sp is None:
        return None
    key = round(float(stuff_thr), 6)
    cache = it["stuff_cache"]
    if key in cache:
        return cache[key]
    c_mask = sp.ravel() >= (stuff_thr - 1e-6)
    c_area = int(c_mask.sum())
    if c_area == 0:
        cache[key] = None
        return None
    _, c_gids, _ = it["gt_info"][1]
    gt_flat = it["gt_flat"]
    Ng = it["Ng"]
    if c_gids.size == 0:
        c_cnt = None
        c_gt_mask = None
    elif c_gids.size == 1:
        c_gt_mask = c_mask & (gt_flat == int(c_gids[0]))
        c_cnt = np.array([int(c_gt_mask.sum())], dtype=np.int64)
    else:
        c_gt_mask = None
        nz = gt_flat[c_mask]
        nz = nz[nz > 0]
        c_cnt = (np.bincount(nz, minlength=Ng + 1)[c_gids]
                 if nz.size else np.zeros(c_gids.size, dtype=np.int64))
    val = (c_mask, c_area, c_cnt, c_gids, c_gt_mask)
    cache[key] = val
    return val


def _acc_class_cols(agg, c, gp_, ag_c, p_list, w):
    """Exact greedy IoU>0.5 matching using precomputed intersection columns."""
    pp_ = len(p_list)
    agg[c][4] += w * gp_
    agg[c][5] += w * pp_
    if gp_ == 0 and pp_ == 0:
        return
    if gp_ == 0 or pp_ == 0:
        agg[c][2] += w * pp_
        agg[c][3] += w * gp_
        return
    if all(col is None for _, col in p_list):
        agg[c][2] += w * pp_
        agg[c][3] += w * gp_
        return
    if gp_ == 1 and pp_ == 1:
        ap0, col0 = p_list[0]
        inter0 = float(col0[0]) if col0 is not None else 0.0
        union0 = float(ag_c[0]) + float(ap0) - inter0
        iou0 = inter0 / max(union0, 1.0) if union0 > 0.0 else 0.0
        if iou0 > 0.5:
            agg[c][0] += w * iou0
            agg[c][1] += w
        else:
            agg[c][2] += w
            agg[c][3] += w
        return
    inter = np.zeros((gp_, pp_))
    ap = np.zeros(pp_)
    for j, (area_j, col_j) in enumerate(p_list):
        ap[j] = area_j
        if col_j is not None:
            inter[:, j] = col_j
    union = ag_c[:, None] + ap[None, :] - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    match = iou > 0.5
    if not match.any():
        agg[c][2] += w * pp_
        agg[c][3] += w * gp_
        return
    ys, xs = np.nonzero(match)
    vals = iou[ys, xs]
    order = np.argsort(-vals, kind="stable")
    ug = np.zeros(gp_, bool); up = np.zeros(pp_, bool)
    for oi in order.tolist():
        a, b = int(ys[oi]), int(xs[oi])
        if ug[a] or up[b]:
            continue
        ug[a] = True; up[b] = True
        agg[c][0] += w * float(vals[oi])
        agg[c][1] += w
    agg[c][2] += w * (pp_ - int(up.sum()))
    agg[c][3] += w * (gp_ - int(ug.sum()))


def _eval_one_prepped_raw(res, it, elig, stuff_thr, a_map, overlap_thr=0.0):
    """Unweighted per-image accumulation over pre-filtered thing indices."""
    occ = it["occ_buf"]
    occ.fill(False)
    area_scale = it["area_scale"]
    ov_thr = float(overlap_thr)
    has_stuff = it["stuff_prob"] is not None
    max_things = 199 if has_stuff else 200
    gt_flat = it["gt_flat"]
    Ng = it["Ng"]
    gt_info = it["gt_info"]
    things = it["things"]

    sc = _get_stuff_cache(it, stuff_thr)
    stolen_area = 0
    stolen_inter = 0
    stolen_cnt = None

    by_cat = {1: [], 2: [], 3: [], 4: []}
    n_things = 0
    for idx in elig:
        if n_things >= max_things:
            break
        t = things[idx]
        cat = t["cat"]
        pos = t["pos"]
        if not t["can_occlude"]:
            keep = pos
            col = t["gt_col"]
        else:
            keep = pos[~occ[pos]]
            if keep.size == 0 or (
                    ov_thr > 0.0 and (keep.size / float(pos.size)) < ov_thr
            ) or keep.size * area_scale < 0.8 * a_map[cat]:
                continue
            _, g_ids_c, _ = gt_info[cat]
            col = None
            if g_ids_c.size > 0:
                nz = gt_flat[keep]
                nz = nz[nz > 0]
                if nz.size:
                    c_vec = np.bincount(nz, minlength=Ng + 1)[g_ids_c]
                    if c_vec.any():
                        col = c_vec
        occ[keep] = True
        n_things += 1
        by_cat[cat].append((int(keep.size), col))
        if sc is not None:
            c_mask, _ca, _cc, c_gids, c_gt_mask = sc
            hit_c = c_mask[keep]
            if hit_c.any():
                stolen_area += int(hit_c.sum())
                if c_gt_mask is not None:
                    stolen_inter += int(c_gt_mask[keep].sum())
                elif c_gids.size > 1:
                    s_gt = gt_flat[keep[hit_c]]
                    s_gt = s_gt[s_gt > 0]
                    if s_gt.size:
                        if stolen_cnt is None:
                            stolen_cnt = np.zeros(c_gids.size, dtype=np.int64)
                        stolen_cnt += np.bincount(s_gt, minlength=Ng + 1)[c_gids]

    if sc is not None and n_things < 200:
        c_mask, c_area, c_cnt, c_gids, c_gt_mask = sc
        stuff_area = c_area - stolen_area
        if stuff_area > 0 and stuff_area * area_scale >= 0.8 * a_map[1]:
            if c_gids.size == 0:
                by_cat[1].append((stuff_area, None))
            elif c_gids.size == 1:
                rem = int(c_cnt[0]) - stolen_inter
                by_cat[1].append(
                    (stuff_area, np.array([rem], dtype=np.int64) if rem > 0 else None))
            else:
                rem_v = c_cnt - stolen_cnt if stolen_cnt is not None else c_cnt
                by_cat[1].append((stuff_area, rem_v if rem_v.any() else None))

    for c in (1, 2, 3, 4):
        _, g_ids, ag_c = gt_info[c]
        _acc_class_cols(res, c, int(g_ids.size), ag_c, by_cat[c], 1.0)


def _eval_one_prepped_fast(agg, it, stuff_thr, s_thr, a_thr, w,
                           overlap_thr=0.0):
    """Bit-exact fast paint + PQ accumulation with per-image memoization."""
    s_map = {2: s_thr.get(2, 0.30), 3: s_thr.get(3, 0.30),
             4: s_thr.get(4, 0.30)}
    a_map = {1: a_thr.get(1, 8), 2: a_thr.get(2, 8),
             3: a_thr.get(3, 8), 4: a_thr.get(4, 8)}
    ov_thr = float(overlap_thr)
    elig = []
    occ_a = []
    for idx, t in enumerate(it["things"]):
        cat = t["cat"]
        if t["score"] < s_map[cat]:
            continue
        if t["max_area_nat"] < 0.8 * a_map[cat]:
            continue
        elig.append(idx)
        if t["can_occlude"]:
            occ_a.append((idx, a_map[cat]))
    st_key = (round(float(stuff_thr), 6), a_map[1]) \
        if it["stuff_prob"] is not None else None
    ov_key = round(ov_thr, 4) if occ_a else 0.0
    full_key = (tuple(elig), tuple(occ_a), st_key, ov_key)

    ec = it["eval_cache"]
    res = ec.get(full_key)
    if res is None:
        res = {c: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for c in (1, 2, 3, 4)}
        _eval_one_prepped_raw(res, it, elig, stuff_thr, a_map,
                              overlap_thr=ov_thr)
        ec[full_key] = res

    for c in (1, 2, 3, 4):
        dst = agg[c]
        src = res[c]
        dst[0] += w * src[0]
        dst[1] += w * src[1]
        dst[2] += w * src[2]
        dst[3] += w * src[3]
        dst[4] += w * src[4]
        dst[5] += w * src[5]


def _eval_params_on_sweep(prepped, stuff_thr, s_thr, a_thr, overlap_thr=0.0):
    """Weighted PQ_testproxy over prepped items for one param set."""
    agg = {c: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for c in (1, 2, 3, 4)}
    for it in prepped:
        _eval_one_prepped_fast(agg, it, stuff_thr, s_thr, a_thr, it["weight"],
                               overlap_thr=overlap_thr)
    return _finalize_acc(agg)


def _accumulate(agg, it, pan, cats, w):
    """Weighted per-class TP/FP/FN/iou/gp/pp accumulation (exact PQ)."""
    gt_pan = it["gt_pan"]; gt_cats = it["gt_cats"]
    pr_pan = pan; pr_cats = cats
    gt_cat = gt_cats[np.minimum(gt_pan, len(gt_cats) - 1)]
    pr_cat = pr_cats[np.minimum(pr_pan, len(pr_cats) - 1)]
    Ng = int(gt_pan.max()) if gt_pan.size else 0
    Np = int(pr_pan.max()) if pr_pan.size else 0
    for c in (1, 2, 3, 4):
        gm = gt_cat == c; pm = pr_cat == c
        g_ids = np.flatnonzero(gt_cats == c)
        p_ids = np.flatnonzero(pr_cats == c)
        g_ids = g_ids[g_ids <= Ng]; p_ids = p_ids[p_ids <= Np]
        gp_, pp_ = int(g_ids.size), int(p_ids.size)
        agg[c][4] += w * gp_
        agg[c][5] += w * pp_
        if gp_ == 0 and pp_ == 0:
            continue
        if gp_ == 0 or pp_ == 0:
            agg[c][2] += w * pp_
            agg[c][3] += w * gp_
            continue
        ag = np.bincount(gt_pan[gm].ravel(), minlength=Ng + 1)[1:]
        ap = np.bincount(pr_pan[pm].ravel(), minlength=Np + 1)[1:]
        ag_c = ag[g_ids - 1].astype(np.float64)
        ap_c = ap[p_ids - 1].astype(np.float64)
        both = gm & pm
        inter = np.zeros((g_ids.size, p_ids.size))
        if both.any():
            code = gt_pan[both] * (Np + 1) + pr_pan[both]
            cnt = np.bincount(code.ravel(), minlength=(Ng + 1) * (Np + 1))
            mat = cnt.reshape(Ng + 1, Np + 1)
            inter = mat[np.ix_(g_ids, p_ids)].astype(np.float64)
        union = ag_c[:, None] + ap_c[None, :] - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        match = iou > 0.5
        if not match.any():
            agg[c][2] += w * pp_
            agg[c][3] += w * gp_
            continue
        ys, xs = np.nonzero(match)
        vals = iou[ys, xs]
        order = np.argsort(-vals, kind="stable")
        ug = np.zeros(g_ids.size, bool); up = np.zeros(p_ids.size, bool)
        for oi in order.tolist():
            a, b = int(ys[oi]), int(xs[oi])
            if ug[a] or up[b]:
                continue
            ug[a] = True; up[b] = True
            agg[c][0] += w * float(vals[oi])
            agg[c][1] += w
        agg[c][2] += w * (p_ids.size - int(up.sum()))
        agg[c][3] += w * (g_ids.size - int(ug.sum()))


def _finalize_acc(agg):
    per_class = {}
    vals = []
    for c in (1, 2, 3, 4):
        iou_s, t, f, n, gp_, pp_ = agg[c]
        den = t + 0.5 * f + 0.5 * n
        pq = iou_s / den if den > 0 else 0.0
        per_class[c] = {"PQ": float(pq), "TP": t, "FP": f, "FN": n,
                        "gt_present": gp_, "pred_present": pp_}
        if gp_ > 0 or pp_ > 0:
            vals.append(pq)
    return {"pq": float(np.mean(vals)) if vals else 1.0,
            "per_class": per_class}


STUFF_GRID = [0.15, 0.22, 0.30, 0.36, 0.42, 0.48]
SCORE_GRID = [0.14, 0.20, 0.26, 0.32, 0.38, 0.44, 0.50]
AREA_GRID = [16, 32, 64, 128, 256]
OVERLAP_GRID = [0.0, 0.50, 0.65, 0.75]


def oof_sweep_fast(items, progress_cb=None):
    """Coordinate-ascent sweep maximizing weighted PQ_testproxy.

    items: [{fused, gt_pan, gt_cats, weight, ...}] at work res.
    Returns (params_dict, {bucket: result}, proxy_result).
    """
    prepped = [_prep_sweep_item(it) for it in items]
    if not prepped:
        return {}, {}, {"pq": 0.0, "per_class": {}}

    def evaluate(st, s_thr, a_thr, ov_thr):
        return _eval_params_on_sweep(prepped, st, s_thr, a_thr,
                                     overlap_thr=ov_thr)

    st_thr = 0.30
    s_thr = {2: 0.32, 3: 0.32, 4: 0.32}
    a_thr = {1: 32, 2: 32, 3: 32, 4: 32}
    ov_thr = 0.0
    best = evaluate(st_thr, s_thr, a_thr, ov_thr)
    best_pq = best["pq"]

    n_evals = 0
    for _pass in range(2):
        improved = False
        for cand in STUFF_GRID:
            if abs(cand - st_thr) < 1e-9:
                continue
            r = evaluate(cand, s_thr, a_thr, ov_thr); n_evals += 1
            if r["pq"] > best_pq + 1e-12:
                best_pq, best, st_thr, improved = r["pq"], r, cand, True
        for c in (2, 3, 4):
            cur_s = s_thr[c]
            for cand in SCORE_GRID:
                if abs(cand - cur_s) < 1e-9:
                    continue
                tmp = dict(s_thr); tmp[c] = cand
                r = evaluate(st_thr, tmp, a_thr, ov_thr); n_evals += 1
                if r["pq"] > best_pq + 1e-12:
                    best_pq, best, s_thr, improved = r["pq"], r, tmp, True
            cur_a = a_thr[c]
            for cand in AREA_GRID:
                if cand == cur_a:
                    continue
                tmp = dict(a_thr); tmp[c] = cand
                r = evaluate(st_thr, s_thr, tmp, ov_thr); n_evals += 1
                if r["pq"] > best_pq + 1e-12:
                    best_pq, best, a_thr, improved = r["pq"], r, tmp, True
        for cand in OVERLAP_GRID:
            if abs(cand - ov_thr) < 1e-9:
                continue
            r = evaluate(st_thr, s_thr, a_thr, cand); n_evals += 1
            if r["pq"] > best_pq + 1e-12:
                best_pq, best, ov_thr, improved = r["pq"], r, cand, True
        if not improved:
            break
        if progress_cb:
            progress_cb(f"pass {_pass+1} pq={best_pq:.4f}")

    params = {
        "stuff_thr": float(st_thr),
        "overlap_thr": float(ov_thr),
        "class_score_thr": {str(c): float(s_thr[c]) for c in (2, 3, 4)},
        "class_min_area": {str(c): int(a_thr[c]) for c in (1, 2, 3, 4)},
        "score_thr": float(np.mean([s_thr[2], s_thr[3], s_thr[4]])),
        "min_area": int(round(np.mean([a_thr[2], a_thr[3], a_thr[4]]))),
    }

    # per-bucket breakdown with chosen params (unweighted within bucket)
    by_bucket = {}
    buckets = sorted({it.get("bucket", "?") for it in items})
    for b in buckets:
        idxs = [i for i, it in enumerate(items) if it.get("bucket") == b]
        agg = {c: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for c in (1, 2, 3, 4)}
        for i in idxs:
            _eval_one_prepped_fast(agg, prepped[i], st_thr, s_thr, a_thr, 1.0,
                                   overlap_thr=ov_thr)
        by_bucket[b] = _finalize_acc(agg)
    return params, by_bucket, best


# ============================================================ orchestration
def _postproc_params(post):
    """Extract sweep params from a postproc json dict."""
    return (float(post.get("stuff_thr", post.get("score_thr", 0.30))),
            {int(k): float(v) for k, v in
             post.get("class_score_thr", {}).items()},
            {int(k): int(v) for k, v in
             post.get("class_min_area", {}).items()})


def _eval_items_with_params(items, st_thr, s_thr, a_thr, overlap_thr=0.0):
    """Unweighted-per-bucket + weighted PQ_testproxy for fixed params."""
    prepped = [_prep_sweep_item(it) for it in items]
    agg_all = {c: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for c in (1, 2, 3, 4)}
    buckets = sorted({it.get("bucket", "?") for it in items})
    by_b_agg = {b: {c: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for c in (1, 2, 3, 4)}
                for b in buckets}
    for raw_it, it in zip(items, prepped):
        _eval_one_prepped_fast(agg_all, it, st_thr, s_thr, a_thr, it["weight"],
                               overlap_thr=overlap_thr)
        b = raw_it.get("bucket", "?")
        _eval_one_prepped_fast(by_b_agg[b], it, st_thr, s_thr, a_thr, 1.0,
                               overlap_thr=overlap_thr)
    by_bucket = {b: _finalize_acc(agg) for b, agg in by_b_agg.items()}
    return _finalize_acc(agg_all), by_bucket


def _val_items_for_fold(folds, f, cache_dir):
    _, va_ids = train_val_ids(folds, f)
    return [i for i in va_ids
            if (Path(cache_dir) / f"{i}.npz").exists()]


def _load_val_pool(cache_dir, va_ids, exclude_iid, max_pool=24):
    pool = []
    for iid in va_ids:
        if iid == exclude_iid:
            continue
        pool.append(load_cached(iid, cache_dir))
        if len(pool) >= max_pool:
            break
    return pool


def _infer_one_item(model, device, item, iid, bucket, va_pool,
                    args, adaptive, quadrant, view_offset=0):
    """Corrupt + infer + fuse + GT for ONE (iid,bucket). Returns item dict."""
    img_aug, pan_aug, cats_aug, ohw = cv2k.corrupt_item(
        item, bucket, iid=iid, val_pool=va_pool)
    H0a, W0a = int(ohw[0]), int(ohw[1])
    work_hw = _work_hw((H0a, W0a), args.work_max_side)
    variants = build_adaptive_variants(
        img_aug, TTA_MODES[args.tta_mode], adaptive=adaptive)
    cands = extract_candidates_fast(
        model, img_aug, (H0a, W0a), device, T=args.img_size,
        variants=variants, score_thr=0.05, mask_thr=args.mask_thr,
        topk=args.topk, work_max_side=args.work_max_side,
        view_offset=view_offset)
    view_specs = [(None, view_offset + vi, None)
                  for vi in range(len(variants))]
    if quadrant:
        is_mos, xs, ys, _ratio = detect_mosaic_splits(img_aug)
        force = (img_aug.shape[0] == 1024 and img_aug.shape[1] == 1024)
        if is_mos or force:
            qvo = view_offset + 1000
            qc = extract_quadrant_candidates(
                model, img_aug, (H0a, W0a), device, xs, ys, T=args.img_size,
                score_thr=0.05, mask_thr=args.mask_thr, topk=args.topk,
                work_max_side=args.work_max_side,
                view_offset=qvo)
            cands.extend(qc)
            view_specs.extend(quadrant_view_specs(
                img_aug.shape[:2], work_hw, xs, ys,
                view_offset=qvo, model_id=None))
    fused = fuse_candidates_v2(cands, orig_hw=(H0a, W0a),
                               view_specs=view_specs)
    gt_pan, gt_cats = cv2k.build_work_gt(pan_aug, cats_aug, work_hw)
    return {"iid": iid, "fold": int(getattr(args, "_fold", -1)),
            "bucket": bucket, "fused": fused,
            "gt_pan": gt_pan, "gt_cats": gt_cats,
            "weight": cv2k.BUCKET_WEIGHTS.get(bucket, 1.0),
            "work_hw": work_hw, "orig_hw": (H0a, W0a)}


def _diag_tasks(args):
    """Enumerate (fold, iid, bucket) tasks for diag-v1."""
    folds = load_or_create_splits(seed=args.split_seed)
    cache_dir = args.cache_dir or str(default_cache_dir())
    tasks = []
    for f in args.folds:
        va_ids = _val_items_for_fold(folds, f, cache_dir)
        if args.limit:
            va_ids = va_ids[: args.limit]
        for iid in va_ids:
            for b in cv2k.BUCKET_NAMES:
                tasks.append((f, iid, b))
    return tasks


def _make_diag_item(iid, f, b, fused, gt_pan, gt_cats, work_hw, ohw):
    return {"iid": iid, "fold": int(f), "bucket": b, "fused": fused,
            "gt_pan": gt_pan, "gt_cats": gt_cats,
            "weight": cv2k.BUCKET_WEIGHTS.get(b, 1.0),
            "work_hw": work_hw, "orig_hw": ohw}


def _worker_diag(args):
    """GPU worker: single-pass rot4 reuse -> base/adaptive/quadrant/both."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = load_or_create_splits(seed=args.split_seed)
    cache_dir = args.cache_dir or str(default_cache_dir())
    tasks = _diag_tasks(args)
    tasks = [t for i, t in enumerate(tasks)
             if i % args._nshards == args._worker]
    log(f"[w{args._worker}] {len(tasks)} diag tasks on {device}")

    by_fold = {}
    for f, iid, b in tasks:
        by_fold.setdefault(f, []).append((iid, b))

    # four item sets sharing ONE base rot4 forward pass:
    #   baseline  : rot4 only, all buckets            -> diag_items*.pkl
    #   adaptive  : rot4 + restore views, all buckets -> diag_items_adaptive*.pkl
    #   quadrant  : rot4 + quadrant views, subset     -> diag_items_quadrant*.pkl
    #   both      : rot4 + restore + quadrant, subset -> diag_items_both*.pkl
    out_items, ad_items, qm_items, both_items = [], [], [], []
    QUAD_BUCKETS = {"B4_mosaic_cutmix", "B5_stacked"}
    POOL_BUCKETS = {"B4_mosaic_cutmix", "B5_stacked"}
    base_variants = [("d4", v) for v in TTA_MODES[args.tta_mode]]
    base_specs = [(None, vi, None) for vi in range(len(base_variants))]

    for f, lst in by_fold.items():
        ckpt = _find_fold_ckpt(args.ckpt_dir, f)
        if ckpt is None:
            log(f"[w{args._worker}] fold{f}: no ckpt, skip {len(lst)}")
            continue
        model, proc, _ = build_model_from_ckpt(ckpt)
        model.to(device).eval()
        va_ids = _val_items_for_fold(folds, f, cache_dir)
        cache = {}

        def _get_item(xid):
            if xid not in cache:
                cache[xid] = load_cached(xid, cache_dir)
            return cache[xid]

        for ti, (iid, b) in enumerate(lst):
            item = _get_item(iid)
            pool = ([_get_item(x) for x in va_ids if x != iid][:24]
                    if b in POOL_BUCKETS else [])
            try:
                img_aug, pan_aug, cats_aug, ohw = cv2k.corrupt_item(
                    item, b, iid=iid, val_pool=pool)
                H0a, W0a = int(ohw[0]), int(ohw[1])
                work_hw = _work_hw((H0a, W0a), args.work_max_side)
                gt_pan, gt_cats = cv2k.build_work_gt(
                    pan_aug, cats_aug, work_hw)

                base_cands = extract_candidates_fast(
                    model, img_aug, (H0a, W0a), device, T=args.img_size,
                    variants=base_variants, score_thr=0.05,
                    mask_thr=args.mask_thr, topk=args.topk,
                    work_max_side=args.work_max_side, view_offset=0)
                fused_base = fuse_candidates_v2(
                    base_cands, orig_hw=(H0a, W0a), view_specs=base_specs)
                out_items.append(_make_diag_item(
                    iid, f, b, fused_base, gt_pan, gt_cats,
                    work_hw, (H0a, W0a)))

                # Extra restore views only (zero redundant rot4)
                extra_cands, extra_specs = [], []
                if args.eval_ablation_b:
                    ad_vars = build_adaptive_variants(
                        img_aug, base_variants, adaptive=True)
                    extra_vars = [v for v in ad_vars if v[0] != "d4"]
                    if extra_vars:
                        vo = len(base_variants)
                        extra_cands = extract_candidates_fast(
                            model, img_aug, (H0a, W0a), device,
                            T=args.img_size, variants=extra_vars,
                            score_thr=0.05, mask_thr=args.mask_thr,
                            topk=args.topk, work_max_side=args.work_max_side,
                            view_offset=vo)
                        extra_specs = [(None, vo + ei, None)
                                       for ei in range(len(extra_vars))]
                        fused_ad = fuse_candidates_v2(
                            base_cands + extra_cands, orig_hw=(H0a, W0a),
                            view_specs=base_specs + extra_specs)
                    else:
                        fused_ad = fused_base
                    ad_items.append(_make_diag_item(
                        iid, f, b, fused_ad, gt_pan, gt_cats,
                        work_hw, (H0a, W0a)))

                # Quadrant mosaic pass on mosaic/cutmix or 1024^2 imgs
                is1024 = (img_aug.shape[0] == 1024
                          and img_aug.shape[1] == 1024)
                if args.eval_ablation_c and (b in QUAD_BUCKETS or is1024):
                    is_mos, xs, ys, _ratio = detect_mosaic_splits(img_aug)
                    if is_mos or is1024:
                        qvo = 1000
                        qc = extract_quadrant_candidates(
                            model, img_aug, (H0a, W0a), device, xs, ys,
                            T=args.img_size, score_thr=0.05,
                            mask_thr=args.mask_thr, topk=args.topk,
                            work_max_side=args.work_max_side,
                            view_offset=qvo)
                        q_specs = quadrant_view_specs(
                            img_aug.shape[:2], work_hw, xs, ys,
                            view_offset=qvo, model_id=None)
                        fused_q = fuse_candidates_v2(
                            base_cands + qc, orig_hw=(H0a, W0a),
                            view_specs=base_specs + q_specs)
                        qm_items.append(_make_diag_item(
                            iid, f, b, fused_q, gt_pan, gt_cats,
                            work_hw, (H0a, W0a)))
                        if args.eval_ablation_b:
                            if extra_cands or extra_specs:
                                fused_both = fuse_candidates_v2(
                                    base_cands + extra_cands + qc,
                                    orig_hw=(H0a, W0a),
                                    view_specs=(base_specs + extra_specs
                                                + q_specs))
                            else:
                                fused_both = fused_q
                            both_items.append(_make_diag_item(
                                iid, f, b, fused_both, gt_pan, gt_cats,
                                work_hw, (H0a, W0a)))
            except Exception as e:                                # noqa: BLE001
                log(f"[w{args._worker}] FAIL {iid}/{b}: {e}")
            if (ti + 1) % 30 == 0:
                log(f"[w{args._worker}] fold{f} {ti+1}/{len(lst)}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        log(f"[w{args._worker}] fold{f} done ({len(lst)} tasks)")

    out = Path(args.out_dir) / "diag_items.pkl"
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = f"_w{args._worker}" if args._nshards > 1 else ""
    for name, items in (("diag_items", out_items),
                        ("diag_items_adaptive", ad_items),
                        ("diag_items_quadrant", qm_items),
                        ("diag_items_both", both_items)):
        p = out.parent / f"{name}{suffix}.pkl"
        with open(p, "wb") as fh:
            pickle.dump(items, fh, protocol=4)
    log(f"[w{args._worker}] wrote base={len(out_items)} "
        f"adaptive={len(ad_items)} quadrant={len(qm_items)} "
        f"both={len(both_items)}")


def _merge_diag_pickles(out_dir, nshards):
    items = []
    d = Path(out_dir)
    for k in range(nshards):
        p = d / f"diag_items{'_w' + str(k) if nshards > 1 else ''}.pkl"
        if not p.exists():
            p = d / "diag_items.pkl"
        if p.exists():
            with open(p, "rb") as fh:
                items.extend(pickle.load(fh))
    return items


def _merge_diag_pickles_variant(out_dir, variant, nshards=1):
    """Load pass-specific item pickles for explicit nshards."""
    items = []
    d = Path(out_dir)
    for k in range(max(1, int(nshards))):
        p = d / f"diag_items_{variant}{'_w' + str(k) if nshards > 1 else ''}.pkl"
        if p.exists():
            with open(p, "rb") as fh:
                items.extend(pickle.load(fh))
    return items


def _run_diag_eval(args):
    """Parent-side: load items, run A/B/C/D evals, write artifacts."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = _merge_diag_pickles(out_dir, args._nshards)
    log(f"diag: {len(items)} fused items loaded")
    if not items:
        raise RuntimeError("no diag items produced")

    # ---- Baseline v1: postproc_v1.json thresholds -------------------
    post = {}
    pp = Path(args.postproc)
    if pp.exists():
        post = json.loads(pp.read_text())
    st0, s0, a0 = _postproc_params(post)
    ov0 = float(post.get("overlap_thr", 0.0))
    if not s0:
        sv = post.get("score_thr", 0.35)
        s0 = {2: sv, 3: sv, 4: sv}
    if not a0:
        am = int(post.get("min_area", 16))
        a0 = {1: am, 2: am, 3: am, 4: am}
    base_res, base_by_bucket = _eval_items_with_params(
        items, st0, s0, a0, overlap_thr=ov0)

    # ---- Ablation A: retuned thresholds via oof_sweep_fast ------------
    params_a, by_bucket_a, proxy_a = oof_sweep_fast(
        items, progress_cb=lambda m: log(f"sweep: {m}"))

    recipes = {
        "Baseline_v1": {
            "proxy": base_res, "by_bucket": base_by_bucket,
            "params": {"stuff_thr": st0,
                       "overlap_thr": ov0,
                       "class_score_thr": {str(k): v for k, v in s0.items()},
                       "class_min_area": {str(k): v for k, v in a0.items()},
                       "use_adaptive_restore": False,
                       "use_quadrant_mosaic": False}},
        "Ablation_A_retuned": {
            "proxy": proxy_a, "by_bucket": by_bucket_a,
            "params": dict(params_a,
                           use_adaptive_restore=False,
                           use_quadrant_mosaic=False)},
    }

    # ---- Ablation B: adaptive restore pass items ---------------------
    b_items = []
    if args.eval_ablation_b:
        b_items = _merge_diag_pickles_variant(
            out_dir, "adaptive", args._nshards)
        if b_items:
            p_b, bb_b, proxy_b = oof_sweep_fast(b_items)
            recipes["Ablation_B_adaptive"] = {
                "proxy": proxy_b, "by_bucket": bb_b,
                "params": dict(p_b, use_adaptive_restore=True,
                               use_quadrant_mosaic=False)}

    # ---- Ablation C: quadrant mosaic pass items (subset swap) --------
    if args.eval_ablation_c:
        c_items = _merge_diag_pickles_variant(
            out_dir, "quadrant", args._nshards)
        if c_items:
            qkeys = {(it["iid"], it["bucket"]) for it in c_items}
            merged = [it for it in items
                      if (it["iid"], it["bucket"]) not in qkeys] + c_items
            p_c, bb_c, proxy_c = oof_sweep_fast(merged)
            recipes["Ablation_C_quadrant"] = {
                "proxy": proxy_c, "by_bucket": bb_c,
                "params": dict(p_c, use_adaptive_restore=False,
                               use_quadrant_mosaic=True)}

    # ---- Ablation D: adaptive + quadrant combined --------------------
    if args.eval_ablation_b and args.eval_ablation_c and b_items:
        d_items = _merge_diag_pickles_variant(out_dir, "both", args._nshards)
        if d_items:
            dkeys = {(it["iid"], it["bucket"]) for it in d_items}
            merged_d = [it for it in b_items
                        if (it["iid"], it["bucket"]) not in dkeys] + d_items
            p_d, bb_d, proxy_d = oof_sweep_fast(merged_d)
            recipes["Ablation_D_both"] = {
                "proxy": proxy_d, "by_bucket": bb_d,
                "params": dict(p_d, use_adaptive_restore=True,
                               use_quadrant_mosaic=True)}

    # ---- pick strictly best ------------------------------------------
    best_name = max(recipes, key=lambda k: recipes[k]["proxy"]["pq"])
    best = recipes[best_name]
    post11 = dict(best["params"])
    post11.update({
        "mask_thr": args.mask_thr, "iou_thr": 0.5,
        "tta": True, "tta_mode": args.tta_mode,
        "work_max_side": args.work_max_side,
        "chosen_pq_proxy": best["proxy"]["pq"],
        "per_bucket_pq": {b: v["pq"] for b, v in best["by_bucket"].items()},
        "per_class_pq": {str(c): v["PQ"]
                         for c, v in best["proxy"]["per_class"].items()},
        "recipe": best_name,
        "n_items": len(items),
    })
    (out_dir / "postproc_v1_1.json").write_text(json.dumps(post11, indent=2))

    report = {"recipes": {}, "best": best_name}
    for name, r in recipes.items():
        report["recipes"][name] = {
            "pq_testproxy": r["proxy"]["pq"],
            "per_bucket": {b: v["pq"] for b, v in r["by_bucket"].items()},
            "per_class": {str(c): v["PQ"]
                          for c, v in r["proxy"]["per_class"].items()},
            "params": dict(r["params"]),
        }
    (out_dir / "diag_v1_buckets.json").write_text(json.dumps(report, indent=2))

    # ---- print table ---------------------------------------------------
    buckets = list(cv2k.BUCKET_NAMES)
    header = f"{'recipe':<22}" + "".join(f"{b:>18}" for b in buckets) \
        + f"{'PQ_proxy':>10}"
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for name, r in recipes.items():
        row = f"{name:<22}"
        for b in buckets:
            row += f"{r['by_bucket'].get(b, {}).get('pq', 0.0):>18.4f}"
        row += f"{r['proxy']['pq']:>10.4f}"
        print(row)
    print("=" * len(header))
    print(f"BEST: {best_name}  PQ_testproxy={best['proxy']['pq']:.4f}")
    print(f"-> {out_dir / 'postproc_v1_1.json'}")
    return post11


def _build_worker_cmd(args, mode, k, n_use, flag_names):
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
           "--mode", mode, "--_worker", str(k), "--_nshards", str(n_use)]
    for a in flag_names:
        v = getattr(args, a.replace("-", "_"), None)
        if v is None or v is False:
            continue
        if isinstance(v, bool):
            cmd.append(f"--{a}")
        elif isinstance(v, list):
            cmd += [f"--{a}"] + [str(x) for x in v]
        else:
            cmd += [f"--{a}", str(v)]
    return cmd


def run_diag_v1(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args._worker >= 0:
        _worker_diag(args)
        return {}
    for p in out_dir.glob("diag_items*.pkl"):
        p.unlink()
    avail = torch.cuda.device_count() if torch.cuda.is_available() else 0
    n_use = min(args.n_gpus, avail) if (args.parallel_gpus and avail >= 2) else 1
    if n_use >= 2:
        procs = []
        flags = ("folds", "ckpt-dir", "cache-dir", "data-dir", "out-dir",
                 "postproc", "img-size", "max-side", "tta-mode", "topk",
                 "score-thr", "min-area", "mask-thr", "work-max-side",
                 "limit", "split-seed", "adaptive-restore",
                 "quadrant-mosaic", "eval-ablation-b", "eval-ablation-c")
        for k in range(n_use):
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(k)
            cmd = _build_worker_cmd(args, "diag-v1", k, n_use, flags)
            log(f"spawn gpu{k}: ... {' '.join(cmd[-6:])}")
            procs.append(subprocess.Popen(cmd, env=env))
        rc = [p.wait() for p in procs]
        if any(r != 0 for r in rc):
            raise RuntimeError(f"gpu workers failed: {rc}")
        args._nshards = n_use
    else:
        args._worker = 0
        args._nshards = 1
        _worker_diag(args)
    return _run_diag_eval(args)


def run_oof_v2(args):
    """Clean-val OOF with v2 engine (fold-faithful, rot4)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = load_or_create_splits(seed=args.split_seed)
    cache_dir = args.cache_dir or str(default_cache_dir())
    data_dir = args.data_dir or default_data_dir()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    acc = PQAcc()
    fused_by_iid = {}
    for f in args.folds:
        ckpt = _find_fold_ckpt(args.ckpt_dir, f)
        if ckpt is None:
            continue
        model, _, _ = build_model_from_ckpt(ckpt)
        model.to(device).eval()
        va_ids = _val_items_for_fold(folds, f, cache_dir)
        if args.limit:
            va_ids = va_ids[: args.limit]
        gt_map = load_gt_map(data_dir, va_ids)
        variants = [("d4", v) for v in TTA_MODES[args.tta_mode]]
        base_specs = [(None, vi, None) for vi in range(len(variants))]
        for iid in va_ids:
            it = load_cached(iid, cache_dir)
            img_c = it["img"]
            H0, W0 = (int(x) for x in it["orig_hw"])
            cands = extract_candidates_fast(
                model, img_c, (H0, W0), device, T=args.img_size,
                variants=variants, score_thr=0.05, mask_thr=args.mask_thr,
                topk=args.topk, work_max_side=args.work_max_side)
            fused = fuse_candidates_v2(cands, orig_hw=(H0, W0),
                                       view_specs=base_specs)
            fused_by_iid[iid] = (fused, gt_map.get(iid, []), (H0, W0), f)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    post = {}
    pp = Path(args.postproc)
    if pp.exists():
        post = json.loads(pp.read_text())
    st, s_map, a_map = _postproc_params(post)
    ov_thr = float(post.get("overlap_thr", 0.0))
    if not s_map:
        sv = post.get("score_thr", 0.35)
        s_map = {2: sv, 3: sv, 4: sv}
    if not a_map:
        av = int(post.get("min_area", 16))
        a_map = {1: av, 2: av, 3: av, 4: av}
    for iid, (fused, gt, shape, f) in fused_by_iid.items():
        pan_nat, id_meta = paint_from_fused_v2(
            fused, score_thr=0.35, min_area=8, max_segs=200,
            stuff_thr=st, class_score_thr=s_map, class_min_area=a_map,
            overlap_thr=ov_thr)
        pred = labelmap_to_rle_cell(pan_nat, id_meta,
                                    class_min_area=a_map, min_area=1)
        acc.add_image(gt, pred, shape)
    res = acc.result()
    (out_dir / "oof_metrics_v2.json").write_text(json.dumps(res, indent=2))
    log(f"OOF v2 pq={res['pq']:.4f} -> {out_dir / 'oof_metrics_v2.json'}")
    return res


def _is_mosaic_trigger(img_c):
    """Smart trigger: ratio >= 2.2 anywhere, or ratio >= 1.5 on 1024x1024."""
    is_mos, xs, ys, ratio = detect_mosaic_splits(img_c)
    if is_mos:
        return True, xs, ys, ratio
    if img_c.shape[0] == 1024 and img_c.shape[1] == 1024 and ratio >= 1.5:
        return True, xs, ys, ratio
    return False, xs, ys, ratio


def _find_fold_ckpt_v2(ckpt_dir, fold_idx):
    """Resolve v2/v3/v1 fold checkpoint in priority order."""
    base = Path(ckpt_dir)
    names = (
        f"best_v2_ade_fold{fold_idx}.pt",
        f"best_v2_coco_fold{fold_idx}.pt",
        f"best_v2_fold{fold_idx}.pt",
        f"best_v3_ade_fold{fold_idx}.pt",
        f"best_v3_coco_fold{fold_idx}.pt",
        f"best_v3_fold{fold_idx}.pt",
        f"best_v1_fold{fold_idx}.pt",
        f"last_v2_ade_fold{fold_idx}.pt",
        f"last_v2_coco_fold{fold_idx}.pt",
        f"last_v2_fold{fold_idx}.pt",
        f"last_v3_ade_fold{fold_idx}.pt",
        f"last_v3_coco_fold{fold_idx}.pt",
        f"last_v3_fold{fold_idx}.pt",
        f"last_v1_fold{fold_idx}.pt",
    )
    for d in (base / f"fold{fold_idx}", base):
        for name in names:
            p = d / name
            if p.exists():
                return p
    for name in names:
        hits = sorted(base.rglob(name))
        if hits:
            return hits[0]
    return _find_fold_ckpt(ckpt_dir, fold_idx)


def _resolve_ckpt_dirs(args):
    dirs = getattr(args, "ckpt_dirs", None)
    if dirs:
        return list(dirs)
    return [args.ckpt_dir]


def _diag_v2_tasks(args):
    folds = load_or_create_splits(seed=args.split_seed)
    cache_dir = args.cache_dir or str(default_cache_dir())
    buckets = list(args.buckets) if getattr(args, "buckets", None) \
        else list(cv2k.BUCKET_NAMES)
    tasks = []
    for f in args.folds:
        va_ids = _val_items_for_fold(folds, f, cache_dir)
        if args.limit:
            va_ids = va_ids[: args.limit]
        for iid in va_ids:
            for b in buckets:
                tasks.append((f, iid, b))
    return tasks


def _worker_diag_v2(args):
    """GPU worker: multi-arch OOF across requested buckets (rot4+ad+quad)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = load_or_create_splits(seed=args.split_seed)
    cache_dir = args.cache_dir or str(default_cache_dir())
    ckpt_dirs = _resolve_ckpt_dirs(args)
    tasks = _diag_v2_tasks(args)
    tasks = [t for i, t in enumerate(tasks)
             if i % args._nshards == args._worker]
    log(f"[w{args._worker}] diag-v2: {len(tasks)} tasks, "
        f"{len(ckpt_dirs)} ckpt_dirs on {device}")

    by_fold = {}
    for f, iid, b in tasks:
        by_fold.setdefault(f, []).append((iid, b))

    out_items = []
    base_variants = [("d4", v) for v in TTA_MODES[args.tta_mode]]
    for f, lst in by_fold.items():
        models = []
        for di, cdir in enumerate(ckpt_dirs):
            p = _find_fold_ckpt_v2(cdir, f)
            if p is not None:
                m, _, _ = build_model_from_ckpt(p)
                m.to(device).eval()
                models.append((f"d{di}_f{f}", m))
        if not models:
            log(f"[w{args._worker}] fold{f}: no ckpts found, skip {len(lst)}")
            continue
        va_ids = _val_items_for_fold(folds, f, cache_dir)
        cache = {}

        def _get_item(xid):
            if xid not in cache:
                cache[xid] = load_cached(xid, cache_dir)
            return cache[xid]

        for ti, (iid, b) in enumerate(lst):
            item = _get_item(iid)
            pool = ([_get_item(x) for x in va_ids if x != iid][:24]
                    if b in ("B4_mosaic_cutmix", "B5_stacked") else [])
            try:
                img_aug, pan_aug, cats_aug, ohw = cv2k.corrupt_item(
                    item, b, iid=iid, val_pool=pool)
                H0a, W0a = int(ohw[0]), int(ohw[1])
                work_hw = _work_hw((H0a, W0a), args.work_max_side)
                gt_pan, gt_cats = cv2k.build_work_gt(
                    pan_aug, cats_aug, work_hw)
                variants = build_adaptive_variants(
                    img_aug, base_variants, adaptive=True)
                trig_q, xs, ys, _ratio = _is_mosaic_trigger(img_aug)
                all_cands = []
                view_specs = []
                for mi, (mid, m) in enumerate(models):
                    vo = mi * 100
                    cs = extract_candidates_fast(
                        m, img_aug, (H0a, W0a), device, T=args.img_size,
                        variants=variants, score_thr=0.05,
                        mask_thr=args.mask_thr, topk=args.topk,
                        work_max_side=args.work_max_side, view_offset=vo)
                    for c in cs:
                        c["model"] = mid
                    all_cands.extend(cs)
                    for vi in range(len(variants)):
                        view_specs.append((mid, vo + vi, None))
                    if trig_q:
                        qvo = mi * 100 + 1000
                        qc = extract_quadrant_candidates(
                            m, img_aug, (H0a, W0a), device, xs, ys,
                            T=args.img_size, score_thr=0.05,
                            mask_thr=args.mask_thr, topk=args.topk,
                            work_max_side=args.work_max_side,
                            view_offset=qvo)
                        for c in qc:
                            c["model"] = mid
                        all_cands.extend(qc)
                        view_specs.extend(quadrant_view_specs(
                            img_aug.shape[:2], work_hw, xs, ys,
                            view_offset=qvo, model_id=mid))
                fused = fuse_candidates_v2(
                    all_cands, orig_hw=(H0a, W0a), view_specs=view_specs)
                out_items.append(_make_diag_item(
                    iid, f, b, fused, gt_pan, gt_cats, work_hw, (H0a, W0a)))
            except Exception as e:                                # noqa: BLE001
                log(f"[w{args._worker}] FAIL diag-v2 {iid}/{b}: {e}")
            if (ti + 1) % 30 == 0:
                log(f"[w{args._worker}] diag-v2 fold{f} {ti+1}/{len(lst)}")
        for _, m in models:
            del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_w{args._worker}" if args._nshards > 1 else ""
    p = out_dir / f"diag_v2_items{suffix}.pkl"
    with open(p, "wb") as fh:
        pickle.dump(out_items, fh, protocol=4)
    log(f"[w{args._worker}] wrote diag-v2 {len(out_items)} items -> {p.name}")


def _run_diag_v2_eval(args):
    out_dir = Path(args.out_dir)
    items = []
    for k in range(max(1, int(args._nshards))):
        p = out_dir / f"diag_v2_items{'_w' + str(k) if args._nshards > 1 else ''}.pkl"
        if p.exists():
            with open(p, "rb") as fh:
                items.extend(pickle.load(fh))
    if not items:
        raise RuntimeError("no diag-v2 items produced")
    log(f"diag-v2: {len(items)} items loaded, running sweep")
    params, by_bucket, proxy = oof_sweep_fast(
        items, progress_cb=lambda m: log(f"sweep: {m}"))
    post2 = dict(params)
    post2.update({
        "use_adaptive_restore": True,
        "use_quadrant_mosaic": True,
        "mask_thr": args.mask_thr,
        "iou_thr": 0.5,
        "tta": True,
        "tta_mode": args.tta_mode,
        "work_max_side": args.work_max_side,
        "chosen_pq_proxy": proxy["pq"],
        "per_bucket_pq": {b: v["pq"] for b, v in by_bucket.items()},
        "per_class_pq": {str(c): v["PQ"]
                         for c, v in proxy["per_class"].items()},
        "n_items": len(items),
        "ckpt_dirs": _resolve_ckpt_dirs(args),
    })
    pp_out = Path(args.out_postproc) if getattr(args, "out_postproc", None) \
        else (out_dir / "postproc_v2.json")
    pp_out.parent.mkdir(parents=True, exist_ok=True)
    pp_out.write_text(json.dumps(post2, indent=2))
    rep_out = out_dir / "diag_v2_buckets.json"
    rep_out.write_text(json.dumps({
        "pq_testproxy": proxy["pq"],
        "per_bucket": {b: v["pq"] for b, v in by_bucket.items()},
        "per_class": post2["per_class_pq"],
        "params": params,
    }, indent=2))
    log(f"DIAG-V2 DONE PQ_proxy={proxy['pq']:.4f} "
        f"buckets={ {b: round(v['pq'], 4) for b, v in by_bucket.items()} } "
        f"-> {pp_out}")
    for p in out_dir.glob("diag_v2_items*.pkl"):
        p.unlink()
    return post2


def run_diag_v2(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args._worker >= 0:
        _worker_diag_v2(args)
        return {}
    for p in out_dir.glob("diag_v2_items*.pkl"):
        p.unlink()
    avail = torch.cuda.device_count() if torch.cuda.is_available() else 0
    n_use = min(args.n_gpus, avail) if (args.parallel_gpus and avail >= 2) else 1
    if n_use >= 2:
        procs = []
        flags = ("folds", "ckpt-dir", "ckpt-dirs", "buckets", "cache-dir",
                 "data-dir", "out-dir", "postproc", "out-postproc",
                 "img-size", "max-side", "tta-mode", "topk", "mask-thr",
                 "work-max-side", "limit", "split-seed")
        for k in range(n_use):
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(k)
            cmd = _build_worker_cmd(args, "diag-v2", k, n_use, flags)
            log(f"spawn diag-v2 gpu{k}")
            procs.append(subprocess.Popen(cmd, env=env))
        rc = [p.wait() for p in procs]
        if any(r != 0 for r in rc):
            raise RuntimeError(f"diag-v2 workers failed: {rc}")
        args._nshards = n_use
    else:
        args._worker = 0
        args._nshards = 1
        _worker_diag_v2(args)
    return _run_diag_v2_eval(args)


def _export_pseudo_npz(pseudo_dir, iid, img_c, orig_hw, fused,
                       thing_thr=0.55, stuff_thr=0.50, min_segs=2):
    """Save high-confidence pseudo labels as cache_v1-compatible .npz."""
    pan_w, cats_w = paint_work_v2(
        fused, score_thr=thing_thr, min_area=128, max_segs=195,
        stuff_thr=stuff_thr,
        class_score_thr={2: thing_thr, 3: thing_thr, 4: thing_thr},
        class_min_area={1: 128, 2: 128, 3: 128, 4: 128})
    Hc, Wc = img_c.shape[:2]
    H0, W0 = int(orig_hw[0]), int(orig_hw[1])
    if pan_w.size == 0 or int(pan_w.max()) == 0:
        return False
    if pan_w.shape[:2] != (Hc, Wc):
        pan_c = cv2.resize(pan_w.astype(np.float32), (Wc, Hc),
                           interpolation=cv2.INTER_NEAREST).astype(np.int32)
    else:
        pan_c = pan_w.astype(np.int32)
    present = np.unique(pan_c[pan_c > 0])
    if present.size < int(min_segs):
        return False
    lut = np.zeros(int(pan_c.max()) + 1, dtype=np.int32)
    seg_cats, seg_areas = [], []
    for nid, old in enumerate(present.tolist(), start=1):
        c = int(cats_w[old]) if old < cats_w.size else 1
        if c not in (1, 2, 3, 4):
            continue
        lut[old] = nid
        seg_cats.append(c)
        seg_areas.append(int((pan_c == old).sum()))
    if len(seg_cats) < int(min_segs):
        return False
    pan_out = lut[pan_c].astype(np.int32)
    seg_ids = np.arange(len(seg_cats), dtype=np.int32)
    np.savez_compressed(
        Path(pseudo_dir) / f"{iid}.npz",
        img=img_c.astype(np.uint8),
        pan=pan_out,
        seg_ids=seg_ids,
        seg_cats=np.asarray(seg_cats, dtype=np.int32),
        seg_areas=np.asarray(seg_areas, dtype=np.int64),
        orig_hw=np.asarray([H0, W0], dtype=np.int32))
    return True


def _worker_test(args):
    """GPU worker: multi-arch test shard -> rows json (+ optional pseudo npz)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = args.data_dir or default_data_dir()
    post = {}
    pp = Path(args.postproc)
    if pp.exists():
        post = json.loads(pp.read_text())
    score_thr = args.score_thr if args.score_thr is not None \
        else post.get("score_thr", 0.35)
    min_area = args.min_area if args.min_area is not None \
        else post.get("min_area", 16)
    stuff_thr = post.get("stuff_thr", score_thr)
    ov_thr = float(post.get("overlap_thr", 0.0))
    class_score_thr = post.get("class_score_thr")
    class_min_area = post.get("class_min_area")
    mask_thr = post.get("mask_thr", args.mask_thr)
    adaptive = bool(post.get("use_adaptive_restore", args.adaptive_restore))
    quadrant = bool(post.get("use_quadrant_mosaic", args.quadrant_mosaic))

    test_dir = Path(data_dir) / "test" / "images"
    if not test_dir.exists():
        test_dir = Path(data_dir) / "test"
    imgs = sorted(p for p in test_dir.iterdir()
                  if p.suffix.lower() in
                  {".jpg", ".jpeg", ".png", ".webp", ".bmp"})
    if args.limit:
        imgs = imgs[: args.limit]
    imgs = [p for i, p in enumerate(imgs)
            if i % args._nshards == args._worker]
    log(f"[w{args._worker}] test shard {len(imgs)} imgs on {device}")

    models = []
    for di, cdir in enumerate(_resolve_ckpt_dirs(args)):
        for f in args.folds:
            p = _find_fold_ckpt_v2(cdir, f)
            if p is not None:
                m, _, _ = build_model_from_ckpt(p)
                m.to(device).eval()
                models.append((f"d{di}_f{f}", m))
    if not models:
        raise FileNotFoundError("no fold checkpoints")
    log(f"[w{args._worker}] loaded {len(models)} model checkpoints")

    pseudo_dir = getattr(args, "export_pseudo_dir", None)
    if pseudo_dir:
        Path(pseudo_dir).mkdir(parents=True, exist_ok=True)
    n_pseudo = 0
    save_fused = getattr(args, "save_fused_pkl", None)
    fused_map = {} if save_fused else None

    rows = []
    for ii, p in enumerate(imgs):
        iid = p.stem
        img_c, (H0, W0), _ = load_image_like_cache(p, args.max_side)
        work_hw = _work_hw((H0, W0), args.work_max_side)
        variants = build_adaptive_variants(
            img_c, TTA_MODES[args.tta_mode], adaptive=adaptive)
        all_cands = []
        view_specs = []
        is_mos = xs = ys = None
        if quadrant:
            is_mos, xs, ys, _ratio = _is_mosaic_trigger(img_c)
        for mi, (mid, m) in enumerate(models):
            vo = mi * 100
            cs = extract_candidates_fast(
                m, img_c, (H0, W0), device, T=args.img_size,
                variants=variants, score_thr=0.05, mask_thr=mask_thr,
                topk=args.topk, work_max_side=args.work_max_side,
                view_offset=vo)
            for c in cs:
                c["model"] = mid
            all_cands.extend(cs)
            for vi in range(len(variants)):
                view_specs.append((mid, vo + vi, None))
            if quadrant and is_mos:
                qvo = mi * 100 + 1000
                qc = extract_quadrant_candidates(
                    m, img_c, (H0, W0), device, xs, ys, T=args.img_size,
                    score_thr=0.05, mask_thr=mask_thr, topk=args.topk,
                    work_max_side=args.work_max_side,
                    view_offset=qvo)
                for c in qc:
                    c["model"] = mid
                all_cands.extend(qc)
                view_specs.extend(quadrant_view_specs(
                    img_c.shape[:2], work_hw, xs, ys,
                    view_offset=qvo, model_id=mid))
        fused = fuse_candidates_v2(all_cands, orig_hw=(H0, W0),
                                   view_specs=view_specs)
        if fused_map is not None:
            fused_map[iid] = fused
        if pseudo_dir and _export_pseudo_npz(
                pseudo_dir, iid, img_c, (H0, W0), fused,
                thing_thr=getattr(args, "pseudo_thing_thr", 0.55),
                stuff_thr=getattr(args, "pseudo_stuff_thr", 0.50),
                min_segs=getattr(args, "pseudo_min_segs", 2)):
            n_pseudo += 1
        pan_nat, id_meta = paint_from_fused_v2(
            fused, score_thr=score_thr, min_area=min_area, max_segs=200,
            stuff_thr=stuff_thr, class_score_thr=class_score_thr,
            class_min_area=class_min_area, overlap_thr=ov_thr)
        cell = labelmap_to_rle_cell(pan_nat, id_meta,
                                    class_min_area=class_min_area,
                                    min_area=min_area)
        rows.append(make_row(iid, cell))
        if (ii + 1) % 25 == 0:
            log(f"[w{args._worker}] test {ii+1}/{len(imgs)}")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_w{args._worker}" if args._nshards > 1 else ""
    with open(out / f"test_rows{suffix}.json", "w") as fh:
        json.dump(rows, fh)
    if fused_map is not None:
        if args._nshards > 1:
            fp_shard = out / f"test_fused_w{args._worker}.pkl"
        else:
            fp_shard = Path(save_fused)
            fp_shard.parent.mkdir(parents=True, exist_ok=True)
        with open(fp_shard, "wb") as fh:
            pickle.dump(fused_map, fh, protocol=4)
    log(f"[w{args._worker}] wrote {len(rows)} rows"
        + (f" (pseudo={n_pseudo})" if pseudo_dir else ""))


def run_test_v2(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args._worker >= 0:
        _worker_test(args)
        return {}
    for p in out_dir.glob("test_rows*.json"):
        p.unlink()
    for p in out_dir.glob("test_fused_w*.pkl"):
        p.unlink()
    avail = torch.cuda.device_count() if torch.cuda.is_available() else 0
    n_use = min(args.n_gpus, avail) if (args.parallel_gpus and avail >= 2) else 1
    if n_use >= 2:
        procs = []
        flags = ("folds", "ckpt-dir", "ckpt-dirs", "cache-dir", "data-dir",
                 "out-dir", "postproc", "out-csv", "img-size", "max-side",
                 "tta-mode", "topk", "score-thr", "min-area", "mask-thr",
                 "work-max-side", "limit", "split-seed", "adaptive-restore",
                 "quadrant-mosaic", "export-pseudo-dir", "save-fused-pkl",
                 "pseudo-thing-thr", "pseudo-stuff-thr", "pseudo-min-segs")
        for k in range(n_use):
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(k)
            cmd = _build_worker_cmd(args, "test", k, n_use, flags)
            log(f"spawn test gpu{k}: ... {' '.join(cmd[-6:])}")
            procs.append(subprocess.Popen(cmd, env=env))
        rc = [p.wait() for p in procs]
        if any(r != 0 for r in rc):
            raise RuntimeError(f"test workers failed: {rc}")
        args._nshards = n_use
    else:
        args._worker = 0
        args._nshards = 1
        _worker_test(args)
    import pandas as pd
    from common.submission import save_and_validate_submission
    data_dir = args.data_dir or default_data_dir()
    rows = []
    for k in range(args._nshards):
        p = out_dir / f"test_rows{'_w' + str(k) if args._nshards > 1 else ''}.json"
        if p.exists():
            rows.extend(json.loads(p.read_text()))
    sample = Path(data_dir) / "sample_submission.csv"
    if not sample.exists():
        sample = Path(data_dir) / "test" / "sample_submission.csv"
    samp = pd.read_csv(sample)
    row_by_id = {r["image_id"]: r for r in rows}
    rows = [{"image_id": iid,
             "segments": row_by_id.get(iid, {"segments": "[]"})["segments"]}
            for iid in samp["image_id"].tolist()]
    from PIL import Image
    test_dir = Path(data_dir) / "test" / "images"
    if not test_dir.exists():
        test_dir = Path(data_dir) / "test"
    sizes = {}
    for p in test_dir.iterdir():
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            with Image.open(p) as im:
                sizes[p.stem] = im.size[::-1]
    out_csv = Path(args.out_csv) if getattr(args, "out_csv", None) \
        else (out_dir / "submission_v1_1.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df2, stats = save_and_validate_submission(rows, sample, sizes, out_csv)
    log(f"TEST DONE -> {out_csv}")

    save_fused = getattr(args, "save_fused_pkl", None)
    if save_fused and n_use >= 2:
        merged_fused = {}
        for k in range(n_use):
            sp = out_dir / f"test_fused_w{k}.pkl"
            if sp.exists():
                with open(sp, "rb") as fh:
                    merged_fused.update(pickle.load(fh))
                sp.unlink()
        fp_out = Path(save_fused)
        fp_out.parent.mkdir(parents=True, exist_ok=True)
        with open(fp_out, "wb") as fh:
            pickle.dump(merged_fused, fh, protocol=4)
        log(f"SAVED FUSED ({len(merged_fused)} imgs) -> {fp_out}")

    pseudo_dir = getattr(args, "export_pseudo_dir", None)
    if pseudo_dir and Path(pseudo_dir).exists():
        accepted = []
        cls_cnt = {"1": 0, "2": 0, "3": 0, "4": 0}
        for zp in sorted(Path(pseudo_dir).glob("*.npz")):
            with np.load(zp) as z:
                sc = z["seg_cats"].tolist()
            accepted.append(zp.stem)
            for c in sc:
                if str(c) in cls_cnt:
                    cls_cnt[str(c)] += 1
        man = {"accepted_ids": accepted, "count": len(accepted),
               "per_class": cls_cnt,
               "thing_thr": getattr(args, "pseudo_thing_thr", 0.55),
               "stuff_thr": getattr(args, "pseudo_stuff_thr", 0.50)}
        (Path(pseudo_dir) / "pseudo_manifest.json").write_text(
            json.dumps(man, indent=2))
        log(f"PSEUDO EXPORT: {len(accepted)} imgs, cls={cls_cnt} -> {pseudo_dir}")
    return stats


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["diag-v1", "diag-v2", "oof", "test"],
                    default=None)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--ckpt-dir", default="ghani/task4/models/v1")
    ap.add_argument("--ckpt-dirs", nargs="+", default=None)
    ap.add_argument("--buckets", nargs="+", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", default="ghani/task4/results/v2")
    ap.add_argument("--postproc",
                    default="ghani/task4/results/v1/postproc_v1.json")
    ap.add_argument("--out-postproc", default=None)
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--save-fused-pkl", default=None)
    ap.add_argument("--export-pseudo-dir", default=None)
    ap.add_argument("--pseudo-thing-thr", type=float, default=0.55)
    ap.add_argument("--pseudo-stuff-thr", type=float, default=0.50)
    ap.add_argument("--pseudo-min-segs", type=int, default=2)
    ap.add_argument("--img-size", type=int, default=896)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--work-max-side", type=int, default=WORK_MAX_SIDE)
    ap.add_argument("--tta-mode", choices=["none", "flip", "rot4", "d4"],
                    default="rot4")
    ap.add_argument("--topk", type=int, default=200)
    ap.add_argument("--score-thr", type=float, default=None)
    ap.add_argument("--min-area", type=int, default=None)
    ap.add_argument("--mask-thr", type=float, default=0.35)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--adaptive-restore", action="store_true")
    ap.add_argument("--quadrant-mosaic", action="store_true")
    ap.add_argument("--eval-ablation-b", action="store_true", default=True)
    ap.add_argument("--eval-ablation-c", action="store_true", default=True)
    ap.add_argument("--parallel-gpus", action="store_true")
    ap.add_argument("--n-gpus", type=int, default=2)
    ap.add_argument("--_worker", type=int, default=-1)
    ap.add_argument("--_nshards", type=int, default=1)
    args = ap.parse_args()
    args.limit = args.limit or None
    args._nshards = max(1, args._nshards)

    if args.mode == "diag-v1":
        run_diag_v1(args)
    elif args.mode == "diag-v2":
        run_diag_v2(args)
    elif args.mode == "oof":
        run_oof_v2(args)
    elif args.mode == "test":
        run_test_v2(args)
    else:
        ap.error("specify --mode diag-v1|diag-v2|oof|test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
