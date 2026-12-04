"""Task-4 v1 inference — TTA (D4) + Mask-WBF consensus + OOF + test.

Modes:
  --mode oof   : each val-fold image predicted ONLY by its own fold ckpt
                 (+TTA consensus). Writes oof_predictions.json AND runs
                 the post-processing threshold sweep -> postproc_v1.json.
  --mode test  : every test image predicted by ALL available fold ckpts
                 (+TTA) fused by Mask-WBF consensus -> submission CSV
                 validated by common/submission.py.

Pipeline per image:
  cached/img (<=1280) -> 8 D4 variants -> deterministic center letterbox
  896 -> Mask2Former -> per-query (class prob, mask prob) candidates ->
  inverse-D4 -> native-res bool masks -> Mask-WBF clustering (same-class
  IoU>0.5, score-weighted mask vote) -> greedy zero-overlap paint ->
  <=1 Stuff -> RLE segments.

Everything runs offline from checkpoint['config'] (no HF download).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as Fn

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent
for _p in [_SRC, _SRC / "common", _HERE]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from v1 import HF_TO_CAT, CAT_TO_HF, MODEL_ID            # noqa: E402
from v1.dataset_v1 import load_gt_map, default_cache_dir, default_data_dir  # noqa: E402
from v1.train_v1 import build_model_from_ckpt             # noqa: E402
from common.splits import load_or_create_splits, train_val_ids  # noqa: E402
from common.rle import encode_rle, decode_rle             # noqa: E402

IMAGE_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGE_STD = np.array([0.229, 0.224, 0.225], np.float32)
T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


# ------------------------------------------------------------ transforms
def d4_apply(img, variant):
    """variant = (rot_k, flip_lr). rot90 k then optional fliplr."""
    k, flip = variant
    if k:
        img = np.rot90(img, k)
    if flip:
        img = np.fliplr(img)
    return np.ascontiguousarray(img)


def d4_invert(mask, variant, out_hw):
    "" "Inverse of d4_apply for a mask; returns (Hc,Wc)->resize->out_hw."""
    k, flip = variant
    if flip:
        mask = np.fliplr(mask)
    if k:
        mask = np.rot90(mask, (-k) % 4)
    return mask


D4_VARIANTS = [(k, f) for k in range(4) for f in (0, 1)]
TTA_MODES = {
    "none": [(0, 0)],
    "flip": [(0, 0), (0, 1)],
    "rot4": [(0, 0), (1, 0), (2, 0), (3, 0)],
    "d4": D4_VARIANTS,
}


def _work_hw(orig_hw, work_max_side=512):
    H0, W0 = int(orig_hw[0]), int(orig_hw[1])
    if work_max_side is None or max(H0, W0) <= work_max_side:
        return H0, W0
    sc = work_max_side / max(H0, W0)
    return max(1, int(round(H0 * sc))), max(1, int(round(W0 * sc)))


def _find_fold_ckpt(ckpt_dir, fold_idx):
    base = Path(ckpt_dir)
    names = (
        f"best_v1_fold{fold_idx}.pt",
        f"last_v1_fold{fold_idx}.pt",
        "best_v1_fold.pt",
        "last_v1_fold.pt",
    )
    for d in (base / f"fold{fold_idx}", base):
        for name in names[:2] if d == base else names:
            p = d / name
            if p.exists():
                return p
    for pat in (f"best_v1_fold{fold_idx}.pt", f"last_v1_fold{fold_idx}.pt"):
        hits = sorted(base.rglob(pat))
        if hits:
            return hits[0]
    return None


def _resolve_variants(args, post=None):
    if not getattr(args, "tta", True):
        return TTA_MODES["none"]
    mode = getattr(args, "tta_mode", None)
    if mode is None and post:
        mode = post.get("tta_mode")
    if not mode:
        mode = "rot4"
    return TTA_MODES.get(mode, TTA_MODES["rot4"])


def letterbox_eval(img, T=896):
    """Deterministic centered letterbox (mirrors augment._letterbox
    center=True). Returns (canvas, (y0,x0,nH,nW))."""
    H, W = img.shape[:2]
    fit = min(T / H, T / W)
    nH, nW = max(1, int(round(H * fit))), max(1, int(round(W * fit)))
    img_r = cv2.resize(img, (nW, nH), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((T, T, 3), dtype=np.uint8)
    if nH <= T and nW <= T:
        y0, x0 = (T - nH) // 2, (T - nW) // 2
        out[y0:y0 + nH, x0:x0 + nW] = img_r
    else:
        y0 = (nH - T) // 2
        x0 = (nW - T) // 2
        out[:] = img_r[y0:y0 + T, x0:x0 + T]
        nH, nW = T, T
        y0 = x0 = 0
    return out, (y0, x0, nH, nW)


def load_image_like_cache(path, max_side=1280):
    """PIL convert('RGB'), NO exif transpose, downscale max_side —
    identical rule to cache_v1."""
    from PIL import Image
    im = Image.open(path)
    im.load()
    img = np.asarray(im.convert("RGB"))
    H0, W0 = img.shape[:2]
    scale = min(1.0, max_side / max(H0, W0))
    Hc, Wc = max(1, int(round(H0 * scale))), max(1, int(round(W0 * scale)))
    if (Hc, Wc) != (H0, W0):
        img = cv2.resize(img, (Wc, Hc), interpolation=cv2.INTER_LINEAR)
    im.close()
    return img, (H0, W0), (Hc, Wc)


# ------------------------------------------------------- candidate extract
def _prep_tensor(canvas, device):
    import torch
    x = canvas.astype(np.float32) / 255.0
    x = (x - IMAGE_MEAN[None, None, :]) / IMAGE_STD[None, None, :]
    return torch.from_numpy(
        x.transpose(2, 0, 1)[None].copy()).to(device)


@torch.no_grad()
def extract_candidates(model, img_c, orig_hw, device, T=896,
                       variants=None, score_thr=0.05, mask_thr=0.35,
                       topk=200, min_area_native=6, work_max_side=512):
    """Run TTA views -> list of candidate segs at compact working res.

    Each candidate: {"cat": int, "mask": bool (Hw,Ww), "score": float,
                     "view": int, "orig_hw": (H0,W0)}
    """
    import torch
    H0, W0 = int(orig_hw[0]), int(orig_hw[1])
    Hc, Wc = img_c.shape[:2]
    Hw, Ww = _work_hw((H0, W0), work_max_side)
    min_area_w = max(1, int(round(min_area_native * (Hw * Ww) / max(1, H0 * W0))))
    if variants is None:
        variants = TTA_MODES["rot4"]
    cands = []
    amp = device.type == "cuda"
    for vi, var in enumerate(variants):
        im_v = d4_apply(img_c, var)
        canvas, (y0, x0, nHv, nWv) = letterbox_eval(im_v, T)
        pv = _prep_tensor(canvas, device)
        pm = torch.ones(1, T, T, device=device)
        with torch.autocast(device_type="cuda" if amp else "cpu",
                            dtype=torch.float16, enabled=amp):
            out = model(pixel_values=pv, pixel_mask=pm)
        cls_logits = out.class_queries_logits[0].float()      # (Nq, C+1)
        msk_prob = torch.sigmoid(
            out.masks_queries_logits[0].float())              # (Nq,h,w)
        cls_prob = torch.softmax(cls_logits, dim=-1)
        n_labels = cls_prob.shape[-1] - 1                    # no-obj idx
        h, w = msk_prob.shape[-2:]
        best_cls = cls_prob[:, :n_labels].argmax(-1)
        best_prob = cls_prob.gather(
            1, best_cls[:, None]).squeeze(1)
        # rank queries: cls prob * mask max (all on GPU, cheap)
        pre = best_prob * msk_prob.flatten(1).amax(1)
        order = torch.argsort(pre, descending=True)[:topk]
        # content box mapped into logit coords
        sy, sx = h / T, w / T
        y0l, x0l = int(round(y0 * sy)), int(round(x0 * sx))
        nHl = max(1, int(round(nHv * sy)))
        nWl = max(1, int(round(nWv * sx)))
        for qi in order.tolist():
            qi = int(qi)
            cprob = float(best_prob[qi])
            if cprob < score_thr:
                continue
            hf_id = int(best_cls[qi])
            cat = HF_TO_CAT.get(hf_id)
            if cat is None:
                continue
            crop_t = msk_prob[qi, y0l:y0l + nHl, x0l:x0l + nWl]
            if crop_t.numel() == 0:
                continue
            crop = Fn.interpolate(
                crop_t[None, None], size=(nHv, nWv),
                mode="bilinear", align_corners=False
            )[0, 0].cpu().numpy()
            mvar = crop > mask_thr
            if not mvar.any():
                continue
            score = cprob * float(crop[mvar].mean())
            if score < score_thr:
                continue
            minv = d4_invert(mvar.astype(np.uint8), var, (Hc, Wc))
            if minv.shape[:2] == (Hw, Ww):
                mwork = minv.astype(bool)
            else:
                mwork = cv2.resize(minv.astype(np.uint8), (Ww, Hw),
                                   interpolation=cv2.INTER_NEAREST
                                   ).astype(bool)
            area = int(mwork.sum())
            if area < min_area_w:
                continue
            cands.append({"cat": cat, "mask": mwork,
                          "score": float(score), "view": vi,
                          "orig_hw": (H0, W0)})
    return cands


# ------------------------------------------------------------- consensus
def _small_mask(mask, max_dim=128):
    h, w = mask.shape
    if max(h, w) <= max_dim:
        return mask.astype(bool)
    sc = max_dim / max(h, w)
    nh, nw = max(1, int(round(h * sc))), max(1, int(round(w * sc)))
    return cv2.resize(mask.astype(np.uint8), (nw, nh),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


def _iou_small(a, b):
    inter = int(np.count_nonzero(a & b))
    if inter == 0:
        return 0.0
    return inter / int(np.count_nonzero(a | b))


def fuse_candidates_compact(cands, n_views=None, iou_thr=0.5, orig_hw=None):
    """Cluster Thing candidates & pixel-merge Stuff at working resolution.

    Returns lightweight dict (~200KB/img) holding RLE-encoded fused Things
    and quantized uint8 Stuff probability map at working resolution.
    """
    if not cands:
        hw = tuple(int(x) for x in orig_hw) if orig_hw else (0, 0)
        return {"work_hw": hw, "orig_hw": hw, "stuff_u8": None, "things": []}

    Hw, Ww = cands[0]["mask"].shape[:2]
    if orig_hw is not None:
        H0, W0 = int(orig_hw[0]), int(orig_hw[1])
    else:
        ohw = cands[0].get("orig_hw")
        H0, W0 = (int(ohw[0]), int(ohw[1])) if ohw else (Hw, Ww)

    stuff_acc = np.zeros((Hw, Ww), dtype=np.float32)
    has_stuff = False
    things = []
    for c in cands:
        m = c["mask"]
        if m.shape[:2] != (Hw, Ww):
            m = cv2.resize(m.astype(np.uint8), (Ww, Hw),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
        cat = int(c["cat"])
        sc = float(c["score"])
        if cat == 1:
            has_stuff = True
            if n_views is not None:
                stuff_acc[m] += sc
            else:
                stuff_acc = np.maximum(
                    stuff_acc, m.astype(np.float32) * sc)
        elif cat in (2, 3, 4):
            things.append({
                "cat": cat, "mask": m, "score": sc,
                "model": c.get("model"), "view": c.get("view"),
                "small": _small_mask(m),
            })

    stuff_u8 = None
    if has_stuff:
        if n_views is not None:
            stuff_prob = stuff_acc / float(max(1, n_views))
        else:
            stuff_prob = stuff_acc
        stuff_prob = np.minimum(np.maximum(stuff_prob, 0.0), 1.0)
        stuff_u8 = np.round(stuff_prob * 255.0).astype(np.uint8)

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
            clusters.append({"cat": c["cat"], "members": [c], "views": vset})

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
        denom = float(max(1, n_views)) if n_views is not None else float(len(mem))
        cons_score = min(1.0, sum(float(m["score"]) for m in mem) / denom)
        fused_things.append({
            "cat": int(cl["cat"]),
            "score": float(cons_score),
            "rle": encode_rle(fmask),
        })
    fused_things.sort(key=lambda s: -s["score"])
    return {
        "work_hw": (Hw, Ww),
        "orig_hw": (H0, W0),
        "stuff_u8": stuff_u8,
        "things": fused_things,
    }


def _resolve_thresholds(score_thr=0.30, min_area=8, stuff_thr=None,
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


def paint_from_fused(fused_obj, score_thr=0.30, min_area=8, max_segs=200,
                     stuff_thr=None, class_score_thr=None,
                     class_min_area=None):
    """Paint Things (score desc) then Stuff on unclaimed pixels at working
    res, and resize the single int32 label map ONCE to native (H0, W0)."""
    Hw, Ww = fused_obj["work_hw"]
    H0, W0 = fused_obj["orig_hw"]
    if Hw == 0 or Ww == 0:
        return np.zeros((0, 0), dtype=np.int32), {}

    st_thr, s_thr, a_thr = _resolve_thresholds(
        score_thr, min_area, stuff_thr, class_score_thr, class_min_area)
    area_scale = (H0 * W0) / float(max(1, Hw * Ww))
    pan_w = np.zeros((Hw, Ww), dtype=np.int32)
    id_meta = {}
    next_id = 1
    has_stuff_u8 = fused_obj["stuff_u8"] is not None
    max_things = max(0, max_segs - 1) if has_stuff_u8 else max_segs

    things = sorted(fused_obj["things"], key=lambda s: -s["score"])
    n_things = 0
    for t in things:
        if n_things >= max_things:
            break
        cat = int(t["cat"])
        sc = float(t["score"])
        if sc < s_thr.get(cat, score_thr):
            continue
        fmask = decode_rle({"size": [Hw, Ww], "counts": t["rle"]})
        keep = fmask & (pan_w == 0)
        est_area = int(keep.sum()) * area_scale
        # keep slight margin (0.8x) at working res; final exact area check runs at native res
        if est_area < 0.8 * a_thr.get(cat, min_area) or not keep.any():
            continue
        pan_w[keep] = next_id
        id_meta[next_id] = (cat, sc)
        next_id += 1
        n_things += 1

    if has_stuff_u8 and len(id_meta) < max_segs:
        stuff_prob = fused_obj["stuff_u8"].astype(np.float32) / 255.0
        stuff_keep = (stuff_prob >= st_thr - 1e-6) & (pan_w == 0)
        if stuff_keep.any() and int(stuff_keep.sum()) * area_scale >= 0.8 * a_thr.get(1, min_area):
            pan_w[stuff_keep] = next_id
            id_meta[next_id] = (1, float(stuff_prob[stuff_keep].mean()))

    if (Hw, Ww) != (H0, W0):
        pan_nat = cv2.resize(pan_w, (W0, H0), interpolation=cv2.INTER_NEAREST)
    else:
        pan_nat = pan_w
    return pan_nat.astype(np.int32), id_meta


def labelmap_to_rle_cell(pan_nat, id_meta, class_min_area=None, min_area=1):
    """Extract per-segment RLE dicts one segment at a time (tiny RAM)."""
    if pan_nat.size == 0 or not id_meta:
        return []
    H0, W0 = pan_nat.shape[:2]
    a_thr = {1: int(min_area), 2: int(min_area),
             3: int(min_area), 4: int(min_area)}
    if class_min_area:
        for k, v in class_min_area.items():
            a_thr[int(k)] = int(v)
    ids = np.unique(pan_nat[pan_nat > 0])
    out = []
    for sid in ids.tolist():
        meta = id_meta.get(int(sid))
        if meta is None:
            continue
        cat, _ = meta
        m = (pan_nat == int(sid))
        if int(m.sum()) < a_thr.get(cat, min_area):
            continue
        out.append({
            "category_id": int(cat),
            "segmentation": {"size": [int(H0), int(W0)],
                             "counts": encode_rle(m)},
        })
    return out


def mask_wbf(cands, score_thr=0.30, iou_thr=0.5, min_area=8,
             max_segs=200, n_views=None, orig_hw=None, stuff_thr=None,
             class_score_thr=None, class_min_area=None):
    """Cluster & fuse candidates via compact WBF, paint zero-overlap label map,
    and return native-res [{'category_id','mask','score'}]."""
    fused_obj = fuse_candidates_compact(
        cands, n_views=n_views, iou_thr=iou_thr, orig_hw=orig_hw)
    pan_nat, id_meta = paint_from_fused(
        fused_obj, score_thr=score_thr, min_area=min_area,
        max_segs=max_segs, stuff_thr=stuff_thr,
        class_score_thr=class_score_thr, class_min_area=class_min_area)
    if not id_meta or pan_nat.size == 0:
        return []
    _, _, a_thr = _resolve_thresholds(
        score_thr, min_area, stuff_thr, class_score_thr, class_min_area)
    ids = np.unique(pan_nat[pan_nat > 0])
    out = []
    for sid in ids.tolist():
        meta = id_meta.get(int(sid))
        if meta is None:
            continue
        cat, sc = meta
        m = (pan_nat == int(sid))
        if int(m.sum()) < a_thr.get(cat, min_area):
            continue
        out.append({"category_id": int(cat), "mask": m, "score": float(sc)})
    out.sort(key=lambda s: -s["score"])
    return out


# ------------------------------------------------------------- PQ accum
class PQAcc:
    """Incremental per-class TP/FP/FN/iou accumulator (mirrors pq_score)."""
    def __init__(self):
        self.iou = {c: 0.0 for c in (1, 2, 3, 4)}
        self.tp = {c: 0 for c in (1, 2, 3, 4)}
        self.fp = {c: 0 for c in (1, 2, 3, 4)}
        self.fn = {c: 0 for c in (1, 2, 3, 4)}
        self.gp = {c: 0 for c in (1, 2, 3, 4)}
        self.pp = {c: 0 for c in (1, 2, 3, 4)}
        self.n = 0

    def add_image(self, gt_segs, pred_segs, shape):
        from common.pq_metric import pq_score
        r = pq_score({"x": (shape, gt_segs)},
                     {"x": (shape, pred_segs)}, strict=True)
        pc = r["per_class"]
        for c in (1, 2, 3, 4):
            d = pc[c]
            self.iou[c] += d["iou_sum"]
            self.tp[c] += d["TP"]
            self.fp[c] += d["FP"]
            self.fn[c] += d["FN"]
            self.gp[c] += d["gt_present"]
            self.pp[c] += d["pred_present"]
        self.n += 1

    def result(self):
        vals = []
        out = {}
        for c in (1, 2, 3, 4):
            t, f, n = self.tp[c], self.fp[c], self.fn[c]
            den = t + 0.5 * f + 0.5 * n
            present = self.gp[c] > 0 or self.pp[c] > 0
            pq = self.iou[c] / den if den > 0 else 0.0
            out[c] = {"PQ": pq, "TP": t, "FP": f, "FN": n}
            if present:
                vals.append(pq)
        return {"pq": float(np.mean(vals)) if vals else 1.0,
                "n_images": self.n, "per_class": out}


def oof_sweep(cands_by_iid, sweep):
    """Testable core: cands_by_iid = {iid: (cands, gt_segs, shape, fold)}.
    For each (score_thr, min_area) config: fuse permissively once per
    image, filter fused segs, score vs GT with strict pq_score.
    Returns ({cfg: result_dict}, best_cfg)."""
    accs = {cfg: PQAcc() for cfg in sweep}
    for iid, (cands, gt, shape, f) in cands_by_iid.items():
        fused_all = mask_wbf(cands, score_thr=0.0, iou_thr=0.5,
                             min_area=1, max_segs=400, orig_hw=shape)
        for cfg in sweep:
            segs = [s for s in fused_all
                    if s["score"] >= cfg[0]
                    and int(s["mask"].sum()) >= cfg[1]]
            pred = [{"category_id": s["category_id"],
                     "mask": s["mask"]} for s in segs]
            accs[cfg].add_image(gt, pred, shape)
    results = {cfg: accs[cfg].result() for cfg in sweep}
    chosen = max(sweep, key=lambda c: results[c]["pq"])
    return results, chosen


def oof_sweep_per_class(fused_by_iid):
    """Per-class coordinate ascent over stuff_thr + class_score_thr[2..4]
    + class_min_area[2..4] using compact fused caches.
    fused_by_iid = {iid: (fused_obj, gt_segs, shape, fold)}.
    Returns (params_dict, best_result_dict)."""
    def _eval(st_thr, s_thr, a_thr):
        acc = PQAcc()
        for iid, (fused_obj, gt, shape, _) in fused_by_iid.items():
            pan_nat, id_meta = paint_from_fused(
                fused_obj, score_thr=0.30, min_area=8, max_segs=200,
                stuff_thr=st_thr, class_score_thr=s_thr,
                class_min_area=a_thr)
            pred = labelmap_to_rle_cell(pan_nat, id_meta, class_min_area=a_thr)
            acc.add_image(gt, pred, shape)
        return acc.result()

    st_thr = 0.35
    s_thr = {2: 0.35, 3: 0.35, 4: 0.35}
    a_thr = {1: 16, 2: 16, 3: 16, 4: 16}
    best_res = _eval(st_thr, s_thr, a_thr)
    best_pq = best_res["pq"]

    if not fused_by_iid:
        return {
            "stuff_thr": st_thr,
            "class_score_thr": {str(c): s_thr[c] for c in (2, 3, 4)},
            "class_min_area": {str(c): a_thr[c] for c in (1, 2, 3, 4)},
            "score_thr": 0.35,
            "min_area": 16,
        }, best_res

    stuff_grid = [0.15, 0.25, 0.35, 0.45, 0.55]
    score_grid = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65]
    area_grid = [8, 16, 32, 64]

    for _ in range(2):
        for cand_st in stuff_grid:
            r = _eval(cand_st, s_thr, a_thr)
            if r["pq"] > best_pq + 1e-9:
                best_pq, best_res, st_thr = r["pq"], r, cand_st
        for c in (2, 3, 4):
            for cand_s in score_grid:
                tmp_s = dict(s_thr)
                tmp_s[c] = cand_s
                r = _eval(st_thr, tmp_s, a_thr)
                if r["pq"] > best_pq + 1e-9:
                    best_pq, best_res, s_thr = r["pq"], r, tmp_s
            for cand_a in area_grid:
                tmp_a = dict(a_thr)
                tmp_a[c] = cand_a
                r = _eval(st_thr, s_thr, tmp_a)
                if r["pq"] > best_pq + 1e-9:
                    best_pq, best_res, a_thr = r["pq"], r, tmp_a

    params = {
        "stuff_thr": float(st_thr),
        "class_score_thr": {str(c): float(s_thr[c]) for c in (2, 3, 4)},
        "class_min_area": {str(c): int(a_thr[c]) for c in (1, 2, 3, 4)},
        "score_thr": float(np.mean([s_thr[2], s_thr[3], s_thr[4]])),
        "min_area": int(round(np.mean([a_thr[2], a_thr[3], a_thr[4]]))),
    }
    return params, best_res


# ------------------------------------------------------------------ OOF
def run_oof(args):
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = load_or_create_splits(seed=args.split_seed)
    if args.folds_json:
        folds = {k: int(v) for k, v in
                 json.loads(Path(args.folds_json).read_text())["folds"].items()}
    data_dir = args.data_dir or default_data_dir()
    cache_dir = args.cache_dir or str(default_cache_dir())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    variants = _resolve_variants(args)
    tta_mode = "none" if not getattr(args, "tta", True) else (args.tta_mode or "rot4")
    fused_by_iid = {}

    for f in args.folds:
        ckpt = _find_fold_ckpt(args.ckpt_dir, f)
        if ckpt is None:
            log(f"fold {f}: NO CKPT, skip")
            continue
        model, proc, _ = build_model_from_ckpt(ckpt)
        model.to(device).eval()
        _, va_ids = train_val_ids(folds, f)
        va_ids = [i for i in va_ids
                  if (Path(cache_dir) / f"{i}.npz").exists()]
        if args.limit:
            va_ids = va_ids[: args.limit]
        gt_map = load_gt_map(data_dir, va_ids)
        log(f"fold {f}: val={len(va_ids)} ckpt={ckpt.name} tta={tta_mode}({len(variants)})")
        for ii, iid in enumerate(va_ids):
            with np.load(Path(cache_dir) / f"{iid}.npz") as z:
                img_c = z["img"]
                H0, W0 = (int(x) for x in z["orig_hw"])
            cands = extract_candidates(
                model, img_c, (H0, W0), device, T=args.img_size,
                variants=variants, score_thr=0.05, mask_thr=0.35,
                topk=args.topk)
            fused_obj = fuse_candidates_compact(
                cands, n_views=len(variants), iou_thr=0.5, orig_hw=(H0, W0))
            del cands
            gt = gt_map.get(iid, [])
            fused_by_iid[iid] = (fused_obj, gt, (H0, W0), f)
            if (ii + 1) % 20 == 0:
                log(f"  fold{f} {ii+1}/{len(va_ids)}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not fused_by_iid:
        raise FileNotFoundError(f"no OOF checkpoints/predictions produced from {args.ckpt_dir}")

    # ---- OOF per-class threshold sweep -------------------------------
    params, best_res = oof_sweep_per_class(fused_by_iid)
    post = {
        "score_thr": params["score_thr"],
        "min_area": params["min_area"],
        "stuff_thr": params["stuff_thr"],
        "class_score_thr": params["class_score_thr"],
        "class_min_area": params["class_min_area"],
        "mask_thr": 0.35,
        "iou_thr": 0.5,
        "tta": bool(getattr(args, "tta", True) and tta_mode != "none"),
        "tta_mode": tta_mode,
        "chosen_pq": best_res["pq"],
        "per_class_pq": {str(c): v["PQ"] for c, v in best_res["per_class"].items()},
    }

    # per-fold OOF prediction export + merged oof_predictions.json
    st_thr = params["stuff_thr"]
    s_thr = {int(k): v for k, v in params["class_score_thr"].items()}
    a_thr = {int(k): v for k, v in params["class_min_area"].items()}
    oof_preds = {}
    fold_preds = {}
    for iid, (fused_obj, gt, shape, f) in fused_by_iid.items():
        pan_nat, id_meta = paint_from_fused(
            fused_obj, score_thr=params["score_thr"], min_area=params["min_area"],
            max_segs=200, stuff_thr=st_thr, class_score_thr=s_thr,
            class_min_area=a_thr)
        row = labelmap_to_rle_cell(pan_nat, id_meta, class_min_area=a_thr)
        oof_preds[iid] = row
        fold_preds.setdefault(f, {})[iid] = row
    for f, d in fold_preds.items():
        (out_dir / f"oof_fold{f}.json").write_text(json.dumps(d))
    (out_dir / "oof_predictions.json").write_text(json.dumps(oof_preds))
    (out_dir / "postproc_v1.json").write_text(json.dumps(post, indent=2))
    (out_dir / "oof_metrics.json").write_text(json.dumps(
        {"chosen": post, "result": best_res}, indent=2))
    log(f"OOF DONE pq={post['chosen_pq']:.4f} "
        f"per_class={post['per_class_pq']} -> {out_dir}")
    return post


# ------------------------------------------------------------------ test
def run_test(args):
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = args.data_dir or default_data_dir()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    post = {}
    pp = Path(args.postproc)
    if pp.exists():
        post = json.loads(pp.read_text())
    score_thr = args.score_thr if args.score_thr is not None \
        else post.get("score_thr", 0.35)
    min_area = args.min_area if args.min_area is not None \
        else post.get("min_area", 16)
    stuff_thr = post.get("stuff_thr", score_thr) if args.score_thr is None else args.score_thr
    class_score_thr = None if args.score_thr is not None else post.get("class_score_thr")
    class_min_area = None if args.min_area is not None else post.get("class_min_area")
    mask_thr = post.get("mask_thr", 0.35)
    variants = _resolve_variants(args, post=post)

    test_dir = Path(data_dir) / "test" / "images"
    if not test_dir.exists():
        test_dir = Path(data_dir) / "test"
    imgs = sorted(p for p in test_dir.iterdir()
                  if p.suffix.lower() in
                  {".jpg", ".jpeg", ".png", ".webp", ".bmp"})
    if args.limit:
        imgs = imgs[: args.limit]
    log(f"test: {len(imgs)} images thr=(score={score_thr},stuff={stuff_thr},"
        f"mask={mask_thr},min_area={min_area}) tta_views={len(variants)}")

    # load all fold ckpts
    ckpts = []
    for f in args.folds:
        p = _find_fold_ckpt(args.ckpt_dir, f)
        if p is not None:
            ckpts.append((f, p))
    models = []
    for f, p in ckpts:
        m, proc, _ = build_model_from_ckpt(p)
        m.to(device).eval()
        models.append((f, m))
        log(f"loaded fold{f} <- {p}")
    if not models:
        raise FileNotFoundError(f"no fold checkpoints found under {args.ckpt_dir}")

    n_views = max(1, len(models) * len(variants))
    a_thr_eff = {int(k): int(v) for k, v in class_min_area.items()} if class_min_area else None
    rows = []
    for ii, p in enumerate(imgs):
        iid = p.stem
        img_c, (H0, W0), _ = load_image_like_cache(p, args.max_side)
        all_cands = []
        for f, m in models:
            cs = extract_candidates(
                m, img_c, (H0, W0), device, T=args.img_size,
                variants=variants, score_thr=0.05, mask_thr=mask_thr,
                topk=args.topk, min_area_native=1)
            for c in cs:
                c["model"] = f
            all_cands.extend(cs)
        fused_obj = fuse_candidates_compact(
            all_cands, n_views=n_views, iou_thr=0.5, orig_hw=(H0, W0))
        del all_cands
        pan_nat, id_meta = paint_from_fused(
            fused_obj, score_thr=score_thr, min_area=min_area,
            max_segs=200, stuff_thr=stuff_thr,
            class_score_thr=class_score_thr,
            class_min_area=a_thr_eff)
        cell_segs = labelmap_to_rle_cell(
            pan_nat, id_meta, class_min_area=a_thr_eff, min_area=min_area)
        rows.append(make_row(iid, cell_segs))
        if (ii + 1) % 25 == 0:
            log(f"  test {ii+1}/{len(imgs)} segs={len(cell_segs)}")

    # validate + write via common.submission — row order MUST match
    # sample_submission.csv image_id order.
    import pandas as pd
    from common.submission import save_and_validate_submission
    sample = Path(data_dir) / "sample_submission.csv"
    if not sample.exists():
        sample = Path(data_dir) / "test" / "sample_submission.csv"
    samp = pd.read_csv(sample)
    row_by_id = {r["image_id"]: r for r in rows}
    rows = [{"image_id": iid,
             "segments": row_by_id.get(iid, {"segments": "[]"})["segments"]}
            for iid in samp["image_id"].tolist()]
    from PIL import Image
    sizes = {}
    for p in imgs:
        with Image.open(p) as im:
            sizes[p.stem] = im.size[::-1]      # (H,W)
    out_csv = out_dir / "submission_v1.csv"
    df2, stats = save_and_validate_submission(
        rows, sample, sizes, out_csv)
    (out_dir / "test_metrics.json").write_text(json.dumps(
        {"stats": {k: v for k, v in stats.items() if k != "sha256"},
         "postproc": post, "n_models": len(models),
         "n_views": n_views}, indent=2))
    log(f"TEST DONE -> {out_csv}")
    return stats


def make_row(iid, segs):
    """One submission row: image_id + JSON segments cell."""
    return {"image_id": iid, "segments": json.dumps(segs)}


def segs_to_cell(segs, shape):
    """Native-res painted segs [{'category_id','mask'}] -> submission cell
    list of RLE dicts at `shape` (H,W)."""
    H, W = int(shape[0]), int(shape[1])
    return [{"category_id": int(s["category_id"]),
             "segmentation": {"size": [H, W],
                              "counts": encode_rle(s["mask"])}}
            for s in segs]


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["oof", "test"], default=None)
    ap.add_argument("--tune-oof", action="store_true",
                    help="alias for --mode oof")
    ap.add_argument("--predict-test", action="store_true",
                    help="alias for --mode test")
    ap.add_argument("--folds", type=int, nargs="+",
                    default=[0, 1, 2, 3, 4])
    ap.add_argument("--folds-json", default=None)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--ckpt-dir", default="ghani/task4/models/v1")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", default="ghani/task4/results/v1")
    ap.add_argument("--postproc", default="ghani/task4/results/v1/postproc_v1.json")
    ap.add_argument("--img-size", type=int, default=896)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--tta", action="store_true", default=True)
    ap.add_argument("--no-tta", dest="tta", action="store_false")
    ap.add_argument("--tta-mode", choices=["none", "flip", "rot4", "d4"],
                    default=None)
    ap.add_argument("--topk", type=int, default=200)
    ap.add_argument("--score-thr", type=float, default=None)
    ap.add_argument("--min-area", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.limit = args.limit or None
    if args.mode is None:
        if args.tune_oof:
            args.mode = "oof"
        elif args.predict_test:
            args.mode = "test"
        else:
            ap.error("specify --mode oof|test or --tune-oof/--predict-test")

    if args.mode == "oof":
        run_oof(args)
    else:
        run_test(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
