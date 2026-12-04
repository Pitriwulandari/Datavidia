"""Official Task-4 Panoptic Quality (PQ) scorer — per-category accumulation.

Matching rule (docs/TASK-4.md): a predicted segment p and GT segment g of the
same category_id pair 1-to-1 iff IoU(p,g) > 0.5. With mutually disjoint masks
this pairing is provably unique; we still resolve pairs greedily by descending
IoU so the scorer is also correct when strict_non_overlap=False.

Final score = mean of PQ_c over category_ids present in GT or predictions.
A class absent from BOTH GT and predictions scores PQ_c = 1.0 (excluded from
the mean since it is not "present").

Fast path (strict=True): works on per-segment foreground *positions* only —
RLE counts are converted to flat indices without ever materializing full
(H,W) masks — then per-class label maps + np.bincount give all pairwise
intersections in one vectorized pass. strict=False (or GT masks that overlap)
falls back to the exact pairwise loop, preserving legacy behavior bit-exact.
"""
from __future__ import annotations

import json

import numpy as np

from .rle import decode_rle

VALID_CATEGORIES = (1, 2, 3, 4)
STUFF_CATEGORIES = {1}
IOU_THRESHOLD = 0.5


def _seg_mask(seg, shape):
    """Accept {'category_id','mask':ndarray} or {'category_id','segmentation':rle}."""
    m = seg.get("mask")
    if m is None:
        m = seg.get("segmentation")
    if m is None:
        raise ValueError(f"segment missing mask/segmentation: {list(seg)}")
    if isinstance(m, np.ndarray):
        arr = (m > 0)
    else:
        arr = decode_rle(m)
    H, W = shape
    if arr.shape != (H, W):
        raise ValueError(f"mask shape {arr.shape} != image size {(H, W)}")
    return arr


def _rle_counts_size(rle, shape):
    """Normalize any supported RLE container -> (counts int64, H, W)."""
    H, W = int(shape[0]), int(shape[1])
    if isinstance(rle, str):
        rle = json.loads(rle)
    if isinstance(rle, dict):
        size = rle.get("size") or rle.get("shape")
        counts = rle.get("counts")
        if size is None or counts is None:
            raise ValueError(f"RLE dict missing size/counts: {list(rle)[:5]}")
        if [int(size[0]), int(size[1])] != [H, W]:
            raise ValueError(f"RLE size {size} != image size {(H, W)}")
    elif isinstance(rle, (tuple, list)) and len(rle) == 2 and \
            isinstance(rle[0], (list, tuple)) and \
            isinstance(rle[1], (list, tuple)):
        a, b = rle
        cands = []
        if len(a) == 2 and all(isinstance(x, (int, np.integer)) for x in a):
            cands.append((b, a))          # (counts, size)
        if len(b) == 2 and all(isinstance(x, (int, np.integer)) for x in b):
            cands.append((a, b))          # (size, counts)
        counts = None
        for c_cand, s_cand in cands:
            if sum(int(x) for x in c_cand) == int(s_cand[0]) * int(s_cand[1]):
                counts = c_cand
                if [int(s_cand[0]), int(s_cand[1])] != [H, W]:
                    raise ValueError(
                        f"RLE size {s_cand} != image size {(H, W)}")
                break
        if counts is None:
            raise ValueError("cannot parse RLE pair")
    else:
        counts = rle
    cnt = np.asarray(counts, dtype=np.int64).ravel()
    if cnt.size == 0 or int(cnt.sum()) != H * W:
        raise ValueError(
            f"RLE counts sum {int(cnt.sum()) if cnt.size else 0} != H*W {H*W}")
    return cnt, H, W


def _fg_positions(seg, shape):
    """Flat foreground indices of one segment in COLUMN-major order
    (k = x*H + y), matching the RLE wire order — no (H,W) mask built for
    RLE inputs. Label maps are flat (H*W,) so this convention is all that
    matters; it is consistent for GT and predictions."""
    H, W = int(shape[0]), int(shape[1])
    m = seg.get("mask") if isinstance(seg, dict) else None
    if isinstance(m, np.ndarray):
        return np.flatnonzero(
            np.asarray(m, dtype=bool).reshape(-1, order="F"))
    rle = seg.get("segmentation") if isinstance(seg, dict) else seg
    cnt, _, _ = _rle_counts_size(rle, shape)
    ends = np.cumsum(cnt)
    starts = ends - cnt
    ridx = np.arange(1, cnt.size, 2)          # odd runs = foreground
    s = starts[ridx]
    lens = ends[ridx] - s
    total = int(lens.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64)
    cs = np.cumsum(lens)
    # block i of arange(total) maps to run [s_i, s_i+len_i):
    # pos = j - prev_cs_i + s_i  with prev_cs_i = cs_i - len_i
    pos = (np.arange(total, dtype=np.int64)
           + np.repeat(s - (cs - lens), lens))
    return pos


def _seg_items(segs, shape, strict):
    """Validate segments -> list of (category_id, positions int64 array).

    Raises on: bad category, size mismatch, empty mask, >1 Stuff (strict),
    overlapping masks (strict). Returns (items, all_positions_concat).
    """
    items = []
    pos_lists = []
    n_stuff = 0
    for s in segs:
        cid = int(s.get("category_id", s.get("category", -1))) \
            if isinstance(s, dict) else int(getattr(s, "category_id", -1))
        if cid not in VALID_CATEGORIES:
            raise ValueError(f"invalid category_id {cid}")
        pos = _fg_positions(s, shape)
        if pos.size == 0:
            raise ValueError("empty segment mask")
        if cid in STUFF_CATEGORIES:
            n_stuff += 1
        items.append((cid, pos))
        pos_lists.append(pos)
    allpos = np.concatenate(pos_lists) if pos_lists else \
        np.empty(0, dtype=np.int64)
    if strict:
        if n_stuff > 1:
            raise ValueError("more than one Stuff (category_id=1) segment")
        if allpos.size:
            # per-segment coverage accumulation detects any overlap
            cov = np.zeros(int(shape[0]) * int(shape[1]), dtype=np.int8)
            for pos in pos_lists:
                cov[pos] += 1
            if int(cov.max()) > 1:
                raise ValueError("segment masks overlap")
    return items, allpos


def _validate_image_segments(pred_segs, shape, strict=True):
    """Return list of (category_id, bool mask). Raises on invalid input."""
    items, _ = _seg_items(pred_segs, shape, strict=strict)
    out = [(cid, _seg_mask(s, shape))
           for (cid, _), s in zip(items, pred_segs)]
    return out


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero(a & b))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(a | b))
    return inter / union


def _score_image_pairwise(gsegs, psegs, shape, acc):
    """Legacy exact pairwise path (masks materialized)."""
    gt_masks = _validate_image_segments(gsegs, shape, strict=False) \
        if gsegs else []
    pr_masks = _validate_image_segments(psegs, shape, strict=True) \
        if psegs else []
    iou_sum, tp, fp, fn, gpres, ppres = acc
    for c in VALID_CATEGORIES:
        g_c = [m for cid, m in gt_masks if cid == c]
        p_c = [m for cid, m in pr_masks if cid == c]
        gpres[c] += len(g_c)
        ppres[c] += len(p_c)
        pairs = []
        for pi, pm in enumerate(p_c):
            for gi, gm in enumerate(g_c):
                v = _iou(pm, gm)
                if v > IOU_THRESHOLD:
                    pairs.append((v, pi, gi))
        pairs.sort(reverse=True)
        used_p, used_g = set(), set()
        for v, pi, gi in pairs:
            if pi in used_p or gi in used_g:
                continue
            used_p.add(pi); used_g.add(gi)
            tp[c] += 1
            iou_sum[c] += v
        fp[c] += len(p_c) - len(used_p)
        fn[c] += len(g_c) - len(used_g)


def _score_image_vec(g_items, p_items, shape, acc, gt_lab, pr_lab):
    """Vectorized path: positions -> per-class label maps + bincount.
    gt_lab/pr_lab are preallocated (H*W,) int32 buffers, zeroed per class."""
    iou_sum, tp, fp, fn, gpres, ppres = acc
    hw = int(shape[0]) * int(shape[1])
    for c in VALID_CATEGORIES:
        gpos = [pos for cid, pos in g_items if cid == c]
        ppos = [pos for cid, pos in p_items if cid == c]
        Ng, Np = len(gpos), len(ppos)
        gpres[c] += Ng
        ppres[c] += Np
        if Ng == 0 or Np == 0:
            fp[c] += Np
            fn[c] += Ng
            continue
        gt_lab.fill(0)
        allg = np.concatenate(gpos)
        glab = np.repeat(np.arange(1, Ng + 1, dtype=np.int32),
                         [p.size for p in gpos])
        gt_lab[allg] = glab
        pr_lab.fill(0)
        allp = np.concatenate(ppos)
        plab = np.repeat(np.arange(1, Np + 1, dtype=np.int32),
                         [p.size for p in ppos])
        pr_lab[allp] = plab
        valid = (gt_lab > 0) & (pr_lab > 0)
        nv = int(valid.sum())
        if nv:
            code = (gt_lab[valid].astype(np.int64) * (Np + 1)
                    + pr_lab[valid])
            inter = np.bincount(code,
                                minlength=(Ng + 1) * (Np + 1)
                                ).reshape(Ng + 1, Np + 1)[1:, 1:]
        else:
            inter = np.zeros((Ng, Np), dtype=np.int64)
        ag = np.array([p.size for p in gpos], dtype=np.int64)
        ap = np.array([p.size for p in ppos], dtype=np.int64)
        union = ag[:, None] + ap[None, :] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        ys, xs = np.nonzero(iou > IOU_THRESHOLD)
        if ys.size:
            order = np.argsort(-iou[ys, xs], kind="stable")
            used_g = np.zeros(Ng, dtype=bool)
            used_p = np.zeros(Np, dtype=bool)
            for k in order:
                gi, pi = int(ys[k]), int(xs[k])
                if used_g[gi] or used_p[pi]:
                    continue
                used_g[gi] = True
                used_p[pi] = True
                tp[c] += 1
                iou_sum[c] += float(iou[gi, pi])
        fp[c] += Np - int(used_p.sum()) if ys.size else Np
        fn[c] += Ng - int(used_g.sum()) if ys.size else Ng


def _gt_disjoint(g_items, shape):
    """True iff all GT foreground positions are mutually disjoint."""
    hw = int(shape[0]) * int(shape[1])
    cov = np.zeros(hw, dtype=np.int8)
    for _cid, pos in g_items:
        cov[pos] += 1
    return int(cov.max(initial=0)) <= 1


def pq_score(gt_segs_by_image, pred_segs_by_image, strict=True):
    """Compute PQ over a whole split.

    gt_segs_by_image / pred_segs_by_image: iterable of
        (image_id, shape (H,W), segments list)
    or dict {image_id: (shape, segments)}.

    Returns dict with per-class TP/FP/FN, SQ, RQ, PQ, and final 'pq' mean.
    """
    def _norm(x):
        if isinstance(x, dict):
            return x
        d = {}
        for item in x:
            iid, shape, segs = item
            d[iid] = (shape, segs)
        return d

    gt_d, pr_d = _norm(gt_segs_by_image), _norm(pred_segs_by_image)
    ids = sorted(set(gt_d) | set(pr_d))

    iou_sum = {c: 0.0 for c in VALID_CATEGORIES}
    tp = {c: 0 for c in VALID_CATEGORIES}
    fp = {c: 0 for c in VALID_CATEGORIES}
    fn = {c: 0 for c in VALID_CATEGORIES}
    gt_present = {c: 0 for c in VALID_CATEGORIES}
    pr_present = {c: 0 for c in VALID_CATEGORIES}

    acc = (iou_sum, tp, fp, fn, gt_present, pr_present)
    # lazily allocated (H*W,) int32 label-map buffers, resized per image
    _LAB_BUFS = [None, None]

    for iid in ids:
        shape, gsegs = gt_d.get(iid, (None, []))
        shape, psegs = pr_d.get(iid, (shape, []))
        if shape is None:
            continue
        if not strict:
            _score_image_pairwise(gsegs, psegs, shape, acc)
            continue
        # strict path: position-based validation (preds must be disjoint)
        g_items, _ = _seg_items(gsegs, shape, strict=False) \
            if gsegs else ([], None)
        p_items, _ = _seg_items(psegs, shape, strict=True) \
            if psegs else ([], None)
        if g_items and not _gt_disjoint(g_items, shape):
            # GT overlaps -> cannot use label maps; exact fallback
            _score_image_pairwise(gsegs, psegs, shape, acc)
            continue
        hw = int(shape[0]) * int(shape[1])
        if _LAB_BUFS[0] is None or _LAB_BUFS[0].size != hw:
            _LAB_BUFS[0] = np.zeros(hw, dtype=np.int32)
            _LAB_BUFS[1] = np.zeros(hw, dtype=np.int32)
        _score_image_vec(g_items, p_items, shape, acc,
                         _LAB_BUFS[0], _LAB_BUFS[1])

    per_class = {}
    present = [c for c in VALID_CATEGORIES
               if gt_present[c] > 0 or pr_present[c] > 0]
    pq_vals = []
    for c in VALID_CATEGORIES:
        t, f, n = tp[c], fp[c], fn[c]
        denom = t + 0.5 * f + 0.5 * n
        if t == 0 and f == 0 and n == 0:
            pq_c = 1.0
            sq_c = rq_c = 1.0
        else:
            pq_c = iou_sum[c] / denom if denom > 0 else 0.0
            sq_c = iou_sum[c] / max(1, t)
            rq_c = t / denom if denom > 0 else 0.0
        per_class[c] = {
            "TP": t, "FP": f, "FN": n,
            "iou_sum": iou_sum[c],
            "SQ": sq_c, "RQ": rq_c, "PQ": pq_c,
            "gt_present": gt_present[c], "pred_present": pr_present[c],
        }
        if c in present:
            pq_vals.append(pq_c)

    return {
        "pq": float(np.mean(pq_vals)) if pq_vals else 1.0,
        "n_images": len(ids),
        "per_class": per_class,
        "classes_present": present,
    }
