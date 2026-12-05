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
    fo = cnt[1::2]                       # foreground run lengths (view)
    if fo.size == 0:
        return np.empty(0, dtype=np.int64)
    ec = np.cumsum(cnt)                  # exclusive-run ends, all runs
    fs = ec[1::2] - fo                   # foreground run start positions
    cs = np.cumsum(fo)                   # output offsets per fg run
    total = int(cs[-1])
    # block i of arange(total) maps to run [fs_i, fs_i+fo_i):
    # pos = j + (fs_i + fo_i - cs_i)
    return (np.arange(total, dtype=np.int64)
            + np.repeat(fs + fo - cs, fo))


def _seg_items(segs, shape, strict, cov=None):
    """Validate segments -> list of (category_id, positions int64 array).

    Raises on: bad category, size mismatch, empty mask, >1 Stuff (strict),
    overlapping masks (strict). `cov` (optional preallocated (H*W,) int8
    buffer, assumed zeroed) accumulates per-pixel coverage for overlap
    checks. Returns (items, all_positions_concat).
    """
    items = []
    pos_lists = []
    n_stuff = 0
    get = dict.get
    for s in segs:
        cid = int(get(s, "category_id", get(s, "category", -1))) \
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
        if cov is not None:
            cov[pos] += 1
    allpos = np.concatenate(pos_lists) if pos_lists else \
        np.empty(0, dtype=np.int64)
    if strict:
        if n_stuff > 1:
            raise ValueError("more than one Stuff (category_id=1) segment")
        if cov is not None:
            if int(cov.max()) > 1:
                raise ValueError("segment masks overlap")
        elif allpos.size:
            cov2 = np.zeros(int(shape[0]) * int(shape[1]), dtype=np.int8)
            for pos in pos_lists:
                cov2[pos] += 1
            if int(cov2.max()) > 1:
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


def _positions_batch(cnts, HW):
    """Vectorized positions for MANY RLE count arrays at once.

    cnts: list of int64 arrays, each summing to HW (column-major RLE).
    Returns (allpos int64, pos_seg int32, areas int64):
      allpos  – flat foreground indices (col-major k = x*H + y)
      pos_seg – segment index (0-based) owning each position
      areas   – foreground pixel count per segment
    One global pass instead of per-segment numpy calls (~10x faster).
    """
    nseg = len(cnts)
    if nseg == 0:
        z = np.empty(0, dtype=np.int64)
        return z, np.empty(0, dtype=np.int32), np.zeros(0, dtype=np.int64)
    lens = np.fromiter((c.size for c in cnts), dtype=np.int64,
                       count=nseg)
    all_cnt = np.concatenate(cnts)
    seg_start = np.zeros(nseg, dtype=np.int64)
    if nseg > 1:
        seg_start[1:] = np.cumsum(lens)[:-1]
    run_seg = np.repeat(np.arange(nseg, dtype=np.int64), lens)
    # exclusive END (== next run's start) per run, global flat coords
    gec = np.cumsum(all_cnt) - all_cnt
    # local (within-segment) start = global start - seg_idx * HW
    # because every segment's counts sum to exactly HW.
    local_start = gec - run_seg * np.int64(HW)
    # foreground runs = odd local run index
    local_idx = np.arange(all_cnt.size, dtype=np.int64) - \
        seg_start[run_seg]
    fg = (local_idx % 2) == 1
    fg_runs = np.flatnonzero(fg)
    fo = all_cnt[fg_runs]
    fs = local_start[fg_runs]
    if fo.size == 0 or int(fo.sum()) == 0:
        return (np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int32),
                np.zeros(nseg, dtype=np.int64))
    cs = np.cumsum(fo)
    total = int(cs[-1])
    pos = (np.arange(total, dtype=np.int64)
           + np.repeat(fs + fo - cs, fo))
    pos_seg = np.repeat(run_seg[fg_runs], fo).astype(np.int32)
    areas = np.bincount(run_seg[fg_runs], weights=fo,
                        minlength=nseg).astype(np.int64)
    return pos, pos_seg, areas


def _seg_payload(seg, shape):
    """Normalize one segment -> (category_id, kind, data).

    kind 'rle' -> data is int64 counts (column-major, sums to H*W);
    kind 'pos' -> data is int64 flat foreground positions (ndarray mask).
    """
    get = dict.get
    cid = int(get(seg, "category_id", get(seg, "category", -1))) \
        if isinstance(seg, dict) else int(getattr(seg, "category_id", -1))
    if cid not in VALID_CATEGORIES:
        raise ValueError(f"invalid category_id {cid}")
    H, W = int(shape[0]), int(shape[1])
    m = seg.get("mask") if isinstance(seg, dict) else None
    if isinstance(m, np.ndarray):
        arr = np.asarray(m)
        if arr.shape != (H, W):
            raise ValueError(f"mask shape {arr.shape} != image size {(H, W)}")
        # arr.T is C-contiguous -> reshape(-1) is a view (no copy);
        # equals column-major flat order of arr.
        pos = np.flatnonzero(arr.T.reshape(-1))
        return cid, "pos", pos.astype(np.int64, copy=False)
    rle = seg.get("segmentation") if isinstance(seg, dict) else seg
    cnt, _, _ = _rle_counts_size(rle, shape)
    return cid, "rle", cnt


def _positions_mixed(payloads, HW):
    """Combine per-segment payloads -> (pos_all, pos_seg, areas).

    RLE payloads go through ONE vectorized batch pass; ndarray-mask
    payloads contribute their precomputed flat positions directly.
    """
    nseg = len(payloads)
    rle_idx = [i for i, p in enumerate(payloads) if p[1] == "rle"]
    pos_parts, seg_parts = [], []
    areas = np.zeros(nseg, dtype=np.int64)
    if rle_idx:
        cnts = [payloads[i][2] for i in rle_idx]
        pos, lseg, a = _positions_batch(cnts, HW)
        gidx = np.asarray(rle_idx, dtype=np.int64)
        pos_parts.append(pos)
        seg_parts.append(gidx[lseg])
        areas[rle_idx] = a
    for i, p in enumerate(payloads):
        if p[1] == "pos":
            pos_parts.append(p[2])
            seg_parts.append(np.full(p[2].size, i, dtype=np.int64))
            areas[i] = p[2].size
    if pos_parts:
        pos_all = np.concatenate(pos_parts)
        pos_seg = np.concatenate(seg_parts).astype(np.int32)
    else:
        pos_all = np.empty(0, dtype=np.int64)
        pos_seg = np.empty(0, dtype=np.int32)
    return pos_all, pos_seg, areas


def _score_image_vec_batch(g_cls, g_pos, g_seg, g_area,
                           p_cls, p_pos, p_seg, p_area,
                           shape, acc, gt_lab, pr_lab):
    """Score one image from batched positions (gt vs pred)."""
    iou_sum, tp, fp, fn, gpres, ppres = acc
    Ng, Np = len(g_cls), len(p_cls)
    gpres_arr = np.asarray(g_cls)
    ppres_arr = np.asarray(p_cls)
    gt_lab.fill(0)
    gt_lab[g_pos] = g_seg + 1
    pr_lab.fill(0)
    pr_lab[p_pos] = p_seg + 1
    if Ng and Np:
        both = (gt_lab > 0) & (pr_lab > 0)
        if bool(both.any()):
            code = gt_lab[both].astype(np.int64) * np.int64(Np + 1) + \
                pr_lab[both]
            inter_full = np.bincount(
                code, minlength=(Ng + 1) * (Np + 1)
            ).reshape(Ng + 1, Np + 1)[1:, 1:]
        else:
            inter_full = np.zeros((Ng, Np), dtype=np.int64)
    else:
        inter_full = np.zeros((Ng, Np), dtype=np.int64)
    for c in VALID_CATEGORIES:
        gidx = np.flatnonzero(gpres_arr == c)
        pidx = np.flatnonzero(ppres_arr == c)
        gpres[c] += len(gidx)
        ppres[c] += len(pidx)
        if len(gidx) == 0 or len(pidx) == 0:
            fp[c] += len(pidx)
            fn[c] += len(gidx)
            continue
        inter = inter_full[np.ix_(gidx, pidx)]
        ag = g_area[gidx]
        ap = p_area[pidx]
        union = ag[:, None] + ap[None, :] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = np.where(union > 0,
                           inter / np.maximum(union, 1), 0.0)
        ys, xs = np.nonzero(iou > IOU_THRESHOLD)
        used_g = np.zeros(len(gidx), dtype=bool)
        used_p = np.zeros(len(pidx), dtype=bool)
        if ys.size:
            order = np.argsort(-iou[ys, xs], kind="stable")
            for k in order:
                a, b = int(ys[k]), int(xs[k])
                if used_g[a] or used_p[b]:
                    continue
                used_g[a] = True
                used_p[b] = True
                tp[c] += 1
                iou_sum[c] += float(iou[a, b])
        fp[c] += len(pidx) - int(used_p.sum())
        fn[c] += len(gidx) - int(used_g.sum())


def _score_image_vec(g_items, p_items, shape, acc, gt_lab, pr_lab):
    """Vectorized path: positions -> GLOBAL per-segment label maps (ids are
    unique across all classes), one bincount yields the full intersection
    matrix; per-class IoU/matching then extracts small submatrices.
    gt_lab/pr_lab are preallocated (H*W,) int32 buffers."""
    iou_sum, tp, fp, fn, gpres, ppres = acc
    Ng_tot, Np_tot = len(g_items), len(p_items)
    # global label maps: seg i -> label i+1 (any class)
    gt_lab.fill(0)
    pr_lab.fill(0)
    if Ng_tot:
        allg = np.concatenate([pos for _, pos in g_items])
        glab = np.repeat(np.arange(1, Ng_tot + 1, dtype=np.int32),
                         [pos.size for _, pos in g_items])
        gt_lab[allg] = glab
    if Np_tot:
        allp = np.concatenate([pos for _, pos in p_items])
        plab = np.repeat(np.arange(1, Np_tot + 1, dtype=np.int32),
                         [pos.size for _, pos in p_items])
        pr_lab[allp] = plab
    ag_all = np.array([pos.size for _, pos in g_items],
                      dtype=np.int64)
    ap_all = np.array([pos.size for _, pos in p_items],
                      dtype=np.int64)
    # full pair-code bincount -> (Ng_tot, Np_tot) intersection matrix
    if Ng_tot and Np_tot:
        code = gt_lab * np.int32(Np_tot + 1) + pr_lab
        inter_full = np.bincount(
            code.ravel(), minlength=(Ng_tot + 1) * (Np_tot + 1)
        ).reshape(Ng_tot + 1, Np_tot + 1)[1:, 1:]
    else:
        inter_full = np.zeros((Ng_tot, Np_tot), dtype=np.int64)
    # per-seg class index lists
    g_cls = [cid for cid, _ in g_items]
    p_cls = [cid for cid, _ in p_items]
    for c in VALID_CATEGORIES:
        gidx = [i for i, cid in enumerate(g_cls) if cid == c]
        pidx = [i for i, cid in enumerate(p_cls) if cid == c]
        Ng, Np = len(gidx), len(pidx)
        gpres[c] += Ng
        ppres[c] += Np
        if Ng == 0 or Np == 0:
            fp[c] += Np
            fn[c] += Ng
            continue
        gi = np.asarray(gidx)
        pi = np.asarray(pidx)
        inter = inter_full[np.ix_(gi, pi)]
        ag = ag_all[gi]
        ap = ap_all[pi]
        union = ag[:, None] + ap[None, :] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        ys, xs = np.nonzero(iou > IOU_THRESHOLD)
        if ys.size:
            order = np.argsort(-iou[ys, xs], kind="stable")
            used_g = np.zeros(Ng, dtype=bool)
            used_p = np.zeros(Np, dtype=bool)
            for k in order:
                a, b = int(ys[k]), int(xs[k])
                if used_g[a] or used_p[b]:
                    continue
                used_g[a] = True
                used_p[b] = True
                tp[c] += 1
                iou_sum[c] += float(iou[a, b])
        fp[c] += Np - int(used_p.sum()) if ys.size else Np
        fn[c] += Ng - int(used_g.sum()) if ys.size else Ng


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
    # lazily allocated (H*W,) int32 label-map buffers + int8 coverage buf
    _LAB_BUFS = [None, None, None]

    for iid in ids:
        shape, gsegs = gt_d.get(iid, (None, []))
        shape, psegs = pr_d.get(iid, (shape, []))
        if shape is None:
            continue
        if not strict:
            _score_image_pairwise(gsegs, psegs, shape, acc)
            continue
        hw = int(shape[0]) * int(shape[1])
        if _LAB_BUFS[0] is None or _LAB_BUFS[0].size != hw:
            _LAB_BUFS[0] = np.zeros(hw, dtype=np.int32)
            _LAB_BUFS[1] = np.zeros(hw, dtype=np.int32)
            _LAB_BUFS[2] = np.zeros(hw, dtype=np.int8)
        cov = _LAB_BUFS[2]
        # ---- batched strict path ------------------------------------
        # Parse every segment to (cid, counts) cheaply, then compute ALL
        # foreground positions in ONE vectorized pass per side.
        HW = int(shape[0]) * int(shape[1])
        g_pl, p_pl = [], []
        n_stuff_p = 0
        for s in (gsegs or []):
            cid, kind, data = _seg_payload(s, shape)
            if kind == "rle" and int(data[1::2].sum()) == 0:
                raise ValueError("empty segment mask")
            if kind == "pos" and data.size == 0:
                raise ValueError("empty segment mask")
            g_pl.append((cid, kind, data))
        for s in (psegs or []):
            cid, kind, data = _seg_payload(s, shape)
            if kind == "rle" and int(data[1::2].sum()) == 0:
                raise ValueError("empty segment mask")
            if kind == "pos" and data.size == 0:
                raise ValueError("empty segment mask")
            if cid in STUFF_CATEGORIES:
                n_stuff_p += 1
            p_pl.append((cid, kind, data))
        if n_stuff_p > 1:
            raise ValueError("more than one Stuff (category_id=1) segment")
        g_pos, g_seg, g_area = _positions_mixed(g_pl, HW) \
            if g_pl else (np.empty(0, np.int64), np.empty(0, np.int32),
                          np.zeros(0, np.int64))
        p_pos, p_seg, p_area = _positions_mixed(p_pl, HW) \
            if p_pl else (np.empty(0, np.int64), np.empty(0, np.int32),
                          np.zeros(0, np.int64))
        g_cls_l = [p[0] for p in g_pl]
        p_cls_l = [p[0] for p in p_pl]
        # overlap validation via shared coverage buffer (GT disjointness
        # decides vec-vs-pairwise fallback, exactly like before)
        cov.fill(0)
        if g_pos.size:
            cov[g_pos] += 1
        gt_disjoint = int(cov.max()) <= 1 if g_pos.size else True
        cov.fill(0)
        if not gt_disjoint:
            _score_image_pairwise(gsegs, psegs, shape, acc)
            continue
        if p_pos.size:
            cov[p_pos] += 1
            if int(cov.max()) > 1:
                raise ValueError("segment masks overlap")
        _score_image_vec_batch(g_cls_l, g_pos, g_seg, g_area,
                               p_cls_l, p_pos, p_seg, p_area,
                               shape, acc, _LAB_BUFS[0], _LAB_BUFS[1])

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
