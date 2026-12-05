"""Task-4 v2 — deterministic 6-bucket corrupted validation benchmark.

Generates test-matched corruptions of VALIDATION-fold cached items only
(zero train contamination) with synchronized GT (pan, seg_cats, orig_hw).

Buckets (see BUCKET_WEIGHTS for PQ_testproxy weighting):
  B0_clean          identity copy
  B1_noise          strong RGB gaussian + multiplicative speckle
  B2_blur           severe gaussian / motion / down-up scale blur
  B3_dark_color     darken + gamma + saturation boost + color cast
  B4_mosaic_cutmix  1024x1024 jittered 2x2 mosaic (70%) or CutMix (30%)
  B5_stacked        B4-or-tilt, then B3, then B1-or-B2 stacked

Determinism: every bucket derives an RNG from
``zlib.crc32(f"{iid}:{bucket}".encode())`` — NEVER python hash().
"""
from __future__ import annotations

import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent
for _p in [_SRC, _SRC / "common", _HERE, _SRC / "v1"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common.rle import encode_rle                       # noqa: E402
from v1 import augment_v1 as aug                        # noqa: E402

BUCKET_NAMES = ("B0_clean", "B1_noise", "B2_blur",
                "B3_dark_color", "B4_mosaic_cutmix", "B5_stacked")
BUCKET_WEIGHTS = {"B0_clean": 0.15, "B1_noise": 0.20, "B2_blur": 0.15,
                  "B3_dark_color": 0.20, "B4_mosaic_cutmix": 0.15,
                  "B5_stacked": 0.15}

THING_CATS = (2, 3, 4)


def bucket_seed(iid, bucket):
    """Deterministic per-(image, bucket) seed — stable across processes."""
    return int(zlib.crc32(f"{iid}:{bucket}".encode("utf-8")) & 0x7FFFFFFF)


def _rng(iid, bucket, salt=0):
    return np.random.RandomState(bucket_seed(iid, bucket) + int(salt))


def _cats_indexed(seg_ids, seg_cats, pan):
    """Return cats array indexed by (pan_id - 1).

    seg_ids may be 0-based ranks (pan_id = seg_id + 1) or 1-based ids.
    """
    seg_ids = np.asarray(seg_ids, dtype=np.int64)
    seg_cats = np.asarray(seg_cats, dtype=np.int32)
    pan_ids = np.unique(np.asarray(pan, dtype=np.int64)[
        np.asarray(pan) > 0])
    n = int(pan_ids.max()) if pan_ids.size else 0
    cats = np.zeros(n, dtype=np.int32)
    sid_set = set(seg_ids.tolist())
    pid_set = set(pan_ids.tolist())
    if sid_set == set((pan_ids - 1).tolist()):
        # 0-based seg_ids -> pan_id = seg_id + 1
        for sid, cat in zip(seg_ids.tolist(), seg_cats.tolist()):
            cats[int(sid)] = int(cat)
    elif sid_set == pid_set:
        # 1-based seg_ids == pan ids
        for sid, cat in zip(seg_ids.tolist(), seg_cats.tolist()):
            cats[int(sid) - 1] = int(cat)
    else:
        # positional fallback: assume seg order == pan_id order 1..N
        for i, cat in enumerate(seg_cats.tolist()):
            if i < n:
                cats[i] = int(cat)
    return cats


def _unpack_item(item):
    """Normalize a cached npz dict -> (img, pan, cats)."""
    img = np.asarray(item["img"], dtype=np.uint8)
    pan = np.asarray(item["pan"], dtype=np.int32)
    if "seg_ids" in item and "seg_cats" in item:
        cats = _cats_indexed(item["seg_ids"], item["seg_cats"], pan)
    else:
        cats = np.asarray(item["seg_cats"], dtype=np.int32)
    return img, pan, cats


def _item_orig_hw(item, img):
    if isinstance(item, dict) and item.get("orig_hw") is not None:
        ohw = item["orig_hw"]
        return int(ohw[0]), int(ohw[1])
    return int(img.shape[0]), int(img.shape[1])


# ---------------------------------------------------------------- buckets
def _b0(item, iid):
    img, pan, cats = _unpack_item(item)
    return img.copy(), pan.copy(), cats.copy(), _item_orig_hw(item, img)


def _clamp_u8(x):
    return np.minimum(np.maximum(x, 0.0), 255.0).astype(np.uint8)


def _b1_noise(img, pan, cats, rng):
    f = img.astype(np.float32)
    sigma = float(rng.uniform(45.0, 95.0))
    noise = rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
    speck = float(rng.uniform(0.10, 0.22))
    mult = 1.0 + rng.normal(0.0, speck, size=img.shape[:2])[:, :, None]
    out = _clamp_u8(f * mult + noise)
    return out, pan, cats, tuple(int(x) for x in img.shape[:2])


def _b2_blur(img, pan, cats, rng):
    kind = int(rng.randint(0, 3))
    if kind == 0:
        k = int(rng.choice([13, 17, 21, 27]))
        out = cv2.GaussianBlur(img, (k, k), 0)
    elif kind == 1:
        k = int(rng.choice([13, 19, 25]))
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1.0 / k if rng.rand() < 0.5 else 0.0
        if ker.sum() == 0:
            ker[:, k // 2] = 1.0 / k
        out = cv2.filter2D(img, -1, ker)
    else:
        H, W = img.shape[:2]
        sc = float(rng.uniform(0.18, 0.40))
        small = cv2.resize(img, (max(1, int(W * sc)), max(1, int(H * sc))),
                           interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    return out, pan, cats, tuple(int(x) for x in img.shape[:2])


def _b3_dark_color(img, pan, cats, rng, sigma_lo=45.0, sigma_hi=95.0,
                   blur_k=(13, 17, 21, 27), motion_k=(13, 19, 25),
                   down_sc=(0.18, 0.40)):
    """Darken + gamma + saturation boost + channel color cast."""
    f = img.astype(np.float32)
    bri = float(rng.uniform(0.30, 0.55))
    gamma = float(rng.uniform(1.25, 1.90))
    f = f * bri
    f = 255.0 * np.power(np.minimum(np.maximum(f / 255.0, 0.0), 1.0),
                         gamma)
    hsv = cv2.cvtColor(_clamp_u8(f), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.minimum(hsv[:, :, 1] * float(rng.uniform(1.6, 2.6)),
                              255.0)
    out = cv2.cvtColor(_clamp_u8(hsv), cv2.COLOR_HSV2RGB)
    cast = int(rng.randint(0, 4))
    mult = np.ones(3, np.float32)
    if cast == 0:      # green
        mult = np.array([0.75, 1.25, 0.75], np.float32)
    elif cast == 1:    # warm orange
        mult = np.array([1.20, 1.02, 0.72], np.float32)
    elif cast == 2:    # cyan
        mult = np.array([0.75, 1.10, 1.25], np.float32)
    else:              # sepia
        mult = np.array([1.15, 1.00, 0.80], np.float32)
    out = _clamp_u8(out.astype(np.float32) * mult[None, None, :])
    return out, pan, cats, tuple(int(x) for x in img.shape[:2])


def _stuff_merge_pass(pan, cats):
    """Merge every cat==1 segment into ONE id; return (pan, cats)."""
    pan = pan.astype(np.int32)
    cats = np.asarray(cats, dtype=np.int32)
    N = int(pan.max()) if pan.size else 0
    if N == 0:
        return pan, np.zeros(0, dtype=np.int32)
    stuff_ids = {i + 1 for i in range(min(N, cats.size)) if cats[i] == 1}
    if not stuff_ids:
        return pan, cats
    present = set(np.unique(pan[pan > 0]).tolist())
    lut = np.zeros(N + 1, dtype=np.int32)
    nxt = 1
    new_cats = []
    stuff_out_id = None
    for sid in range(1, N + 1):
        if sid not in present:
            continue
        if sid in stuff_ids:
            if stuff_out_id is None:
                stuff_out_id = nxt
                new_cats.append(1)
                nxt += 1
            lut[sid] = stuff_out_id
        elif sid <= cats.size:
            lut[sid] = nxt
            new_cats.append(int(cats[sid - 1]))
            nxt += 1
    new_pan = lut[pan]
    return new_pan.astype(np.int32), np.asarray(new_cats, np.int32)


def _mosaic_jittered(item, pool, rng, T=1024):
    """70% path: jittered 2x2 mosaic from anchor + 3 val mates."""
    items = [item]
    if pool:
        mates = rng.choice(len(pool), size=min(3, len(pool)),
                           replace=len(pool) < 3)
        for mi in np.atleast_1d(mates):
            items.append(pool[int(mi)])
    while len(items) < 4:
        items.append(item)
    tuples = []
    for it in items[:4]:
        im, pm, ct = _unpack_item(it)
        tuples.append((im, pm, ct))
    im, pm, ct = aug._mosaic(tuples, rng, target=T)
    # _mosaic already merges stuff + contiguous ids; ensure cats dtype
    return im, pm.astype(np.int32), ct.astype(np.int32)


def _fit_crop_1024(img, pan, T=1024):
    """Aspect-preserving cover-fit + center crop to T x T."""
    H, W = img.shape[:2]
    sc = max(T / H, T / W)
    nH, nW = max(1, int(round(H * sc))), max(1, int(round(W * sc)))
    im = cv2.resize(img, (nW, nH), interpolation=cv2.INTER_LINEAR)
    pm = cv2.resize(pan.astype(np.float32), (nW, nH),
                    interpolation=cv2.INTER_NEAREST).astype(np.int32)
    y0 = max(0, (nH - T) // 2)
    x0 = max(0, (nW - T) // 2)
    return (im[y0:y0 + T, x0:x0 + T],
            pm[y0:y0 + T, x0:x0 + T])


def _cutmix_patch(item, rng, T=1024):
    """30% path: aspect-fit anchor to 1024 + 1-2 pasted val patches."""
    img, pan, cats = _unpack_item(item)
    im, pm = _fit_crop_1024(img, pan, T)
    # build pan->cat lookup for this image
    N = int(pm.max()) if pm.size else 0
    cat_of = np.zeros(N + 1, dtype=np.int32)
    for sid in range(1, N + 1):
        if sid - 1 < cats.size:
            cat_of[sid] = cats[sid - 1]
    n_patches = int(rng.randint(1, 3))
    for _ in range(n_patches):
        if not item.get("_pool"):
            break
        mate = item["_pool"][int(rng.randint(0, len(item["_pool"])))]
        m_im, m_pm, m_ct = _unpack_item(mate)
        m_im, m_pm = _fit_crop_1024(m_im, m_pm, T)
        side = int(T * float(rng.uniform(0.25, 0.50)))
        side = min(side, T)
        # random patch top-left inside canvas
        px = int(rng.randint(0, T - side + 1))
        py = int(rng.randint(0, T - side + 1))
        patch_im = m_im[py:py + side, px:px + side]
        patch_pm = m_pm[py:py + side, px:px + side]
        if patch_im.shape[0] != side or patch_im.shape[1] != side:
            continue
        # remap mate ids: stuff->-1 marker handled later; things->fresh
        mN = int(m_pm.max()) if m_pm.size else 0
        m_cat = np.zeros(mN + 1, dtype=np.int32)
        for sid in range(1, mN + 1):
            if sid - 1 < m_ct.size:
                m_cat[sid] = m_ct[sid - 1]
        # new ids allocated from current max+1
        base = int(pm.max()) if pm.size else 0
        lut = np.zeros(mN + 1, dtype=np.int32)
        new_cats = []
        nxt = base + 1
        mate_stuff_nid = None
        for sid in range(1, mN + 1):
            c = int(m_cat[sid])
            if c == 1:
                if mate_stuff_nid is None:
                    mate_stuff_nid = nxt
                    new_cats.append((mate_stuff_nid, 1))
                    nxt += 1
                lut[sid] = mate_stuff_nid
            elif c in THING_CATS:
                lut[sid] = nxt
                new_cats.append((nxt, c))
                nxt += 1
        # extend cat_of (trim entries for ids no longer present in pan)
        ext = np.zeros(nxt, dtype=np.int32)
        keep_len = min(cat_of.size, base + 1)
        ext[:keep_len] = cat_of[:keep_len]
        for nid, c in new_cats:
            ext[nid] = c
        cat_of = ext
        pm[py:py + side, px:px + side] = lut[patch_pm]
        im[py:py + side, px:px + side] = patch_im
    pm, cats2 = _stuff_merge_pass(pm, cat_of[1:])
    return im.astype(np.uint8), pm.astype(np.int32), cats2.astype(np.int32)


def _b4_mosaic_cutmix(item, pool, rng):
    if rng.rand() < 0.70:
        im, pm, ct = _mosaic_jittered(item, pool, rng, T=1024)
        pm, ct = _stuff_merge_pass(pm, ct)
        return im, pm, ct, (1024, 1024)
    item2 = dict(item)
    item2["_pool"] = pool if pool else []
    im, pm, ct = _cutmix_patch(item2, rng, T=1024)
    return im, pm, ct, (1024, 1024)


def _affine_tilt(img, pan, rng, max_deg=18.0, T=None):
    H, W = img.shape[:2]
    ang = float(rng.uniform(-max_deg, max_deg))
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), ang, 1.0)
    im = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    pm = cv2.warpAffine(pan.astype(np.float32), M, (W, H),
                        flags=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0
                        ).astype(np.int32)
    return im, pm


def _b5_stacked(item, pool, iid, rng):
    if rng.rand() < 0.5:
        im, pm, ct, ohw = _b4_mosaic_cutmix(item, pool, rng)
    else:
        img, pan, cats = _unpack_item(item)
        im, pm = _affine_tilt(img, pan, rng)
        N = int(pm.max()) if pm.size else 0
        # pan ids unchanged by warp; rebuild cats for surviving ids 1..N
        ct = np.zeros(N, dtype=np.int32)
        for sid in range(1, N + 1):
            ct[sid - 1] = int(cats[sid - 1]) if sid - 1 < cats.size else 1
        ohw = _item_orig_hw(item, img)
    # then B3 dark/color
    im, pm, ct, _ = _b3_dark_color(im, pm, ct, rng)
    # then B1 noise (sigma 35..70) OR B2 blur (k 11..19)
    if rng.rand() < 0.5:
        f = im.astype(np.float32)
        sigma = float(rng.uniform(35.0, 70.0))
        noise = rng.normal(0.0, sigma, size=im.shape).astype(np.float32)
        speck = float(rng.uniform(0.08, 0.18))
        mult = 1.0 + rng.normal(0.0, speck, size=im.shape[:2])[:, :, None]
        im = _clamp_u8(f * mult + noise)
    else:
        k = int(rng.choice([11, 13, 15, 17, 19]))
        im = cv2.GaussianBlur(im, (k, k), 0)
    pm, ct = _stuff_merge_pass(pm, ct)
    return im.astype(np.uint8), pm.astype(np.int32), ct.astype(np.int32), ohw


def corrupt_item(item, bucket, iid=None, val_pool=None):
    """Deterministic corruption of one cached val item.

    item: dict-like with img/pan/seg_ids/seg_cats (from load_cached).
    val_pool: optional list of OTHER cached val items (B4/B5 mates only).
    Returns (img_aug uint8, pan_aug int32, cats_aug int32, orig_hw (H,W)).
    """
    if iid is None:
        iid = item.get("iid", "unknown") if isinstance(item, dict) else "unknown"
    rng = _rng(iid, bucket)
    pool = list(val_pool) if val_pool else []
    if bucket == "B0_clean":
        return _b0(item, iid)
    if bucket == "B1_noise":
        img, pan, cats = _unpack_item(item)
        im, pm, ct, _ = _b1_noise(img, pan, cats, rng)
        return im, pm, ct, _item_orig_hw(item, img)
    if bucket == "B2_blur":
        img, pan, cats = _unpack_item(item)
        im, pm, ct, _ = _b2_blur(img, pan, cats, rng)
        return im, pm, ct, _item_orig_hw(item, img)
    if bucket == "B3_dark_color":
        img, pan, cats = _unpack_item(item)
        im, pm, ct, _ = _b3_dark_color(img, pan, cats, rng)
        return im, pm, ct, _item_orig_hw(item, img)
    if bucket == "B4_mosaic_cutmix":
        return _b4_mosaic_cutmix(item, pool, rng)
    if bucket == "B5_stacked":
        return _b5_stacked(item, pool, iid, rng)
    raise ValueError(f"unknown bucket {bucket!r}")


# ------------------------------------------------------------------ GT
def _reindex_pan(pan, cats):
    """Contiguous 1..Ng keeping non-empty ids; cats aligned by old id."""
    pan = pan.astype(np.int32)
    cats = np.asarray(cats, dtype=np.int32)
    N = int(pan.max()) if pan.size else 0
    if N == 0:
        return pan, np.zeros(0, np.int32)
    present = np.unique(pan[pan > 0])
    lut = np.zeros(N + 1, dtype=np.int32)
    new_cats = []
    for new_id, old in enumerate(present.tolist(), start=1):
        lut[int(old)] = new_id
        c = int(cats[old - 1]) if 0 <= old - 1 < cats.size else 1
        new_cats.append(c)
    return lut[pan].astype(np.int32), np.asarray(new_cats, np.int32)


def build_work_gt(pan_aug, cats_aug, work_hw):
    """Resize pan to work_hw (INTER_NEAREST), re-index contiguous 1..Ng.

    Returns (gt_pan_w int32 (Hw,Ww), gt_cats_w int32 (Ng+1,), gt_cats_w[0]=0).
    """
    Hw, Ww = int(work_hw[0]), int(work_hw[1])
    pan = np.asarray(pan_aug, dtype=np.int32)
    cats = np.asarray(cats_aug, dtype=np.int32)
    if pan.shape[:2] != (Hw, Ww):
        pan = cv2.resize(pan.astype(np.float32), (Ww, Hw),
                         interpolation=cv2.INTER_NEAREST).astype(np.int32)
    pan, cats = _reindex_pan(pan, cats)
    cats_w = np.zeros(len(cats) + 1, dtype=np.int32)
    cats_w[1:] = cats
    return pan.astype(np.int32), cats_w


def build_gt_rle_segments(pan_aug, cats_aug, target_hw=None):
    """Strict non-overlapping COCO RLE list at target_hw (default pan shape).

    Returns [{'category_id','segmentation':{'size':[H,W],'counts'}}].
    """
    pan = np.asarray(pan_aug, dtype=np.int32)
    cats = np.asarray(cats_aug, dtype=np.int32)
    if target_hw is not None:
        Hw, Ww = int(target_hw[0]), int(target_hw[1])
        if pan.shape[:2] != (Hw, Ww):
            pan = cv2.resize(pan.astype(np.float32), (Ww, Hw),
                             interpolation=cv2.INTER_NEAREST).astype(np.int32)
    pan, cats = _reindex_pan(pan, cats)
    H, W = pan.shape[:2]
    out = []
    for sid in range(1, len(cats) + 1):
        m = pan == sid
        if not m.any():
            continue
        out.append({
            "category_id": int(cats[sid - 1]),
            "segmentation": {"size": [int(H), int(W)],
                             "counts": encode_rle(m)},
        })
    return out


if __name__ == "__main__":
    print("corrupt_val_v2 buckets:", BUCKET_NAMES)
