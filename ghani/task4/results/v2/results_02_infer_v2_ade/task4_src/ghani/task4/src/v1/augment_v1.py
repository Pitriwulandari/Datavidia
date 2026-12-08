"""Task-4 v1 augmentation — domain-matched to test anomalies.

Pure OpenCV + NumPy implementation (works without albumentations; the
same call signature would accept an albumentations pipeline if present,
but we intentionally keep zero hard dependency).

Input : img uint8 (H,W,3), pan int32 (H,W) with values 0..N
        (pan value v -> segment index v-1), seg_cats int array (N,)
        competition category ids {1,2,3,4}.
Output: img_aug uint8 (T,T,3), pan_aug int32 (T,T) re-indexed 1..M,
        seg_cats_aug int32 (M,) — pan values strictly synced (NEAREST).

Pipeline (train=True):
  1. 2x2 Mosaic p=0.20  (quadrants from OTHER train-split items only —
     caller passes the sampled pool; Stuff cat-1 pixels merge into ONE
     segment across all quadrants)
  2. Geometric p=0.80: full D4 (rot90 x flipLR x flipUD) +
     scale-jitter + aspect-preserving letterbox/crop to T x T (black pad,
     pan pad = 0 background)
  3. Corruptions: blur p=0.30, lighting/color p=0.45, noise p=0.25,
     elastic/wave p=0.15, coarse dropout p=0.20
Post: prune area<4px, <=1 Stuff, <=190 Things (largest kept), ids
re-indexed contiguously.
"""
from __future__ import annotations

import cv2
import numpy as np

THING_CATS = (2, 3, 4)
STUFF_CATS = (1,)
MAX_THING_SEGS = 190
MIN_SEG_AREA = 4


def _resize_pair(img, pan, size):
    """size=(W,H) target; img INTER_LINEAR, pan INTER_NEAREST."""
    H, W = size[1], size[0]
    if img.shape[:2] == (H, W):
        return img, pan
    im = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)
    pm = cv2.resize(pan.astype(np.int32), (W, H),
                    interpolation=cv2.INTER_NEAREST)
    return im, pm


def _d4(img, pan, rng):
    k = int(rng.randint(0, 4))
    if k:
        img = np.rot90(img, k)
        pan = np.rot90(pan, k)
    if rng.rand() < 0.5:
        img = np.fliplr(img)
        pan = np.fliplr(pan)
    if rng.rand() < 0.5:
        img = np.flipud(img)
        pan = np.flipud(pan)
    return np.ascontiguousarray(img), np.ascontiguousarray(pan)


def _letterbox(img, pan, target, rng, jitter=(0.55, 1.0), center=False):
    """Aspect-preserving scale + black letterbox OR center crop to
    target x target. pan padded with 0. center=True -> deterministic
    centered padding (eval mode)."""
    T = target
    H, W = img.shape[:2]
    fit = min(T / H, T / W)
    scale = fit * (1.0 if center else float(rng.uniform(*jitter)))
    nH, nW = max(1, int(round(H * scale))), max(1, int(round(W * scale)))
    img_r, pan_r = _resize_pair(img, pan, (nW, nH))
    out_img = np.zeros((T, T, 3), dtype=np.uint8)
    out_pan = np.zeros((T, T), dtype=np.int32)
    if nH <= T and nW <= T:
        if center:
            y0 = (T - nH) // 2
            x0 = (T - nW) // 2
        else:
            y0 = int(rng.randint(0, T - nH + 1))
            x0 = int(rng.randint(0, T - nW + 1))
        out_img[y0:y0 + nH, x0:x0 + nW] = img_r
        out_pan[y0:y0 + nH, x0:x0 + nW] = pan_r
    else:
        # center crop (scale > fit)
        y0 = (nH - T) // 2
        x0 = (nW - T) // 2
        out_img[:] = img_r[y0:y0 + T, x0:x0 + T]
        out_pan[:] = pan_r[y0:y0 + T, x0:x0 + T]
    return out_img, out_pan


def _blur(img, rng):
    r = rng.rand()
    if r < 0.4:
        k = int(rng.choice([3, 5, 7, 9, 11, 13]))
        return cv2.GaussianBlur(img, (k, k), 0)
    if r < 0.7:
        k = int(rng.choice([5, 7, 9, 11, 15]))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        ang = float(rng.uniform(0, np.pi))
        M = cv2.getRotationMatrix2D((k / 2, k / 2), np.degrees(ang), 1)
        kernel = cv2.warpAffine(kernel, M, (k, k))
        s = kernel.sum()
        if s > 0:
            kernel /= s
        return cv2.filter2D(img, -1, kernel)
    # downscale-upscale
    s = float(rng.uniform(0.25, 0.65))
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))),
                       interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _lighting(img, rng):
    r = rng.rand()
    f = img.astype(np.float32)
    if r < 0.35:
        # brightness / gamma (mimic darker test dist)
        g = float(rng.uniform(0.45, 1.35))
        f = np.minimum(np.maximum(f * g, 0.0), 255.0)
        if rng.rand() < 0.5:
            gamma = float(rng.uniform(0.6, 1.8))
            f = 255.0 * np.power(np.minimum(np.maximum(f / 255.0, 0.0), 1.0), gamma)
    elif r < 0.6:
        # contrast
        a = float(rng.uniform(0.6, 1.5))
        f = (f - 127.5) * a + 127.5
    elif r < 0.85:
        # channel shift / tint
        gains = rng.uniform(0.75, 1.3, size=3).astype(np.float32)
        f = f * gains[None, None, :]
        if rng.rand() < 0.4:
            f[:, :, 1] *= float(rng.uniform(1.05, 1.4))   # green/cyan cast
    else:
        # grayscale / sepia
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        if rng.rand() < 0.5:
            f = np.repeat(gray[:, :, None], 3, axis=2).astype(np.float32)
        else:
            f = f * np.array([1.1, 0.95, 0.75], np.float32)[None, None, :]
    return np.minimum(np.maximum(f, 0.0), 255.0).astype(np.uint8)


def _noise(img, rng):
    sigma = float(rng.uniform(5, 28))
    n = rng.normal(0, sigma, img.shape).astype(np.float32)
    return np.minimum(np.maximum(img.astype(np.float32) + n, 0.0), 255.0).astype(np.uint8)


def _elastic(img, pan, rng):
    h, w = img.shape[:2]
    gh, gw = 8, 8
    dx = cv2.resize(rng.uniform(-14, 14, (gh, gw)).astype(np.float32),
                    (w, h), interpolation=cv2.INTER_LINEAR)
    dy = cv2.resize(rng.uniform(-14, 14, (gh, gw)).astype(np.float32),
                    (w, h), interpolation=cv2.INTER_LINEAR)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32),
                         np.arange(h, dtype=np.float32))
    map_x = (xs + dx).astype(np.float32)
    map_y = (ys + dy).astype(np.float32)
    im = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REFLECT_101)
    pm = cv2.remap(pan.astype(np.int32), map_x, map_y, cv2.INTER_NEAREST,
                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return im, pm.astype(np.int32)


def _dropout(img, pan, rng):
    h, w = img.shape[:2]
    n = int(rng.randint(1, 5))
    out_img = img.copy()
    out_pan = pan.copy()
    for _ in range(n):
        ch = int(rng.uniform(0.03, 0.12) * h)
        cw = int(rng.uniform(0.03, 0.12) * w)
        y = int(rng.randint(0, max(1, h - ch)))
        x = int(rng.randint(0, max(1, w - cw)))
        out_img[y:y + ch, x:x + cw] = 0
        out_pan[y:y + ch, x:x + cw] = 0
    return out_img, out_pan


def _quad_resize(img, pan, bw, bh, rng):
    """Resize+jitter-crop one source image into a (bh,bw) box.
    Returns img (bh,bw,3) uint8, pan (bh,bw) int32 with SOURCE ids."""
    H, W = img.shape[:2]
    s = float(rng.uniform(0.8, 1.15))
    nW = max(8, int(W * s))
    nH = max(8, int(H * s))
    im_r, pm_r = _resize_pair(img, pan, (nW, nH))
    if nW >= bw and nH >= bh:
        cx = (nW - bw) // 2 + int(rng.randint(-bw // 8, bw // 8 + 1))
        cy = (nH - bh) // 2 + int(rng.randint(-bh // 8, bh // 8 + 1))
        cx = int(np.minimum(np.maximum(cx, 0), nW - bw))
        cy = int(np.minimum(np.maximum(cy, 0), nH - bh))
        return im_r[cy:cy + bh, cx:cx + bw], \
            pm_r[cy:cy + bh, cx:cx + bw]
    tmp_i = np.zeros((bh, bw, 3), np.uint8)
    tmp_p = np.zeros((bh, bw), np.int32)
    dy = (bh - nH) // 2
    dx = (bw - nW) // 2
    dst_y = max(0, dy); src_y = max(0, -dy)
    dst_x = max(0, dx); src_x = max(0, -dx)
    hh = min(bh - dst_y, nH - src_y)
    ww = min(bw - dst_x, nW - src_x)
    if hh > 0 and ww > 0:
        tmp_i[dst_y:dst_y + hh, dst_x:dst_x + ww] = im_r[src_y:src_y + hh, src_x:src_x + ww]
        tmp_p[dst_y:dst_y + hh, dst_x:dst_x + ww] = pm_r[src_y:src_y + hh, src_x:src_x + ww]
    return tmp_i, tmp_p


def _mosaic(items, rng, target=896):
    """2x2 mosaic from 4 same-split train items. Quadrant split jittered
    [0.35,0.65]; all Stuff (cat==1) pixels merge into ONE segment id.
    Returns (img, pan, cats) with contiguous pan ids 1..N."""
    T = target
    if len(items) >= 4:
        perm = rng.permutation(len(items))[:4]
        picks = [items[int(i)] for i in perm]
    else:
        picks = [items[int(rng.randint(0, len(items)))] for _ in range(4)]
    fx = int(T * float(rng.uniform(0.35, 0.65)))
    fy = int(T * float(rng.uniform(0.35, 0.65)))
    boxes = [(0, 0, fx, fy), (fx, 0, T, fy), (0, fy, fx, T), (fx, fy, T, T)]
    out_img = np.zeros((T, T, 3), dtype=np.uint8)
    out_pan = np.zeros((T, T), dtype=np.int32)
    stuff_mask = np.zeros((T, T), dtype=bool)
    gid_cat = {}                       # global_id -> competition cat
    next_gid = 1
    for qi, (img, pan, cats) in enumerate(picks):
        x0, y0, x1, y1 = boxes[qi]
        bw, bh = x1 - x0, y1 - y0
        im_r, pm_r = _quad_resize(img, pan, bw, bh, rng)
        out_img[y0:y1, x0:x1] = im_r
        # local contiguous remap of surviving source ids
        vals = np.unique(pm_r[pm_r > 0])
        if vals.size == 0:
            continue
        lut_local = np.zeros(int(vals.max()) + 1, dtype=np.int32)
        lut_local[vals.astype(np.int64)] = np.arange(1, vals.size + 1,
                                                     dtype=np.int32)
        pm_loc = lut_local[pm_r]
        cats_loc = cats[vals.astype(np.int64) - 1]      # cat per local id
        # global remap: things -> fresh gid; stuff -> stuff_mask
        glob_lut = np.zeros(vals.size + 1, dtype=np.int32)
        for li in range(1, vals.size + 1):
            cat = int(cats_loc[li - 1])
            if cat == 1:
                glob_lut[li] = -1                    # stuff marker
            else:
                glob_lut[li] = next_gid
                gid_cat[next_gid] = cat
                next_gid += 1
        pm_g = glob_lut[pm_loc]
        region = out_pan[y0:y1, x0:x1]
        region[pm_g > 0] = pm_g[pm_g > 0]
        stuff_mask[y0:y1, x0:x1] |= (pm_g == -1)
    if stuff_mask.any():
        gid_cat[next_gid] = 1
        out_pan[stuff_mask] = next_gid
        next_gid += 1
    n = next_gid - 1
    cats_out = np.array([gid_cat.get(g, 1) for g in range(1, n + 1)],
                        dtype=np.int32)
    return out_img, out_pan.astype(np.int32), cats_out


def _prune(img, pan, cats, rng):
    """Drop tiny segs, keep <=1 Stuff & <=190 Things (largest area),
    re-index pan contiguously, return (img, pan, cats)."""
    if pan.max() == 0:
        return img, pan.astype(np.int32), np.zeros(0, np.int32)
    counts = np.bincount(pan.ravel(), minlength=int(pan.max()) + 1)
    N = int(pan.max())
    areas = counts[1:]
    keep = []
    # stuff: keep largest cat-1 only
    stuff_idx = [i for i in range(N) if cats[i] == 1]
    if stuff_idx:
        keep.append(max(stuff_idx, key=lambda i: areas[i]))
    thing_idx = [i for i in range(N)
                 if cats[i] in THING_CATS and areas[i] >= MIN_SEG_AREA]
    thing_idx.sort(key=lambda i: -areas[i])
    keep += thing_idx[:MAX_THING_SEGS]
    # also keep stuff only if area>=MIN? spec: stuff merged; keep regardless
    if not keep:
        return img, np.zeros_like(pan, dtype=np.int32), \
            np.zeros(0, np.int32)
    keep = sorted(keep)
    lut = np.zeros(N + 1, dtype=np.int32)
    for new_id, old_i in enumerate(keep, start=1):
        lut[old_i + 1] = new_id
    new_pan = lut[pan]
    new_cats = cats[np.asarray(keep, dtype=np.int64)]
    return img, new_pan.astype(np.int32), new_cats.astype(np.int32)


def augment(img, pan, seg_cats, rng, train=True, target=896,
            mosaic_items=None, mosaic_p=0.20):
    """Main entry. Returns (img_aug uint8, pan_aug int32, cats_aug int32).
    seg_cats aligned with pan values 1..N (0-indexed array)."""
    img = np.ascontiguousarray(img)
    pan = pan.astype(np.int32)
    cats = np.asarray(seg_cats, dtype=np.int32)
    if not train:
        # eval: deterministic letterbox, no corruption/D4/mosaic
        im, pm = _letterbox(img, pan, target, rng, center=True)
        return _finalize_ids(im, pm, cats)

    use_mosaic = (mosaic_items is not None and len(mosaic_items) >= 4
                  and rng.rand() < mosaic_p)
    if use_mosaic:
        im, pm, cats = _mosaic(mosaic_items, rng, target)
    else:
        if rng.rand() < 0.8:
            im, pm = _d4(img, pan, rng)
        else:
            im, pm = img.copy(), pan.copy()
        im, pm = _letterbox(im, pm, target, rng)
        if rng.rand() < 0.15:
            im, pm = _elastic(im, pm, rng)

    # domain-shift corruptions apply to BOTH mosaic and single-image paths
    if rng.rand() < 0.30:
        im = _blur(im, rng)
    if rng.rand() < 0.45:
        im = _lighting(im, rng)
    if rng.rand() < 0.25:
        im = _noise(im, rng)
    if rng.rand() < 0.20:
        im, pm = _dropout(im, pm, rng)

    im, pm, cats = _prune(im, pm, cats, rng)
    return im, pm, cats


def _finalize_ids(img, pan, cats):
    """Re-index pan to contiguous 1..N keeping only existing cats."""
    if pan.max() == 0:
        return img, pan.astype(np.int32), np.zeros(0, np.int32)
    N = int(pan.max())
    present = np.unique(pan[pan > 0])
    lut = np.zeros(N + 1, dtype=np.int32)
    for i, v in enumerate(present, 1):
        lut[int(v)] = i
    return img, lut[pan].astype(np.int32), \
        cats[present.astype(np.int64) - 1].astype(np.int32)
