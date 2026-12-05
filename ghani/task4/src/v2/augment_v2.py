"""Task-4 v2 augmentation — domain-matched heavy stacked corruptions + LSJ/CutMix.

Extends v1/augment_v1 for Stage-2 retraining to close the test domain gap:
  * 50% Large Scale Jitter (LSJ) object-biased zoom-in crop (1.05x-1.85x)
  * 2x2 Mosaic (p=0.22) + CutMix object/background overwrite (p=0.18)
  * Mild affine tilt + grid elastic / sinusoidal wave warp
  * 88% stacked photometric+sensor corruptions (12% clean spatial-only):
      - dark/gamma, extreme HSV saturation, Matrix-Green / Neon / Cyan / B&W casts
      - severe Gaussian / motion blur / blocky down-up pixelation
      - local smudge / shadow spot
      - heavy RGB chromatic noise + speckle + JPEG artifacts
  * Curriculum warmup (severity=0.45 for epoch < warmup_epochs, else 1.0)

Strict AST rules: use minimum/maximum clamping, pure OpenCV + NumPy.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent
for _p in [_SRC, _SRC / "common", _HERE, _SRC / "v1"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from v1 import augment_v1 as aug1                        # noqa: E402
from v2 import corrupt_val_v2 as cv2k                    # noqa: E402

THING_CATS = (2, 3, 4)
MAX_THING_SEGS_V2 = 195
MIN_SEG_AREA_V2 = 4


def _clamp_u8(x):
    return np.minimum(np.maximum(x, 0.0), 255.0).astype(np.uint8)


def _lsj_crop_or_letterbox(img, pan, target, rng):
    """50% zoom-in crop (50% Thing-biased) vs 50% jittered letterbox."""
    if rng.rand() >= 0.50:
        return aug1._letterbox(img, pan, target, rng,
                               jitter=(0.55, 1.05), center=False)
    T = int(target)
    H, W = img.shape[:2]
    fit = min(T / max(1, H), T / max(1, W))
    scale = fit * float(rng.uniform(1.05, 1.85))
    nH, nW = max(1, int(round(H * scale))), max(1, int(round(W * scale)))
    im_r, pm_r = aug1._resize_pair(img, pan, (nW, nH))

    # Optional bias center near a foreground object pixel when cropped
    cy_pref = cx_pref = None
    if (nH > T or nW > T) and rng.rand() < 0.50:
        fg = np.nonzero(pm_r > 0)
        if fg[0].size > 0:
            pick = int(rng.randint(0, fg[0].size))
            cy_pref = int(fg[0][pick])
            cx_pref = int(fg[1][pick])

    out_im = np.zeros((T, T, 3), dtype=np.uint8)
    out_pm = np.zeros((T, T), dtype=np.int32)

    if nH >= T:
        if cy_pref is not None:
            jit = int(rng.randint(-T // 4, T // 4 + 1))
            sy = max(0, min(nH - T, cy_pref - T // 2 + jit))
        else:
            sy = int(rng.randint(0, nH - T + 1))
        dy, hh = 0, T
    else:
        sy = 0
        dy = int(rng.randint(0, T - nH + 1))
        hh = nH

    if nW >= T:
        if cx_pref is not None:
            jit = int(rng.randint(-T // 4, T // 4 + 1))
            sx = max(0, min(nW - T, cx_pref - T // 2 + jit))
        else:
            sx = int(rng.randint(0, nW - T + 1))
        dx, ww = 0, T
    else:
        sx = 0
        dx = int(rng.randint(0, T - nW + 1))
        ww = nW

    out_im[dy:dy + hh, dx:dx + ww] = im_r[sy:sy + hh, sx:sx + ww]
    out_pm[dy:dy + hh, dx:dx + ww] = pm_r[sy:sy + hh, sx:sx + ww]
    return out_im, out_pm


def _fit_crop_square(img, pan, T):
    H, W = img.shape[:2]
    sc = max(T / max(1, H), T / max(1, W))
    nH, nW = max(1, int(round(H * sc))), max(1, int(round(W * sc)))
    im, pm = aug1._resize_pair(img, pan, (nW, nH))
    y0 = max(0, (nH - T) // 2)
    x0 = max(0, (nW - T) // 2)
    return im[y0:y0 + T, x0:x0 + T], pm[y0:y0 + T, x0:x0 + T]


def _paste_cutmix_patches(im, pm, cats, mates, rng, n_patches=1):
    """Overwrite random rectangles with patches from mate images (no ghosts)."""
    if not mates:
        return im, pm, cats
    T = im.shape[0]
    im = im.copy()
    pm = pm.astype(np.int32).copy()
    cats = np.asarray(cats, dtype=np.int32)
    N = int(pm.max()) if pm.size else 0
    cat_of = np.zeros(N + 1, dtype=np.int32)
    for sid in range(1, min(N, cats.size) + 1):
        cat_of[sid] = int(cats[sid - 1])

    for _ in range(int(n_patches)):
        m_img, m_pan, m_cats = mates[int(rng.randint(0, len(mates)))]
        m_im, m_pm = _fit_crop_square(m_img, m_pan.astype(np.int32), T)
        m_cats = np.asarray(m_cats, dtype=np.int32)
        side = min(T, max(32, int(T * float(rng.uniform(0.22, 0.50)))))
        px = int(rng.randint(0, T - side + 1))
        py = int(rng.randint(0, T - side + 1))
        patch_im = m_im[py:py + side, px:px + side]
        patch_pm = m_pm[py:py + side, px:px + side]

        mN = int(patch_pm.max()) if patch_pm.size else 0
        m_cat = np.zeros(mN + 1, dtype=np.int32)
        for sid in range(1, min(mN, m_cats.size) + 1):
            m_cat[sid] = int(m_cats[sid - 1])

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
        ext = np.zeros(nxt, dtype=np.int32)
        keep_len = min(cat_of.size, base + 1)
        ext[:keep_len] = cat_of[:keep_len]
        for nid, c in new_cats:
            ext[nid] = c
        cat_of = ext

        pm[py:py + side, px:px + side] = lut[patch_pm]
        im[py:py + side, px:px + side] = patch_im

    pm, cats_out = cv2k._stuff_merge_pass(pm, cat_of[1:])
    return im.astype(np.uint8), pm.astype(np.int32), cats_out.astype(np.int32)


def _affine_tilt(im, pm, rng, max_deg=15.0):
    H, W = im.shape[:2]
    ang = float(rng.uniform(-max_deg, max_deg))
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), ang, 1.0)
    im_w = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    pm_w = cv2.warpAffine(pm.astype(np.float32), M, (W, H),
                          flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0
                          ).astype(np.int32)
    return im_w, pm_w


def _wave_warp(im, pm, rng):
    """Sinusoidal ripple warp matched to watery/wavy test distortions."""
    H, W = im.shape[:2]
    amp_x = float(rng.uniform(8.0, 22.0))
    amp_y = float(rng.uniform(8.0, 22.0))
    freq_x = float(rng.uniform(1.0, 3.0))
    freq_y = float(rng.uniform(1.0, 3.0))
    ph_x = float(rng.uniform(0.0, 2.0 * np.pi))
    ph_y = float(rng.uniform(0.0, 2.0 * np.pi))
    xs = np.arange(W, dtype=np.float32)
    ys = np.arange(H, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    dx = amp_x * np.sin(2.0 * np.pi * freq_y * gy / max(1, H) + ph_x)
    dy = amp_y * np.sin(2.0 * np.pi * freq_x * gx / max(1, W) + ph_y)
    mx = (gx + dx).astype(np.float32)
    my = (gy + dy).astype(np.float32)
    im_w = cv2.remap(im, mx, my, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT_101)
    pm_w = cv2.remap(pm.astype(np.float32), mx, my, cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0
                     ).astype(np.int32)
    return im_w, pm_w


def _photometric_heavy(im, rng, sev=1.0):
    """Dark/gamma + extreme saturation + channel-crush casts."""
    f = im.astype(np.float32)
    if rng.rand() < 0.65:
        bri_lo = 1.0 - 0.72 * sev
        bri_hi = 1.0 + 0.25 * sev
        f = f * float(rng.uniform(bri_lo, bri_hi))
        gamma = float(rng.uniform(1.0 - 0.35 * sev, 1.0 + 1.0 * sev))
        f = 255.0 * np.power(
            np.minimum(np.maximum(f / 255.0, 0.0), 1.0), gamma)

    if rng.rand() < 0.55:
        hsv = cv2.cvtColor(_clamp_u8(f), cv2.COLOR_RGB2HSV).astype(np.float32)
        sat_m = float(rng.uniform(1.0 + 0.35 * sev, 1.0 + 1.8 * sev))
        hsv[:, :, 1] = np.minimum(hsv[:, :, 1] * sat_m, 255.0)
        f = cv2.cvtColor(_clamp_u8(hsv), cv2.COLOR_HSV2RGB).astype(np.float32)

    if rng.rand() < 0.50:
        kind = int(rng.randint(0, 5))
        if kind == 0:    # Matrix-Green crush
            mult = np.array([float(rng.uniform(0.25, 0.65)),
                             float(rng.uniform(1.15, 1.50)),
                             float(rng.uniform(0.25, 0.65))], np.float32)
            f = f * mult[None, None, :]
        elif kind == 1:  # Neon Red-Orange
            mult = np.array([float(rng.uniform(1.20, 1.55)),
                             float(rng.uniform(0.70, 1.05)),
                             float(rng.uniform(0.25, 0.65))], np.float32)
            f = f * mult[None, None, :]
        elif kind == 2:  # Cyan / Blue Night
            mult = np.array([float(rng.uniform(0.35, 0.75)),
                             float(rng.uniform(0.95, 1.25)),
                             float(rng.uniform(1.15, 1.50))], np.float32)
            f = f * mult[None, None, :]
        elif kind == 3:  # Sepia
            mult = np.array([1.15, 0.95, 0.65], np.float32)
            f = f * mult[None, None, :]
        else:            # Pure Grayscale B&W
            g = cv2.cvtColor(_clamp_u8(f), cv2.COLOR_RGB2GRAY)
            f = np.repeat(g[:, :, None], 3, axis=2).astype(np.float32)

    if rng.rand() < 0.35:
        a = float(rng.uniform(1.0 - 0.55 * sev, 1.0 + 0.45 * sev))
        f = (f - 127.5) * a + 127.5
    return _clamp_u8(f)


def _blur_heavy(im, rng, sev=1.0):
    r = rng.rand()
    if r < 0.35:
        ks = [5, 9, 13, 17] if sev < 0.7 else [5, 9, 13, 17, 21, 27]
        k = int(rng.choice(ks))
        return cv2.GaussianBlur(im, (k, k), 0)
    if r < 0.70:
        ks = [7, 11, 15] if sev < 0.7 else [7, 11, 15, 21, 25]
        k = int(rng.choice(ks))
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1.0 / k
        ang = float(rng.uniform(0.0, 180.0))
        M = cv2.getRotationMatrix2D((k / 2.0, k / 2.0), ang, 1.0)
        ker = cv2.warpAffine(ker, M, (k, k))
        s = ker.sum()
        if s > 0:
            ker /= s
        return cv2.filter2D(im, -1, ker)
    # severe down-up scale + blocky NEAREST pixelation
    lo = 0.25 if sev < 0.7 else 0.14
    s = float(rng.uniform(lo, 0.50))
    H, W = im.shape[:2]
    interp = cv2.INTER_NEAREST if rng.rand() < 0.50 else cv2.INTER_LINEAR
    small = cv2.resize(im, (max(1, int(W * s)), max(1, int(H * s))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (W, H), interpolation=interp)


def _smudge_spot(im, rng):
    """Local soft elliptical shadow/smudge spot without altering pan GT."""
    H, W = im.shape[:2]
    mask = np.zeros((H, W), dtype=np.float32)
    cx = int(rng.randint(W // 5, max(W // 5 + 1, 4 * W // 5)))
    cy = int(rng.randint(H // 5, max(H // 5 + 1, 4 * H // 5)))
    rx = max(8, int(W * float(rng.uniform(0.15, 0.35))))
    ry = max(8, int(H * float(rng.uniform(0.15, 0.35))))
    ang = float(rng.uniform(0.0, 180.0))
    cv2.ellipse(mask, (cx, cy), (rx, ry), ang, 0.0, 360.0, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (31, 31), 0)[:, :, None]
    if rng.rand() < 0.5:
        alt = im.astype(np.float32) * float(rng.uniform(0.35, 0.65))
    else:
        alt = cv2.GaussianBlur(im, (21, 21), 0).astype(np.float32)
    blended = im.astype(np.float32) * (1.0 - mask) + alt * mask
    return _clamp_u8(blended)


def _noise_and_jpeg(im, rng, sev=1.0):
    f = im.astype(np.float32)
    sigma = float(rng.uniform(12.0, max(20.0, 95.0 * sev)))
    noise = rng.normal(0.0, sigma, size=im.shape).astype(np.float32)
    speck = float(rng.uniform(0.06, max(0.08, 0.22 * sev)))
    mult = 1.0 + rng.normal(0.0, speck, size=im.shape[:2])[:, :, None]
    out = _clamp_u8(f * mult + noise)
    if rng.rand() < 0.35:
        q = int(rng.randint(12, 51))
        ok, enc = cv2.imencode(
            ".jpg", out[:, :, ::-1],
            [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec[:, :, ::-1]
    return np.ascontiguousarray(out)


def _prune_v2(img, pan, cats):
    """Merge stuff, drop <MIN_SEG_AREA_V2 things, keep <=195 largest, re-index."""
    if pan.size == 0 or int(pan.max()) == 0:
        return img, np.zeros_like(pan, dtype=np.int32), np.zeros(0, np.int32)
    pan, cats = cv2k._stuff_merge_pass(pan, cats)
    N = int(pan.max()) if pan.size else 0
    if N == 0:
        return img, pan.astype(np.int32), np.zeros(0, dtype=np.int32)
    counts = np.bincount(pan.ravel(), minlength=N + 1)
    areas = counts[1:]
    keep = []
    stuff_idx = [i for i in range(N)
                 if i < cats.size and cats[i] == 1 and areas[i] > 0]
    if stuff_idx:
        keep.append(max(stuff_idx, key=lambda i: areas[i]))
    thing_idx = [i for i in range(N)
                 if i < cats.size and cats[i] in THING_CATS
                 and areas[i] >= MIN_SEG_AREA_V2]
    thing_idx.sort(key=lambda i: -areas[i])
    keep += thing_idx[:MAX_THING_SEGS_V2]
    if not keep:
        return img, np.zeros_like(pan, dtype=np.int32), np.zeros(0, np.int32)
    keep = sorted(keep)
    lut = np.zeros(N + 1, dtype=np.int32)
    for new_id, old_i in enumerate(keep, start=1):
        lut[old_i + 1] = new_id
    new_pan = lut[pan]
    new_cats = cats[np.asarray(keep, dtype=np.int64)]
    return img, new_pan.astype(np.int32), new_cats.astype(np.int32)


def augment_v2(img, pan, seg_cats, rng, train=True, target=896,
               mosaic_items=None, mosaic_p=0.22, cutmix_p=0.18,
               epoch=0, warmup_epochs=3):
    """Stage-2 domain-matched training & clean deterministic eval pipeline."""
    img = np.ascontiguousarray(img)
    pan = np.asarray(pan, dtype=np.int32)
    cats = np.asarray(seg_cats, dtype=np.int32)
    if not train:
        im, pm = aug1._letterbox(img, pan, target, rng, center=True)
        return aug1._finalize_ids(im, pm, cats)

    sev = 0.45 if int(epoch) < int(warmup_epochs) else 1.0
    mates = list(mosaic_items[1:]) if mosaic_items else []
    p_mode = float(rng.rand())

    if mosaic_items is not None and len(mosaic_items) >= 4 \
            and p_mode < mosaic_p:
        im, pm, cats = aug1._mosaic(mosaic_items, rng, target=target)
        if mates and rng.rand() < 0.25:
            im, pm, cats = _paste_cutmix_patches(
                im, pm, cats, mates, rng, n_patches=1)
    elif mates and p_mode < (mosaic_p + cutmix_p):
        if rng.rand() < 0.85:
            im, pm = aug1._d4(img, pan, rng)
        else:
            im, pm = img.copy(), pan.copy()
        im, pm = _lsj_crop_or_letterbox(im, pm, target, rng)
        im, pm, cats = _paste_cutmix_patches(
            im, pm, cats, mates, rng, n_patches=int(rng.randint(1, 3)))
    else:
        if rng.rand() < 0.85:
            im, pm = aug1._d4(img, pan, rng)
        else:
            im, pm = img.copy(), pan.copy()
        im, pm = _lsj_crop_or_letterbox(im, pm, target, rng)
        if rng.rand() < 0.15 * sev:
            im, pm = _affine_tilt(im, pm, rng, max_deg=15.0)
        if rng.rand() < 0.15 * sev:
            if rng.rand() < 0.5:
                im, pm = aug1._elastic(im, pm, rng)
            else:
                im, pm = _wave_warp(im, pm, rng)

    # Stacked corruptions on 88%; 12% clean spatial-only
    if rng.rand() < 0.88:
        if rng.rand() < 0.78 * sev:
            im = _photometric_heavy(im, rng, sev=sev)
        if rng.rand() < 0.45 * sev:
            im = _blur_heavy(im, rng, sev=sev)
        if rng.rand() < 0.15 * sev:
            im = _smudge_spot(im, rng)
        if rng.rand() < 0.48 * sev:
            im = _noise_and_jpeg(im, rng, sev=sev)
        if rng.rand() < 0.15:
            im, pm = aug1._dropout(im, pm, rng)

    return _prune_v2(im, pm, cats)
