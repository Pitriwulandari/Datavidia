"""Forensic audit of the Task-4 TEST domain vs TRAIN domain (v1 -> v2).

CPU-only, targets < 60 s for all 302 train + 401 test images.

Reads per-image native-res stats from results/v0/image_stats.csv (already
computed by the v0 EDA) and adds fresh <=512 px measurements:
  * per-channel RGB mean/std + HSV distribution
  * channel dominance ratios + color-cast histogram
  * high-pass residual energy (sharp-vs-grainy separator)
  * automatic 2x2-mosaic seam detection on every 1024x1024 test image

Outputs:
  ghani/task4/results/v1/test_domain_audit.json
  ghani/task4/results/v1/test_domain_buckets.png   (5 rows x 6 tiles)
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent
for _p in [_SRC, _SRC / "common", _HERE]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common.splits import find_data_dir  # noqa: E402

TASK4 = _HERE.parents[1]
STATS_CSV = TASK4 / "results" / "v0" / "image_stats.csv"
OUT_DIR = TASK4 / "results" / "v1"
MAX_SIDE = 512
WORKERS = 8
SEAM_LO, SEAM_HI = 504, 520          # neighbor band around center 511->512


# ---------------------------------------------------------------- images
def _load_small(path: Path):
    """Return RGB uint8 array resized so max side <= MAX_SIDE."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = MAX_SIDE / max(w, h)
    if s < 1.0:
        im = im.resize((max(1, int(round(w * s))),
                        max(1, int(round(h * s)))),
                       Image.BILINEAR)
    return np.asarray(im)


def _img_stats(path: Path):
    """Per-image color metrics on the <=512 px version."""
    import cv2
    arr = _load_small(path)
    f = arr.astype(np.float32)
    rgb_mean = f.mean(axis=(0, 1))                     # R,G,B
    rgb_std = f.std(axis=(0, 1))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    hp = float((gray - blur).std())                    # high-pass energy
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    h = hsv[..., 0].astype(np.float32)
    s = hsv[..., 1].astype(np.float32)
    v = hsv[..., 2].astype(np.float32)
    # circular-safe hue mean via unit vectors
    ang = h * (np.pi / 90.0)
    hue_mean = float(np.degrees(np.arctan2(np.sin(ang).mean(),
                                           np.cos(ang).mean())) % 180.0)
    r, g, b = rgb_mean
    return {
        "rgb_mean": rgb_mean.tolist(),
        "rgb_std": rgb_std.tolist(),
        "hsv_mean": [hue_mean, float(s.mean()), float(v.mean())],
        "hsv_std": [float(h.std()), float(s.std()), float(v.std())],
        "ratio_r_over_g": float(r / max(g, 1.0)),
        "ratio_b_over_g": float(b / max(g, 1.0)),
        "green_excess": float(g - 0.5 * (r + b)),
        "b_minus_r": float(b - r),
        "hp_resid": hp,
    }


def _cast_label(hsv_mean):
    """Color-cast bucket from mean HSV (OpenCV hue 0..179)."""
    h, s, _v = hsv_mean
    if s < 15.0:
        return "near_gray"
    if 20.0 <= h < 45.0:
        return "yellow_warm"
    if 45.0 <= h < 85.0:
        return "green"
    if 85.0 <= h < 105.0:
        return "cyan"
    if h >= 130.0:
        return "purple_magenta"
    return "neutral_chromatic"


# ------------------------------------------------------------- seam check
def _seam_metrics(path: Path):
    """Center-cross seam ratio for a native 1024x1024 image.

    Compares the jump across the exact center lines (row 511->512 and
    col 511->512) against the median jump of neighbor lines 504..520.
    Returns dict with both directions + combined max.
    """
    from PIL import Image
    arr = np.asarray(Image.open(path).convert("RGB"),
                     dtype=np.float32)
    if arr.shape[0] != 1024 or arr.shape[1] != 1024:
        return None

    def jump_rows(k):
        return float(np.abs(arr[k] - arr[k - 1]).mean())

    def jump_cols(k):
        return float(np.abs(arr[:, k] - arr[:, k - 1]).mean())

    v_center = jump_rows(512)
    h_center = jump_cols(512)
    v_neigh = [jump_rows(k) for k in range(SEAM_LO, SEAM_HI + 1) if k != 512]
    h_neigh = [jump_cols(k) for k in range(SEAM_LO, SEAM_HI + 1) if k != 512]
    v_med = float(np.median(v_neigh)) + 1e-6
    h_med = float(np.median(h_neigh)) + 1e-6
    v_ratio = v_center / v_med
    h_ratio = h_center / h_med
    return {
        "v_seam": v_center, "h_seam": h_center,
        "v_med": float(np.median(v_neigh)),
        "h_med": float(np.median(h_neigh)),
        "v_ratio": float(v_ratio), "h_ratio": float(h_ratio),
        "seam_ratio": float(max(v_ratio, h_ratio)),
    }


# ------------------------------------------------------------------ main
def _q(vals, qs=(10, 25, 50, 75, 90, 95)):
    v = np.asarray(sorted(vals), dtype=np.float64)
    if v.size == 0:
        return {}
    return {f"q{int(q)}": float(np.percentile(v, q)) for q in qs}


def _bucket(n, total):
    return {"n": int(n), "pct": round(100.0 * n / max(total, 1), 2)}


def main():
    t0 = time.time()
    data_dir = find_data_dir()
    if data_dir is None:
        raise SystemExit("Task-4 dataset not found (set TASK4_DATA_DIR)")
    data_dir = Path(data_dir)
    stats = pd.read_csv(STATS_CSV)
    train_df = stats[stats["split"] == "train"].reset_index(drop=True)
    test_df = stats[stats["split"] == "test"].reset_index(drop=True)
    assert len(train_df) == 302 and len(test_df) == 401, \
        (len(train_df), len(test_df))

    def img_path(df_row, split):
        return data_dir / split / "images" / df_row["file"]

    # ---- pass 1: color + high-pass stats for every image --------------
    jobs = [(str(img_path(r, "train")), "train", r["image_id"])
            for _, r in train_df.iterrows()]
    jobs += [(str(img_path(r, "test")), "test", r["image_id"])
             for _, r in test_df.iterrows()]

    per_split = {"train": [], "test": []}
    hp_by_iid = {}
    done = [0]

    def work(job):
        path, split, iid = job
        try:
            st = _img_stats(Path(path))
        except Exception as e:  # keep audit alive on a corrupt file
            return (split, iid, None, str(e))
        return (split, iid, st, None)

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for split, iid, st, err in ex.map(work, jobs):
            done[0] += 1
            if st is None:
                print(f"  ! {split}/{iid}: {err}")
                continue
            per_split[split].append(st)
            if split == "test":
                hp_by_iid[iid] = st["hp_resid"]
            if done[0] % 100 == 0:
                print(f"  [{time.time()-t0:5.1f}s] stats {done[0]}/{len(jobs)}")

    # ---- aggregate color stats ----------------------------------------
    def agg(split):
        rows = per_split[split]
        rgb_mean = np.array([r["rgb_mean"] for r in rows])
        rgb_std = np.array([r["rgb_std"] for r in rows])
        hsv_mean = np.array([r["hsv_mean"] for r in rows])
        hsv_std = np.array([r["hsv_std"] for r in rows])
        casts = {}
        for r in rows:
            c = _cast_label(r["hsv_mean"])
            casts[c] = casts.get(c, 0) + 1
        return {
            "n": len(rows),
            "rgb_channel_mean": rgb_mean.mean(axis=0).round(3).tolist(),
            "rgb_channel_std_of_means":
                rgb_mean.std(axis=0).round(3).tolist(),
            "rgb_channel_std_avg": rgb_std.mean(axis=0).round(3).tolist(),
            "hsv_mean_avg": hsv_mean.mean(axis=0).round(3).tolist(),
            "hsv_std_avg": hsv_std.mean(axis=0).round(3).tolist(),
            "ratio_r_over_g": _q([r["ratio_r_over_g"] for r in rows]),
            "ratio_b_over_g": _q([r["ratio_b_over_g"] for r in rows]),
            "green_excess": _q([r["green_excess"] for r in rows]),
            "b_minus_r": _q([r["b_minus_r"] for r in rows]),
            "color_casts": casts,
            "hp_resid": _q([r["hp_resid"] for r in rows]),
        }

    color = {"train": agg("train"), "test": agg("test")}

    # ---- pass 2: anomaly buckets from native-res CSV stats ------------
    t = test_df
    n_test = len(t)
    buckets = {
        "saturation_gt_100": _bucket(int((t["saturation"] > 100).sum()), n_test),
        "saturation_gt_120": _bucket(int((t["saturation"] > 120).sum()), n_test),
        "saturation_gt_140": _bucket(int((t["saturation"] > 140).sum()), n_test),
        "brightness_lt_85": _bucket(int((t["brightness"] < 85).sum()), n_test),
        "contrast_lt_40": _bucket(int((t["contrast"] < 40).sum()), n_test),
        "dark_and_lowcontrast": _bucket(
            int(((t["brightness"] < 85) & (t["contrast"] < 40)).sum()),
            n_test),
        "lap_var_lt_100": _bucket(int((t["lap_var"] < 100).sum()), n_test),
        "lap_var_lt_250": _bucket(int((t["lap_var"] < 250).sum()), n_test),
        "lap_var_gt_2500": _bucket(int((t["lap_var"] > 2500).sum()), n_test),
        "lap_var_gt_4000": _bucket(int((t["lap_var"] > 4000).sum()), n_test),
        "blackcorners_gt_001":
            _bucket(int((t["corner_black_frac"] > 0.01).sum()), n_test),
        "blackcorners_gt_005":
            _bucket(int((t["corner_black_frac"] > 0.05).sum()), n_test),
        "near_gray_sat_lt_15":
            _bucket(int((t["saturation"] < 15).sum()), n_test),
    }
    # same thresholds on train for contrast
    tr = train_df
    buckets_train_ref = {
        "saturation_gt_100": int((tr["saturation"] > 100).sum()),
        "saturation_gt_120": int((tr["saturation"] > 120).sum()),
        "brightness_lt_85": int((tr["brightness"] < 85).sum()),
        "contrast_lt_40": int((tr["contrast"] < 40).sum()),
        "lap_var_lt_100": int((tr["lap_var"] < 100).sum()),
        "lap_var_lt_250": int((tr["lap_var"] < 250).sum()),
        "lap_var_gt_2500": int((tr["lap_var"] > 2500).sum()),
        "lap_var_gt_4000": int((tr["lap_var"] > 4000).sum()),
        "blackcorners_gt_001": int((tr["corner_black_frac"] > 0.01).sum()),
        "near_gray_sat_lt_15": int((tr["saturation"] < 15).sum()),
    }

    # ---- pass 3: seam detection on native 1024x1024 test images -------
    sq = test_df[(test_df["w"] == 1024) & (test_df["h"] == 1024)]
    seam_rows = []
    seam_jobs = [(str(img_path(r, "test")), r["image_id"])
                 for _, r in sq.iterrows()]
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for (path, iid), res in zip(
                seam_jobs, ex.map(lambda j: _seam_metrics(Path(j[0])),
                                  seam_jobs)):
            if res is not None:
                res["image_id"] = iid
                seam_rows.append(res)
    ratios = np.array([r["seam_ratio"] for r in seam_rows])
    seam_summary = {
        "n_square_1024": int(len(sq)),
        "n_seam_measured": int(len(seam_rows)),
        "seam_ratio": _q(ratios.tolist()),
        "seam_gt_2_0": _bucket(int((ratios > 2.0).sum()), len(sq)),
        "seam_gt_3_0": _bucket(int((ratios > 3.0).sum()), len(sq)),
        "seam_gt_5_0": _bucket(int((ratios > 5.0).sum()), len(sq)),
        "top10": sorted(seam_rows, key=lambda r: -r["seam_ratio"])[:10],
    }

    # hp_resid separation stats (sharp vs grainy)
    hp_train = [r["hp_resid"] for r in per_split["train"]]
    hp_test_vals = list(hp_by_iid.values())
    hp_summary = {
        "train": _q(hp_train),
        "test": _q(hp_test_vals),
        "test_top10": sorted(
            [{"image_id": k, "hp_resid": round(v, 3)}
             for k, v in hp_by_iid.items()],
            key=lambda r: -r["hp_resid"])[:10],
    }

    audit = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "n_train": int(len(train_df)), "n_test": int(n_test),
        "color_stats": color,
        "test_anomaly_buckets": buckets,
        "train_reference_counts": buckets_train_ref,
        "square_1024_seam": seam_summary,
        "hp_residual": hp_summary,
        "notes": {
            "color_stats_res": f"max_side<={MAX_SIDE}",
            "bucket_source": "image_stats.csv (native-res v0 EDA metrics)",
            "seam_source": "native 1024x1024 reload",
            "hp_resid_def": "std(gray - GaussianBlur(gray,3x3)) @<=512px",
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "test_domain_audit.json").write_text(
        json.dumps(audit, indent=2))
    print(f"[audit] json -> {OUT_DIR / 'test_domain_audit.json'}")

    # ---- contact sheet -------------------------------------------------
    def top_ids(col, ascending=False, n=6):
        s = test_df.sort_values(col, ascending=ascending)
        return s["image_id"].head(n).tolist()

    rows_spec = [
        ("1 HIGH-SAT", top_ids("saturation", ascending=False)),
        ("2 HIGH-NOISE", [k for k, _ in sorted(
            hp_by_iid.items(), key=lambda kv: -kv[1])[:6]]),
        ("3 BLUR", top_ids("lap_var", ascending=True)),
        ("4 DARK", top_ids("brightness", ascending=True)),
        ("5 SQ1024-SEAM", [r["image_id"] for r in
                           sorted(seam_rows,
                                  key=lambda r: -r["seam_ratio"])[:6]]),
    ]
    id2row = {r["image_id"]: r for _, r in test_df.iterrows()}
    seam_by_id = {r["image_id"]: r for r in seam_rows}

    from PIL import Image, ImageDraw
    TW, TH, LABEL_H = 280, 190, 30
    sheet = Image.new("RGB", (TW * 6, (TH + LABEL_H) * 5), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for ri, (rname, ids) in enumerate(rows_spec):
        draw.text((8, ri * (TH + LABEL_H) + 8), rname, fill=(255, 220, 80))
        for ci, iid in enumerate(ids):
            row = id2row.get(iid)
            if row is None:
                continue
            try:
                im = Image.open(img_path(row, "test")).convert("RGB")
            except Exception:
                continue
            im.thumbnail((TW, TH), Image.BILINEAR)
            x = ci * TW + (TW - im.width) // 2
            y = ri * (TH + LABEL_H) + LABEL_H + (TH - im.height) // 2
            sheet.paste(im, (x, y))
            if ri == 0:
                lab = f"sat={row['saturation']:.0f}"
            elif ri == 1:
                lab = f"hp={hp_by_iid.get(iid, 0):.1f}"
            elif ri == 2:
                lab = f"lap={row['lap_var']:.0f}"
            elif ri == 3:
                lab = f"bri={row['brightness']:.0f}"
            else:
                sm = seam_by_id.get(iid)
                lab = (f"seam={sm['seam_ratio']:.1f}"
                       if sm else "seam=?")
            draw.text((ci * TW + 6, ri * (TH + LABEL_H) + LABEL_H - 22),
                      lab, fill=(255, 255, 255))
    out_png = OUT_DIR / "test_domain_buckets.png"
    sheet.save(out_png)
    print(f"[audit] png  -> {out_png}")
    print(f"[audit] DONE in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
