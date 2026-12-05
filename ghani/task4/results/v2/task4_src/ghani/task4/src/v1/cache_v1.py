"""Task-4 v1 dataset cache builder.

Pre-decodes ALL train images + RLE annotations ONCE into compact
aspect-preserving .npz files:

  <out_dir>/<image_id>.npz
    img       uint8 (Hc, Wc, 3)   RGB, longest side <= max_side (never upscale)
    pan       int32  (Hc, Wc)     0=bg, else 1-based index into seg_ids/seg_cats
    seg_ids   int32  (N,)         original annotation segment index j
    seg_cats  int32  (N,)         competition category_id in {1,2,3,4}
    seg_areas int64  (N,)         pixel area at CACHED resolution
    orig_hw   int32  (2,)         [H_orig, W_orig]

CRITICAL EXIF RULE: Image.open + convert("RGB") ONLY — never
ImageOps.exif_transpose — so cached pixels match GT RLE `size` exactly.

Overlap is verified during caching (panoptic map must be a partition).

Run:  python cache_v1.py [--data-dir DIR] [--out-dir DIR]
      [--max-side 1280] [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent
for _p in [_SRC, _SRC / "common"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common.rle import decode_rle                     # noqa: E402
from common.splits import find_data_dir, _annotation_path  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


def _parse_segments(cell):
    import json as _json
    if not isinstance(cell, str) or not cell.strip():
        return []
    try:
        return _json.loads(cell)
    except Exception:
        return []


def cache_one(iid, img_path, segs, out_dir: Path, max_side: int):
    """Decode + downscale one image; returns manifest dict or raises."""
    im = Image.open(img_path)
    im.load()
    img = np.asarray(im.convert("RGB"))          # raw stored pixels, NO exif
    H0, W0 = img.shape[:2]
    scale = min(1.0, max_side / max(H0, W0))
    Hc, Wc = max(1, int(round(H0 * scale))), max(1, int(round(W0 * scale)))
    if (Hc, Wc) != (H0, W0):
        img_c = cv2.resize(img, (Wc, Hc), interpolation=cv2.INTER_LINEAR)
    else:
        img_c = img

    # build panoptic map at cached resolution
    pan = np.zeros((Hc, Wc), dtype=np.int32)
    seg_ids, seg_cats, seg_areas = [], [], []
    n_overlap_px = 0
    for j, s in enumerate(segs):
        try:
            cid = int(s["category_id"])
            seg = s["segmentation"]
            m = decode_rle({"size": seg["size"],
                            "counts": seg["counts"]})
        except Exception as e:
            raise ValueError(f"{iid} seg{j}: decode failed {e}")
        if m.shape != (H0, W0):
            raise ValueError(f"{iid} seg{j}: mask {m.shape} != {(H0, W0)}")
        if (Hc, Wc) != (H0, W0):
            m = cv2.resize(m.astype(np.uint8), (Wc, Hc),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
        area = int(m.sum())
        if area == 0:
            continue
        idx = len(seg_ids) + 1                     # 1-based pan value
        ov = int((pan[m] > 0).sum())
        n_overlap_px += ov
        pan[m] = idx
        seg_ids.append(j)
        seg_cats.append(cid)
        seg_areas.append(area)
    if n_overlap_px:
        raise ValueError(f"{iid}: {n_overlap_px} overlapping GT pixels")

    out_path = out_dir / f"{iid}.npz"
    np.savez_compressed(
        out_path, img=img_c, pan=pan,
        seg_ids=np.asarray(seg_ids, dtype=np.int32),
        seg_cats=np.asarray(seg_cats, dtype=np.int32),
        seg_areas=np.asarray(seg_areas, dtype=np.int64),
        orig_hw=np.asarray([H0, W0], dtype=np.int32))
    im.close()
    return {"image_id": iid, "H0": H0, "W0": W0, "Hc": Hc, "Wc": Wc,
            "n_seg": len(seg_ids), "scale": round(scale, 5),
            "npz": str(out_path)}


def build_cache(data_dir=None, out_dir=None, max_side=1280, workers=8,
                only_ids=None):
    data_dir = Path(data_dir) if data_dir else find_data_dir()
    if data_dir is None:
        raise FileNotFoundError("dataset not found (TASK4_DATA_DIR)")
    if out_dir is None:
        here = Path(__file__).resolve()
        root = here.parents[4]
        out_dir = root / "ghani" / "task4" / "cache" / f"v1_{max_side}"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ann = pd.read_csv(_annotation_path(data_dir))
    train_dir = data_dir / "train" / "images"
    if not train_dir.exists():
        train_dir = data_dir / "images"
    files = {p.stem: p for p in train_dir.iterdir()
             if p.suffix.lower() in IMG_EXTS}

    tasks = []
    for _, row in ann.iterrows():
        iid = row["image_id"]
        if only_ids is not None and iid not in only_ids:
            continue
        p = files.get(iid)
        if p is None:
            log(f"WARN missing file for {iid}")
            continue
        tasks.append((iid, p, _parse_segments(row["segments"])))
    log(f"cache build: {len(tasks)} images -> {out_dir} "
        f"(max_side={max_side}, workers={workers})")

    manifest = []
    errors = []
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(cache_one, iid, p, segs, out_dir, max_side): iid
                for iid, p, segs in tasks}
        for fut in as_completed(futs):
            iid = futs[fut]
            try:
                manifest.append(fut.result())
            except Exception as e:
                errors.append({"image_id": iid, "error": str(e)})
                log(f"ERROR {iid}: {e}")
            done += 1
            if done % 25 == 0 or done == len(tasks):
                log(f"cached {done}/{len(tasks)}")

    manifest.sort(key=lambda d: d["image_id"])
    meta = {
        "data_dir": str(data_dir), "out_dir": str(out_dir),
        "max_side": max_side, "n_cached": len(manifest),
        "n_errors": len(errors), "errors": errors,
        "elapsed_s": round(time.time() - T0, 1),
        "images": manifest,
    }
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2))
    log(f"DONE cached={len(manifest)} errors={len(errors)} "
        f"-> {out_dir / 'manifest.json'}")
    return meta


def load_cached(iid, cache_dir):
    """Load one cached item -> dict of arrays."""
    with np.load(Path(cache_dir) / f"{iid}.npz") as z:
        return {k: z[k] for k in z.files}


def list_cached_ids(cache_dir):
    return sorted(p.stem for p in Path(cache_dir).glob("*.npz"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only-ids", nargs="*", default=None)
    a = ap.parse_args()
    build_cache(a.data_dir, a.out_dir, a.max_side, a.workers, a.only_ids)
