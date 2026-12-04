"""Task-4 Forensic EDA (v0).

Audits the local Task-4 dataset and writes:
  ghani/task4/results/v0/eda_summary.json
  ghani/task4/results/v0/image_stats.csv
  ghani/task4/results/v0/preview_*.png  (contact sheets)

Checks: CSV schema, image stats train-vs-test (ext/mode/EXIF/resolution/
aspect), low-level quality (brightness/contrast/blur/saturation/black
corners -> rotation/padding suspects), dHash+pHash near-duplicate
clustering across the dihedral group (leak-free CV), and a full GT audit
per class 1-4 (decode, overlap, tiny fragments, Stuff connectivity,
co-occurrence, adjacency).

Run:  python eda_forensic_task4.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent                       # ghani/task4/src
for _p in [_SRC, _SRC / "common"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common.rle import decode_rle                     # noqa: E402
from common.submission import parse_segments_cell     # noqa: E402

OUT_DIR = _HERE.parents[1] / "results" / "v0"        # ghani/task4/results/v0
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {1: "Alfa", 2: "Beta", 3: "Gama", 4: "Delta"}
CLASS_COLORS = {1: (255, 60, 60), 2: (60, 220, 90),
                3: (70, 140, 255), 4: (255, 200, 40)}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


def find_dataset():
    env = os.environ.get("TASK4_DATA_DIR")
    cands = []
    if env:
        cands.append(Path(env))
    root = _HERE.parents[3]                  # datavidia repo root
    for pat in ["task-4-datavidia/dataset", "Task-4-Datavidia-11.0",
                "Task-4-Datavidia-11.0", "Task-4", "task-4", "data"]:
        cands.append(root / pat)
        cands.append(root / "ghani" / pat)
    for c in cands:
        if (c / "train" / "annotation.csv").exists() and \
                (c / "test" / "images").exists():
            return c
        if (c / "annotation.csv").exists() and (c / "test" / "images").exists():
            return c
    return None


# ---------------------------------------------------------------- hashes
def _gray_small(img: Image.Image, size) -> np.ndarray:
    return np.asarray(img.convert("L").resize(size, Image.BILINEAR),
                      dtype=np.float32)


def _bits_to_int(bits: np.ndarray) -> int:
    b = np.packbits(np.asarray(bits, dtype=np.uint8).ravel())
    return int.from_bytes(b.tobytes(), "big")


def dhash(img: Image.Image) -> int:
    g = _gray_small(img, (9, 8))
    return _bits_to_int((g[:, 1:] > g[:, :-1]).astype(np.int64).ravel())


def phash(img: Image.Image) -> int:
    g = _gray_small(img, (32, 32))
    low = cv2.dct(g)[:8, :8].ravel()
    return _bits_to_int((low > np.median(low)).astype(np.int64))


def dihedral_hashes(img: Image.Image):
    """8 hashes: 2 (flip) x 4 rotations."""
    base = img.convert("RGB")
    outs_d, outs_p = [], []
    for flip in (False, True):
        im = base.transpose(Image.FLIP_LEFT_RIGHT) if flip else base
        for k in range(4):
            r = im.rotate(90 * k, expand=True)
            outs_d.append(dhash(r))
            outs_p.append(phash(r))
    return outs_d, outs_p


_POP_LUT = np.array([bin(i).count("1") for i in range(256)],
                    dtype=np.uint8)


def min_hamming_sets(H1: np.ndarray, H2: np.ndarray) -> np.ndarray:
    """H1,H2: (n,8) uint64 hash sets -> (n1,n2) min hamming."""
    n1, n2 = H1.shape[0], H2.shape[0]
    best = np.full((n1, n2), 255, dtype=np.uint16)
    for i in range(8):
        for j in range(8):
            x = (H1[:, i].astype(np.uint64)[:, None]
                 ^ H2[:, j].astype(np.uint64)[None, :])
            m = _POP_LUT[x.view(np.uint8)
                         .reshape(n1, n2, 8)].sum(-1)
            np.minimum(best, m, out=best)
    return best


# ------------------------------------------------------------- image stats
def image_stats(path: Path, pil_img: Image.Image):
    w, h = pil_img.size
    st = {
        "file": path.name, "w": int(w), "h": int(h),
        "ext": path.suffix.lower(), "mode": pil_img.mode,
        "megapixels": round(w * h / 1e6, 3),
        "aspect": round(max(w, h) / min(w, h), 4),
        "orientation": int(pil_img.getexif().get(274, 1) or 1),
        "size_bytes": int(path.stat().st_size),
    }
    small = pil_img.convert("RGB")
    small.thumbnail((512, 512))
    arr = np.asarray(small)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    st["brightness"] = float(gray.mean())
    st["contrast"] = float(gray.std())
    st["lap_var"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    st["saturation"] = float(hsv[:, :, 1].mean())
    H, W = gray.shape
    k = max(8, int(0.08 * min(H, W)))
    corners = np.concatenate([
        gray[:k, :k].ravel(), gray[:k, -k:].ravel(),
        gray[-k:, :k].ravel(), gray[-k:, -k:].ravel()])
    st["corner_black_frac"] = float((corners < 16).mean())
    st["dark_frac"] = float((gray < 16).mean())
    st["bright_frac"] = float((gray > 240).mean())
    st["flag_dark"] = bool(st["brightness"] < 45)
    st["flag_bright"] = bool(st["brightness"] > 225)
    st["flag_blur"] = bool(st["lap_var"] < 60)
    st["flag_blackcorners"] = bool(st["corner_black_frac"] > 0.6)
    st["flag_exif"] = bool(st["orientation"] != 1)
    return st


# ------------------------------------------------------------------ main
def main():
    ds = find_dataset()
    if ds is None:
        print("DATASET NOT FOUND", flush=True)
        sys.exit(2)
    log(f"dataset: {ds}")
    summary = {"dataset_dir": str(ds),
               "generated_by": "ghani/task4/src/v0/eda_forensic_task4.py"}

    train_csv = ds / "train" / "annotation.csv"
    if not train_csv.exists():
        train_csv = ds / "annotation.csv"
    train_dir = ds / "train" / "images"
    if not train_dir.exists():
        train_dir = ds / "images"
    test_dir = ds / "test" / "images"
    sample_csv = ds / "sample_submission.csv"
    if not sample_csv.exists():
        sample_csv = ds / "test" / "sample_submission.csv"

    ann = pd.read_csv(train_csv)
    sub = pd.read_csv(sample_csv)
    summary["schema"] = {
        "annotation_csv": {"path": str(train_csv), "rows": int(len(ann)),
                           "columns": ann.columns.tolist(),
                           "dtypes": {c: str(t) for c, t in
                                      ann.dtypes.items()}},
        "sample_submission": {"path": str(sample_csv),
                              "rows": int(len(sub)),
                              "columns": sub.columns.tolist()},
    }
    log(f"annotation rows={len(ann)}  sample rows={len(sub)}")

    train_files = {p.stem: p for p in train_dir.iterdir()
                   if p.suffix.lower() in IMG_EXTS}
    test_files = {p.stem: p for p in test_dir.iterdir()
                  if p.suffix.lower() in IMG_EXTS}
    all_files = {**train_files, **test_files}
    summary["files"] = {
        "train_n": len(train_files), "test_n": len(test_files),
        "train_ext": dict(Counter(p.suffix.lower()
                                  for p in train_files.values())),
        "test_ext": dict(Counter(p.suffix.lower()
                                 for p in test_files.values())),
        "train_ids_in_ann": int(ann["image_id"].isin(train_files).sum()),
        "test_ids_in_sub": int(sub["image_id"].isin(test_files).sum()),
        "ann_ids_not_files": sorted(
            set(ann["image_id"]) - set(train_files))[:10],
        "sub_ids_not_files": sorted(
            set(sub["image_id"]) - set(test_files))[:10],
        "files_not_in_ann": sorted(set(train_files)
                                   - set(ann["image_id"]))[:10],
    }
    log(f"train files={len(train_files)} test files={len(test_files)}")

    def load_img(iid):
        return Image.open(all_files[iid])

    # ------------------------------------------------ image stats
    rows = []
    for split, files in (("train", train_files), ("test", test_files)):
        for k, (iid, p) in enumerate(sorted(files.items())):
            try:
                im = Image.open(p)
                im.load()
                rows.append({"split": split, "image_id": iid,
                             **image_stats(p, im)})
                im.close()
            except Exception as e:
                rows.append({"split": split, "image_id": iid,
                             "file": p.name, "error": str(e)})
            if (k + 1) % 100 == 0:
                log(f"image stats {split} {k+1}/{len(files)}")
    istats = pd.DataFrame(rows)
    istats.to_csv(OUT_DIR / "image_stats.csv", index=False)

    def agg(df, col):
        v = df[col].dropna()
        if not len(v):
            return None
        return {"mean": round(float(v.mean()), 3),
                "std": round(float(v.std()), 3),
                "min": round(float(v.min()), 3),
                "max": round(float(v.max()), 3)}

    summary["image_stats"] = {}
    for split in ("train", "test"):
        d = istats[istats.split == split]
        summary["image_stats"][split] = {
            "n": int(len(d)),
            "errors": int(d["error"].notna().sum()) if "error" in d else 0,
            "modes": dict(Counter(d["mode"].dropna())),
            "orientations": dict(Counter(d["orientation"].dropna())),
            "resolutions": dict(Counter(
                f"{w}x{h}" for w, h in zip(d["w"], d["h"]))),
            "megapixels": agg(d, "megapixels"),
            "aspect": agg(d, "aspect"),
            "brightness": agg(d, "brightness"),
            "contrast": agg(d, "contrast"),
            "lap_var": agg(d, "lap_var"),
            "saturation": agg(d, "saturation"),
            "corner_black_frac": agg(d, "corner_black_frac"),
            "flags": {k: int(d[k].sum()) for k in
                      ("flag_dark", "flag_bright", "flag_blur",
                       "flag_blackcorners", "flag_exif")
                      if k in d.columns},
        }
    log("image stats done")

    # ------------------------------------------------ hash near-dups
    log("computing dHash+pHash x8 orientations (703 imgs)...")
    ids_order, dh_sets, ph_sets = [], [], []
    for k, iid in enumerate(sorted(all_files)):
        im = load_img(iid)
        im.load()
        d8, p8 = dihedral_hashes(im)
        im.close()
        ids_order.append(iid)
        dh_sets.append(d8)
        ph_sets.append(p8)
        if (k + 1) % 100 == 0:
            log(f"hashes {k+1}/{len(all_files)}")
    DH = np.array(dh_sets, dtype=np.uint64)      # (N,8)
    PH = np.array(ph_sets, dtype=np.uint64)
    split_of = np.array(["train" if i.startswith("train_") else "test"
                         for i in ids_order])
    log("pairwise min-hamming (64 orientation pairs)...")
    DHm = min_hamming_sets(DH, DH)
    PHm = min_hamming_sets(PH, PH)
    np.fill_diagonal(DHm, 255)
    np.fill_diagonal(PHm, 255)

    def pairs(mask):
        ii, jj = np.where(np.triu(mask, 1))
        return [{"a": ids_order[i], "b": ids_order[j],
                 "dhash": int(DHm[i, j]), "phash": int(PHm[i, j]),
                 "splits": sorted({split_of[i], split_of[j]})}
                for i, j in zip(ii.tolist(), jj.tolist())]

    strong = (DHm <= 8) & (PHm <= 12)
    weak = ((DHm <= 14) | (PHm <= 18)) & ~strong
    strong_pairs = pairs(strong)
    weak_pairs = pairs(weak)
    leak = [p for p in strong_pairs
            if set(p["splits"]) == {"train", "test"}]
    summary["near_duplicates"] = {
        "threshold_strong": "dHash<=8 & pHash<=12",
        "threshold_weak": "dHash<=14 | pHash<=18",
        "n_strong": len(strong_pairs),
        "n_weak": len(weak_pairs),
        "n_strong_train_train": sum(1 for p in strong_pairs
                                    if p["splits"] == ["train"]),
        "n_strong_train_test": sum(1 for p in strong_pairs
                                   if set(p["splits"])
                                   == {"train", "test"}),
        "strong_pairs": strong_pairs[:200],
        "weak_train_test_pairs": [p for p in weak_pairs
                                  if set(p["splits"])
                                  == {"train", "test"}][:200],
        "train_test_strong_leaks": leak[:100],
        "hamming_min": {"dhash": int(DHm.min()),
                        "phash": int(PHm.min())},
    }
    log(f"near-dup strong={len(strong_pairs)} weak={len(weak_pairs)} "
        f"train-test-leaks={len(leak)}")

    # ------------------------------------------------ GT audit (streaming)
    log("GT audit: decoding annotations...")
    ann_map = dict(zip(ann["image_id"], ann["segments"]))
    gt_errors = []
    per_class_acc = {c: {"n_images": 0, "n_inst": 0, "per_img": [],
                         "area_fracs": [], "areas_px": [],
                         "bw": [], "bh": [], "aspects": [],
                         "cents": [], "tiny": 0} for c in (1, 2, 3, 4)}
    co = np.zeros((4, 4), int)
    adj = np.zeros((4, 4), int)
    kern = np.ones((3, 3), np.uint8)
    n_empty_gt = 0
    n_classes_per_img = Counter()
    stuff_multi_seg_imgs = 0
    stuff_disconnected_imgs = 0
    seg_index = {}                     # (iid, seg_j) -> cid for crops

    for k, (iid, p) in enumerate(sorted(train_files.items())):
        segs = parse_segments_cell(ann_map.get(iid))
        if not segs:
            n_empty_gt += 1
        im = Image.open(p)
        im.load()
        W, H = im.size
        img_area = W * H
        classes = set()
        cats = []
        overlap_acc = np.zeros((H, W), dtype=np.uint8)
        class_masks = {c: np.zeros((H, W), bool) for c in (1, 2, 3, 4)}
        for j, s in enumerate(segs):
            try:
                cid = int(s["category_id"])
                seg = s["segmentation"]
                counts = seg["counts"]
                sz = seg["size"]
            except Exception as e:
                gt_errors.append(f"{iid} seg{j}: parse {e}")
                continue
            if cid not in (1, 2, 3, 4):
                gt_errors.append(f"{iid} seg{j}: bad cat {cid}")
                continue
            if list(sz) != [H, W]:
                gt_errors.append(
                    f"{iid} seg{j}: size {sz} != image {(H, W)}")
            try:
                m = decode_rle({"size": [H, W], "counts": counts})
            except Exception as e:
                gt_errors.append(f"{iid} seg{j}: decode {e}")
                continue
            area = int(m.sum())
            if area == 0:
                gt_errors.append(f"{iid} seg{j}: empty mask")
                continue
            ov = int((overlap_acc & m).sum())
            if ov:
                gt_errors.append(
                    f"{iid} seg{j}: overlaps {ov}px with earlier seg")
            overlap_acc |= m.astype(np.uint8)
            class_masks[cid] |= m
            classes.add(cid)
            cats.append(cid)
            seg_index[(iid, j)] = cid
            pc = per_class_acc[cid]
            pc["n_inst"] += 1
            pc["area_fracs"].append(area / img_area)
            pc["areas_px"].append(area)
            if area < 32:
                pc["tiny"] += 1
            ys, xs = np.where(m)
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            pc["bw"].append(x1 - x0)
            pc["bh"].append(y1 - y0)
            pc["aspects"].append((y1 - y0) / max(1, x1 - x0))
            pc["cents"].append([float(xs.mean() / W),
                                float(ys.mean() / H)])
        im.close()

        present = sorted(classes)
        n_classes_per_img[len(present)] += 1
        for a in present:
            for b in present:
                co[a - 1, b - 1] += 1
        for a in present:
            dil = cv2.dilate(class_masks[a].astype(np.uint8),
                             kern) > 0
            for b in present:
                if a != b and bool((dil & class_masks[b]).any()):
                    adj[a - 1, b - 1] += 1
        for c in present:
            per_class_acc[c]["n_images"] += 1
            per_class_acc[c]["per_img"].append(cats.count(c))
        if cats.count(1) > 1:
            stuff_multi_seg_imgs += 1
        if 1 in classes:
            ncomp, _ = cv2.connectedComponents(
                class_masks[1].astype(np.uint8), connectivity=8)
            if ncomp - 1 > 1:
                stuff_disconnected_imgs += 1
        if (k + 1) % 50 == 0:
            log(f"GT audit {k+1}/{len(train_files)}")

    per_class = {}
    for c in (1, 2, 3, 4):
        pc = per_class_acc[c]
        arr = lambda v: (round(float(np.mean(v)), 4) if v else None)
        per_class[str(c)] = {
            "name": CLASS_NAMES[c],
            "n_images": int(pc["n_images"]),
            "n_instances": int(pc["n_inst"]),
            "inst_per_image_mean": arr(pc["per_img"]),
            "inst_per_image_max": int(max(pc["per_img"]))
            if pc["per_img"] else 0,
            "area_frac_mean": arr(pc["area_fracs"]),
            "area_frac_min": (round(min(pc["area_fracs"]), 5)
                              if pc["area_fracs"] else None),
            "area_frac_max": (round(max(pc["area_fracs"]), 5)
                              if pc["area_fracs"] else None),
            "area_px_mean": arr(pc["areas_px"]),
            "bbox_w_mean": arr(pc["bw"]), "bbox_h_mean": arr(pc["bh"]),
            "bbox_aspect_mean": arr(pc["aspects"]),
            "centroid_mean_xy": ([round(float(np.mean(
                [q[0] for q in pc["cents"]])), 4),
                round(float(np.mean([q[1] for q in pc["cents"]])), 4)]
                if pc["cents"] else None),
            "tiny_fragments_lt32px": int(pc["tiny"]),
        }
    per_class["1"]["stuff_multi_seg_images"] = int(stuff_multi_seg_imgs)
    per_class["1"]["stuff_disconnected_images"] = int(
        stuff_disconnected_imgs)

    summary["gt_audit"] = {
        "n_train_images": len(train_files),
        "empty_gt_images": int(n_empty_gt),
        "n_gt_errors": len(gt_errors),
        "gt_errors": gt_errors[:200],
        "per_class": per_class,
        "classes_per_image": {str(k): int(v)
                              for k, v in sorted(n_classes_per_img.items())},
        "cooccurrence": {"classes": [1, 2, 3, 4],
                         "matrix_images": co.tolist()},
        "adjacency_touch_counts": {"classes": [1, 2, 3, 4],
                                   "matrix_images": adj.tolist()},
    }
    log(f"GT audit done: errors={len(gt_errors)} "
        f"empty={n_empty_gt} stuff_multi={stuff_multi_seg_imgs} "
        f"stuff_disc={stuff_disconnected_imgs}")

    # ------------------------------------------------ contact sheets
    log("building contact sheets...")
    rng = np.random.RandomState(42)

    def overlay(im, iid):
        arr = np.asarray(im.convert("RGB")).copy()
        segs = parse_segments_cell(ann_map.get(iid))
        for s in segs:
            try:
                cid = int(s["category_id"])
                m = decode_rle({"size": s["segmentation"]["size"],
                                "counts": s["segmentation"]["counts"]})
            except Exception:
                continue
            if m.shape != arr.shape[:2]:
                continue
            col = np.array(CLASS_COLORS[cid], np.float32)
            arr[m] = (arr[m] * 0.58 + col * 0.42).astype(np.uint8)
        return Image.fromarray(arr)

    def sheet(items, path, cols=4, thumb=256):
        rows_n = int(np.ceil(len(items) / cols))
        canvas = Image.new("RGB", (cols * thumb, rows_n * (thumb + 18)),
                           (24, 24, 28))
        dr = ImageDraw.Draw(canvas)
        for k, (im, lab) in enumerate(items):
            r, c = divmod(k, cols)
            t = im.copy()
            t.thumbnail((thumb, thumb))
            x = c * thumb + (thumb - t.width) // 2
            y = r * (thumb + 18) + (thumb - t.height) // 2
            canvas.paste(t, (x, y))
            dr.text((c * thumb + 4, r * (thumb + 18) + thumb + 2),
                    str(lab)[:44], fill=(225, 225, 225))
        canvas.save(path)
        log(f"saved {path.name}")

    train_ids = sorted(train_files)
    for si, part in enumerate([train_ids[:len(train_ids) // 2],
                               train_ids[len(train_ids) // 2:]]):
        sel = rng.choice(part, size=min(16, len(part)), replace=False)
        items = []
        for iid in sel:
            im = load_img(iid); im.load()
            segs = parse_segments_cell(ann_map.get(iid))
            cls = sorted({int(s["category_id"]) for s in segs
                          if isinstance(s, dict)
                          and "category_id" in s})
            lab = f"{iid[6:14]} n={len(segs)} " + \
                ",".join(CLASS_NAMES.get(c, "?")[0] for c in cls)
            items.append((overlay(im, iid), lab))
            im.close()
        sheet(items, OUT_DIR / f"preview_train_overlays_{si+1}.png")

    test_ids = sorted(test_files)
    sel = rng.choice(test_ids, size=min(16, len(test_ids)), replace=False)
    items = []
    for iid in sel:
        im = load_img(iid); im.load()
        items.append((im.copy(), iid[5:13]))
        im.close()
    sheet(items, OUT_DIR / "preview_test_samples.png")

    anom = istats[(istats.flag_dark | istats.flag_bright |
                   istats.flag_blur | istats.flag_blackcorners)]
    picks = []
    for split in ("train", "test"):
        d = anom[anom.split == split].sort_values("lap_var")
        for _, r in d.head(6).iterrows():
            iid = r["image_id"]
            im = load_img(iid); im.load()
            picks.append((im.copy(),
                          f"{split}:{iid[5:11]} br={r['brightness']:.0f} "
                          f"lap={r['lap_var']:.0f} "
                          f"bc={r['corner_black_frac']:.2f}"))
            im.close()
    sheet(picks, OUT_DIR / "preview_anomalies_train_vs_test.png",
          cols=4, thumb=224)

    # per-class crops: re-decode chosen instances on demand
    crops = []
    for c in (1, 2, 3, 4):
        cand = []
        for iid in train_ids:
            for j, s in enumerate(parse_segments_cell(ann_map.get(iid))):
                if seg_index.get((iid, j)) == c:
                    try:
                        m = decode_rle(
                            {"size": s["segmentation"]["size"],
                             "counts": s["segmentation"]["counts"]})
                        if m.sum() >= 200:
                            cand.append((iid, j, m))
                    except Exception:
                        pass
        rng.shuffle(cand)
        for iid, j, m in cand[:5]:
            ys, xs = np.where(m)
            pad = 12
            y0 = max(0, ys.min() - pad); y1 = min(m.shape[0], ys.max() + pad)
            x0 = max(0, xs.min() - pad); x1 = min(m.shape[1], xs.max() + pad)
            im = load_img(iid); im.load()
            crops.append((im.convert("RGB").crop((x0, y0, x1, y1)),
                          f"{CLASS_NAMES[c]} {iid[6:12]}"))
            im.close()
    sheet(crops, OUT_DIR / "preview_class_crops.png", cols=5, thumb=192)

    summary["outputs"] = {
        "eda_summary": str(OUT_DIR / "eda_summary.json"),
        "image_stats_csv": str(OUT_DIR / "image_stats.csv"),
        "contact_sheets": sorted(p.name for p in
                                 OUT_DIR.glob("preview_*.png")),
    }
    with open(OUT_DIR / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    log(f"DONE -> {OUT_DIR / 'eda_summary.json'}")


if __name__ == "__main__":
    main()
