"""Task-4 submission validator + writer.

Rules (docs/TASK-4.md):
  - exactly 401 rows, columns ["image_id", "segments"], image_id order
    identical to sample_submission.csv
  - segments: JSON string of
    [{"category_id": int, "segmentation": {"size": [H,W], "counts": [...]}}]
    or "[]"
  - per image: category_id in {1,2,3,4}; size == image (H,W); counts sum
    == H*W; mask non-empty; <=1 Stuff (category_id==1); ZERO overlap.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .rle import decode_rle
from .pq_metric import VALID_CATEGORIES, STUFF_CATEGORIES


def _norm_rows(rows):
    """Accept DataFrame or list of dicts -> DataFrame[image_id, segments]."""
    if isinstance(rows, pd.DataFrame):
        df = rows.copy()
    else:
        df = pd.DataFrame(rows)
    if list(df.columns) != ["image_id", "segments"]:
        # tolerate extra/missing ordering by selecting known cols
        df = df[["image_id", "segments"]]
    return df


def parse_segments_cell(cell):
    """Parse a `segments` CSV cell -> list of segment dicts."""
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return []
    if isinstance(cell, list):
        return cell
    s = str(cell).strip()
    if s in ("", "[]", "null", "None"):
        return []
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        # annotation.csv style: JSON array embedded with doubled quotes is
        # already handled by pandas; fallback: try ast.literal_eval
        import ast
        obj = ast.literal_eval(s)
    if obj is None:
        return []
    if not isinstance(obj, list):
        raise ValueError(f"segments cell is not a list: {type(obj)}")
    return obj


def validate_rows(df, sample_sub_path, image_sizes_by_id):
    """Validate a submission DataFrame. Returns (df, stats dict).

    Raises ValueError/AssertionError on the first violation class with a
    descriptive message (all violations collected per check type).
    """
    sample = pd.read_csv(sample_sub_path)
    sample_ids = sample["image_id"].tolist()

    df = _norm_rows(df)
    assert len(df) == len(sample_ids), \
        f"row count {len(df)} != {len(sample_ids)}"
    assert list(df.columns) == ["image_id", "segments"], \
        f"columns {list(df.columns)}"
    assert df["image_id"].tolist() == sample_ids, \
        "image_id order/content mismatch vs sample_submission.csv"

    stats = {"per_class": {c: 0 for c in VALID_CATEGORIES},
             "empty_images": 0, "total_segments": 0,
             "area_pct_sum": 0.0, "n_area": 0}
    errors = []

    for i, row in df.iterrows():
        iid = row["image_id"]
        segs = parse_segments_cell(row["segments"])
        stats["total_segments"] += len(segs)
        if not segs:
            stats["empty_images"] += 1
            continue
        H, W = image_sizes_by_id[iid]
        overlap = np.zeros((H, W), dtype=np.uint8)
        n_stuff = 0
        img_area = 0
        for j, s in enumerate(segs):
            try:
                cid = int(s["category_id"])
                seg = s["segmentation"]
                size = seg["size"]
                counts = seg["counts"]
            except Exception as e:
                errors.append(f"{iid} seg{j}: bad keys {e}")
                continue
            if cid not in VALID_CATEGORIES:
                errors.append(f"{iid} seg{j}: bad category_id {cid}")
                continue
            if list(size) != [H, W]:
                errors.append(
                    f"{iid} seg{j}: size {size} != image {(H, W)}")
                continue
            counts_i = [int(c) for c in counts]
            if sum(counts_i) != H * W:
                errors.append(
                    f"{iid} seg{j}: counts sum {sum(counts_i)} != {H*W}")
                continue
            fg = sum(counts_i[1::2])
            if fg <= 0:
                errors.append(f"{iid} seg{j}: empty mask")
                continue
            m = decode_rle({"size": [H, W], "counts": counts_i})
            if bool((overlap & m).any()):
                errors.append(f"{iid} seg{j}: overlaps another segment")
                continue
            overlap |= m.astype(np.uint8)
            img_area += fg
            if cid in STUFF_CATEGORIES:
                n_stuff += 1
            stats["per_class"][cid] += 1
        if n_stuff > 1:
            errors.append(f"{iid}: {n_stuff} Stuff (cat=1) segments")
        if img_area:
            stats["area_pct_sum"] += 100.0 * img_area / (H * W)
            stats["n_area"] += 1

    if errors:
        raise ValueError(
            f"submission invalid ({len(errors)} violations); "
            f"first 10: {errors[:10]}")
    stats["mean_area_pct"] = (stats["area_pct_sum"] / stats["n_area"]
                              if stats["n_area"] else 0.0)
    return df, stats


def save_and_validate_submission(rows, sample_sub_path, image_sizes_by_id,
                                 out_csv):
    """Validate then write submission CSV. Returns (df, stats, sha256)."""
    df, stats = validate_rows(rows, sample_sub_path, image_sizes_by_id)
    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    stats["sha256"] = sha
    stats["out_csv"] = str(out)
    print("[submission] rows=%d empty=%d segs=%d mean_area=%.2f%% "
          "per_class=%s" % (
              len(df), stats["empty_images"], stats["total_segments"],
              stats["mean_area_pct"],
              {k: v for k, v in stats["per_class"].items() if v}))
    print("[submission] sha256=%s -> %s" % (sha[:16], out))
    return df, stats
