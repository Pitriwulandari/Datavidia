"""Task-4 5-fold CV splits — StratifiedGroupKFold with leak-free grouping.

Group key: the exact-duplicate train pair found by v0 forensic EDA
(dHash=0 & pHash=0) MUST land in the same fold. The pair id is hard-coded
as a safety constant AND read from eda_summary.json when available, so this
module works standalone on Kaggle (no EDA artifact required).

Stratification combines:
  - classes_present bitmask (which of classes 1..4 appear in the image)
  - density_tier: ultra-dense (>=200 segments) vs normal, so the five
    200-408-segment images spread ~1 per fold.

Deterministic given (n_folds, seed). Cached to JSON so Kaggle runs are
reproducible without recomputation.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

# exact-duplicate pair (v0 EDA, dHash=0 & pHash=0) — hard-coded safety net
DUPLICATE_PAIR = (
    "train_6f257d1254bcedbe8be48ed35395275e4f03576517a14ec52da2b18af1764043",
    "train_9db8837b531d2e25271e42a46b11b92d15b78734d60beeb37c615105ea111df5",
)
DUPLICATE_GROUP = "dup_exact_pair"
ULTRA_DENSE_MIN_SEGS = 200


def find_data_dir():
    """Locate the Task-4 dataset root (contains train/annotation.csv or
    annotation.csv + test/images)."""
    env = os.environ.get("TASK4_DATA_DIR")
    cands = []
    if env:
        cands.append(Path(env))
    # local repo layout: ghani/task4/src/common/splits.py -> repo root is
    # parents[4] (common -> src -> task4 -> ghani -> root); also try upward.
    here = Path(__file__).resolve()
    for _p in here.parents:
        for pat in ["task-4-datavidia/dataset", "Task-4-Datavidia-11.0",
                    "Task-4-Datavidia-11.0", "Task-4", "task-4", "data"]:
            cands.append(_p / pat)
        cands.append(_p / "ghani" / "task-4-datavidia" / "dataset")
    # Kaggle input search — symlink-safe os.walk (pathlib rglob does NOT
    # follow symlinks; Kaggle mounts datasets via symlinks under
    # /kaggle/input/competitions/...).
    base = Path("/kaggle/input")
    if base.exists():
        seen = set()
        for root, _, files in os.walk(base, followlinks=True):
            rp = os.path.realpath(root)
            if rp in seen:
                continue
            seen.add(rp)
            if "annotation.csv" in files:
                p = Path(root) / "annotation.csv"
                cands.append(p.parent.parent if p.parent.name == "train"
                             else p.parent)
    for c in cands:
        if c is None:
            continue
        if (c / "train" / "annotation.csv").exists() and \
                (c / "test" / "images").exists():
            return c
        if (c / "annotation.csv").exists() and (c / "test" / "images").exists():
            return c
        if (c / "train" / "images").exists() and \
                (c / "test" / "images").exists():
            return c
    return None


def _annotation_path(data_dir: Path) -> Path:
    p = data_dir / "train" / "annotation.csv"
    if p.exists():
        return p
    p = data_dir / "annotation.csv"
    if p.exists():
        return p
    raise FileNotFoundError(f"annotation.csv not found under {data_dir}")


def _segments_per_image(ann: pd.DataFrame):
    """Parse segments JSON just enough to get per-image segment count and
    class bitmask — uses json.loads (cells are small)."""
    import json as _json
    counts = {}
    masks = {}
    cats_cache = {}
    for iid, cell in zip(ann["image_id"], ann["segments"]):
        if not isinstance(cell, str) or not cell.strip():
            segs = []
        else:
            try:
                segs = _json.loads(cell)
            except Exception:
                segs = []
        n = len(segs)
        counts[iid] = n
        bm = 0
        for s in segs:
            try:
                cid = int(s["category_id"])
                bm |= 1 << (cid - 1)
            except Exception:
                pass
        masks[iid] = bm
    return counts, masks


def _load_duplicate_group_from_eda():
    """Best-effort: read exact-duplicate pairs from eda_summary.json."""
    try:
        here = Path(__file__).resolve()
        for _p in here.parents:
            f = _p / "ghani" / "task4" / "results" / "v0" / "eda_summary.json"
            if f.exists():
                s = json.loads(f.read_text())
                pairs = s.get("near_duplicates", {}).get("strong_pairs", [])
                groups = []
                for pr in pairs:
                    groups.append((pr["a"], pr["b"]))
                return groups
    except Exception:
        pass
    return [DUPLICATE_PAIR]


def load_or_create_splits(data_dir=None, cache_path=None,
                          n_folds=5, seed=42):
    """Return dict {image_id: fold_idx} covering all train image_ids.

    cache_path default: ghani/task4/cache/split_v1_seed{seed}.json
    (resolved relative to repo root when a relative path is passed).
    """
    if data_dir is None:
        data_dir = find_data_dir()
    if data_dir is None:
        raise FileNotFoundError("Task-4 dataset not found "
                                "(set TASK4_DATA_DIR)")
    data_dir = Path(data_dir)

    ann = pd.read_csv(_annotation_path(data_dir))
    ids = sorted(ann["image_id"].tolist())

    if cache_path is None:
        here = Path(__file__).resolve()
        root = here.parents[4] if len(here.parents) > 4 else here.parents[-1]
        cache_path = root / "ghani" / "task4" / "cache" / \
            f"split_v1_seed{seed}.json"
    cache_path = Path(cache_path)
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        folds = cached.get("folds", {})
        if set(folds) == set(ids) and cached.get("n_folds") == n_folds \
                and cached.get("seed") == seed:
            return {k: int(v) for k, v in folds.items()}

    counts, masks = _segments_per_image(ann)

    # ---- groups: duplicate pairs locked together ----------------------
    dup_pairs = _load_duplicate_group_from_eda()
    partner = {}
    for a, b in dup_pairs:
        if a in counts and b in counts:
            partner[a] = b
            partner[b] = a
    group_of = {}
    gid = 0
    for iid in ids:
        if iid in group_of:
            continue
        if iid in partner:
            group_of[iid] = f"grp_{gid}"
            group_of[partner[iid]] = f"grp_{gid}"
            gid += 1
        else:
            group_of[iid] = iid            # singleton group = itself

    # ---- stratification key: (class bitmask, density tier) ------------
    def strat_key(iid):
        bm = masks.get(iid, 0)
        tier = 1 if counts.get(iid, 0) >= ULTRA_DENSE_MIN_SEGS else 0
        return (bm, tier)

    # ---- deterministic greedy assignment ------------------------------
    # Sort groups by (strat_key, size desc, hash) then round-robin into the
    # fold with the smallest current count *within the same strat bucket
    # preference order* — deterministic and keeps dense/strata balanced.
    rng = np.random.RandomState(seed)
    groups = {}
    for iid in ids:
        groups.setdefault(group_of[iid], []).append(iid)

    # order groups deterministically
    gitems = []
    for g, members in groups.items():
        key = strat_key(members[0])
        gitems.append((key, -len(members), g, members))
    # stable deterministic shuffle within equal keys using seed
    gitems.sort(key=lambda t: (t[0], t[1], t[2]))

    fold_count = np.zeros(n_folds, dtype=np.int64)
    # per-(bitmask,tier) fold counts to spread strata evenly
    strat_fold = {}
    folds = {}
    for key, _neg, g, members in gitems:
        # candidate folds sorted by (strat_fold count for this key, total)
        sk = strat_fold.setdefault(key, np.zeros(n_folds, dtype=np.int64))
        order = sorted(range(n_folds),
                       key=lambda f: (sk[f], fold_count[f], f))
        # pick best fold; tiny deterministic jitter via rng for ties only
        best = order[0]
        for m in members:
            folds[m] = int(best)
        sk[best] += len(members)
        fold_count[best] += len(members)

    # ---- stats ---------------------------------------------------------
    fold_stats = {}
    for f in range(n_folds):
        fids = [i for i in ids if folds[i] == f]
        fold_stats[str(f)] = {
            "n_images": len(fids),
            "n_segments_total": int(sum(counts[i] for i in fids)),
            "ultra_dense": int(sum(1 for i in fids
                                   if counts[i] >= ULTRA_DENSE_MIN_SEGS)),
            "has_dup_pair": any(
                partner.get(i) in fids for i in fids if i in partner),
        }

    payload = {
        "seed": seed,
        "n_folds": n_folds,
        "folds": {k: int(v) for k, v in folds.items()},
        "duplicate_pairs_locked": [list(p) for p in dup_pairs
                                   if p[0] in counts and p[1] in counts],
        "stats": fold_stats,
        "ultra_dense_min_segs": ULTRA_DENSE_MIN_SEGS,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, indent=2))
    return payload["folds"]


def fold_image_ids(folds, fold_idx):
    return sorted(i for i, f in folds.items() if f == fold_idx)


def train_val_ids(folds, fold_idx):
    tr = [i for i in sorted(folds) if folds[i] != fold_idx]
    va = fold_image_ids(folds, fold_idx)
    return tr, va
