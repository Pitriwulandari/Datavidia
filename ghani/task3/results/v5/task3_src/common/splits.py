"""Deterministic train/val split for Task-3 (SEED = 42).

Split rules (per planner blueprint):
  - All 150 test-TR task_ids (present in both train.csv and test.csv) -> train_full (13 rows).
  - Of the remaining 30,450 train machines (shuffled with SEED=42):
      * 850 -> val_T : 0 rows in train_full; 6 deterministic support rows (from idx 0..7)
        and 5 query rows (idx 8..12) per machine.
      * 150 -> val_TR: rows idx 0..9 go to train_full; rows idx 10..12 are held out
        (10 context rows -> predict 3 queries).
      * 29,450 -> train_full (all 13 rows).

The split is cached to ghani/task3/cache/split_v1_seed42.json (indices only,
no duplicated CSV text).
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import pandas as pd

SEED = 42
N_VAL_T = 850
N_VAL_TR = 150

_CACHE_PATH = Path(__file__).resolve().parents[2] / "cache" / "split_v1_seed42.json"


def find_data_dir() -> Path:
    """Locate the Task-3-Datavidia-11.0 directory."""
    env = os.environ.get("TASK3_DATA_DIR")
    if env and (Path(env) / "train.csv").exists():
        return Path(env)
    here = Path(__file__).resolve()
    for base in [Path.cwd(), *here.parents]:
        cand = base / "Task-3-Datavidia-11.0"
        if (cand / "train.csv").exists() and (cand / "test.csv").exists():
            return cand
    # Kaggle fallback: recursive search (/kaggle/input/<comp>/ or /kaggle/input/competitions/<comp>/)
    if Path("/kaggle/input").exists():
        for tr_csv in sorted(Path("/kaggle/input").rglob("train.csv")):
            if (tr_csv.parent / "test.csv").exists():
                return tr_csv.parent
    raise FileNotFoundError("Could not locate Task-3-Datavidia-11.0 data directory")


def _machine_ids(train_df: pd.DataFrame) -> list[str]:
    # preserve first-appearance order of task_id
    return list(dict.fromkeys(train_df["task_id"].tolist()))


def build_split(data_dir: Path | str | None = None) -> dict:
    data_dir = Path(data_dir) if data_dir else find_data_dir()
    train_df = pd.read_csv(data_dir / "train.csv", keep_default_na=False)
    test_df = pd.read_csv(data_dir / "test.csv", keep_default_na=False)

    all_tr = _machine_ids(train_df)
    test_tids = set(test_df["task_id"].unique())
    test_tr_tids = sorted(t for t in all_tr if t in test_tids)
    remaining = [t for t in all_tr if t not in set(test_tr_tids)]
    assert len(test_tr_tids) == 150, f"expected 150 test-TR machines, got {len(test_tr_tids)}"
    assert len(remaining) == 30450, f"expected 30450 remaining machines, got {len(remaining)}"

    rng = random.Random(SEED)
    rng.shuffle(remaining)
    val_T = sorted(remaining[:N_VAL_T])
    val_TR = sorted(remaining[N_VAL_T : N_VAL_T + N_VAL_TR])
    train_rest = remaining[N_VAL_T + N_VAL_TR :]
    assert len(val_T) == 850 and len(val_TR) == 150 and len(train_rest) == 29450

    # Deterministic 6-of-8 support selection for each val_T machine.
    rng_sup = random.Random(SEED)
    val_T_info = {}
    for tid in val_T:
        sup = sorted(rng_sup.sample(range(8), 6))
        val_T_info[tid] = {"support": sup, "query": list(range(8, 13))}

    val_TR_info = {tid: {"context": list(range(10)), "query": [10, 11, 12]} for tid in val_TR}

    train_full = {}
    for tid in train_rest:
        train_full[tid] = list(range(13))
    for tid in test_tr_tids:
        train_full[tid] = list(range(13))
    for tid in val_TR:
        train_full[tid] = list(range(10))

    split = {
        "seed": SEED,
        "train_full": train_full,
        "val_T": val_T_info,
        "val_TR": val_TR_info,
        "test_TR_tids": test_tr_tids,
    }
    validate_split(split)
    return split


def validate_split(split: dict) -> None:
    val_T = set(split["val_T"])
    val_TR = set(split["val_TR"])
    train_machines = set(split["train_full"])
    test_TR = set(split["test_TR_tids"])
    assert val_T & val_TR == set(), "val_T and val_TR overlap"
    assert val_T & train_machines == set(), "val_T leaks into train_full"
    assert val_T & test_TR == set(), "val_T overlaps test_TR"
    assert val_TR & test_TR == set(), "val_TR overlaps test_TR"
    assert len(val_T) == 850, f"val_T size {len(val_T)} != 850"
    assert len(val_TR) == 150, f"val_TR size {len(val_TR)} != 150"
    for tid, info in split["val_TR"].items():
        assert max(info["query"]) >= 10, f"val_TR {tid} query idx < 10"
        assert max(split["train_full"][tid]) <= 9, f"val_TR {tid} train rows leak idx>=10"
    # sanity: every val_T/val_TR machine exists in neither other's sets, sizes ok
    assert len(train_machines) == 29750, f"train_full machines {len(train_machines)} != 29750"


def save_split(split: dict, path: Path | str = _CACHE_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split))
    return path


def load_split(
    path: Path | str = _CACHE_PATH,
    data_dir: Path | str | None = None,
    rebuild: bool = False,
) -> dict:
    path = Path(path)
    if rebuild or not path.exists():
        split = build_split(data_dir)
        save_split(split, path)
        return split
    split = json.loads(path.read_text())
    validate_split(split)
    return split


def build_pairs_by_tid(train_df: pd.DataFrame) -> dict[str, list[tuple[str, str]]]:
    """Single-pass lookup: task_id -> [(input, output), ...] in file order (idx 0..12)."""
    out: dict[str, list[tuple[str, str]]] = {}
    for tid, inp, outp in zip(
        train_df["task_id"].tolist(),
        train_df["input"].tolist(),
        train_df["output"].tolist(),
    ):
        out.setdefault(tid, []).append((inp, outp))
    return out


def machine_rows(df: pd.DataFrame, task_id: str) -> pd.DataFrame:
    """Rows of one machine in file order (idx 0..12)."""
    return df[df["task_id"] == task_id]


def pairs_for_indices(df: pd.DataFrame, task_id: str, indices: list[int]) -> list[tuple[str, str]]:
    """(input, output) pairs for the given positional row indices of a machine."""
    g = machine_rows(df, task_id)
    out = []
    for i in indices:
        r = g.iloc[i]
        out.append((r["input"], r["output"]))
    return out


def train_pairs_for_machine(
    train_df: pd.DataFrame, split: dict, task_id: str
) -> list[tuple[str, str]]:
    """All (input, output) pairs allowed for training for one machine."""
    return pairs_for_indices(train_df, task_id, split["train_full"][task_id])
