"""Submission CSV validation & stats for Task-3."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd

EXPECTED_ROWS = 4700
EXPECTED_COLS = ["row_id", "pred_1", "pred_2"]
_PRED_RE = re.compile(r"^[a-z]+$")


def save_and_validate_submission(
    df_sub: pd.DataFrame, sample_sub_path: Path | str, out_path: Path | str
) -> dict:
    """Hard-validate a submission frame, save it, and return stats."""
    sample_sub = pd.read_csv(sample_sub_path, keep_default_na=False)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    assert list(df_sub.columns) == EXPECTED_COLS, (
        f"columns must be {EXPECTED_COLS}, got {list(df_sub.columns)}"
    )
    assert len(df_sub) == EXPECTED_ROWS, f"expected {EXPECTED_ROWS} rows, got {len(df_sub)}"
    assert df_sub["row_id"].tolist() == sample_sub["row_id"].tolist(), (
        "row_id order must match sample_submission.csv"
    )
    for col in ("pred_1", "pred_2"):
        vals = df_sub[col].tolist()
        assert all(v is not None and not (isinstance(v, float) and pd.isna(v)) for v in vals), (
            f"{col} contains None/NaN"
        )
        stripped = [str(v).strip() for v in vals]
        assert all(s != "" for s in stripped), f"{col} contains empty prediction after strip"
        bad = [s for s in stripped if not _PRED_RE.match(s)]
        assert not bad, f"{col} contains non [a-z] predictions, e.g. {bad[:5]}"

    df_out = df_sub.copy()
    df_out["pred_1"] = df_out["pred_1"].astype(str).str.strip()
    df_out["pred_2"] = df_out["pred_2"].astype(str).str.strip()
    df_out.to_csv(out_path, index=False)

    n = len(df_out)
    distinct_both = (
        (df_out["pred_1"] != df_out["pred_2"]).sum() / n
    )
    lens = df_out["pred_1"].str.len().tolist() + df_out["pred_2"].str.len().tolist()
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {
        "n_rows": n,
        "pct_distinct_pred1_pred2": float(distinct_both),
        "min_len": int(min(lens)),
        "max_len": int(max(lens)),
        "sha256": sha,
        "out_path": str(out_path),
    }
