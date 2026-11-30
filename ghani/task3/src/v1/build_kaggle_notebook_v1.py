"""Build ghani/task3/notebooks/v1/kaggle_train_infer_v1.ipynb — a single
self-contained notebook (sources are embedded as string literals, 0 drift).

Run:  python build_kaggle_notebook_v1.py
"""
from __future__ import annotations

import json
from pathlib import Path

_HERE = Path(__file__).resolve()
SRC_DIR = _HERE.parent.parent  # ghani/task3/src
OUT_IPYNB = _HERE.parents[2] / "notebooks" / "v1" / "kaggle_train_infer_v1.ipynb"

SOURCE_FILES = [
    "common/__init__.py",
    "common/tokenizer.py",
    "common/splits.py",
    "common/metrics.py",
    "common/submission.py",
    "v1/__init__.py",
    "v1/model.py",
    "v1/dataset.py",
    "v1/train_v1.py",
    "v1/infer_v1.py",
]

CELL1 = r'''# Cell 1 — Hardware & Path Auto-Detection (offline, SEED=42)
import os, sys, glob, json, random
import numpy as np
import torch

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
print("gpu count:", torch.cuda.device_count())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"  cuda:{i}", torch.cuda.get_device_name(i))

# Auto-detect competition data (Kaggle input — incl. /kaggle/input/competitions/<comp>/ — or local fallback)
DATA_DIR = None
for tr_csv in sorted(glob.glob("/kaggle/input/**/train.csv", recursive=True)):
    cand = os.path.dirname(tr_csv)
    if os.path.exists(os.path.join(cand, "test.csv")):
        DATA_DIR = cand
        break
if DATA_DIR is None:
    for base in [os.getcwd(), "/kaggle/working"]:
        cand = os.path.join(base, "Task-3-Datavidia-11.0")
        if os.path.exists(os.path.join(cand, "train.csv")):
            DATA_DIR = cand
            break
if DATA_DIR is None:
    if os.path.exists("/kaggle/input"):
        print("DEBUG /kaggle/input contents:", glob.glob("/kaggle/input/**/*", recursive=True)[:30])
    raise AssertionError("train.csv/test.csv not found — pastikan dataset kompetisi Task-3 sudah ditambahkan di panel kanan Input (+ Add Input -> Competitions -> Task-3 Datavidia 11.0)!")
os.environ["TASK3_DATA_DIR"] = DATA_DIR
print("DATA_DIR =", DATA_DIR)

WORK = "/kaggle/working"
MODELS = os.path.join(WORK, "models_v1")
os.makedirs(MODELS, exist_ok=True)
'''


def _materialize_cell() -> str:
    files = {}
    for rel in SOURCE_FILES:
        files[rel] = (SRC_DIR / rel).read_text(encoding="utf-8")
    payload = json.dumps(files)
    return (
        "# Cell 2 — Materialize Source Code (embedded, 0 drift)\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"_files = json.loads({json.dumps(payload)})\n"
        "SRC = Path('/kaggle/working/task3_src')\n"
        "for rel, content in _files.items():\n"
        "    p = SRC / rel\n"
        "    p.parent.mkdir(parents=True, exist_ok=True)\n"
        "    p.write_text(content, encoding='utf-8')\n"
        "for p in [str(SRC), str(SRC / 'v1')]:\n"
        "    if p not in sys.path:\n"
        "        sys.path.insert(0, p)\n"
        "print('materialized', len(_files), 'files ->', SRC)\n"
    )


CELL3 = r'''# Cell 3 — Training v1_base (DDP auto-select + 9h time budget + optional resume)
import os, sys, glob, subprocess
import torch

SRC = "/kaggle/working/task3_src"
train_py = os.path.join(SRC, "v1", "train_v1.py")
MODELS = "/kaggle/working/models_v1"

ngpu = torch.cuda.device_count()
cmd = []
if ngpu >= 2:
    cmd = ["torchrun", "--nproc_per_node=2", train_py]
else:
    cmd = [sys.executable, train_py]
cmd += [
    "--config", "v1_base",
    "--epochs", "45",
    "--batch-size", "8",
    "--eval-n-machines", "40",
    "--out-dir", MODELS,
    "--max-train-hours", "8.5",
    "--num-workers", "4",
]
# optional resume from a previous Kaggle session checkpoint
resumes = sorted(glob.glob("/kaggle/input/**/*last_v1.pt", recursive=True))
if resumes:
    cmd += ["--resume", resumes[0]]
    print("resuming from", resumes[0])
print("RUN:", " ".join(cmd))
subprocess.run(cmd, check=True, cwd="/kaggle/working")
print("training cell done")
'''

CELL4 = r'''# Cell 4 — Full Validation (--eval-val, beam=6, n_perms=4)
import os, sys, subprocess, json

SRC = "/kaggle/working/task3_src"
infer_py = os.path.join(SRC, "v1", "infer_v1.py")
ckpt = "/kaggle/working/models_v1/best_v1.pt"
if not os.path.exists(ckpt):
    ckpt = "/kaggle/working/models_v1/last_v1.pt"
cmd = [
    sys.executable, infer_py,
    "--checkpoint", ckpt,
    "--eval-val",
    "--beam-size", "6",
    "--n-perms", "4",
    "--out", "/kaggle/working/val_metrics_v1.json",
]
print("RUN:", " ".join(cmd))
subprocess.run(cmd, check=True, cwd="/kaggle/working")
with open("/kaggle/working/val_metrics_v1.json") as f:
    print(json.dumps(json.load(f), indent=2)[:4000])
'''

CELL5 = r'''# Cell 5 — Test Inference & Local Validation (NO auto-submit to Kaggle)
import os, sys, subprocess, json, hashlib

SRC = "/kaggle/working/task3_src"
infer_py = os.path.join(SRC, "v1", "infer_v1.py")
ckpt = "/kaggle/working/models_v1/best_v1.pt"
if not os.path.exists(ckpt):
    ckpt = "/kaggle/working/models_v1/last_v1.pt"
out_csv = "/kaggle/working/sub_v1_task3.csv"
cmd = [
    sys.executable, infer_py,
    "--checkpoint", ckpt,
    "--predict-test",
    "--beam-size", "6",
    "--n-perms", "4",
    "--out", out_csv,
]
print("RUN:", " ".join(cmd))
subprocess.run(cmd, check=True, cwd="/kaggle/working")

sha = hashlib.sha256(open(out_csv, "rb").read()).hexdigest()
print("submission:", out_csv)
print("sha256:", sha)
import pandas as pd
df = pd.read_csv(out_csv)
print(df.head())
print("rows:", len(df), "| distinct pred_1:", df["pred_1"].nunique())
print("Artifacts in /kaggle/working:")
for p in ["models_v1/best_v1.pt", "models_v1/last_v1.pt", "val_metrics_v1.json", "sub_v1_task3.csv"]:
    fp = os.path.join("/kaggle/working", p)
    print(" ", p, os.path.getsize(fp) if os.path.exists(fp) else "MISSING")
'''


def _code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def build() -> dict:
    return {
        "cells": [
            _code_cell(CELL1),
            _code_cell(_materialize_cell()),
            _code_cell(CELL3),
            _code_cell(CELL4),
            _code_cell(CELL5),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    nb = build()
    OUT_IPYNB.parent.mkdir(parents=True, exist_ok=True)
    OUT_IPYNB.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {OUT_IPYNB}")


if __name__ == "__main__":
    main()
