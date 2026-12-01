"""Build ghani/task3/notebooks/v2/kaggle_train_infer_v2.ipynb — self-contained.

Run:  python build_kaggle_notebook_v2.py
"""
from __future__ import annotations

import json
from pathlib import Path

_HERE = Path(__file__).resolve()
SRC_DIR = _HERE.parent.parent  # ghani/task3/src
OUT_IPYNB = _HERE.parents[2] / "notebooks" / "v2" / "kaggle_train_infer_v2.ipynb"
OUT_RECOVER_IPYNB = _HERE.parents[2] / "notebooks" / "v2" / "kaggle_recover_infer_v2.ipynb"

SOURCE_FILES = [
    "common/__init__.py",
    "common/tokenizer.py",
    "common/splits.py",
    "common/metrics.py",
    "common/submission.py",
    "v2/__init__.py",
    "v2/tokenizer_v2.py",
    "v2/model_v2.py",
    "v2/dataset_v2.py",
    "v2/train_v2.py",
    "v2/infer_v2.py",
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
    raise AssertionError("train.csv/test.csv not found — tambahkan dataset Task-3 di panel Input!")
os.environ["TASK3_DATA_DIR"] = DATA_DIR
print("DATA_DIR =", DATA_DIR)

WORK = "/kaggle/working"
MODELS = os.path.join(WORK, "models_v2")
SHARDS = os.path.join(WORK, "shards_v2")
os.makedirs(MODELS, exist_ok=True)
os.makedirs(SHARDS, exist_ok=True)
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
        "for p in [str(SRC), str(SRC / 'v2')]:\n"
        "    if p not in sys.path:\n"
        "        sys.path.insert(0, p)\n"
        "print('materialized', len(_files), 'files ->', SRC)\n"
    )


CELL3 = r'''# Cell 3 — Training v2_base (DDP 2-GPU auto + 8.5h budget + auto-resume)
import os, sys, glob, subprocess
import torch

SRC = "/kaggle/working/task3_src"
train_py = os.path.join(SRC, "v2", "train_v2.py")
MODELS = "/kaggle/working/models_v2"

ngpu = torch.cuda.device_count()
cmd = []
if ngpu >= 2:
    cmd = ["torchrun", "--nproc_per_node=2", train_py]
else:
    cmd = [sys.executable, train_py]
cmd += [
    "--config", "v2_base",
    "--epochs", "36",
    "--batch-size", "8",
    "--eval-n-machines", "40",
    "--out-dir", MODELS,
    "--max-train-hours", "8.5",
    "--num-workers", "4",
]
resumes = sorted(glob.glob("/kaggle/input/**/*last_v2.pt", recursive=True))
if resumes:
    cmd += ["--resume", resumes[0]]
    print("resuming from", resumes[0])
print("RUN:", " ".join(cmd))
subprocess.run(cmd, check=True, cwd="/kaggle/working")
print("training cell done")
'''


_CELL45_TMPL = r'''# Cell @CELL_NO@ — @TITLE@ (beam=6, n_perms=4, 2-GPU sharded inference)
import os, sys, subprocess, json, glob
import torch

SRC = "/kaggle/working/task3_src"
infer_py = os.path.join(SRC, "v2", "infer_v2.py")
ckpt = "/kaggle/working/models_v2/best_v2.pt"
if not os.path.exists(ckpt):
    ckpt = "/kaggle/working/models_v2/last_v2.pt"
SHARDS = "/kaggle/working/shards_v2"
os.makedirs(SHARDS, exist_ok=True)
for f in glob.glob(os.path.join(SHARDS, "shard_*_@SUFFIX@.json")):
    os.remove(f)

ngpu = torch.cuda.device_count()
mode_flag = "--@MODE@"
procs = []
nshards = min(2, ngpu) if ngpu >= 1 else 1
for s in range(nshards):
    env = dict(os.environ)
    if ngpu >= 2:
        env["CUDA_VISIBLE_DEVICES"] = str(s)
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [sys.executable, infer_py,
           "--checkpoint", ckpt,
           mode_flag,
           "--beam-size", "6",
           "--n-perms", "4",
           "--shard-idx", str(s),
           "--num-shards", str(nshards),
           "--work-dir", SHARDS,
           "--data-dir", os.environ.get("TASK3_DATA_DIR", ""),
           ] + @EXTRA@
    print("RUN shard", s, ":", " ".join(cmd))
    procs.append(subprocess.Popen(cmd, cwd="/kaggle/working", env=env))
for p in procs:
    rc = p.wait()
    assert rc == 0, f"shard process failed rc={rc}"

merge_cmd = [sys.executable, infer_py,
             "--merge-shards", SHARDS,
             mode_flag,
             "--out", "@OUT_PATH@",
             "--out-probs", "@OUT_PROBS@",
             "--data-dir", os.environ.get("TASK3_DATA_DIR", "")]
print("RUN merge:", " ".join(merge_cmd))
subprocess.run(merge_cmd, check=True, cwd="/kaggle/working")
@TAIL@
'''

def _cell45(cell_no, title, suffix, mode, extra, out_path, out_probs, tail):
    t = (_CELL45_TMPL
         .replace("@CELL_NO@", str(cell_no))
         .replace("@TITLE@", title)
         .replace("@SUFFIX@", suffix)
         .replace("@MODE@", mode)
         .replace("@EXTRA@", extra)
         .replace("@OUT_PATH@", out_path)
         .replace("@OUT_PROBS@", out_probs)
         .replace("@TAIL@", tail))
    return t


CELL4 = _cell45(
    4, "Full Validation", "eval", "eval-val", "[]",
    "/kaggle/working/val_metrics_v2.json",
    "/kaggle/working/val_probs_v2.json",
    '''with open("/kaggle/working/val_metrics_v2.json") as f:
    print(json.dumps(json.load(f), indent=2)[:4000])''',
)

CELL5 = _cell45(
    5, "Test Prediction & Submission Validation", "test", "predict-test", "[]",
    "/kaggle/working/sub_v2_task3.csv",
    "/kaggle/working/test_probs_v2.json",
    '''import hashlib, pandas as pd
sha = hashlib.sha256(open("/kaggle/working/sub_v2_task3.csv","rb").read()).hexdigest()
print("submission sha256:", sha)
df = pd.read_csv("/kaggle/working/sub_v2_task3.csv")
print(df.head()); print("rows:", len(df))
for p in ["models_v2/best_v2.pt","models_v2/last_v2.pt","val_metrics_v2.json",
          "val_probs_v2.json","sub_v2_task3.csv","test_probs_v2.json"]:
    fp = os.path.join("/kaggle/working", p)
    print(" ", p, os.path.getsize(fp) if os.path.exists(fp) else "MISSING")''',
)


RECOVER_CELL1 = r'''# Cell 1 — Hardware, Data, Checkpoint & Existing Eval Shard Auto-Detection (offline, SEED=42)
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
assert DATA_DIR, "train.csv/test.csv not found — tambahkan Task-3 Datavidia 11.0 di Input!"
os.environ["TASK3_DATA_DIR"] = DATA_DIR
print("DATA_DIR =", DATA_DIR)

# Auto-detect best_v2.pt (fallback last_v2.pt) from attached notebook output under /kaggle/input/
best_cands = sorted(glob.glob("/kaggle/input/**/best_v2.pt", recursive=True))
last_cands = sorted(glob.glob("/kaggle/input/**/last_v2.pt", recursive=True))
CKPT_PATH = best_cands[0] if best_cands else (last_cands[0] if last_cands else None)
if CKPT_PATH is None:
    for p in ["/kaggle/working/models_v2/best_v2.pt", "/kaggle/working/models_v2/last_v2.pt"]:
        if os.path.exists(p):
            CKPT_PATH = p
            break
assert CKPT_PATH, (
    "best_v2.pt / last_v2.pt tidak ditemukan! "
    "Di panel kanan Input -> klik '+ Add Input' -> 'Your Work' -> pilih notebooka81769d612!"
)
os.environ["TASK3_V2_CKPT"] = CKPT_PATH
print("CKPT_PATH =", CKPT_PATH)

eval_shards = sorted(glob.glob("/kaggle/input/**/shard_*_eval.json", recursive=True))
print("Existing eval shards found:", eval_shards)

WORK = "/kaggle/working"
SHARDS = os.path.join(WORK, "shards_v2")
os.makedirs(SHARDS, exist_ok=True)
'''

RECOVER_CELL3 = r'''# Cell 3 — Instant CV Merge from Existing Eval Shards (fallback: 2-GPU eval-val)
import os, sys, glob, shutil, subprocess, json
import torch

SRC = "/kaggle/working/task3_src"
infer_py = os.path.join(SRC, "v2", "infer_v2.py")
SHARDS = "/kaggle/working/shards_v2"
os.makedirs(SHARDS, exist_ok=True)

found_shards = sorted(glob.glob("/kaggle/input/**/shard_*_eval.json", recursive=True))
if len(found_shards) >= 2:
    print("Copying existing eval shards (zero GPU time needed!):")
    for sp in found_shards:
        dst = os.path.join(SHARDS, os.path.basename(sp))
        shutil.copy2(sp, dst)
        print(" ", sp, "->", dst)
else:
    print("Eval shards not found in /kaggle/input; running 2-GPU --eval-val...")
    for f in glob.glob(os.path.join(SHARDS, "shard_*_eval.json")):
        os.remove(f)
    ckpt = os.environ["TASK3_V2_CKPT"]
    ngpu = torch.cuda.device_count()
    nshards = min(2, ngpu) if ngpu >= 1 else 1
    procs = []
    for s in range(nshards):
        env = dict(os.environ)
        if ngpu >= 2:
            env["CUDA_VISIBLE_DEVICES"] = str(s)
        env["PYTHONUNBUFFERED"] = "1"
        cmd = [sys.executable, infer_py,
               "--checkpoint", ckpt, "--eval-val",
               "--beam-size", "6", "--n-perms", "4",
               "--shard-idx", str(s), "--num-shards", str(nshards),
               "--work-dir", SHARDS,
               "--data-dir", os.environ["TASK3_DATA_DIR"]]
        procs.append(subprocess.Popen(cmd, cwd="/kaggle/working", env=env))
    for p in procs:
        assert p.wait() == 0, "eval shard failed"

merge_cmd = [sys.executable, infer_py,
             "--merge-shards", SHARDS,
             "--eval-val",
             "--out", "/kaggle/working/val_metrics_v2.json",
             "--out-probs", "/kaggle/working/val_probs_v2.json",
             "--data-dir", os.environ["TASK3_DATA_DIR"]]
print("RUN merge:", " ".join(merge_cmd))
subprocess.run(merge_cmd, check=True, cwd="/kaggle/working")
with open("/kaggle/working/val_metrics_v2.json") as f:
    print("=== FULL VAL_METRICS_V2.JSON ===")
    print(json.dumps(json.load(f), indent=2))
'''

RECOVER_CELL4 = r'''# Cell 4 — Test Prediction & Submission Validation (2-GPU sharded, beam=6, n_perms=4)
import os, sys, subprocess, json, glob, hashlib
import torch, pandas as pd

SRC = "/kaggle/working/task3_src"
infer_py = os.path.join(SRC, "v2", "infer_v2.py")
ckpt = os.environ["TASK3_V2_CKPT"]
SHARDS = "/kaggle/working/shards_v2"
os.makedirs(SHARDS, exist_ok=True)
for f in glob.glob(os.path.join(SHARDS, "shard_*_test.json")):
    os.remove(f)

ngpu = torch.cuda.device_count()
nshards = min(2, ngpu) if ngpu >= 1 else 1
procs = []
for s in range(nshards):
    env = dict(os.environ)
    if ngpu >= 2:
        env["CUDA_VISIBLE_DEVICES"] = str(s)
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [sys.executable, infer_py,
           "--checkpoint", ckpt,
           "--predict-test",
           "--beam-size", "6",
           "--n-perms", "4",
           "--shard-idx", str(s),
           "--num-shards", str(nshards),
           "--work-dir", SHARDS,
           "--data-dir", os.environ["TASK3_DATA_DIR"]]
    print("RUN shard", s, ":", " ".join(cmd))
    procs.append(subprocess.Popen(cmd, cwd="/kaggle/working", env=env))
for p in procs:
    rc = p.wait()
    assert rc == 0, f"shard process failed rc={rc}"

out_csv = "/kaggle/working/sub_v2_task3.csv"
out_probs = "/kaggle/working/test_probs_v2.json"
merge_cmd = [sys.executable, infer_py,
             "--merge-shards", SHARDS,
             "--predict-test",
             "--out", out_csv,
             "--out-probs", out_probs,
             "--data-dir", os.environ["TASK3_DATA_DIR"]]
print("RUN merge:", " ".join(merge_cmd))
subprocess.run(merge_cmd, check=True, cwd="/kaggle/working")

sha = hashlib.sha256(open(out_csv, "rb").read()).hexdigest()
print("submission sha256:", sha)
df = pd.read_csv(out_csv)
print(df.head())
print("rows:", len(df), "| distinct pred_1:", df["pred_1"].nunique())
for p in ["val_metrics_v2.json", "val_probs_v2.json", "sub_v2_task3.csv", "test_probs_v2.json"]:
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


def build_recover() -> dict:
    return {
        "cells": [
            _code_cell(RECOVER_CELL1),
            _code_cell(_materialize_cell()),
            _code_cell(RECOVER_CELL3),
            _code_cell(RECOVER_CELL4),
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
    nb_rec = build_recover()
    OUT_RECOVER_IPYNB.write_text(json.dumps(nb_rec, indent=1), encoding="utf-8")
    print(f"wrote {OUT_RECOVER_IPYNB}")


if __name__ == "__main__":
    main()
