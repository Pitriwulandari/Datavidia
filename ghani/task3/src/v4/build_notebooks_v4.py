"""Build v4 notebooks:
  notebooks/v4/colab_train_infer_v4.ipynb  (Colab Pro, Drive persistence)
  notebooks/v4/kaggle_infer_v4.ipynb       (zero-retraining inference)

Run:  python build_notebooks_v4.py
"""
from __future__ import annotations

import json
from pathlib import Path

_HERE = Path(__file__).resolve()
SRC_DIR = _HERE.parent.parent                      # ghani/task3/src
OUT_DIR = _HERE.parents[2] / "notebooks" / "v4"

SOURCE_FILES = [
    "common/__init__.py",
    "common/tokenizer.py",
    "common/splits.py",
    "common/metrics.py",
    "common/submission.py",
    "v4/__init__.py",
    "v4/featurizer_v4.py",
    "v4/model_v4.py",
    "v4/dataset_v4.py",
    "v4/train_v4.py",
    "v4/infer_v4.py",
]


def _nb(cells):
    return {
        "cells": [
            {"cell_type": "code", "execution_count": None,
             "metadata": {}, "outputs": [],
             "source": c.splitlines(keepends=True)}
            for c in cells],
        "metadata": {"kernelspec": {"display_name": "Python 3",
                                   "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }


def _materialize_cell(workdir_expr, src_subdir="v4"):
    files = {rel: (SRC_DIR / rel).read_text(encoding="utf-8")
             for rel in SOURCE_FILES}
    payload = json.dumps(files)
    return (
        "# Materialize Source Code (embedded, 0 drift)\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"_files = json.loads({json.dumps(payload)})\n"
        f"SRC = Path({workdir_expr})\n"
        "for rel, content in _files.items():\n"
        "    p = SRC / rel\n"
        "    p.parent.mkdir(parents=True, exist_ok=True)\n"
        "    p.write_text(content, encoding='utf-8')\n"
        f"for p in [str(SRC), str(SRC / '{src_subdir}')]:\n"
        "    if p not in sys.path:\n"
        "        sys.path.insert(0, p)\n"
        "print('materialized', len(_files), 'files ->', SRC)\n"
    )


# ============================================================ COLAB =====
COLAB_CELLS = []

COLAB_CELLS.append(r'''# Colab Cell 1 — Mount Drive, GPU/VRAM detect, RUN_NAME config, data copy
import os, sys, glob, shutil, json, random
import numpy as np
import torch

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

CONFIG = "v4_base"            # <- v4_base (utama) / v4_medium / v4_deep
RUN_NAME = "v4_base_s42"       # <- ganti sesuai run (mis. v4_l4, v4_t4)
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("Colab runtime ini tidak punya GPU — pilih T4/A100/L4")
props = torch.cuda.get_device_properties(0)
vram_gb = props.total_memory / 1e9
print("GPU:", props.name, f"VRAM={vram_gb:.1f} GB")

if vram_gb >= 70:      # A100 80GB
    BS, ACCUM, EPOCHS, N_WORKERS = 64, 1, 40, 8
elif vram_gb >= 38:    # A100 40GB / L4 48GB-ish
    BS, ACCUM, EPOCHS, N_WORKERS = 32, 2, 40, 6
elif vram_gb >= 20:    # L4 24GB
    BS, ACCUM, EPOCHS, N_WORKERS = 16, 4, 36, 4
else:                  # T4 16GB
    BS, ACCUM, EPOCHS, N_WORKERS = 8, 8, 30, 2
print(f"CONFIG -> BS={BS} ACCUM={ACCUM} EPOCHS={EPOCHS} NUM_WORKERS={N_WORKERS}")

from google.colab import drive
drive.mount('/content/drive')
MODELS_DIR = f"/content/drive/MyDrive/datavidia_task3/models_{RUN_NAME}"
os.makedirs(MODELS_DIR, exist_ok=True)
print("MODELS_DIR (persisten di Drive):", MODELS_DIR)

# copy CSVs ke local cepat (cek path langsung dulu, baru glob fallback)
DATA_LOCAL = "/content/task3_data"
os.makedirs(DATA_LOCAL, exist_ok=True)
EXPLICIT = [
    "/content/drive/MyDrive/datavidia_task3/data",
    "/content/drive/MyDrive/Task-3-Datavidia-11.0",
    "/content/task3_data",
    "/content/data",
]
SRC_DATA = None
for cand in EXPLICIT:
    if os.path.exists(os.path.join(cand, "train.csv")) and os.path.exists(os.path.join(cand, "test.csv")):
        SRC_DATA = cand
        break
if SRC_DATA is None:
    for base in ["/content/drive/MyDrive/datavidia_task3", "/content", "/kaggle/input", os.getcwd()]:
        if not os.path.exists(base):
            continue
        for tr in glob.glob(os.path.join(base, "**", "train.csv"), recursive=True):
            cand = os.path.dirname(tr)
            if os.path.exists(os.path.join(cand, "test.csv")):
                SRC_DATA = cand
                break
        if SRC_DATA:
            break
assert SRC_DATA, "train.csv/test.csv tidak ditemukan — letakkan di MyDrive/datavidia_task3/data/"
for fn in ["train.csv", "test.csv", "sample_submission.csv"]:
    src = os.path.join(SRC_DATA, fn)
    dst = os.path.join(DATA_LOCAL, fn)
    if os.path.exists(src) and (not os.path.exists(dst) or os.path.getsize(src) != os.path.getsize(dst)):
        shutil.copy2(src, dst)
os.environ["TASK3_DATA_DIR"] = DATA_LOCAL
print("SRC_DATA =", SRC_DATA, "-> DATA_LOCAL =", DATA_LOCAL, "| files:", sorted(os.listdir(DATA_LOCAL)))
''')

COLAB_CELLS.append(_materialize_cell("'/content/task3_src'"))

COLAB_CELLS.append(r'''# Colab Cell 3 — Training v4 (live output stream + auto-resume last_v4.pt dari Drive)
import os, sys, subprocess, time
SRC = "/content/task3_src"
train_py = os.path.join(SRC, "v4", "train_v4.py")
MODELS_DIR = f"/content/drive/MyDrive/datavidia_task3/models_{RUN_NAME}"
last = os.path.join(MODELS_DIR, "last_v4.pt")
cmd = [sys.executable, "-u", train_py,
       "--config", CONFIG,
       "--epochs", str(EPOCHS),
       "--batch-size", str(BS),
       "--accum", str(ACCUM),
       "--eval-every", "3",
       "--eval-n-perms", "1",
       "--out-dir", MODELS_DIR,
       "--num-workers", str(N_WORKERS),
       "--max-train-hours", "11.0",
       "--data-dir", "/content/task3_data",
       "--seed", str(SEED)]
if os.path.exists(last):
    cmd += ["--resume", last]
    print("resuming from", last)
print("RUN:", " ".join(cmd), flush=True)
t0 = time.time()
env = dict(os.environ); env["PYTHONUNBUFFERED"] = "1"
proc = subprocess.Popen(cmd, cwd="/content", env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
assert rc == 0, f"train_v4 failed rc={rc}"
print(f"training done in {(time.time()-t0)/3600:.2f}h ->", MODELS_DIR, flush=True)
''')

COLAB_CELLS.append(r'''# Colab Cell 4 — eval-val (n_perms=8 + merge-shards) -> Drive
import os, sys, subprocess, glob
SRC = "/content/task3_src"
infer_py = os.path.join(SRC, "v4", "infer_v4.py")
MODELS_DIR = f"/content/drive/MyDrive/datavidia_task3/models_{RUN_NAME}"
ckpt = os.path.join(MODELS_DIR, "best_v4.pt")
if not os.path.exists(ckpt):
    ckpt = os.path.join(MODELS_DIR, "last_v4.pt")
WORK = "/content/work_v4"
os.makedirs(WORK, exist_ok=True)
for f in glob.glob(os.path.join(WORK, "shard_*_eval.json")):
    os.remove(f)
env = dict(os.environ); env["PYTHONUNBUFFERED"] = "1"
cmd = [sys.executable, "-u", infer_py,
       "--checkpoint", ckpt,
       "--eval-val",
       "--n-perms", "8",
       "--shard-idx", "0", "--num-shards", "1",
       "--work-dir", WORK,
       "--data-dir", "/content/task3_data"]
print("RUN:", " ".join(cmd), flush=True)
p1 = subprocess.Popen(cmd, cwd="/content", env=env, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p1.stdout:
    print(line, end="", flush=True)
assert p1.wait() == 0, "eval-val shard 0 failed"

_mp = os.path.join(MODELS_DIR, f"val_metrics_{RUN_NAME}.json")
_pp = os.path.join(MODELS_DIR, f"val_probs_{RUN_NAME}.json")
merge_cmd = [sys.executable, "-u", infer_py,
             "--merge-shards", WORK,
             "--eval-val",
             "--out", _mp,
             "--out-probs", _pp,
             "--data-dir", "/content/task3_data"]
print("RUN merge:", " ".join(merge_cmd), flush=True)
subprocess.run(merge_cmd, check=True, cwd="/content", env=env)
if os.path.exists(_mp):
    print("VAL METRICS:", open(_mp).read()[:4000])
''')

COLAB_CELLS.append(r'''# Colab Cell 5 — predict-test (n_perms=8 + merge-shards) -> submission.csv di Drive
import os, sys, subprocess, glob
SRC = "/content/task3_src"
infer_py = os.path.join(SRC, "v4", "infer_v4.py")
MODELS_DIR = f"/content/drive/MyDrive/datavidia_task3/models_{RUN_NAME}"
ckpt = os.path.join(MODELS_DIR, "best_v4.pt")
if not os.path.exists(ckpt):
    ckpt = os.path.join(MODELS_DIR, "last_v4.pt")
WORK = "/content/work_v4"
os.makedirs(WORK, exist_ok=True)
for f in glob.glob(os.path.join(WORK, "shard_*_test.json")):
    os.remove(f)
env = dict(os.environ); env["PYTHONUNBUFFERED"] = "1"
cmd = [sys.executable, "-u", infer_py,
       "--checkpoint", ckpt,
       "--predict-test",
       "--n-perms", "8",
       "--shard-idx", "0", "--num-shards", "1",
       "--work-dir", WORK,
       "--data-dir", "/content/task3_data"]
print("RUN:", " ".join(cmd), flush=True)
p1 = subprocess.Popen(cmd, cwd="/content", env=env, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p1.stdout:
    print(line, end="", flush=True)
assert p1.wait() == 0, "predict-test shard 0 failed"

_csv = os.path.join(MODELS_DIR, f"sub_{RUN_NAME}.csv")
_tp = os.path.join(MODELS_DIR, f"test_probs_{RUN_NAME}.json")
merge_cmd = [sys.executable, "-u", infer_py,
             "--merge-shards", WORK,
             "--predict-test",
             "--out", _csv,
             "--out-probs", _tp,
             "--data-dir", "/content/task3_data"]
print("RUN merge:", " ".join(merge_cmd), flush=True)
subprocess.run(merge_cmd, check=True, cwd="/content", env=env)

import hashlib, pandas as _pd
_sha = hashlib.sha256(open(_csv,'rb').read()).hexdigest()
_df = _pd.read_csv(_csv)
_diff = (_df['pred_1'] != _df['pred_2']).mean()
print("submission ->", _csv)
print("SHA256:", _sha, "| rows:", len(_df), "| pred1!=pred2 rate:", round(float(_diff),4))
for _f in sorted(os.listdir(MODELS_DIR)):
    _p = os.path.join(MODELS_DIR, _f)
    if os.path.isfile(_p):
        print(f"  {_f}: {os.path.getsize(_p)/1e6:.1f} MB")
''')

COLAB_CELLS.append(r'''# Colab Cell 6 (opsional) — ensemble multi-probs -> submission
# Isi daftar path probs JSON di Drive + bobot, lalu jalankan.
# infer_v4 --merge-shards <dir> --predict-test --ensemble-probs f1 f2 --ensemble-weights w1 w2
import os
SRC = "/content/task3_src"
MODELS_DIR = f"/content/drive/MyDrive/datavidia_task3/models_{RUN_NAME}"
PROBS = [
    # os.path.join(MODELS_DIR, "test_probs_v4_a100.json"),
    # os.path.join(MODELS_DIR, "test_probs_v4_l4.json"),
]
WEIGHTS = [1.0] * len(PROBS)
if PROBS:
    import subprocess, sys
    cmd = [sys.executable, "-u", os.path.join(SRC, "v4", "infer_v4.py"),
           "--merge-shards", "/content",
           "--predict-test",
           "--ensemble-probs", *PROBS,
           "--ensemble-weights", *[str(w) for w in WEIGHTS],
           "--data-dir", "/content/task3_data",
           "--out", os.path.join(MODELS_DIR, f"sub_{RUN_NAME}_ens.csv"),
           "--out-probs", os.path.join(MODELS_DIR, f"test_probs_{RUN_NAME}_ens.json")]
    print("RUN:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd="/content")
else:
    print("PROBS kosong — isi dulu untuk ensemble")
''')

# ============================================================ KAGGLE =====
KAGGLE_CELLS = []

KAGGLE_CELLS.append(r'''# Kaggle Cell 1 — Zero-retraining inference env (GPU detect + Drive ckpt)
import os, sys, glob, json, random
import numpy as np
import torch

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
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
    raise AssertionError("train.csv/test.csv tidak ditemukan")
os.environ["TASK3_DATA_DIR"] = DATA_DIR
print("DATA_DIR =", DATA_DIR)

WORK = "/kaggle/working"
MODELS_IN = os.path.join(WORK, "models_v4_in")
SHARDS = os.path.join(WORK, "shards_v4")
os.makedirs(MODELS_IN, exist_ok=True)
os.makedirs(SHARDS, exist_ok=True)

# checkpoint: cari di input dataset dulu, lalu Drive
CKPT = None
for pat in ["/kaggle/input/**/*best_v4.pt", "/kaggle/input/**/*last_v4.pt"]:
    hits = sorted(glob.glob(pat, recursive=True))
    if hits:
        CKPT = hits[0]
        break
if CKPT is None:
    try:
        from google.colab import drive  # noqa
    except Exception:
        pass
    try:
        from google.colab import drive as _d  # type: ignore
    except Exception:
        _d = None
    # Kaggle: mount drive via !command fallback
    import subprocess as _sp
    _sp.run(["python", "-c",
             "from google.colab import drive; drive.mount('/content/drive')"],
            check=False)
    for base in ["/content/drive/MyDrive/datavidia_task3"]:
        for root, _, files in os.walk(base):
            for f in files:
                if f in ("best_v4.pt", "last_v4.pt"):
                    CKPT = os.path.join(root, f)
                    break
            if CKPT:
                break
        if CKPT:
            break
if CKPT is None:
    raise AssertionError("best_v4.pt/last_v4.pt tidak ditemukan di input/Drive")
print("CKPT =", CKPT)
''')

KAGGLE_CELLS.append(_materialize_cell("'/kaggle/working/task3_src'"))


KAGGLE_CELLS.append(r'''# Kaggle Cell 3a — eval-val (zero-retraining, n_perms=8)
import os, sys, subprocess, glob
SRC = "/kaggle/working/task3_src"
infer_py = os.path.join(SRC, "v4", "infer_v4.py")
SHARDS_E = "/kaggle/working/shards_v4_eval"
os.makedirs(SHARDS_E, exist_ok=True)
for f in glob.glob(os.path.join(SHARDS_E, "shard_*_eval.json")):
    os.remove(f)
ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 1
nshards = min(2, ngpu)
procs = []
for s_ in range(nshards):
    env = dict(os.environ); env["PYTHONUNBUFFERED"] = "1"
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        env["CUDA_VISIBLE_DEVICES"] = str(s_)
    cmd = [sys.executable, infer_py,
           "--checkpoint", CKPT, "--eval-val",
           "--n-perms", "8",
           "--shard-idx", str(s_), "--num-shards", str(nshards),
           "--work-dir", SHARDS_E,
           "--data-dir", os.environ.get("TASK3_DATA_DIR", ""),
           "--out", "/kaggle/working/val_metrics_v4.json",
           "--out-probs", "/kaggle/working/val_probs_v4.json"]
    print("RUN eval shard", s_, ":", " ".join(cmd))
    procs.append(subprocess.Popen(cmd, cwd="/kaggle/working", env=env))
for pr in procs:
    assert pr.wait() == 0, "eval shard failed"
merge_cmd = [sys.executable, infer_py, "--merge-shards", SHARDS_E,
             "--eval-val",
             "--out", "/kaggle/working/val_metrics_v4.json",
             "--out-probs", "/kaggle/working/val_probs_v4.json",
             "--data-dir", os.environ.get("TASK3_DATA_DIR", "")]
print("RUN merge:", " ".join(merge_cmd))
subprocess.run(merge_cmd, check=True, cwd="/kaggle/working")
_mp = "/kaggle/working/val_metrics_v4.json"
if os.path.exists(_mp):
    print("VAL METRICS:", open(_mp).read()[:4000])
''')

KAGGLE_CELLS.append(r'''# Kaggle Cell 4 — predict-test (n_perms=8, 2-GPU sharded, <3 menit target)
import os, sys, subprocess, glob
import torch

SRC = "/kaggle/working/task3_src"
infer_py = os.path.join(SRC, "v4", "infer_v4.py")
ckpt = CKPT
SHARDS = "/kaggle/working/shards_v4"
for f in glob.glob(os.path.join(SHARDS, "shard_*_test.json")):
    os.remove(f)

ngpu = torch.cuda.device_count()
nshards = min(2, ngpu) if ngpu >= 1 else 1
procs = []
for s in range(nshards):
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    if ngpu >= 2:
        env["CUDA_VISIBLE_DEVICES"] = str(s)
    cmd = [sys.executable, infer_py,
           "--checkpoint", ckpt,
           "--predict-test",
           "--n-perms", "8",
           "--shard-idx", str(s),
           "--num-shards", str(nshards),
           "--work-dir", SHARDS,
           "--data-dir", os.environ.get("TASK3_DATA_DIR", ""),
           "--out", "/kaggle/working/sub_v4_task3.csv",
           "--out-probs", "/kaggle/working/test_probs_v4.json"]
    print("RUN shard", s, ":", " ".join(cmd))
    procs.append(subprocess.Popen(cmd, cwd="/kaggle/working", env=env))
for p in procs:
    rc = p.wait()
    assert rc == 0, f"shard failed rc={rc}"

merge_cmd = [sys.executable, infer_py,
             "--merge-shards", SHARDS,
             "--predict-test",
             "--out", "/kaggle/working/submission.csv",
             "--out-probs", "/kaggle/working/test_probs_v4.json",
             "--data-dir", os.environ.get("TASK3_DATA_DIR", "")]
print("RUN merge:", " ".join(merge_cmd))
subprocess.run(merge_cmd, check=True, cwd="/kaggle/working")
print("submission -> /kaggle/working/submission.csv")
''')


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    colab = _nb(COLAB_CELLS)
    kaggle = _nb(KAGGLE_CELLS)
    p1 = OUT_DIR / "colab_train_infer_v4.ipynb"
    p2 = OUT_DIR / "kaggle_infer_v4.ipynb"
    p1.write_text(json.dumps(colab, indent=1), encoding="utf-8")
    p2.write_text(json.dumps(kaggle, indent=1), encoding="utf-8")
    print("wrote", p1)
    print("wrote", p2)


if __name__ == "__main__":
    main()
