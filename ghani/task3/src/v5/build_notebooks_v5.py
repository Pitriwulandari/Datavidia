"""Build v5 notebooks:
  notebooks/v5/colab_train_infer_v5.ipynb  (Colab Pro, Drive persistence)
  notebooks/v5/kaggle_infer_v5.ipynb       (zero-retraining inference)

Run:  python build_notebooks_v5.py
"""
from __future__ import annotations

import json
from pathlib import Path

_HERE = Path(__file__).resolve()
SRC_DIR = _HERE.parent.parent                      # ghani/task3/src
OUT_DIR = _HERE.parents[2] / "notebooks" / "v5"

SOURCE_FILES = [
    "common/__init__.py",
    "common/tokenizer.py",
    "common/splits.py",
    "common/metrics.py",
    "common/submission.py",
    "v5/__init__.py",
    "v5/featurizer_v5.py",
    "v5/model_v5.py",
    "v5/dataset_v5.py",
    "v5/train_v5.py",
    "v5/infer_v5.py",
    "v5/test_v5_suite.py",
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


def _materialize_cell(workdir_expr, src_subdir="v5"):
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

COLAB_CELLS.append(r'''# Colab Cell 1 — Mount Drive, GPU/VRAM detect, RUN_NAME config
import os, sys, glob, shutil, json, random
import numpy as np
import torch

SEED = 123
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

CONFIG = "v5_chain"            # <- v5_chain (utama) / v5_base / v5_medium
RUN_NAME = "v5_chain_s123"      # <- ganti sesuai run (mis. v5_chain_l4)
EPOCHS = 50
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("Colab runtime ini tidak punya GPU — pilih T4/A100/L4")
props = torch.cuda.get_device_properties(0)
vram_gb = props.total_memory / 1e9
print("GPU:", props.name, f"VRAM={vram_gb:.1f} GB")

if vram_gb >= 70:        # A100 80GB
    BS, ACCUM, N_WORKERS = 32, 1, 8
elif vram_gb >= 38:      # A100 40GB / L4 48GB-ish
    BS, ACCUM, N_WORKERS = 16, 2, 6
elif vram_gb >= 20:      # L4 24GB
    BS, ACCUM, N_WORKERS = 8, 4, 4
else:                    # T4 16GB
    BS, ACCUM, N_WORKERS = 8, 4, 2
print(f"CONFIG -> BS={BS} ACCUM={ACCUM} EPOCHS={EPOCHS} NUM_WORKERS={N_WORKERS}")

from google.colab import drive
drive.mount('/content/drive')
MODELS_DIR = f"/content/drive/MyDrive/datavidia_task3/models_{RUN_NAME}"
os.makedirs(MODELS_DIR, exist_ok=True)
print("MODELS_DIR (persisten di Drive):", MODELS_DIR)
''')

# Cell 2 = materialize source + fast local copy data from Drive
COLAB_CELLS.append(
    _materialize_cell("'/content/task3_src'") + r'''
# ---- data copy: Drive -> /content/task3_data (fast local) ----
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
# Drive checkpoint/probs path checks (explicit, fail-fast)
V4_DIR = "/content/drive/MyDrive/datavidia_task3/models_v4_base_s42"
for _p in [MODELS_DIR, V4_DIR]:
    print("check dir:", _p, "->", os.path.isdir(_p),
          os.listdir(_p)[:8] if os.path.isdir(_p) else "MISSING")
print("SRC_DATA =", SRC_DATA, "-> DATA_LOCAL =", DATA_LOCAL,
      "| files:", sorted(os.listdir(DATA_LOCAL)))
''')

COLAB_CELLS.append(r'''# Colab Cell 3 — test_v5_suite.py (WAJIB 20/20 PASS sebelum bakar GPU)
import os, sys, subprocess
SRC = "/content/task3_src"
env = dict(os.environ); env["PYTHONUNBUFFERED"] = "1"
cmd = [sys.executable, "-u", os.path.join(SRC, "v5", "test_v5_suite.py")]
print("RUN:", " ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, cwd="/content", env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
assert rc == 0, f"test_v5_suite BELUM 20/20 PASS (rc={rc}) — abort sebelum training!"
print("test_v5_suite: ALL CHECKS PASS")
''')

COLAB_CELLS.append(r'''# Colab Cell 4 — Training v5_chain (live stdout + auto-resume last_v5.pt dari Drive)
import os, sys, subprocess, time
SRC = "/content/task3_src"
train_py = os.path.join(SRC, "v5", "train_v5.py")
MODELS_DIR = f"/content/drive/MyDrive/datavidia_task3/models_{RUN_NAME}"
last = os.path.join(MODELS_DIR, "last_v5.pt")
cmd = [sys.executable, "-u", train_py,
       "--config", CONFIG,
       "--epochs", str(EPOCHS),
       "--batch-size", str(BS),
       "--accum", str(ACCUM),
       "--eval-every", "3",
       "--eval-n-perms", "1",
       "--out-dir", MODELS_DIR,
       "--num-workers", str(N_WORKERS),
       "--max-train-hours", "10.5",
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
assert rc == 0, f"train_v5 failed rc={rc}"
print(f"training done in {(time.time()-t0)/3600:.2f}h ->", MODELS_DIR, flush=True)
''')

COLAB_CELLS.append(r'''# Colab Cell 5 — eval-val + predict-test (n_perms=8, shard+merge) -> Drive
import os, sys, subprocess, glob
SRC = "/content/task3_src"
infer_py = os.path.join(SRC, "v5", "infer_v5.py")
MODELS_DIR = f"/content/drive/MyDrive/datavidia_task3/models_{RUN_NAME}"
ckpt = os.path.join(MODELS_DIR, "best_v5.pt")
if not os.path.exists(ckpt):
    ckpt = os.path.join(MODELS_DIR, "last_v5.pt")
WORK = "/content/work_v5"
os.makedirs(WORK, exist_ok=True)
env = dict(os.environ); env["PYTHONUNBUFFERED"] = "1"

# ---- eval-val ----
for f in glob.glob(os.path.join(WORK, "shard_*_eval.json")):
    os.remove(f)
_mp = os.path.join(MODELS_DIR, f"val_metrics_{RUN_NAME}.json")
_pp = os.path.join(MODELS_DIR, f"val_probs_{RUN_NAME}.json")
cmd = [sys.executable, "-u", infer_py,
       "--checkpoint", ckpt,
       "--eval-val",
       "--n-perms", "8",
       "--shard-idx", "0", "--num-shards", "1",
       "--work-dir", WORK,
       "--data-dir", "/content/task3_data"]
print("RUN eval-val shard:", " ".join(cmd), flush=True)
p1 = subprocess.Popen(cmd, cwd="/content", env=env, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p1.stdout:
    print(line, end="", flush=True)
assert p1.wait() == 0, "eval-val shard failed"
merge_eval = [sys.executable, "-u", infer_py,
              "--merge-shards", WORK, "--eval-val",
              "--out", _mp, "--out-probs", _pp,
              "--data-dir", "/content/task3_data"]
print("RUN merge eval-val:", " ".join(merge_eval), flush=True)
pm1 = subprocess.Popen(merge_eval, cwd="/content", env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in pm1.stdout:
    print(line, end="", flush=True)
assert pm1.wait() == 0, "merge eval-val failed"
assert os.path.exists(_mp) and os.path.exists(_pp), "eval-val output files missing after merge!"
print("VAL METRICS:", open(_mp).read()[:4000])

# ---- predict-test ----
for f in glob.glob(os.path.join(WORK, "shard_*_test.json")):
    os.remove(f)
_csv = os.path.join(MODELS_DIR, f"sub_{RUN_NAME}.csv")
_tp = os.path.join(MODELS_DIR, f"test_probs_{RUN_NAME}.json")
cmd = [sys.executable, "-u", infer_py,
       "--checkpoint", ckpt,
       "--predict-test",
       "--n-perms", "8",
       "--shard-idx", "0", "--num-shards", "1",
       "--work-dir", WORK,
       "--data-dir", "/content/task3_data"]
print("RUN predict-test shard:", " ".join(cmd), flush=True)
p2 = subprocess.Popen(cmd, cwd="/content", env=env, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p2.stdout:
    print(line, end="", flush=True)
assert p2.wait() == 0, "predict-test shard failed"
merge_test = [sys.executable, "-u", infer_py,
              "--merge-shards", WORK, "--predict-test",
              "--out", _csv, "--out-probs", _tp,
              "--data-dir", "/content/task3_data"]
print("RUN merge predict-test:", " ".join(merge_test), flush=True)
pm2 = subprocess.Popen(merge_test, cwd="/content", env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in pm2.stdout:
    print(line, end="", flush=True)
assert pm2.wait() == 0, "merge predict-test failed"
assert os.path.exists(_csv) and os.path.exists(_tp), "predict-test output files missing after merge!"

import hashlib, pandas as _pd
_sha = hashlib.sha256(open(_csv, 'rb').read()).hexdigest()
_df = _pd.read_csv(_csv)
_diff = (_df['pred_1'] != _df['pred_2']).mean()
print("submission ->", _csv)
print("SHA256:", _sha, "| rows:", len(_df),
      "| pred1!=pred2 rate:", round(float(_diff), 4))
for _f in sorted(os.listdir(MODELS_DIR)):
    _p = os.path.join(MODELS_DIR, _f)
    if os.path.isfile(_p):
        print(f"  {_f}: {os.path.getsize(_p)/1e6:.1f} MB")
''')

COLAB_CELLS.append(r'''# Colab Cell 6 — Auto-Ensemble v4_base + v5_chain (weight sweep on val)
# Sweep w in [0,1] step 0.05 via --ensemble-probs --eval-val --sweep-weights,
# banding side-by-side v4 vs v5 vs ensemble, lalu tulis sub_v4_v5_ensemble.csv.
import os, sys, subprocess, json
SRC = "/content/task3_src"
infer_py = os.path.join(SRC, "v5", "infer_v5.py")
V4_DIR = "/content/drive/MyDrive/datavidia_task3/models_v4_base_s42"
V5_DIR = f"/content/drive/MyDrive/datavidia_task3/models_{RUN_NAME}"
V4_VAL = os.path.join(V4_DIR, "val_probs_v4_base_s42.json")
V4_TST = os.path.join(V4_DIR, "test_probs_v4_base_s42.json")
V5_VAL = os.path.join(V5_DIR, f"val_probs_{RUN_NAME}.json")
V5_TST = os.path.join(V5_DIR, f"test_probs_{RUN_NAME}.json")

have_v4 = os.path.exists(V4_VAL) and os.path.exists(V4_TST)
have_v5 = os.path.exists(V5_VAL) and os.path.exists(V5_TST)
print("v4 probs:", have_v4, V4_VAL)
print("v5 probs:", have_v5, V5_VAL)

def _metrics(path):
    try:
        d = json.load(open(path))
        return {k: d.get(k) for k in ("composite", "acc1", "acc2")}
    except Exception as e:
        return {"err": str(e)}

V4_MET = _metrics(os.path.join(V4_DIR, "val_metrics_v4_base_s42.json"))
V5_MET = _metrics(os.path.join(V5_DIR, f"val_metrics_{RUN_NAME}.json"))
print("v4_base val:", V4_MET)
print("v5_chain val:", V5_MET)

if have_v4 and have_v5:
    import hashlib, pandas as _pd
    env = dict(os.environ); env["PYTHONUNBUFFERED"] = "1"
    ens_val = os.path.join(V5_DIR, "val_probs_v4_v5_ensemble.json")
    ens_met = os.path.join(V5_DIR, "val_metrics_v4_v5_ensemble.json")
    # sweep weights on val -> picks best exact composite (live stdout)
    cmd = [sys.executable, "-u", infer_py,
           "--ensemble-probs", V4_VAL, V5_VAL,
           "--eval-val", "--sweep-weights",
           "--out", ens_met, "--out-probs", ens_val,
           "--data-dir", "/content/task3_data"]
    print("RUN sweep+eval:", " ".join(cmd), flush=True)
    ps = subprocess.Popen(cmd, cwd="/content", env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in ps.stdout:
        print(line, end="", flush=True)
    assert ps.wait() == 0, "ensemble eval-val sweep failed"
    ens_d = json.load(open(ens_met))
    assert "weights" in ens_d, f"weights key missing in {ens_met}"
    best_w = ens_d["weights"]
    print("BEST WEIGHTS (v4, v5):", best_w, flush=True)
    ENS_MET = {k: ens_d.get(k) for k in ("composite", "acc1", "acc2")}
    print("ENSEMBLE val (best w):", ENS_MET)

    ens_csv = os.path.join(V5_DIR, "sub_v4_v5_ensemble.csv")
    ens_tp = os.path.join(V5_DIR, "test_probs_v4_v5_ensemble.json")
    cmd = [sys.executable, "-u", infer_py,
           "--ensemble-probs", V4_TST, V5_TST,
           "--ensemble-weights", *[str(x) for x in best_w],
           "--predict-test",
           "--out", ens_csv,
           "--out-probs", ens_tp,
           "--data-dir", "/content/task3_data"]
    print("RUN test ensemble:", " ".join(cmd), flush=True)
    pt = subprocess.Popen(cmd, cwd="/content", env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in pt.stdout:
        print(line, end="", flush=True)
    assert pt.wait() == 0, "test ensemble failed"
    _sha = hashlib.sha256(open(ens_csv, "rb").read()).hexdigest()
    _edf = _pd.read_csv(ens_csv)
    _ediff = (_edf["pred_1"] != _edf["pred_2"]).mean()
    print("ensemble submission ->", ens_csv)
    print("SHA256:", _sha, "| rows:", len(_edf),
          "| pred1!=pred2 rate:", round(float(_ediff), 4))
    print("SIDE-BY-SIDE val composite: v4=", V4_MET.get("composite"),
          " v5=", V5_MET.get("composite"),
          " ensemble=", ENS_MET.get("composite"))
else:
    print("ensemble dilewati — butuh val_probs+test_probs v4 DAN v5 di Drive")
''')

# ============================================================ KAGGLE =====
KAGGLE_CELLS = []

KAGGLE_CELLS.append(r'''# Kaggle Cell 1 — Zero-retraining inference env (GPU detect + ckpt locate)
import os, sys, glob, json, random
import numpy as np
import torch

SEED = 123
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
SHARDS = os.path.join(WORK, "shards_v5")
os.makedirs(SHARDS, exist_ok=True)

# checkpoint v5: cari di input dataset dulu
CKPT = None
for pat in ["/kaggle/input/**/*best_v5.pt", "/kaggle/input/**/*last_v5.pt"]:
    hits = sorted(glob.glob(pat, recursive=True))
    if hits:
        CKPT = hits[0]
        break
if CKPT is None:
    for root, _, files in os.walk("/kaggle/working"):
        for f in files:
            if f in ("best_v5.pt", "last_v5.pt"):
                CKPT = os.path.join(root, f)
                break
        if CKPT:
            break
if CKPT is None:
    raise AssertionError("best_v5.pt/last_v5.pt tidak ditemukan — upload ckpt ke input dataset")
print("CKPT =", CKPT)

# opsional: v4_base probs untuk ensemble (bila user attach dataset v4)
V4_VAL_P = sorted(glob.glob("/kaggle/input/**/val_probs_v4_base_s42.json",
                            recursive=True))
V4_TST_P = sorted(glob.glob("/kaggle/input/**/test_probs_v4_base_s42.json",
                            recursive=True))
print("v4 val probs:", V4_VAL_P[:1], "| v4 test probs:", V4_TST_P[:1])
''')

KAGGLE_CELLS.append(_materialize_cell("'/kaggle/working/task3_src'"))

KAGGLE_CELLS.append(r'''# Kaggle Cell 3 — eval-val v5_chain (zero-retraining, n_perms=8, sharded)
import os, sys, subprocess, glob
import torch

SRC = "/kaggle/working/task3_src"
infer_py = os.path.join(SRC, "v5", "infer_v5.py")
SHARDS_E = "/kaggle/working/shards_v5_eval"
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
    cmd = [sys.executable, "-u", infer_py,
           "--checkpoint", CKPT, "--eval-val",
           "--n-perms", "8",
           "--shard-idx", str(s_), "--num-shards", str(nshards),
           "--work-dir", SHARDS_E,
           "--data-dir", os.environ.get("TASK3_DATA_DIR", ""),
           "--out", "/kaggle/working/val_metrics_v5.json",
           "--out-probs", "/kaggle/working/val_probs_v5.json"]
    print("RUN eval shard", s_, ":", " ".join(cmd))
    procs.append(subprocess.Popen(cmd, cwd="/kaggle/working", env=env))
for pr in procs:
    assert pr.wait() == 0, "eval shard failed"
merge_cmd = [sys.executable, "-u", infer_py, "--merge-shards", SHARDS_E,
             "--eval-val",
             "--out", "/kaggle/working/val_metrics_v5.json",
             "--out-probs", "/kaggle/working/val_probs_v5.json",
             "--data-dir", os.environ.get("TASK3_DATA_DIR", "")]
print("RUN merge:", " ".join(merge_cmd))
subprocess.run(merge_cmd, check=True, cwd="/kaggle/working")
_mp = "/kaggle/working/val_metrics_v5.json"
if os.path.exists(_mp):
    print("VAL METRICS:", open(_mp).read()[:4000])
''')

KAGGLE_CELLS.append(r'''# Kaggle Cell 4 — predict-test v5_chain (n_perms=8, 2-GPU sharded)
import os, sys, subprocess, glob
import torch

SRC = "/kaggle/working/task3_src"
infer_py = os.path.join(SRC, "v5", "infer_v5.py")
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
    cmd = [sys.executable, "-u", infer_py,
           "--checkpoint", CKPT,
           "--predict-test",
           "--n-perms", "8",
           "--shard-idx", str(s),
           "--num-shards", str(nshards),
           "--work-dir", SHARDS,
           "--data-dir", os.environ.get("TASK3_DATA_DIR", ""),
           "--out", "/kaggle/working/sub_v5_task3.csv",
           "--out-probs", "/kaggle/working/test_probs_v5.json"]
    print("RUN shard", s, ":", " ".join(cmd))
    procs.append(subprocess.Popen(cmd, cwd="/kaggle/working", env=env))
for p in procs:
    rc = p.wait()
    assert rc == 0, f"shard failed rc={rc}"

merge_cmd = [sys.executable, "-u", infer_py,
             "--merge-shards", SHARDS,
             "--predict-test",
             "--out", "/kaggle/working/submission.csv",
             "--out-probs", "/kaggle/working/test_probs_v5.json",
             "--data-dir", os.environ.get("TASK3_DATA_DIR", "")]
print("RUN merge:", " ".join(merge_cmd))
subprocess.run(merge_cmd, check=True, cwd="/kaggle/working")
print("submission -> /kaggle/working/submission.csv")
''')

KAGGLE_CELLS.append(r'''# Kaggle Cell 5 (opsional) — ensemble v4_base + v5_chain -> submission_ens.csv
# Hanya jalan bila user attach dataset v4 (val/test probs v4_base_s42).
import os, sys, json, subprocess
if V4_VAL_P and V4_TST_P and os.path.exists("/kaggle/working/test_probs_v5.json"):
    infer_py = "/kaggle/working/task3_src/v5/infer_v5.py"
    best_w = [0.5, 0.5]
    if os.path.exists("/kaggle/working/val_probs_v5.json"):
        cmd2 = [sys.executable, "-u", infer_py,
                "--ensemble-probs", V4_VAL_P[0], "/kaggle/working/val_probs_v5.json",
                "--eval-val", "--sweep-weights",
                "--out", "/kaggle/working/val_metrics_ens.json",
                "--out-probs", "/kaggle/working/val_probs_ens.json",
                "--data-dir", os.environ.get("TASK3_DATA_DIR", "")]
        print("RUN val sweep:", " ".join(cmd2), flush=True)
        subprocess.run(cmd2, check=True, cwd="/kaggle/working")
        ens_m = json.load(open("/kaggle/working/val_metrics_ens.json"))
        best_w = ens_m.get("weights", [0.5, 0.5])
        print("BEST WEIGHTS:", best_w, "| composite:", ens_m.get("composite"), flush=True)
    cmd = [sys.executable, "-u", infer_py,
           "--ensemble-probs", V4_TST_P[0], "/kaggle/working/test_probs_v5.json",
           "--ensemble-weights", *[str(x) for x in best_w],
           "--predict-test",
           "--out", "/kaggle/working/submission_ens.csv",
           "--out-probs", "/kaggle/working/test_probs_ens.json",
           "--data-dir", os.environ.get("TASK3_DATA_DIR", "")]
    print("RUN ensemble:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd="/kaggle/working")
else:
    print("ensemble dilewati — butuh val_probs_v4_base_s42.json + test_probs_v4_base_s42.json di input")
''')


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    colab = _nb(COLAB_CELLS)
    kaggle = _nb(KAGGLE_CELLS)
    p1 = OUT_DIR / "colab_train_infer_v5.ipynb"
    p2 = OUT_DIR / "kaggle_infer_v5.ipynb"
    p1.write_text(json.dumps(colab, indent=1), encoding="utf-8")
    p2.write_text(json.dumps(kaggle, indent=1), encoding="utf-8")
    print("wrote", p1)
    print("wrote", p2)


if __name__ == "__main__":
    main()
