"""Build ghani/task3/notebooks/v3/kaggle_train_infer_v3.ipynb — self-contained.

Run:  python build_kaggle_notebook_v3.py
"""
from __future__ import annotations

import json
from pathlib import Path

_HERE = Path(__file__).resolve()
SRC_DIR = _HERE.parent.parent  # ghani/task3/src
OUT_IPYNB = _HERE.parents[2] / "notebooks" / "v3" / "kaggle_train_infer_v3.ipynb"
OUT_RECOVER_IPYNB = _HERE.parents[2] / "notebooks" / "v3" / "kaggle_recover_infer_v3.ipynb"
OUT_COLAB_IPYNB = _HERE.parents[2] / "notebooks" / "v3" / "colab_train_infer_v3.ipynb"

SOURCE_FILES = [
    "common/__init__.py",
    "common/tokenizer.py",
    "common/splits.py",
    "common/metrics.py",
    "common/submission.py",
    "v3/__init__.py",
    "v3/featurizer_v3.py",
    "v3/model_v3.py",
    "v3/dataset_v3.py",
    "v3/train_v3.py",
    "v3/infer_v3.py",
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
MODELS = os.path.join(WORK, "models_v3")
SHARDS = os.path.join(WORK, "shards_v3")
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
        "for p in [str(SRC), str(SRC / 'v3')]:\n"
        "    if p not in sys.path:\n"
        "        sys.path.insert(0, p)\n"
        "print('materialized', len(_files), 'files ->', SRC)\n"
    )


CELL3 = r'''# Cell 3 — Training v3_base (DDP 2-GPU auto + 6.8h budget + auto-resume)
import os, sys, glob, subprocess
import torch

SRC = "/kaggle/working/task3_src"
train_py = os.path.join(SRC, "v3", "train_v3.py")
MODELS = "/kaggle/working/models_v3"

ngpu = torch.cuda.device_count()
cmd = []
if ngpu >= 2:
    cmd = ["torchrun", "--nproc_per_node=2", train_py]
else:
    cmd = [sys.executable, train_py]
cmd += [
    "--config", "v3_base",
    "--epochs", "30",
    "--batch-size", "8",
    "--accum", "4",
    "--eval-every", "3",
    "--out-dir", MODELS,
    "--max-train-hours", "6.8",
    "--num-workers", "4",
]
resumes = sorted(glob.glob("/kaggle/input/**/*last_v3.pt", recursive=True))
if resumes:
    cmd += ["--resume", resumes[0]]
    print("resuming from", resumes[0])
print("RUN:", " ".join(cmd))
subprocess.run(cmd, check=True, cwd="/kaggle/working")
print("training cell done")
'''


_CELL45_TMPL = r'''# Cell @CELL_NO@ — @TITLE@ (n_perms=8, 2-GPU sharded inference)
import os, sys, subprocess, json, glob
import torch

SRC = "/kaggle/working/task3_src"
infer_py = os.path.join(SRC, "v3", "infer_v3.py")
ckpt = "/kaggle/working/models_v3/best_v3.pt"
if not os.path.exists(ckpt):
    ckpt = "/kaggle/working/models_v3/last_v3.pt"
SHARDS = "/kaggle/working/shards_v3"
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
           "--n-perms", "8",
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
    "/kaggle/working/val_metrics_v3.json",
    "/kaggle/working/val_probs_v3.json",
    '''with open("/kaggle/working/val_metrics_v3.json") as f:
    print(json.dumps(json.load(f), indent=2)[:4000])''',
)

CELL5 = _cell45(
    5, "Test Prediction & Submission Validation", "test", "predict-test", "[]",
    "/kaggle/working/sub_v3_task3.csv",
    "/kaggle/working/test_probs_v3.json",
    '''import hashlib, pandas as pd
sha = hashlib.sha256(open("/kaggle/working/sub_v3_task3.csv","rb").read()).hexdigest()
print("submission sha256:", sha)
df = pd.read_csv("/kaggle/working/sub_v3_task3.csv")
print(df.head()); print("rows:", len(df))
for p in ["models_v3/best_v3.pt","models_v3/last_v3.pt","val_metrics_v3.json",
          "val_probs_v3.json","sub_v3_task3.csv","test_probs_v3.json"]:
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

# Auto-detect best_v3.pt (fallback last_v3.pt) from attached notebook output under /kaggle/input/
best_cands = sorted(glob.glob("/kaggle/input/**/best_v3.pt", recursive=True))
last_cands = sorted(glob.glob("/kaggle/input/**/last_v3.pt", recursive=True))
CKPT_PATH = best_cands[0] if best_cands else (last_cands[0] if last_cands else None)
if CKPT_PATH is None:
    for p in ["/kaggle/working/models_v3/best_v3.pt", "/kaggle/working/models_v3/last_v3.pt"]:
        if os.path.exists(p):
            CKPT_PATH = p
            break
assert CKPT_PATH, (
    "best_v3.pt / last_v3.pt tidak ditemukan! "
    "Di panel kanan Input -> klik '+ Add Input' -> 'Your Work' -> pilih notebookNOTEBOOK_ID_V3!"
)
os.environ["TASK3_V3_CKPT"] = CKPT_PATH
print("CKPT_PATH =", CKPT_PATH)

eval_shards = sorted(glob.glob("/kaggle/input/**/shard_*_eval.json", recursive=True))
print("Existing eval shards found:", eval_shards)

WORK = "/kaggle/working"
SHARDS = os.path.join(WORK, "shards_v3")
os.makedirs(SHARDS, exist_ok=True)
'''

RECOVER_CELL3 = r'''# Cell 3 — Instant CV Merge from Existing Eval Shards (fallback: 2-GPU eval-val)
import os, sys, glob, shutil, subprocess, json
import torch

SRC = "/kaggle/working/task3_src"
infer_py = os.path.join(SRC, "v3", "infer_v3.py")
SHARDS = "/kaggle/working/shards_v3"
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
    ckpt = os.environ["TASK3_V3_CKPT"]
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
               "--n-perms", "8",
               "--shard-idx", str(s), "--num-shards", str(nshards),
               "--work-dir", SHARDS,
               "--data-dir", os.environ["TASK3_DATA_DIR"]]
        procs.append(subprocess.Popen(cmd, cwd="/kaggle/working", env=env))
    for p in procs:
        assert p.wait() == 0, "eval shard failed"

merge_cmd = [sys.executable, infer_py,
             "--merge-shards", SHARDS,
             "--eval-val",
             "--out", "/kaggle/working/val_metrics_v3.json",
             "--out-probs", "/kaggle/working/val_probs_v3.json",
             "--data-dir", os.environ["TASK3_DATA_DIR"]]
print("RUN merge:", " ".join(merge_cmd))
subprocess.run(merge_cmd, check=True, cwd="/kaggle/working")
with open("/kaggle/working/val_metrics_v3.json") as f:
    print("=== FULL VAL_METRICS_V3.JSON ===")
    print(json.dumps(json.load(f), indent=2))
'''

RECOVER_CELL4 = r'''# Cell 4 — Test Prediction & Submission Validation (2-GPU sharded, n_perms=8)
import os, sys, subprocess, json, glob, hashlib
import torch, pandas as pd

SRC = "/kaggle/working/task3_src"
infer_py = os.path.join(SRC, "v3", "infer_v3.py")
ckpt = os.environ["TASK3_V3_CKPT"]
SHARDS = "/kaggle/working/shards_v3"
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
           "--n-perms", "8",
           "--shard-idx", str(s),
           "--num-shards", str(nshards),
           "--work-dir", SHARDS,
           "--data-dir", os.environ["TASK3_DATA_DIR"]]
    print("RUN shard", s, ":", " ".join(cmd))
    procs.append(subprocess.Popen(cmd, cwd="/kaggle/working", env=env))
for p in procs:
    rc = p.wait()
    assert rc == 0, f"shard process failed rc={rc}"

out_csv = "/kaggle/working/sub_v3_task3.csv"
out_probs = "/kaggle/working/test_probs_v3.json"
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
for p in ["val_metrics_v3.json", "val_probs_v3.json", "sub_v3_task3.csv", "test_probs_v3.json"]:
    fp = os.path.join("/kaggle/working", p)
    print(" ", p, os.path.getsize(fp) if os.path.exists(fp) else "MISSING")
'''


# ============================================================ COLAB PRO ====
COLAB_CELL1 = r'''# Colab Cell 1 — Mount Google Drive 5TB + Auto-Detect GPU/VRAM + Fast Local Data Copy
import os, sys, glob, json, random, shutil, subprocess
import numpy as np
import torch

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())

from google.colab import drive
drive.mount("/content/drive")

if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / 1e9
    print("GPU:", props.name, f"VRAM={vram_gb:.1f} GB",
          "| cc:", props.major, props.minor)
    if vram_gb >= 38:      # A100 40/80GB
        BS, ACCUM, EPOCHS, N_WORKERS = 32, 2, 36, 4
    elif vram_gb >= 20:    # L4 24GB
        BS, ACCUM, EPOCHS, N_WORKERS = 16, 4, 36, 4
    else:                  # T4 / V100 fallback
        BS, ACCUM, EPOCHS, N_WORKERS = 8, 8, 30, 2
    print(f"CONFIG -> BS={BS} ACCUM={ACCUM} EPOCHS={EPOCHS} NUM_WORKERS={N_WORKERS}")
else:
    raise AssertionError("No GPU detected — Colab Pro butuh GPU (A100/L4/T4)")

# --- locate data: prefer Drive folder, fallback /content ---
CANDIDATES = [
    "/content/drive/MyDrive/datavidia_task3/data",
    "/content/drive/MyDrive/Task-3-Datavidia-11.0",
    "/content/data",
    "/content",
]
RAW_DATA_DIR = None
for base in CANDIDATES:
    if not os.path.exists(base):
        continue
    for root, dirs, files in os.walk(base):
        if "train.csv" in files and "test.csv" in files:
            RAW_DATA_DIR = root
            break
    if RAW_DATA_DIR:
        break
if RAW_DATA_DIR is None:
    raise AssertionError(
        "train.csv/test.csv tidak ditemukan! Letakkan dataset Task-3 di "
        "Google Drive pada folder: MyDrive/datavidia_task3/data/ "
        "(upload train.csv, test.csv, sample_submission.csv di sana).")

# Copy dataset (~44 MB) ke local SSD /content/task3_data agar I/O cepat (hindari Drive FUSE bottleneck)
DATA_DIR = "/content/task3_data"
os.makedirs(DATA_DIR, exist_ok=True)
for fname in ["train.csv", "test.csv", "sample_submission.csv"]:
    src_f = os.path.join(RAW_DATA_DIR, fname)
    dst_f = os.path.join(DATA_DIR, fname)
    if os.path.exists(src_f) and (not os.path.exists(dst_f) or os.path.getsize(dst_f) != os.path.getsize(src_f)):
        shutil.copy2(src_f, dst_f)
os.environ["TASK3_DATA_DIR"] = DATA_DIR
print("RAW_DATA_DIR =", RAW_DATA_DIR)
print("DATA_DIR (local fast SSD) =", DATA_DIR)

MODELS_DIR = "/content/drive/MyDrive/datavidia_task3/models_v3"
os.makedirs(MODELS_DIR, exist_ok=True)
WORK = "/content/task3_work"
SRC = "/content/task3_src"
os.makedirs(WORK, exist_ok=True)
print("MODELS_DIR (persisten di Drive):", MODELS_DIR)
'''

COLAB_CELL2 = r'''# Colab Cell 2 — Materialize common/ + v3/ (0 drift) + TASK3_DATA_DIR
import json, os, sys
from pathlib import Path

_files = json.loads(@PAYLOAD@)
SRC = Path("/content/task3_src")
for rel, content in _files.items():
    fp = SRC / rel
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(content, encoding="utf-8")
for pp in [str(SRC), str(SRC / "v3")]:
    if pp not in sys.path:
        sys.path.insert(0, pp)
if not os.environ.get("TASK3_DATA_DIR") and os.path.exists("/content/task3_data/train.csv"):
    os.environ["TASK3_DATA_DIR"] = "/content/task3_data"
print("materialized", len(_files), "files ->", SRC, "| TASK3_DATA_DIR =", os.environ.get("TASK3_DATA_DIR"))
'''

COLAB_CELL3 = r'''# Colab Cell 3 — Training v3_base (1 GPU, Live Output Stream, Auto-Resume dari Drive)
import os, sys, subprocess
import torch

train_py = "/content/task3_src/v3/train_v3.py"
MODELS_DIR = "/content/drive/MyDrive/datavidia_task3/models_v3"
vram = torch.cuda.get_device_properties(0).total_memory / 1e9
if vram >= 38:
    BS, ACCUM, EPOCHS, N_WORKERS = 32, 2, 36, 4
elif vram >= 20:
    BS, ACCUM, EPOCHS, N_WORKERS = 16, 4, 36, 4
else:
    BS, ACCUM, EPOCHS, N_WORKERS = 8, 8, 30, 2

cmd = [sys.executable, "-u", train_py,
       "--config", "v3_base",
       "--epochs", str(EPOCHS),
       "--batch-size", str(BS),
       "--accum", str(ACCUM),
       "--eval-every", "3",
       "--eval-n-perms", "1",
       "--out-dir", MODELS_DIR,
       "--max-train-hours", "11.0",
       "--num-workers", str(N_WORKERS)]
last = os.path.join(MODELS_DIR, "last_v3.pt")
if os.path.exists(last):
    cmd += ["--resume", last]
    print("auto-resume:", last)
print("RUN:", " ".join(cmd), flush=True)

env = dict(os.environ)
env["PYTHONUNBUFFERED"] = "1"
proc = subprocess.Popen(cmd, cwd="/content", env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
assert rc == 0, f"train_v3 failed rc={rc}"
print("training done ->", MODELS_DIR)
'''

COLAB_CELL45_TMPL = r'''# Colab Cell @N@ — @TITLE@ (n_perms=8, single-GPU batched TTA + merge ke Drive)
import os, sys, subprocess, json, glob, hashlib
import pandas as pd

infer_py = "/content/task3_src/v3/infer_v3.py"
MODELS_DIR = "/content/drive/MyDrive/datavidia_task3/models_v3"
WORK = "/content/task3_work"
os.makedirs(WORK, exist_ok=True)
for old in glob.glob(os.path.join(WORK, "shard_*_@SUFFIX@.json")):
    os.remove(old)

ckpt = os.path.join(MODELS_DIR, "best_v3.pt")
if not os.path.exists(ckpt):
    ckpt = os.path.join(MODELS_DIR, "last_v3.pt")
assert os.path.exists(ckpt), "checkpoint tidak ditemukan di Drive!"
print("ckpt =", ckpt, flush=True)

env = dict(os.environ)
env["PYTHONUNBUFFERED"] = "1"
mode_flag = "--@MODE@"
cmd = [sys.executable, "-u", infer_py,
       "--checkpoint", ckpt,
       mode_flag,
       "--n-perms", "8",
       "--shard-idx", "0",
       "--num-shards", "1",
       "--work-dir", WORK,
       "--data-dir", os.environ["TASK3_DATA_DIR"]] + @EXTRA@
print("RUN:", " ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, cwd="/content", env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end="", flush=True)
assert proc.wait() == 0, "infer_v3 shard 0 failed"

merge_cmd = [sys.executable, "-u", infer_py,
             "--merge-shards", WORK,
             mode_flag,
             "--out", "@OUT_PATH@",
             "--out-probs", "@OUT_PROBS@",
             "--data-dir", os.environ["TASK3_DATA_DIR"]]
print("RUN merge:", " ".join(merge_cmd), flush=True)
proc2 = subprocess.Popen(merge_cmd, cwd="/content", env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc2.stdout:
    print(line, end="", flush=True)
assert proc2.wait() == 0, "infer_v3 merge-shards failed"
@TAIL@
'''

COLAB_CELL4 = (COLAB_CELL45_TMPL
    .replace("@N@", "4").replace("@TITLE@", "Full Validation").replace("@SUFFIX@", "eval")
    .replace("@MODE@", "eval-val").replace("@EXTRA@", "[]")
    .replace("@OUT_PATH@", "/content/drive/MyDrive/datavidia_task3/models_v3/val_metrics_v3.json")
    .replace("@OUT_PROBS@", "/content/drive/MyDrive/datavidia_task3/models_v3/val_probs_v3.json")
    .replace("@TAIL@", """with open("/content/drive/MyDrive/datavidia_task3/models_v3/val_metrics_v3.json") as f:
    print(json.dumps(json.load(f), indent=2)[:4000])"""))

COLAB_CELL5 = (COLAB_CELL45_TMPL
    .replace("@N@", "5").replace("@TITLE@", "Test Prediction & Submission").replace("@SUFFIX@", "test")
    .replace("@MODE@", "predict-test").replace("@EXTRA@", "[]")
    .replace("@OUT_PATH@", "/content/drive/MyDrive/datavidia_task3/models_v3/sub_v3_task3.csv")
    .replace("@OUT_PROBS@", "/content/drive/MyDrive/datavidia_task3/models_v3/test_probs_v3.json")
    .replace("@TAIL@", """sub_path = "/content/drive/MyDrive/datavidia_task3/models_v3/sub_v3_task3.csv"
sha = hashlib.sha256(open(sub_path, "rb").read()).hexdigest()
print("submission sha256:", sha)
df = pd.read_csv(sub_path)
print(df.head()); print("rows:", len(df),
      "| pred1!=pred2:", (df.pred_1 != df.pred_2).mean())
for p in ["best_v3.pt", "last_v3.pt", "val_metrics_v3.json",
          "val_probs_v3.json", "sub_v3_task3.csv", "test_probs_v3.json"]:
    fp = os.path.join(MODELS_DIR, p)
    print(" ", p, os.path.getsize(fp) if os.path.exists(fp) else "MISSING")"""))


def _colab_cell2():
    files = {}
    for rel in SOURCE_FILES:
        files[rel] = (SRC_DIR / rel).read_text(encoding="utf-8")
    payload = json.dumps(json.dumps(files))
    return COLAB_CELL2.replace("@PAYLOAD@", payload)


def build_colab() -> dict:
    return {
        "cells": [
            _code_cell(COLAB_CELL1),
            _code_cell(_colab_cell2()),
            _code_cell(COLAB_CELL3),
            _code_cell(COLAB_CELL4),
            _code_cell(COLAB_CELL5),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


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
    nb_col = build_colab()
    OUT_COLAB_IPYNB.write_text(json.dumps(nb_col, indent=1), encoding="utf-8")
    print(f"wrote {OUT_COLAB_IPYNB}")


if __name__ == "__main__":
    main()
