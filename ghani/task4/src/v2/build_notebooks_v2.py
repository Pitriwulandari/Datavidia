"""Build Task-4 v2 Kaggle notebooks (0-drift embedded sources).

Generates inside ghani/task4/notebooks/v2/:
  1. kaggle_diag_v1_to_v11.ipynb    (Stage 1 diagnostic + v1.1 sub)
  2. kaggle_train_v2_ade.ipynb       (Stage 2 Track-A: 5-fold ADE20K + test sub)
  3. kaggle_train_v2_coco.ipynb      (Stage 2 Track-B: 5-fold COCO)
  4. kaggle_ensemble_v2_pseudo.ipynb (10-model ensemble + Stage-3 pseudo export)
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent          # src/v2
TASK4 = HERE.parents[1]                          # ghani/task4
SRC = TASK4 / "src"
OUT = TASK4 / "notebooks" / "v2"

V1_FILES = ["__init__.py", "augment_v1.py", "cache_v1.py", "dataset_v1.py",
            "train_v1.py", "infer_v1.py"]


def _rel(p):
    return p.relative_to(TASK4.parents[1]).as_posix()


def _sources():
    files = {}
    for p in sorted((SRC / "common").glob("*.py")):
        if p.name.startswith("build_"):
            continue
        files[_rel(p)] = p.read_text(encoding="utf8")
    for name in V1_FILES:
        p = SRC / "v1" / name
        files[_rel(p)] = p.read_text(encoding="utf8")
    for p in sorted((SRC / "v2").glob("*.py")):
        if p.name.startswith("build_"):
            continue
        files[_rel(p)] = p.read_text(encoding="utf8")
    p = SRC / "v0" / "test_task4_common.py"
    if p.exists():
        files[_rel(p)] = p.read_text(encoding="utf8")
    return [(rel, c) for rel, c in files.items()]


def _md(text):
    return {"cell_type": "markdown", "metadata": {},
            "source": text.strip().splitlines(keepends=True)}


def _code(text):
    return {"cell_type": "code", "metadata": {},
            "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


def _materialize_cell(sources, workdir="/kaggle/working/task4_src"):
    lines = [
        "# ---- materialize embedded sources (0-drift) ----",
        "import os, textwrap",
        f"ROOT = r'{workdir}'",
        "FILES = {",
    ]
    for rel, content in sources:
        lines.append(f"    {json.dumps(rel)}: {json.dumps(content)},")
    lines += [
        "}",
        "for rel, content in FILES.items():",
        "    p = os.path.join(ROOT, rel.replace('/', os.sep))",
        "    os.makedirs(os.path.dirname(p), exist_ok=True)",
        "    with open(p, 'w', encoding='utf-8', newline='') as f:",
        "        f.write(content)",
        "print('materialized', len(FILES), 'files ->', ROOT)",
        "import sys",
        "for sub in ('', 'common', 'v1', 'v2'):",
        "    d = os.path.join(ROOT, 'ghani/task4/src', sub) if sub else "
        "os.path.join(ROOT, 'ghani/task4/src')",
        "    if os.path.isdir(d) and d not in sys.path:",
        "        sys.path.insert(0, d)",
        "os.chdir(ROOT)",
    ]
    return "\n".join(lines)


def _wrap_nb(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _train_discover_cell():
    return _code("""# Cell 1 — environment + dataset discovery (symlink-safe)
import os, sys, pathlib, subprocess
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total',
                      '--format=csv'], capture_output=True, text=True).stdout)
DATA_DIR, PREBUILT_CACHE_DIR = None, None
seen = set()
for root, dirs, files in os.walk('/kaggle/input', followlinks=True):
    rp = os.path.realpath(root)
    if rp in seen:
        dirs[:] = []
        continue
    seen.add(rp)
    rd = pathlib.Path(root)
    if 'manifest.json' in files and PREBUILT_CACHE_DIR is None:
        if sum(1 for n in files if n.endswith('.npz')) >= 300:
            PREBUILT_CACHE_DIR = str(rd)
    if 'annotation.csv' in files and DATA_DIR is None:
        d = rd.parent if rd.name == 'train' else rd
        if ((d/'train'/'images').exists() or (d/'images').exists()
                or (d/'test'/'images').exists()):
            DATA_DIR = str(d)
print('DATA_DIR          =', DATA_DIR)
print('PREBUILT_CACHE_DIR=', PREBUILT_CACHE_DIR)
assert DATA_DIR, 'Task-4 dataset not found under /kaggle/input'
os.environ['TASK4_DATA_DIR'] = DATA_DIR
import transformers, torch
print('transformers', transformers.__version__, 'torch', torch.__version__,
      'cuda', torch.cuda.is_available(), torch.cuda.device_count())""")


def _gate_cell(run_train_gate=True):
    extra = ("\nassert run_live([sys.executable, '-u',\n"
             "    'ghani/task4/src/v2/test_v2_train_suite.py']) == 0, "
             "'test_v2_train_suite FAILED'") if run_train_gate else ""
    return _code(f"""# Cell 2 — verification gate (abort on any failure)
import subprocess, sys, os
os.environ.setdefault('TASK4_DATA_DIR', DATA_DIR)
def run_live(cmd):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end='', flush=True)
    return p.wait()
assert run_live([sys.executable, '-u',
    'ghani/task4/src/v0/test_task4_common.py']) == 0, 'test_task4_common FAILED'
assert run_live([sys.executable, '-u',
    'ghani/task4/src/v2/test_v2_suite.py']) == 0, 'test_v2_suite FAILED'{extra}
print('ALL TESTS PASS — proceeding')""")


def _cache_cell():
    return _code("""# Cell 3 — build compressed cache (~2.5 min, skip if present)
import subprocess, sys, os, pathlib
CACHE_DIR = PREBUILT_CACHE_DIR or '/kaggle/working/cache_v1_1280'
if not (pathlib.Path(CACHE_DIR) / 'manifest.json').exists():
    assert run_live([sys.executable, '-u',
        'ghani/task4/src/v1/cache_v1.py',
        '--data-dir', DATA_DIR, '--out-dir', CACHE_DIR,
        '--max-side', '1280', '--workers', '8']) == 0, 'cache build FAILED'
print('cache ready ->', CACHE_DIR)""")


def _sub_stats_code(sub_expr):
    return f"""import hashlib, json as _json, pandas as _pd
_df = _pd.read_csv({sub_expr})
_cls = {{1: 0, 2: 0, 3: 0, 4: 0}}
_empty = 0
_tot = 0
for _s in _df['segments']:
    _lst = _json.loads(_s) if isinstance(_s, str) else []
    if not _lst:
        _empty += 1
    _tot += len(_lst)
    for _g in _lst:
        _c = int(_g.get('category_id', 0))
        if _c in _cls:
            _cls[_c] += 1
with open({sub_expr}, 'rb') as _fh:
    _sha = hashlib.sha256(_fh.read()).hexdigest()
print('SUB STATS:', {{'rows': len(_df), 'empty_rows': _empty,
      'total_segs': _tot, 'per_class': _cls, 'sha256': _sha}})"""


# ------------------------------------------------ Notebook 1: diag v1 -> v1.1
def build_diag_nb(sources):
    cells = []
    cells.append(_md("""# Task-4 v2 Stage-0/1 — v1 diagnostic + v1.1 ablated submission

Fast inference engine (`src/v2/infer_v2.py`) + deterministic 6-bucket
corrupted-val benchmark (`src/v2/corrupt_val_v2.py`). Uses the SAVED
`best_v1_fold*.pt` checkpoints — ZERO retraining.

Pipeline: discover data+ckpts -> materialize -> self-test gate ->
build cache -> `--mode diag-v1` (6 buckets x Ablations A/B/C/D on 2xT4)
-> `--mode test` -> `submission_v1_1.csv`.

Pure vision. No VLM/LLM/external data."""))

    cells.append(_code("""# Cell 1 — environment + dataset + v1 artifact discovery
import os, sys, json, pathlib, subprocess
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total',
                      '--format=csv'], capture_output=True, text=True).stdout)
DATA_DIR, CKPT_DIR, POSTPROC_V1, PREBUILT_CACHE_DIR = None, None, None, None
seen = set()
for root, dirs, files in os.walk('/kaggle/input', followlinks=True):
    rp = os.path.realpath(root)
    if rp in seen:
        dirs[:] = []
        continue
    seen.add(rp)
    rd = pathlib.Path(root)
    if 'manifest.json' in files and PREBUILT_CACHE_DIR is None:
        if sum(1 for n in files if n.endswith('.npz')) >= 300:
            PREBUILT_CACHE_DIR = str(rd)
    for f in files:
        if f.startswith('best_v1_fold') and f.endswith('.pt'):
            root_d = rd.parent if rd.name.startswith('fold') else rd
            if CKPT_DIR is None or len(list(root_d.rglob('best_v1_fold*.pt'))) \\
                    > len(list(pathlib.Path(CKPT_DIR).rglob('best_v1_fold*.pt'))):
                CKPT_DIR = str(root_d)
        elif f == 'postproc_v1.json' and POSTPROC_V1 is None:
            POSTPROC_V1 = str(rd / f)
    if 'annotation.csv' in files:
        d = rd.parent if rd.name == 'train' else rd
        if ((d/'train'/'images').exists() or (d/'images').exists()
                or (d/'test'/'images').exists()):
            DATA_DIR = str(d)
if CKPT_DIR is None or POSTPROC_V1 is None:
    import zipfile
    seen2 = set()
    for root, dirs, files in os.walk('/kaggle/input', followlinks=True):
        rp = os.path.realpath(root)
        if rp in seen2:
            dirs[:] = []
            continue
        seen2.add(rp)
        for f in files:
            if f == 'v1_artifacts.zip':
                zpath = os.path.join(root, f)
                dst = '/kaggle/working/v1_artifacts_extracted'
                os.makedirs(dst, exist_ok=True)
                with zipfile.ZipFile(zpath) as z:
                    z.extractall(dst)
                CKPT_DIR = CKPT_DIR or dst
                for p in pathlib.Path(dst).rglob('postproc_v1.json'):
                    POSTPROC_V1 = POSTPROC_V1 or str(p)
                for p in pathlib.Path(dst).rglob('best_v1_fold*.pt'):
                    CKPT_DIR = str(p.parent.parent
                                   if p.parent.name.startswith('fold')
                                   else p.parent)
                    break
print('DATA_DIR          =', DATA_DIR)
print('CKPT_DIR          =', CKPT_DIR)
print('POSTPROC_V1       =', POSTPROC_V1)
print('PREBUILT_CACHE_DIR=', PREBUILT_CACHE_DIR)
assert DATA_DIR and CKPT_DIR, ('Task-4 dataset or v1 checkpoints not '
                               'found under /kaggle/input')
os.environ['TASK4_DATA_DIR'] = DATA_DIR
import transformers, torch
print('transformers', transformers.__version__, 'torch', torch.__version__,
      'cuda', torch.cuda.is_available(), torch.cuda.device_count())"""))

    cells.append(_code(_materialize_cell(sources)))
    cells.append(_gate_cell(run_train_gate=False))
    cells.append(_cache_cell())

    cells.append(_code("""# Cell 4 — diag-v1: 6-bucket benchmark + Ablations A/B/C/D (2xT4)
import subprocess, sys, os, time
RES_DIR = '/kaggle/working/results_v1_1'
PP = POSTPROC_V1 or os.path.join(RES_DIR, 'postproc_v1.json')
cmd = [sys.executable, '-u',
       'ghani/task4/src/v2/infer_v2.py', '--mode', 'diag-v1',
       '--parallel-gpus', '--n-gpus', '2',
       '--folds', '0', '1', '--tta-mode', 'rot4',
       '--ckpt-dir', CKPT_DIR, '--data-dir', DATA_DIR,
       '--cache-dir', CACHE_DIR, '--out-dir', RES_DIR,
       '--postproc', PP, '--img-size', '896', '--work-max-side', '640']
print('RUN:', ' '.join(cmd))
t0 = time.time()
rc = run_live(cmd)
print('diag rc =', rc, 'elapsed', round(time.time() - t0, 1), 's')
assert rc == 0, 'diag-v1 FAILED'
pp11_path = os.path.join(RES_DIR, 'postproc_v1_1.json')
assert os.path.exists(pp11_path), 'postproc_v1_1.json missing'
print('postproc_v1_1.json:', open(pp11_path).read())"""))

    cells.append(_code("""# Cell 5 — test inference with winning v1.1 recipe -> submission
import subprocess, sys, os, shutil, zipfile, pathlib, time
RES_DIR = '/kaggle/working/results_v1_1'
PP11 = os.path.join(RES_DIR, 'postproc_v1_1.json')
cmd = [sys.executable, '-u',
       'ghani/task4/src/v2/infer_v2.py', '--mode', 'test',
       '--parallel-gpus', '--n-gpus', '2',
       '--folds', '0', '1', '--tta-mode', 'rot4',
       '--ckpt-dir', CKPT_DIR, '--data-dir', DATA_DIR,
       '--out-dir', RES_DIR, '--postproc', PP11, '--img-size', '896']
print('RUN:', ' '.join(cmd))
t0 = time.time()
rc = run_live(cmd)
print('test rc =', rc, 'elapsed', round(time.time() - t0, 1), 's')
assert rc == 0, 'test inference FAILED'
sub = os.path.join(RES_DIR, 'submission_v1_1.csv')
assert os.path.exists(sub), 'submission_v1_1.csv missing'
shutil.copy(sub, '/kaggle/working/submission.csv')
""" + _sub_stats_code("'/kaggle/working/submission.csv'") + """
with zipfile.ZipFile('/kaggle/working/v1_1_results.zip', 'w',
                     zipfile.ZIP_DEFLATED) as z:
    for name in ('postproc_v1_1.json', 'diag_v1_buckets.json',
                 'submission_v1_1.csv'):
        fp = pathlib.Path(RES_DIR) / name
        if fp.exists():
            z.write(fp, name)"""))
    return _wrap_nb(cells)


# ----------------------------------------- Notebooks 2 & 3: train v2 ADE/COCO
def build_train_v2_nb(sources, arch, with_test_sub=True):
    tag = f"v2_{arch}"
    cells = []
    cells.append(_md(f"""# Task-4 Stage-2 Training ({arch.upper()}) — Mask2Former Swin-L (200q)

Trains 5-fold `facebook/mask2former-swin-large-{arch}-panoptic` (`num_labels=4`)
on `2xT4` with domain-matched stacked corruptions (`augment_v2`), LSJ zoom-crop,
CutMix + Mosaic, `mask_lab_size=448`, CPU EMA (`0.995`), and composite OOD+clean
validation selection. Keep **Internet ON** so HuggingFace fetches pretrained weights.
Pure vision. No VLM/LLM/external labeled data."""))

    cells.append(_train_discover_cell())
    cells.append(_code(_materialize_cell(sources)))
    cells.append(_gate_cell(run_train_gate=True))
    cells.append(_cache_cell())

    cells.append(_code(f"""# Cell 4 — train 5-fold {arch.upper()} on 2xT4
import sys, time
MODEL_DIR = '/kaggle/working/models_{tag}'
cmd = [sys.executable, '-u', 'ghani/task4/src/v2/train_v2.py',
       '--arch', '{arch}', '--folds', '0', '1', '2', '3', '4',
       '--parallel-gpus', '--n-gpus', '2',
       '--data-dir', DATA_DIR, '--cache-dir', CACHE_DIR,
       '--out-dir', MODEL_DIR,
       '--epochs', '26', '--img-size', '896', '--mask-lab-size', '448',
       '--batch-size', '1', '--accum-steps', '4',
       '--lr-backbone', '2e-5', '--lr-head', '1.5e-4',
       '--ema-decay', '0.995', '--mosaic-p', '0.22', '--cutmix-p', '0.18',
       '--warmup-epochs', '3', '--eval-every', '4',
       '--grad-checkpoint', '--drop-last-at-end',
       '--max-train-hours', '2.5']
print('RUN:', ' '.join(cmd))
t0 = time.time()
rc = run_live(cmd)
print('train rc =', rc, 'elapsed', round(time.time() - t0, 1), 's')
assert rc == 0, 'train_v2 FAILED'"""))

    cells.append(_code(f"""# Cell 5 — fast 2-bucket 5-fold OOF (B0_clean + B5_stacked)
import sys, os, time
RES_DIR = '/kaggle/working/results_{tag}'
PP_OUT = os.path.join(RES_DIR, 'postproc_{tag}.json')
cmd = [sys.executable, '-u', 'ghani/task4/src/v2/infer_v2.py',
       '--mode', 'diag-v2', '--parallel-gpus', '--n-gpus', '2',
       '--folds', '0', '1', '2', '3', '4',
       '--buckets', 'B0_clean', 'B5_stacked',
       '--tta-mode', 'rot4',
       '--ckpt-dir', MODEL_DIR, '--data-dir', DATA_DIR,
       '--cache-dir', CACHE_DIR, '--out-dir', RES_DIR,
       '--out-postproc', PP_OUT, '--img-size', '896', '--work-max-side', '640']
print('RUN:', ' '.join(cmd))
t0 = time.time()
rc = run_live(cmd)
print('diag-v2 rc =', rc, 'elapsed', round(time.time() - t0, 1), 's')
assert rc == 0 and os.path.exists(PP_OUT), 'diag-v2 FAILED'
print('postproc:', open(PP_OUT).read())"""))

    if with_test_sub:
        cells.append(_code(f"""# Cell 6 — 5-fold test inference -> submission_{tag}.csv
import sys, os, shutil, zipfile, pathlib, time
SUB_PATH = os.path.join(RES_DIR, 'submission_{tag}.csv')
cmd = [sys.executable, '-u', 'ghani/task4/src/v2/infer_v2.py',
       '--mode', 'test', '--parallel-gpus', '--n-gpus', '2',
       '--folds', '0', '1', '2', '3', '4', '--tta-mode', 'rot4',
       '--ckpt-dir', MODEL_DIR, '--data-dir', DATA_DIR,
       '--out-dir', RES_DIR, '--postproc', PP_OUT,
       '--out-csv', SUB_PATH, '--img-size', '896']
print('RUN:', ' '.join(cmd))
t0 = time.time()
rc = run_live(cmd)
print('test rc =', rc, 'elapsed', round(time.time() - t0, 1), 's')
assert rc == 0 and os.path.exists(SUB_PATH), 'test inference FAILED'
shutil.copy(SUB_PATH, '/kaggle/working/submission.csv')
""" + _sub_stats_code("'/kaggle/working/submission.csv'") + f"""
with zipfile.ZipFile('/kaggle/working/{tag}_results.zip', 'w',
                     zipfile.ZIP_DEFLATED) as z:
    for name in ('postproc_{tag}.json', 'diag_v2_buckets.json',
                 'submission_{tag}.csv'):
        fp = pathlib.Path(RES_DIR) / name
        if fp.exists():
            z.write(fp, name)
print('artifacts -> /kaggle/working/{tag}_results.zip')"""))
    else:
        cells.append(_code(f"""# Cell 6 — package COCO OOF results (ensemble runs full 10-model sub)
import os, zipfile, pathlib
with zipfile.ZipFile('/kaggle/working/{tag}_results.zip', 'w',
                     zipfile.ZIP_DEFLATED) as z:
    for name in ('postproc_{tag}.json', 'diag_v2_buckets.json'):
        fp = pathlib.Path(RES_DIR) / name
        if fp.exists():
            z.write(fp, name)
print('packaged /kaggle/working/{tag}_results.zip')"""))
    return _wrap_nb(cells)


# ------------------------------------ Notebook 4: 10-model ensemble + pseudo
def build_ensemble_pseudo_nb(sources):
    cells = []
    cells.append(_md("""# Task-4 Stage-2/3 Ensemble — 10-Model ADE+COCO + Pseudo-Label Export

Attach: Task-4 competition dataset + `kaggle_train_v2_ade` output + `kaggle_train_v2_coco` output.
1. Cross-architecture 3-fold x 2-bucket OOF (`B0_clean` + `B5_stacked`, folds 0..2, ADE+COCO) -> `postproc_v2_ens.json`
2. Full 10-model (`5 ADE + 5 COCO`) ensemble test inference (`rot4 + denoise + clahe + colornorm + smart quadrant`)
   -> `submission_v2_ens.csv` + `/kaggle/working/results_v2_ens/test_fused_10m.pkl`
3. Exports high-confidence test pseudo-labels -> `/kaggle/working/pseudo_v2_401` for Stage-3.

100% offline. Pure vision. No VLM/LLM/external labeled data."""))

    cells.append(_code("""# Cell 1 — environment + dataset + ADE/COCO checkpoint discovery
import os, sys, pathlib, subprocess
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total',
                      '--format=csv'], capture_output=True, text=True).stdout)
DATA_DIR, PREBUILT_CACHE_DIR = None, None
CKPT_DIR_ADE, CKPT_DIR_COCO = None, None
seen = set()
for root, dirs, files in os.walk('/kaggle/input', followlinks=True):
    rp = os.path.realpath(root)
    if rp in seen:
        dirs[:] = []
        continue
    seen.add(rp)
    rd = pathlib.Path(root)
    if 'manifest.json' in files and PREBUILT_CACHE_DIR is None:
        if sum(1 for n in files if n.endswith('.npz')) >= 300:
            PREBUILT_CACHE_DIR = str(rd)
    if 'annotation.csv' in files and DATA_DIR is None:
        d = rd.parent if rd.name == 'train' else rd
        if ((d/'train'/'images').exists() or (d/'images').exists()
                or (d/'test'/'images').exists()):
            DATA_DIR = str(d)
    for f in files:
        if f.startswith('best_v2_ade_fold') and f.endswith('.pt'):
            root_d = rd.parent if rd.name.startswith('fold') else rd
            if CKPT_DIR_ADE is None or len(list(root_d.rglob('best_v2_ade_fold*.pt'))) \\
                    > len(list(pathlib.Path(CKPT_DIR_ADE).rglob('best_v2_ade_fold*.pt'))):
                CKPT_DIR_ADE = str(root_d)
        elif f.startswith('best_v2_coco_fold') and f.endswith('.pt'):
            root_d = rd.parent if rd.name.startswith('fold') else rd
            if CKPT_DIR_COCO is None or len(list(root_d.rglob('best_v2_coco_fold*.pt'))) \\
                    > len(list(pathlib.Path(CKPT_DIR_COCO).rglob('best_v2_coco_fold*.pt'))):
                CKPT_DIR_COCO = str(root_d)
print('DATA_DIR          =', DATA_DIR)
print('PREBUILT_CACHE_DIR=', PREBUILT_CACHE_DIR)
print('CKPT_DIR_ADE      =', CKPT_DIR_ADE)
print('CKPT_DIR_COCO     =', CKPT_DIR_COCO)
assert DATA_DIR and CKPT_DIR_ADE and CKPT_DIR_COCO, \\
    'Attach competition dataset + v2_ade output + v2_coco output'
os.environ['TASK4_DATA_DIR'] = DATA_DIR
import transformers, torch
print('transformers', transformers.__version__, 'torch', torch.__version__,
      'cuda', torch.cuda.is_available(), torch.cuda.device_count())"""))

    cells.append(_code(_materialize_cell(sources)))
    cells.append(_gate_cell(run_train_gate=True))
    cells.append(_cache_cell())

    cells.append(_code("""# Cell 4 — cross-architecture 3-fold x 2-bucket OOF (ADE + COCO, ~1.1h)
import sys, os, time
RES_DIR = '/kaggle/working/results_v2_ens'
PP_ENS = os.path.join(RES_DIR, 'postproc_v2_ens.json')
cmd = [sys.executable, '-u', 'ghani/task4/src/v2/infer_v2.py',
       '--mode', 'diag-v2', '--parallel-gpus', '--n-gpus', '2',
       '--folds', '0', '1', '2', '--buckets', 'B0_clean', 'B5_stacked',
       '--tta-mode', 'rot4',
       '--ckpt-dirs', CKPT_DIR_ADE, CKPT_DIR_COCO,
       '--data-dir', DATA_DIR, '--cache-dir', CACHE_DIR,
       '--out-dir', RES_DIR, '--out-postproc', PP_ENS,
       '--img-size', '896', '--work-max-side', '640']
print('RUN:', ' '.join(cmd))
t0 = time.time()
rc = run_live(cmd)
print('ens diag-v2 rc =', rc, 'elapsed', round(time.time() - t0, 1), 's')
assert rc == 0 and os.path.exists(PP_ENS), 'ens diag-v2 FAILED'
print('postproc_v2_ens.json:', open(PP_ENS).read())"""))

    cells.append(_code("""# Cell 5 — 10-model ensemble test inference + test_fused_10m.pkl + Stage-3 pseudo export
import sys, os, shutil, zipfile, pathlib, time
SUB_ENS = os.path.join(RES_DIR, 'submission_v2_ens.csv')
FUSED_PKL = os.path.join(RES_DIR, 'test_fused_10m.pkl')
PSEUDO_DIR = '/kaggle/working/pseudo_v2_401'
cmd = [sys.executable, '-u', 'ghani/task4/src/v2/infer_v2.py',
       '--mode', 'test', '--parallel-gpus', '--n-gpus', '2',
       '--folds', '0', '1', '2', '3', '4', '--tta-mode', 'rot4',
       '--ckpt-dirs', CKPT_DIR_ADE, CKPT_DIR_COCO,
       '--data-dir', DATA_DIR, '--out-dir', RES_DIR,
       '--postproc', PP_ENS, '--out-csv', SUB_ENS,
       '--save-fused-pkl', FUSED_PKL,
       '--export-pseudo-dir', PSEUDO_DIR,
       '--pseudo-thing-thr', '0.55', '--pseudo-stuff-thr', '0.50',
       '--pseudo-min-segs', '2', '--img-size', '896']
print('RUN:', ' '.join(cmd))
t0 = time.time()
rc = run_live(cmd)
print('ens test rc =', rc, 'elapsed', round(time.time() - t0, 1), 's')
assert rc == 0 and os.path.exists(SUB_ENS), 'ens test FAILED'
shutil.copy(SUB_ENS, '/kaggle/working/submission.csv')
""" + _sub_stats_code("'/kaggle/working/submission.csv'") + """
man = os.path.join(PSEUDO_DIR, 'pseudo_manifest.json')
if os.path.exists(man):
    print('pseudo_manifest.json:', open(man).read())
with zipfile.ZipFile('/kaggle/working/v2_ens_results.zip', 'w',
                     zipfile.ZIP_DEFLATED) as z:
    for name in ('postproc_v2_ens.json', 'diag_v2_buckets.json',
                 'submission_v2_ens.csv'):
        fp = pathlib.Path(RES_DIR) / name
        if fp.exists():
            z.write(fp, name)
print('artifacts -> /kaggle/working/v2_ens_results.zip')"""))
    return _wrap_nb(cells)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = _sources()
    print(f"embedding {len(sources)} source files")
    for rel, _ in sources:
        print("  ", rel)
    outputs = [
        ("kaggle_diag_v1_to_v11.ipynb", build_diag_nb(sources)),
        ("kaggle_train_v2_ade.ipynb",
         build_train_v2_nb(sources, "ade", with_test_sub=True)),
        ("kaggle_train_v2_coco.ipynb",
         build_train_v2_nb(sources, "coco", with_test_sub=False)),
        ("kaggle_ensemble_v2_pseudo.ipynb",
         build_ensemble_pseudo_nb(sources)),
    ]
    for fname, nb in outputs:
        p = OUT / fname
        p.write_text(json.dumps(nb, indent=1), encoding="utf8")
        print("wrote", p)


if __name__ == "__main__":
    main()
