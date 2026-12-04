"""Build Task-4 v1 Kaggle notebooks (0-drift embedded sources).

Generates:
  ghani/task4/notebooks/v1/kaggle_train_infer_v1.ipynb   (GPU T4 x2)
  ghani/task4/notebooks/v1/kaggle_infer_v1.ipynb        (zero-retraining)

Every source file under src/common + src/v1 (except test_*/build_*) is
embedded verbatim into a materialization cell; a drift test in
test_v1_suite.py re-extracts and compares bytes.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent          # src/v1
TASK4 = HERE.parents[1]                          # ghani/task4
SRC = TASK4 / "src"
OUT = TASK4 / "notebooks" / "v1"

SRC_DIRS = [SRC / "common", SRC / "v1"]
SKIP_PREFIX = ("build_",)          # test_*.py ARE embedded (suite gate)
EXTRA_FILES = [SRC / "v0" / "test_task4_common.py"]


def _sources():
    files = []
    for d in SRC_DIRS:
        for p in sorted(d.glob("*.py")):
            if p.name.startswith(SKIP_PREFIX):
                continue
            rel = p.relative_to(TASK4.parents[1]).as_posix()
            files.append((rel, p.read_text(encoding="utf8")))
    for p in EXTRA_FILES:
        if p.exists():
            rel = p.relative_to(TASK4.parents[1]).as_posix()
            files.append((rel, p.read_text(encoding="utf8")))
    return files


def _md(text):
    return {"cell_type": "markdown", "metadata": {},
            "source": text.strip().splitlines(keepends=True)}


def _code(text):
    return {"cell_type": "code", "metadata": {},
            "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


def _materialize_cell(sources, workdir="/kaggle/working/task4_src"):
    """Emit a python cell writing every embedded source to disk."""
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
        "for sub in ('', 'common', 'v1'):",
        "    d = os.path.join(ROOT, 'ghani/task4/src', sub) if sub else "
        "os.path.join(ROOT, 'ghani/task4/src')",
        "    if os.path.isdir(d) and d not in sys.path:",
        "        sys.path.insert(0, d)",
        "os.chdir(ROOT)",
    ]
    return "\n".join(lines)


def build_train_infer_nb(sources):
    cells = []
    cells.append(_md("""# Task-4 v1 — Mask2Former Swin-Large Panoptic (Kaggle GPU T4 x2)

Pure-vision pipeline: `facebook/mask2former-swin-large-coco-panoptic`
(`num_labels=4`, `ignore_mismatched_sizes=True`). NO prompt/VLM/LLM.

Config (edit here): `FOLDS`, `EPOCHS`, `IMG_SIZE`, `MAX_TRAIN_HOURS`."""))

    cells.append(_code("""# Cell 1 — environment + dataset discovery
import os, sys, json, subprocess, pathlib, textwrap
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total',
                      '--format=csv'], capture_output=True, text=True).stdout)
DATA_DIR = None
for base in ['/kaggle/input']:
    for p in pathlib.Path(base).rglob('annotation.csv'):
        d = p.parent.parent if p.parent.name == 'train' else p.parent
        if (d/'train'/'images').exists() or (d/'images').exists():
            DATA_DIR = str(d); break
    if DATA_DIR: break
print('DATA_DIR =', DATA_DIR)
assert DATA_DIR, 'Task-4 dataset not found under /kaggle/input'
os.environ['TASK4_DATA_DIR'] = DATA_DIR
try:
    import transformers; print('transformers', transformers.__version__)
except Exception as e:
    print('transformers missing -> pip install transformers', e)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                    'transformers', 'albumentations'], check=False)
import torch; print('torch', torch.__version__,
      'cuda', torch.cuda.is_available(), torch.cuda.device_count())"""))

    cells.append(_code(_materialize_cell(sources)))

    cells.append(_code("""# Cell 3 — verification gate (abort on any failure)
import subprocess, sys, os
os.environ.setdefault('TASK4_DATA_DIR', DATA_DIR)
r1 = subprocess.run([sys.executable,
    'ghani/task4/src/v0/test_task4_common.py'],
    capture_output=True, text=True)
print(r1.stdout[-3000:]); print(r1.stderr[-1500:])
assert r1.returncode == 0, 'test_task4_common FAILED'
r2 = subprocess.run([sys.executable,
    'ghani/task4/src/v1/test_v1_suite.py'],
    capture_output=True, text=True)
print(r2.stdout[-4000:]); print(r2.stderr[-1500:])
assert r2.returncode == 0, 'test_v1_suite FAILED'
print('ALL TESTS PASS — proceeding to cache + training')"""))

    cells.append(_code("""# Cell 4 — build compressed aspect-preserving cache (~5 min)
import subprocess, sys, os
CACHE_DIR = '/kaggle/working/cache_v1_1280'
r = subprocess.run([sys.executable,
    'ghani/task4/src/v1/cache_v1.py',
    '--data-dir', DATA_DIR, '--out-dir', CACHE_DIR,
    '--max-side', '1280', '--workers', '8'],
    capture_output=True, text=True)
print(r.stdout[-3000:]); print(r.stderr[-1500:])
assert r.returncode == 0, 'cache build FAILED'
print('cache ready ->', CACHE_DIR)"""))

    cells.append(_code("""# Cell 5 — parallel 2xT4 fold training
import subprocess, sys, os, pathlib, time
FOLDS = [0, 1, 2, 3, 4]          # day-1 quick option: [0, 1]
EPOCHS = 40
IMG_SIZE = 896
MAX_TRAIN_HOURS = 3.3            # per-fold wall-clock guard
OUT_DIR = '/kaggle/working/models_v1'
cmd = [sys.executable,
       'ghani/task4/src/v1/train_v1.py',
       '--folds'] + [str(f) for f in FOLDS] + [
       '--parallel-gpus', '--n-gpus', '2',
       '--epochs', str(EPOCHS), '--img-size', str(IMG_SIZE),
       '--grad-checkpoint', '--batch-size', '1', '--accum-steps', '8',
       '--lr-backbone', '1e-5', '--lr-head', '1e-4',
       '--eval-every', '4',
       '--max-train-hours', str(MAX_TRAIN_HOURS),
       '--data-dir', DATA_DIR, '--cache-dir', CACHE_DIR,
       '--out-dir', OUT_DIR]
print('RUN:', ' '.join(cmd))
t0 = time.time()
p = subprocess.Popen(cmd, stdout=sys.stdout, stderr=subprocess.STDOUT,
                     text=True)
rc = p.wait()
print('train rc =', rc, 'elapsed', round(time.time()-t0, 1), 's')
assert rc == 0, 'training FAILED'"""))

    cells.append(_code("""# Cell 6 — OOF threshold tuning + test prediction + persist
import subprocess, sys, os, pathlib, shutil, zipfile
RES_DIR = '/kaggle/working/results_v1'
# OOF sweep across trained folds
r = subprocess.run([sys.executable,
    'ghani/task4/src/v1/infer_v1.py', '--tune-oof',
    '--folds'] + [str(f) for f in FOLDS] + [
    '--ckpt-dir', OUT_DIR, '--data-dir', DATA_DIR,
    '--cache-dir', CACHE_DIR, '--out-dir', RES_DIR,
    '--img-size', '896'],
    capture_output=True, text=True)
print(r.stdout[-4000:]); print(r.stderr[-2000:])
assert r.returncode == 0, 'OOF tuning FAILED'
# test prediction (all folds x TTA consensus)
r = subprocess.run([sys.executable,
    'ghani/task4/src/v1/infer_v1.py', '--predict-test',
    '--folds'] + [str(f) for f in FOLDS] + [
    '--ckpt-dir', OUT_DIR, '--data-dir', DATA_DIR,
    '--out-dir', RES_DIR, '--img-size', '896'],
    capture_output=True, text=True)
print(r.stdout[-4000:]); print(r.stderr[-2000:])
assert r.returncode == 0, 'test prediction FAILED'
# persist weights + oof + postproc as a dataset-ready zip
zip_path = '/kaggle/working/v1_artifacts.zip'
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in pathlib.Path(OUT_DIR).rglob('*.pt'):
        z.write(p, p.relative_to(OUT_DIR).as_posix())
    for p in pathlib.Path(OUT_DIR).rglob('hf_config_*/config.json'):
        z.write(p, ('hf_config/' + p.parent.name + '/config.json'))
    for name in ('postproc_v1.json', 'oof_metrics.json',
                 'oof_predictions.json'):
        fp = pathlib.Path(RES_DIR) / name
        if fp.exists():
            z.write(fp, name)
    fp = pathlib.Path(RES_DIR) / 'submission_v1.csv'
    if fp.exists():
        z.write(fp, 'submission_v1.csv')
print('artifacts ->', zip_path)"""))

    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"}},
        "nbformat": 4, "nbformat_minor": 5}
    return nb


def build_infer_nb(sources):
    cells = []
    cells.append(_md("""# Task-4 v1 — ZERO-RETRAINING inference notebook

Loads `best_v1_fold*.pt` (+ `postproc_v1.json`) discovered under
`/kaggle/input/**`, rebuilds `Mask2FormerForUniversalSegmentation`
OFFLINE from the config stored inside each checkpoint (no internet),
runs TTA + Mask-WBF consensus across folds, and writes a validated
`/kaggle/working/submission.csv`.

Model: `facebook/mask2former-swin-large-coco-panoptic` modified to
`num_labels=4`, `ignore_mismatched_sizes=True` — pure vision, no
prompt/VLM/LLM."""))

    cells.append(_code("""# Cell 1 — discover artifacts + dataset
import os, sys, json, pathlib, subprocess
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total',
                      '--format=csv'], capture_output=True, text=True).stdout)
CKPT_DIRS, RES_DIRS, DATA_DIR = [], [], None
for p in pathlib.Path('/kaggle/input').rglob('*'):
    if p.is_dir() and any(p.glob('best_v1_fold*.pt')):
        CKPT_DIRS.append(p)
    if p.is_file() and p.name == 'postproc_v1.json':
        RES_DIRS.append(p.parent)
for p in pathlib.Path('/kaggle/input').rglob('annotation.csv'):
    d = p.parent.parent if p.parent.name == 'train' else p.parent
    if (d/'train'/'images').exists() or (d/'images').exists():
        DATA_DIR = str(d); break
print('ckpt_dirs:', CKPT_DIRS)
print('res_dirs :', RES_DIRS)
print('DATA_DIR =', DATA_DIR)
assert CKPT_DIRS and DATA_DIR, 'fold checkpoints or dataset not found'"""))

    cells.append(_code(_materialize_cell(sources)))

    cells.append(_code("""# Cell 2 — locate ckpts + postproc, run OOF eval (optional)
import pathlib, json
# flatten: pick the dir containing the most fold ckpts
best = max(CKPT_DIRS, key=lambda d: len(list(d.rglob('best_v1_fold*.pt'))))
CKPT_DIR = str(best)
folds = sorted(int(p.stem.split('fold')[-1])
               for p in pathlib.Path(CKPT_DIR).rglob('best_v1_fold*.pt'))
print('CKPT_DIR =', CKPT_DIR, 'folds =', folds)
PP = None
for d in RES_DIRS:
    cand = d / 'postproc_v1.json'
    if cand.exists():
        PP = str(cand); break
if PP is None:
    for p in pathlib.Path(CKPT_DIR).rglob('postproc_v1.json'):
        PP = str(p); break
print('postproc =', PP)
# optional: quick OOF sanity on a few images (toggle EVAL_OOF)
EVAL_OOF = False
if EVAL_OOF and PP:
    import subprocess, sys
    r = subprocess.run([sys.executable,
        'ghani/task4/src/v1/infer_v1.py', '--tune-oof',
        '--folds'] + [str(f) for f in folds] + [
        '--ckpt-dir', CKPT_DIR, '--data-dir', DATA_DIR,
        '--out-dir', '/kaggle/working/oof_check', '--limit', '20'],
        capture_output=True, text=True)
    print(r.stdout[-2000:])"""))

    cells.append(_code("""# Cell 3 — predict 401 test images (offline ckpts, TTA+WBF)
import subprocess, sys, os
RES_DIR = '/kaggle/working/results_v1_infer'
cmd = [sys.executable,
       'ghani/task4/src/v1/infer_v1.py', '--predict-test',
       '--folds'] + [str(f) for f in folds] + [
       '--ckpt-dir', CKPT_DIR, '--data-dir', DATA_DIR,
       '--out-dir', RES_DIR, '--img-size', '896']
if PP:
    cmd += ['--postproc', PP]
print('RUN:', ' '.join(cmd))
r = subprocess.run(cmd, capture_output=True, text=True)
print(r.stdout[-5000:]); print(r.stderr[-2000:])
assert r.returncode == 0, 'inference FAILED'
sub = os.path.join(RES_DIR, 'submission_v1.csv')
assert os.path.exists(sub), 'submission_v1.csv missing'
import shutil
shutil.copy(sub, '/kaggle/working/submission.csv')
print('submission -> /kaggle/working/submission.csv')"""))

    cells.append(_code("""# Cell 4 — compliance summary (printed for the record)
print('MODEL_ID      = facebook/mask2former-swin-large-coco-panoptic')
print('transformers  =', __import__('transformers').__version__)
print('MODIFICATION  = num_labels=4, ignore_mismatched_sizes=True,')
print('                id2label={0:Alfa,1:Beta,2:Gama,3:Delta}')
print('PIPELINE      = pure-vision Mask2Former + D4/mosaic/domain',
      'corruption aug + 5-fold CV + TTA Mask-WBF consensus')
print('FORBIDDEN     = none used (pure vision; no external',
      'foundation models, no text conditioning)')"""))

    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"}},
        "nbformat": 4, "nbformat_minor": 5}
    return nb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = _sources()
    print(f"embedding {len(sources)} source files")
    for rel, _ in sources:
        print("  ", rel)
    for name, nb in (("kaggle_train_infer_v1.ipynb", build_train_infer_nb(sources)),
                     ("kaggle_infer_v1.ipynb", build_infer_nb(sources))):
        p = OUT / name
        p.write_text(json.dumps(nb, indent=1), encoding="utf8")
        print("wrote", p)


if __name__ == "__main__":
    main()
