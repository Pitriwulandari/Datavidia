"""Build Task-4 v2 diagnostic Kaggle notebook (0-drift embedded sources).

Generates:
  ghani/task4/notebooks/v2/kaggle_diag_v1_to_v11.ipynb

Embeds common/* + the v1 modules infer_v2 depends on + all of src/v2
(except build_*) + the two test gates so Cell 3 self-verifies.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent          # src/v2
TASK4 = HERE.parents[1]                          # ghani/task4
SRC = TASK4 / "src"
OUT = TASK4 / "notebooks" / "v2"

# v1 modules required by v2/infer_v2.py imports
V1_FILES = ["__init__.py", "augment_v1.py", "cache_v1.py", "dataset_v1.py",
            "train_v1.py", "infer_v1.py"]


def _rel(p):
    return p.relative_to(TASK4.parents[1]).as_posix()  # ghani/task4/...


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
    # test gates for Cell 3 (v0 common suite; v2 suite already embedded)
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


def build_diag_nb(sources):
    cells = []
    cells.append(_md("""# Task-4 v2 Stage-0/1 — v1 diagnostic + v1.1 ablated submission

Fast inference engine (`src/v2/infer_v2.py`) + deterministic 6-bucket
corrupted-val benchmark (`src/v2/corrupt_val_v2.py`). Uses the SAVED
`best_v1_fold*.pt` checkpoints — ZERO retraining.

Pipeline: discover data+ckpts -> materialize -> self-test gate ->
build cache -> `--mode diag-v1` (6 buckets x Ablations A/B/C/D on 2xT4)
-> `--mode test` -> `submission_v1_1.csv`.

Pure vision. No prompt/VLM/LLM/external data."""))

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
        elif f == 'v1_artifacts.zip':
            pass  # handled below
    if 'annotation.csv' in files:
        d = rd.parent if rd.name == 'train' else rd
        if ((d/'train'/'images').exists() or (d/'images').exists()
                or (d/'test'/'images').exists()):
            DATA_DIR = str(d)
# fallback: v1_artifacts.zip may be uploaded directly as a dataset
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
if DATA_DIR is None or CKPT_DIR is None:
    try:
        for e in sorted(os.listdir('/kaggle/input'))[:50]:
            p2 = '/kaggle/input/' + e
            print(' input>', e, '(dir)' if os.path.isdir(p2) else '(file)')
            if os.path.isdir(p2):
                for e2 in sorted(os.listdir(p2))[:30]:
                    print('   >', e2)
    except Exception as ex:
        print('input listing failed:', ex)
assert DATA_DIR and CKPT_DIR, ('Task-4 dataset or v1 checkpoints not '
                               'found under /kaggle/input — attach the '
                               'competition dataset AND the v1 artifacts '
                               'dataset/zip, then re-run')
os.environ['TASK4_DATA_DIR'] = DATA_DIR
try:
    import transformers
    print('transformers', transformers.__version__)
except Exception as e:
    print('transformers missing -> pip install transformers', e)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                    'transformers'], check=False)
import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(),
      torch.cuda.device_count())
# offline-safe probe: ADE20K metadata for Stage-2 planning
try:
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(
        'facebook/mask2former-swin-large-ade-panoptic')
    print('ADE20K num_queries =', getattr(cfg, 'num_queries', '?'),
          '| id2label len =', len(getattr(cfg, 'id2label', {})))
except Exception as e:
    print('ADE20K config probe skipped (offline?):', repr(e)[:200])"""))

    cells.append(_code(_materialize_cell(sources)))

    cells.append(_code("""# Cell 2 — verification gate (abort on any failure)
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
    'ghani/task4/src/v2/test_v2_suite.py']) == 0, 'test_v2_suite FAILED'
print('ALL TESTS PASS — proceeding to cache + diagnostics')"""))

    cells.append(_code("""# Cell 3 — build compressed cache (~2.5 min, skip if present)
import subprocess, sys, os, pathlib
CACHE_DIR = PREBUILT_CACHE_DIR or '/kaggle/working/cache_v1_1280'
if not (pathlib.Path(CACHE_DIR) / 'manifest.json').exists():
    assert run_live([sys.executable, '-u',
        'ghani/task4/src/v1/cache_v1.py',
        '--data-dir', DATA_DIR, '--out-dir', CACHE_DIR,
        '--max-side', '1280', '--workers', '8']) == 0, 'cache build FAILED'
print('cache ready ->', CACHE_DIR)"""))

    cells.append(_code("""# Cell 4 — diag-v1: 6-bucket benchmark + Ablations A/B/C/D (2xT4)
import subprocess, sys, os, time
RES_DIR = '/kaggle/working/results_v1_1'
PP = POSTPROC_V1 or os.path.join(RES_DIR, 'postproc_v1.json')
cmd = [sys.executable, '-u',
       'ghani/task4/src/v2/infer_v2.py', '--mode', 'diag-v1',
       '--parallel-gpus', '--n-gpus', '2',
       '--folds', '0', '1',
       '--tta-mode', 'rot4',
       '--ckpt-dir', CKPT_DIR, '--data-dir', DATA_DIR,
       '--cache-dir', CACHE_DIR, '--out-dir', RES_DIR,
       '--postproc', PP, '--img-size', '896',
       '--work-max-side', '640']
print('RUN:', ' '.join(cmd))
t0 = time.time()
rc = run_live(cmd)
print('diag rc =', rc, 'elapsed', round(time.time() - t0, 1), 's')
assert rc == 0, 'diag-v1 FAILED'
pp11_path = os.path.join(RES_DIR, 'postproc_v1_1.json')
assert os.path.exists(pp11_path), 'postproc_v1_1.json missing'
print('postproc_v1_1.json:', open(pp11_path).read())"""))

    cells.append(_code("""# Cell 5 — test inference with winning v1.1 recipe -> submission
import subprocess, sys, os, shutil, zipfile, pathlib, time, hashlib, json as _json
import pandas as _pd
RES_DIR = '/kaggle/working/results_v1_1'
PP11 = os.path.join(RES_DIR, 'postproc_v1_1.json')
cmd = [sys.executable, '-u',
       'ghani/task4/src/v2/infer_v2.py', '--mode', 'test',
       '--parallel-gpus', '--n-gpus', '2',
       '--folds', '0', '1',
       '--tta-mode', 'rot4',
       '--ckpt-dir', CKPT_DIR, '--data-dir', DATA_DIR,
       '--out-dir', RES_DIR, '--postproc', PP11,
       '--img-size', '896']
print('RUN:', ' '.join(cmd))
t0 = time.time()
rc = run_live(cmd)
print('test rc =', rc, 'elapsed', round(time.time() - t0, 1), 's')
assert rc == 0, 'test inference FAILED'
sub = os.path.join(RES_DIR, 'submission_v1_1.csv')
assert os.path.exists(sub), 'submission_v1_1.csv missing'
shutil.copy(sub, '/kaggle/working/submission.csv')
print('submission -> /kaggle/working/submission.csv')
_df = _pd.read_csv('/kaggle/working/submission.csv')
_cls = {1: 0, 2: 0, 3: 0, 4: 0}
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
with open('/kaggle/working/submission.csv', 'rb') as _fh:
    _sha = hashlib.sha256(_fh.read()).hexdigest()
print('SUB STATS:', {'rows': len(_df), 'empty_rows': _empty,
      'total_segs': _tot, 'per_class': _cls, 'sha256': _sha})
with zipfile.ZipFile('/kaggle/working/v1_1_results.zip', 'w',
                     zipfile.ZIP_DEFLATED) as z:
    for name in ('postproc_v1_1.json', 'diag_v1_buckets.json',
                 'submission_v1_1.csv', 'test_metrics.json',
                 'oof_metrics_v2.json'):
        fp = pathlib.Path(RES_DIR) / name
        if fp.exists():
            z.write(fp, name)
print('artifacts -> /kaggle/working/v1_1_results.zip')"""))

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
    nb = build_diag_nb(sources)
    p = OUT / "kaggle_diag_v1_to_v11.ipynb"
    p.write_text(json.dumps(nb, indent=1), encoding="utf8")
    print("wrote", p)


if __name__ == "__main__":
    main()
