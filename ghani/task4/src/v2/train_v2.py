"""Task-4 v2 training — domain-matched Mask2Former Swin-L (ADE20K & COCO).

Stage-2 upgrades over v1:
  * Supports --arch ade (facebook/mask2former-swin-large-ade-panoptic, 200q)
    and --arch coco (facebook/mask2former-swin-large-coco-panoptic, 200q)
  * Uses Task4V2Dataset + augment_v2 (88% stacked domain corruptions, LSJ
    zoom-in, CutMix, 2x2 Mosaic, curriculum warmup) + --mask-lab-size 448
  * CPU-resident ModelEMA (zero extra GPU VRAM)
  * Fast composite val (0.35 * PQ_clean + 0.65 * PQ_hard across 6 buckets)
  * Stage-3 ready: --init-from checkpoint + --extra-cache-dir pseudo-label mix
  * --drop-last-at-end keeps output compact (~2.15 GB for 5 folds)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent
for _p in [_SRC, _SRC / "common", _HERE, _SRC / "v1"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common.splits import load_or_create_splits, train_val_ids  # noqa: E402
from v1.cache_v1 import load_cached                          # noqa: E402
from v1.dataset_v1 import default_cache_dir, default_data_dir  # noqa: E402
from v1.train_v1 import (                                    # noqa: E402
    build_model as _build_model_v1,
    split_param_groups, forward_loss_fp32)
from v2 import corrupt_val_v2 as cv2k                       # noqa: E402
from v2.dataset_v2 import Task4V2Dataset, collate_v2         # noqa: E402
from v2 import infer_v2 as iv2                               # noqa: E402

ARCH_MODELS = {
    "coco": "facebook/mask2former-swin-large-coco-panoptic",
    "ade": "facebook/mask2former-swin-large-ade-panoptic",
}
HARD_CYCLE = (
    "B1_noise", "B2_blur", "B3_dark_color",
    "B4_mosaic_cutmix", "B5_stacked", "B5_stacked",
)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- model
def build_model_from_ckpt_v2(ckpt_path):
    """Offline rebuild from checkpoint config dict (v1/v2 compatible)."""
    from transformers import (Mask2FormerConfig,
                              Mask2FormerForUniversalSegmentation,
                              Mask2FormerImageProcessor)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = ck.get("config")
    if cfg_dict is None:
        raise ValueError("checkpoint missing 'config'")
    cfg = Mask2FormerConfig.from_dict(cfg_dict)
    model = Mask2FormerForUniversalSegmentation(cfg)
    model.load_state_dict(ck["model"])
    proc = Mask2FormerImageProcessor()
    return model, proc, ck


def build_model_v2(arch="ade", tiny=False, pretrained=True,
                   local_files_only=False, init_from=None):
    """Build pure-vision Mask2Former num_labels=4 for Stage 2 or Stage 3."""
    if init_from is not None:
        model, proc, _ = build_model_from_ckpt_v2(init_from)
        return model, proc
    if tiny or not pretrained:
        return _build_model_v1(tiny=True, pretrained=False)
    from transformers import (Mask2FormerForUniversalSegmentation,
                              Mask2FormerImageProcessor)
    model_id = ARCH_MODELS[arch]
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        model_id, num_labels=4, ignore_mismatched_sizes=True,
        local_files_only=local_files_only)
    model.config.id2label = {0: "Alfa", 1: "Beta", 2: "Gama", 3: "Delta"}
    model.config.label2id = {"Alfa": 0, "Beta": 1, "Gama": 2, "Delta": 3}
    try:
        proc = Mask2FormerImageProcessor.from_pretrained(model_id)
    except Exception:
        proc = Mask2FormerImageProcessor()
    return model, proc


# ---------------------------------------------------------- CPU ModelEMA
class ModelEMA:
    """CPU-resident fp32 EMA tracker (zero GPU VRAM overhead)."""

    def __init__(self, model, decay=0.995):
        self.decay = float(decay)
        self.shadow = {
            k: (v.detach().float().cpu().clone()
                if v.is_floating_point() else v.detach().cpu().clone())
            for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model, step):
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if s.is_floating_point():
                s.mul_(d).add_(v.detach().float().cpu(), alpha=1.0 - d)
            else:
                s.copy_(v.detach().cpu())

    @torch.no_grad()
    def apply_to(self, model):
        backup = {k: v.detach().cpu().clone()
                  for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)
        return backup

    @torch.no_grad()
    def restore(self, model, backup):
        model.load_state_dict(backup, strict=True)


# ----------------------------------------------------------- validation
@torch.no_grad()
def evaluate_val_v2(model, cache_dir, va_ids, device, img_size=896,
                    work_max_side=640, max_images=None):
    """Fast composite validation: 0.35 * PQ_clean + 0.65 * PQ_hard."""
    ids = [i for i in va_ids if (Path(cache_dir) / f"{i}.npz").exists()]
    if max_images is not None:
        ids = ids[: int(max_images)]
    if not ids:
        return {"pq": 0.0, "pq_clean": 0.0, "pq_hard": 0.0,
                "per_class_clean": {}, "per_class_hard": {}}

    cached = {iid: load_cached(iid, cache_dir) for iid in ids}
    was_training = model.training
    model.eval()

    agg_clean = {c: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for c in (1, 2, 3, 4)}
    agg_hard = {c: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for c in (1, 2, 3, 4)}
    view_spec = [(None, 0, None)]
    eval_cls_thr = {2: 0.40, 3: 0.40, 4: 0.40}
    eval_min_area = {1: 16, 2: 64, 3: 64, 4: 64}

    for idx, iid in enumerate(ids):
        it = cached[iid]
        for bucket, agg in (("B0_clean", agg_clean),
                            (HARD_CYCLE[idx % len(HARD_CYCLE)], agg_hard)):
            pool = ([cached[x] for x in ids if x != iid][:24]
                    if bucket in ("B4_mosaic_cutmix", "B5_stacked") else [])
            img_aug, pan_aug, cats_aug, ohw = cv2k.corrupt_item(
                it, bucket, iid=iid, val_pool=pool)
            ohw = (int(ohw[0]), int(ohw[1]))
            work_hw = iv2._work_hw(ohw, work_max_side)
            cands = iv2.extract_candidates_fast(
                model, img_aug, ohw, device, T=img_size,
                variants=[("d4", (0, 0))], score_thr=0.05,
                mask_thr=0.35, topk=200, work_max_side=work_max_side,
                view_offset=0)
            fused = iv2.fuse_candidates_v2(
                cands, orig_hw=ohw, view_specs=view_spec)
            pr_pan, pr_cats = iv2.paint_work_v2(
                fused, score_thr=0.40, min_area=64, max_segs=200,
                stuff_thr=0.30, class_score_thr=eval_cls_thr,
                class_min_area=eval_min_area)
            gt_pan, gt_cats = cv2k.build_work_gt(pan_aug, cats_aug, work_hw)
            iv2._accumulate(agg, {"gt_pan": gt_pan, "gt_cats": gt_cats},
                            pr_pan, pr_cats, 1.0)

    if was_training:
        model.train()

    res_clean = iv2._finalize_acc(agg_clean)
    res_hard = iv2._finalize_acc(agg_hard)
    pq_comp = 0.35 * res_clean["pq"] + 0.65 * res_hard["pq"]
    return {
        "pq": float(pq_comp),
        "pq_clean": float(res_clean["pq"]),
        "pq_hard": float(res_hard["pq"]),
        "per_class_clean": {str(c): round(v["PQ"], 4)
                            for c, v in res_clean["per_class"].items()},
        "per_class_hard": {str(c): round(v["PQ"], 4)
                           for c, v in res_hard["per_class"].items()},
    }


# ----------------------------------------------------------- save ckpt
def _save_ckpt_v2(model, path, fold_idx, epoch, pq, arch, tag="best"):
    sd = {}
    for k, v in model.state_dict().items():
        v = v.cpu()
        sd[k] = v.half() if v.is_floating_point() else v
    payload = {
        "model": sd,
        "config": model.config.to_dict(),
        "fold": int(fold_idx),
        "epoch": int(epoch),
        "pq": pq,
        "tag": tag,
        "arch": arch,
        "model_id": ARCH_MODELS.get(arch, str(arch)),
    }
    torch.save(payload, path)
    cfg_dir = path.parent / f"hf_config_{path.stem}"
    cfg_dir.mkdir(exist_ok=True)
    (cfg_dir / "config.json").write_text(
        json.dumps(model.config.to_dict(), indent=2))


# ---------------------------------------------------------------- train
def train_one_fold_v2(args, fold_idx, folds):
    from torch.utils.data import DataLoader

    torch.manual_seed(args.seed + fold_idx)
    np.random.seed(args.seed + fold_idx)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out_dir) / f"fold{fold_idx}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"fold {fold_idx} [{args.arch}]: out={out_dir} device={device}")

    model, _proc = build_model_v2(
        arch=args.arch, tiny=args.tiny, pretrained=not args.tiny,
        local_files_only=args.local_files_only, init_from=args.init_from)
    model.to(device)
    if args.grad_checkpoint:
        for fn in ("gradient_checkpointing_enable",):
            try:
                getattr(model, fn)()
            except Exception:
                pass
        try:
            model.model.pixel_level_module.encoder\
                .gradient_checkpointing_enable()
        except Exception:
            pass
        try:
            model.model.transformer_module\
                .gradient_checkpointing_enable()
        except Exception:
            pass
        log(f"fold {fold_idx}: gradient checkpointing requested")
    model.train()

    cache_dir = args.cache_dir or str(default_cache_dir())
    data_dir = args.data_dir or default_data_dir()
    tr_ids, va_ids = train_val_ids(folds, fold_idx)
    if args.limit:
        tr_ids = tr_ids[: args.limit]
        va_ids = va_ids[: args.limit]

    extra_ids = None
    if args.extra_cache_dir:
        ex_dir = Path(args.extra_cache_dir)
        if args.extra_ids_json and Path(args.extra_ids_json).exists():
            meta = json.loads(Path(args.extra_ids_json).read_text())
            if isinstance(meta, dict):
                extra_ids = meta.get("accepted_ids", meta.get("ids", []))
            else:
                extra_ids = list(meta)
        else:
            extra_ids = sorted(p.stem for p in ex_dir.glob("*.npz"))
        if args.limit and extra_ids:
            extra_ids = extra_ids[: args.limit]
        log(f"fold {fold_idx}: pseudo mix extra={len(extra_ids)} imgs")

    tr_ds = Task4V2Dataset(
        cache_dir, tr_ids, data_dir=data_dir, train=True,
        img_size=args.img_size, mask_lab_size=args.mask_lab_size,
        mosaic_p=args.mosaic_p, cutmix_p=args.cutmix_p,
        warmup_epochs=args.warmup_epochs, seed=args.seed + fold_idx * 100,
        pool_ids=tr_ids, extra_cache_dir=args.extra_cache_dir,
        extra_ids=extra_ids)
    log(f"fold {fold_idx}: train={len(tr_ds)} val={len(va_ids)} M={args.mask_lab_size}")

    dl = DataLoader(
        tr_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, collate_fn=collate_v2,
        pin_memory=(device.type == "cuda"),
        persistent_workers=False, drop_last=False)

    bb, head = split_param_groups(model)
    log(f"fold {fold_idx}: bb={sum(p.numel() for p in bb)/1e6:.1f}M "
        f"head={sum(p.numel() for p in head)/1e6:.1f}M")
    opt = torch.optim.AdamW(
        [{"params": bb, "lr": args.lr_backbone},
         {"params": head, "lr": args.lr_head}],
        weight_decay=args.weight_decay)

    steps_per_epoch = max(1, int(np.ceil(len(dl) / args.accum_steps)))
    total_steps = steps_per_epoch * args.epochs
    warmup = args.warmup_steps or max(1, int(0.05 * total_steps))
    warmup = min(warmup, max(1, total_steps // 10))

    def lr_at(step):
        if step < warmup:
            return step / max(1, warmup)
        t = (step - warmup) / max(1, total_steps - warmup)
        return args.min_lr_frac + (1 - args.min_lr_frac) * \
            0.5 * (1 + np.cos(np.pi * min(1.0, t)))

    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    best_pq = -1.0
    step = 0
    t0 = time.time()
    stop = False

    best_path = out_dir / f"best_v2_{args.arch}_fold{fold_idx}.pt"
    last_path = out_dir / f"last_v2_{args.arch}_fold{fold_idx}.pt"

    for ep in range(args.epochs):
        tr_ds.set_epoch(ep)
        opt.zero_grad(set_to_none=True)
        ep_loss, ep_n = 0.0, 0
        for bi, batch in enumerate(dl):
            frac = lr_at(step)
            for gi, g in enumerate(opt.param_groups):
                base_lr = args.lr_backbone if gi == 0 else args.lr_head
                g["lr"] = max(args.min_lr, base_lr * frac)
            loss, _ld = forward_loss_fp32(model, batch, device)
            scaler.scale(loss / args.accum_steps).backward()
            if (bi + 1) % args.accum_steps == 0 or bi == len(dl) - 1:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()), args.grad_norm)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1
                if ema is not None:
                    ema.update(model, step)
            ep_loss += float(loss.detach())
            ep_n += 1
            if args.max_train_hours and \
                    (time.time() - t0) > args.max_train_hours * 3600.0:
                log(f"fold {fold_idx}: max-train-hours reached ep{ep}")
                stop = True
                break
        log(f"fold {fold_idx} ep{ep}: loss={ep_loss/max(1,ep_n):.4f} "
            f"step={step}/{total_steps} elapsed={time.time()-t0:.0f}s")

        do_eval = ((ep + 1) % args.eval_every == 0) or (ep == args.epochs - 1) or stop
        if do_eval and not args.skip_eval:
            backup = ema.apply_to(model) if ema is not None else None
            try:
                pq = evaluate_val_v2(
                    model, cache_dir, va_ids, device,
                    img_size=args.img_size, work_max_side=640,
                    max_images=args.eval_max_images)
                log(f"fold {fold_idx} ep{ep}: VAL comp={pq['pq']:.4f} "
                    f"(clean={pq['pq_clean']:.4f} hard={pq['pq_hard']:.4f}) "
                    f"hard_cls={pq['per_class_hard']}")
                if pq["pq"] > best_pq:
                    best_pq = pq["pq"]
                    _save_ckpt_v2(model, best_path, fold_idx, ep, pq,
                                  args.arch, tag="best")
            finally:
                if backup is not None:
                    ema.restore(model, backup)
        _save_ckpt_v2(model, last_path, fold_idx, ep,
                      {"pq": best_pq}, args.arch, tag="last")
        if stop:
            break

    if args.drop_last_at_end and best_path.exists():
        if last_path.exists():
            last_path.unlink()
        shutil.rmtree(out_dir / f"hf_config_{last_path.stem}",
                      ignore_errors=True)
        log(f"fold {fold_idx}: dropped last ckpt (kept {best_path.name})")

    log(f"fold {fold_idx}: DONE best_comp={best_pq:.4f} "
        f"elapsed={time.time()-t0:.0f}s")
    return best_pq


# ---------------------------------------------------------------- parallel
def _forward_args(args):
    out = []
    for k, v in vars(args).items():
        if k in ("folds", "fold", "parallel_gpus", "n_gpus"):
            continue
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            if v:
                out.append(flag)
        elif isinstance(v, list):
            out += [flag] + [str(x) for x in v]
        elif v is not None:
            out += [flag, str(v)]
    return out


def run_parallel(args):
    folds = list(args.folds)
    n_gpus = max(1, int(args.n_gpus))
    bad = []
    for ws in range(0, len(folds), n_gpus):
        wave = folds[ws:ws + n_gpus]
        procs, threads, logs = [], [], []
        for wi, f in enumerate(wave):
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(wi)
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
                   "--fold", str(f)] + _forward_args(args)
            lf = open(Path(args.out_dir) / f"fold{f}.log", "w",
                      encoding="utf-8")
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True,
                                 bufsize=1, env=env)

            def _pump(proc=p, fid=f, fp=lf):
                if proc.stdout is None:
                    return
                for line in proc.stdout:
                    fp.write(line)
                    fp.flush()
                    print(f"[fold{fid}] {line}", end="", flush=True)

            t = threading.Thread(target=_pump, daemon=True)
            t.start()
            procs.append((f, p))
            threads.append(t)
            logs.append(lf)
            log(f"spawned fold {f} on GPU {wi} pid={p.pid} -> fold{f}.log")
        for f, p in procs:
            rc = p.wait()
            if rc != 0:
                bad.append((f, rc))
        for t in threads:
            t.join(timeout=5)
        for lf in logs:
            lf.close()
        if bad:
            break
    if bad:
        log(f"PARALLEL FOLDS FAILED: {bad}")
        return 1
    log("all folds finished OK")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["ade", "coco"], default="ade")
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    ap.add_argument("--parallel-gpus", action="store_true")
    ap.add_argument("--n-gpus", type=int, default=2)
    ap.add_argument("--folds-json", default=None)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--extra-cache-dir", default=None)
    ap.add_argument("--extra-ids-json", default=None)
    ap.add_argument("--out-dir", default="ghani/task4/models/v2")
    ap.add_argument("--epochs", type=int, default=26)
    ap.add_argument("--img-size", type=int, default=896)
    ap.add_argument("--mask-lab-size", type=int, default=448)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--accum-steps", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--lr-head", type=float, default=1.5e-4)
    ap.add_argument("--min-lr-frac", type=float, default=0.05)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--drop-last-at-end", action="store_true")
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--grad-norm", type=float, default=0.1)
    ap.add_argument("--mosaic-p", type=float, default=0.22)
    ap.add_argument("--cutmix-p", type=float, default=0.18)
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--eval-max-images", type=int, default=None)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--max-train-hours", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()
    args.limit = args.limit or None

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    if args.parallel_gpus and args.folds and len(args.folds) > 1:
        return run_parallel(args)
    fold_list = [args.fold] if args.fold is not None else (args.folds or [0])
    folds = load_or_create_splits(seed=args.split_seed)
    if args.folds_json:
        folds = {k: int(v) for k, v in
                 json.loads(Path(args.folds_json).read_text())["folds"].items()}
    for f in fold_list:
        train_one_fold_v2(args, f, folds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
