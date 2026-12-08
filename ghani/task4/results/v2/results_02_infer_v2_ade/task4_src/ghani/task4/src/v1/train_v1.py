"""Task-4 v1 training — Mask2Former Swin-Large panoptic, 5-fold CV.

Single-fold entry point:
    python train_v1.py --fold 0 [--epochs 12 ...]
Parallel orchestrator (Kaggle 2xT4):
    python train_v1.py --folds 0 1 --parallel-gpus ...
    -> spawns one subprocess per fold with CUDA_VISIBLE_DEVICES=k,
       streams live stdout (Popen), waits for all, returns max rc.

Loss pipeline (fp32 guard): the backbone runs under AMP autocast, then
class/mask query logits are cast to float32 and the HF criterion
(Hungarian matching + focal/dice/BCE) runs OUTSIDE autocast — identical
to the model's internal loss but with fp32 logits.

Offline-friendly: checkpoints store the HF config dict; inference
rebuilds Mask2FormerConfig.from_dict (zero download).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent
for _p in [_SRC, _SRC / "common", _HERE]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from v1 import MODEL_ID, HF_TO_CAT                     # noqa: E402
from v1.dataset_v1 import (Task4V1Dataset, collate_v1, load_gt_map,
                         default_cache_dir, default_data_dir)  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- model
def build_model(tiny=False, pretrained=True, local_files_only=False):
    """Return (model, image_processor_or_None).

    pretrained=True -> from_pretrained(MODEL_ID, num_labels=4,
    ignore_mismatched_sizes=True). tiny=True -> random-init config for
    smoke tests only (never used for real training)."""
    import torch
    from transformers import (Mask2FormerConfig,
                              Mask2FormerForUniversalSegmentation,
                              Mask2FormerImageProcessor)
    if tiny:
        cfg = Mask2FormerConfig(
            backbone_config={
                "model_type": "swin",
                "image_size": 224, "patch_size": 4,
                "embed_dim": 32, "depths": [1, 1, 1, 1],
                "num_heads": [2, 2, 4, 8], "window_size": 7,
                "use_absolute_embeddings": False,
                "out_features": ["stage1", "stage2", "stage3", "stage4"],
            },
            feature_size=64, mask_feature_size=64, hidden_dim=64,
            encoder_layers=1, decoder_layers=2,
            encoder_feedforward_dim=128, dim_feedforward=128,
            num_attention_heads=4, num_queries=16,
            feature_strides=[4, 8, 16, 32], common_stride=4,
            id2label={i: f"c{i}" for i in range(4)},
            label2id={f"c{i}": i for i in range(4)},
        )
        model = Mask2FormerForUniversalSegmentation(cfg)
        proc = Mask2FormerImageProcessor()
        return model, proc
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        MODEL_ID, num_labels=4, ignore_mismatched_sizes=True,
        local_files_only=local_files_only)
    model.config.id2label = {0: "Alfa", 1: "Beta", 2: "Gama", 3: "Delta"}
    model.config.label2id = {"Alfa": 0, "Beta": 1, "Gama": 2, "Delta": 3}
    try:
        proc = Mask2FormerImageProcessor.from_pretrained(MODEL_ID)
    except Exception:
        proc = Mask2FormerImageProcessor()
    return model, proc


def build_model_from_ckpt(ckpt_path):
    """Offline rebuild: config dict stored inside checkpoint."""
    import torch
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


def split_param_groups(model):
    """Split trainable params into Swin backbone encoder vs head/decoder."""
    bb, head = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (bb if "pixel_level_module.encoder" in n else head).append(p)
    assert len(bb) > 0 and len(head) > 0, (
        f"param group split failed: bb={len(bb)} head={len(head)}")
    return bb, head


# ---------------------------------------------------------------- data
def make_datasets(args, folds, fold_idx):
    from common.splits import train_val_ids
    data_dir = args.data_dir or default_data_dir()
    cache_dir = args.cache_dir or str(default_cache_dir())
    tr_ids, va_ids = train_val_ids(folds, fold_idx)
    if args.limit:
        tr_ids, va_ids = tr_ids[: args.limit], va_ids[: args.limit]
    gt_map = load_gt_map(data_dir, va_ids) if not args.no_gt_map else {}
    tr = Task4V1Dataset(cache_dir, tr_ids, data_dir=data_dir,
                        train=True, img_size=args.img_size,
                        mask_lab_size=args.mask_lab_size,
                        mosaic_p=args.mosaic_p, seed=args.seed,
                        pool_ids=tr_ids)
    va = Task4V1Dataset(cache_dir, va_ids, data_dir=data_dir,
                        train=False, img_size=args.img_size,
                        mask_lab_size=args.mask_lab_size,
                        seed=args.seed, gt_map=gt_map)
    return tr, va, tr_ids, va_ids


# ---------------------------------------------------------------- loss
def forward_loss_fp32(model, batch, device):
    """Autocast forward (no labels) -> cast logits fp32 -> HF criterion.

    Returns (loss, loss_dict). Identical math to model.forward with
    labels, but logits are fp32 inside the criterion."""
    import torch
    pv = batch["pixel_values"].to(device, non_blocking=True)
    pm = batch["pixel_mask"].to(device, non_blocking=True)
    amp = device.type == "cuda"
    with torch.autocast(device_type="cuda" if amp else "cpu",
                        dtype=torch.float16, enabled=amp):
        base = model.model(
            pixel_values=pv, pixel_mask=pm,
            output_hidden_states=True, return_dict=True)
    # ---- fp32 loss section -------------------------------------------
    class_logits = tuple(
        model.class_predictor(do.transpose(0, 1)).float()
        for do in base.transformer_decoder_intermediate_states)
    mask_logits = tuple(m.float() for m in base.masks_queries_logits)
    aux = model.get_auxiliary_logits(class_logits, mask_logits)
    mask_labels = [m.to(device=device, dtype=torch.float32)
                   for m in batch["mask_labels"]]
    class_labels = [c.to(device) for c in batch["class_labels"]]
    loss_dict = model.get_loss_dict(
        masks_queries_logits=mask_logits[-1],
        class_queries_logits=class_logits[-1],
        mask_labels=mask_labels,
        class_labels=class_labels,
        auxiliary_predictions=aux)
    loss = model.get_loss(loss_dict)
    return loss, loss_dict


@torch.no_grad()
def _predict_panoptic(model, proc, pixel_values, target_hw, threshold=0.35):
    """One image -> list of pred segment dicts at native (H,W)."""
    import torch
    amp = pixel_values.is_cuda
    T_h, T_w = int(pixel_values.shape[-2]), int(pixel_values.shape[-1])
    H0, W0 = int(target_hw[0]), int(target_hw[1])
    with torch.autocast(device_type="cuda" if amp else "cpu",
                        dtype=torch.float16, enabled=amp):
        out = model(pixel_values=pixel_values,
                    pixel_mask=torch.ones(
                        pixel_values.shape[0], T_h, T_w,
                        device=pixel_values.device))
    res = proc.post_process_panoptic_segmentation(
        out, threshold=threshold, label_ids_to_fuse={0},
        target_sizes=[(T_h, T_w)])[0]
    seg_map = res["segmentation"].cpu().numpy().astype(np.int32)
    fit = min(T_h / max(1, H0), T_w / max(1, W0))
    nH = max(1, min(T_h, int(round(H0 * fit))))
    nW = max(1, min(T_w, int(round(W0 * fit))))
    y0 = max(0, (T_h - nH) // 2)
    x0 = max(0, (T_w - nW) // 2)
    seg_crop = seg_map[y0:y0 + nH, x0:x0 + nW]
    if (nH, nW) != (H0, W0):
        seg_nat = cv2.resize(seg_crop, (W0, H0),
                             interpolation=cv2.INTER_NEAREST)
    else:
        seg_nat = seg_crop

    segs = []
    stuff_mask = None
    for info in res["segments_info"]:
        sid = int(info["id"])
        hf_id = int(info.get("label_id", info.get("category_id", -1)))
        comp_cat = HF_TO_CAT.get(hf_id)
        if comp_cat is None:
            continue
        mask = (seg_nat == sid)
        if not mask.any():
            continue
        if comp_cat == 1:
            stuff_mask = mask if stuff_mask is None else (stuff_mask | mask)
        else:
            segs.append({"category_id": comp_cat, "mask": mask.astype(bool)})
    if stuff_mask is not None and stuff_mask.any():
        segs.append({"category_id": 1, "mask": stuff_mask.astype(bool)})
    return segs


@torch.no_grad()
def evaluate_val(model, proc, va_ds, device, max_images=None,
                 desc="val"):
    """Native-resolution PQ on the val fold (single centered letterbox)."""
    import torch
    from common.pq_metric import pq_score
    from common.rle import encode_rle
    model.eval()
    gt_d, pr_d = {}, {}
    n = len(va_ds) if max_images is None else min(max_images, len(va_ds))
    for i in range(n):
        item = va_ds[i]
        pv = item["pixel_values"].unsqueeze(0).to(device)
        H0, W0 = int(item["orig_hw"][0]), int(item["orig_hw"][1])
        pred = _predict_panoptic(model, proc, pv, (H0, W0))
        pred_rle = [
            {"category_id": int(s["category_id"]),
             "segmentation": {"size": [H0, W0],
                              "counts": encode_rle(s["mask"])}}
            for s in pred
        ]
        del pred
        iid = item["image_id"]
        gt_d[iid] = ((H0, W0), item["gt_segments"])
        pr_d[iid] = ((H0, W0), pred_rle)
        if (i + 1) % 20 == 0:
            log(f"  {desc} {i + 1}/{n}")
    model.train()
    return pq_score(gt_d, pr_d, strict=True)


# ---------------------------------------------------------------- train
def train_one_fold(args, fold_idx, folds):
    import torch
    from torch.utils.data import DataLoader
    from common.splits import load_or_create_splits

    torch.manual_seed(args.seed + fold_idx)
    np.random.seed(args.seed + fold_idx)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.folds_json:
        folds = json.loads(Path(args.folds_json).read_text())["folds"]
        folds = {k: int(v) for k, v in folds.items()}
    else:
        folds = load_or_create_splits(seed=args.split_seed)

    out_dir = Path(args.out_dir) / f"fold{fold_idx}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"fold {fold_idx}: out={out_dir} device={device}")

    model, proc = build_model(tiny=args.tiny,
                              pretrained=not args.tiny,
                              local_files_only=args.local_files_only)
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

    tr_ds, va_ds, tr_ids, va_ids = make_datasets(args, folds, fold_idx)
    log(f"fold {fold_idx}: train={len(tr_ds)} val={len(va_ds)}")

    dl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.workers, collate_fn=collate_v1,
                    pin_memory=(device.type == "cuda"),
                    persistent_workers=False,
                    drop_last=False)

    # ---- param groups: backbone vs head -------------------------------
    bb, head = split_param_groups(model)
    log(f"fold {fold_idx}: backbone params={sum(p.numel() for p in bb)/1e6:.1f}M "
        f"head params={sum(p.numel() for p in head)/1e6:.1f}M")
    opt = torch.optim.AdamW(
        [{"params": bb, "lr": args.lr_backbone},
         {"params": head, "lr": args.lr_head}],
        weight_decay=args.weight_decay)

    steps_per_epoch = max(1, int(np.ceil(len(dl) / args.accum_steps)))
    total_steps = steps_per_epoch * args.epochs
    # 5% linear warmup unless overridden
    warmup = args.warmup_steps or max(1, int(0.05 * total_steps))
    warmup = min(warmup, total_steps // 10)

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
    best_pq = -1.0
    step = 0
    t0 = time.time()
    stop = False
    for ep in range(args.epochs):
        tr_ds.set_epoch(ep)
        opt.zero_grad(set_to_none=True)
        ep_loss, ep_n = 0.0, 0
        for bi, batch in enumerate(dl):
            frac = lr_at(step)
            for gi, g in enumerate(opt.param_groups):
                base_lr = args.lr_backbone if gi == 0 else args.lr_head
                g["lr"] = max(args.min_lr, base_lr * frac)
            # NOTE: forward_loss_fp32 manages its own autocast region —
            # wrapping it in an outer autocast would keep the fp32 loss
            # section under fp16 casting and defeat the fp32 guard.
            loss, loss_dict = forward_loss_fp32(model, batch, device)
            scaler.scale(loss / args.accum_steps).backward()
            if (bi + 1) % args.accum_steps == 0 or bi == len(dl) - 1:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()), args.grad_norm)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1
            ep_loss += float(loss.detach())
            ep_n += 1
            if args.max_train_hours and \
                    (time.time() - t0) > args.max_train_hours * 3600:
                log(f"fold {fold_idx}: max-train-hours reached ep{ep}")
                stop = True
                break
        log(f"fold {fold_idx} ep{ep}: loss={ep_loss/max(1,ep_n):.4f} "
            f"step={step}/{total_steps} elapsed={time.time()-t0:.0f}s")

        do_eval = ((ep + 1) % args.eval_every == 0) or (ep == args.epochs - 1)
        if do_eval and not args.skip_eval:
            pq = evaluate_val(model, proc, va_ds, device,
                              max_images=args.eval_max_images,
                              desc=f"fold{fold_idx}-val")
            log(f"fold {fold_idx} ep{ep}: VAL PQ={pq['pq']:.4f} "
                f"per_class={ {c: round(v['PQ'],4) for c,v in pq['per_class'].items()} }")
            if pq["pq"] > best_pq:
                best_pq = pq["pq"]
                _save_ckpt(model, out_dir /
                           f"best_v1_fold{fold_idx}.pt",
                           fold_idx, ep, pq)
        # always keep last
        _save_ckpt(model, out_dir / f"last_v1_fold{fold_idx}.pt",
                   fold_idx, ep, {"pq": best_pq}, tag="last")
        if stop:
            break

    # OOF preds are produced by infer_v1.py --folds (separate pass).
    log(f"fold {fold_idx}: DONE best_pq={best_pq:.4f} "
        f"elapsed={time.time()-t0:.0f}s")
    return best_pq


def _save_ckpt(model, path, fold_idx, epoch, pq, tag="best"):
    import torch
    # compact weights-only checkpoint: float tensors -> fp16 (~430MB for
    # Swin-L), non-float tensors (e.g. num_batches_tracked) kept as-is.
    sd = {}
    for k, v in model.state_dict().items():
        v = v.cpu()
        sd[k] = v.half() if v.is_floating_point() else v
    payload = {
        "model": sd,
        "config": model.config.to_dict(),
        "fold": fold_idx, "epoch": epoch, "pq": pq, "tag": tag,
        "model_id": MODEL_ID,
    }
    torch.save(payload, path)
    # also dump a standalone HF config for zero-download offline rebuild
    cfg_dir = path.parent / f"hf_config_{path.stem}"
    cfg_dir.mkdir(exist_ok=True)
    (cfg_dir / "config.json").write_text(
        json.dumps(model.config.to_dict(), indent=2))


# ---------------------------------------------------------------- parallel
def run_parallel(args):
    """Spawn folds in sequential waves of n_gpus, one fold per GPU, with live stdout."""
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
        log(f"PARALLEL FOLDS FAILED: {bad}")
        return 1
    log("all folds finished OK")
    return 0


def _forward_args(args):
    """Rebuild CLI args for a single-fold subprocess."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    ap.add_argument("--parallel-gpus", action="store_true")
    ap.add_argument("--n-gpus", type=int, default=2)
    ap.add_argument("--folds-json", default=None)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out-dir", default="ghani/task4/models/v1")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--img-size", type=int, default=896)
    ap.add_argument("--mask-lab-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--accum-steps", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--min-lr-frac", type=float, default=0.05)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup-steps", type=int, default=0,
                    help="0 -> auto five-percent of total steps")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--grad-norm", type=float, default=0.1)
    ap.add_argument("--mosaic-p", type=float, default=0.20)
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--eval-max-images", type=int, default=None)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--max-train-hours", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-gt-map", action="store_true")
    ap.add_argument("--tiny", action="store_true",
                    help="random-init tiny config (smoke tests only)")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()
    args.limit = args.limit or None

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    if args.parallel_gpus and args.folds and len(args.folds) > 1:
        return run_parallel(args)
    fold_list = [args.fold] if args.fold is not None else (args.folds or [0])
    from common.splits import load_or_create_splits
    folds = load_or_create_splits(seed=args.split_seed)
    if args.folds_json:
        folds = {k: int(v) for k, v in
                 json.loads(Path(args.folds_json).read_text())["folds"].items()}
    for f in fold_list:
        train_one_fold(args, f, folds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
