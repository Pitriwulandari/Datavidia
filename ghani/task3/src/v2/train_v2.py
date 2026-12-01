"""v2 training runner: DDP/AMP/resume, inherits all v1 fixes.

  python train_v2.py --config tiny --smoke-test
  torchrun --nproc_per_node=2 train_v2.py --config v2_base --epochs 60
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_HERE = Path(__file__).resolve()
for _p in (_HERE.parent, _HERE.parent.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import splits as splits_mod  # noqa: E402
from dataset_v2 import Task3V2Dataset, BucketBatchSampler, collate_v2  # noqa: E402
from model_v2 import ModelConfigV2, ModelV2, CONFIGS  # noqa: E402

SEED = 42


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=["v2_base", "tiny"], default="v2_base")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.10)
    p.add_argument("--label-smoothing", type=float, default=0.02)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--eval-every-epochs", type=int, default=2)
    p.add_argument("--eval-n-machines", type=int, default=40)
    p.add_argument("--resume", default=None)
    p.add_argument("--max-train-hours", type=float, default=None)
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def _default_out_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "models" / "v2"


def lr_at(step, total_steps, lr, min_lr, warmup_frac):
    warmup = max(1, int(total_steps * warmup_frac))
    if step < warmup:
        return lr * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * t))


def weighted_ls_ce(logits, targets, weights, eps):
    """Weighted label-smoothed CE per blueprint."""
    logp = F.log_softmax(logits.reshape(-1, logits.shape[-1]).float(), dim=-1)
    tgt = targets.reshape(-1)
    w = weights.reshape(-1)
    valid = w > 0
    safe_tgt = torch.where(valid, tgt, torch.zeros_like(tgt))
    nll = -logp.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)
    smooth = -logp.mean(dim=-1)
    tok_loss = (1.0 - eps) * nll + eps * smooth
    return (tok_loss * w).sum() / w.sum().clamp_min(1.0)


def main():
    args = parse_args()
    torch.manual_seed(SEED)

    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        import torch.distributed as dist
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        rank = dist.get_rank()
        world = dist.get_world_size()
        if torch.cuda.is_available():
            torch.cuda.set_device(rank)
    else:
        rank, world = 0, 1
    is_main = rank == 0

    cfg = CONFIGS["tiny"] if (args.config == "tiny" or args.smoke_test) else CONFIGS["v2_base"]
    epochs = args.epochs if args.smoke_test else (args.epochs or (2 if args.config == "tiny" else 36))
    if args.smoke_test:
        epochs = args.epochs or 2

    effective_bs = 64
    grad_accum = args.grad_accum or max(1, effective_bs // (args.batch_size * world))
    num_workers = args.num_workers
    if num_workers is None:
        num_workers = 2 if (os.name != "nt" and torch.cuda.is_available()) else 0

    out_dir = Path(args.out_dir) if args.out_dir else _default_out_dir()
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = splits_mod.find_data_dir() if args.data_dir is None else Path(args.data_dir)
    if ddp:
        if is_main:
            splits_mod.load_split(data_dir=data_dir)
        dist.barrier()
        if not is_main:
            splits_mod.load_split(data_dir=data_dir)
    else:
        splits_mod.load_split(data_dir=data_dir)

    smoke_n = 200 if args.smoke_test else None
    ds = Task3V2Dataset("train_full", seed=SEED, limit=smoke_n)
    sampler = BucketBatchSampler(ds, args.batch_size, world_size=world,
                                 rank=rank, seed=SEED)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_v2,
                        num_workers=num_workers,
                        pin_memory=torch.cuda.is_available(),
                        persistent_workers=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ModelV2(cfg).to(device)
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[rank] if device.type == "cuda" else None)
    raw_model = model.module if ddp else model

    use_amp = device.type == "cuda"
    sm_major = torch.cuda.get_device_capability(device)[0] if use_amp else 0
    bf16 = use_amp and torch.cuda.is_bf16_supported() and sm_major >= 8
    fp16 = use_amp and not bf16
    scaler = torch.amp.GradScaler("cuda", enabled=fp16) if fp16 else None
    autocast_dtype = torch.bfloat16 if bf16 else (torch.float16 if fp16 else torch.float32)

    fused_ok = device.type == "cuda" and sm_major >= 7
    try:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                                weight_decay=args.weight_decay, fused=fused_ok)
    except RuntimeError:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                                weight_decay=args.weight_decay, fused=False)

    steps_per_epoch = max(1, len(loader) // grad_accum)
    total_steps = steps_per_epoch * epochs
    start_epoch, global_step = 0, 0
    best_score = -1.0

    ckpt_last = out_dir / "last_v2.pt"
    ckpt_best = out_dir / "best_v2.pt"
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            opt.load_state_dict(ckpt["optimizer_state_dict"])
        if scaler is not None and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt.get("epoch", -1) + 1
        global_step = ckpt.get("global_step", start_epoch * steps_per_epoch)
        best_score = ckpt.get("best_score", -1.0)
        if is_main:
            print(f"[resume] from {args.resume} epoch={start_epoch} "
                  f"step={global_step} best={best_score:.4f}")

    if is_main:
        n_params = sum(p.numel() for p in raw_model.parameters())
        print(f"[train] config={args.config} machines={len(ds)} epochs={epochs} "
              f"bs={args.batch_size} accum={grad_accum} world={world} "
              f"smoke={args.smoke_test}")
        print(f"[model] params={n_params/1e6:.2f}M device={device} "
              f"amp={'bf16' if bf16 else 'fp16' if fp16 else 'fp32'}")

    t0 = time.time()
    quick_score = None
    last_epoch = start_epoch - 1
    for epoch in range(start_epoch, epochs):
        last_epoch = epoch
        sampler.set_epoch(epoch)
        model.train()
        opt.zero_grad(set_to_none=True)
        run_loss = 0.0
        run_w = 0
        micro = 0
        for batch in loader:
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                     for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=autocast_dtype,
                                enabled=(device.type == "cuda")):
                logits = model(
                    batch["enc_ids"], batch["enc_role"], batch["enc_wpos"],
                    batch["enc_cpos"], batch["enc_rcpos"], batch["enc_pad_mask"],
                    batch["dec_ids"], batch["dec_role"], batch["dec_wpos"],
                    batch["dec_cpos"], batch["dec_rcpos"],
                    enc_idx=batch["enc_idx"])
                loss = weighted_ls_ce(logits, batch["dec_targets"],
                                      batch["dec_weights"], args.label_smoothing)
                loss = loss / grad_accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            run_loss += loss.item() * grad_accum
            run_w += 1
            micro += 1
            if micro % grad_accum == 0:
                lr = lr_at(global_step, total_steps, args.lr, args.min_lr,
                           args.warmup_frac)
                for g in opt.param_groups:
                    g["lr"] = lr
                if scaler is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
        if is_main:
            print(f"[epoch {epoch}] loss={run_loss/max(1,run_w):.4f} "
                  f"lr={lr_at(global_step, total_steps, args.lr, args.min_lr, args.warmup_frac):.2e} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)

        quick_score = None
        eval_n = min(args.eval_n_machines, 20) if args.smoke_test else args.eval_n_machines
        if is_main and args.eval_every_epochs > 0 and (epoch + 1) % args.eval_every_epochs == 0:
            quick_score = quick_eval(raw_model, data_dir, eval_n, device, world,
                                     pairs_by_tid=ds.mp._pairs_by_tid)

        improved = quick_score is not None and quick_score > best_score
        if improved:
            best_score = quick_score

        if is_main:
            state = {
                "model_state_dict": raw_model.state_dict(),
                "config": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
                "epoch": epoch,
                "global_step": global_step,
                "best_score": best_score,
                "seed": SEED,
                "args": vars(args),
                "optimizer_state_dict": opt.state_dict(),
            }
            if scaler is not None:
                state["scaler_state_dict"] = scaler.state_dict()
            torch.save(state, ckpt_last)
            if improved:
                torch.save({**state, "val_score": quick_score}, ckpt_best)
                print(f"[epoch {epoch}] new best quick-val={quick_score:.4f} -> best_v2.pt",
                      flush=True)

        if ddp:
            dist.barrier()
        stop_flag = torch.tensor(
            [1 if (args.max_train_hours is not None
                   and (time.time() - t0) / 3600.0 >= args.max_train_hours) else 0],
            dtype=torch.int32, device=device)
        if ddp:
            dist.broadcast(stop_flag, src=0)
        if int(stop_flag.item()) == 1:
            if is_main:
                print(f"[stop] max-train-hours {args.max_train_hours} reached "
                      f"after epoch {epoch}", flush=True)
            break

    if is_main and last_epoch >= start_epoch and quick_score is None and args.eval_every_epochs > 0:
        eval_n = min(args.eval_n_machines, 20) if args.smoke_test else args.eval_n_machines
        quick_score = quick_eval(raw_model, data_dir, eval_n, device, world,
                                 pairs_by_tid=ds.mp._pairs_by_tid)
        if quick_score is not None and quick_score > best_score:
            best_score = quick_score
            state = {
                "model_state_dict": raw_model.state_dict(),
                "config": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
                "epoch": last_epoch,
                "global_step": global_step,
                "best_score": best_score,
                "seed": SEED,
                "args": vars(args),
                "optimizer_state_dict": opt.state_dict(),
                "val_score": quick_score,
            }
            if scaler is not None:
                state["scaler_state_dict"] = scaler.state_dict()
            torch.save(state, ckpt_best)
            torch.save({k: v for k, v in state.items() if k != "val_score"}, ckpt_last)
            print(f"[final] quick-val={quick_score:.4f} -> best_v2.pt", flush=True)

    if is_main and args.smoke_test:
        try:
            from infer_v2 import run_eval_val
            import pandas as pd
            metrics_path = out_dir / "val_metrics_v2.json"
            split = splits_mod.load_split()
            train_df = pd.read_csv(Path(data_dir) / "train.csv",
                                   keep_default_na=False)
            run_eval_val(raw_model, split, train_df, data_dir, device,
                         beam_size=2, n_perms=1,
                         max_val_machines=10, max_val_tr_machines=3,
                         out_path=metrics_path)
        except Exception as e:
            print(f"[eval] skipped/failed: {e}", flush=True)

    if ddp:
        dist.barrier()
        dist.destroy_process_group()
    if is_main:
        print(f"[done] total time {(time.time()-t0)/60:.1f} min")


def quick_eval(model, data_dir, n_machines: int, device, world: int = 1,
               pairs_by_tid: dict | None = None):
    """Fast val_T eval (beam=2, n_perms=1) on first n sorted val_T ids."""
    try:
        import pandas as pd
        from infer_v2 import predict_machine_v2
        from common.metrics import accuracy_at_2
        from common import splits as splits_mod

        split = splits_mod.load_split()
        if pairs_by_tid is None:
            tr = pd.read_csv(Path(data_dir) / "train.csv", keep_default_na=False)
            pairs_by_tid = splits_mod.build_pairs_by_tid(tr)
        tids = sorted(split["val_T"].keys())[:n_machines]
        ys, p1s, p2s = [], [], []
        model.eval()
        with torch.inference_mode():
            for tid in tids:
                info = split["val_T"][tid]
                all_pairs = pairs_by_tid[tid]
                sup = [all_pairs[i] for i in info["support"]]
                q_in = [all_pairs[i][0] for i in info["query"]]
                q_out = [all_pairs[i][1].split(" ")[-1] for i in info["query"]]
                preds = predict_machine_v2(model, sup, q_in, device,
                                           beam_size=2, n_perms=1, seed=SEED)
                for (p1, p2, _), y in zip(preds, q_out):
                    ys.append(y); p1s.append(p1); p2s.append(p2)
        model.train()
        return accuracy_at_2(ys, p1s, p2s) if ys else None
    except Exception as e:
        print(f"[quick_eval] failed: {e}", flush=True)
        return None


if __name__ == "__main__":
    main()
