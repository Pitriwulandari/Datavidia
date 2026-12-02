"""v4 training — Pure Encoder Support-Attending, mixture+len loss.

DDP/AMP/cosine/resume/time-budget; (idx,epoch) sampler defeats
persistent_workers freeze; full val eval every `eval_every` epochs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

_SRC = Path(__file__).resolve().parents[1]
import sys
for _p in [_SRC, _SRC / "v4"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import splits as splits_mod                     # noqa: E402
from dataset_v4 import TrainV4Dataset, ValT4Dataset, collate_v4, BucketBatchSampler  # noqa: E402
from model_v4 import V4Model, CONFIGS, v4_loss, count_params  # noqa: E402

SEED = 42


def _is_main():
    return (not dist.is_initialized()) or dist.get_rank() == 0


def _ddp_setup():
    if "RANK" in os.environ:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        return True
    return False


def _move(batch, device):
    out = {}
    for k, v in batch.items():
        if k == "meta":
            continue
        out[k] = v.to(device, non_blocking=True) if torch.is_tensor(v) else v
    return out


def run_eval(model, split, train_df, device, n_perms=1, max_t=None,
             max_tr=None, out_prefix=None):
    """Full val on rank0 via infer_v4 (single process)."""
    from infer_v4 import run_eval_val
    kw = {}
    if out_prefix:
        kw = {"out_path": f"{out_prefix}_metrics.json",
              "out_probs": f"{out_prefix}_probs.json"}
    return run_eval_val(model, split, train_df, None, device,
                        n_perms=n_perms, max_val_machines=max_t,
                        max_val_tr_machines=max_tr, **kw)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="v4_base")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--wd", type=float, default=0.10)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--label-smooth", type=float, default=0.02)
    p.add_argument("--mix-warmup-epochs", type=int, default=3)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--max-len", type=int, default=1920)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=3)
    p.add_argument("--eval-n-perms", type=int, default=1)
    p.add_argument("--eval-max-t", type=int, default=None)
    p.add_argument("--eval-max-tr", type=int, default=None)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--smoke-machines", type=int, default=64)
    p.add_argument("--smoke-epochs", type=int, default=2)
    p.add_argument("--max-train-hours", type=float, default=8.0)
    p.add_argument("--resume", default=None)
    p.add_argument("--out-dir", default="models_v4")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()

    ddp = _ddp_setup()
    rank = dist.get_rank() if ddp else 0
    world = dist.get_world_size() if ddp else 1
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(rank)
    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    cfg = dict(CONFIGS[args.config])
    if args.dropout is not None:
        cfg["dropout"] = args.dropout
    if args.grad_checkpoint:
        cfg["grad_checkpoint"] = True
    model = V4Model(**cfg)
    if ddp:
        model = model.to(device)
        model = DDP(model, device_ids=[rank] if device.type == "cuda" else None)
    else:
        model = model.to(device)
    raw = model.module if ddp else model
    if _is_main():
        print(f"[model] params={count_params(raw)/1e6:.2f}M "
              f"device={device} config={args.config}", flush=True)

    n_machines = args.smoke_machines if args.smoke_test else None
    ds = TrainV4Dataset(seed=args.seed, max_len=args.max_len,
                        smoke_machines=n_machines)
    sampler = BucketBatchSampler(ds, args.batch_size, seed=args.seed,
                                 rank=rank, world_size=world)
    if args.smoke_test:
        loader = DataLoader(ds, batch_sampler=sampler, num_workers=0,
                            collate_fn=collate_v4)
    else:
        loader = DataLoader(ds, batch_sampler=sampler,
                            num_workers=args.num_workers,
                            collate_fn=collate_v4,
                            pin_memory=(device.type == "cuda"),
                            persistent_workers=True,
                            prefetch_factor=2)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.wd, betas=(0.9, 0.95),
                            fused=(device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 7))
    epochs = args.smoke_epochs if args.smoke_test else args.epochs
    steps_per_epoch = len(sampler)
    opt_steps_per_epoch = max(1, math.ceil(steps_per_epoch / args.accum))
    total_steps = max(1, epochs * opt_steps_per_epoch)
    warmup = max(1, int(total_steps * 0.05))

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        t = (step - warmup) / max(1, total_steps - warmup)
        c = min(1.0, t)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (
            1 + math.cos(math.pi * c))

    start_epoch, global_step, best = 0, 0, -1.0
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        raw.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        start_epoch = ck.get("epoch", 0) + 1
        global_step = ck.get("global_step", 0)
        best = ck.get("best_score", -1.0)
        if _is_main():
            print(f"[resume] {args.resume} epoch={start_epoch} "
                  f"step={global_step} best={best:.4f}", flush=True)

    out_dir = Path(args.out_dir)
    if _is_main():
        out_dir.mkdir(parents=True, exist_ok=True)
    use_amp = device.type == "cuda"
    amp_dtype = (torch.bfloat16
                 if torch.cuda.is_bf16_supported()
                 and torch.cuda.get_device_capability(device)[0] >= 8
                 else torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    train_df = pd.read_csv(splits_mod.find_data_dir() / "train.csv",
                           keep_default_na=False) if _is_main() else None
    split = splits_mod.load_split() if _is_main() else None

    t_start = time.time()
    for epoch in range(start_epoch, epochs):
        sampler.set_epoch(epoch)
        model.train()
        ep_loss, nb, len_acc_sum = 0.0, 0, 0.0
        opt.zero_grad(set_to_none=True)
        for bi, batch in enumerate(loader):
            batch = _move(batch, device)
            warm = 0.05 if epoch < 3 else 0.05 * max(0.0, (6 - epoch) / 3.0)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits, mix, len_logits, _ = model(batch)
                loss, aux = v4_loss(logits, mix, len_logits, batch["y"],
                                    batch["yw"], batch["y_len"],
                                    eps=args.label_smooth, warmup=warm)
                loss = loss / args.accum
            scaler.scale(loss).backward()
            if (bi + 1) % args.accum == 0 or bi == len(loader) - 1:
                for g in opt.param_groups:
                    g["lr"] = lr_at(global_step)
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                global_step += 1
            ep_loss += loss.item() * args.accum
            nb += 1
            len_acc_sum += float(aux.get("len_acc", 0.0))
        if ddp:
            dist.barrier()
        if _is_main():
            msg = (f"[epoch {epoch}] loss={ep_loss/max(1,nb):.4f} "
                   f"len_acc={len_acc_sum/max(1,nb):.3f} "
                   f"lr={lr_at(global_step):.2e} "
                   f"elapsed={time.time()-t_start:.0f}s")
            print(msg, flush=True)
            ck_last = {"model": raw.state_dict(), "opt": opt.state_dict(),
                       "epoch": epoch, "global_step": global_step,
                       "config": cfg, "best_score": best}
            torch.save(ck_last, out_dir / "last_v4.pt")
            # full val every eval_every epochs (rank0 only, no DDP hang:
            # barrier above already synced; eval is local)
            do_eval = (epoch % args.eval_every == args.eval_every - 1
                       or epoch == epochs - 1)
            if do_eval and not args.smoke_test:
                model.eval()
                rep = run_eval(raw, split, train_df, device,
                               n_perms=args.eval_n_perms,
                               max_t=args.eval_max_t, max_tr=args.eval_max_tr,
                               out_prefix=str(out_dir / f"val_e{epoch}"))
                score = rep.get("composite") or 0.0
                # unique_pred2_rate from probs file
                upr = None
                pp = Path(f"{out_dir}/val_e{epoch}_probs.json")
                try:
                    _pr = json.loads(pp.read_text())
                    vals = [v for v in _pr.values() if isinstance(v, dict)
                            and "p1" in v and "p2" in v]
                    if vals:
                        upr = sum(1 for v in vals if v["p1"] != v["p2"])                             / len(vals)
                except Exception:
                    pass
                print(f"[epoch {epoch}] val composite={score:.4f} "
                      f"T={rep['T'].get('acc2')} TR={rep['TR'].get('acc2')} "
                      f"len_acc={len_acc_sum/max(1,nb):.3f} "
                      f"unique_pred2={upr if upr is None else round(upr,3)}",
                      flush=True)
                if score > best:
                    best = score
                    ck_best = dict(ck_last)
                    ck_best["best_score"] = best
                    torch.save(ck_best, out_dir / "best_v4.pt")
                    print(f"[epoch {epoch}] new best -> best_v4.pt", flush=True)
                model.train()
            elif args.smoke_test and do_eval:
                model.eval()
                rep = run_eval(raw, split, train_df, device, n_perms=1,
                               max_t=8, max_tr=4,
                               out_prefix=str(out_dir / "val_smoke"))
                print(f"[smoke] val={rep.get('composite')}", flush=True)
                model.train()
        # time budget — ALL ranks participate (broadcast, no DDP deadlock)
        stop_flag = torch.zeros(1, dtype=torch.long, device=device)
        if _is_main() and (time.time() - t_start) > args.max_train_hours * 3600:
            print("[time-budget] reached — stopping", flush=True)
            stop_flag.fill_(1)
        if ddp:
            dist.broadcast(stop_flag, src=0)
        if stop_flag.item() == 1:
            break
        if ddp:
            dist.barrier()
    if _is_main():
        print(f"[done] best={best:.4f} epochs_done={epoch+1}", flush=True)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
