"""v1 training runner: single-GPU / CPU / multi-GPU DDP (torchrun), AMP, resumable.

Examples:
  python train_v1.py --config tiny --smoke-test
  torchrun --nproc_per_node=2 train_v1.py --config v1_base --epochs 30
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler

_HERE = Path(__file__).resolve()
for _p in (_HERE.parent, _HERE.parent.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import splits as splits_mod  # noqa: E402
from common.tokenizer import VOCAB_SIZE  # noqa: E402
from dataset import EpisodeDataset, collate  # noqa: E402
from model import ModelConfig, Task3Transformer  # noqa: E402

SEED = 42


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=["v1_base", "tiny"], default="v1_base")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--eval-every-epochs", type=int, default=2)
    p.add_argument("--eval-n-machines", type=int, default=100)
    p.add_argument("--resume", default=None)
    p.add_argument("--max-train-hours", type=float, default=None)
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def _default_out_dir() -> Path:
    # ghani/task3/models/v1
    return Path(__file__).resolve().parents[2] / "models" / "v1"


def build_train_machines(train_df, split: dict, smoke_n: int | None = None):
    """Return list of (task_id, pairs) for all train_full machines."""
    tids = list(split["train_full"].keys())
    if smoke_n is not None:
        tids = tids[:smoke_n]
    gb = train_df.groupby("task_id", sort=False)
    machines = []
    for tid in tids:
        g = gb.get_group(tid)
        idxs = split["train_full"][tid]
        machines.append([(g.iloc[i]["input"], g.iloc[i]["output"]) for i in idxs])
    return machines


def lr_at(step: int, total_steps: int, lr: float, min_lr: float, warmup_frac: float) -> float:
    warmup = max(1, int(total_steps * warmup_frac))
    if step < warmup:
        return lr * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return min_lr + 0.5 * (lr - min_lr) * (1 + __import__("math").cos(__import__("math").pi * t))


def main() -> None:
    args = parse_args()
    torch.manual_seed(SEED)

    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        import torch.distributed as dist

        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        rank = dist.get_rank()
        world = dist.get_world_size()
        torch.cuda.set_device(rank) if torch.cuda.is_available() else None
    else:
        rank, world = 0, 1
    is_main = rank == 0

    cfg = ModelConfig.tiny() if (args.config == "tiny" or args.smoke_test) else ModelConfig.v1_base()
    epochs = args.epochs if args.smoke_test else (args.epochs or (2 if args.config == "tiny" else 30))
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
            split = splits_mod.load_split(data_dir=data_dir)
        dist.barrier()
        if not is_main:
            split = splits_mod.load_split(data_dir=data_dir)
    else:
        split = splits_mod.load_split(data_dir=data_dir)
    train_df = __import__("pandas").read_csv(data_dir / "train.csv", keep_default_na=False)

    smoke_n = 200 if args.smoke_test else None
    machines = build_train_machines(train_df, split, smoke_n=smoke_n)
    if is_main:
        print(f"[train] config={args.config} machines={len(machines)} epochs={epochs} "
              f"bs={args.batch_size} accum={grad_accum} world={world} smoke={args.smoke_test}")

    ds = EpisodeDataset(machines, max_seq_len=cfg.max_seq_len, seed=SEED)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=SEED) if ddp else None
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Task3Transformer(cfg).to(device)
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank] if device.type == "cuda" else None)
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

    ckpt_last = out_dir / "last_v1.pt"
    ckpt_best = out_dir / "best_v1.pt"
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
            print(f"[resume] from {args.resume} epoch={start_epoch} step={global_step} best={best_score:.4f}")

    if is_main:
        n_params = raw_model.num_params()
        print(f"[model] params={n_params/1e6:.2f}M device={device} amp={'bf16' if bf16 else 'fp16' if fp16 else 'fp32'}")

    t0 = time.time()
    quick_score = None
    last_epoch = start_epoch - 1
    for epoch in range(start_epoch, epochs):
        last_epoch = epoch
        if sampler is not None:
            sampler.set_epoch(epoch)
        ds.set_epoch(epoch)
        model.train()
        opt.zero_grad(set_to_none=True)
        run_loss = 0.0
        run_w = 0.0
        micro = 0
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=(device.type == "cuda")):
                logits, _ = model(batch["input_ids"], use_cache=False)
                # logits: [B,T,V] predicting targets at same positions (input=seq[:-1])
                ce = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]).float(),
                    batch["targets"].reshape(-1),
                    reduction="none",
                ).view_as(batch["targets"])
                w = batch["weights"]
                loss = (ce * w).sum() / w.sum().clamp_min(1.0)
                loss = loss / grad_accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            run_loss += loss.item() * grad_accum
            run_w += 1
            micro += 1
            if micro % grad_accum == 0:
                lr = lr_at(global_step, total_steps, args.lr, args.min_lr, args.warmup_frac)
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
            print(f"[epoch {epoch}] loss={run_loss/max(1,run_w):.4f} lr={lr_at(global_step, total_steps, args.lr, args.min_lr, args.warmup_frac):.2e} elapsed={time.time()-t0:.0f}s", flush=True)

        # quick validation
        quick_score = None
        eval_n = min(args.eval_n_machines, 20) if args.smoke_test else args.eval_n_machines
        if is_main and args.eval_every_epochs > 0 and (epoch + 1) % args.eval_every_epochs == 0:
            quick_score = quick_eval(raw_model, split, train_df, eval_n, device)

        # update best_score BEFORE saving last_v1.pt so it always records the latest
        improved = quick_score is not None and quick_score > best_score
        if improved:
            best_score = quick_score

        # save last
        if is_main:
            state = {
                "model_state_dict": raw_model.state_dict(),
                "config": vars(cfg) if hasattr(cfg, "__dict__") else cfg.__dict__,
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
                print(f"[epoch {epoch}] new best quick-val={quick_score:.4f} -> best_v1.pt", flush=True)

        # centralized stop decision on rank 0 + broadcast (avoids DDP/NCCL deadlock)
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
                print(f"[stop] max-train-hours {args.max_train_hours} reached after epoch {epoch}", flush=True)
            stop_early = True
            break

    # if the final epoch never ran quick_eval, run it once on rank 0
    if is_main and last_epoch >= start_epoch and quick_score is None and args.eval_every_epochs > 0:
        eval_n = min(args.eval_n_machines, 20) if args.smoke_test else args.eval_n_machines
        quick_score = quick_eval(raw_model, split, train_df, eval_n, device)
        if quick_score is not None and quick_score > best_score:
            best_score = quick_score
            state = {
                "model_state_dict": raw_model.state_dict(),
                "config": vars(cfg) if hasattr(cfg, "__dict__") else cfg.__dict__,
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
            print(f"[final] quick-val={quick_score:.4f} -> best_v1.pt", flush=True)

    # final eval on main rank: ONLY for --smoke-test (full --eval-val runs in notebook Cell 4)
    if is_main and args.smoke_test:
        try:
            from infer_v1 import run_eval_val
            metrics_path = out_dir / "val_metrics_v1.json"
            run_eval_val(raw_model, split, train_df, data_dir, device,
                         beam_size=2, n_perms=1,
                         max_val_machines=20, max_val_tr_machines=5,
                         out_path=metrics_path)
        except Exception as e:  # never crash training on eval failure
            print(f"[eval] skipped/failed: {e}", flush=True)

    if ddp:
        dist.barrier()
        dist.destroy_process_group()
    if is_main:
        print(f"[done] total time {(time.time()-t0)/60:.1f} min")


def quick_eval(model, split, train_df, n_machines: int, device, data_dir=None) -> float | None:
    """Fast val_T eval (beam=2, n_perms=1) on first n_machines sorted val_T ids."""
    try:
        from infer_v1 import predict_machine
        from common.metrics import accuracy_at_2

        if data_dir is None:
            data_dir = splits_mod.find_data_dir()
        tids = sorted(split["val_T"].keys())[:n_machines]
        tr = train_df if train_df is not None else __import__("pandas").read_csv(
            data_dir / "train.csv", keep_default_na=False)
        pairs_by_tid = splits_mod.build_pairs_by_tid(tr)
        ys, p1s, p2s = [], [], []
        model.eval()
        with torch.inference_mode():
            for tid in tids:
                info = split["val_T"][tid]
                all_pairs = pairs_by_tid[tid]
                sup = [all_pairs[i] for i in info["support"]]
                q_in = [all_pairs[i][0] for i in info["query"]]
                q_out = [all_pairs[i][1].split(" ")[-1] for i in info["query"]]
                preds = predict_machine(model, sup, q_in, device, beam_size=2, n_perms=1, seed=SEED)
                for (p1, p2, _), y in zip(preds, q_out):
                    ys.append(y); p1s.append(p1); p2s.append(p2)
        model.train()
        return accuracy_at_2(ys, p1s, p2s) if ys else None
    except Exception as e:
        print(f"[quick_eval] failed: {e}", flush=True)
        return None


if __name__ == "__main__":
    main()
