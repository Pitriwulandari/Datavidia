"""Task-4 v1 inference — TTA (D4) + Mask-WBF consensus + OOF + test.

Modes:
  --mode oof   : each val-fold image predicted ONLY by its own fold ckpt
                 (+TTA consensus). Writes oof_predictions.json AND runs
                 the post-processing threshold sweep -> postproc_v1.json.
  --mode test  : every test image predicted by ALL available fold ckpts
                 (+TTA) fused by Mask-WBF consensus -> submission CSV
                 validated by common/submission.py.

Pipeline per image:
  cached/img (<=1280) -> 8 D4 variants -> deterministic center letterbox
  896 -> Mask2Former -> per-query (class prob, mask prob) candidates ->
  inverse-D4 -> native-res bool masks -> Mask-WBF clustering (same-class
  IoU>0.5, score-weighted mask vote) -> greedy zero-overlap paint ->
  <=1 Stuff -> RLE segments.

Everything runs offline from checkpoint['config'] (no HF download).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as Fn

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent
for _p in [_SRC, _SRC / "common", _HERE]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from v1 import HF_TO_CAT, CAT_TO_HF, MODEL_ID            # noqa: E402
from v1.dataset_v1 import load_gt_map, default_cache_dir, default_data_dir  # noqa: E402
from v1.train_v1 import build_model_from_ckpt             # noqa: E402
from common.splits import load_or_create_splits, train_val_ids  # noqa: E402
from common.rle import encode_rle                        # noqa: E402

IMAGE_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGE_STD = np.array([0.229, 0.224, 0.225], np.float32)
T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


# ------------------------------------------------------------ transforms
def d4_apply(img, variant):
    """variant = (rot_k, flip_lr). rot90 k then optional fliplr."""
    k, flip = variant
    if k:
        img = np.rot90(img, k)
    if flip:
        img = np.fliplr(img)
    return np.ascontiguousarray(img)


def d4_invert(mask, variant, out_hw):
    "" "Inverse of d4_apply for a mask; returns (Hc,Wc)->resize->out_hw."""
    k, flip = variant
    if flip:
        mask = np.fliplr(mask)
    if k:
        mask = np.rot90(mask, (-k) % 4)
    return mask


D4_VARIANTS = [(k, f) for k in range(4) for f in (0, 1)]


def letterbox_eval(img, T=896):
    """Deterministic centered letterbox (mirrors augment._letterbox
    center=True). Returns (canvas, (y0,x0,nH,nW))."""
    H, W = img.shape[:2]
    fit = min(T / H, T / W)
    nH, nW = max(1, int(round(H * fit))), max(1, int(round(W * fit)))
    img_r = cv2.resize(img, (nW, nH), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((T, T, 3), dtype=np.uint8)
    if nH <= T and nW <= T:
        y0, x0 = (T - nH) // 2, (T - nW) // 2
        out[y0:y0 + nH, x0:x0 + nW] = img_r
    else:
        y0 = (nH - T) // 2
        x0 = (nW - T) // 2
        out[:] = img_r[y0:y0 + T, x0:x0 + T]
        nH, nW = T, T
        y0 = x0 = 0
    return out, (y0, x0, nH, nW)


def load_image_like_cache(path, max_side=1280):
    """PIL convert('RGB'), NO exif transpose, downscale max_side —
    identical rule to cache_v1."""
    from PIL import Image
    im = Image.open(path)
    im.load()
    img = np.asarray(im.convert("RGB"))
    H0, W0 = img.shape[:2]
    scale = min(1.0, max_side / max(H0, W0))
    Hc, Wc = max(1, int(round(H0 * scale))), max(1, int(round(W0 * scale)))
    if (Hc, Wc) != (H0, W0):
        img = cv2.resize(img, (Wc, Hc), interpolation=cv2.INTER_LINEAR)
    im.close()
    return img, (H0, W0), (Hc, Wc)


# ------------------------------------------------------- candidate extract
def _prep_tensor(canvas, device):
    import torch
    x = canvas.astype(np.float32) / 255.0
    x = (x - IMAGE_MEAN[None, None, :]) / IMAGE_STD[None, None, :]
    return torch.from_numpy(
        x.transpose(2, 0, 1)[None].copy()).to(device)


@torch.no_grad()
def extract_candidates(model, img_c, orig_hw, device, T=896,
                       variants=None, score_thr=0.05, mask_thr=0.35,
                       topk=64, min_area_native=6):
    """Run TTA views -> list of candidate segs at NATIVE (H0,W0).

    Each candidate: {"cat": int (competition id), "mask": bool (H0,W0),
                     "score": float, "view": int, "model": str}
    """
    import torch
    H0, W0 = int(orig_hw[0]), int(orig_hw[1])
    Hc, Wc = img_c.shape[:2]
    if variants is None:
        variants = D4_VARIANTS
    cands = []
    amp = device.type == "cuda"
    for vi, var in enumerate(variants):
        im_v = d4_apply(img_c, var)
        canvas, (y0, x0, nHv, nWv) = letterbox_eval(im_v, T)
        pv = _prep_tensor(canvas, device)
        pm = torch.ones(1, T, T, device=device)
        with torch.autocast(device_type="cuda" if amp else "cpu",
                            dtype=torch.float16, enabled=amp):
            out = model(pixel_values=pv, pixel_mask=pm)
        cls_logits = out.class_queries_logits[0].float()      # (Nq, C+1)
        msk_prob = torch.sigmoid(
            out.masks_queries_logits[0].float())              # (Nq,h,w)
        cls_prob = torch.softmax(cls_logits, dim=-1)
        n_labels = cls_prob.shape[-1] - 1                    # no-obj idx
        h, w = msk_prob.shape[-2:]
        best_cls = cls_prob[:, :n_labels].argmax(-1)
        best_prob = cls_prob.gather(
            1, best_cls[:, None]).squeeze(1)
        # rank queries: cls prob * mask max (all on GPU, cheap)
        pre = best_prob * msk_prob.flatten(1).amax(1)
        order = torch.argsort(pre, descending=True)[:topk]
        # content box mapped into logit coords
        sy, sx = h / T, w / T
        y0l, x0l = int(round(y0 * sy)), int(round(x0 * sx))
        nHl = max(1, int(round(nHv * sy)))
        nWl = max(1, int(round(nWv * sx)))
        for qi in order.tolist():
            qi = int(qi)
            cprob = float(best_prob[qi])
            if cprob < score_thr:
                continue
            hf_id = int(best_cls[qi])
            cat = HF_TO_CAT.get(hf_id)
            if cat is None:
                continue
            crop_t = msk_prob[qi, y0l:y0l + nHl, x0l:x0l + nWl]
            if crop_t.numel() == 0:
                continue
            crop = Fn.interpolate(
                crop_t[None, None], size=(nHv, nWv),
                mode="bilinear", align_corners=False
            )[0, 0].cpu().numpy()
            mvar = crop > mask_thr
            if not mvar.any():
                continue
            score = cprob * float(crop[mvar].mean())
            if score < score_thr:
                continue
            minv = d4_invert(mvar.astype(np.uint8), var,
                             (Hc, Wc)).astype(bool)
            if (Hc, Wc) == (H0, W0):
                mnat = minv
            else:
                mnat = cv2.resize(minv.astype(np.uint8), (W0, H0),
                                  interpolation=cv2.INTER_NEAREST
                                  ).astype(bool)
            area = int(mnat.sum())
            if area < min_area_native:
                continue
            cands.append({"cat": cat, "mask": mnat,
                          "score": float(score), "view": vi})
    return cands


# ------------------------------------------------------------- consensus
def _small_mask(mask, f=4):
    h, w = mask.shape
    return cv2.resize(mask.astype(np.uint8),
                      (max(1, w // f), max(1, h // f)),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


def _iou_small(a, b):
    inter = int(np.count_nonzero(a & b))
    if inter == 0:
        return 0.0
    return inter / int(np.count_nonzero(a | b))


def mask_wbf(cands, score_thr=0.30, iou_thr=0.5, min_area=8,
             max_segs=190):
    """Cluster candidates (same cat, IoU>iou_thr on /4 masks), fuse by
    score-weighted mask vote, then greedy zero-overlap paint with <=1
    Stuff. Returns list of {"category_id","mask","score"}."""
    cands = [c for c in cands
             if c["score"] >= score_thr
             and int(c["mask"].sum()) >= min_area]
    if not cands:
        return []
    cands.sort(key=lambda c: -c["score"])
    for c in cands:
        c["small"] = _small_mask(c["mask"])

    clusters = []                       # {cat, members:[cand]}
    for c in cands:
        placed = False
        for cl in clusters:
            if cl["cat"] != c["cat"]:
                continue
            for m in cl["members"]:
                if _iou_small(c["small"], m["small"]) > iou_thr:
                    cl["members"].append(c)
                    placed = True
                    break
            if placed:
                break
        if not placed:
            clusters.append({"cat": c["cat"], "members": [c]})

    fused = []
    for cl in clusters:
        mem = cl["members"]
        # score-weighted vote on /4 masks (cheap), then upsample once
        w = np.array([m["score"] for m in mem], dtype=np.float64)
        w /= w.sum()
        s0 = mem[0]["small"]
        sh, sw = s0.shape
        acc = np.zeros((sh, sw), dtype=np.float32)
        for wi, m in zip(w, mem):
            acc += wi * m["small"]
        fsmall = acc > 0.5
        if not fsmall.any():
            continue
        # upsample fused prob-map region to native via the member mask's
        # native shape (all members share native shape)
        Hn, Wn = mem[0]["mask"].shape
        fmask = cv2.resize(acc.astype(np.float32), (Wn, Hn),
                           interpolation=cv2.INTER_LINEAR) > 0.5
        area = int(fmask.sum())
        if area < min_area:
            continue
        fused.append({"cat": cl["cat"], "mask": fmask,
                      "score": float(max(m["score"] for m in mem))})
    fused.sort(key=lambda s: -s["score"])

    # <=1 Stuff: keep only the best cat-1 fused seg
    stuff = [s for s in fused if s["cat"] == 1]
    if len(stuff) > 1:
        best = max(stuff, key=lambda s: s["score"])
        fused = [s for s in fused if s["cat"] != 1 or s is best]

    # greedy zero-overlap paint in score order
    H, W = fused[0]["mask"].shape if fused else (0, 0)
    claimed = np.zeros((H, W), dtype=bool)
    out = []
    for s in fused[:max_segs]:
        keep = s["mask"] & ~claimed
        if int(keep.sum()) < min_area:
            continue
        claimed |= s["mask"]
        out.append({"category_id": s["cat"], "mask": keep,
                    "score": s["score"]})
    return out


# ------------------------------------------------------------- PQ accum
class PQAcc:
    """Incremental per-class TP/FP/FN/iou accumulator (mirrors pq_score)."""
    def __init__(self):
        self.iou = {c: 0.0 for c in (1, 2, 3, 4)}
        self.tp = {c: 0 for c in (1, 2, 3, 4)}
        self.fp = {c: 0 for c in (1, 2, 3, 4)}
        self.fn = {c: 0 for c in (1, 2, 3, 4)}
        self.gp = {c: 0 for c in (1, 2, 3, 4)}
        self.pp = {c: 0 for c in (1, 2, 3, 4)}
        self.n = 0

    def add_image(self, gt_segs, pred_segs, shape):
        from common.pq_metric import pq_score
        r = pq_score({"x": (shape, gt_segs)},
                     {"x": (shape, pred_segs)}, strict=True)
        pc = r["per_class"]
        for c in (1, 2, 3, 4):
            d = pc[c]
            self.iou[c] += d["iou_sum"]
            self.tp[c] += d["TP"]
            self.fp[c] += d["FP"]
            self.fn[c] += d["FN"]
            self.gp[c] += d["gt_present"]
            self.pp[c] += d["pred_present"]
        self.n += 1

    def result(self):
        vals = []
        out = {}
        for c in (1, 2, 3, 4):
            t, f, n = self.tp[c], self.fp[c], self.fn[c]
            den = t + 0.5 * f + 0.5 * n
            present = self.gp[c] > 0 or self.pp[c] > 0
            pq = self.iou[c] / den if den > 0 else 0.0
            out[c] = {"PQ": pq, "TP": t, "FP": f, "FN": n}
            if present:
                vals.append(pq)
        return {"pq": float(np.mean(vals)) if vals else 1.0,
                "n_images": self.n, "per_class": out}


def oof_sweep(cands_by_iid, sweep):
    """Testable core: cands_by_iid = {iid: (cands, gt_segs, shape, fold)}.
    For each (score_thr, min_area) config: fuse permissively once per
    image, filter fused segs, score vs GT with strict pq_score.
    Returns ({cfg: result_dict}, best_cfg)."""
    accs = {cfg: PQAcc() for cfg in sweep}
    fused_cache = {}
    for iid, (cands, gt, shape, f) in cands_by_iid.items():
        fused_all = mask_wbf(cands, score_thr=0.0, iou_thr=0.5,
                             min_area=1, max_segs=400)
        fused_cache[iid] = fused_all
        for cfg in sweep:
            segs = [s for s in fused_all
                    if s["score"] >= cfg[0]
                    and int(s["mask"].sum()) >= cfg[1]]
            pred = [{"category_id": s["category_id"],
                     "mask": s["mask"]} for s in segs]
            accs[cfg].add_image(gt, pred, shape)
    results = {cfg: accs[cfg].result() for cfg in sweep}
    chosen = max(sweep, key=lambda c: results[c]["pq"])
    return results, chosen


# ------------------------------------------------------------------ OOF
def run_oof(args):
    import torch
    from common.splits import fold_image_ids
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = load_or_create_splits(seed=args.split_seed)
    if args.folds_json:
        folds = {k: int(v) for k, v in
                 json.loads(Path(args.folds_json).read_text())["folds"].items()}
    data_dir = args.data_dir or default_data_dir()
    cache_dir = args.cache_dir or str(default_cache_dir())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    variants = D4_VARIANTS if args.tta else [(0, 0)]
    # threshold sweep configs (score_thr, min_area)
    sweep = [(0.20, 6), (0.30, 8), (0.45, 10), (0.60, 12)]
    cands_by_iid = {}

    for f in args.folds:
        ckpt = Path(args.ckpt_dir) / f"fold{f}" / f"best_v1_fold{f}.pt"
        if not ckpt.exists():
            ckpt = Path(args.ckpt_dir) / f"fold{f}" / f"last_v1_fold{f}.pt"
        if not ckpt.exists():
            # legacy flat names
            for name in ("best_v1_fold.pt", "last_v1_fold.pt"):
                p = Path(args.ckpt_dir) / f"fold{f}" / name
                if p.exists():
                    ckpt = p
                    break
        if not ckpt.exists():
            log(f"fold {f}: NO CKPT, skip")
            continue
        model, proc, _ = build_model_from_ckpt(ckpt)
        model.to(device).eval()
        _, va_ids = train_val_ids(folds, f)
        va_ids = [i for i in va_ids
                  if (Path(cache_dir) / f"{i}.npz").exists()]
        if args.limit:
            va_ids = va_ids[: args.limit]
        gt_map = load_gt_map(data_dir, va_ids)
        log(f"fold {f}: val={len(va_ids)} ckpt={ckpt.name}")
        for ii, iid in enumerate(va_ids):
            z = np.load(Path(cache_dir) / f"{iid}.npz")
            img_c, pan_c = z["img"], z["pan"]
            cats = z["seg_cats"]
            H0, W0 = (int(x) for x in z["orig_hw"])
            cands = extract_candidates(
                model, img_c, (H0, W0), device, T=args.img_size,
                variants=variants, score_thr=0.05, mask_thr=0.35,
                topk=args.topk)
            gt = gt_map.get(iid, [])
            shape = (H0, W0)
            cands_by_iid[iid] = (cands, gt, shape, f)
            if (ii + 1) % 20 == 0:
                log(f"  fold{f} {ii+1}/{len(va_ids)}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---- OOF threshold sweep (testable core) -------------------------
    sweep_results, chosen = oof_sweep(cands_by_iid, sweep)
    results = {str(cfg): r for cfg, r in sweep_results.items()}
    post = {"score_thr": chosen[0], "min_area": chosen[1],
            "mask_thr": 0.35, "iou_thr": 0.5, "tta": bool(args.tta),
            "sweep_pq": {k: v["pq"] for k, v in results.items()},
            "chosen_pq": results[str(chosen)]["pq"]}

    # per-fold OOF prediction export + merged oof_predictions.json
    oof_preds = {}
    fold_preds = {}
    for iid, (cands, gt, shape, f) in cands_by_iid.items():
        fused_all = mask_wbf(cands, score_thr=0.0, iou_thr=0.5,
                             min_area=1, max_segs=400)
        H0, W0 = shape
        segs = [s for s in fused_all
                if s["score"] >= chosen[0]
                and int(s["mask"].sum()) >= chosen[1]]
        row = [{"category_id": s["category_id"],
                "segmentation": {"size": [int(H0), int(W0)],
                                 "counts": encode_rle(s["mask"])}}
               for s in segs]
        oof_preds[iid] = row
        fold_preds.setdefault(f, {})[iid] = row
    for f, d in fold_preds.items():
        (out_dir / f"oof_fold{f}.json").write_text(json.dumps(d))
    (out_dir / "oof_predictions.json").write_text(json.dumps(oof_preds))
    (out_dir / "postproc_v1.json").write_text(json.dumps(post, indent=2))
    (out_dir / "oof_metrics.json").write_text(json.dumps(
        {"chosen": post, "per_config": results}, indent=2))
    log(f"OOF DONE chosen={chosen} pq={post['chosen_pq']:.4f} "
        f"-> {out_dir}")
    return post


# ------------------------------------------------------------------ test
def run_test(args):
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = args.data_dir or default_data_dir()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    post = {}
    pp = Path(args.postproc)
    if pp.exists():
        post = json.loads(pp.read_text())
    score_thr = args.score_thr if args.score_thr is not None \
        else post.get("score_thr", 0.30)
    min_area = args.min_area if args.min_area is not None \
        else post.get("min_area", 8)
    mask_thr = post.get("mask_thr", 0.35)
    variants = D4_VARIANTS if args.tta else [(0, 0)]

    test_dir = Path(data_dir) / "test" / "images"
    if not test_dir.exists():
        test_dir = Path(data_dir) / "test"
    imgs = sorted(p for p in test_dir.iterdir()
                  if p.suffix.lower() in
                  {".jpg", ".jpeg", ".png", ".webp", ".bmp"})
    if args.limit:
        imgs = imgs[: args.limit]
    log(f"test: {len(imgs)} images thr=({score_thr},{mask_thr},"
        f"min_area={min_area}) tta={args.tta}")

    # load all fold ckpts
    ckpts = []
    for f in args.folds:
        for name in (f"best_v1_fold{f}.pt", f"last_v1_fold{f}.pt",
                     "best_v1_fold.pt", "last_v1_fold.pt"):
            p = Path(args.ckpt_dir) / f"fold{f}" / name
            if p.exists():
                ckpts.append((f, p))
                break
    models = []
    for f, p in ckpts:
        m, proc, _ = build_model_from_ckpt(p)
        m.to(device).eval()
        models.append((f, m))
        log(f"loaded fold{f} <- {p.name}")
    if not models:
        raise FileNotFoundError("no fold checkpoints found")

    rows = []
    for ii, p in enumerate(imgs):
        iid = p.stem
        img_c, (H0, W0), _ = load_image_like_cache(p, args.max_side)
        all_cands = []
        for f, m in models:
            cs = extract_candidates(
                m, img_c, (H0, W0), device, T=args.img_size,
                variants=variants, score_thr=0.05, mask_thr=mask_thr,
                topk=args.topk, min_area_native=1)
            for c in cs:
                c["model"] = f
            all_cands.extend(cs)
        segs = mask_wbf(all_cands, score_thr=score_thr,
                        iou_thr=0.5, min_area=min_area, max_segs=200)
        rows.append(make_row(iid, segs_to_cell(segs, (H0, W0))))
        if (ii + 1) % 25 == 0:
            log(f"  test {ii+1}/{len(imgs)} segs={len(cell_segs)}")

    # validate + write via common.submission — row order MUST match
    # sample_submission.csv image_id order.
    import pandas as pd
    from common.submission import save_and_validate_submission
    sample = Path(data_dir) / "sample_submission.csv"
    if not sample.exists():
        sample = Path(data_dir) / "test" / "sample_submission.csv"
    samp = pd.read_csv(sample)
    row_by_id = {r["image_id"]: r for r in rows}
    rows = [{"image_id": iid,
             "segments": row_by_id.get(iid, {"segments": "[]"})["segments"]}
            for iid in samp["image_id"].tolist()]
    from PIL import Image
    sizes = {}
    for p in imgs:
        with Image.open(p) as im:
            sizes[p.stem] = im.size[::-1]      # (H,W)
    df = pd.DataFrame(rows)
    out_csv = out_dir / "submission_v1.csv"
    df2, stats = save_and_validate_submission(
        rows, sample, sizes, out_csv)
    (out_dir / "test_metrics.json").write_text(json.dumps(
        {"stats": {k: v for k, v in stats.items() if k != "sha256"},
         "postproc": post, "n_models": len(models)}, indent=2))
    log(f"TEST DONE -> {out_csv}")
    return stats


def make_row(iid, segs):
    """One submission row: image_id + JSON segments cell."""
    return {"image_id": iid, "segments": json.dumps(segs)}


def segs_to_cell(segs, shape):
    """Native-res painted segs [{'category_id','mask'}] -> submission cell
    list of RLE dicts at `shape` (H,W)."""
    H, W = int(shape[0]), int(shape[1])
    return [{"category_id": int(s["category_id"]),
             "segmentation": {"size": [H, W],
                              "counts": encode_rle(s["mask"])}}
            for s in segs]


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["oof", "test"], default=None)
    ap.add_argument("--tune-oof", action="store_true",
                    help="alias for --mode oof")
    ap.add_argument("--predict-test", action="store_true",
                    help="alias for --mode test")
    ap.add_argument("--folds", type=int, nargs="+",
                    default=[0, 1, 2, 3, 4])
    ap.add_argument("--folds-json", default=None)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--ckpt-dir", default="ghani/task4/models/v1")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", default="ghani/task4/results/v1")
    ap.add_argument("--postproc", default="ghani/task4/results/v1/postproc_v1.json")
    ap.add_argument("--img-size", type=int, default=896)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--tta", action="store_true", default=True)
    ap.add_argument("--no-tta", dest="tta", action="store_false")
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--score-thr", type=float, default=None)
    ap.add_argument("--min-area", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.limit = args.limit or None
    if args.mode is None:
        if args.tune_oof:
            args.mode = "oof"
        elif args.predict_test:
            args.mode = "test"
        else:
            ap.error("specify --mode oof|test or --tune-oof/--predict-test")

    if args.mode == "oof":
        run_oof(args)
    else:
        run_test(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
