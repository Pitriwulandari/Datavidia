"""Task-2 v10 Part 1: High-Resolution 336px De-Striped True-Color DINOv2 ViT-S/14 (576 tokens)
+ De-Striped True-Color ConvNeXt-Base (1024-d pure CNN) Feature Extraction.

Replaces ALL legacy striped/grayscale v3/v4 caches so v10 uses 4 100%-DE-STRIPED,
100%-ALIGNED, 100%-DE-TINTED, 100%-CLOUD-MASKED TRUE-COLOR PURE-VISION BACKBONES:
  1. SatlasPretrain Aerial_SwinB_SI (256px, ODC-BY)       [cached in v8]
  2. DINOv2 ViT-B/14-reg4          (224px, Apache-2.0)    [cached in v8]
  3. DINOv2 ViT-S/14               (336px, Apache-2.0)    [extracted here: 24x24=576 spatial tokens!]
  4. ConvNeXt-Base IMAGENET1K_V1   (224px, MIT/BSD)       [extracted here: pure CNN inductive bias!]

100% Offline, Deterministic SEED = 42, Pure-Vision Only (ZERO prompting / external data).
"""
from __future__ import annotations

import gc
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.models as tvm
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "ghani" / "task2" / "src" / "v4"))
sys.path.insert(0, str(ROOT / "ghani" / "task2" / "src" / "v5"))
sys.path.insert(0, str(ROOT / "ghani" / "task2" / "src" / "v8"))
from align_extract_v4 import warp_post_to_pre  # noqa: E402
from extract_v8_clean import clean_detint_and_masks, destripe_axis_aligned  # noqa: E402

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(min(12, os.cpu_count() or 12))

FEN_DIR = ROOT / "Task-2" / "Fenomena"
SAMPLE_SUB = ROOT / "Task-2" / "sample_submission.csv"
C4_DIR = ROOT / "ghani" / "task2" / "cache" / "v4"
C10_DIR = ROOT / "ghani" / "task2" / "cache" / "v10"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def prep_clean_pair(args):
    """Exact same deterministic de-stripe -> rigid-align -> de-tint -> cloud-neutralize pipeline as v8."""
    idx, sid, ang, dy, dx = args
    with Image.open(FEN_DIR / sid / "pre.jpg") as i1, Image.open(FEN_DIR / sid / "post.jpg") as i2:
        a1_512 = np.asarray(i1.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR), dtype=np.uint8)
        a2_512 = np.asarray(i2.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR), dtype=np.uint8)

    ds1, _ = destripe_axis_aligned(a1_512, strength_thr=0.08)
    ds2, _ = destripe_axis_aligned(a2_512, strength_thr=0.08)
    ds2_aln = np.asarray(warp_post_to_pre(Image.fromarray(ds2), float(ang), int(dy), int(dx), 512), dtype=np.uint8)

    cl1, v1, cld1 = clean_detint_and_masks(ds1)
    cl2, v2, cld2 = clean_detint_and_masks(ds2_aln)
    ov_clean = v1 & v2 & (~cld1) & (~cld2)
    if ov_clean.mean() < 0.08:
        ov_clean = v1 & v2
    if ov_clean.mean() < 0.05:
        ov_clean = np.ones((512, 512), dtype=bool)

    c1_336 = cv2.resize(cl1, (336, 336), interpolation=cv2.INTER_AREA)
    c2_336 = cv2.resize(cl2, (336, 336), interpolation=cv2.INTER_AREA)
    c1_224 = cv2.resize(cl1, (224, 224), interpolation=cv2.INTER_AREA)
    c2_224 = cv2.resize(cl2, (224, 224), interpolation=cv2.INTER_AREA)
    ov_24 = cv2.resize(ov_clean.astype(np.float32), (24, 24), interpolation=cv2.INTER_AREA)
    ov_7 = cv2.resize(ov_clean.astype(np.float32), (7, 7), interpolation=cv2.INTER_AREA)
    return idx, c1_336, c2_336, c1_224, c2_224, ov_24, ov_7


def norm_bchw(imgs_u8: list[np.ndarray]) -> torch.Tensor:
    arr = np.stack(imgs_u8, axis=0).astype(np.float32) / 255.0
    arr = np.transpose(arr, (0, 3, 1, 2))
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr)


def pool_spatial_tokens(P1: np.ndarray, P2: np.ndarray, masks: np.ndarray, grid: int, top_frac: float = 0.15):
    """Pool (B, T, D) spatial tokens strictly over valid non-cloud overlap & extract high-res change stats."""
    B, T, D = P1.shape
    pmean1 = np.zeros((B, D), dtype=np.float32)
    pmean2 = np.zeros((B, D), dtype=np.float32)
    top_p2 = np.zeros((B, D), dtype=np.float32)
    top_df = np.zeros((B, D), dtype=np.float32)
    loc_st = np.zeros((B, 8), dtype=np.float32)

    ys_g, xs_g = np.divmod(np.arange(T), grid)
    ys_g = ys_g.astype(np.float32) / float(grid)
    xs_g = xs_g.astype(np.float32) / float(grid)

    for b in range(B):
        m = masks[b].reshape(-1) > 0.35
        if m.sum() < max(4, int(0.10 * T)):
            m = np.ones(T, dtype=bool)
        idx = np.where(m)[0]
        a = P1[b, idx]
        c = P2[b, idx]
        pmean1[b] = a.mean(axis=0)
        pmean2[b] = c.mean(axis=0)

        an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)
        cn = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-6)
        d = np.clip(1.0 - (an * cn).sum(axis=1), 0.0, 2.0)

        k_top = max(3, int(round(len(idx) * top_frac)))
        ord_d = np.argsort(-d)[:k_top]
        w_d = d[ord_d] + 1e-4
        w_d = w_d / w_d.sum()
        top_p2[b] = (c[ord_d] * w_d[:, None]).sum(axis=0)
        top_df[b] = ((c[ord_d] - a[ord_d]) * w_d[:, None]).sum(axis=0)

        d_mean = float(d.mean())
        d_std = float(d.std())
        d_p75 = float(np.percentile(d, 75))
        d_p90 = float(np.percentile(d, 90))
        d_p95 = float(np.percentile(d, 95))
        d_p98 = float(np.percentile(d, 98))
        ratio = d_p95 / (d_mean + 1e-4)
        top_g = idx[ord_d]
        spread = float(np.hypot(ys_g[top_g].std(), xs_g[top_g].std()))
        loc_st[b] = [d_mean, d_std, d_p75, d_p90, d_p95, d_p98, ratio, spread]
    return pmean1, pmean2, top_p2, top_df, loc_st


def main():
    t0 = time.time()
    C10_DIR.mkdir(parents=True, exist_ok=True)
    sample_ids = pd.read_csv(SAMPLE_SUB)["Id"].tolist()
    N = len(sample_ids)
    assert N == 3180

    aln = np.load(C4_DIR / "alignment_v4.npz")
    bang, bdy, bdx = aln["best_ang"], aln["best_dy"], aln["best_dx"]

    print("Loading DINOv2 ViT-S/14 (336px) & ConvNeXt-Base (224px) offline...", flush=True)
    hub_dir = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    m_vits = torch.hub.load(str(hub_dir), "dinov2_vits14", source="local", pretrained=True).eval()
    m_cnx = tvm.convnext_base(weights=tvm.ConvNeXt_Base_Weights.IMAGENET1K_V1).eval()
    print("Both pure-vision models loaded offline!", flush=True)

    # Preallocate
    vs_cls_pre = np.zeros((N, 384), dtype=np.float32)
    vs_cls_pst = np.zeros((N, 384), dtype=np.float32)
    vs_pm_pre = np.zeros((N, 384), dtype=np.float32)
    vs_pm_pst = np.zeros((N, 384), dtype=np.float32)
    vs_top_pst = np.zeros((N, 384), dtype=np.float32)
    vs_top_dif = np.zeros((N, 384), dtype=np.float32)
    vs_loc = np.zeros((N, 8), dtype=np.float32)

    cx_gm_pre = np.zeros((N, 1024), dtype=np.float32)
    cx_gm_pst = np.zeros((N, 1024), dtype=np.float32)
    cx_top_pst = np.zeros((N, 1024), dtype=np.float32)
    cx_top_dif = np.zeros((N, 1024), dtype=np.float32)
    cx_loc = np.zeros((N, 8), dtype=np.float32)

    BS = 24
    tasks = [(i, sample_ids[i], float(bang[i]), int(bdy[i]), int(bdx[i])) for i in range(N)]
    n_batches = (N + BS - 1) // BS

    with ThreadPoolExecutor(max_workers=6) as ex, torch.inference_mode():
        for bi in range(n_batches):
            s = bi * BS
            e = min(N, s + BS)
            res = list(ex.map(prep_clean_pair, tasks[s:e]))
            c1_336 = [r[1] for r in res]
            c2_336 = [r[2] for r in res]
            c1_224 = [r[3] for r in res]
            c2_224 = [r[4] for r in res]
            ov_24 = np.stack([r[5] for r in res], axis=0)
            ov_7 = np.stack([r[6] for r in res], axis=0)
            B = e - s

            # 1. DINOv2 ViT-S/14 @ 336x336 (576 high-res spatial tokens!)
            x336 = norm_bchw(c1_336 + c2_336)
            out_vs = m_vits.forward_features(x336)
            cls_v = out_vs["x_norm_clstoken"].numpy().astype(np.float32)
            pat_v = out_vs["x_norm_patchtokens"].numpy().astype(np.float32)
            vs_cls_pre[s:e] = cls_v[:B]
            vs_cls_pst[s:e] = cls_v[B:]
            pm1, pm2, tp2, tdf, lst = pool_spatial_tokens(pat_v[:B], pat_v[B:], ov_24, grid=24, top_frac=0.15)
            vs_pm_pre[s:e] = pm1
            vs_pm_pst[s:e] = pm2
            vs_top_pst[s:e] = tp2
            vs_top_dif[s:e] = tdf
            vs_loc[s:e] = lst

            # 2. ConvNeXt-Base @ 224x224 (7x7 = 49 spatial CNN maps, 1024-d!)
            x224 = norm_bchw(c1_224 + c2_224)
            f_cx = m_cnx.features(x224)  # (2B, 1024, 7, 7)
            f_cx_flat = f_cx.permute(0, 2, 3, 1).reshape(2 * B, 49, 1024).numpy().astype(np.float32)
            gm1, gm2, ctp2, ctdf, clst = pool_spatial_tokens(f_cx_flat[:B], f_cx_flat[B:], ov_7, grid=7, top_frac=0.20)
            cx_gm_pre[s:e] = gm1
            cx_gm_pst[s:e] = gm2
            cx_top_pst[s:e] = ctp2
            cx_top_dif[s:e] = ctdf
            cx_loc[s:e] = clst

            if (bi + 1) % 10 == 0 or bi == 0 or bi == n_batches - 1:
                el = time.time() - t0
                rate = e / max(el, 1e-3)
                eta = (N - e) / max(rate, 1e-3) / 60.0
                print(f"  Batch {bi+1:3d}/{n_batches} ({e:4d}/{N}) | {el/60:5.1f}m elapsed | ETA {eta:4.1f}m", flush=True)

    np.savez_compressed(
        C10_DIR / "v10_dinov2_vits336.npz",
        cls_pre=vs_cls_pre, cls_post=vs_cls_pst,
        pmean_pre=vs_pm_pre, pmean_post=vs_pm_pst,
        topchg_post=vs_top_pst, topchg_diff=vs_top_dif,
        loc_stats=vs_loc,
    )
    np.savez_compressed(
        C10_DIR / "v10_convnext_rgb.npz",
        gmean_pre=cx_gm_pre, gmean_post=cx_gm_pst,
        topchg_post=cx_top_pst, topchg_diff=cx_top_dif,
        loc_stats=cx_loc,
    )
    with open(C10_DIR / "pretrained_spec_v10.json", "w", encoding="utf-8") as f:
        json.dump({
            "seed": SEED,
            "preprocessing": "De-striped (axis-aligned thr=0.08) + 4-DOF rigid aligned + De-tinted + Neutralized pure-white clouds + Valid-overlap masked token pooling (100% clean true-color across all 4 backbones, zero legacy striped/gray v3/v4 caches!)",
            "models": [
                {"name": "SatlasPretrain Aerial_SwinB_SI", "source": "allenai/satlaspretrain_models", "license": "Code Apache-2.0, Weights ODC-BY", "input": "256x256 RGB"},
                {"name": "dinov2_vitb14_reg", "source": "facebookresearch/dinov2", "license": "Apache-2.0", "input": "224x224 RGB"},
                {"name": "dinov2_vits14", "source": "facebookresearch/dinov2", "license": "Apache-2.0", "input": "336x336 RGB (576 spatial tokens)"},
                {"name": "convnext_base (IMAGENET1K_V1)", "source": "torchvision.models.convnext_base", "license": "MIT / BSD-3-Clause", "input": "224x224 RGB"},
            ],
        }, f, indent=2)

    gc.collect()
    print(f"DONE extract_v10_clean in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
