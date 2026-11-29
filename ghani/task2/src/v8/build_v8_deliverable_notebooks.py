"""Generate the 2 official, 100% self-contained Datavidia 11.0 Task-2 v8 deliverable notebooks:
  1. ghani/task2/notebooks/v8/01_model_training_task2_v8_ghani.ipynb   (Notebook Model / Training)
  2. ghani/task2/notebooks/v8/02_submission_inference_task2_v8_ghani.ipynb (Notebook Submission / Zero-Retraining Inference)

Both notebooks:
  - Have ZERO local `ghani/task2/src/...` imports (100% self-contained).
  - Support BOTH raw-image extraction from `Task-2/Fenomena/<Id>/{pre.jpg, post.jpg}` (fresh machine / Kaggle / Colab)
    AND automatic verified feature cache reuse when running in the workspace.
  - Follow all Datavidia 11.0 Task-2 rules: Pure-Vision pretrained encoders only (zero VLM/LLM/CLIP/SAM/text prompts,
    zero external labeled disaster datasets, zero hand-labeling, deterministic SEED = 42, 3180/3180 exact zero-retraining reload).
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[4]
NB_DIR = ROOT / "ghani" / "task2" / "notebooks" / "v8"
NB_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# SHARED SELF-CONTAINED CODE BLOCKS (IDENTICAL BETWEEN TRAINING & INFERENCE!)
# =============================================================================

PRETRAINED_TABLE_MD = """### Deklarasi Model *Pretrained* Publik (*Pure-Vision Only* — Patuh FAQ Task-2 No. 2)

Seluruh ekstraktor fitur adalah model visi murni berlisensi *open-source* komersial-friendly **tanpa prompt teks/titik/kotak, tanpa VLM/LLM/CLIP/SAM, dan tanpa fine-tuning pada data bencana berlabel eksternal** (digunakan 100% sebagai *frozen feature extractor*):

| # | Model *Pretrained* | Sumber Resmi | Paper | Lisensi | Resolusi Input | Peran |
|---|---|---|---|---|---|---|
| 1 | `SatlasPretrain Aerial_SwinB_SI` | `allenai/satlaspretrain_models` (HuggingFace `allenai/satlas-pretrain`) | Bastani et al. (ICCV 2023) | Kode Apache-2.0, Bobot ODC-BY | `256×256` RGB `[0,1]` | Primary satellite-native embedding (*de-striped*, *de-tinted*, *cloud-masked*) |
| 2 | `dinov2_vitb14_reg` | `facebookresearch/dinov2` (`torch.hub`) | Oquab et al. (2023); Darcet et al. (2023) | Apache-2.0 | `224×224` RGB & Gray-CLAHE | Primary *de-striped* token embedding + Auxiliary aligned Gray-CLAHE embedding |
| 3 | `dinov2_vits14` | `facebookresearch/dinov2` (`torch.hub`) | Oquab et al. (2023) | Apache-2.0 | `224×224` & `336×336` Gray-CLAHE | 4-DOF Rotational+FFT Spatial Alignment + Auxiliary high-res (`24×24` grid) embedding |
| 4 | `convnext_base (IMAGENET1K_V1)` | `torchvision.models.convnext_base` | Liu et al. (CVPR 2022) | MIT / BSD-3-Clause | `224×224` Gray-CLAHE | Auxiliary pure-CNN texture embedding (ortogonal terhadap ViT) |
"""

SHARED_PREPROC_AND_EXTRACT_CODE = r'''# =============================================================================
# FUNGSI PREPROCESSING, DE-AUGMENTASI, & EKSTRAKSI FITUR FROZEN PURE-VISION
# 100% Self-Contained — Siap Jalan Langsung dari Citra Mentah pre.jpg / post.jpg
# =============================================================================
from concurrent.futures import ThreadPoolExecutor
import urllib.request

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv
from PIL import Image
from scipy.special import softmax
from torchvision import transforms

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

IMAGENET_TF_224 = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def l2norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + 1e-8)


def center_crop_70(im_rgb: Image.Image) -> Image.Image:
    """Crop 15% margin di 4 sisi (70% area tengah) untuk menghilangkan segitiga hitam rotasi."""
    w, h = im_rgb.size
    mw, mh = int(0.15 * w), int(0.15 * h)
    return im_rgb.crop((mw, mh, w - mw, h - mh))


def to_gray_clahe_rgb(im_rgb: Image.Image) -> Image.Image:
    """Luminansi CLAHE distack ke 3 kanal: kebal terhadap color tint & paired grayscale bias."""
    g = np.asarray(im_rgb.convert("L"), dtype=np.uint8)
    g_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    return Image.fromarray(np.stack([g_eq, g_eq, g_eq], axis=-1), mode="RGB")


def valid_mask_grid(im_rgb: Image.Image, grid_size: int) -> np.ndarray:
    """Mask valid (grid_size, grid_size) float32 yang mengecualikan border hitam & awan putih pekat."""
    sz = grid_size * 14
    arr = np.asarray(im_rgb.resize((sz, sz), Image.Resampling.BILINEAR), dtype=np.float32)
    blk = arr.reshape(grid_size, 14, grid_size, 14, 3)
    p_max = blk.max(axis=4).mean(axis=(1, 3))
    p_min = blk.min(axis=4).mean(axis=(1, 3))
    mask = (p_max > 12.0) & (p_min < 220.0)
    if mask.sum() < 8:
        mask = np.ones((grid_size, grid_size), dtype=bool)
    return mask.astype(np.float32)


def warp_post_to_pre(im_post_rgb: Image.Image, ang_deg: float, dy_g16: int, dx_g16: int, out_size: int) -> Image.Image:
    """Rotasi post CCW sebesar ang_deg & geser (dx_g16, dy_g16) pada satuan grid-16 ke kanvas out_size."""
    im_r = im_post_rgb.resize((out_size, out_size), Image.Resampling.BILINEAR)
    im_rot = im_r.rotate(float(ang_deg), resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
    dx_px = int(round(dx_g16 * out_size / 16.0))
    dy_px = int(round(dy_g16 * out_size / 16.0))
    if dx_px == 0 and dy_px == 0:
        return im_rot
    canvas = Image.new("RGB", (out_size, out_size), (0, 0, 0))
    canvas.paste(im_rot, (dx_px, dy_px))
    return canvas


def rotate_grid_torch(x: torch.Tensor, angles_deg: torch.Tensor) -> torch.Tensor:
    """Rotasi tensor (B, C, H, W) CCW sesuai PIL.Image.rotate & np.rot90(k=1)."""
    b, c, h, w = x.shape
    rad = torch.deg2rad(angles_deg.to(dtype=torch.float32))
    cos_a = torch.cos(rad)
    sin_a = torch.sin(rad)
    theta = torch.zeros((b, 2, 3), dtype=torch.float32, device=x.device)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    grid = F.affine_grid(theta, (b, c, h, w), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def detint_clean_rgb(im_rgb: Image.Image, fill_neutral_border: bool = True) -> Image.Image:
    """Membalikkan sintetik RGB tint sambil mempertahankan warna alami bencana & awan netral."""
    a = np.asarray(im_rgb, dtype=np.float32)
    nonblk = a.max(axis=2) > 12.0
    valid = nonblk & (a.min(axis=2) < 225.0)
    if valid.sum() >= 100:
        px = a[valid]
        is_gray = (
            float(np.abs(px[:, 0] - px[:, 1]).mean()) < 2.0
            and float(np.abs(px[:, 1] - px[:, 2]).mean()) < 2.0
        )
        if not is_gray:
            ch_mean = px.mean(axis=0)
            gain = np.clip(float(ch_mean.mean()) / (ch_mean + 1e-5), 0.55, 1.85)
            out = np.clip(a * gain[None, None, :], 0.0, 255.0)
            cmin = a.min(axis=2)
            cw = np.clip((cmin - 205.0) / 30.0, 0.0, 1.0)[..., None]
            lum_orig = a.mean(axis=2, keepdims=True)
            out = out * (1.0 - cw) + lum_orig * cw
        else:
            out = a.copy()
    else:
        out = a.copy()
    out[~nonblk] = 124.0 if fill_neutral_border else 0.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def destripe_axis_aligned(img_rgb: np.ndarray, strength_thr: float = 0.08) -> tuple[np.ndarray, float]:
    """Menghapus 100% garis scanline horizontal/vertikal sintetis sebelum warping."""
    arr = img_rgb.astype(np.float32)
    H, W, _ = arr.shape
    mask = arr.sum(axis=2) > 25
    if mask.mean() < 0.20:
        return img_rgb, 0.0
    gray = arr.mean(axis=2)
    crop = gray[H // 6 : 5 * H // 6, W // 6 : 5 * W // 6]
    rm = crop.mean(axis=1)
    cm = crop.mean(axis=0)
    sd = float(np.std(crop)) + 1.0
    r_hp = float(np.std(rm[1:] - rm[:-1])) / sd
    c_hp = float(np.std(cm[1:] - cm[:-1])) / sd
    raw_hv = max(r_hp, c_hp)
    if raw_hv <= strength_thr:
        return img_rgb, raw_hv

    out = arr.copy()
    m_f = mask.astype(np.float32)
    if r_hp > strength_thr:
        row_cnt = np.maximum(m_f.sum(axis=1, keepdims=True), 1.0)
        for ch in range(3):
            prof = (out[:, :, ch] * m_f).sum(axis=1, keepdims=True) / row_cnt
            smooth = cv2.GaussianBlur(prof.astype(np.float32), (1, 21), 0)
            out[:, :, ch] = np.where(mask, out[:, :, ch] - (prof - smooth), out[:, :, ch])
    if c_hp > strength_thr:
        col_cnt = np.maximum(m_f.sum(axis=0, keepdims=True), 1.0)
        for ch in range(3):
            prof = (out[:, :, ch] * m_f).sum(axis=0, keepdims=True) / col_cnt
            smooth = cv2.GaussianBlur(prof.astype(np.float32), (21, 1), 0)
            out[:, :, ch] = np.where(mask, out[:, :, ch] - (prof - smooth), out[:, :, ch])
    return np.clip(out, 0, 255).astype(np.uint8), raw_hv


def compute_rank1_corr_and_lum(arr: np.ndarray) -> tuple[float, float, float]:
    """Korelasi minimum antar-kanal RGB (kebal tint), saturasi mentah, & luminansi rata-rata."""
    H, W, _ = arr.shape
    crop = arr[H // 4 : 3 * H // 4, W // 4 : 3 * W // 4].astype(np.float32)
    mask = crop.sum(axis=2) > 30
    if mask.sum() < 200:
        return 0.0, 0.0, 0.0
    px = crop[mask]
    step = max(1, len(px) // 4000)
    p = px[::step]
    pc = p - p.mean(axis=0, keepdims=True)
    pn = pc / (np.linalg.norm(pc, axis=0) + 1e-6)
    min_c = min(
        float((pn[:, 0] * pn[:, 1]).sum()),
        float((pn[:, 0] * pn[:, 2]).sum()),
        float((pn[:, 1] * pn[:, 2]).sum()),
    )
    return min_c, float((p.max(axis=1) - p.min(axis=1)).mean()), float(p.mean())


def clean_detint_and_masks(im_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """De-tint + pemulihan darkening sintetis lembut + mask valid/awan."""
    valid_mask = im_rgb.sum(axis=2) > 25
    c_min = im_rgb.min(axis=2)
    c_max = im_rgb.max(axis=2)
    cloud_mask = valid_mask & (c_min > 218) & ((c_max - c_min) < 28)
    pil_clean = detint_clean_rgb(Image.fromarray(im_rgb), fill_neutral_border=True)
    clean_arr = np.asarray(pil_clean, dtype=np.float32)

    noncld = valid_mask & (~cloud_mask)
    if noncld.sum() > 500:
        lum_v = clean_arr[noncld].mean(axis=1)
        p95 = float(np.percentile(lum_v, 95))
        if p95 < 115.0 and float(lum_v.std()) > 10.0:
            scale = float(np.clip(160.0 / max(p95, 45.0), 1.0, 2.2))
            clean_arr = np.where(valid_mask[..., None], np.clip(clean_arr * scale, 0.0, 255.0), clean_arr)

    clean_u8 = np.clip(clean_arr, 0, 255).astype(np.uint8)
    sev_cld = valid_mask & (c_min > 228) & ((c_max - c_min) < 20)
    if sev_cld.any():
        clean_u8[sev_cld] = 124
    return clean_u8, valid_mask, cloud_mask


def masked_pool_bchw(feat: torch.Tensor, mask_16: torch.Tensor) -> np.ndarray:
    """Pooling fitur spasial (B, C, H, W) khusus di atas piksel overlap valid non-border & non-awan."""
    B, C, H, W = feat.shape
    m = F.interpolate(mask_16.unsqueeze(1), size=(H, W), mode="area") if (H != 16 or W != 16) else mask_16.unsqueeze(1)
    w = (m > 0.35).float()
    denom = w.sum(dim=(2, 3))
    low = (denom < 0.12 * H * W).unsqueeze(-1).unsqueeze(-1)
    w = torch.where(low, torch.ones_like(w), w)
    w_sum = w.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
    return ((feat * w).sum(dim=(2, 3)) / w_sum.squeeze(-1).squeeze(-1)).cpu().numpy().astype(np.float32)


def load_dinov2_frozen(model_name: str, device: torch.device) -> nn.Module:
    """Muat DINOv2 dari cache lokal torch.hub jika ada, atau unduh publik otomatis."""
    hub_dir = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    if hub_dir.exists():
        m = torch.hub.load(str(hub_dir), model_name, source="local", pretrained=True)
    else:
        m = torch.hub.load("facebookresearch/dinov2", model_name, pretrained=True)
    return m.to(device).eval()


def load_satlas_swinb_frozen(weight_candidates: list[Path], cache_save_path: Path, device: torch.device) -> nn.Module:
    """Muat SatlasPretrain Aerial_SwinB_SI dari file .pth lokal atau unduh dari URL resmi AllenAI."""
    from satlaspretrain_models.model import Model as SatlasModel
    from satlaspretrain_models.utils import Backbone, SatlasPretrain_weights

    pth = next((p for p in weight_candidates if p.exists()), None)
    if pth is None:
        url = SatlasPretrain_weights["Aerial_SwinB_SI"]["url"]
        cache_save_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Mengunduh bobot resmi SatlasPretrain Aerial_SwinB_SI dari {url} ...")
        urllib.request.urlretrieve(url, cache_save_path)
        pth = cache_save_path
    sd_sat = torch.load(pth, map_location="cpu", weights_only=False)
    model = SatlasModel(3, False, Backbone.SWINB, fpn=False, weights=sd_sat).to(device).eval()
    del sd_sat
    return model


def _extract_gray_flags_pair(args):
    sid, fen_dir = args
    with Image.open(fen_dir / sid / "pre.jpg") as im1, Image.open(fen_dir / sid / "post.jpg") as im2:
        a1 = np.asarray(center_crop_70(im1.convert("RGB")).resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
        a2 = np.asarray(center_crop_70(im2.convert("RGB")).resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
    g1 = 1.0 if (float(np.abs(a1[:, :, 0] - a1[:, :, 1]).mean() + np.abs(a1[:, :, 1] - a1[:, :, 2]).mean()) < 2.5) else 0.0
    g2 = 1.0 if (float(np.abs(a2[:, :, 0] - a2[:, :, 1]).mean() + np.abs(a2[:, :, 1] - a2[:, :, 2]).mean()) < 2.5) else 0.0
    return np.array([0.0, 0.0, g1, g2], dtype=np.float32)


def _score_angles_batched(F1, Fm1, p2_views, m2_views, ang_list, mask_sh):
    by_canon = {0: [], 90: [], 180: [], 270: []}
    for ang in ang_list:
        ang_mod = ang % 360
        k_rot = (round(ang_mod / 90.0) * 90) % 360
        delta = ((ang_mod - k_rot + 180) % 360) - 180
        by_canon[int(k_rot)].append((ang_mod, float(delta)))

    all_angs, all_scores, all_dys, all_dxs, all_ovf = [], [], [], [], []
    for k_rot, items in by_canon.items():
        if not items:
            continue
        deltas = torch.tensor([it[1] for it in items], dtype=torch.float32)
        k_cnt = len(items)
        p2_rep = p2_views[k_rot].unsqueeze(0).expand(k_cnt, -1, -1, -1)
        m2_rep = m2_views[k_rot].unsqueeze(0).expand(k_cnt, -1, -1, -1)
        if any(d != 0.0 for _, d in items):
            p2r = rotate_grid_torch(p2_rep, deltas)
            m2r = (rotate_grid_torch(m2_rep, deltas) > 0.5).to(torch.float32)
        else:
            p2r, m2r = p2_rep, m2_rep

        F2 = torch.fft.rfft2(p2r * m2r, dim=(-2, -1))
        cc = torch.fft.irfft2((F1.unsqueeze(0) * torch.conj(F2)).sum(dim=1), s=(16, 16), dim=(-2, -1))
        Fm2 = torch.fft.rfft2(m2r[:, 0], dim=(-2, -1))
        ov = torch.fft.irfft2(Fm1.unsqueeze(0) * torch.conj(Fm2), s=(16, 16), dim=(-2, -1))

        for idx_k, (ang_mod, _) in enumerate(items):
            ov_k = ov[idx_k]
            valid_sh = mask_sh & (ov_k >= 48.0)
            if not valid_sh.any():
                valid_sh = mask_sh & (ov_k >= 24.0)
            if not valid_sh.any():
                all_angs.append(ang_mod); all_scores.append(-1.0); all_dys.append(0); all_dxs.append(0); all_ovf.append(0.0)
                continue
            norm_cc = torch.where(valid_sh, cc[idx_k] / (ov_k + 1e-6), torch.tensor(-1.0))
            flat_idx = int(torch.argmax(norm_cc).item())
            iy, ix = divmod(flat_idx, 16)
            all_angs.append(ang_mod)
            all_scores.append(float(norm_cc[iy, ix].item()))
            all_dys.append(iy if iy <= 8 else iy - 16)
            all_dxs.append(ix if ix <= 8 else ix - 16)
            all_ovf.append(float(ov_k[iy, ix].item()) / 256.0)

    best_i = int(np.argmax(all_scores))
    return all_angs[best_i], all_dys[best_i], all_dxs[best_i], all_scores[best_i], all_ovf[best_i], all_scores


def extract_clean_v8_pair(args):
    """Muat 1 pasang citra, de-stripe, warp 4-DOF, de-tint, cloud-mask, & hitung 42 fitur fisik bersih."""
    idx, sid, ang, dy, dx, fen_dir = args
    with Image.open(fen_dir / sid / "pre.jpg") as i1, Image.open(fen_dir / sid / "post.jpg") as i2:
        a1_512 = np.asarray(i1.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR), dtype=np.uint8)
        a2_512 = np.asarray(i2.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR), dtype=np.uint8)

    c1, sat1, lum1 = compute_rank1_corr_and_lum(a1_512)
    c2, sat2, lum2 = compute_rank1_corr_and_lum(a2_512)
    ds1, hv1_raw = destripe_axis_aligned(a1_512, strength_thr=0.08)
    ds2, hv2_raw = destripe_axis_aligned(a2_512, strength_thr=0.08)
    ds2_aln = np.asarray(warp_post_to_pre(Image.fromarray(ds2), float(ang), int(dy), int(dx), 512), dtype=np.uint8)

    cl1, v1, cld1 = clean_detint_and_masks(ds1)
    cl2, v2, cld2 = clean_detint_and_masks(ds2_aln)
    ov_clean = v1 & v2 & (~cld1) & (~cld2)
    ov_any = v1 & v2

    c1_256 = cv2.resize(cl1, (256, 256), interpolation=cv2.INTER_AREA)
    c2_256 = cv2.resize(cl2, (256, 256), interpolation=cv2.INTER_AREA)
    ov_256 = cv2.resize(ov_clean.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
    if ov_256.mean() < 0.08:
        ov_256 = cv2.resize(ov_any.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
    if ov_256.mean() < 0.05:
        ov_256 = np.ones((256, 256), dtype=bool)

    f1, f2 = c1_256.astype(np.float32) / 255.0, c2_256.astype(np.float32) / 255.0
    r1, g1, b1 = f1[:, :, 0], f1[:, :, 1], f1[:, :, 2]
    r2, g2, b2 = f2[:, :, 0], f2[:, :, 1], f2[:, :, 2]
    gr1, gr2 = 0.299 * r1 + 0.587 * g1 + 0.114 * b1, 0.299 * r2 + 0.587 * g2 + 0.114 * b2
    exg1, exg2 = 2 * g1 - r1 - b1, 2 * g2 - r2 - b2
    sat_i1 = np.maximum(np.maximum(r1, g1), b1) - np.minimum(np.minimum(r1, g1), b1)
    sat_i2 = np.maximum(np.maximum(r2, g2), b2) - np.minimum(np.minimum(r2, g2), b2)

    charc1, charc2 = (gr1 < 0.28) & (sat_i1 < 0.14), (gr2 < 0.28) & (sat_i2 < 0.14)
    ash1, ash2 = (gr1 > 0.56) & (sat_i1 < 0.10), (gr2 > 0.56) & (sat_i2 < 0.10)
    water1, water2 = (gr1 < 0.30) & ((b1 - r1) > -0.02), (gr2 < 0.30) & ((b2 - r2) > -0.02)
    mud1 = (r1 > g1) & (g1 > b1) & (gr1 > 0.25) & (gr1 < 0.65)
    mud2 = (r2 > g2) & (g2 > b2) & (gr2 > 0.25) & (gr2 < 0.65)
    veg1, veg2 = exg1 > 0.05, exg2 > 0.05

    gm1 = np.hypot(cv2.Sobel(gr1, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gr1, cv2.CV_32F, 0, 1, ksize=3))
    gm2 = np.hypot(cv2.Sobel(gr2, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gr2, cv2.CV_32F, 0, 1, ksize=3))
    lap1 = float(np.var(cv2.Laplacian(gr1, cv2.CV_32F)[ov_256]))
    lap2 = float(np.var(cv2.Laplacian(gr2, cv2.CV_32F)[ov_256]))
    lap_lr = float(np.log((lap2 + 1e-5) / (lap1 + 1e-5)))

    gr1_z = (gr1[ov_256] - gr1[ov_256].mean()) / (gr1[ov_256].std() + 1e-5)
    gr2_z = (gr2[ov_256] - gr2[ov_256].mean()) / (gr2[ov_256].std() + 1e-5)
    lum_corr = float(np.mean(gr1_z * gr2_z))
    gm1_z = (gm1[ov_256] - gm1[ov_256].mean()) / (gm1[ov_256].std() + 1e-5)
    gm2_z = (gm2[ov_256] - gm2[ov_256].mean()) / (gm2[ov_256].std() + 1e-5)
    edge_corr = float(np.mean(gm1_z * gm2_z))

    abs_d = np.abs(f2 - f1).mean(axis=2)
    chg_mean = float(abs_d[ov_256].mean())
    chg_p90 = float(np.percentile(abs_d[ov_256], 90))
    chg_std = float(abs_d[ov_256].std())
    hi_m = ov_256 & (abs_d >= chg_p90)
    if hi_m.sum() > 20:
        ys, xs = np.where(hi_m)
        chg_spread = float(np.hypot(ys.std(), xs.std()) / 256.0)
    else:
        chg_spread = 0.35
    half_asym = max(
        abs(float(gr2[:128, :].mean() - gr2[128:, :].mean())),
        abs(float(gr2[:, :128].mean() - gr2[:, 128:].mean())),
    )

    phys_vec = np.array([
        float(exg1[ov_256].mean()), float(exg2[ov_256].mean()), float((exg2 - exg1)[ov_256].mean()),
        float(sat_i1[ov_256].mean()), float(sat_i2[ov_256].mean()), float((sat_i2 - sat_i1)[ov_256].mean()),
        float(gr1[ov_256].mean()), float(gr2[ov_256].mean()), float((gr2 - gr1)[ov_256].mean()),
        float(gr1[ov_256].std()), float(gr2[ov_256].std()),
        float(charc1[ov_256].mean()), float(charc2[ov_256].mean()), float(charc2[ov_256].mean() - charc1[ov_256].mean()),
        float(ash1[ov_256].mean()), float(ash2[ov_256].mean()), float(ash2[ov_256].mean() - ash1[ov_256].mean()),
        float(water1[ov_256].mean()), float(water2[ov_256].mean()), float(water2[ov_256].mean() - water1[ov_256].mean()),
        float(mud1[ov_256].mean()), float(mud2[ov_256].mean()), float(mud2[ov_256].mean() - mud1[ov_256].mean()),
        float(veg1[ov_256].mean()), float(veg2[ov_256].mean()), float(veg2[ov_256].mean() - veg1[ov_256].mean()),
        float(gm1[ov_256].mean()), float(gm2[ov_256].mean()), float((gm2 - gm1)[ov_256].mean()),
        float(np.log(lap1 + 1e-5)), float(np.log(lap2 + 1e-5)), lap_lr,
        lum_corr, edge_corr, chg_mean, chg_p90, chg_std, chg_spread, half_asym,
        float(r1[ov_256].mean() - b1[ov_256].mean()), float(r2[ov_256].mean() - b2[ov_256].mean()),
        float((r2 - b2)[ov_256].mean() - (r1 - b1)[ov_256].mean()),
    ], dtype=np.float32)

    audit_vec = np.array([
        c1, c2, sat1, sat2, lum1, lum2, hv1_raw, hv2_raw,
        float(cld1.mean()), float(cld2.mean()), float(ov_clean.mean()),
    ], dtype=np.float32)

    c1_224 = cv2.resize(cl1, (224, 224), interpolation=cv2.INTER_AREA)
    c2_224 = cv2.resize(cl2, (224, 224), interpolation=cv2.INTER_AREA)
    ov_16 = cv2.resize(ov_clean.astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA)
    return idx, c1_256, c2_256, c1_224, c2_224, ov_16, phys_vec, audit_vec


def extract_or_load_all_v8_features(
    sample_ids: list[str],
    fen_dir: Path,
    cache_paths: dict[str, Path],
    satlas_weight_candidates: list[Path],
    device: torch.device,
    force_reextract: bool = False,
) -> dict[str, dict]:
    """Ekstrak seluruh blok fitur v8 dari citra mentah pre.jpg/post.jpg (atau muat cache terverifikasi)."""
    N = len(sample_ids)
    out = {}

    # 1. Grayscale raw flags (g_pre, g_pst)
    p_p3 = cache_paths["phys_v3"]
    if (not force_reextract) and p_p3.exists():
        d = np.load(p_p3, allow_pickle=True)
        if len(d["audit_flags"]) == N:
            out["p3_audit_flags"] = d["audit_flags"].astype(np.float32)
            print(f"[1/6] Memuat cache grayscale flags: {p_p3.name} {out['p3_audit_flags'].shape}")
    if "p3_audit_flags" not in out:
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=6) as ex:
            rows = list(ex.map(_extract_gray_flags_pair, [(s, fen_dir) for s in sample_ids], chunksize=32))
        aud = np.vstack(rows).astype(np.float32)
        p_p3.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p_p3, audit_flags=aud)
        out["p3_audit_flags"] = aud
        print(f"[1/6] Ekstraksi grayscale flags selesai dalam {time.time()-t0:.1f}s -> {p_p3.name}")

    # 2. ConvNeXt-Base Gray (1024-d)
    p_cx = cache_paths["cnxb_gray"]
    if (not force_reextract) and p_cx.exists():
        d = np.load(p_cx)
        if d["post"].shape == (N, 1024):
            out["cnxb_gray"] = {"pre": d["pre"].astype(np.float32), "post": d["post"].astype(np.float32)}
            print(f"[2/6] Memuat cache ConvNeXt-Base Gray: {p_cx.name} {d['post'].shape}")
    if "cnxb_gray" not in out:
        t0 = time.time()
        print("[2/6] Ekstraksi ConvNeXt-Base (IMAGENET1K_V1) Gray-CLAHE dari citra mentah...")
        model = tv.convnext_base(weights=tv.ConvNeXt_Base_Weights.IMAGENET1K_V1)
        model.classifier[2] = nn.Identity()
        model = model.to(device).eval()
        pre_arr, post_arr = np.zeros((N, 1024), dtype=np.float32), np.zeros((N, 1024), dtype=np.float32)
        def _load_cx(sid):
            with Image.open(fen_dir / sid / "pre.jpg") as i1, Image.open(fen_dir / sid / "post.jpg") as i2:
                return IMAGENET_TF_224(to_gray_clahe_rgb(center_crop_70(i1.convert("RGB")))), IMAGENET_TF_224(to_gray_clahe_rgb(center_crop_70(i2.convert("RGB"))))
        with ThreadPoolExecutor(max_workers=4) as ex, torch.inference_mode():
            for i in range(0, N, 32):
                b = sample_ids[i:i+32]
                ld = list(ex.map(_load_cx, b))
                t1 = torch.stack([x[0] for x in ld]).to(device)
                t2 = torch.stack([x[1] for x in ld]).to(device)
                pre_arr[i:i+len(b)] = l2norm(model(t1).cpu().numpy().astype(np.float32))
                post_arr[i:i+len(b)] = l2norm(model(t2).cpu().numpy().astype(np.float32))
        p_cx.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p_cx, pre=pre_arr, post=post_arr)
        out["cnxb_gray"] = {"pre": pre_arr, "post": post_arr}
        del model; gc.collect()
        print(f"      Selesai ConvNeXt-Base Gray dalam {(time.time()-t0)/60:.1f} menit")

    # 3. 4-DOF Rotational+FFT Spatial Alignment (DINOv2 ViT-S/14 224px)
    p_aln = cache_paths["alignment_v4"]
    if (not force_reextract) and p_aln.exists():
        d = np.load(p_aln)
        if len(d["best_ang"]) == N:
            out["aln"] = {k: d[k] for k in ["best_ang", "best_dy", "best_dx", "z_peak"]}
            print(f"[3/6] Memuat cache 4-DOF Alignment: {p_aln.name} (N={N})")
    if "aln" not in out:
        t0 = time.time()
        print("[3/6] Menjalankan 4-Canonical DINOv2 ViT-S/14 Rotational+FFT Alignment dari citra mentah...")
        model = load_dinov2_frozen("dinov2_vits14", device)
        best_ang = np.zeros(N, dtype=np.float32)
        best_dy = np.zeros(N, dtype=np.int32)
        best_dx = np.zeros(N, dtype=np.int32)
        best_sim = np.zeros(N, dtype=np.float32)
        z_peak = np.zeros(N, dtype=np.float32)
        ov_frac = np.zeros(N, dtype=np.float32)
        mask_sh = torch.zeros((16, 16), dtype=torch.bool)
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                mask_sh[dy % 16, dx % 16] = True
        coarse_angs = list(range(0, 360, 10))
        def _load_5v(sid):
            with Image.open(fen_dir / sid / "pre.jpg") as i1, Image.open(fen_dir / sid / "post.jpg") as i2:
                r1, r2 = i1.convert("RGB"), i2.convert("RGB")
                m1, m2 = valid_mask_grid(r1, 16), valid_mask_grid(r2, 16)
                g1, g2 = to_gray_clahe_rgb(r1), to_gray_clahe_rgb(r2)
                return IMAGENET_TF_224(g1), IMAGENET_TF_224(g2), IMAGENET_TF_224(g2.rotate(90)), IMAGENET_TF_224(g2.rotate(180)), IMAGENET_TF_224(g2.rotate(270)), m1, m2
        with ThreadPoolExecutor(max_workers=4) as ex, torch.inference_mode():
            for i in range(0, N, 16):
                b = sample_ids[i:i+16]; bsz = len(b)
                ld = list(ex.map(_load_5v, b))
                t_all = torch.stack([x[0] for x in ld]+[x[1] for x in ld]+[x[2] for x in ld]+[x[3] for x in ld]+[x[4] for x in ld]).to(device)
                ptok = F.normalize(model.forward_features(t_all)["x_norm_patchtokens"], p=2, dim=-1).cpu()
                ptok = ptok.view(5, bsz, 16, 16, 384).permute(0, 1, 4, 2, 3).contiguous()
                for j in range(bsz):
                    idx = i + j
                    p1 = ptok[0, j]
                    m1 = torch.from_numpy(ld[j][5]).unsqueeze(0)
                    m2_0 = ld[j][6]
                    m2_v = {k: torch.from_numpy(np.rot90(m2_0, k // 90).copy()).unsqueeze(0) for k in (0, 90, 180, 270)}
                    p2_v = {0: ptok[1, j], 90: ptok[2, j], 180: ptok[3, j], 270: ptok[4, j]}
                    F1 = torch.fft.rfft2(p1 * m1, dim=(-2, -1))
                    Fm1 = torch.fft.rfft2(m1[0], dim=(-2, -1))
                    ang_c, _, _, sc_c, _, sc_l = _score_angles_batched(F1, Fm1, p2_v, m2_v, coarse_angs, mask_sh)
                    z_peak[idx] = (sc_c - float(np.median(sc_l))) / (float(np.std(sc_l)) + 1e-6)
                    fine_angs = [(ang_c + d) % 360 for d in range(-8, 9, 2)]
                    ang_f, dy_f, dx_f, sc_f, ov_f, _ = _score_angles_batched(F1, Fm1, p2_v, m2_v, fine_angs, mask_sh)
                    best_ang[idx], best_dy[idx], best_dx[idx], best_sim[idx], ov_frac[idx] = float(ang_f), int(dy_f), int(dx_f), float(sc_f), float(ov_f)
        p_aln.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p_aln, best_ang=best_ang, best_dy=best_dy, best_dx=best_dx, best_sim=best_sim, z_peak=z_peak, ov_frac=ov_frac)
        out["aln"] = {"best_ang": best_ang, "best_dy": best_dy, "best_dx": best_dx, "z_peak": z_peak}
        del model; gc.collect()
        print(f"      Selesai 4-DOF Alignment dalam {(time.time()-t0)/60:.1f} menit")

    aln = out["aln"]

    # 4 & 5. Aligned Auxiliary DINOv2 ViT-S/14 (336px) & ViT-B/14-reg (224px) Gray-CLAHE
    for step_idx, (key_name, model_name, img_sz, grid_sz, dim, bs) in enumerate([
        ("aligned_vits_336", "dinov2_vits14", 336, 24, 384, 16),
        ("aligned_vitb_224", "dinov2_vitb14_reg", 224, 16, 768, 24),
    ], start=4):
        p_d = cache_paths[key_name]
        if (not force_reextract) and p_d.exists():
            d = np.load(p_d)
            if d["pmean_post"].shape == (N, dim):
                out[key_name] = {"pmean_pre": d["pmean_pre"].astype(np.float32), "pmean_post": d["pmean_post"].astype(np.float32)}
                print(f"[{step_idx}/6] Memuat cache {key_name}: {p_d.name} {d['pmean_post'].shape}")
                continue
        t0 = time.time()
        print(f"[{step_idx}/6] Ekstraksi {model_name} @ {img_sz}px Aligned Gray-CLAHE dari citra mentah...")
        model = load_dinov2_frozen(model_name, device)
        tf_sz = transforms.Compose([
            transforms.Resize((img_sz, img_sz), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        pm_pre, pm_post = np.zeros((N, dim), dtype=np.float32), np.zeros((N, dim), dtype=np.float32)
        def _load_ap(idx):
            sid = sample_ids[idx]
            with Image.open(fen_dir / sid / "pre.jpg") as i1, Image.open(fen_dir / sid / "post.jpg") as i2:
                r1 = i1.convert("RGB").resize((img_sz, img_sz), Image.Resampling.BILINEAR)
                r2 = warp_post_to_pre(i2.convert("RGB"), float(aln["best_ang"][idx]), int(aln["best_dy"][idx]), int(aln["best_dx"][idx]), img_sz)
            return tf_sz(to_gray_clahe_rgb(r1)), tf_sz(to_gray_clahe_rgb(r2)), valid_mask_grid(r1, grid_sz) > 0.5, valid_mask_grid(r2, grid_sz) > 0.5
        with ThreadPoolExecutor(max_workers=4) as ex, torch.inference_mode():
            for i in range(0, N, bs):
                end = min(i + bs, N); bsz = end - i
                ld = list(ex.map(_load_ap, range(i, end)))
                t1 = torch.stack([x[0] for x in ld]).to(device)
                t2 = torch.stack([x[1] for x in ld]).to(device)
                p1 = l2norm(model.forward_features(t1)["x_norm_patchtokens"].cpu().numpy().astype(np.float32)).reshape(bsz, grid_sz, grid_sz, dim)
                p2 = l2norm(model.forward_features(t2)["x_norm_patchtokens"].cpu().numpy().astype(np.float32)).reshape(bsz, grid_sz, grid_sz, dim)
                for j in range(bsz):
                    ov = ld[j][2] & ld[j][3]
                    if ov.sum() < 8:
                        ov = np.ones((grid_sz, grid_sz), dtype=bool)
                    pm_pre[i + j] = l2norm(p1[j][ov].mean(axis=0), axis=0)
                    pm_post[i + j] = l2norm(p2[j][ov].mean(axis=0), axis=0)
        p_d.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p_d, pmean_pre=pm_pre, pmean_post=pm_post)
        out[key_name] = {"pmean_pre": pm_pre, "pmean_post": pm_post}
        del model; gc.collect()
        print(f"      Selesai {key_name} dalam {(time.time()-t0)/60:.1f} menit")

    # 6. Primary v8 De-Striped, De-Tinted, Cloud-Masked SatlasPretrain SwinB + DINOv2-B + 42 Clean Physics
    p_sat, p_din, p_ph = cache_paths["v8_satlas"], cache_paths["v8_dinov2"], cache_paths["v8_phys"]
    if (not force_reextract) and p_sat.exists() and p_din.exists() and p_ph.exists():
        ds, dd, dp = np.load(p_sat), np.load(p_din), np.load(p_ph, allow_pickle=True)
        if ds["f2_post"].shape == (N, 512) and dd["pmean_post"].shape == (N, 768) and dp["features"].shape == (N, 42):
            out["sat8"] = {k: ds[k].astype(np.float32) for k in ds.files}
            out["din8"] = {k: dd[k].astype(np.float32) for k in dd.files}
            out["ph8"] = {k: dp[k] for k in dp.files}
            print(f"[6/6] Memuat cache primary v8 bersih: Satlas {ds['f2_post'].shape}, DINOv2-B {dd['pmean_post'].shape}, Physics {dp['features'].shape}")
    if "sat8" not in out:
        t0 = time.time()
        print("[6/6] Ekstraksi primary v8 (De-Striped + Cloud-Masked SatlasPretrain SwinB + DINOv2-B + 42 Clean Physics)...")
        sat_model = load_satlas_swinb_frozen(satlas_weight_candidates, p_sat.parent / "Aerial_SwinB_SI.pth", device)
        dino_model = load_dinov2_frozen("dinov2_vitb14_reg", device)
        sat_f2_pre, sat_f2_post = np.zeros((N, 512), np.float32), np.zeros((N, 512), np.float32)
        sat_f3_pre, sat_f3_post = np.zeros((N, 1024), np.float32), np.zeros((N, 1024), np.float32)
        sat_f2_topchg = np.zeros((N, 512), np.float32)
        sat_loc = np.zeros((N, 8), np.float32)
        dino_cls_pre, dino_cls_post = np.zeros((N, 768), np.float32), np.zeros((N, 768), np.float32)
        dino_pm_pre, dino_pm_post = np.zeros((N, 768), np.float32), np.zeros((N, 768), np.float32)
        dino_topchg = np.zeros((N, 768), np.float32)
        dino_loc = np.zeros((N, 8), np.float32)
        phys_feats, audit_feats = np.zeros((N, 42), np.float32), np.zeros((N, 11), np.float32)
        phys_names = np.array([
            "exg_pre","exg_post","exg_delta","sat_pre","sat_post","sat_delta","lum_pre","lum_post","lum_delta",
            "lum_std_pre","lum_std_post","charc_pre","charc_post","charc_delta","ash_pre","ash_post","ash_delta",
            "water_pre","water_post","water_delta","mud_pre","mud_post","mud_delta","veg_pre","veg_post","veg_delta",
            "grad_pre","grad_post","grad_delta","log_lap_pre","log_lap_post","lap_log_ratio","lum_corr","edge_corr",
            "chg_mean","chg_p90","chg_std","chg_spread","half_asym","rb_pre","rb_post","rb_delta",
        ])
        audit_names = np.array([
            "c_pre","c_pst","sat_pre_raw","sat_pst_raw","lum_pre_raw","lum_pst_raw",
            "hv_pre_raw","hv_pst_raw","cld_pre","cld_pst","ov_clean_frac",
        ])
        with ThreadPoolExecutor(max_workers=8) as pool, torch.inference_mode():
            for start in range(0, N, 24):
                end = min(N, start + 24); B = end - start
                tasks = [(i, sample_ids[i], aln["best_ang"][i], aln["best_dy"][i], aln["best_dx"][i], fen_dir) for i in range(start, end)]
                res = list(pool.map(extract_clean_v8_pair, tasks))
                s1 = np.stack([r[1] for r in res], 0).astype(np.float32) / 255.0
                s2 = np.stack([r[2] for r in res], 0).astype(np.float32) / 255.0
                d1 = np.stack([r[3] for r in res], 0).astype(np.float32) / 255.0
                d2 = np.stack([r[4] for r in res], 0).astype(np.float32) / 255.0
                ov16_t = torch.from_numpy(np.stack([r[5] for r in res], 0)).to(device)
                for k, r in enumerate(res):
                    phys_feats[start + k], audit_feats[start + k] = r[6], r[7]

                fs1 = sat_model(torch.from_numpy(s1.transpose(0, 3, 1, 2)).to(device))
                fs2 = sat_model(torch.from_numpy(s2.transpose(0, 3, 1, 2)).to(device))
                sat_f2_pre[start:end] = masked_pool_bchw(fs1[2], ov16_t)
                sat_f2_post[start:end] = masked_pool_bchw(fs2[2], ov16_t)
                sat_f3_pre[start:end] = masked_pool_bchw(fs1[3], ov16_t)
                sat_f3_post[start:end] = masked_pool_bchw(fs2[3], ov16_t)

                t1 = fs1[2].flatten(2).transpose(1, 2); t2 = fs2[2].flatten(2).transpose(1, 2)
                chg = (1.0 - (F.normalize(t1, dim=-1) * F.normalize(t2, dim=-1)).sum(dim=-1)).cpu().numpy()
                vm_flat = (ov16_t.cpu().flatten(1).numpy() > 0.35)
                t2_np = t2.cpu().numpy()
                for k in range(B):
                    vm = vm_flat[k] if vm_flat[k].sum() >= 24 else np.ones(256, dtype=bool)
                    cv_v = chg[k, vm]; v_ids = np.where(vm)[0]
                    top_ids = v_ids[np.argsort(-cv_v)[:max(8, int(len(cv_v) * 0.25))]]
                    sat_f2_topchg[start + k] = t2_np[k, top_ids].mean(axis=0)
                    sat_loc[start + k] = [float(cv_v.mean()), float(cv_v.std()), float(np.median(cv_v)),
                                          float(np.percentile(cv_v, 75)), float(np.percentile(cv_v, 90)),
                                          float(cv_v.max()), float((cv_v > 0.25).mean()), float((cv_v > 0.40).mean())]

                fd1 = dino_model.forward_features(torch.from_numpy((d1.transpose(0, 3, 1, 2) - IMAGENET_MEAN) / IMAGENET_STD).to(device))
                fd2 = dino_model.forward_features(torch.from_numpy((d2.transpose(0, 3, 1, 2) - IMAGENET_MEAN) / IMAGENET_STD).to(device))
                dino_cls_pre[start:end] = fd1["x_norm_clstoken"].cpu().numpy().astype(np.float32)
                dino_cls_post[start:end] = fd2["x_norm_clstoken"].cpu().numpy().astype(np.float32)
                p1, p2 = fd1["x_norm_patchtokens"], fd2["x_norm_patchtokens"]
                dino_pm_pre[start:end] = masked_pool_bchw(p1.transpose(1, 2).reshape(B, 768, 16, 16), ov16_t)
                dino_pm_post[start:end] = masked_pool_bchw(p2.transpose(1, 2).reshape(B, 768, 16, 16), ov16_t)
                dchg = (1.0 - (F.normalize(p1, dim=-1) * F.normalize(p2, dim=-1)).sum(dim=-1)).cpu().numpy()
                p2_np = p2.cpu().numpy()
                for k in range(B):
                    vm = vm_flat[k] if vm_flat[k].sum() >= 24 else np.ones(256, dtype=bool)
                    cv_v = dchg[k, vm]; v_ids = np.where(vm)[0]
                    top_ids = v_ids[np.argsort(-cv_v)[:max(8, int(len(cv_v) * 0.25))]]
                    dino_topchg[start + k] = p2_np[k, top_ids].mean(axis=0)
                    dino_loc[start + k] = [float(cv_v.mean()), float(cv_v.std()), float(np.median(cv_v)),
                                           float(np.percentile(cv_v, 75)), float(np.percentile(cv_v, 90)),
                                           float(cv_v.max()), float((cv_v > 0.30).mean()), float((cv_v > 0.45).mean())]
        p_sat.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p_sat, f2_pre=sat_f2_pre, f2_post=sat_f2_post, f3_pre=sat_f3_pre, f3_post=sat_f3_post, f2_topchg_post=sat_f2_topchg, loc_stats=sat_loc)
        np.savez_compressed(p_din, cls_pre=dino_cls_pre, cls_post=dino_cls_post, pmean_pre=dino_pm_pre, pmean_post=dino_pm_post, topchg_post=dino_topchg, loc_stats=dino_loc)
        np.savez_compressed(p_ph, features=phys_feats, feature_names=phys_names, audit=audit_feats, audit_names=audit_names)
        out["sat8"] = {"f2_pre": sat_f2_pre, "f2_post": sat_f2_post, "f3_pre": sat_f3_pre, "f3_post": sat_f3_post, "f2_topchg_post": sat_f2_topchg, "loc_stats": sat_loc}
        out["din8"] = {"cls_pre": dino_cls_pre, "cls_post": dino_cls_post, "pmean_pre": dino_pm_pre, "pmean_post": dino_pm_post, "topchg_post": dino_topchg, "loc_stats": dino_loc}
        out["ph8"] = {"features": phys_feats, "feature_names": phys_names, "audit": audit_feats, "audit_names": audit_names}
        del sat_model, dino_model; gc.collect()
        print(f"      Selesai primary v8 extraction dalam {(time.time()-t0)/60:.1f} menit")

    return out


class ResidualMLP(nn.Module):
    """Arsitektur Residual MLP 2-layer dengan LayerNorm, GELU, & Dropout untuk klasifikasi 6 kelas."""
    def __init__(self, in_dim: int, hidden_dim: int = 384, n_classes: int = 6):
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.35),
        )
        self.block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.head = nn.Linear(hidden_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        h = F.gelu(h + self.block(h))
        return self.head(h)


@torch.inference_mode()
def predict_mlp_proba(model: ResidualMLP, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    outs = [F.softmax(model(torch.from_numpy(X[i:i + batch_size])), dim=1).numpy() for i in range(0, len(X), batch_size)]
    return np.vstack(outs).astype(np.float32)
'''


SHARED_MATRIX_BUILDER_INFER = r'''def regime_center_l2_transform(arr: np.ndarray, regime_ids: np.ndarray, state_block: dict[int, np.ndarray]) -> np.ndarray:
    """Transform-only Modality-Conditional Mean-Centering (ZERO .fit()!)."""
    X = l2norm(arr.astype(np.float32))
    out = np.empty_like(X)
    for r in np.unique(regime_ids).tolist():
        m = (regime_ids == r)
        mu = state_block.get(int(r), state_block[-1])
        out[m] = l2norm(X[m] - mu)
    return out


def get_modality_regimes(audit: np.ndarray, audit_names: list[str], p3_audit_flags: np.ndarray):
    am = {k: i for i, k in enumerate(audit_names)}
    c1, c2 = audit[:, am["c_pre"]], audit[:, am["c_pst"]]
    g_pre = (p3_audit_flags[:, 2] > 0.5).astype(np.int32)
    g_pst = (p3_audit_flags[:, 3] > 0.5).astype(np.int32)
    both_gray = ((g_pre > 0) & (g_pst > 0)).astype(np.int32)
    any_gray = ((g_pre > 0) | (g_pst > 0)).astype(np.int32)
    st_pre = (audit[:, am["hv_pre_raw"]] > 0.14).astype(np.int32)
    st_pst = (audit[:, am["hv_pst_raw"]] > 0.14).astype(np.int32)
    sar_post = ((c1 <= 0.992) & (c2 > 0.985) & (both_gray == 0)).astype(np.int32)
    return g_pre, g_pst, both_gray, any_gray, st_pre, st_pst, sar_post


def build_v8_inference_matrices(feats: dict, state: dict):
    """Transformasi fitur deterministik 12.586-d menggunakan feature_state_v8.joblib (ZERO fitting!)."""
    sat8, din8, ph8 = feats["sat8"], feats["din8"], feats["ph8"]
    vs4, vb4, cx3 = feats["aligned_vits_336"], feats["aligned_vitb_224"], feats["cnxb_gray"]
    audit, audit_names = ph8["audit"], list(ph8["audit_names"])
    g_pre, g_pst, both_gray, any_gray, st_pre, st_pst, sar_post = get_modality_regimes(
        audit, audit_names, feats["p3_audit_flags"]
    )
    c_state = state["center_state"]
    w_aux = 0.75
    views = [
        ("sat_f2_pre",     1.55, sat8["f2_pre"],                           g_pre),
        ("sat_f2_post",    1.80, sat8["f2_post"],                          g_pst),
        ("sat_f3_pre",     0.65, sat8["f3_pre"],                           g_pre),
        ("sat_f3_post",    0.75, sat8["f3_post"],                          g_pst),
        ("sat_f2_topchg",  0.60, sat8["f2_topchg_post"],                   any_gray),
        ("dino_pmean_pre", 1.45, din8["pmean_pre"],                        g_pre),
        ("dino_pmean_pst", 1.75, din8["pmean_post"],                       g_pst),
        ("dino_cls_pre",   0.85, din8["cls_pre"],                          g_pre),
        ("dino_cls_pst",   1.05, din8["cls_post"],                         g_pst),
        ("dino_topchg",    0.60, din8["topchg_post"],                      any_gray),
        ("dino_diff",      0.55, din8["pmean_post"] - din8["pmean_pre"],   any_gray),
        ("vs4_pre",  w_aux * 0.90, vs4["pmean_pre"],                       st_pre),
        ("vs4_post", w_aux * 1.15, vs4["pmean_post"],                      st_pst),
        ("vb4_pre",  w_aux * 0.80, vb4["pmean_pre"],                       st_pre),
        ("vb4_post", w_aux * 1.00, vb4["pmean_post"],                      st_pst),
        ("cx3_pre",  w_aux * 0.75, cx3["pre"],                             st_pre),
        ("cx3_post", w_aux * 0.85, cx3["post"],                            st_pst),
    ]
    blocks = [wt * regime_center_l2_transform(arr, reg, c_state[key]) for key, wt, arr, reg in views]

    pf8 = np.nan_to_num(ph8["features"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    pf8_raw = np.clip(c_state["sc8"].transform(pf8), -4.0, 4.0).astype(np.float32)
    blocks.append(0.55 * regime_center_l2_transform(pf8_raw, both_gray, c_state["pf8_reg"]))
    X_master = l2norm(np.hstack(blocks).astype(np.float32))

    sat_loc = np.nan_to_num(sat8["loc_stats"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    din_loc = np.nan_to_num(din8["loc_stats"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    raw_tab = np.hstack([pf8, sat_loc, din_loc]).astype(np.float32)
    tab_z = np.clip(state["tab_sc"].transform(raw_tab), -5.0, 5.0).astype(np.float32)
    X_pca256 = state["pca_svm"].transform(X_master).astype(np.float32)
    X_svm = l2norm(X_pca256)
    X_lgb = np.hstack([X_pca256[:, :180], tab_z]).astype(np.float32)
    X_mlp = np.hstack([X_master, 0.08 * tab_z]).astype(np.float32)
    return X_master, X_mlp, X_svm, X_lgb
'''


def build_training_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    cells = []

    # Cell 0: Markdown Header
    cells.append(nbf.v4.new_markdown_cell(
        """# Task-2 Datavidia 11.0 — World Phenomena
## Notebook 1 (Notebook Model): Pelatihan End-to-End Reproducible Solusi Final `v8`

- **Kompetisi:** [Task-2 Datavidia 11.0 — World Phenomena](https://www.kaggle.com/competitions/task-2-datavidia-11-0) (HMIF ITB / Arkavidia)
- **Tim:** `p<0.5%` — Universitas Pamulang (Pitri Wulandari, Farhat, Ghani)
- **Submission Final Terpilih di Kaggle:** `submission_v8_ghani.csv` (**Public LB Macro F1 = `0.49893`**)
- **Tugas:** Klasifikasi *Zero-Label Bi-Temporal Change* pada **3.180 pasang citra udara/satelit** (`pre.jpg` & `post.jpg`) ke dalam 6 kelas: `Earthquake`, `Fire`, `Hurricane`, `Tsunami`, `Volcano`, `Explosion`.
- **Metrik Evaluasi:** **Macro F1-Score** ($\\frac{1}{6}\\sum_{k=1}^6 F1_k$).

---

### Ringkasan Arsitektur `v8` (100% *Pure-Vision* & *Reproducible* `SEED = 42`)
1. **De-Augmentasi Citra Penuh:** Menghapus garis *scanline* sintetis (1D axis-aligned notch filter `thr=0.08`), registrasi spasial 4-DOF (*Rotational + FFT* via `DINOv2 ViT-S/14`), inversi *color tint* & *darkening* lembut, serta *cloud-masked valid-overlap spatial token pooling*.
2. **Fusi Multi-Backbone 12.586-Dimensi (*Gray-Centered* + *Stripe-Centered*):** Menggabungkan 4 *pure-vision backbone* ortogonal (`SatlasPretrain Aerial_SwinB_SI`, `DINOv2 ViT-B/14-reg4`, `DINOv2 ViT-S/14`, `ConvNeXt-Base`) + 42 fitur perubahan fisik bersih (tanpa `stripe_z`) dengan *Modality-Conditional Mean-Centering* sehingga bebas kebocoran artefak *grayscale* & *scanline*.
3. **Klasterisasi Mikro Event-Graph & Two-Stage Pure-Core Self-Training:** Graf mutual-kNN (`k=18`) + Louvain (`res=5.5`) menghasilkan **46 mikro-klaster deterministik** yang dipartisi menjadi **33 klaster Tier-1 murni (`n=2.329`)** dan **13 klaster Tier-2 campuran/berawan/grayscale (`n=851`)**. Tahap 1 melatih *5-Fold 5-Family Ensemble* + *Manifold Label Diffusion* (`alpha=0.62`) untuk mengklasifikasi sampel Tier-2 per citra dengan filter konsensus ketat (`>=3/5` famili & `conf >= 0.52`), dilanjutkan Tahap 2 yang melatih **5-Fold 5-Family Deployable Ensemble** (`ResidualMLP`, `LogisticRegression`, `RBF-SVM`, `LightGBM`, `CosineKNN`).
4. **Penyimpanan Artefak Lengkap & Verifikasi *Zero-Retraining*:** Menyimpan seluruh bobot `.pt` & `.joblib` ke `MODEL_OUT_DIR` dan memverifikasi reload inferensi tanpa train ulang (`3.180/3.180 = 100.00%` identik).

""" + PRETRAINED_TABLE_MD
    ))

    # Cell 1: Env, Seed, & Paths
    cells.append(nbf.v4.new_code_cell(r'''import gc
import hashlib
import importlib.metadata as importlib_meta
import json
import os
import platform
import random
import time
import warnings
from pathlib import Path

import igraph as ig
import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# =============================================================================
# DETERMINISTIC SEED & KONFIGURASI PATH (SESUAIKAN BILA JALAN DI MESIN LAIN)
# =============================================================================
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(min(12, os.cpu_count() or 12))

for cand in [Path.cwd(), *Path.cwd().parents]:
    if (cand / "Task-2" / "sample_submission.csv").exists():
        os.chdir(cand)
        break

ROOT = Path.cwd()
DATA_DIR = Path(os.environ.get("TASK2_DATA_DIR", str(ROOT / "Task-2")))
FEN_DIR = DATA_DIR / "Fenomena"
SAMPLE_SUB = DATA_DIR / "sample_submission.csv"

# Direktori cache ekstraksi fitur (bila belum ada, seluruh fitur diekstrak otomatis dari citra mentah!)
CACHE_V3_DIR = Path(os.environ.get("TASK2_CACHE_V3_DIR", str(ROOT / "ghani/task2/cache/v3")))
CACHE_V4_DIR = Path(os.environ.get("TASK2_CACHE_V4_DIR", str(ROOT / "ghani/task2/cache/v4")))
CACHE_V7_WEIGHTS = Path(os.environ.get("TASK2_SATLAS_PTH", str(ROOT / "ghani/task2/cache/v7/weights/Aerial_SwinB_SI.pth")))
CACHE_V8_DIR = Path(os.environ.get("TASK2_CACHE_V8_DIR", str(ROOT / "ghani/task2/cache/v8")))

# Direktori keluaran model & submission (set env TASK2_MODEL_OUT_DIR untuk pengujian terpisah)
MODEL_OUT_DIR = Path(os.environ.get("TASK2_MODEL_OUT_DIR", str(ROOT / "ghani/task2/models/v8")))
SUB_OUT_PATH = Path(os.environ.get("TASK2_SUB_OUT_PATH", str(ROOT / "ghani/submissions/task2/submission_v8_ghani.csv")))
REF_SUB_PATH = ROOT / "ghani/submissions/task2/submission_v8_ghani.csv"

# Set True jika ingin memaksa ekstraksi ulang semua 4 backbone dari citra mentah pre.jpg/post.jpg
FORCE_REEXTRACT_FEATURES = False

CLASSES = ["Earthquake", "Fire", "Hurricane", "Tsunami", "Volcano", "Explosion"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

assert SAMPLE_SUB.exists() and FEN_DIR.exists(), f"Dataset Task-2 tidak ditemukan di {DATA_DIR}"
MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
SUB_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

print(f"Working dir   : {ROOT}")
print(f"Dataset dir   : {DATA_DIR}")
print(f"Model out dir : {MODEL_OUT_DIR}")
print(f"Device        : {DEVICE} | Python {platform.python_version()} ({platform.system()} {platform.machine()})")

installed = {d.metadata["Name"].lower(): d.version for d in importlib_meta.distributions()}
pkgs = ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "torch", "torchvision",
        "satlaspretrain-models", "igraph", "opencv-python", "pillow", "joblib"]
display(pd.DataFrame([{"package": p, "version": installed.get(p, "installed/other")} for p in pkgs]))
'''))

    # Cell 2: Markdown Stage 1
    cells.append(nbf.v4.new_markdown_cell(
        """## 1. Utilitas De-Augmentasi & Ekstraksi Fitur *Pure-Vision* (100% *Self-Contained*)

Sel berikut mendefinisikan seluruh fungsi preprocessing, penghapusan *scanline*, registrasi 4-DOF, inversi *tint*, masking awan, serta ekstraksi 4 backbone *frozen pure-vision* dan 42 fitur fisik bersih langsung dari citra `Task-2/Fenomena/<Id>/{pre.jpg, post.jpg}`."""
    ))

    # Cell 3: Shared preproc & extraction definitions
    cells.append(nbf.v4.new_code_cell(SHARED_PREPROC_AND_EXTRACT_CODE))

    # Cell 4: Run / load Stage A feature extraction
    cells.append(nbf.v4.new_code_cell(r'''sample_ids = pd.read_csv(SAMPLE_SUB)["Id"].tolist()
N = len(sample_ids)
K = len(CLASSES)
assert N == 3180, f"Jumlah sampel harus 3180, terbaca {N}"

cache_paths = {
    "phys_v3": CACHE_V3_DIR / "phys_v3.npz",
    "cnxb_gray": CACHE_V3_DIR / "cnxb_gray.npz",
    "alignment_v4": CACHE_V4_DIR / "alignment_v4.npz",
    "aligned_vits_336": CACHE_V4_DIR / "aligned_vits_336.npz",
    "aligned_vitb_224": CACHE_V4_DIR / "aligned_vitb_224.npz",
    "v8_satlas": CACHE_V8_DIR / "v8_satlas_swinb.npz",
    "v8_dinov2": CACHE_V8_DIR / "v8_dinov2_vitb.npz",
    "v8_phys": CACHE_V8_DIR / "v8_phys_clean.npz",
}
satlas_candidates = [CACHE_V7_WEIGHTS, CACHE_V8_DIR / "Aerial_SwinB_SI.pth", MODEL_OUT_DIR / "Aerial_SwinB_SI.pth"]

feats = extract_or_load_all_v8_features(
    sample_ids=sample_ids,
    fen_dir=FEN_DIR,
    cache_paths=cache_paths,
    satlas_weight_candidates=satlas_candidates,
    device=DEVICE,
    force_reextract=FORCE_REEXTRACT_FEATURES,
)
print(f"\nSeluruh 6 blok fitur siap untuk N={N} pasang citra.")
'''))

    # Cell 5: Markdown Stage 2
    cells.append(nbf.v4.new_markdown_cell(
        """## 2. Fusi Matriks 12.586-Dimensi (*Gray-Centered* + *Stripe-Centered*) & Klasterisasi Louvain (46 Mikro-Klaster)

- Fitur utama (`SatlasPretrain SwinB` + `DINOv2 ViT-B/14-reg` hasil *de-striped*) di-*mean-center* bersyarat status *grayscale* (`g_pre`, `g_pst`, `any_gray`).
- Fitur penunjang (`DINOv2-S 336`, `DINOv2-B 224`, `ConvNeXt-Base Gray`) di-*mean-center* bersyarat status *scanline* (`st_pre`, `st_pst`).
- `PCA(256)` untuk `RBF-SVM` dan `PCA(180) + 58 fitur tabular fisik/spasial` untuk `LightGBM` di-fit deterministik dan disimpan ke `feature_state_v8.joblib` agar tahap inferensi cukup menjalankan `.transform()` tanpa *fitting* ulang."""
    ))

    # Cell 6: Matrix construction + Louvain clustering
    cells.append(nbf.v4.new_code_cell(r'''def regime_center_l2(
    arr: np.ndarray,
    regime_ids: np.ndarray,
    state: dict[int, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    X = l2norm(arr.astype(np.float32))
    out = np.empty_like(X)
    if state is None:
        state_out: dict[int, np.ndarray] = {}
        global_mu = X.mean(axis=0, keepdims=True).astype(np.float32)
        state_out[-1] = global_mu
        for r in sorted(np.unique(regime_ids).tolist()):
            m = (regime_ids == r)
            mu = X[m].mean(axis=0, keepdims=True).astype(np.float32) if m.sum() >= 15 else global_mu
            state_out[int(r)] = mu
            out[m] = l2norm(X[m] - mu)
        return out, state_out
    for r in np.unique(regime_ids).tolist():
        m = (regime_ids == r)
        out[m] = l2norm(X[m] - state.get(int(r), state[-1]))
    return out, state


def get_modality_regimes(audit: np.ndarray, audit_names: list[str], p3_audit_flags: np.ndarray):
    am = {k: i for i, k in enumerate(audit_names)}
    c1, c2 = audit[:, am["c_pre"]], audit[:, am["c_pst"]]
    g_pre = (p3_audit_flags[:, 2] > 0.5).astype(np.int32)
    g_pst = (p3_audit_flags[:, 3] > 0.5).astype(np.int32)
    both_gray = ((g_pre > 0) & (g_pst > 0)).astype(np.int32)
    any_gray = ((g_pre > 0) | (g_pst > 0)).astype(np.int32)
    st_pre = (audit[:, am["hv_pre_raw"]] > 0.14).astype(np.int32)
    st_pst = (audit[:, am["hv_pst_raw"]] > 0.14).astype(np.int32)
    sar_post = ((c1 <= 0.992) & (c2 > 0.985) & (both_gray == 0)).astype(np.int32)
    return g_pre, g_pst, both_gray, any_gray, st_pre, st_pst, sar_post


def build_v8_all_matrices_train_or_infer(feats: dict, state: dict | None = None):
    sat8, din8, ph8 = feats["sat8"], feats["din8"], feats["ph8"]
    vs4, vb4, cx3 = feats["aligned_vits_336"], feats["aligned_vitb_224"], feats["cnxb_gray"]
    audit, audit_names = ph8["audit"], list(ph8["audit_names"])
    g_pre, g_pst, both_gray, any_gray, st_pre, st_pst, sar_post = get_modality_regimes(
        audit, audit_names, feats["p3_audit_flags"]
    )
    c_in = None if state is None else state["center_state"]
    c_out = {} if c_in is None else c_in

    w_aux = 0.75
    views = [
        ("sat_f2_pre",     1.55, sat8["f2_pre"],                           g_pre),
        ("sat_f2_post",    1.80, sat8["f2_post"],                          g_pst),
        ("sat_f3_pre",     0.65, sat8["f3_pre"],                           g_pre),
        ("sat_f3_post",    0.75, sat8["f3_post"],                          g_pst),
        ("sat_f2_topchg",  0.60, sat8["f2_topchg_post"],                   any_gray),
        ("dino_pmean_pre", 1.45, din8["pmean_pre"],                        g_pre),
        ("dino_pmean_pst", 1.75, din8["pmean_post"],                       g_pst),
        ("dino_cls_pre",   0.85, din8["cls_pre"],                          g_pre),
        ("dino_cls_pst",   1.05, din8["cls_post"],                         g_pst),
        ("dino_topchg",    0.60, din8["topchg_post"],                      any_gray),
        ("dino_diff",      0.55, din8["pmean_post"] - din8["pmean_pre"],   any_gray),
        ("vs4_pre",  w_aux * 0.90, vs4["pmean_pre"],                       st_pre),
        ("vs4_post", w_aux * 1.15, vs4["pmean_post"],                      st_pst),
        ("vb4_pre",  w_aux * 0.80, vb4["pmean_pre"],                       st_pre),
        ("vb4_post", w_aux * 1.00, vb4["pmean_post"],                      st_pst),
        ("cx3_pre",  w_aux * 0.75, cx3["pre"],                             st_pre),
        ("cx3_post", w_aux * 0.85, cx3["post"],                            st_pst),
    ]
    blocks = []
    for key, wt, arr, reg in views:
        c_arr, st_v = regime_center_l2(arr, reg, None if c_in is None else c_in[key])
        if c_in is None:
            c_out[key] = st_v
        blocks.append(wt * c_arr)

    pf8 = np.nan_to_num(ph8["features"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if c_in is None:
        sc8 = StandardScaler().fit(pf8)
        c_out["sc8"] = sc8
    else:
        sc8 = c_in["sc8"]
    pf8_raw = np.clip(sc8.transform(pf8), -4.0, 4.0).astype(np.float32)
    pf8_c, st_p = regime_center_l2(pf8_raw, both_gray, None if c_in is None else c_in["pf8_reg"])
    if c_in is None:
        c_out["pf8_reg"] = st_p
    blocks.append(0.55 * pf8_c)

    X_master = l2norm(np.hstack(blocks).astype(np.float32))
    sat_loc = np.nan_to_num(sat8["loc_stats"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    din_loc = np.nan_to_num(din8["loc_stats"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    raw_tab = np.hstack([pf8, sat_loc, din_loc]).astype(np.float32)

    if state is None:
        tab_sc = StandardScaler().fit(raw_tab)
        pca_svm = PCA(n_components=256, random_state=SEED).fit(X_master)
        state_out = {"center_state": c_out, "tab_sc": tab_sc, "pca_svm": pca_svm}
    else:
        tab_sc, pca_svm, state_out = state["tab_sc"], state["pca_svm"], state

    tab_z = np.clip(tab_sc.transform(raw_tab), -5.0, 5.0).astype(np.float32)
    X_pca256 = pca_svm.transform(X_master).astype(np.float32)
    X_svm = l2norm(X_pca256)
    X_lgb = np.hstack([X_pca256[:, :180], tab_z]).astype(np.float32)
    X_mlp = np.hstack([X_master, 0.08 * tab_z]).astype(np.float32)

    am = {k: i for i, k in enumerate(audit_names)}
    reg_pst_diag = np.zeros(len(g_pre), dtype=np.int32)
    reg_pst_diag[both_gray > 0] = 1
    reg_pst_diag[sar_post > 0] = 2
    return X_master, X_mlp, X_svm, X_lgb, audit[:, am["cld_pre"]], audit[:, am["cld_pst"]], reg_pst_diag, state_out


def run_louvain_v8(X: np.ndarray, k_nn: int = 18):
    N_x = len(X)
    nn_m = NearestNeighbors(n_neighbors=k_nn + 1, metric="cosine", n_jobs=-1).fit(X)
    dists, nbrs = nn_m.kneighbors(X)
    sims = np.clip(1.0 - dists[:, 1:], 0.0, 1.0)
    nbrs = nbrs[:, 1:]
    nbr_sets = [set(nbrs[i].tolist()) for i in range(N_x)]

    edge_map: dict[tuple[int, int], float] = {}
    for i in range(N_x):
        for r in range(k_nn):
            j = int(nbrs[i, r])
            if i == j:
                continue
            u, v = (i, j) if i < j else (j, i)
            w = float(sims[i, r]) ** 3 * (1.40 if i in nbr_sets[j] else 1.0)
            if (u, v) not in edge_map or w > edge_map[(u, v)]:
                edge_map[(u, v)] = w

    g = ig.Graph(n=N_x, edges=list(edge_map.keys()), directed=False)
    g.es["weight"] = list(edge_map.values())

    best = None
    for res in [4.0, 4.5, 5.0, 5.5, 6.0]:
        random.seed(SEED)
        part = g.community_multilevel(weights="weight", resolution=res)
        raw = np.array(part.membership, dtype=np.int32)
        vals, cnts = np.unique(raw, return_counts=True)
        n_maj = int((cnts >= 14).sum())
        tiny_n = int(cnts[cnts < 14].sum())
        print(f"  Louvain res={res:.1f}: {n_maj} major (>=14), tiny={tiny_n}, modularity={part.modularity:.4f}")
        score = abs(n_maj - 48) + (0.0 if 40 <= n_maj <= 58 else 30.0)
        if best is None or score < best[0]:
            best = (score, res, raw, float(part.modularity))

    _, res, raw, mod = best
    vals, cnts = np.unique(raw, return_counts=True)
    maj_order = vals[cnts >= 14]
    maj_order = maj_order[np.argsort(-cnts[cnts >= 14])]
    n_maj = len(maj_order)
    cents = np.vstack([l2norm(X[raw == c].mean(axis=0, keepdims=True))[0] for c in maj_order]).astype(np.float32)
    lab = np.full(N_x, -1, dtype=np.int32)
    for new_c, old_c in enumerate(maj_order):
        lab[raw == old_c] = new_c
    tiny_mask = lab < 0
    if tiny_mask.any():
        lab[tiny_mask] = np.argmax(X[tiny_mask] @ cents.T, axis=1)
    cents = np.vstack([l2norm(X[lab == c].mean(axis=0, keepdims=True))[0] for c in range(n_maj)]).astype(np.float32)
    print(f"Terpilih Louvain res={res:.1f}: {n_maj} mikro-klaster (tiny={int(tiny_mask.sum())}), mod={mod:.4f}")
    return lab, cents, res, mod


X_master, X_mlp, X_svm, X_lgb, cld_pre, cld_pst, reg_pst_diag, state_out = build_v8_all_matrices_train_or_infer(feats, state=None)
joblib.dump(state_out, MODEL_OUT_DIR / "feature_state_v8.joblib")
print(f"Dimensi matriks: X_master={X_master.shape}, X_mlp={X_mlp.shape}, X_svm={X_svm.shape}, X_lgb={X_lgb.shape}")
print(f"Tersimpan feature state: {MODEL_OUT_DIR / 'feature_state_v8.joblib'}")

lab_micro, cents, res_v8, mod_v8 = run_louvain_v8(X_master, k_nn=18)
assert len(cents) == 46, f"Expected 46 deterministic micro-clusters, got {len(cents)}"
'''))

    # Cell 7: Markdown Stage 3
    cells.append(nbf.v4.new_markdown_cell(
        """## 3. Partisi 2-Tier *Pure-Core SSL* (`33 Tier-1 / 13 Tier-2`), *Manifold Diffusion*, & Pelatihan *5-Fold 5-Family Ensemble*

- **Tier-1 Pure Core (33 mikro-klaster, `n=2.329`):** Klaster yang secara visual & fisik seragam satu jenis bencana (termasuk 100% *Palu + Sunda Tsunami* & *Beirut Explosion* inti `V41`).
- **Tier-2 Ambiguous (13 mikro-klaster, `n=851`):** Klaster campuran, berawan berat (`V36`), *paired-grayscale* (`V42`), atau *pre-darkened* (`V18`, `V43`) — dikecualikan dari Stage-1 dan diprediksi per citra melalui gabungan *Stage-1 Ensemble* (`0.72`) + *Mutual-kNN Manifold Diffusion* (`0.28`).
- **Stage-2 Deployable Ensemble:** Dilatih pada **2.992 sampel bersih (`94,1%`)** menggunakan 5 famili arsitektur ortogonal (`0.30*ResidualMLP + 0.22*LogReg + 0.18*RBF-SVM + 0.16*LightGBM + 0.14*CosineKNN`), lalu seluruh bobot disimpan ke `MODEL_OUT_DIR`."""
    ))

    # Cell 8: Training helpers + Tier-1/Tier-2 definitions
    cells.append(nbf.v4.new_code_cell(r'''TIER1_PURE_CORE: dict[int, str] = {
    # Earthquake (6 klaster murni, n=389)
    6: "Earthquake", 16: "Earthquake", 23: "Earthquake", 29: "Earthquake", 32: "Earthquake", 38: "Earthquake",
    # Fire (3 klaster murni, n=316)
    0: "Fire", 9: "Fire", 15: "Fire",
    # Hurricane (12 klaster murni, n=956)
    1: "Hurricane", 4: "Hurricane", 5: "Hurricane", 7: "Hurricane", 10: "Hurricane", 12: "Hurricane",
    13: "Hurricane", 20: "Hurricane", 28: "Hurricane", 31: "Hurricane", 40: "Hurricane", 44: "Hurricane",
    # Tsunami (5 klaster murni, n=275 — Palu + Sunda tanpa scanline palsu)
    22: "Tsunami", 24: "Tsunami", 30: "Tsunami", 33: "Tsunami", 34: "Tsunami",
    # Volcano (6 klaster murni, n=366)
    14: "Volcano", 19: "Volcano", 21: "Volcano", 26: "Volcano", 35: "Volcano", 37: "Volcano",
    # Explosion (1 klaster inti murni, n=27 — Beirut Port Explosion)
    41: "Explosion",
}
TIER2_AMBIGUOUS: set[int] = {2, 3, 8, 11, 17, 18, 25, 27, 36, 39, 42, 43, 45}
assert set(TIER1_PURE_CORE.keys()).isdisjoint(TIER2_AMBIGUOUS)
assert set(TIER1_PURE_CORE.keys()) | TIER2_AMBIGUOUS == set(range(46))

W_ENS5 = (0.30, 0.22, 0.18, 0.16, 0.14)


def train_one_mlp_fold(
    fold: int, X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray,
    cls_w_t: torch.Tensor, save_path: Path | None
) -> ResidualMLP:
    torch.manual_seed(SEED + fold * 17)
    in_dim = X_tr.shape[1]
    model = ResidualMLP(in_dim=in_dim, hidden_dim=384, n_classes=len(CLASSES))
    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr), torch.from_numpy(w_tr))
    gen = torch.Generator().manual_seed(SEED + fold * 17)
    dl = DataLoader(ds, batch_size=128, shuffle=True, generator=gen)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2.5e-2)
    epochs = 26
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        for xb, yb, wb in dl:
            opt.zero_grad(set_to_none=True)
            lv = F.cross_entropy(model(xb), yb, weight=cls_w_t, label_smoothing=0.04, reduction="none")
            (lv * wb).mean().backward()
            opt.step()
        sched.step()

    model.eval()
    if save_path is not None:
        torch.save(
            {"state_dict": model.state_dict(), "in_dim": int(in_dim), "hidden_dim": 384, "n_classes": len(CLASSES)},
            save_path,
        )
    return model


def run_5fold_5family_subset(
    X_m, X_p, X_s, X_l, train_idx, y_train, w_train, cls_w, save_artifacts: bool, out_dir: Path
):
    N_all, N_tr = len(X_m), len(train_idx)
    cls_w_t = torch.tensor(cls_w, dtype=torch.float32)
    cls_w_dict = {i: float(cls_w[i]) for i in range(K)}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    oofs = [np.zeros((N_tr, K), dtype=np.float32) for _ in range(5)]
    alls = [np.zeros((N_all, K), dtype=np.float32) for _ in range(5)]
    Xm_s, Xp_s, Xs_s, Xl_s = X_m[train_idx], X_p[train_idx], X_s[train_idx], X_l[train_idx]
    lr_ms, svm_ms, lgb_ms, knn_ms = [], [], [], []

    for fold, (tr, va) in enumerate(skf.split(Xm_s, y_train)):
        t_f = time.time()
        mlp_p = (out_dir / f"mlp_v8_f{fold}.pt") if save_artifacts else None
        mlp_m = train_one_mlp_fold(fold, Xp_s[tr], y_train[tr], w_train[tr], cls_w_t, mlp_p)
        oofs[0][va] = predict_mlp_proba(mlp_m, Xp_s[va])
        alls[0] += predict_mlp_proba(mlp_m, X_p) / 5.0

        lr_m = LogisticRegression(C=14.0, max_iter=1000, class_weight=cls_w_dict, random_state=SEED + fold)
        lr_m.fit(Xm_s[tr], y_train[tr], sample_weight=w_train[tr])
        oofs[1][va] = lr_m.predict_proba(Xm_s[va]).astype(np.float32)
        alls[1] += lr_m.predict_proba(X_m).astype(np.float32) / 5.0

        svm_m = SVC(kernel="rbf", C=3.5, gamma="scale", probability=True, class_weight=cls_w_dict, random_state=SEED + fold)
        svm_m.fit(Xs_s[tr], y_train[tr], sample_weight=w_train[tr])
        oofs[2][va] = svm_m.predict_proba(Xs_s[va]).astype(np.float32)
        alls[2] += svm_m.predict_proba(X_s).astype(np.float32) / 5.0

        lgb_m = lgb.LGBMClassifier(
            objective="multiclass", num_class=K, n_estimators=440, learning_rate=0.04,
            num_leaves=23, colsample_bytree=0.55, subsample=0.80, subsample_freq=1,
            min_child_samples=15, reg_alpha=0.5, reg_lambda=2.0,
            class_weight=cls_w_dict, random_state=SEED + fold, n_jobs=12, verbose=-1,
        )
        lgb_m.fit(Xl_s[tr], y_train[tr], sample_weight=w_train[tr])
        oofs[3][va] = lgb_m.predict_proba(Xl_s[va]).astype(np.float32)
        alls[3] += lgb_m.predict_proba(X_l).astype(np.float32) / 5.0

        knn_m = KNeighborsClassifier(n_neighbors=19, weights="distance", metric="cosine", n_jobs=-1)
        knn_m.fit(Xm_s[tr], y_train[tr])
        oofs[4][va] = knn_m.predict_proba(Xm_s[va]).astype(np.float32)
        alls[4] += knn_m.predict_proba(X_m).astype(np.float32) / 5.0

        if save_artifacts:
            lr_ms.append(lr_m); svm_ms.append(svm_m); lgb_ms.append(lgb_m); knn_ms.append(knn_m)
        print(f"  Fold {fold} selesai dalam {time.time()-t_f:.1f}s")

    if save_artifacts:
        joblib.dump(lr_ms, out_dir / "lr_v8.joblib")
        joblib.dump(svm_ms, out_dir / "svm_v8.joblib")
        joblib.dump(lgb_ms, out_dir / "lgb_v8.joblib")
        joblib.dump(knn_ms, out_dir / "knn_v8.joblib")

    oof_ens = sum(w * p for w, p in zip(W_ENS5, oofs))
    all_ens = sum(w * p for w, p in zip(W_ENS5, alls))
    names = ["ResidualMLP", "LogisticRegression", "RBF_SVM", "LightGBM", "CosineKNN"]
    fam_oof = {nm: round(float(f1_score(y_train, p.argmax(1), average="macro")), 4) for nm, p in zip(names, oofs)}
    fam_oof["Ensemble_5Family"] = round(float(f1_score(y_train, oof_ens.argmax(1), average="macro")), 4)
    return oof_ens, all_ens, fam_oof, oofs, alls


def compute_manifold_diffusion(X_m, core_idx, y_core, w_core, k_nn: int = 18, alpha: float = 0.62, n_iter: int = 60):
    N_x = len(X_m)
    nn_m = NearestNeighbors(n_neighbors=k_nn + 1, metric="cosine", n_jobs=-1).fit(X_m)
    dists, nbrs = nn_m.kneighbors(X_m)
    sims = np.clip(1.0 - dists[:, 1:], 0.0, 1.0)
    nbrs = nbrs[:, 1:]
    nbr_sets = [set(nbrs[i].tolist()) for i in range(N_x)]

    rows, cols, vals = [], [], []
    for i in range(N_x):
        for r in range(k_nn):
            j = int(nbrs[i, r])
            if i == j:
                continue
            w = float(sims[i, r]) ** 3 * (1.40 if i in nbr_sets[j] else 1.0)
            rows.extend([i, j]); cols.extend([j, i]); vals.extend([w, w])

    W = sparse.csr_matrix((vals, (rows, cols)), shape=(N_x, N_x), dtype=np.float32)
    W = 0.5 * (W + W.T)
    deg = np.asarray(W.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(deg), 0.0).astype(np.float32)
    S_norm = (sparse.diags(inv_sqrt) @ W @ sparse.diags(inv_sqrt)).tocsr()

    cnts = np.bincount(y_core, minlength=K).astype(np.float32)
    p_damp = np.clip((len(core_idx) / (K * cnts)) ** 0.30, 0.65, 2.20)
    Y0 = np.zeros((N_x, K), dtype=np.float32)
    for ii, yy, ww in zip(core_idx, y_core, w_core):
        Y0[ii, yy] = float(ww * p_damp[yy])
    F_mat = Y0.copy()
    for _ in range(n_iter):
        F_mat = alpha * (S_norm @ F_mat) + (1.0 - alpha) * Y0
    F_mat = np.maximum(F_mat, 1e-12)
    return (F_mat / F_mat.sum(axis=1, keepdims=True)).astype(np.float32)
'''))

    # Cell 9: Full Stage-1 + Diffusion + Stage-2 training & saving artifacts
    cells.append(nbf.v4.new_code_cell(r'''t_train = time.time()
aln = feats["aln"]

is_tier1 = np.array([int(c) in TIER1_PURE_CORE for c in lab_micro], dtype=bool)
tier1_idx = np.where(is_tier1)[0]
tier2_idx = np.where(~is_tier1)[0]
y_t1 = np.array([CLASSES.index(TIER1_PURE_CORE[int(lab_micro[i])]) for i in tier1_idx], dtype=np.int64)

w_all_q = np.ones(N, dtype=np.float32)
for c in range(len(cents)):
    idx_c = np.where(lab_micro == c)[0]
    order = np.argsort(np.argsort(X_master[idx_c] @ cents[c]))
    w_all_q[idx_c] = (0.40 + 0.60 * (order / max(1, len(idx_c) - 1))).astype(np.float32)

w_cld = np.clip(1.0 - 4.0 * np.maximum(cld_pre, cld_pst), 0.12, 1.0).astype(np.float32)
w_aln = np.clip((aln["z_peak"] - 0.5) / 2.0, 0.45, 1.0).astype(np.float32)
w_base = (w_all_q * w_cld * w_aln).astype(np.float32)
w_base[lab_micro == 41] = np.maximum(w_base[lab_micro == 41], 0.92)
w_t1 = w_base[tier1_idx].copy()

t1_counts = {CLASSES[i]: int((y_t1 == i).sum()) for i in range(K)}
print(f"Tier-1 PURE_CORE: {len(tier1_idx)} ({len(tier1_idx)/N*100:.1f}%) | Tier-2 AMBIGUOUS: {len(tier2_idx)} ({len(tier2_idx)/N*100:.1f}%)")
print("Tier-1 counts:", t1_counts)

cnt1 = np.bincount(y_t1, minlength=K).astype(np.float32)
cls_w1 = np.clip(((len(tier1_idx) / (K * cnt1)) ** 0.45), 0.0, None)
cls_w1 = np.clip(cls_w1 / np.median(cls_w1), 0.65, 2.50)
cls_w1 = cls_w1 / cls_w1.mean()

print("\n=== STAGE 1: 5-FOLD 5-FAMILY ENSEMBLE PADA TIER-1 PURE CORE ===")
oof_t1, all_s1, fam_s1, oof_fams1, all_fams1 = run_5fold_5family_subset(
    X_master, X_mlp, X_svm, X_lgb, tier1_idx, y_t1, w_t1, cls_w1, save_artifacts=False, out_dir=MODEL_OUT_DIR
)
print("Stage-1 OOF internal consistency:", fam_s1)

print("\n=== STAGE 1B: MUTUAL-KNN MANIFOLD DIFFUSION ===")
P_diff = compute_manifold_diffusion(X_master, tier1_idx, y_t1, w_t1, k_nn=18, alpha=0.62, n_iter=60)
P_t2_blend = 0.72 * all_s1[tier2_idx] + 0.28 * P_diff[tier2_idx]
t2_pred = np.argmax(P_t2_blend, axis=1)
t2_conf = np.max(P_t2_blend, axis=1)
t2_fam_agree = (np.stack([np.argmax(pf[tier2_idx], axis=1) for pf in all_fams1], axis=1) == t2_pred[:, None]).sum(axis=1)

# Susun himpunan latih bersih Stage-2
y_t1_clean, w_t1_clean = y_t1.copy(), w_t1.copy()
oof_t1_cls, oof_t1_conf = np.argmax(oof_t1, axis=1), np.max(oof_t1, axis=1)
p_orig_t1 = oof_t1[np.arange(len(tier1_idx)), y_t1]
t1_fam_agree = (np.stack([np.argmax(pf, axis=1) for pf in oof_fams1], axis=1) == oof_t1_cls[:, None]).sum(axis=1)
is_v41_t1 = (lab_micro[tier1_idx] == 41)

t1_flip = (~is_v41_t1) & (oof_t1_cls != y_t1) & (t1_fam_agree >= 4) & (oof_t1_conf >= 0.72) & (p_orig_t1 <= 0.18)
y_t1_clean[t1_flip] = oof_t1_cls[t1_flip]
w_t1_clean = np.where(oof_t1_cls == y_t1_clean, np.maximum(w_t1_clean, 0.75 * oof_t1_conf + 0.25), 0.35 * w_t1_clean)
w_t1_clean[t1_flip] = (0.65 * oof_t1_conf[t1_flip] * w_cld[tier1_idx[t1_flip]]).astype(np.float32)
w_t1_clean[is_v41_t1] = np.maximum(w_t1_clean[is_v41_t1], 0.92)

t2_keep_mask = (t2_fam_agree >= 3) & (t2_conf >= 0.52)
t2_keep_idx = tier2_idx[t2_keep_mask]
y_t2_keep = t2_pred[t2_keep_mask].astype(np.int64)
w_t2_keep = (0.80 * t2_conf[t2_keep_mask] * w_cld[t2_keep_idx] * w_aln[t2_keep_idx]).astype(np.float32)

s2_idx = np.concatenate([tier1_idx, t2_keep_idx])
y_s2 = np.concatenate([y_t1_clean, y_t2_keep])
w_s2 = np.concatenate([w_t1_clean, w_t2_keep]).astype(np.float32)
s2_counts = {CLASSES[i]: int((y_s2 == i).sum()) for i in range(K)}

cnt2 = np.bincount(y_s2, minlength=K).astype(np.float32)
cls_w2 = np.clip(((len(s2_idx) / (K * cnt2)) ** 0.45), 0.0, None)
cls_w2 = np.clip(cls_w2 / np.median(cls_w2), 0.65, 2.50)
cls_w2 = cls_w2 / cls_w2.mean()

print(f"\n=== STAGE 2: DEPLOYABLE 5-FOLD 5-FAMILY ENSEMBLE (n={len(s2_idx)}/{N} = {len(s2_idx)/N*100:.1f}%) ===")
print(f"Tier-1 cleaned flips: {int(t1_flip.sum())} | Tier-2 adopted: {len(t2_keep_idx)}/{len(tier2_idx)}")
oof_s2, full_s2, fam_s2, _, _ = run_5fold_5family_subset(
    X_master, X_mlp, X_svm, X_lgb, s2_idx, y_s2, w_s2, cls_w2, save_artifacts=True, out_dir=MODEL_OUT_DIR
)
print("Stage-2 OOF internal consistency (vs clean SSL targets, BUKAN ground truth resmi):", fam_s2)

pred_idx = np.argmax(full_s2, axis=1)
pred_labels = np.array([CLASSES[i] for i in pred_idx])
sub_df = pd.DataFrame({"Id": sample_ids, "Phenomenon": pred_labels})
sub_df.to_csv(SUB_OUT_PATH, index=False)

with open(MODEL_OUT_DIR / "cluster_mapping_v8.json", "w", encoding="utf-8") as f:
    json.dump({
        "note": "v8 De-Striped + Cloud-Masked 6-Class Pure-Core SSL (33 Tier-1 pure + 13 Tier-2 ambiguous).",
        "tier1_pure_core": {str(k): v for k, v in sorted(TIER1_PURE_CORE.items())},
        "tier2_ambiguous": sorted(list(TIER2_AMBIGUOUS)),
        "tier1_counts": t1_counts,
        "tier1_flips": int(t1_flip.sum()),
        "tier2_adopted": int(len(t2_keep_idx)),
        "tier2_excluded_lowconf": int(len(tier2_idx) - len(t2_keep_idx)),
        "stage2_counts": s2_counts,
    }, f, indent=2)

with open(MODEL_OUT_DIR / "pretrained_spec_v8.json", "w", encoding="utf-8") as f:
    json.dump({
        "seed": SEED,
        "models": [
            {"name": "SatlasPretrain Aerial_SwinB_SI", "source": "allenai/satlaspretrain_models", "license": "Code Apache-2.0, Weights ODC-BY", "input": "256x256 RGB [0,1]"},
            {"name": "dinov2_vitb14_reg", "source": "facebookresearch/dinov2", "license": "Apache-2.0", "input": "224x224 RGB & Gray-CLAHE"},
            {"name": "dinov2_vits14", "source": "facebookresearch/dinov2", "license": "Apache-2.0", "input": "224x224 & 336x336 Gray-CLAHE"},
            {"name": "convnext_base (IMAGENET1K_V1)", "source": "torchvision.models.convnext_base", "license": "MIT / BSD-3-Clause", "input": "224x224 Gray-CLAHE"},
        ],
    }, f, indent=2)

print(f"\nPelatihan & penyimpanan seluruh artefak selesai dalam {time.time()-t_train:.1f}s -> {MODEL_OUT_DIR}")
'''))

    # Cell 10: Verification & Visualization
    cells.append(nbf.v4.new_code_cell(r'''# =============================================================================
# VERIFIKASI ZERO-RETRAINING RELOAD, AUDIT 4-NUISANCE, & REPRODUCIBILITY CHECK
# =============================================================================
st_re = joblib.load(MODEL_OUT_DIR / "feature_state_v8.joblib")
lr_re = joblib.load(MODEL_OUT_DIR / "lr_v8.joblib")
svm_re = joblib.load(MODEL_OUT_DIR / "svm_v8.joblib")
lgb_re = joblib.load(MODEL_OUT_DIR / "lgb_v8.joblib")
knn_re = joblib.load(MODEL_OUT_DIR / "knn_v8.joblib")

Xm_r, Xp_r, Xs_r, Xl_r, *_ = build_v8_all_matrices_train_or_infer(feats, state=st_re)
ps = [np.zeros((N, K), dtype=np.float32) for _ in range(5)]
for fold in range(5):
    ckpt = torch.load(MODEL_OUT_DIR / f"mlp_v8_f{fold}.pt", map_location="cpu", weights_only=True)
    m = ResidualMLP(in_dim=ckpt["in_dim"], hidden_dim=ckpt["hidden_dim"], n_classes=ckpt["n_classes"])
    m.load_state_dict(ckpt["state_dict"])
    ps[0] += predict_mlp_proba(m, Xp_r) / 5.0
    ps[1] += lr_re[fold].predict_proba(Xm_r).astype(np.float32) / 5.0
    ps[2] += svm_re[fold].predict_proba(Xs_r).astype(np.float32) / 5.0
    ps[3] += lgb_re[fold].predict_proba(Xl_r).astype(np.float32) / 5.0
    ps[4] += knn_re[fold].predict_proba(Xm_r).astype(np.float32) / 5.0

p_reload = sum(w * p for w, p in zip(W_ENS5, ps))
reload_labels = np.array([CLASSES[i] for i in np.argmax(p_reload, axis=1)])
exact_reload = int((reload_labels == pred_labels).sum())
print(f"[Zero-Retraining Reload Check] Exact matches: {exact_reload}/{N} ({exact_reload/N*100:.2f}%)")
assert exact_reload == N

if REF_SUB_PATH.exists():
    ref_df = pd.read_csv(REF_SUB_PATH)
    exact_kaggle = int((ref_df["Phenomenon"].values == pred_labels).sum())
    print(f"[Reproducibility vs Kaggle LB 0.49893] Exact matches: {exact_kaggle}/{N} ({exact_kaggle/N*100:.2f}%)")
    assert exact_kaggle == N, f"Reproducibility mismatch vs submitted v8: {exact_kaggle}/{N}"

print("Output CSV SHA-256:", hashlib.sha256(SUB_OUT_PATH.read_bytes()).hexdigest())

# Inventaris artefak tersimpan
art_rows = []
for p in sorted(MODEL_OUT_DIR.iterdir()):
    if p.is_file():
        art_rows.append({"file": p.name, "size_mb": round(p.stat().st_size / (1024 ** 2), 2)})
art_df = pd.DataFrame(art_rows)
print(f"\nTotal artefak model di {MODEL_OUT_DIR}: {len(art_df)} file ({art_df['size_mb'].sum():.2f} MB)")
display(art_df)

# Distribusi akhir & audit 4-nuisance
au8 = feats["ph8"]["audit"]; am = {k: i for i, k in enumerate(list(feats["ph8"]["audit_names"]))}
both_gray = (reg_pst_diag == 1)
st_pre = au8[:, am["hv_pre_raw"]] > 0.14
st_pst = au8[:, am["hv_pst_raw"]] > 0.14
dist_rows = []
for i, cls in enumerate(CLASSES):
    m = (pred_idx == i)
    dist_rows.append({
        "Phenomenon": cls, "Count": int(m.sum()), "Share (%)": round(float(m.mean() * 100), 2),
        "Gray (%)": round(float(both_gray[m].mean() * 100), 1),
        "StripePre (%)": round(float(st_pre[m].mean() * 100), 1),
        "StripePost (%)": round(float(st_pst[m].mean() * 100), 1),
        "CloudPost (%)": round(float(cld_pst[m].mean() * 100), 2),
    })
dist_df = pd.DataFrame(dist_rows).sort_values("Count", ascending=False)
display(dist_df)

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(dist_df["Phenomenon"], dist_df["Count"], color="#2b6cb0")
for x_i, v in enumerate(dist_df["Count"]):
    ax.text(x_i, v + 20, f"{v}\n({v/N*100:.1f}%)", ha="center", va="bottom", fontsize=9)
ax.set_title("Distribusi Prediksi Final Task-2 v8 (N = 3.180, Kaggle Public LB = 0.49893)")
ax.set_ylabel("Jumlah Pasang Citra")
ax.set_ylim(0, max(dist_df["Count"]) * 1.18)
plt.tight_layout()
plt.show()
'''))

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.10"},
    }
    out_p = NB_DIR / "01_model_training_task2_v8_ghani.ipynb"
    with open(out_p, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    return out_p


def build_inference_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    cells = []

    # Cell 0: Markdown Header
    cells.append(nbf.v4.new_markdown_cell(
        """# Task-2 Datavidia 11.0 — World Phenomena
## Notebook 2 (Notebook Submission): Inferensi *Zero-Retraining* Menggunakan Model Tersimpan `v8`

- **Kompetisi:** [Task-2 Datavidia 11.0 — World Phenomena](https://www.kaggle.com/competitions/task-2-datavidia-11-0) (HMIF ITB / Arkavidia)
- **Tim:** `p<0.5%` — Universitas Pamulang (Pitri Wulandari, Farhat, Ghani)
- **Submission Final Terpilih di Kaggle:** `submission_v8_ghani.csv` (**Public LB Macro F1 = `0.49893`**)
- **Jaminan *Zero-Retraining*:** Notebook ini **TIDAK memuat kode pelatihan, optimasi, ataupun klasterisasi apa pun** (nol `.fit()`, nol `backward()`, nol `optimizer`). Seluruh parameter transformasi (`feature_state_v8.joblib`) dan bobot *5-Fold 5-Family Ensemble* (`mlp_v8_f0..f4.pt`, `lr_v8.joblib`, `svm_v8.joblib`, `lgb_v8.joblib`, `knn_v8.joblib`) dimuat langsung dari folder model tersimpan (`MODEL_DIR`), lalu menghasilkan prediksi identik **`3.180/3.180 (100,00%)`** terhadap `submission_v8_ghani.csv` yang disubmit di Kaggle.

---

### Daftar Artefak Model Tersimpan yang Dibutuhkan (`MODEL_DIR`)
| File | Tipe | Deskripsi |
|---|---|---|
| `mlp_v8_f0.pt` – `mlp_v8_f4.pt` | PyTorch (`.pt`) | 5 checkpoint bobot *ResidualMLP* (`in_dim=12644`, `hidden=384`, 6 kelas) |
| `lr_v8.joblib` | scikit-learn (`.joblib`) | 5-fold *Multinomial Logistic Regression* |
| `svm_v8.joblib` | scikit-learn (`.joblib`) | 5-fold *RBF-SVM* pada proyeksi PCA-256 ter-L2-normalisasi |
| `lgb_v8.joblib` | LightGBM (`.joblib`) | 5-fold *LightGBM Multiclass* pada PCA-180 + 58 fitur fisik/spasial |
| `knn_v8.joblib` | scikit-learn (`.joblib`) | 5-fold *Cosine-Distance kNN* (`k=19`) |
| `feature_state_v8.joblib` | scikit-learn/NumPy (`.joblib`) | Parameter transformasi tetap (*regime mean-centering*, `StandardScaler`, `PCA(256)`) |

""" + PRETRAINED_TABLE_MD
    ))

    # Cell 1: Env, Paths, & Model Inventory Verification
    cells.append(nbf.v4.new_code_cell(r'''import gc
import hashlib
import importlib.metadata as importlib_meta
import json
import os
import platform
import random
import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# =============================================================================
# KONFIGURASI PATH INFERENSI (SESUAIKAN BILA JALAN DI MESIN PANITIA / KAGGLE)
# =============================================================================
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(min(12, os.cpu_count() or 12))

_START_DIR = Path.cwd()
for cand in [Path.cwd(), *Path.cwd().parents]:
    if (cand / "Task-2" / "sample_submission.csv").exists():
        os.chdir(cand)
        break

ROOT = Path.cwd()

def _pick_existing_dir(env_key: str, candidates: list[Path], check_file: str) -> Path:
    if os.environ.get(env_key):
        return Path(os.environ[env_key])
    for c in candidates:
        if (c / check_file).exists():
            return c
    return candidates[0]

DATA_DIR = _pick_existing_dir(
    "TASK2_DATA_DIR",
    [
        ROOT / "Task-2",
        _START_DIR / "Task-2",
        _START_DIR,
        Path("/kaggle/input/task-2-datavidia-11-0"),
        Path("/kaggle/input/task-2-datavidia-11-0/Task-2"),
    ],
    "sample_submission.csv",
)
FEN_DIR = DATA_DIR / "Fenomena"
SAMPLE_SUB = DATA_DIR / "sample_submission.csv"

# Folder berisi file model tersimpan (.pt & .joblib) — auto-detect ./models, ./models/v8, folder saat ini, atau repo
MODEL_DIR = _pick_existing_dir(
    "TASK2_MODEL_DIR",
    [
        _START_DIR / "models",
        _START_DIR / "models" / "v8",
        _START_DIR,
        ROOT / "ghani/task2/models/v8",
    ],
    "feature_state_v8.joblib",
)

# Folder cache fitur opsional: bila kosong/tidak ada di mesin panitia, fitur diekstrak otomatis dari citra mentah!
_TMP_CACHE = _START_DIR / "v8_feature_cache"
CACHE_V3_DIR = Path(os.environ.get("TASK2_CACHE_V3_DIR", str(ROOT / "ghani/task2/cache/v3" if (ROOT / "ghani/task2/cache/v3").exists() else _TMP_CACHE)))
CACHE_V4_DIR = Path(os.environ.get("TASK2_CACHE_V4_DIR", str(ROOT / "ghani/task2/cache/v4" if (ROOT / "ghani/task2/cache/v4").exists() else _TMP_CACHE)))
CACHE_V7_WEIGHTS = Path(os.environ.get("TASK2_SATLAS_PTH", str(ROOT / "ghani/task2/cache/v7/weights/Aerial_SwinB_SI.pth")))
CACHE_V8_DIR = Path(os.environ.get("TASK2_CACHE_V8_DIR", str(ROOT / "ghani/task2/cache/v8" if (ROOT / "ghani/task2/cache/v8").exists() else _TMP_CACHE)))

# Lokasi output file submission hasil inferensi tanpa train ulang
_DEFAULT_SUB = (ROOT / "ghani/task2/notebooks/v8/submission_v8_ghani_reproduced.csv") if (ROOT / "ghani/task2/notebooks/v8").exists() else (_START_DIR / "submission_v8_ghani.csv")
OUTPUT_SUB_PATH = Path(os.environ.get("TASK2_OUTPUT_SUB_PATH", str(_DEFAULT_SUB)))
REF_SUB_PATH = ROOT / "ghani/submissions/task2/submission_v8_ghani.csv"

# Set True untuk memaksa ekstraksi ulang seluruh fitur dari citra mentah pre.jpg/post.jpg
FORCE_REEXTRACT_FEATURES = False

CLASSES = ["Earthquake", "Fire", "Hurricane", "Tsunami", "Volcano", "Explosion"]
W_ENS5 = (0.30, 0.22, 0.18, 0.16, 0.14)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

assert SAMPLE_SUB.exists() and FEN_DIR.exists(), f"Dataset Task-2 tidak ditemukan di {DATA_DIR}"
OUTPUT_SUB_PATH.parent.mkdir(parents=True, exist_ok=True)

# Validasi kelengkapan seluruh artefak model tersimpan sebelum inferensi
REQUIRED_MODELS = [
    "feature_state_v8.joblib",
    "mlp_v8_f0.pt", "mlp_v8_f1.pt", "mlp_v8_f2.pt", "mlp_v8_f3.pt", "mlp_v8_f4.pt",
    "lr_v8.joblib", "svm_v8.joblib", "lgb_v8.joblib", "knn_v8.joblib",
]
inv_rows = []
for fn in REQUIRED_MODELS:
    fp = MODEL_DIR / fn
    assert fp.exists(), f"Artefak model wajib tidak ditemukan: {fp}"
    inv_rows.append({"artifact": fn, "size_mb": round(fp.stat().st_size / (1024 ** 2), 2), "status": "OK"})

print(f"Working dir : {ROOT}")
print(f"Dataset dir : {DATA_DIR}")
print(f"Model dir   : {MODEL_DIR}")
print(f"Output CSV  : {OUTPUT_SUB_PATH}")
print(f"Device      : {DEVICE} | Python {platform.python_version()} ({platform.system()} {platform.machine()})")
display(pd.DataFrame(inv_rows))
'''))

    # Cell 2: Markdown Extraction
    cells.append(nbf.v4.new_markdown_cell(
        """## 1. Definisi Preprocessing, Ekstraktor Fitur *Frozen Pure-Vision*, & Transformasi (*Inference-Only*)

Seluruh fungsi ekstraksi citra & transformasi fitur (`transform-only`, tanpa `.fit()`) serta arsitektur `ResidualMLP` didefinisikan secara mandiri (*self-contained*). Jika cache fitur belum tersedia di mesin evaluator, kode secara otomatis mengekstrak fitur langsung dari `Task-2/Fenomena/<Id>/{pre.jpg, post.jpg}`."""
    ))

    # Cell 3: Shared extraction + inference-only transform
    cells.append(nbf.v4.new_code_cell(SHARED_PREPROC_AND_EXTRACT_CODE + "\n\n" + SHARED_MATRIX_BUILDER_INFER))

    # Cell 4: Load / Extract Features for all 3,180 test pairs
    cells.append(nbf.v4.new_code_cell(r'''sample_ids = pd.read_csv(SAMPLE_SUB)["Id"].tolist()
N = len(sample_ids)
K = len(CLASSES)
assert N == 3180, f"Jumlah sampel harus 3180, terbaca {N}"

cache_paths = {
    "phys_v3": CACHE_V3_DIR / "phys_v3.npz",
    "cnxb_gray": CACHE_V3_DIR / "cnxb_gray.npz",
    "alignment_v4": CACHE_V4_DIR / "alignment_v4.npz",
    "aligned_vits_336": CACHE_V4_DIR / "aligned_vits_336.npz",
    "aligned_vitb_224": CACHE_V4_DIR / "aligned_vitb_224.npz",
    "v8_satlas": CACHE_V8_DIR / "v8_satlas_swinb.npz",
    "v8_dinov2": CACHE_V8_DIR / "v8_dinov2_vitb.npz",
    "v8_phys": CACHE_V8_DIR / "v8_phys_clean.npz",
}
satlas_candidates = [CACHE_V7_WEIGHTS, CACHE_V8_DIR / "Aerial_SwinB_SI.pth", MODEL_DIR / "Aerial_SwinB_SI.pth"]

feats = extract_or_load_all_v8_features(
    sample_ids=sample_ids,
    fen_dir=FEN_DIR,
    cache_paths=cache_paths,
    satlas_weight_candidates=satlas_candidates,
    device=DEVICE,
    force_reextract=FORCE_REEXTRACT_FEATURES,
)
print(f"\nFitur uji siap untuk inferensi N={N} pasang citra.")
'''))

    # Cell 5: Markdown Inference
    cells.append(nbf.v4.new_markdown_cell(
        """## 2. Inferensi *Zero-Retraining* Menggunakan Seluruh Bobot Tersimpan (`MODEL_DIR`)

Memuat `feature_state_v8.joblib`, 5 checkpoint PyTorch `mlp_v8_f0..f4.pt`, serta 4 model *5-fold* (`lr_v8.joblib`, `svm_v8.joblib`, `lgb_v8.joblib`, `knn_v8.joblib`), lalu menggabungkan probabilitas ensemble (`0.30*MLP + 0.22*LR + 0.18*SVM + 0.16*LGB + 0.14*KNN`) tanpa melatih ulang satu parameter pun."""
    ))

    # Cell 6: Load models & predict
    cells.append(nbf.v4.new_code_cell(r'''t0 = time.time()

# 1. Muat parameter transformasi tetap (ZERO fitting!)
feature_state = joblib.load(MODEL_DIR / "feature_state_v8.joblib")
X_master, X_mlp, X_svm, X_lgb = build_v8_inference_matrices(feats, state=feature_state)
print(f"Matriks inferensi siap: X_master={X_master.shape}, X_mlp={X_mlp.shape}, X_svm={X_svm.shape}, X_lgb={X_lgb.shape}")

# 2. Muat model 5-fold tersimpan (.joblib & .pt)
lr_models = joblib.load(MODEL_DIR / "lr_v8.joblib")
svm_models = joblib.load(MODEL_DIR / "svm_v8.joblib")
lgb_models = joblib.load(MODEL_DIR / "lgb_v8.joblib")
knn_models = joblib.load(MODEL_DIR / "knn_v8.joblib")

p_mlp = np.zeros((N, K), dtype=np.float32)
p_lr = np.zeros((N, K), dtype=np.float32)
p_svm = np.zeros((N, K), dtype=np.float32)
p_lgb = np.zeros((N, K), dtype=np.float32)
p_knn = np.zeros((N, K), dtype=np.float32)

for fold in range(5):
    ckpt = torch.load(MODEL_DIR / f"mlp_v8_f{fold}.pt", map_location="cpu", weights_only=True)
    mlp_m = ResidualMLP(in_dim=ckpt["in_dim"], hidden_dim=ckpt["hidden_dim"], n_classes=ckpt["n_classes"])
    mlp_m.load_state_dict(ckpt["state_dict"])
    mlp_m.eval()

    p_mlp += predict_mlp_proba(mlp_m, X_mlp) / 5.0
    p_lr += lr_models[fold].predict_proba(X_master).astype(np.float32) / 5.0
    p_svm += svm_models[fold].predict_proba(X_svm).astype(np.float32) / 5.0
    p_lgb += lgb_models[fold].predict_proba(X_lgb).astype(np.float32) / 5.0
    p_knn += knn_models[fold].predict_proba(X_master).astype(np.float32) / 5.0
    print(f"  Fold {fold} inference selesai.")

p_ens = W_ENS5[0] * p_mlp + W_ENS5[1] * p_lr + W_ENS5[2] * p_svm + W_ENS5[3] * p_lgb + W_ENS5[4] * p_knn
pred_idx = np.argmax(p_ens, axis=1)
pred_labels = np.array([CLASSES[i] for i in pred_idx])

sub_df = pd.DataFrame({"Id": sample_ids, "Phenomenon": pred_labels})
sub_df.to_csv(OUTPUT_SUB_PATH, index=False)
print(f"\nInferensi zero-retraining selesai dalam {time.time()-t0:.1f}s -> {OUTPUT_SUB_PATH}")
'''))

    # Cell 7: Integrity Checks & Exact Bit-for-Bit Verification
    cells.append(nbf.v4.new_code_cell(r'''# =============================================================================
# VALIDASI INTEGRITAS SUBMISSION & BUKTI IDENTIK 3.180/3.180 (100,00%)
# =============================================================================
chk = pd.read_csv(OUTPUT_SUB_PATH)
ref_sample = pd.read_csv(SAMPLE_SUB)

assert list(chk.columns) == ["Id", "Phenomenon"], f"Kolom tidak valid: {list(chk.columns)}"
assert len(chk) == 3180, f"Jumlah baris harus 3180, terbaca {len(chk)}"
assert chk["Id"].tolist() == ref_sample["Id"].tolist(), "Urutan Id tidak cocok dengan sample_submission.csv!"
assert int(chk["Phenomenon"].isna().sum()) == 0, "Ditemukan nilai NaN!"
assert set(chk["Phenomenon"].unique()) == set(CLASSES), f"Kelas tidak lengkap: {set(chk['Phenomenon'].unique())}"

sha_out = hashlib.sha256(OUTPUT_SUB_PATH.read_bytes()).hexdigest()
print(f"Status Validasi CSV : VALID (3.180 baris, 0 NaN, 6/6 kelas lengkap, urutan Id 100% cocok)")
print(f"Output CSV SHA-256  : {sha_out}")

if REF_SUB_PATH.exists():
    ref_df = pd.read_csv(REF_SUB_PATH)
    matches = int((chk["Phenomenon"].values == ref_df["Phenomenon"].values).sum())
    sha_ref = hashlib.sha256(REF_SUB_PATH.read_bytes()).hexdigest()
    print(f"Ref Kaggle SHA-256  : {sha_ref}")
    print(f"Exact Match vs Kaggle submission_v8_ghani.csv (LB 0.49893): {matches}/{N} ({matches/N*100:.2f}%)")
    assert matches == N, f"Mismatch terhadap submission_v8_ghani.csv: {matches}/{N}"

display(chk.head(10))

vc = chk["Phenomenon"].value_counts()
dist_df = pd.DataFrame({
    "Phenomenon": vc.index,
    "Count": vc.values,
    "Share (%)": np.round(vc.values / N * 100.0, 2),
})
display(dist_df)

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(dist_df["Phenomenon"], dist_df["Count"], color="#2f855a")
for x_i, v in enumerate(dist_df["Count"]):
    ax.text(x_i, v + 20, f"{v}\n({v/N*100:.1f}%)", ha="center", va="bottom", fontsize=9)
ax.set_title("Distribusi Prediksi Zero-Retraining Inference Task-2 v8 (N = 3.180)")
ax.set_ylabel("Jumlah Pasang Citra")
ax.set_ylim(0, max(dist_df["Count"]) * 1.18)
plt.tight_layout()
plt.show()
'''))

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.10"},
    }
    out_p = NB_DIR / "02_submission_inference_task2_v8_ghani.ipynb"
    with open(out_p, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    return out_p


if __name__ == "__main__":
    p1 = build_training_notebook()
    p2 = build_inference_notebook()
    print(f"Generated:\n  1. {p1}\n  2. {p2}")
