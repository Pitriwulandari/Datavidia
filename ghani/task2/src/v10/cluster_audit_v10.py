"""Task-2 v10 Part 2: 100% Pure De-Striped 4-Backbone True-Color Dual-Modality Feature Space
& Two-Branch Fine Micro-Clustering Audit (ZERO legacy striped/grayscale v3/v4 caches!).

4 Clean True-Color Pure-Vision Backbones:
  1. SatlasPretrain Aerial_SwinB_SI (256px)  [v8 clean cache]
  2. DINOv2 ViT-B/14-reg4          (224px)  [v8 clean cache]
  3. DINOv2 ViT-S/14               (336px)  [v10 clean cache: 24x24=576 spatial tokens!]
  4. ConvNeXt-Base IMAGENET1K_V1   (224px)  [v10 clean cache: pure CNN 1024-d!]
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import igraph as ig
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "ghani" / "task2" / "src" / "v4"))
sys.path.insert(0, str(ROOT / "ghani" / "task2" / "src" / "v5"))
sys.path.insert(0, str(ROOT / "ghani" / "task2" / "src" / "v8"))
from align_extract_v4 import l2norm, warp_post_to_pre  # noqa: E402
from extract_v5 import detint_clean_rgb  # noqa: E402
from extract_v8_clean import destripe_axis_aligned  # noqa: E402
from cluster_audit_v8 import regime_center_l2  # noqa: E402

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

FEN_DIR = ROOT / "Task-2" / "Fenomena"
C3_DIR = ROOT / "ghani" / "task2" / "cache" / "v3"
C4_DIR = ROOT / "ghani" / "task2" / "cache" / "v4"
C8_DIR = ROOT / "ghani" / "task2" / "cache" / "v8"
C10_DIR = ROOT / "ghani" / "task2" / "cache" / "v10"


def detect_bright_sar_v10(
    sat8, din8, vs10, cx10, ph8, p3, sar_state: dict | None = None
) -> tuple[np.ndarray, np.ndarray, dict]:
    """100% Unsupervised, zero-retraining-safe BRIGHT Optical->SAR detector on all 4 clean backbones.
    Fixes both v9 edge cases: captures O45 urban SAR while excluding RGB flooded farmland (V05)!
    """
    pf8 = np.nan_to_num(ph8["features"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    pm = {k: i for i, k in enumerate(list(ph8["feature_names"]))}
    au8 = ph8["audit"]
    am = {k: i for i, k in enumerate(list(ph8["audit_names"]))}

    g_pre = (p3["audit_flags"][:, 2] > 0.5)
    g_pst = (p3["audit_flags"][:, 3] > 0.5)
    both_gray = g_pre & g_pst

    X_pre = l2norm(np.hstack([
        l2norm(sat8["f2_pre"].astype(np.float32)),
        l2norm(sat8["f3_pre"].astype(np.float32)),
        l2norm(din8["pmean_pre"].astype(np.float32)),
        l2norm(vs10["pmean_pre"].astype(np.float32)),
        l2norm(cx10["gmean_pre"].astype(np.float32)),
    ]))
    X_pst = l2norm(np.hstack([
        l2norm(sat8["f2_post"].astype(np.float32)),
        l2norm(sat8["f3_post"].astype(np.float32)),
        l2norm(din8["pmean_post"].astype(np.float32)),
        l2norm(vs10["pmean_post"].astype(np.float32)),
        l2norm(cx10["gmean_post"].astype(np.float32)),
    ]))
    X_diff = X_pst - X_pre

    c1 = au8[:, am["c_pre"]].astype(np.float32)
    c2 = au8[:, am["c_pst"]].astype(np.float32)
    sat1 = au8[:, am["sat_pre_raw"]].astype(np.float32)
    sat2 = au8[:, am["sat_pst_raw"]].astype(np.float32)
    lum1 = au8[:, am["lum_pre_raw"]].astype(np.float32)
    lum2 = au8[:, am["lum_pst_raw"]].astype(np.float32)
    lap_lr = pf8[:, pm["lap_log_ratio"]].astype(np.float32)
    charc_d = pf8[:, pm["charc_delta"]].astype(np.float32)
    wat_d = pf8[:, pm["water_delta"]].astype(np.float32)

    pix_raw = np.column_stack([
        c2, c2 - c1, sat2 - sat1, (lum2 - lum1) / 100.0, lum2 / 100.0,
        lap_lr, charc_d, wat_d, (X_pre * X_pst).sum(axis=1),
    ]).astype(np.float32)

    if sar_state is None:
        pca_d = PCA(n_components=28, random_state=SEED).fit(X_diff)
        pca_p = PCA(n_components=28, random_state=SEED).fit(X_pst)
        sc_pix = StandardScaler().fit(pix_raw)
        Z_mod = np.hstack([
            l2norm(pca_d.transform(X_diff).astype(np.float32)),
            l2norm(pca_p.transform(X_pst).astype(np.float32)),
            0.35 * np.clip(sc_pix.transform(pix_raw), -4.0, 4.0).astype(np.float32),
        ]).astype(np.float32)

        km = KMeans(n_clusters=30, random_state=SEED, n_init=20).fit(Z_mod)
        mono_post = (c2 > 0.978) & (c1 < 0.990) & (~both_gray)
        sar_clusters = []
        print("  [Unsupervised 4-Backbone Modality Discovery — 30 shift clusters]:", flush=True)
        for k in range(30):
            m = (km.labels_ == k)
            n_k = int(m.sum())
            mp_rate = float(mono_post[m].mean())
            lr_med = float(np.median(lap_lr[m]))
            dl_med = float(np.median(lum2[m] - lum1[m]))
            c2_med = float(np.median(c2[m]))
            # Pure radar speckle criterion: high monochrome post + sharp positive speckle jump + not pre-darkened!
            is_sar_cl = (mp_rate >= 0.35) and (lr_med >= 0.38) and (dl_med <= 25.0)
            tag = " <--- BRIGHT SAR!" if is_sar_cl else ""
            if is_sar_cl or mp_rate >= 0.30 or lr_med >= 0.50:
                print(
                    f"    M{k:02d} n={n_k:3d}: mono_pst={mp_rate*100:4.1f}% c2_med={c2_med:.3f} "
                    f"lap_lr={lr_med:+.2f} dlum={dl_med:+5.1f}{tag}",
                    flush=True,
                )
            if is_sar_cl:
                sar_clusters.append(k)

        assert len(sar_clusters) >= 1, "No unsupervised SAR-post cluster found!"
        y_pseudo_sar = np.isin(km.labels_, sar_clusters).astype(np.int32)
        X_clf = np.hstack([X_pst, X_diff, 0.22 * np.clip(sc_pix.transform(pix_raw), -4.0, 4.0)]).astype(np.float32)
        clf = LogisticRegression(C=1.5, class_weight="balanced", max_iter=500, random_state=SEED)
        clf.fit(X_clf, y_pseudo_sar)
        p_sar = clf.predict_proba(X_clf)[:, 1].astype(np.float32)
        # Pixel-safeguarded SAR flag: catches urban O45 SAR (c2>0.96) while rejecting RGB flooded farms (V05)!
        is_sar = (
            ((p_sar >= 0.58) & (c2 >= 0.955))
            | ((p_sar >= 0.80) & (lum2 < 45.0))
            | ((p_sar >= 0.72) & both_gray)
        ).astype(np.int32)
        sar_state_out = {"sc_pix": sc_pix, "clf": clf, "sar_clusters": sar_clusters}
        return p_sar, is_sar, sar_state_out
    else:
        sc_pix = sar_state["sc_pix"]
        clf = sar_state["clf"]
        X_clf = np.hstack([X_pst, X_diff, 0.22 * np.clip(sc_pix.transform(pix_raw), -4.0, 4.0)]).astype(np.float32)
        p_sar = clf.predict_proba(X_clf)[:, 1].astype(np.float32)
        is_sar = (
            ((p_sar >= 0.58) & (c2 >= 0.955))
            | ((p_sar >= 0.80) & (lum2 < 45.0))
            | ((p_sar >= 0.72) & both_gray)
        ).astype(np.int32)
        return p_sar, is_sar, sar_state


def build_v10_clean_matrix(center_state: dict | None = None):
    """Build 100% Pure De-Striped 4-Backbone True-Color Master Matrix + 4-Backbone Optical-PRE Bridge."""
    sat8 = np.load(C8_DIR / "v8_satlas_swinb.npz")
    din8 = np.load(C8_DIR / "v8_dinov2_vitb.npz")
    ph8 = np.load(C8_DIR / "v8_phys_clean.npz", allow_pickle=True)
    p3 = np.load(C3_DIR / "phys_v3.npz", allow_pickle=True)
    vs10 = np.load(C10_DIR / "v10_dinov2_vits336.npz")
    cx10 = np.load(C10_DIR / "v10_convnext_rgb.npz")

    sar_st_in = None if center_state is None else center_state["sar_state"]
    p_sar, is_sar, sar_st_out = detect_bright_sar_v10(sat8, din8, vs10, cx10, ph8, p3, sar_state=sar_st_in)

    g_pre = (p3["audit_flags"][:, 2] > 0.5).astype(np.int32)
    g_pst = (p3["audit_flags"][:, 3] > 0.5).astype(np.int32)
    both_gray = ((g_pre > 0) & (g_pst > 0)).astype(np.int32)

    # 3-Regime Post Modality: 0=Optical RGB, 1=Paired Gray, 2=BRIGHT SAR-Radar Post!
    reg_pst3 = np.zeros(len(g_pre), dtype=np.int32)
    reg_pst3[both_gray > 0] = 1
    reg_pst3[is_sar > 0] = 2

    views = [
        # 1. SatlasPretrain Aerial_SwinB_SI (256px Satellite-Native Swin Transformer)
        ("sat_f2_pre",     1.65, sat8["f2_pre"],                         g_pre,    True),
        ("sat_f2_post",    1.65, sat8["f2_post"],                        reg_pst3, False),
        ("sat_f3_pre",     0.75, sat8["f3_pre"],                         g_pre,    True),
        ("sat_f3_post",    0.70, sat8["f3_post"],                        reg_pst3, False),
        ("sat_f2_topchg",  0.55, sat8["f2_topchg_post"],                 reg_pst3, False),
        # 2. DINOv2 ViT-B/14-reg4 (224px Register ViT)
        ("dinb_pm_pre",    1.55, din8["pmean_pre"],                      g_pre,    True),
        ("dinb_pm_pst",    1.60, din8["pmean_post"],                     reg_pst3, False),
        ("dinb_cls_pre",   0.90, din8["cls_pre"],                        g_pre,    True),
        ("dinb_cls_pst",   0.90, din8["cls_post"],                       reg_pst3, False),
        ("dinb_topchg",    0.55, din8["topchg_post"],                    reg_pst3, False),
        ("dinb_diff",      0.50, din8["pmean_post"] - din8["pmean_pre"], reg_pst3, False),
        # 3. DINOv2 ViT-S/14 (336px HIGH-RES 576-Token True-Color ViT!)
        ("vs336_pm_pre",   1.45, vs10["pmean_pre"],                      g_pre,    True),
        ("vs336_pm_pst",   1.50, vs10["pmean_post"],                     reg_pst3, False),
        ("vs336_cls_pre",  0.80, vs10["cls_pre"],                        g_pre,    True),
        ("vs336_cls_pst",  0.80, vs10["cls_post"],                       reg_pst3, False),
        ("vs336_topchg",   0.55, vs10["topchg_post"],                    reg_pst3, False),
        ("vs336_topdif",   0.45, vs10["topchg_diff"],                    reg_pst3, False),
        # 4. ConvNeXt-Base (224px Pure Modern ConvNet on Clean True Color!)
        ("cnx_gm_pre",     1.20, cx10["gmean_pre"],                      g_pre,    True),
        ("cnx_gm_pst",     1.25, cx10["gmean_post"],                     reg_pst3, False),
        ("cnx_topchg",     0.45, cx10["topchg_post"],                    reg_pst3, False),
        ("cnx_topdif",     0.40, cx10["topchg_diff"],                    reg_pst3, False),
    ]

    new_state = {"sar_state": sar_st_out} if center_state is None else center_state
    blocks = []
    pre_blocks = []
    for key, wt, arr, reg, is_pre_v in views:
        st = None if center_state is None else center_state[key]
        c_arr, st_out = regime_center_l2(arr, reg, st)
        if center_state is None:
            new_state[key] = st_out
        blocks.append(wt * c_arr)
        if is_pre_v:
            pre_blocks.append(wt * c_arr)

    pf8 = np.nan_to_num(ph8["features"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    loc_all = np.nan_to_num(np.hstack([
        sat8["loc_stats"], din8["loc_stats"], vs10["loc_stats"], cx10["loc_stats"]
    ]).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    phys_full = np.hstack([pf8, loc_all]).astype(np.float32)

    if center_state is None:
        sc10 = StandardScaler().fit(phys_full)
        new_state["sc10"] = sc10
    else:
        sc10 = center_state["sc10"]
    pf_raw = np.clip(sc10.transform(phys_full), -4.0, 4.0).astype(np.float32)
    st_p = None if center_state is None else center_state["pf10_reg"]
    pf_c, st_p_out = regime_center_l2(pf_raw, reg_pst3, st_p)
    if center_state is None:
        new_state["pf10_reg"] = st_p_out
    blocks.append(0.60 * pf_c)

    X_master = l2norm(np.hstack(blocks).astype(np.float32))
    X_pre4 = l2norm(np.hstack(pre_blocks).astype(np.float32))
    return X_master, X_pre4, phys_full, new_state, ph8, both_gray, is_sar, p_sar


def run_louvain_subset(X_sub: np.ndarray, k_nn: int, res_grid: list[float], target_n: int, min_sz: int):
    M = len(X_sub)
    nn = NearestNeighbors(n_neighbors=min(k_nn + 1, M), metric="cosine", n_jobs=-1).fit(X_sub)
    dists, nbrs = nn.kneighbors(X_sub)
    sims = np.clip(1.0 - dists[:, 1:], 0.0, 1.0)
    nbrs = nbrs[:, 1:]
    nbr_sets = [set(nbrs[i].tolist()) for i in range(M)]

    edge_map: dict[tuple[int, int], float] = {}
    for i in range(M):
        for r in range(nbrs.shape[1]):
            j = int(nbrs[i, r])
            if i == j:
                continue
            u, v = (i, j) if i < j else (j, i)
            w = float(sims[i, r]) ** 3
            if i in nbr_sets[j]:
                w *= 1.40
            if (u, v) not in edge_map or w > edge_map[(u, v)]:
                edge_map[(u, v)] = w

    g = ig.Graph(n=M, edges=list(edge_map.keys()), directed=False)
    g.es["weight"] = list(edge_map.values())

    best = None
    for res in res_grid:
        random.seed(SEED)
        part = g.community_multilevel(weights="weight", resolution=res)
        raw = np.array(part.membership, dtype=np.int32)
        vals, cnts = np.unique(raw, return_counts=True)
        n_maj = int((cnts >= min_sz).sum())
        tiny_n = int(cnts[cnts < min_sz].sum())
        print(f"    Louvain res={res:.1f}: {n_maj} major (>={min_sz}), tiny={tiny_n}, mod={part.modularity:.4f}", flush=True)
        score = abs(n_maj - target_n) + 0.05 * tiny_n
        if best is None or score < best[0]:
            best = (score, res, raw, float(part.modularity))

    _, res, raw, mod = best
    vals, cnts = np.unique(raw, return_counts=True)
    maj_order = vals[cnts >= min_sz]
    maj_order = maj_order[np.argsort(-cnts[cnts >= min_sz])]
    n_maj = len(maj_order)
    cents = np.vstack([l2norm(X_sub[raw == c].mean(0, keepdims=True))[0] for c in maj_order]).astype(np.float32)

    lab = np.full(M, -1, dtype=np.int32)
    for nc, oc in enumerate(maj_order):
        lab[raw == oc] = nc
    tiny_m = lab < 0
    if tiny_m.any():
        lab[tiny_m] = np.argmax(X_sub[tiny_m] @ cents.T, axis=1)
    cents = np.vstack([l2norm(X_sub[lab == c].mean(0, keepdims=True))[0] for c in range(n_maj)]).astype(np.float32)
    print(f"  Selected res={res:.1f}: {n_maj} clusters (tiny={int(tiny_m.sum())}), mod={mod:.4f}", flush=True)
    return lab, cents, res, mod


def main():
    t0 = time.time()
    C10_DIR.mkdir(parents=True, exist_ok=True)
    sample_ids = json.load(open(C8_DIR / "sample_ids.json", "r", encoding="utf-8"))
    N = len(sample_ids)
    aln = np.load(C4_DIR / "alignment_v4.npz")
    bang, bdy, bdx = aln["best_ang"], aln["best_dy"], aln["best_dx"]

    cl3 = np.load(C3_DIR / "clusters_v3_clean.npz")["lab_clean"]
    beirut_v3 = (cl3 == 22)
    cl8 = np.load(C8_DIR / "clusters_v8_micro.npz")["lab_micro"]
    s9 = pd.read_csv(ROOT / "ghani" / "submissions" / "task2" / "submission_v9_ghani.csv").set_index("Id").loc[sample_ids]["Phenomenon"].values

    print("=== 1. BUILDING v10 100% PURE DE-STRIPED 4-BACKBONE DUAL-MODALITY MATRIX ===", flush=True)
    X_master, X_pre4, phys_full, state_out, ph8, both_gray, is_sar, p_sar = build_v10_clean_matrix(None)
    print(f"X_master={X_master.shape}, X_pre4={X_pre4.shape}, phys_full={phys_full.shape}", flush=True)
    print(f"Unsupervised BRIGHT SAR-Post detected: {int(is_sar.sum())}/{N} ({is_sar.mean()*100:.1f}%)", flush=True)
    vc_sar = pd.Series(cl8[is_sar > 0]).value_counts().head(10).to_dict()
    print("  Unsupervised SAR breakdown by v8 cluster:", {f"V{k:02d}": v for k, v in vc_sar.items()}, flush=True)

    opt_idx = np.where(is_sar == 0)[0]
    sar_idx = np.where(is_sar == 1)[0]
    print(f"\n=== 2A. BRANCH A: OPTICAL+OPTICAL FINE LOUVAIN (n={len(opt_idx)}) ===", flush=True)
    lab_opt, cents_opt, res_opt, mod_opt = run_louvain_subset(
        X_master[opt_idx], k_nn=16, res_grid=[6.0, 6.8, 7.6, 8.4], target_n=62, min_sz=12
    )
    n_opt = len(cents_opt)

    print(f"\n=== 2B. BRANCH B: BRIGHT SAR 4-BACKBONE OPTICAL-PRE LOUVAIN (n={len(sar_idx)}) ===", flush=True)
    lab_sar, cents_sar, res_sar, mod_sar = run_louvain_subset(
        X_pre4[sar_idx], k_nn=11, res_grid=[1.6, 2.0, 2.4, 2.8], target_n=14, min_sz=7
    )
    n_sar = len(cents_sar)

    n_total = n_opt + n_sar
    lab_v10 = np.empty(N, dtype=np.int32)
    lab_v10[opt_idx] = lab_opt
    lab_v10[sar_idx] = n_opt + lab_sar
    cents_v10 = np.vstack([l2norm(X_master[lab_v10 == c].mean(0, keepdims=True))[0] for c in range(n_total)]).astype(np.float32)

    np.savez_compressed(
        C10_DIR / "clusters_v10_dual.npz",
        ids=np.array(sample_ids),
        lab_v10=lab_v10,
        cents_v10=cents_v10,
        is_sar=is_sar,
        p_sar=p_sar,
        n_opt=np.int32(n_opt),
        n_sar=np.int32(n_sar),
    )

    pf8 = ph8["features"]; pm = {k: i for i, k in enumerate(list(ph8["feature_names"]))}
    au8 = ph8["audit"]; am = {k: i for i, k in enumerate(list(ph8["audit_names"]))}
    st_pst = au8[:, am["hv_pst_raw"]] > 0.14
    cld_pst = au8[:, am["cld_pst"]] * 100.0
    cld_max = np.maximum(au8[:, am["cld_pre"]], au8[:, am["cld_pst"]])
    chg = pf8[:, pm["chg_mean"]]
    c_beir = l2norm(X_pre4[beirut_v3].mean(0, keepdims=True))[0]
    b_pre_sim = X_pre4 @ c_beir

    rows = []
    for c in range(n_total):
        m = (lab_v10 == c)
        is_b = (c >= n_opt)
        tag = f"S{c-n_opt:02d}" if is_b else f"O{c:02d}"
        vc8c = pd.Series(cl8[m]).value_counts().head(2)
        v8c_s = "+".join(f"V{k:02d}({v})" for k, v in vc8c.items())
        vc9l = pd.Series(s9[m]).value_counts()
        v9l_s = f"{vc9l.index[0][:4]}({vc9l.iloc[0]/m.sum()*100:.0f}%)"
        v9_2nd = f"/{vc9l.index[1][:4]}({vc9l.iloc[1]/m.sum()*100:.0f}%)" if len(vc9l) > 1 and vc9l.iloc[1] / m.sum() >= 0.15 else ""
        rows.append({
            "cid": c, "tag": tag, "branch": "SAR" if is_b else "OPT", "n": int(m.sum()),
            "pct_gray": round(float(both_gray[m].mean() * 100), 1),
            "st_pst%": round(float(st_pst[m].mean() * 100), 1),
            "cld_pst": round(float(cld_pst[m].mean()), 2),
            "charc_d": round(float(pf8[m, pm["charc_delta"]].mean()), 3),
            "lap_lr": round(float(pf8[m, pm["lap_log_ratio"]].mean()), 2),
            "b_v3c22": int(beirut_v3[m].sum()),
            "b_pre": round(float(b_pre_sim[m].mean()), 3),
            "from_v8": v8c_s,
            "v9_dist": v9l_s + v9_2nd,
        })
    df = pd.DataFrame(rows)
    df.to_csv(C10_DIR / "micro_profiles_v10.csv", index=False)
    print(f"\nSaved {C10_DIR / 'micro_profiles_v10.csv'} ({n_opt} OPT + {n_sar} SAR = {n_total} clusters)", flush=True)
    print(df[["cid", "tag", "n", "pct_gray", "cld_pst", "lap_lr", "b_v3c22", "b_pre", "from_v8", "v9_dist"]].to_string(index=False), flush=True)

    # Render crisp HIGH-RES montages for ALL SAR clusters + ALL mixed/non-unanimous OPT clusters (2 rand + 2 top-chg)!
    for old in C10_DIR.glob("montage_v10_*.jpg"):
        old.unlink()
    rng = np.random.RandomState(SEED)
    T = 152
    per_page = 7

    def render_pages(cids: list[int], prefix: str):
        for pg in range(0, len(cids), per_page):
            chunk = cids[pg:pg + per_page]
            can = Image.new("RGB", (170 + 4 * (2 * T + 6), len(chunk) * (T + 18)), "white")
            dr = ImageDraw.Draw(can)
            for r, c in enumerate(chunk):
                idx_c = np.where(lab_v10 == c)[0]
                clean_c = idx_c[cld_max[idx_c] < 0.03]
                pool = clean_c if len(clean_c) >= 4 else idx_c
                top_chg = pool[np.argsort(-chg[pool])]
                p_chg = list(top_chg[:2])
                rem = [x for x in pool if x not in p_chg]
                p_rnd = list(rng.choice(rem, size=min(2, len(rem)), replace=False)) if rem else []
                picks = (p_rnd + p_chg + list(idx_c))[:4]
                rd = rows[c]
                lbl = (
                    f"{rd['tag']} (id={c}) n={rd['n']}\n"
                    f"{rd['from_v8']}\n"
                    f"v9:{rd['v9_dist']}\n"
                    f"B={rd['b_v3c22']} bPre={rd['b_pre']:+.2f}\n"
                    f"gr={rd['pct_gray']}% cl={rd['cld_pst']}%\n"
                    f"lR={rd['lap_lr']:+.2f} ch={rd['charc_d']:+.2f}"
                )
                dr.text((4, r * (T + 18) + 8), lbl, fill="black")
                for j, ii in enumerate(picks):
                    sid = sample_ids[ii]
                    with Image.open(FEN_DIR / sid / "pre.jpg") as i1, Image.open(FEN_DIR / sid / "post.jpg") as i2:
                        a1 = np.asarray(i1.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR), dtype=np.uint8)
                        a2 = np.asarray(i2.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR), dtype=np.uint8)
                    ds1, _ = destripe_axis_aligned(a1, 0.08)
                    ds2, _ = destripe_axis_aligned(a2, 0.08)
                    im2 = warp_post_to_pre(Image.fromarray(ds2), float(bang[ii]), int(bdy[ii]), int(bdx[ii]), 512)
                    r1 = detint_clean_rgb(Image.fromarray(ds1).crop((40, 40, 472, 472)).resize((T, T), Image.Resampling.LANCZOS), False)
                    r2 = detint_clean_rgb(im2.crop((40, 40, 472, 472)).resize((T, T), Image.Resampling.LANCZOS), False)
                    x0 = 170 + j * (2 * T + 6)
                    y0 = r * (T + 18) + 2
                    can.paste(r1, (x0, y0))
                    can.paste(r2, (x0 + T + 2, y0))
                    tp = "R" if j < 2 else "E"
                    dr.text((x0 + 2, y0 + T + 2), f"[{tp}]V{cl8[ii]:02d}:{sid[:7]}:{s9[ii][:4]}", fill="black")
            out_p = C10_DIR / f"montage_v10_{prefix}_p{pg//per_page}.jpg"
            can.save(out_p, quality=86)
            print(f"Saved {out_p}", flush=True)

    # Render ALL SAR clusters + ALL OPT clusters where v9 purity < 90% OR Volcano/Tsunami/Explosion/high-cloud/dark!
    audit_opt = [
        r["cid"] for r in rows[:n_opt]
        if ("/" in r["v9_dist"]) or any(k in r["v9_dist"] for k in ("Volc", "Tsun", "Expl"))
        or r["pct_gray"] >= 18.0 or r["cld_pst"] >= 4.0 or r["lap_lr"] <= -0.8
        or r["b_v3c22"] > 0 or "V00" in r["from_v8"] or "V17" in r["from_v8"] or "V11" in r["from_v8"] or "V27" in r["from_v8"]
    ]
    print(f"Rendering {len(audit_opt)} key/suspect OPT clusters + ALL {n_sar} SAR clusters...", flush=True)
    render_pages(audit_opt, "opt_key")
    render_pages(list(range(n_opt, n_total)), "sar")
    print(f"DONE cluster_audit_v10 in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
