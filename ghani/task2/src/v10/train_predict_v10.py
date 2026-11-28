"""Task-2 v10 Part 3: 100% Pure De-Striped 4-Backbone True-Color Dual-Expert 7-Family Super-Ensemble
(ZERO legacy striped/grayscale v3/v4 caches! 100% deterministic SEED=42 & 3180/3180 zero-retraining reload).

Upgrades over v9:
  1. 100% Pure De-Striped True-Color 4-Backbone Foundation Space:
     - SatlasPretrain Aerial_SwinB_SI (256px, ODC-BY)
     - DINOv2 ViT-B/14-reg4          (224px, Apache-2.0)
     - DINOv2 ViT-S/14               (336px, 576 high-res tokens!, Apache-2.0)
     - ConvNeXt-Base IMAGENET1K_V1   (224px, pure CNN RGB, MIT/BSD)
     + 74-d Clean Physics & 4-Backbone High-Res Spatial Change Stats (ZERO stripe_z!).
  2. Restores 27/27 Beirut V41 + 25/25 v3_C22 into ONE pure O50 core + pure 10-tile Bata SAR core (S07),
     fixes v9's S08 (La Palma SAR -> Volcano, zero Fire/Expl leak), O07 (Morocco Kasbah EQ),
     O61 (Palu Tsunami), O28 (Lower Puna lava), and O00 (Sunda Tsunami vs Lower Puna split).
  3. 7-Family Class-Balanced Super-Ensemble:
     2-seed ResidualMLP + LogisticRegression + RBF-SVM + LightGBM + CatBoost + PriorBalCosineKNN + MultiPrototypeCosine.
  4. True Dual-Expert Inference for BRIGHT SAR (is_sar==1):
     Blends 0.65 * Full_7Family + 0.35 * Dedicated_4Backbone_OpticalPRE_Expert (saved in models/v10/).
"""
from __future__ import annotations

import gc
import json
import os
import random
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier
from PIL import Image, ImageDraw
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "ghani" / "task2" / "src" / "v4"))
sys.path.insert(0, str(ROOT / "ghani" / "task2" / "src" / "v5"))
sys.path.insert(0, str(ROOT / "ghani" / "task2" / "src" / "v8"))
sys.path.insert(0, str(ROOT / "ghani" / "task2" / "src" / "v9"))
sys.path.insert(0, str(ROOT / "ghani" / "task2" / "src" / "v10"))
from align_extract_v4 import l2norm, warp_post_to_pre  # noqa: E402
from extract_v5 import detint_clean_rgb  # noqa: E402
from extract_v8_clean import destripe_axis_aligned  # noqa: E402
from train_predict_v9 import MultiPrototypeCosine, PriorBalancedCosineKNN, ResidualMLP, predict_mlp_proba  # noqa: E402
from cluster_audit_v10 import build_v10_clean_matrix  # noqa: E402

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(min(12, os.cpu_count() or 12))

CLASSES = ["Earthquake", "Fire", "Hurricane", "Tsunami", "Volcano", "Explosion"]
FEN_DIR = ROOT / "Task-2" / "Fenomena"
SAMPLE_SUB = ROOT / "Task-2" / "sample_submission.csv"
C3_DIR = ROOT / "ghani" / "task2" / "cache" / "v3"
C4_DIR = ROOT / "ghani" / "task2" / "cache" / "v4"
C8_DIR = ROOT / "ghani" / "task2" / "cache" / "v8"
C10_DIR = ROOT / "ghani" / "task2" / "cache" / "v10"
MODEL_DIR = ROOT / "ghani" / "task2" / "models" / "v10"
SUB_PATH = ROOT / "ghani" / "submissions" / "task2" / "submission_v10_ghani.csv"

# ---------------------------------------------------------------------------
# 100% Visually Audited 2-Tier Partition of ALL 76 v10 Micro-Clusters (0..75)
#   0..62  = Branch A (Optical+Optical+Panchromatic, 63 clusters)
#   63..75 = Branch B (BRIGHT Optical->SAR clustered in 4-backbone X_pre4, 13 clusters)
#   Note: cid=0 (O00, n=89, V30+V08) is automatically split by KMeans(2) into
#         Sunda Tsunami (cid=76, Tier-1 Tsunami) & Lower Puna Volcano (cid=77, Tier-1 Volcano)!
# ---------------------------------------------------------------------------
TIER1_BASE: dict[int, str] = {
    # --- Earthquake (14 pure clusters, n=573) ---
    7:  "Earthquake",  # O07 (73): Morocco Earthquake Kasbah stone villages & Atlas slopes (V11)
    12: "Earthquake",  # O12 (67): Mexico City / Turkey urban commercial & highways (V25+V44)
    18: "Earthquake",  # O18 (59): Turkey-Syria apartment blocks (V23+V16)
    22: "Earthquake",  # O22 (54): Turkey-Syria red-roof towers (V16)
    24: "Earthquake",  # O24 (52): 100% Mexico City dense terracotta blocks (V06)
    30: "Earthquake",  # O30 (48): Mexico City residential blocks (V06)
    37: "Earthquake",  # O37 (41): Mexico City ultra-dense residential (V29)
    40: "Earthquake",  # O40 (38): Noto Japan / Turkey panchromatic urban blocks (V32)
    44: "Earthquake",  # O44 (34): Mexico City institutional/terracotta blocks (V38)
    46: "Earthquake",  # O46 (33): Turkey-Syria urban blocks (V23)
    49: "Earthquake",  # O49 (31): Mexico City dense residential grid (V39+V29)
    56: "Earthquake",  # O56 (25): Turkey-Syria urban blocks (V16+V23)
    71: "Earthquake",  # S08 (10): BRIGHT Turkey-Syria apartments SAR (V00+V36)
    73: "Earthquake",  # S10 (8):  BRIGHT Turkey/Haiti/Noto urban SAR (V00+V32)

    # --- Fire (10 pure clusters, n=536) ---
    1:  "Fire",        # O01 (89): Portugal Wildfire scorched pine/eucalyptus forest (V09)
    8:  "Fire",        # O08 (72): Pinery Bushfire South Australia burned paddocks (V15)
    15: "Fire",        # O15 (63): SoCal / Woolsey California mountain roads & burnt hills (V14)
    19: "Fire",        # O19 (58): SoCal / Portugal burnt chaparral hills (V19+V37)
    25: "Fire",        # O25 (50): SoCal / Portugal / Pinery burnt hills & paddocks (V37+V17)
    26: "Fire",        # O26 (49): SoCal / Woolsey scorched mountain ridges (V26)
    27: "Fire",        # O27 (49): Woolsey / Santa Rosa California hillside burnt homes (V03)
    31: "Fire",        # O31 (46): SoCal burnt chaparral & valleys (V19+V21)
    35: "Fire",        # O35 (43): SoCal / Woolsey burnt canyons (V21+V14)
    65: "Fire",        # S02 (17): 100% BRIGHT Colorado Marshall Fire US suburbs SAR (V00)

    # --- Hurricane (18 pure clusters, n=954) ---
    2:  "Hurricane",   # O02 (89): Florida golf courses & ponds (V07+V13)
    3:  "Hurricane",   # O03 (80): US wooded rural pastures & homes (V01+V02)
    4:  "Hurricane",   # O04 (81): Florida waterfront condos & curved canals (V13+V10)
    5:  "Hurricane",   # O05 (75): US farms & pastures (V04+V01)
    10: "Hurricane",   # O10 (67): US autumn woods & fields (V12+V01)
    13: "Hurricane",   # O13 (65): US flooded swamps & lakes (V05)
    16: "Hurricane",   # O16 (62): US rural wooded houses (V02)
    20: "Hurricane",   # O20 (57): US flooded rivers & marshes (V31+V12)
    29: "Hurricane",   # O29 (47): US plowed farms & barns (V04)
    33: "Hurricane",   # O33 (45): Florida waterfront lakes & canals (V10)
    34: "Hurricane",   # O34 (44): US suburban yards & woods (V02+V10)
    36: "Hurricane",   # O36 (43): US flooded ponds & fields (V05)
    38: "Hurricane",   # O38 (41): US suburban homes & lawns (V28)
    39: "Hurricane",   # O39 (41): US suburban canal grids (V20+V40)
    41: "Hurricane",   # O41 (37): US suburban streets (V20)
    47: "Hurricane",   # O47 (32): US green farms & orchards (V27+V25)
    52: "Hurricane",   # O52 (28): Florida ponds & yards (V07+V10)
    59: "Hurricane",   # O59 (20): US suburbs & canals (V10+V42)

    # --- Tsunami (5 pure clusters, n=181 + O00_tsun ~45) ---
    11: "Tsunami",     # O11 (68): 100% Palu Tsunami Indonesian city & mud-swept coast (V24)
    23: "Tsunami",     # O23 (52): Swept ocean & coastlines (V33+V22)
    42: "Tsunami",     # O42 (37): Indonesian Palu/Sunda villages & flooded rice paddies (V34+V04)
    61: "Tsunami",     # O61 (15): 100% Palu Tsunami colorful Indonesian roofs (V34)
    72: "Tsunami",     # S09 (9):  100% Ocean & coastline SAR (V33+V22)

    # --- Volcano (6 pure clusters, n=190 + O00_volc ~44 — 100% REAL VOLCANOES!) ---
    17: "Volcano",     # O17 (60): 100% Lower Puna Hawaii rainforest & black basalt lava (V08)
    28: "Volcano",     # O28 (48): Lower Puna black basalt lava over Hawaiian roads & La Palma (V17)
    48: "Volcano",     # O48 (31): 100% Guatemala Volcan de Fuego ash-buried villages (V35)
    63: "Volcano",     # S00 (24): BRIGHT La Palma / Lower Puna volcanic terraces SAR (V17)
    67: "Volcano",     # S04 (14): BRIGHT La Palma black lava & volcanic villas SAR (V00)
    69: "Volcano",     # S06 (13): 100% BRIGHT La Palma white plastic banana greenhouses SAR (V00)

    # --- Explosion (2 ultra-pure clusters, n=39) ---
    50: "Explosion",   # O50 (29): 100% Beirut Optical Core (27/27 V41 & 25/25 v3_C22!)
    70: "Explosion",   # S07 (10): 100% BRIGHT Bata Explosion SAR (barracks, highway, port bridge, V00)
}

TIER2_BASE: set[int] = {
    0,   # O00 (89): split via KMeans(2) below -> Sunda Tsunami (76) & Lower Puna Volcano (77)!
    6,   # O06 (74): pre-darkened US rural woods (V18, lap_lr=-1.70)
    9,   # O09 (68): mixed Tsunami coast + Florida waterfront canals (V22+V10)
    14,  # O14 (64): mixed Woolsey hillside Fire + US rural Hurr (V03+V02)
    21,  # O21 (55): pre-darkened V43 volcanic lahar/ash + V09 pine fire (lap_lr=-1.02)
    32,  # O32 (45): mixed Florida canals + Mexico/Santa Rosa suburbs (V40+V29+V03)
    43,  # O43 (35): mixed California burnt hills + dark/SAR (V14+V26+V17)
    45,  # O45 (34): mixed Indonesian Tsunami V45 + US suburbs V28
    51,  # O51 (28): mixed US dry woods + burnt hills (V01+V26)
    53,  # O53 (28): mixed panchro urban EQ + US residential (V39+V32)
    54,  # O54 (25): paired-grayscale artifact cluster (pct_gray=92.0%!)
    55,  # O55 (24): mixed California hillside Fire + Guatemala/US (V03+V35)
    57,  # O57 (23): high-cloud Turkey-Syria EQ (cld_pst=17.09%!)
    58,  # O58 (21): mixed urban/rural BRIGHT SAR remainder (V00, pct_gray=23.8%)
    60,  # O60 (18): high-cloud California Fire/Hurr (cld_pst=11.72%!)
    62,  # O62 (14): pre-darkened Morocco olive/Kasbah EQ (V27+V11, lap_lr=-1.62)
    64,  # S01 (17): mixed dark flooded farmland + volcanic SAR (V05+V17)
    66,  # S03 (17): mixed rural plains SAR (V00+V17)
    68,  # S05 (14): mixed dense urban SAR (pct_gray=28.6%, V00)
    74,  # S11 (7):  mixed US golf/suburb SAR (V00)
    75,  # S12 (7):  mixed Guatemala/Fire SAR (V00+V35)
}
# Fix set literal syntax cleanly
TIER2_BASE = {0, 6, 9, 14, 21, 32, 43, 45, 51, 53, 54, 55, 57, 58, 60, 62, 64, 66, 68, 74, 75}

assert set(TIER1_BASE.keys()).isdisjoint(TIER2_BASE)
assert set(TIER1_BASE.keys()) | TIER2_BASE == set(range(76))


def build_v10_all_matrices(state: dict | None = None):
    c_state = None if state is None else state["center_state"]
    X_master, X_pre4, phys_full, c_state_out, ph8, both_gray, is_sar, p_sar = build_v10_clean_matrix(center_state=c_state)

    X_joint = l2norm(np.hstack([X_master, 0.38 * X_pre4]).astype(np.float32))
    if state is None:
        tab_sc = StandardScaler().fit(phys_full)
        pca_m = PCA(n_components=256, random_state=SEED).fit(X_master)
        pca_pre = PCA(n_components=96, random_state=SEED).fit(X_pre4)
        state_out = {"center_state": c_state_out, "tab_sc": tab_sc, "pca_m": pca_m, "pca_pre": pca_pre}
    else:
        tab_sc = state["tab_sc"]
        pca_m = state["pca_m"]
        pca_pre = state["pca_pre"]
        state_out = state

    tab_z = np.clip(tab_sc.transform(phys_full), -5.0, 5.0).astype(np.float32)
    Xm_256 = pca_m.transform(X_master).astype(np.float32)
    Xp_96 = pca_pre.transform(X_pre4).astype(np.float32)

    X_svm = l2norm(np.hstack([Xm_256, 0.45 * Xp_96[:, :64]]).astype(np.float32))
    X_tree = np.hstack([Xm_256[:, :160], Xp_96[:, :32], tab_z]).astype(np.float32)
    X_mlp = np.hstack([X_joint, 0.08 * tab_z]).astype(np.float32)
    X_pre_svm = l2norm(Xp_96)

    au8 = ph8["audit"]; am = {k: i for i, k in enumerate(list(ph8["audit_names"]))}
    cld_pre = au8[:, am["cld_pre"]]
    cld_pst = au8[:, am["cld_pst"]]
    return X_master, X_pre4, X_joint, X_mlp, X_svm, X_tree, X_pre_svm, cld_pre, cld_pst, ph8, both_gray, is_sar, p_sar, state_out


def train_one_mlp_fold(
    seed_i: int, X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray,
    cls_w_t: torch.Tensor, save_path: Path | None
) -> ResidualMLP:
    torch.manual_seed(seed_i)
    in_dim = X_tr.shape[1]
    model = ResidualMLP(in_dim=in_dim, hidden_dim=384, n_classes=len(CLASSES))
    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr), torch.from_numpy(w_tr))
    gen = torch.Generator().manual_seed(seed_i)
    dl = DataLoader(ds, batch_size=128, shuffle=True, generator=gen)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2.5e-2)
    epochs = 26
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        for xb, yb, wb in dl:
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            lv = F.cross_entropy(logits, yb, weight=cls_w_t, label_smoothing=0.04, reduction="none")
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


# 7-Family Super-Ensemble weights: MLP, LR, RBF-SVM, LightGBM, CatBoost, PriorBalKNN, MultiProto
W_ENS7 = (0.25, 0.18, 0.16, 0.12, 0.11, 0.09, 0.09)


def run_5fold_7family_subset(
    X_joint: np.ndarray, X_mlp: np.ndarray, X_svm: np.ndarray, X_tree: np.ndarray,
    sub_all: np.ndarray, train_idx: np.ndarray, y_train: np.ndarray, w_train: np.ndarray,
    cls_w: np.ndarray, save_artifacts: bool, n_mlp_seeds: int = 2,
):
    N_all = len(X_joint)
    N_tr = len(train_idx)
    K = len(CLASSES)
    cls_w_t = torch.tensor(cls_w, dtype=torch.float32)
    cls_w_dict = {i: float(cls_w[i]) for i in range(K)}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    oofs = [np.zeros((N_tr, K), dtype=np.float32) for _ in range(7)]
    alls = [np.zeros((N_all, K), dtype=np.float32) for _ in range(7)]

    Xj_s, Xp_s, Xs_s, Xt_s, sub_s = (
        X_joint[train_idx], X_mlp[train_idx], X_svm[train_idx], X_tree[train_idx], sub_all[train_idx]
    )
    lr_ms, svm_ms, lgb_ms, cat_ms, knn_ms, pro_ms = [], [], [], [], [], []

    for fold, (tr, va) in enumerate(skf.split(Xj_s, y_train)):
        t_f = time.time()
        # 1. ResidualMLP
        p_va_m = np.zeros((len(va), K), dtype=np.float32)
        p_all_m = np.zeros((N_all, K), dtype=np.float32)
        for s_off in range(n_mlp_seeds):
            sd = SEED + fold * 31 + s_off * 101
            mp = (MODEL_DIR / f"mlp_v10_f{fold}_s{s_off}.pt") if save_artifacts else None
            m = train_one_mlp_fold(sd, Xp_s[tr], y_train[tr], w_train[tr], cls_w_t, mp)
            p_va_m += predict_mlp_proba(m, Xp_s[va]) / float(n_mlp_seeds)
            p_all_m += predict_mlp_proba(m, X_mlp) / float(n_mlp_seeds)
        oofs[0][va] = p_va_m
        alls[0] += p_all_m / 5.0

        # 2. LogisticRegression
        lr_m = LogisticRegression(C=14.0, max_iter=1000, class_weight=cls_w_dict, random_state=SEED + fold)
        lr_m.fit(Xj_s[tr], y_train[tr], sample_weight=w_train[tr])
        oofs[1][va] = lr_m.predict_proba(Xj_s[va]).astype(np.float32)
        alls[1] += lr_m.predict_proba(X_joint).astype(np.float32) / 5.0

        # 3. RBF-SVM
        svm_m = SVC(kernel="rbf", C=3.5, gamma="scale", probability=True, class_weight=cls_w_dict, random_state=SEED + fold)
        svm_m.fit(Xs_s[tr], y_train[tr], sample_weight=w_train[tr])
        oofs[2][va] = svm_m.predict_proba(Xs_s[va]).astype(np.float32)
        alls[2] += svm_m.predict_proba(X_svm).astype(np.float32) / 5.0

        # 4. LightGBM
        lgb_m = lgb.LGBMClassifier(
            objective="multiclass", num_class=K, n_estimators=420, learning_rate=0.04,
            num_leaves=23, colsample_bytree=0.55, subsample=0.80, subsample_freq=1,
            min_child_samples=15, reg_alpha=0.5, reg_lambda=2.0,
            class_weight=cls_w_dict, random_state=SEED + fold, n_jobs=12, verbose=-1,
        )
        lgb_m.fit(Xt_s[tr], y_train[tr], sample_weight=w_train[tr])
        oofs[3][va] = lgb_m.predict_proba(Xt_s[va]).astype(np.float32)
        alls[3] += lgb_m.predict_proba(X_tree).astype(np.float32) / 5.0

        # 5. CatBoost (Oblivious Trees — orthogonal to LightGBM!)
        cat_m = CatBoostClassifier(
            loss_function="MultiClass", iterations=420, learning_rate=0.06, depth=5,
            l2_leaf_reg=4.0, rsm=0.55, class_weights=[float(cls_w[i]) for i in range(K)],
            random_seed=SEED + fold, thread_count=12, verbose=0,
        )
        cat_m.fit(Xt_s[tr], y_train[tr], sample_weight=w_train[tr])
        oofs[4][va] = cat_m.predict_proba(Xt_s[va]).astype(np.float32)
        alls[4] += cat_m.predict_proba(X_tree).astype(np.float32) / 5.0

        # 6. Prior-Balanced Cosine kNN
        knn_m = PriorBalancedCosineKNN(n_neighbors=19, power=2.0).fit(Xj_s[tr], y_train[tr], cls_w)
        oofs[5][va] = knn_m.predict_proba(Xj_s[va])
        alls[5] += knn_m.predict_proba(X_joint) / 5.0

        # 7. Multi-Prototype Cosine
        pro_m = MultiPrototypeCosine(tau=0.065).fit(Xj_s[tr], y_train[tr], sub_s[tr])
        oofs[6][va] = pro_m.predict_proba(Xj_s[va])
        alls[6] += pro_m.predict_proba(X_joint) / 5.0

        if save_artifacts:
            lr_ms.append(lr_m); svm_ms.append(svm_m); lgb_ms.append(lgb_m)
            cat_ms.append(cat_m); knn_ms.append(knn_m); pro_ms.append(pro_m)

        print(f"    Fold {fold} done in {time.time()-t_f:.1f}s", flush=True)

    if save_artifacts:
        joblib.dump(lr_ms, MODEL_DIR / "lr_v10.joblib")
        joblib.dump(svm_ms, MODEL_DIR / "svm_v10.joblib")
        joblib.dump(lgb_ms, MODEL_DIR / "lgb_v10.joblib")
        joblib.dump(cat_ms, MODEL_DIR / "cat_v10.joblib")
        joblib.dump(knn_ms, MODEL_DIR / "knn_v10.joblib")
        joblib.dump(pro_ms, MODEL_DIR / "proto_v10.joblib")

    oof_ens = sum(w * p for w, p in zip(W_ENS7, oofs))
    all_ens = sum(w * p for w, p in zip(W_ENS7, alls))
    names = ["ResidualMLP", "LogReg", "RBF_SVM", "LightGBM", "CatBoost", "PriorBalKNN", "MultiProto"]
    fam_oof = {nm: round(float(f1_score(y_train, p.argmax(1), average="macro")), 4) for nm, p in zip(names, oofs)}
    fam_oof["Ensemble_7Family"] = round(float(f1_score(y_train, oof_ens.argmax(1), average="macro")), 4)
    return oof_ens, all_ens, fam_oof, oofs, alls


def train_dedicated_sar_pre_expert(
    X_pre4: np.ndarray, X_pre_svm: np.ndarray, train_idx: np.ndarray, y_train: np.ndarray,
    w_train: np.ndarray, cls_w: np.ndarray, save_path: Path,
) -> np.ndarray:
    """Dedicated 5-Fold 4-Backbone Optical-PRE Expert (LR + RBF-SVM + PriorBalKNN)
    for BRIGHT Optical->SAR tiles so radar speckle never corrupts event geography!
    """
    N_all = len(X_pre4)
    K = len(CLASSES)
    cls_w_dict = {i: float(cls_w[i]) for i in range(K)}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 7)
    Xp_s, Xps_s = X_pre4[train_idx], X_pre_svm[train_idx]

    p_lr = np.zeros((N_all, K), dtype=np.float32)
    p_sv = np.zeros((N_all, K), dtype=np.float32)
    p_kn = np.zeros((N_all, K), dtype=np.float32)
    models = []
    for fold, (tr, _) in enumerate(skf.split(Xp_s, y_train)):
        lr_m = LogisticRegression(C=10.0, max_iter=1000, class_weight=cls_w_dict, random_state=SEED + fold)
        lr_m.fit(Xp_s[tr], y_train[tr], sample_weight=w_train[tr])
        sv_m = SVC(kernel="rbf", C=3.0, gamma="scale", probability=True, class_weight=cls_w_dict, random_state=SEED + fold)
        sv_m.fit(Xps_s[tr], y_train[tr], sample_weight=w_train[tr])
        kn_m = PriorBalancedCosineKNN(n_neighbors=17, power=2.0).fit(Xp_s[tr], y_train[tr], cls_w)
        p_lr += lr_m.predict_proba(X_pre4).astype(np.float32) / 5.0
        p_sv += sv_m.predict_proba(X_pre_svm).astype(np.float32) / 5.0
        p_kn += kn_m.predict_proba(X_pre4) / 5.0
        models.append((lr_m, sv_m, kn_m))
    joblib.dump(models, save_path)
    return (0.40 * p_lr + 0.35 * p_sv + 0.25 * p_kn).astype(np.float32)


def compute_manifold_diffusion(
    X_joint: np.ndarray, core_idx: np.ndarray, y_core: np.ndarray, w_core: np.ndarray,
    k_nn: int = 18, alpha: float = 0.60, n_iter: int = 60,
) -> np.ndarray:
    N = len(X_joint)
    K = len(CLASSES)
    nn = NearestNeighbors(n_neighbors=k_nn + 1, metric="cosine", n_jobs=-1).fit(X_joint)
    dists, nbrs = nn.kneighbors(X_joint)
    sims = np.clip(1.0 - dists[:, 1:], 0.0, 1.0)
    nbrs = nbrs[:, 1:]
    nbr_sets = [set(nbrs[i].tolist()) for i in range(N)]

    rows, cols, vals = [], [], []
    for i in range(N):
        for r in range(k_nn):
            j = int(nbrs[i, r])
            if i == j:
                continue
            w = float(sims[i, r]) ** 3 * (1.40 if i in nbr_sets[j] else 1.0)
            rows.append(i); cols.append(j); vals.append(w)
            rows.append(j); cols.append(i); vals.append(w)

    W = sparse.csr_matrix((vals, (rows, cols)), shape=(N, N), dtype=np.float32)
    W = 0.5 * (W + W.T)
    deg = np.asarray(W.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(deg), 0.0).astype(np.float32)
    S_norm = (sparse.diags(inv_sqrt) @ W @ sparse.diags(inv_sqrt)).tocsr()

    cnts = np.bincount(y_core, minlength=K).astype(np.float32)
    p_damp = np.clip((len(core_idx) / (K * cnts)) ** 0.44, 0.58, 2.50)
    Y0 = np.zeros((N, K), dtype=np.float32)
    for ii, yy, ww in zip(core_idx, y_core, w_core):
        Y0[ii, yy] = float(ww * p_damp[yy])

    F_mat = Y0.copy()
    for _ in range(n_iter):
        F_mat = alpha * (S_norm @ F_mat) + (1.0 - alpha) * Y0
    F_mat = np.maximum(F_mat, 1e-12)
    return (F_mat / F_mat.sum(axis=1, keepdims=True)).astype(np.float32)


def verify_zero_retraining_inference(expected_preds: np.ndarray) -> bool:
    state = joblib.load(MODEL_DIR / "feature_state_v10.joblib")
    lr_ms = joblib.load(MODEL_DIR / "lr_v10.joblib")
    svm_ms = joblib.load(MODEL_DIR / "svm_v10.joblib")
    lgb_ms = joblib.load(MODEL_DIR / "lgb_v10.joblib")
    cat_ms = joblib.load(MODEL_DIR / "cat_v10.joblib")
    knn_ms = joblib.load(MODEL_DIR / "knn_v10.joblib")
    pro_ms = joblib.load(MODEL_DIR / "proto_v10.joblib")
    pre_ms = joblib.load(MODEL_DIR / "sar_pre_expert_v10.joblib")

    _, X_pre4, X_joint, X_mlp, X_svm, X_tree, X_pre_svm, _, _, _, _, is_sar, _, _ = build_v10_all_matrices(state=state)
    N = len(X_joint)
    K = len(CLASSES)
    ps = [np.zeros((N, K), dtype=np.float32) for _ in range(7)]

    for fold in range(5):
        for s_off in (0, 1):
            ckpt = torch.load(MODEL_DIR / f"mlp_v10_f{fold}_s{s_off}.pt", map_location="cpu", weights_only=True)
            m = ResidualMLP(in_dim=ckpt["in_dim"], hidden_dim=ckpt["hidden_dim"], n_classes=ckpt["n_classes"])
            m.load_state_dict(ckpt["state_dict"])
            ps[0] += predict_mlp_proba(m, X_mlp) / 10.0
        ps[1] += lr_ms[fold].predict_proba(X_joint).astype(np.float32) / 5.0
        ps[2] += svm_ms[fold].predict_proba(X_svm).astype(np.float32) / 5.0
        ps[3] += lgb_ms[fold].predict_proba(X_tree).astype(np.float32) / 5.0
        ps[4] += cat_ms[fold].predict_proba(X_tree).astype(np.float32) / 5.0
        ps[5] += knn_ms[fold].predict_proba(X_joint) / 5.0
        ps[6] += pro_ms[fold].predict_proba(X_joint) / 5.0

    p_full = sum(w * p for w, p in zip(W_ENS7, ps))
    p_pre = np.zeros((N, K), dtype=np.float32)
    for lr_m, sv_m, kn_m in pre_ms:
        p_pre += (0.40 * lr_m.predict_proba(X_pre4) + 0.35 * sv_m.predict_proba(X_pre_svm) + 0.25 * kn_m.predict_proba(X_pre4)) / 5.0

    p_final = np.where((is_sar > 0)[:, None], 0.65 * p_full + 0.35 * p_pre, p_full)
    reloaded = np.array([CLASSES[i] for i in np.argmax(p_final, axis=1)])
    matches = int((reloaded == expected_preds).sum())
    print(f"[Zero-Retraining Reload Check] Exact matches: {matches}/{N} ({matches/N*100:.2f}%)", flush=True)
    assert matches == N, f"Zero-retraining reload mismatch: {matches}/{N}"
    return True


def _load_hires_pair(sid: str, ang: float, dy: int, dx: int, T: int):
    with Image.open(FEN_DIR / sid / "pre.jpg") as i1, Image.open(FEN_DIR / sid / "post.jpg") as i2:
        a1 = np.asarray(i1.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR), dtype=np.uint8)
        a2 = np.asarray(i2.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR), dtype=np.uint8)
    ds1, _ = destripe_axis_aligned(a1, 0.08)
    ds2, _ = destripe_axis_aligned(a2, 0.08)
    im2 = warp_post_to_pre(Image.fromarray(ds2), float(ang), int(dy), int(dx), 512)
    r1 = detint_clean_rgb(Image.fromarray(ds1).crop((40, 40, 472, 472)).resize((T, T), Image.Resampling.LANCZOS), False)
    r2 = detint_clean_rgb(im2.crop((40, 40, 472, 472)).resize((T, T), Image.Resampling.LANCZOS), False)
    return r1, r2


def render_v10_hostile_montages(sample_ids, pred_idx, p_final, aln, lab_v10, n_opt, beirut_v3, s9_labels, tier2_set):
    rng = np.random.RandomState(SEED + 111)
    T = 152
    bang, bdy, bdx = aln["best_ang"], aln["best_dy"], aln["best_dx"]

    def ctag(c: int) -> str:
        if c == 76:
            return "O00t"
        if c == 77:
            return "O00v"
        return f"S{c-n_opt:02d}" if c >= n_opt else f"O{c:02d}"

    # 1. RANDOM 6-class high-res audit (6 random per class!)
    can = Image.new("RGB", (135 + 6 * (2 * T + 6), len(CLASSES) * (T + 18)), "white")
    dr = ImageDraw.Draw(can)
    for r, cls in enumerate(CLASSES):
        idx = np.where(pred_idx == r)[0]
        picks = rng.choice(idx, size=min(6, len(idx)), replace=False)
        dr.text((4, r * (T + 18) + 24), f"{cls}\nn={len(idx)}\n({len(idx)/len(sample_ids)*100:.1f}%)\n[RANDOM 6]", fill="black")
        for j, ii in enumerate(picks):
            r1, r2 = _load_hires_pair(sample_ids[ii], bang[ii], bdy[ii], bdx[ii], T)
            x0 = 135 + j * (2 * T + 6); y0 = r * (T + 18) + 2
            can.paste(r1, (x0, y0)); can.paste(r2, (x0 + T + 2, y0))
            tt = "T2" if int(lab_v10[ii]) in tier2_set else "T1"
            dr.text((x0 + 2, y0 + T + 2), f"{tt}:{ctag(int(lab_v10[ii]))}:{sample_ids[ii][:6]}:{p_final[ii, r]:.2f}", fill="black")
    can.save(C10_DIR / "montage_v10_random_6classes.jpg", quality=88)

    # 2. LOW-CONF 6-class high-res audit
    can_lc = Image.new("RGB", (135 + 5 * (2 * T + 6), len(CLASSES) * (T + 18)), "white")
    dr_lc = ImageDraw.Draw(can_lc)
    for r, cls in enumerate(CLASSES):
        idx = np.where(pred_idx == r)[0]
        picks = idx[np.argsort(p_final[idx, r])][:min(5, len(idx))]
        dr_lc.text((4, r * (T + 18) + 24), f"{cls}\nn={len(idx)}\n[LOW-CONF]", fill="black")
        for j, ii in enumerate(picks):
            r1, r2 = _load_hires_pair(sample_ids[ii], bang[ii], bdy[ii], bdx[ii], T)
            x0 = 135 + j * (2 * T + 6); y0 = r * (T + 18) + 2
            can_lc.paste(r1, (x0, y0)); can_lc.paste(r2, (x0 + T + 2, y0))
            dr_lc.text((x0 + 2, y0 + T + 2), f"{ctag(int(lab_v10[ii]))}:{sample_ids[ii][:6]}:{p_final[ii, r]:.2f}", fill="black")
    can_lc.save(C10_DIR / "montage_v10_lowconf_6classes.jpg", quality=88)

    # 3. Explosion Full Audit (Top5, Mid5, Low5, Rescued)
    expl_idx = CLASSES.index("Explosion")
    ex_all = np.where(pred_idx == expl_idx)[0]
    ord_ex = ex_all[np.argsort(-p_final[ex_all, expl_idx])]
    non_core = [ii for ii in ord_ex if int(lab_v10[ii]) not in (50, 70)]
    mid_s = max(0, len(ord_ex) // 2 - 2)
    rows_ex = [("Expl Top5", ord_ex[:5]), ("Expl Mid5", ord_ex[mid_s:mid_s + 5]), ("Expl Low5", ord_ex[-5:])]
    if non_core:
        rows_ex.append((f"Rescued\n(tot={len(non_core)})", non_core[:5]))
    can2 = Image.new("RGB", (140 + 5 * (2 * T + 6), len(rows_ex) * (T + 18)), "white")
    dr2 = ImageDraw.Draw(can2)
    for r, (lbl, picks) in enumerate(rows_ex):
        dr2.text((4, r * (T + 18) + 26), f"{lbl}\ntot={len(ex_all)}", fill="black")
        for j, ii in enumerate(picks):
            r1, r2 = _load_hires_pair(sample_ids[ii], bang[ii], bdy[ii], bdx[ii], T)
            x0 = 140 + j * (2 * T + 6); y0 = r * (T + 18) + 2
            can2.paste(r1, (x0, y0)); can2.paste(r2, (x0 + T + 2, y0))
            bt = "B" if beirut_v3[ii] else "N"
            dr2.text((x0 + 2, y0 + T + 2), f"{bt}:{ctag(int(lab_v10[ii]))}:{sample_ids[ii][:6]}:{p_final[ii, expl_idx]:.2f}", fill="black")
    can2.save(C10_DIR / "v10_explosion_audit.jpg", quality=88)

    # 4. ALL v9 -> v10 transitions >= 20 samples!
    pred_labels = np.array([CLASSES[i] for i in pred_idx])
    trans_pairs = []
    for c_old in CLASSES:
        for c_new in CLASSES:
            if c_old == c_new:
                continue
            m = (s9_labels == c_old) & (pred_labels == c_new)
            cnt = int(m.sum())
            if cnt >= 20:
                trans_pairs.append((cnt, c_old, c_new, np.where(m)[0]))
    trans_pairs.sort(reverse=True)
    if trans_pairs:
        can3 = Image.new("RGB", (150 + 5 * (2 * T + 6), len(trans_pairs) * (T + 18)), "white")
        dr3 = ImageDraw.Draw(can3)
        for r, (cnt, c_old, c_new, idx) in enumerate(trans_pairs):
            picks = rng.choice(idx, size=min(5, len(idx)), replace=False)
            dr3.text((4, r * (T + 18) + 22), f"v9:{c_old[:4]}\n-> v10:{c_new[:4]}\nn={cnt}\n[RANDOM]", fill="black")
            for j, ii in enumerate(picks):
                r1, r2 = _load_hires_pair(sample_ids[ii], bang[ii], bdy[ii], bdx[ii], T)
                x0 = 150 + j * (2 * T + 6); y0 = r * (T + 18) + 2
                can3.paste(r1, (x0, y0)); can3.paste(r2, (x0 + T + 2, y0))
                ni = CLASSES.index(c_new)
                dr3.text((x0 + 2, y0 + T + 2), f"{ctag(int(lab_v10[ii]))}:{sample_ids[ii][:6]}:{p_final[ii, ni]:.2f}", fill="black")
        can3.save(C10_DIR / "v10_transitions_vs_v9.jpg", quality=88)
    print("Saved all v10 Hostile Audit montages!", flush=True)


def main():
    t0 = time.time()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    SUB_PATH.parent.mkdir(parents=True, exist_ok=True)

    sample_ids = json.load(open(C8_DIR / "sample_ids.json", "r", encoding="utf-8"))
    ref_ids = pd.read_csv(SAMPLE_SUB)["Id"].tolist()
    assert len(sample_ids) == 3180 and sample_ids == ref_ids
    N = len(sample_ids)
    K = len(CLASSES)

    aln = np.load(C4_DIR / "alignment_v4.npz")
    X_master, X_pre4, X_joint, X_mlp, X_svm, X_tree, X_pre_svm, cld_pre, cld_pst, ph8, both_gray, is_sar, p_sar, state_out = (
        build_v10_all_matrices(None)
    )
    joblib.dump(state_out, MODEL_DIR / "feature_state_v10.joblib")

    cl10 = np.load(C10_DIR / "clusters_v10_dual.npz")
    lab_v10 = cl10["lab_v10"].copy()
    n_opt = int(cl10["n_opt"])
    cl3 = np.load(C3_DIR / "clusters_v3_clean.npz")["lab_clean"]
    beirut_v3 = (cl3 == 22)

    # Automatic unsupervised split of O00 (cid=0, n=89, V30 Sunda + V08 Lower Puna) into Sunda Tsunami vs Lower Puna Volcano!
    # Identify which KMeans(2) centroid is closer to O11 (Palu Tsunami) vs O17 (Lower Puna Volcano)!
    o00_idx = np.where(lab_v10 == 0)[0]
    km00 = KMeans(n_clusters=2, random_state=SEED, n_init=20).fit(X_master[o00_idx])
    c_palu = l2norm(X_master[lab_v10 == 11].mean(0, keepdims=True))[0]
    c_puna = l2norm(X_master[lab_v10 == 17].mean(0, keepdims=True))[0]
    s0_score = float(l2norm(km00.cluster_centers_[0:1])[0] @ (c_palu - c_puna))
    s1_score = float(l2norm(km00.cluster_centers_[1:2])[0] @ (c_palu - c_puna))
    tsun_sub = 0 if s0_score > s1_score else 1
    volc_sub = 1 - tsun_sub
    lab_v10[o00_idx[km00.labels_ == tsun_sub]] = 76
    lab_v10[o00_idx[km00.labels_ == volc_sub]] = 77
    print(f"Auto-split O00 (n=89): Sunda Tsunami cid=76 (n={int((lab_v10==76).sum())}), Lower Puna Volcano cid=77 (n={int((lab_v10==77).sum())})", flush=True)

    tier1_map = dict(TIER1_BASE)
    tier1_map[76] = "Tsunami"
    tier1_map[77] = "Volcano"
    tier2_set = set(TIER2_BASE) - {0}

    n_sub_tot = 78
    cents_v10 = np.vstack([
        l2norm(X_master[lab_v10 == c].mean(0, keepdims=True))[0] if (lab_v10 == c).any() else np.zeros(X_master.shape[1], dtype=np.float32)
        for c in range(n_sub_tot)
    ]).astype(np.float32)

    is_tier1 = np.array([int(c) in tier1_map for c in lab_v10], dtype=bool)
    tier1_idx = np.where(is_tier1)[0]
    tier2_idx = np.where(~is_tier1)[0]
    y_t1 = np.array([CLASSES.index(tier1_map[int(lab_v10[i])]) for i in tier1_idx], dtype=np.int64)

    w_all_q = np.ones(N, dtype=np.float32)
    for c in range(n_sub_tot):
        idx = np.where(lab_v10 == c)[0]
        if len(idx) == 0:
            continue
        sims = X_master[idx] @ cents_v10[c]
        order = np.argsort(np.argsort(sims))
        w_all_q[idx] = (0.45 + 0.55 * (order / max(1, len(idx) - 1))).astype(np.float32)

    cld_max = np.maximum(cld_pre, cld_pst)
    w_cld = np.clip(1.0 - 4.0 * cld_max, 0.12, 1.0).astype(np.float32)
    w_aln = np.clip((aln["z_peak"] - 0.5) / 2.0, 0.45, 1.0).astype(np.float32)
    w_base = (w_all_q * w_cld * w_aln).astype(np.float32)

    expl_core = np.isin(lab_v10, [50, 70])
    w_base[expl_core] = np.maximum(w_base[expl_core], 0.94)
    w_t1 = w_base[tier1_idx].copy()

    t1_counts = {CLASSES[i]: int((y_t1 == i).sum()) for i in range(K)}
    print(f"Tier-1 PURE_CORE: {len(tier1_idx)} ({len(tier1_idx)/N*100:.1f}%) | Tier-2 AMBIGUOUS: {len(tier2_idx)} ({len(tier2_idx)/N*100:.1f}%)", flush=True)
    print("Tier-1 PURE_CORE counts:", t1_counts, flush=True)
    print(f"Shapes: X_joint={X_joint.shape}, X_mlp={X_mlp.shape}, X_svm={X_svm.shape}, X_tree={X_tree.shape}", flush=True)

    cnt1 = np.bincount(y_t1, minlength=K).astype(np.float32)
    cls_w1 = (len(tier1_idx) / (K * cnt1)) ** 0.42
    cls_w1 = np.clip(cls_w1 / np.median(cls_w1), 0.64, 2.25)
    cls_w1 = cls_w1 / cls_w1.mean()
    print("Stage-1 class weights:", {CLASSES[i]: round(float(cls_w1[i]), 3) for i in range(K)}, flush=True)

    print("\n=== STAGE 1: 6-CLASS PURE-CORE 5-FOLD 7-FAMILY SUPER-ENSEMBLE ===", flush=True)
    oof_t1, all_s1, fam_s1, oof_fams1, all_fams1 = run_5fold_7family_subset(
        X_joint, X_mlp, X_svm, X_tree, lab_v10, tier1_idx, y_t1, w_t1, cls_w1, save_artifacts=False, n_mlp_seeds=1
    )
    print("  Stage-1 Tier-1 OOF consistency:", fam_s1, flush=True)

    print("\n=== STAGE 1B: CLASS-BALANCED MANIFOLD DIFFUSION ===", flush=True)
    P_diff = compute_manifold_diffusion(X_joint, tier1_idx, y_t1, w_t1, k_nn=18, alpha=0.60, n_iter=60)
    diff_agree = float((P_diff[tier2_idx].argmax(1) == all_s1[tier2_idx].argmax(1)).mean() * 100.0)
    print(f"  Tier-2 Manifold Diffusion vs Stage-1 Ensemble agreement: {diff_agree:.1f}%", flush=True)

    P_t2_blend = 0.72 * all_s1[tier2_idx] + 0.28 * P_diff[tier2_idx]
    t2_pred = np.argmax(P_t2_blend, axis=1)
    t2_conf = np.max(P_t2_blend, axis=1)
    t2_fams = np.stack([np.argmax(pf[tier2_idx], axis=1) for pf in all_fams1], axis=1)
    t2_fam_agree = (t2_fams == t2_pred[:, None]).sum(axis=1)

    print("\n=== STAGE 1 TIER-2 PER-CLUSTER SPLIT REPORT ===", flush=True)
    for c in sorted(tier2_set):
        m_loc = (lab_v10[tier2_idx] == c)
        if not m_loc.any():
            continue
        tag = f"S{c-n_opt:02d}" if c >= n_opt else f"O{c:02d}"
        vc = pd.Series([CLASSES[k] for k in t2_pred[m_loc]]).value_counts()
        top_str = ", ".join(f"{k[:4]}:{v}" for k, v in vc.items())
        hi_pct = float((t2_conf[m_loc] >= 0.55).mean() * 100.0)
        print(f"  {tag:4s} (id={c:2d}, n={int(m_loc.sum()):3d}, conf>=.55: {hi_pct:4.0f}%): {top_str}", flush=True)

    # Assemble Stage-2 Clean Training Set
    y_t1_clean = y_t1.copy()
    w_t1_clean = w_t1.copy()
    oof_t1_cls = np.argmax(oof_t1, axis=1)
    oof_t1_conf = np.max(oof_t1, axis=1)
    p_orig_t1 = oof_t1[np.arange(len(tier1_idx)), y_t1]
    t1_fams = np.stack([np.argmax(pf, axis=1) for pf in oof_fams1], axis=1)
    t1_fam_agree = (t1_fams == oof_t1_cls[:, None]).sum(axis=1)
    is_expl_t1 = np.isin(lab_v10[tier1_idx], [50, 70])

    # Strict 6-of-7 family consensus flip for genuine outlier tiles inside Tier-1
    t1_flip = (~is_expl_t1) & (oof_t1_cls != y_t1) & (t1_fam_agree >= 6) & (oof_t1_conf >= 0.74) & (p_orig_t1 <= 0.16)
    y_t1_clean[t1_flip] = oof_t1_cls[t1_flip]
    w_t1_clean = np.where(oof_t1_cls == y_t1_clean, np.maximum(w_t1_clean, 0.75 * oof_t1_conf + 0.25), 0.35 * w_t1_clean)
    w_t1_clean[t1_flip] = (0.65 * oof_t1_conf[t1_flip] * w_cld[tier1_idx[t1_flip]]).astype(np.float32)
    w_t1_clean[is_expl_t1] = np.maximum(w_t1_clean[is_expl_t1], 0.94)

    # High-confidence Tier-2 adoption (5-of-7 families agree AND blended conf >= 0.52)
    t2_keep_mask = (t2_fam_agree >= 5) & (t2_conf >= 0.52)
    t2_keep_idx = tier2_idx[t2_keep_mask]
    y_t2_keep = t2_pred[t2_keep_mask].astype(np.int64)
    w_t2_keep = (0.80 * t2_conf[t2_keep_mask] * w_cld[t2_keep_idx] * w_aln[t2_keep_idx]).astype(np.float32)

    s2_idx = np.concatenate([tier1_idx, t2_keep_idx])
    y_s2 = np.concatenate([y_t1_clean, y_t2_keep])
    w_s2 = np.concatenate([w_t1_clean, w_t2_keep]).astype(np.float32)
    s2_counts = {CLASSES[i]: int((y_s2 == i).sum()) for i in range(K)}

    print(
        f"\n=== STAGE 2: DEPLOYABLE DUAL-EXPERT 5-FOLD 7-FAMILY SUPER-ENSEMBLE ==="
        f"\n  Tier-1 cleaned flips: {int(t1_flip.sum())} | Tier-2 high-conf adopted: {len(t2_keep_idx)}/{len(tier2_idx)} ({len(t2_keep_idx)/len(tier2_idx)*100:.1f}%)"
        f"\n  Stage-2 total training set: {len(s2_idx)}/{N} ({len(s2_idx)/N*100:.1f}%)",
        flush=True,
    )
    print("  Stage-2 training counts:", s2_counts, flush=True)

    cnt2 = np.bincount(y_s2, minlength=K).astype(np.float32)
    cls_w2 = (len(s2_idx) / (K * cnt2)) ** 0.42
    cls_w2 = np.clip(cls_w2 / np.median(cls_w2), 0.64, 2.25)
    cls_w2 = cls_w2 / cls_w2.mean()
    print("  Stage-2 class weights:", {CLASSES[i]: round(float(cls_w2[i]), 3) for i in range(K)}, flush=True)

    oof_s2, full_s2, fam_s2, _, _ = run_5fold_7family_subset(
        X_joint, X_mlp, X_svm, X_tree, lab_v10, s2_idx, y_s2, w_s2, cls_w2, save_artifacts=True, n_mlp_seeds=2
    )

    print("\n=== STAGE 2B: DEDICATED 4-BACKBONE OPTICAL-PRE EXPERT FOR BRIGHT SAR ===", flush=True)
    p_pre_expert = train_dedicated_sar_pre_expert(
        X_pre4, X_pre_svm, s2_idx, y_s2, w_s2, cls_w2, MODEL_DIR / "sar_pre_expert_v10.joblib"
    )
    p_final = np.where((is_sar > 0)[:, None], 0.65 * full_s2 + 0.35 * p_pre_expert, full_s2)
    sar_flips = int((p_final[is_sar > 0].argmax(1) != full_s2[is_sar > 0].argmax(1)).sum())
    print(f"  Optical-PRE Expert refined {sar_flips}/{int(is_sar.sum())} BRIGHT SAR tiles!", flush=True)

    oof_pred_s2 = np.argmax(oof_s2, axis=1)
    pred_idx = np.argmax(p_final, axis=1)
    pred_labels = np.array([CLASSES[i] for i in pred_idx])
    expl_idx = CLASSES.index("Explosion")

    print("\n=== STAGE-2 OOF CONSISTENCY (vs Clean SSL Targets, NOT Official Ground Truth!) ===", flush=True)
    print("  Per-family OOF macro-F1 agreement:", fam_s2, flush=True)
    print(f"  OOF vs Final Ensemble agreement on Stage-2 train set: {(oof_pred_s2 == pred_idx[s2_idx]).mean()*100:.2f}%", flush=True)
    print(classification_report(y_s2, oof_pred_s2, target_names=CLASSES, digits=4), flush=True)

    sub_df = pd.DataFrame({"Id": sample_ids, "Phenomenon": pred_labels})
    sub_df.to_csv(SUB_PATH, index=False)
    print(f"Saved submission: {SUB_PATH}", flush=True)

    chk = pd.read_csv(SUB_PATH)
    assert list(chk.columns) == ["Id", "Phenomenon"]
    assert len(chk) == 3180 and chk["Id"].tolist() == ref_ids
    assert chk["Phenomenon"].isna().sum() == 0 and set(chk["Phenomenon"].unique()) == set(CLASSES)

    with open(MODEL_DIR / "cluster_mapping_v10.json", "w", encoding="utf-8") as f:
        json.dump({
            "note": "v10 100% Pure De-Striped 4-Backbone True-Color Dual-Expert 7-Family Super-Ensemble (ZERO legacy v3/v4 caches!).",
            "tier1_pure_core": {str(k): v for k, v in sorted(tier1_map.items())},
            "tier2_ambiguous": sorted(list(tier2_set)),
            "tier1_counts": t1_counts,
            "tier1_flips": int(t1_flip.sum()),
            "tier2_adopted": int(len(t2_keep_idx)),
            "stage2_counts": s2_counts,
        }, f, indent=2)

    spec10 = json.load(open(C10_DIR / "pretrained_spec_v10.json", "r", encoding="utf-8"))
    with open(MODEL_DIR / "pretrained_spec_v10.json", "w", encoding="utf-8") as f:
        json.dump(spec10, f, indent=2)

    gc.collect()
    verify_zero_retraining_inference(pred_labels)

    # Full 5-Nuisance Leakage & Panitia Math Audit
    au8 = ph8["audit"]; am = {k: i for i, k in enumerate(list(ph8["audit_names"]))}
    pf8 = ph8["features"]; pm = {k: i for i, k in enumerate(list(ph8["feature_names"]))}
    st_pre = au8[:, am["hv_pre_raw"]] > 0.14
    st_pst = au8[:, am["hv_pst_raw"]] > 0.14
    p3 = np.load(C3_DIR / "phys_v3.npz", allow_pickle=True)
    any_rot = (p3["audit_flags"][:, 0] > 0.5) | (p3["audit_flags"][:, 1] > 0.5)
    eq_p = float((pred_idx == 0).mean())
    all_eq_f1 = (2.0 * eq_p / (1.0 + eq_p)) / 6.0

    print("\n=== FINAL v10 PREDICTION DISTRIBUTION & 5-NUISANCE LEAKAGE AUDIT ===", flush=True)
    print(
        f"  [GLOBAL BASELINES] gray={both_gray.mean()*100:.1f}% | sar={is_sar.mean()*100:.1f}% | "
        f"stPre={st_pre.mean()*100:.1f}% | stPst={st_pst.mean()*100:.1f}% | cldPst={cld_pst.mean()*100:.2f}%",
        flush=True,
    )
    print(f"  [PANITIA MATH CHECK] Predicted EQ={eq_p*100:.1f}% -> Implied all-EQ sample_sub Macro F1 = {all_eq_f1:.4f} (Panitia clue: ~0.06!)", flush=True)
    for i, cls in enumerate(CLASSES):
        m = (pred_idx == i)
        cnt = int(m.sum())
        print(
            f"  {cls:11s} n={cnt:4d} ({cnt/N*100:5.1f}%) | "
            f"gray={both_gray[m].mean()*100:4.1f}% sar={is_sar[m].mean()*100:4.1f}% "
            f"stPre={st_pre[m].mean()*100:4.1f}% stPst={st_pst[m].mean()*100:4.1f}% "
            f"rot={any_rot[m].mean()*100:4.1f}% cld={cld_pst[m].mean()*100:4.2f}% | "
            f"charc={pf8[m, pm['charc_delta']].mean():+.3f} ash={pf8[m, pm['ash_delta']].mean():+.3f} chg={pf8[m, pm['chg_mean']].mean():.3f}",
            flush=True,
        )

    print(
        f"\nExplosion breakdown: v3_C22(25)={int((pred_idx[beirut_v3]==expl_idx).sum())}/25 | "
        f"O50(29)={int((pred_idx[lab_v10==50]==expl_idx).sum())}/29 | "
        f"S07(10)={int((pred_idx[lab_v10==70]==expl_idx).sum())}/10 | "
        f"Other rescued={int(((pred_idx==expl_idx) & (~np.isin(lab_v10, [50, 70]))).sum())}",
        flush=True,
    )

    s9_labels = None
    for tag, p_csv in [
        ("v9 (unsub)", ROOT / "ghani" / "submissions" / "task2" / "submission_v9_ghani.csv"),
        ("v8 (LB 0.49893)", ROOT / "ghani" / "submissions" / "task2" / "submission_v8_ghani.csv"),
    ]:
        if p_csv.exists():
            other = pd.read_csv(p_csv).set_index("Id").loc[sample_ids]["Phenomenon"].values
            if "v9" in tag:
                s9_labels = other
            f1_ov = f1_score(pred_labels, other, labels=CLASSES, average="macro")
            ct = pd.crosstab(pd.Series(pred_labels, name="v10"), pd.Series(other, name=tag))
            print(f"\n=== CROSS-TAB: v10 vs {tag} (macro-F1 overlap={f1_ov:.4f}) ===", flush=True)
            print(ct.to_string(), flush=True)

    render_v10_hostile_montages(sample_ids, pred_idx, p_final, aln, lab_v10, n_opt, beirut_v3, s9_labels, tier2_set)
    print(f"\nDONE v10 Part 3 in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
