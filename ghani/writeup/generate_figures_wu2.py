"""Generate 4 publication-grade 300-DPI figures for Datavidia 11.0 Write Up 2 (Task-3 & Task-4)."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "ghani" / "writeup" / "figures_wu2"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.8,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0f172a",
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
})

NAVY = "#1e3a5f"
BLUE = "#2563eb"
TEAL = "#0d9488"
AMBER = "#d97706"
RED = "#dc2626"
SLATE = "#64748b"


def make_fig1_task3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.25), gridspec_kw={"width_ratios": [1.14, 0.96]})

    # Panel (a): Progression Task-3 (CV Komposit vs Public LB)
    vers = ["v1*\nDec-Only", "v2*\nEnc-Dec", "v3\nPureEnc", "v4_base\nSlotV4", "v5_ep18\nChain", "Ens v4+v5\n(FINAL)", "Ens\nv4+SWA"]
    cv = [0.59617, 0.63255, 0.44766, 0.62234, 0.61872, 0.63872, 0.64468]
    lb_x = [0, 1, 3, 5, 6]
    lb_y = [0.64255, 0.67659, 0.66241, 0.68368, 0.68297]

    x = np.arange(len(vers))
    ax1.axvspan(-0.45, 1.45, color="#f1f5f9", alpha=0.95, zorder=0)
    ax1.axvline(1.45, color=SLATE, linestyle=":", linewidth=1.0, zorder=1)
    ax1.text(0.5, 0.415, "Diarsipkan (Aturan Hari-2:\nWajib Pure Encoder)", ha="center", va="bottom",
             fontsize=6.9, color=SLATE, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cbd5e1", alpha=0.9))

    ax1.plot(x, cv, marker="o", color=BLUE, linewidth=2.0, markersize=5.2, label="CV Komposit (Acc@2)")
    ax1.plot(lb_x, lb_y, marker="s", color=AMBER, linewidth=2.0, markersize=5.8, linestyle="-", label="Kaggle Public LB (Acc@2)")
    ax1.scatter([5], [0.68368], color=TEAL, s=75, zorder=6, marker="*")

    for xi, yi in zip(x, cv):
        if xi == 1:
            off, va = -0.018, "top"
        elif xi == 2:
            off, va = -0.015, "top"
        elif xi in (5, 6):
            off, va = -0.014, "top"
        else:
            off, va = -0.014, "top"
        ax1.text(xi, yi + off, f"{yi:.4f}", ha="center", va=va, fontsize=6.7, color=NAVY, fontweight="bold")

    for xi, yi in zip(lb_x, lb_y):
        if xi == 5:
            ax1.text(xi - 0.08, yi + 0.009, f"{yi:.5f}", ha="center", va="bottom", fontsize=7.1, color=TEAL, fontweight="bold")
        elif xi == 6:
            ax1.text(xi + 0.05, yi + 0.008, f"{yi:.5f}", ha="center", va="bottom", fontsize=6.7, color="#92400e", fontweight="bold")
        else:
            ax1.text(xi, yi + 0.008, f"{yi:.5f}", ha="center", va="bottom", fontsize=6.7, color="#92400e", fontweight="bold")

    ax1.annotate("FINAL LB 0.68368\n(> v2 Enc-Dec!)", xy=(5, 0.68368), xytext=(3.65, 0.703),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.95),
                 fontsize=6.9, color=TEAL, fontweight="bold", ha="center", va="center")

    ax1.set_xticks(x)
    ax1.set_xticklabels(vers, fontsize=7.0)
    ax1.set_ylim(0.39, 0.74)
    ax1.set_ylabel("Accuracy@2")
    ax1.set_title("(a) Progresi Task-3: CV Komposit vs Public LB")
    ax1.grid(True, axis="y")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Acc@1 vs Acc@2 per Query Length & Regime (Ensemble FINAL)
    groups = ["T: 1 kata\n(n=885)", "T: 2-4 kata\n(n=1785)", "T: 5-7 kata\n(n=1580)", "T Total\n(n=4250)", "TR Total\n(n=450)"]
    acc1 = [0.6531, 0.4835, 0.5051, 0.5268, 0.5689]
    acc2 = [0.7740, 0.5821, 0.6133, 0.6336, 0.6867]
    gx = np.arange(len(groups))
    w = 0.36
    b1 = ax2.bar(gx - w / 2, acc1, width=w, color=BLUE, alpha=0.9, label="Acc@1 (Top-1)")
    b2 = ax2.bar(gx + w / 2, acc2, width=w, color=TEAL, alpha=0.92, label="Acc@2 (Metrik Resmi)")

    for bar, v in zip(b1, acc1):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8, color=NAVY, fontweight="bold")
    for bar, v in zip(b2, acc2):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8, color=TEAL, fontweight="bold")

    ax2.set_xticks(gx)
    ax2.set_xticklabels(groups, fontsize=7.1)
    ax2.set_ylim(0.0, 0.91)
    ax2.set_ylabel("Akurasi Validasi (Ensemble FINAL)")
    ax2.set_title("(b) Acc@1 vs Acc@2 per Panjang Query & Rezim")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.05)
    plt.savefig(FIG_DIR / "fig1_task3_prog_regime.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig2_task3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.25), gridspec_kw={"width_ratios": [1.18, 0.92]})

    # Panel (a): Complementarity per cipher family (Regime T, Acc@2)
    fams = [
        "syl_dup (n=265)",
        "suffix_Vn (n=405)",
        "suffix_Ca (n=435)",
        "exact_same_len (n=885)",
        "other (n=1830)",
        "exact_rev (n=95)",
        "has_deletion (n=335)",
    ]
    v4_f = [0.6717, 0.6691, 0.6368, 0.6373, 0.5907, 0.5789, 0.5731]
    v5_f = [0.6264, 0.6494, 0.6920, 0.6305, 0.5880, 0.5895, 0.5761]
    en_f = [0.7057, 0.6815, 0.6736, 0.6475, 0.6055, 0.6000, 0.5940]

    y = np.arange(len(fams))
    h = 0.25
    ax1.barh(y - h, v4_f, height=h, color=BLUE, alpha=0.88, label="v4_base (SlotHeadV4)")
    ax1.barh(y, v5_f, height=h, color=AMBER, alpha=0.90, label="v5_ep18 (Chain-of-Slots)")
    ax1.barh(y + h, en_f, height=h, color=TEAL, alpha=0.94, label="Ens 50/50 (FINAL)")

    for yi, (a, b, c) in enumerate(zip(v4_f, v5_f, en_f)):
        ax1.text(max(a, b, c) + 0.004, yi + 0.04, f"Ens {c:.3f}", va="center", fontsize=6.7, color=TEAL, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(fams, fontsize=7.3)
    ax1.invert_yaxis()
    ax1.set_xlim(0.50, 0.775)
    ax1.set_xlabel("Accuracy@2 pada Rezim T (n = 4.250)")
    ax1.set_title("(a) Komplementaritas per Famili Sandi (Rezim T)")
    ax1.grid(True, axis="x")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=6.9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Gain Ensemble & Rezim TR vs T (Acc@2)
    models = ["v3\nPureEnc", "v4_base", "v5_ep18", "Ens\nFINAL", "Ens\nSWA"]
    t_s = [0.4457, 0.6160, 0.6148, 0.6336, 0.6398]
    tr_s = [0.4667, 0.6822, 0.6556, 0.6867, 0.6911]
    comp_s = [0.4477, 0.6223, 0.6187, 0.6387, 0.6447]

    mx = np.arange(len(models))
    w = 0.25
    b_t = ax2.bar(mx - w, t_s, width=w, color=NAVY, alpha=0.9, label="T (90,43%)")
    b_tr = ax2.bar(mx, tr_s, width=w, color=AMBER, alpha=0.9, label="TR (9,57%)")
    b_c = ax2.bar(mx + w, comp_s, width=w, color=TEAL, alpha=0.95, label="Komposit")

    for bar, v in zip(b_c, comp_s):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom",
                 fontsize=6.6, color=TEAL, fontweight="bold")
    for bar, v in zip(b_tr, tr_s):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom",
                 fontsize=6.4, color="#92400e", fontweight="bold")

    ax2.set_xticks(mx)
    ax2.set_xticklabels(models, fontsize=7.2)
    ax2.set_ylim(0.38, 0.76)
    ax2.set_ylabel("Accuracy@2")
    ax2.set_title("(b) Perbandingan Rezim T, TR & Komposit Pure Encoder")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=6.9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.05)
    plt.savefig(FIG_DIR / "fig2_task3_family_comp.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig3_task4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.25), gridspec_kw={"width_ratios": [1.05, 1.02]})

    # Panel (a): Task-4 Progression (OOF B0/B5 vs Public LB)
    vers = ["v1\n(2f COCO)", "v1.1\n(Fast Eng)", "v2_ade\n(FINAL)", "v2_ens+\n(10m)*"]
    b0 = [0.4407, 0.4515, 0.4301, 0.4778]
    b5 = [np.nan, 0.2623, 0.2788, 0.3092]
    lb = [0.25745, 0.26872, 0.29465, np.nan]

    x = np.arange(len(vers))
    w = 0.24
    ax1.bar(x - w, b0, width=w, color=BLUE, alpha=0.88, label="OOF Clean / B0")
    ax1.bar(x, [0 if np.isnan(v) else v for v in b5], width=w, color=AMBER, alpha=0.90, label="OOF B5_stacked")
    ax1.bar(x + w, [0 if np.isnan(v) else v for v in lb], width=w, color=TEAL, alpha=0.95, label="Kaggle Public LB")

    for xi, v in enumerate(b0):
        ax1.text(xi - w, v + 0.009, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8, color=NAVY, fontweight="bold")
    for xi, v in enumerate(b5):
        if not np.isnan(v):
            ax1.text(xi, v - 0.042, f"{v:.3f}", ha="center", va="top", fontsize=6.5, color="white", fontweight="bold")
        else:
            ax1.text(xi, 0.02, "N/A", ha="center", va="bottom", fontsize=6.5, color=SLATE)
    for xi, v in enumerate(lb):
        if not np.isnan(v):
            ax1.text(xi + w + 0.02, v + 0.010, f"{v:.5f}", ha="center", va="bottom", fontsize=6.5, color=TEAL, fontweight="bold")
        else:
            ax1.text(xi + w, 0.025, "Pasca-\nKuota\n(0/3)", ha="center", va="bottom", fontsize=6.2, color=RED, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(vers, fontsize=7.3)
    ax1.set_ylim(0.0, 0.59)
    ax1.set_ylabel("Panoptic Quality (PQ)")
    ax1.set_title("(a) Progresi Task-4: OOF B0/B5 vs Public LB")
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=6.3, columnspacing=0.8, handletextpad=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Quantified Train vs Test Domain Shift
    metrics = [
        "Saturasi > 100",
        "Saturasi > 120",
        "Gelap (Bright < 85)",
        "Noise (LapVar > 2500)",
        "Blur (LapVar < 250)",
        "1024x1024 Mosaic/Sq",
    ]
    tr_pct = [30 / 302 * 100, 13 / 302 * 100, 43 / 302 * 100, 12 / 302 * 100, 15 / 302 * 100, 1 / 302 * 100]
    te_pct = [269 / 401 * 100, 184 / 401 * 100, 157 / 401 * 100, 122 / 401 * 100, 94 / 401 * 100, 80 / 401 * 100]

    y = np.arange(len(metrics))
    h = 0.35
    ax2.barh(y - h / 2, tr_pct, height=h, color=BLUE, alpha=0.88, label="Train (n=302)")
    ax2.barh(y + h / 2, te_pct, height=h, color=RED, alpha=0.85, label="Test (n=401)")

    for yi, (a, b) in enumerate(zip(tr_pct, te_pct)):
        ax2.text(b + 1.2, yi + h / 2, f"{b:.1f}%", va="center", fontsize=6.9, color=RED, fontweight="bold")
        ax2.text(a + 1.2, yi - h / 2, f"{a:.1f}%", va="center", fontsize=6.7, color=NAVY)

    ax2.set_yticks(y)
    ax2.set_yticklabels(metrics, fontsize=7.3)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 82)
    ax2.set_xlabel("Proporsi Citra Terdampak (%)")
    ax2.set_title("(b) Kuantifikasi Domain Shift Train vs Test")
    ax2.grid(True, axis="x")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.05)
    plt.savefig(FIG_DIR / "fig3_task4_prog_domain.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig4_task4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.25), gridspec_kw={"width_ratios": [1.08, 0.96]})

    # Panel (a): 6-Bucket PQ_testproxy Ablation (v1 -> v1.1, n=732)
    buckets = ["B0\nClean", "B1\nNoise", "B2\nBlur", "B3\nDarkCol", "B4\nMosaic", "B5\nStacked"]
    base_v1 = [0.4504, 0.3344, 0.4093, 0.4353, 0.4215, 0.2460]
    abl_b = [0.4504, 0.3462, 0.4096, 0.4471, 0.4411, 0.2550]
    abl_c = [0.4479, 0.3386, 0.4109, 0.4369, 0.4724, 0.2646]
    abl_d = [0.4515, 0.3478, 0.4091, 0.4462, 0.4687, 0.2623]

    bx = np.arange(len(buckets))
    ax1.plot(bx, base_v1, marker="o", color=SLATE, linewidth=1.8, linestyle="--", label="Baseline_v1 (0.3851)")
    ax1.plot(bx, abl_b, marker="^", color=BLUE, linewidth=1.8, label="Abl_B Adaptive (0.3946)")
    ax1.plot(bx, abl_c, marker="s", color=AMBER, linewidth=1.8, label="Abl_C Quadrant (0.4000)")
    ax1.plot(bx, abl_d, marker="D", color=TEAL, linewidth=2.2, label="Abl_D Both/v1.1 (0.4020)")

    ax1.annotate("+0.047 pada B4\n(Quadrant Coverage)", xy=(4, 0.4687), xytext=(2.6, 0.483),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.95), fontsize=6.8, color=TEAL, fontweight="bold", ha="center")
    ax1.annotate("+0.016 pada B5", xy=(5, 0.2623), xytext=(4.1, 0.233),
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9), fontsize=6.8, color=NAVY, fontweight="bold", ha="center")

    ax1.set_xticks(bx)
    ax1.set_xticklabels(buckets, fontsize=7.2)
    ax1.set_ylim(0.21, 0.515)
    ax1.set_ylabel("PQ_testproxy (n = 732 item)")
    ax1.set_title("(a) Ablasi 6-Bucket: Restorasi Adaptif & Quadrant Mosaic")
    ax1.grid(True, axis="y")
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=6.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Per-class PQ on v2 models (2-bucket OOF, n=604)
    cls = ["1: Alfa\n(Stuff)", "2: Beta\n(Thing)", "3: Gama\n(Thing)", "4: Delta\n(Thing)"]
    ade = [0.5686, 0.2335, 0.3058, 0.2867]
    coco = [0.5475, 0.2537, 0.3017, 0.2890]
    ens = [0.6114, 0.2692, 0.3342, 0.3251]

    cx = np.arange(len(cls))
    w = 0.25
    b_ade = ax2.bar(cx - w, ade, width=w, color=BLUE, alpha=0.90, label="v2_ade 5-fold (FINAL, 0.3486)")
    b_coc = ax2.bar(cx, coco, width=w, color=AMBER, alpha=0.90, label="v2_coco 5-fold (0.3480)")
    b_ens = ax2.bar(cx + w, ens, width=w, color=TEAL, alpha=0.94, label="v2_ens+ 10-model* (0.3850)")

    for bar, v in zip(b_ade, ade):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.010, f"{v:.3f}", ha="center", va="bottom", rotation=90, fontsize=6.5, color=NAVY, fontweight="bold")
    for bar, v in zip(b_coc, coco):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.010, f"{v:.3f}", ha="center", va="bottom", rotation=90, fontsize=6.5, color="#92400e", fontweight="bold")
    for bar, v in zip(b_ens, ens):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.010, f"{v:.3f}", ha="center", va="bottom", rotation=90, fontsize=6.5, color=TEAL, fontweight="bold")

    ax2.set_xticks(cx)
    ax2.set_xticklabels(cls, fontsize=7.3)
    ax2.set_ylim(0.0, 0.74)
    ax2.set_ylabel("Per-Class PQ (2-Bucket OOF)")
    ax2.set_title("(b) PQ per Kelas: Komplementaritas ADE vs COCO (*Pasca-Kuota)")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=6.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.05)
    plt.savefig(FIG_DIR / "fig4_task4_ablation_classes.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_task3()
    make_fig2_task3()
    make_fig3_task4()
    make_fig4_task4()
    print("Generated all 4 figures cleanly in", FIG_DIR)
