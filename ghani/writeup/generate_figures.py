"""Generate 4 publication-grade 300-DPI figures for Datavidia 11.0 Write Up 1 (Task-1 & Task-2)."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "ghani" / "writeup" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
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


def make_fig1_task1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.35), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Left: Task-1 progression CV vs Public LB
    vers = ["v1\nBaseline", "v2\nTE Dasar", "v5\nGLMM", "v6\nEns-6", "v7*\nDiag.", "v8\nFinal"]
    cv = [0.4941, 0.5751, 0.6191, 0.6256, 0.6295, 0.6291]
    lb_x = [0, 1, 3, 4, 5]
    lb_y = [0.47761, 0.56426, 0.60163, 0.48847, 0.60757]

    x = np.arange(len(vers))
    ax1.plot(x, cv, marker="o", color=BLUE, linewidth=2.0, markersize=5.5, label="CV Macro F1 (Tuned)")
    ax1.plot(lb_x, lb_y, marker="s", color=AMBER, linewidth=2.0, markersize=6.0, linestyle="-", label="Kaggle Public LB")
    ax1.scatter([4], [0.48847], color=RED, s=55, zorder=5)
    ax1.scatter([5], [0.60757], color=TEAL, s=65, zorder=5)

    for xi, yi in zip(x, cv):
        off = 0.008 if xi != 4 else 0.009
        ax1.text(xi, yi + off, f"{yi:.4f}", ha="center", va="bottom", fontsize=7.2, color=NAVY, fontweight="bold")
    for xi, yi in zip(lb_x, lb_y):
        va = "top" if xi in (0, 1, 3, 4) else "top"
        off = -0.011 if xi != 5 else -0.012
        col = RED if xi == 4 else (TEAL if xi == 5 else "#92400e")
        ax1.text(xi, yi + off, f"{yi:.5f}", ha="center", va=va, fontsize=7.1, color=col, fontweight="bold")

    ax1.annotate("Bukti sinyal\nmemori train", xy=(4, 0.4885), xytext=(2.55, 0.500),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=0.9), fontsize=7.0, color=RED, ha="center")
    ax1.set_xticks(x)
    ax1.set_xticklabels(vers, fontsize=7.8)
    ax1.set_ylim(0.45, 0.675)
    ax1.set_ylabel("Macro F1-Score")
    ax1.set_title("(a) Progresi CV vs Kaggle Public LB Task-1 (v1 → v8)")
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Train Ground Truth vs Test v8 Distribution
    cls = ["normal", "konf._alamat", "tertunda_op.", "gagal_antar", "retur", "rusak", "klaim_hilang"]
    tr_p = [38.08, 21.94, 14.92, 10.00, 7.06, 4.98, 3.03]
    te_p = [37.64, 21.60, 15.20, 10.07, 7.12, 5.26, 3.10]
    y = np.arange(len(cls))
    h = 0.36
    ax2.barh(y - h / 2, tr_p, height=h, color=NAVY, alpha=0.88, label="Train Ground Truth (%)")
    ax2.barh(y + h / 2, te_p, height=h, color=TEAL, alpha=0.88, label="Prediksi Test v8 (%)")
    for yi, (a, b) in enumerate(zip(tr_p, te_p)):
        diff = b - a
        ax2.text(max(a, b) + 0.6, yi, f"{b:.2f}% ({diff:+.2f} pp)", va="center", fontsize=7.1, color="#1e293b")
    ax2.set_yticks(y)
    ax2.set_yticklabels(cls, fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 50)
    ax2.set_xlabel("Proporsi Kelas (%)")
    ax2.set_title("(b) Kalibrasi Distribusi Kelas Train vs Test v8 (N = 362.245)")
    ax2.grid(True, axis="x")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.1)
    plt.savefig(FIG_DIR / "fig1_task1_prog_dist.png", dpi=300)
    plt.close(fig)


def make_fig2_task1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.25), gridspec_kw={"width_ratios": [1.18, 0.92]})

    models = [
        "Stage-1 LGB", "Joint GLMM", "LGB_full", "RGResNet\n(SWA)", "XGBoost",
        "LGB_res", "TabResNet\n(SWA)", "v8 FINAL\nSuper-Ens"
    ]
    f1s = [0.60694, 0.62294, 0.62615, 0.62683, 0.62688, 0.62740, 0.62845, 0.62912]
    colors = [SLATE, "#6366f1", BLUE, "#0ea5e9", "#0284c7", "#1d4ed8", TEAL, AMBER]
    y = np.arange(len(models))
    bars = ax1.barh(y, f1s, color=colors, height=0.64)
    for bar, v in zip(bars, f1s):
        ax1.text(v + 0.0005, bar.get_y() + bar.get_height() / 2, f"{v:.5f}", va="center", fontsize=7.4, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(models, fontsize=7.6)
    ax1.invert_yaxis()
    ax1.set_xlim(0.600, 0.6355)
    ax1.set_xlabel("5-Fold Stratified OOF Macro F1 (Tuned)")
    ax1.set_title("(a) Kontribusi Setiap Keluarga Model di Dalam Task-1 v8")
    ax1.grid(True, axis="x")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Optimized Macro-F1 Class Multipliers vs Train Share
    cls = ["normal\n(38.1%)", "tertunda\n(14.9%)", "konf.\n(21.9%)", "gagal\n(10.0%)", "retur\n(7.1%)", "rusak\n(5.0%)", "klaim\n(3.0%)"]
    mults = [0.6783, 0.7570, 0.7865, 1.1588, 1.1963, 1.2713, 1.4050]
    x = np.arange(len(cls))
    bar_cols = [NAVY if m < 1.0 else TEAL for m in mults]
    ax2.bar(x, mults, color=bar_cols, width=0.58)
    ax2.axhline(1.0, color=RED, linestyle="--", linewidth=1.0, label="Netral (1.00×)")
    for xi, mv in zip(x, mults):
        ax2.text(xi, mv + 0.03, f"{mv:.2f}×", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cls, fontsize=7.0)
    ax2.set_ylim(0, 1.62)
    ax2.set_ylabel("Class Multiplier Probabilitas")
    ax2.set_title("(b) Optimasi OOF Class Multipliers untuk Macro F1")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.1)
    plt.savefig(FIG_DIR / "fig2_task1_models_mult.png", dpi=300)
    plt.close(fig)


def make_fig3_task2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.35), gridspec_kw={"width_ratios": [1.12, 0.96]})

    subs = ["v1 Ghani\n(Phys)", "v2 Farhat\n(Louv.)", "v1 Pitri", "v3 Farhat\n(Chamf.)", "v1 Farhat\n(KMeans)", "v4 Ghani\n(Gray-Aln)", "v3 Ghani\n(EventGr)", "v8 Ghani\n(FINAL)"]
    scores = [0.11158, 0.13315, 0.13798, 0.14198, 0.14510, 0.37878, 0.37895, 0.49893]
    cols = [SLATE, SLATE, SLATE, SLATE, SLATE, BLUE, BLUE, TEAL]
    x = np.arange(len(subs))
    bars = ax1.bar(x, scores, color=cols, width=0.60)
    for xi, sc in enumerate(scores):
        ax1.text(xi, sc + 0.012, f"{sc:.5f}", ha="center", va="bottom", fontsize=6.9,
                 fontweight="bold", color=TEAL if xi == 7 else "#1e293b")
    ax1.annotate("+0.1200\nDe-Striped +\nPalu→Tsunami", xy=(7, 0.49893), xytext=(4.85, 0.485),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0), fontsize=7.1, color=TEAL, fontweight="bold", ha="center")
    ax1.set_xticks(x)
    ax1.set_xticklabels(subs, fontsize=6.9)
    ax1.set_ylim(0, 0.585)
    ax1.set_ylabel("Kaggle Public LB Macro F1")
    ax1.set_title("(a) Progresi Public LB Task-2 Seluruh Submission Tim")
    ax1.grid(True, axis="y")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Task-2 v8 final class distribution
    cls = ["Hurricane", "Earthquake", "Volcano", "Fire", "Tsunami", "Explosion"]
    cnts = [1460, 519, 474, 400, 299, 28]
    pcts = [c / 3180 * 100 for c in cnts]
    bar_c = [NAVY, BLUE, "#7c3aed", AMBER, TEAL, RED]
    y = np.arange(len(cls))
    ax2.barh(y, cnts, color=bar_c, height=0.60)
    for yi, (c, p) in enumerate(zip(cnts, pcts)):
        ax2.text(c + 24, yi, f"{c} ({p:.1f}%)", va="center", fontsize=7.6, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(cls, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1820)
    ax2.set_xlabel("Jumlah Pasang Citra (Total N = 3.180)")
    ax2.set_title("(b) Distribusi Prediksi Final Task-2 v8 (6/6 Kelas)")
    ax2.grid(True, axis="x")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.1)
    plt.savefig(FIG_DIR / "fig3_task2_prog_dist.png", dpi=300)
    plt.close(fig)


def make_fig4_task2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.25), gridspec_kw={"width_ratios": [1.08, 0.96]})

    # Left: Scanline & Grayscale nuisance balance in v8
    cls = ["Earthquake", "Fire", "Hurricane", "Tsunami", "Volcano", "Explosion"]
    st_pre = [17.3, 21.8, 22.7, 30.8, 22.8, 10.7]
    st_pst = [17.7, 25.2, 22.4, 30.8, 23.4, 7.1]
    x = np.arange(len(cls))
    w = 0.34
    ax1.bar(x - w / 2, st_pre, width=w, color=NAVY, label="Scanline Pre (%)")
    ax1.bar(x + w / 2, st_pst, width=w, color=TEAL, label="Scanline Post (%)")
    ax1.axhline(22.1, color=SLATE, linestyle="--", linewidth=0.9, label="Baseline Global (~22.5%)")
    ax1.annotate("stPre = stPst = 30.8%\n(Nol bias scanline post!)", xy=(3, 31.3), xytext=(3.85, 39.8),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.95), fontsize=7.0, color=TEAL, fontweight="bold", ha="center")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cls, fontsize=7.5, rotation=10)
    ax1.set_ylim(0, 48.5)
    ax1.set_ylabel("Proporsi Citra Ber-Scanline Mentah (%)")
    ax1.set_title("(a) Bukti Eliminasi Kebocoran Scanline pada v8")
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=6.9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Stage-2 5-family internal OOF agreement (explicitly noted NOT official GT!)
    fams = ["LightGBM", "LogReg", "CosineKNN", "ResidualMLP", "RBF-SVM", "5-Family\nEnsemble"]
    oof_c = [0.8694, 0.9102, 0.9209, 0.9268, 0.9281, 0.9350]
    cols = [SLATE, BLUE, "#0ea5e9", "#2563eb", TEAL, AMBER]
    y = np.arange(len(fams))
    bars = ax2.barh(y, oof_c, color=cols, height=0.58)
    for bar, v in zip(bars, oof_c):
        ax2.text(v + 0.0025, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=7.6, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(fams, fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0.84, 0.962)
    ax2.set_xlabel("OOF Internal Agreement (vs Target SSL, BUKAN GT)")
    ax2.set_title("(b) Konsistensi Lintas-Famili Stage-2 Task-2 v8")
    ax2.grid(True, axis="x")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.1)
    plt.savefig(FIG_DIR / "fig4_task2_nuisance_audit.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_task1()
    make_fig2_task1()
    make_fig3_task2()
    make_fig4_task2()
    print("Generated all 4 figures cleanly in", FIG_DIR)
