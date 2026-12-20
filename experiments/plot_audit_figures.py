"""Generate classic arXiv / Kimi-Linear style 300-DPI Wave-4 figures in docs/assets/."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"

# Classic arXiv / Kimi Linear Palette (Pure White + Crisp Black Ink + Muted Pastels)
WHITE = "#FFFFFF"
KIMI_INK = "#1A1A1A"
AXIS_INK = "#222222"
KIMI_BG = "#F3F3F3"
KIMI_NORM = "#FAF5CC"
KIMI_ATTN = "#E5B8B8"
KIMI_DELTA = "#FDEBD6"
KIMI_MOE = "#CFE8FA"
KIMI_SHARED = "#D5EDD9"
KIMI_ROUTED = "#E3E5F5"
KIMI_PROJ = "#F7D9D9"
KIMI_PROJ_GREEN = "#DFEFE0"
KIMI_BAR = "#E6A56B"
KIMI_SHADOW = "#D4D4D4"
KIMI_SILU_BG = "#DCE7FA"
KIMI_SILU_FG = "#2A589C"
KIMI_SIG_BG = "#F6DADA"
KIMI_SIG_FG = "#A43E3E"

# Muted Academic Editorial Chart Palette
ACAD_BLUE = "#4C78A8"
ACAD_BLUE_LT = "#A6C2DF"
ACAD_BLUE_PALE = "#DCE7F2"
ACAD_ROSE = "#C85A53"
ACAD_ROSE_LT = "#E8B6B3"
ACAD_ROSE_PALE = "#F7E4E2"
ACAD_TEAL = "#4B9A85"
ACAD_TEAL_LT = "#A9D4C8"
ACAD_AMBER = "#D48A3B"
ACAD_AMBER_LT = "#F2D3A8"
ACAD_PLUM = "#7E6BA8"
ACAD_PLUM_LT = "#D0C7E6"
ACAD_SLATE = "#5C646D"
ACAD_GRAY_LT = "#E4E6EB"
GRID = "#D6D6D6"


def _apply_academic_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": WHITE,
        "axes.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "savefig.edgecolor": WHITE,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.edgecolor": AXIS_INK,
        "axes.linewidth": 0.8,
        "axes.labelcolor": KIMI_INK,
        "xtick.color": AXIS_INK,
        "ytick.color": AXIS_INK,
        "text.color": KIMI_INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linestyle": ":",
        "grid.linewidth": 0.75,
        "axes.axisbelow": True,
        "legend.frameon": True,
        "legend.facecolor": WHITE,
        "legend.edgecolor": "#444444",
        "legend.fancybox": False,
        "legend.framealpha": 0.96,
    })


def _clean_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS_INK)
    ax.spines["bottom"].set_color(AXIS_INK)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(False)
    ax.grid(True, axis=grid_axis, color=GRID, linestyle=":", linewidth=0.75)
    ax.tick_params(axis="both", direction="out", length=3.2, width=0.75, pad=4, labelsize=9.0)


def _style_legend(leg: plt.Legend) -> None:
    frame = leg.get_frame()
    frame.set_linewidth(0.6)
    frame.set_edgecolor("#444444")
    frame.set_facecolor(WHITE)


# =============================================================================
# Figure 1: Autoregressive Decode Scaling & Regime Speedups
# =============================================================================
def plot_decode_speedups() -> Path:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 4.45), gridspec_kw={"width_ratios": [1.02, 1.18]},
    )
    fig.patch.set_facecolor(WHITE)

    # Panel (a): Long-Context Decode Scaling (ctx = 512, 2048, 8192)
    x_pos = np.array([0, 1, 2])
    ctx_labels = ["512", "2,048", "8,192"]

    gqa_bef = [101.0, 37.7, 10.8]
    gqa_aft = [206.8, 185.2, 134.7]
    hyb_bef = [170.9, 95.7, 37.3]
    hyb_aft = [193.0, 189.8, 175.6]
    omg_aft = [197.3, 198.5, 199.7]

    _clean_ax(ax1, grid_axis="y")
    ax1.plot(x_pos, omg_aft, color=ACAD_PLUM, lw=1.6, ls="-.", marker="D", ms=5.0,
             mec=KIMI_INK, mew=0.55, label=r"$\mathrm{70m\_omega\_v3}$ ($O(1)$)")
    ax1.plot(x_pos, hyb_aft, color=ACAD_BLUE, lw=2.0, marker="o", ms=5.8,
             mec=KIMI_INK, mew=0.55, label=r"$\mathrm{70m\_hybrid\_v3}$ (after, v6)")
    ax1.plot(x_pos, hyb_bef, color=ACAD_BLUE, lw=1.3, ls="--", marker="o", ms=5.0,
             mfc=WHITE, mec=ACAD_BLUE, mew=0.9, label=r"$\mathrm{70m\_hybrid\_v3}$ (before)")
    ax1.plot(x_pos, gqa_aft, color=ACAD_TEAL, lw=2.0, marker="s", ms=5.5,
             mec=KIMI_INK, mew=0.55, label=r"$\mathrm{70m\_gqa}$ (after, FlashDecode)")
    ax1.plot(x_pos, gqa_bef, color=ACAD_ROSE, lw=1.4, ls="--", marker="s", ms=5.0,
             mfc=WHITE, mec=ACAD_ROSE, mew=0.9, label=r"$\mathrm{70m\_gqa}$ (before)")

    # Clean regular-serif direct labels (zero overlap)
    ax1.annotate("199.7", (2, 199.7), xytext=(0, 7), textcoords="offset points",
                 ha="center", fontsize=8.4, color=ACAD_PLUM)
    ax1.annotate("175.6", (2, 175.6), xytext=(-4, -13), textcoords="offset points",
                 ha="right", fontsize=8.4, color=ACAD_BLUE)
    ax1.annotate("134.7", (2, 134.7), xytext=(6, 2), textcoords="offset points",
                 ha="left", fontsize=8.4, color=ACAD_TEAL)
    ax1.annotate("37.3", (2, 37.3), xytext=(6, 1), textcoords="offset points",
                 ha="left", fontsize=8.2, color=ACAD_SLATE)
    ax1.annotate("10.8", (2, 10.8), xytext=(6, -2), textcoords="offset points",
                 ha="left", fontsize=8.4, color=ACAD_ROSE)

    ax1.annotate("206.8", (0, 206.8), xytext=(0, 7), textcoords="offset points",
                 ha="center", fontsize=8.2, color=ACAD_TEAL)
    ax1.annotate("101.0", (0, 101.0), xytext=(0, -13), textcoords="offset points",
                 ha="center", fontsize=8.0, color=ACAD_ROSE)
    ax1.annotate("185.2", (1, 185.2), xytext=(0, -13), textcoords="offset points",
                 ha="center", fontsize=8.2, color=ACAD_TEAL)
    ax1.annotate("37.7", (1, 37.7), xytext=(0, -13), textcoords="offset points",
                 ha="center", fontsize=8.0, color=ACAD_ROSE)

    # Understated vertical speedup arrows & plain serif math text (NO pills)
    ax1.annotate("", xy=(1.88, 131.0), xytext=(1.88, 15.0),
                 arrowprops={"arrowstyle": "<->", "color": ACAD_TEAL, "lw": 0.95})
    ax1.text(1.83, 73.0, "$12.5\\times$\nGQA", ha="right", va="center",
             fontsize=8.6, color=ACAD_TEAL, linespacing=1.12)

    ax1.annotate("", xy=(2.14, 171.0), xytext=(2.14, 42.0),
                 arrowprops={"arrowstyle": "<->", "color": ACAD_BLUE, "lw": 0.95})
    ax1.text(2.19, 104.0, "$4.71\\times$\nhybrid", ha="left", va="center",
             fontsize=8.6, color=ACAD_BLUE, linespacing=1.12)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(ctx_labels)
    ax1.set_xlim(-0.26, 2.58)
    ax1.set_ylim(0, 244)
    ax1.set_xlabel("Prefill context length (tokens)", fontsize=9.8, labelpad=5)
    ax1.set_ylabel(r"Decode throughput (tok/s $\uparrow$)", fontsize=9.8, labelpad=5)
    ax1.set_title("(a) CUDA-Graph decode scaling ($B=1$, FP16-AMP)",
                  fontsize=10.4, loc="left", pad=9)
    leg1 = ax1.legend(loc="lower left", fontsize=7.8, ncol=1, borderpad=0.45, labelspacing=0.28)
    _style_legend(leg1)

    # Panel (b): Regimes BEFORE vs AFTER (horizontal grouped bars)
    regimes = [
        r"Left-Pad 8K ($B{=}1$)",
        r"Left-Pad 512 ($B{=}1$)",
        r"Early-EOS ($B{=}4$)",
        r"Left-Pad 512 ($B{=}4$)",
        r"Eager AMP ($B{=}1$)",
        r"CG + EOS ($B{=}4$)",
    ]
    bef_vals = np.array([20.6, 34.1, 95.8, 95.8, 16.2, 315.6])
    aft_vals = np.array([186.5, 190.1, 391.6, 363.6, 35.6, 378.2])
    mult_lbls = [
        r"$9.06\times$",
        r"$5.58\times$",
        r"$4.09\times$",
        r"$3.80\times$",
        r"$2.20\times$",
        r"$1.20\times$, $67{\to}5$ syncs",
    ]

    y = np.arange(len(regimes))[::-1]
    h = 0.34
    _clean_ax(ax2, grid_axis="x")
    ax2.barh(y - h / 2, bef_vals, height=h, color=ACAD_GRAY_LT, edgecolor=KIMI_INK,
             linewidth=0.75, label="Before (v5)")
    ax2.barh(y + h / 2, aft_vals, height=h, color=ACAD_BLUE_LT, edgecolor=KIMI_INK,
             linewidth=0.75, label="After (Wave-4 v6)")

    for yi, bv, av, mtxt in zip(y, bef_vals, aft_vals, mult_lbls, strict=True):
        ax2.text(bv + 7, yi - h / 2, f"{bv:.1f}", va="center", ha="left",
                 fontsize=8.2, color=ACAD_SLATE)
        ax2.text(av + 7, yi + h / 2, f"{av:.1f}  ({mtxt})", va="center", ha="left",
                 fontsize=8.5, color=KIMI_INK)

    ax2.set_yticks(y)
    ax2.set_yticklabels(regimes, fontsize=8.8)
    ax2.set_xlim(0, 575)
    ax2.set_ylim(-0.60, len(regimes) - 0.15)
    ax2.set_xlabel(r"Decode throughput (tok/s $\uparrow$, $\mathrm{70m\_hybrid\_v3}$)", fontsize=9.8, labelpad=5)
    ax2.set_title("(b) Serving regimes: padding, partial-batch EOS & eager cache",
                  fontsize=10.4, loc="left", pad=9)
    leg2 = ax2.legend(loc="lower right", bbox_to_anchor=(0.99, 0.28), ncol=1, fontsize=8.1,
                      borderpad=0.45, labelspacing=0.30)
    _style_legend(leg2)

    fig.tight_layout(w_pad=2.4)
    out = ASSETS / "wave4-decode-speedups.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


# =============================================================================
# Figure 2: Single-Layer Scaling, VRAM Inversion & Non-TC AMP/Native-16 Fixes
# =============================================================================
def plot_layer_training_scaling() -> Path:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.4, 4.55), gridspec_kw={"width_ratios": [1.10, 1.05]},
    )
    fig.patch.set_facecolor(WHITE)

    # Panel (a): 1L d=512 Fwd+Bwd Throughput Scaling T=512..32768 + Peak VRAM Inset
    t_vals = np.array([512, 2048, 8192, 32768])
    gqa_tps = np.array([95.2, 74.5, 26.5, 7.33])
    om3_tps = np.array([42.2, 47.8, 49.0, 45.2])
    om2_tps = np.array([43.0, 105.7, 109.4, 86.4])
    loc_tps = np.array([197.7, 223.6, 219.0, 140.3])

    _clean_ax(ax1, grid_axis="both")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.plot(t_vals, loc_tps, color=ACAD_AMBER, lw=1.6, ls="-.", marker="^", ms=5.4,
             mec=KIMI_INK, mew=0.55, label=r"$\mathrm{gated\_local}$ ($O(T)$)")
    ax1.plot(t_vals, om2_tps, color=ACAD_TEAL, lw=1.9, marker="D", ms=5.0,
             mec=KIMI_INK, mew=0.55, label=r"$\mathrm{omega\_v2}$ (SM-WY)")
    ax1.plot(t_vals, om3_tps, color=ACAD_BLUE, lw=2.0, marker="o", ms=5.6,
             mec=KIMI_INK, mew=0.55, label=r"$\mathrm{omega\_v3}$ (WY CUDA)")
    ax1.plot(t_vals, gqa_tps, color=ACAD_ROSE, lw=1.9, marker="s", ms=5.3,
             mec=KIMI_INK, mew=0.55, label=r"$\mathrm{gqa}$ (SDPA $O(T^2)$)")

    # Crossover vertical line at T ~ 3500 (plain serif annotation, no pill)
    ax1.axvline(3500, color=ACAD_SLATE, ls="--", lw=0.9, alpha=0.8)
    ax1.text(3900, 152.0, r"Crossover $T \approx 3.5\mathrm{K}$", ha="left", va="center",
             fontsize=8.2, color=ACAD_SLATE)

    # 6.16x callout at T=32768
    ax1.annotate("", xy=(32768, 41.0), xytext=(32768, 8.3),
                 arrowprops={"arrowstyle": "<->", "color": ACAD_BLUE, "lw": 0.95})
    ax1.text(28500, 18.5, "$6.16\\times$\nat $32\\mathrm{K}$", ha="right", va="center",
             fontsize=8.5, color=ACAD_BLUE, linespacing=1.12)

    ax1.set_xticks(t_vals)
    ax1.set_xticklabels(["512", "2K", "8K", "32K"])
    ax1.set_yticks([5, 10, 20, 50, 100, 200])
    ax1.set_yticklabels(["5K", "10K", "20K", "50K", "100K", "200K"])
    ax1.set_xlim(380, 48000)
    ax1.set_ylim(4.5, 440)
    ax1.set_xlabel(r"Sequence length $T$ ($\log_2$ scale, $B=1, d=512$)", fontsize=9.8, labelpad=5)
    ax1.set_ylabel(r"Fwd+Bwd throughput (tok/s $\uparrow$, log)", fontsize=9.8, labelpad=5)
    ax1.set_title("(a) Single-layer Fwd+Bwd scaling & 32K peak VRAM (FP32)",
                  fontsize=10.2, loc="left", pad=9)
    leg1 = ax1.legend(loc="upper left", fontsize=7.6, ncol=2, columnspacing=0.9, borderpad=0.4)
    _style_legend(leg1)

    # Honest Peak VRAM @ T=32768 Inset (clean classic white box, crisp black bar edges)
    ax_in = ax1.inset_axes([0.14, 0.08, 0.41, 0.28])
    ax_in.set_facecolor(WHITE)
    v_labels = [r"$\mathrm{om\_v3}$", r"$\mathrm{gqa}$", r"$\mathrm{om\_v2}$"]
    v_mb = [1309, 928, 541]
    v_cols = [ACAD_BLUE_LT, ACAD_ROSE_LT, ACAD_TEAL_LT]
    y_in = np.arange(len(v_labels))[::-1]
    ax_in.barh(y_in, v_mb, height=0.56, color=v_cols, edgecolor=KIMI_INK, linewidth=0.65)
    for yi, mb in zip(y_in, v_mb, strict=True):
        ax_in.text(mb + 40, yi, f"{mb:,} MB", va="center", ha="left", fontsize=7.3, color=KIMI_INK)
    ax_in.set_yticks(y_in)
    ax_in.set_yticklabels(v_labels, fontsize=7.5)
    ax_in.set_xticks([])
    ax_in.set_xlim(0, 2050)
    ax_in.set_title("Peak VRAM @ 32K", fontsize=7.8, color=KIMI_INK, pad=3)
    for sp in ("top", "right", "bottom", "left"):
        ax_in.spines[sp].set_color("#444444")
        ax_in.spines[sp].set_linewidth(0.6)
    ax_in.tick_params(axis="y", length=2.2, width=0.6, pad=3)
    ax_in.grid(False)

    # Panel (b): Non-TC FP16-AMP & Native-16 Speedups + 70M AMP Gap Note
    labels_b = [
        r"$\mathrm{gated\_local}$ AMP (8K)",
        r"$\mathrm{gated\_local}$ Nat16 (8K)",
        r"$\mathrm{gqa}$ Nat16 (2K)",
        r"$\mathrm{omega\_v3}$ Nat16 (8K)",
        r"$\mathrm{gqa}$ AMP (8K)",
        r"$\mathrm{omega\_v2}$ FP32 (2K, WY)",
    ]
    speedups = np.array([4.78, 4.74, 2.10, 1.49, 1.43, 1.38])
    detail_txt = [
        r"$163.8 \to 34.2$ ms",
        r"$166.5 \to 35.1$ ms",
        r"$60.0 \to 28.6$ ms",
        r"$323.7 \to 217.6$ ms",
        r"$455.8 \to 319.1$ ms",
        r"$26.8 \to 19.4$ ms",
    ]
    cols_b = [ACAD_AMBER_LT, ACAD_AMBER_LT, ACAD_TEAL_LT, ACAD_BLUE_LT, ACAD_TEAL_LT, ACAD_PLUM_LT]
    y_b = np.arange(len(labels_b))[::-1]

    _clean_ax(ax2, grid_axis="x")
    ax2.axvline(1.0, color=ACAD_SLATE, ls="--", lw=0.85)
    ax2.barh(y_b, speedups, height=0.56, color=cols_b, edgecolor=KIMI_INK, linewidth=0.75)
    for yi, sp_v, dt in zip(y_b, speedups, detail_txt, strict=True):
        ax2.text(sp_v + 0.10, yi, f"${sp_v:.2f}\\times$  ({dt})", va="center", ha="left",
                 fontsize=8.3, color=KIMI_INK)

    ax2.set_yticks(y_b)
    ax2.set_yticklabels(labels_b, fontsize=8.6)
    ax2.set_xlim(0, 8.2)
    ax2.set_xlabel(r"Verified Fwd+Bwd speedup vs. before ($\times \uparrow$)", fontsize=9.8, labelpad=5)
    ax2.set_title("(b) Non-TC FP16-AMP / Native-16 & SM-WY kernel gains",
                  fontsize=10.2, loc="left", pad=9)

    # Understated classic academic note (sharp thin border, plain white fill)
    callout = (
        "Full 70M hybrid_v3 ($T=8\\mathrm{K}$, ckpt):\n"
        "FP16-AMP: $7{,}736 \\to 6{,}885$ ms ($+12.4\\%$)\n"
        "AMP vs. FP32 gap: $29.4\\% \\to 4.4\\%$"
    )
    ax2.text(
        0.985, 0.21, callout, transform=ax2.transAxes, ha="right", va="center",
        fontsize=7.8, color=KIMI_INK, linespacing=1.32,
        bbox={"boxstyle": "square,pad=0.45", "facecolor": "#FAFAFA",
              "edgecolor": "#444444", "linewidth": 0.65},
    )

    fig.tight_layout(w_pad=2.4)
    out = ASSETS / "wave4-layer-training-scaling.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


# =============================================================================
# Figure 3: 2x2 Mathematical Hardening & Numerical Verification Proof Suite
# =============================================================================
def plot_numerical_hardening() -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.5))
    fig.patch.set_facecolor(WHITE)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # (a) RoPE x Decay Commutation (lag=10 across t=0,1,2,5,10,50)
    t_idx = np.arange(6)
    t_lbls = ["0", "1", "2", "5", "10", "50"]
    untied = np.array([-0.03604, -0.01329, -0.06348, -0.08787, -0.00412, -0.05057])
    tied = np.array([-0.04327] * 6)

    _clean_ax(ax_a, grid_axis="y")
    ax_a.fill_between(t_idx, untied.min(), untied.max(), color=ACAD_ROSE_PALE, alpha=0.65,
                      label="Untied oscillation band (0.0837)")
    ax_a.plot(t_idx, untied, color=ACAD_ROSE, lw=1.6, ls="--", marker="o", ms=5.2,
              mfc=WHITE, mec=ACAD_ROSE, mew=0.95, label="Untied per-channel decay (before)")
    ax_a.plot(t_idx, tied, color=ACAD_BLUE, lw=2.0, marker="s", ms=5.0,
              mec=KIMI_INK, mew=0.55, label="Pair-tied RoPE decay (after)")
    ax_a.text(2.5, -0.007, r"Before spread $= 0.0837$ (shift-variant)", ha="center", va="center",
              fontsize=8.3, color=ACAD_ROSE)
    ax_a.text(2.55, -0.031, r"After spread $= 1.86\times 10^{-8}$", ha="center", va="center",
              fontsize=8.3, color=ACAD_BLUE)
    ax_a.set_xticks(t_idx)
    ax_a.set_xticklabels(t_lbls)
    ax_a.set_ylim(-0.108, 0.012)
    ax_a.set_xlabel(r"Absolute token position $t$ (fixed lag $\Delta = 10$)", fontsize=9.4)
    ax_a.set_ylabel("Decayed RoPE inner product", fontsize=9.4)
    ax_a.set_title(r"(a) RoPE $\times$ decay commutation restoration (P0-3)",
                   fontsize=10.0, loc="left", pad=8)
    leg_a = ax_a.legend(loc="lower left", fontsize=7.6, borderpad=0.4)
    _style_legend(leg_a)

    # (b) WY Condition Number kappa_2(L) = Theta(C^2) & T=16384 Error Drop
    _clean_ax(ax_b, grid_axis="y")
    c_x = np.array([0, 1, 2])
    c_vals = [103, 414, 1660]
    bars_k = ax_b.bar(c_x, c_vals, width=0.50, color=[ACAD_BLUE_PALE, ACAD_BLUE_LT, ACAD_BLUE],
                      edgecolor=KIMI_INK, linewidth=0.75)
    for bar, kv in zip(bars_k, c_vals, strict=True):
        ax_b.text(bar.get_x() + bar.get_width() / 2, kv + 42, f"$\\kappa_2 = {kv:,}$",
                  ha="center", va="bottom", fontsize=8.4, color=KIMI_INK)
    ax_b.set_xticks(c_x)
    ax_b.set_xticklabels(["$C=8$", "$C=16$", "$C=32$"])
    ax_b.set_ylim(0, 2120)
    ax_b.set_xlim(-0.55, 4.75)
    ax_b.set_ylabel(r"Condition number $\kappa_2(L)$ ($\beta = 2.0$)", fontsize=9.4)
    ax_b.set_xlabel(r"Chunk size $C$ and $T=16{,}384$ state error", fontsize=9.4)
    ax_b.set_title(r"(b) WY conditioning $\kappa_2(L)=\Theta(C^2)$ & FP64 $T_{\mathrm{inv}}$ (P1-1)",
                   fontsize=10.0, loc="left", pad=8)

    # Classic bordered inset on right side of ax_b
    ax_b2 = ax_b.inset_axes([0.66, 0.16, 0.31, 0.72])
    ax_b2.set_facecolor(WHITE)
    err_x = np.array([0, 1])
    err_v = [0.881, 0.00167]
    ax_b2.bar(err_x, err_v, width=0.50, color=[ACAD_ROSE_LT, ACAD_TEAL_LT],
              edgecolor=KIMI_INK, linewidth=0.7)
    ax_b2.set_yscale("log")
    ax_b2.set_ylim(5e-4, 4.2)
    ax_b2.set_xticks(err_x)
    ax_b2.set_xticklabels(["FP32\n$T_{\\mathrm{inv}}$", "FP64\n$T_{\\mathrm{inv}}$"], fontsize=7.6)
    ax_b2.text(0, 0.881 * 1.25, "0.881", ha="center", va="bottom", fontsize=7.9, color=ACAD_ROSE)
    ax_b2.text(1, 0.00167 * 1.35, r"$1.67{\times}10^{-3}$", ha="center", va="bottom",
               fontsize=7.6, color=ACAD_TEAL)
    ax_b2.text(0.5, 0.036, r"$527\times \downarrow$", ha="center", va="center",
               fontsize=8.2, color=ACAD_TEAL)
    ax_b2.set_title(r"$T=16\mathrm{K}$ rel. err.", fontsize=8.0, color=KIMI_INK, pad=4)
    for sp in ("top", "right", "bottom", "left"):
        ax_b2.spines[sp].set_color("#444444")
        ax_b2.spines[sp].set_linewidth(0.6)
    ax_b2.tick_params(axis="both", length=2.2, width=0.6, labelsize=7.2)
    ax_b2.grid(True, axis="y", color=GRID, ls=":", lw=0.65)

    # (c) FP16 Chunked CE & KL Gradient Cosine & Relative Error (P0-1)
    _clean_ax(ax_c, grid_axis="y")
    cats = [
        "CE ($V{=}32\\mathrm{K}$)\nGrad cosine $\\uparrow$",
        "KL ($T{=}2$)\nGrad cosine $\\uparrow$",
        "CE rel. error $\\downarrow$",
        "KL rel. error $\\downarrow$",
    ]
    x_c = np.arange(len(cats))
    w_c = 0.34
    bef_c = [0.6911, 0.4956, 1.028, 0.985]
    aft_c = [0.999999, 0.999999, 0.00020, 0.00036]

    ax_c.bar(x_c - w_c / 2, bef_c, width=w_c, color=ACAD_ROSE_LT, edgecolor=KIMI_INK,
             linewidth=0.75, label="Before (FP16 underflow)")
    ax_c.bar(x_c + w_c / 2, aft_c, width=w_c, color=ACAD_TEAL_LT, edgecolor=KIMI_INK,
             linewidth=0.75, label="After (scale-factored)")
    ax_c.axvline(1.5, color="#888888", ls=":", lw=0.9)

    bef_lbls = ["0.691", "0.496", "1.028", "0.985"]
    aft_lbls = ["0.999999", "0.999999", r"$2.0{\times}10^{-4}$", r"$3.6{\times}10^{-4}$"]
    for xi, bv, av, bl, al in zip(x_c, bef_c, aft_c, bef_lbls, aft_lbls, strict=True):
        ax_c.text(xi - w_c / 2, bv + 0.025, bl, ha="center", va="bottom",
                  fontsize=7.8, color=ACAD_ROSE)
        ax_c.text(xi + w_c / 2, max(av, 0.02) + 0.025, al, ha="center", va="bottom",
                  fontsize=7.7, color=ACAD_TEAL)

    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(cats, fontsize=8.2)
    ax_c.set_ylim(0, 1.26)
    ax_c.set_ylabel(r"Cosine / relative $L_2$ error", fontsize=9.4)
    ax_c.set_title("(c) FP16 chunked CE & KL gradient fidelity (P0-1)",
                   fontsize=10.0, loc="left", pad=8)
    leg_c = ax_c.legend(loc="upper right", fontsize=7.6, borderpad=0.4)
    _style_legend(leg_c)

    # (d) RoPE Phase Error vs Position 10^3 .. 10^6 (log-log)
    _clean_ax(ax_d, grid_axis="both")
    pos = np.array([1024, 32768, 131072, 1_000_000])
    err_fp32 = np.array([1.580e-5, 5.065e-4, 1.765e-3, 2.917e-2])
    err_fp64 = np.array([2.38e-7, 2.38e-7, 2.38e-7, 2.38e-7])

    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.plot(pos, err_fp32, color=ACAD_ROSE, lw=1.8, ls="--", marker="o", ms=5.4,
              mfc=WHITE, mec=ACAD_ROSE, mew=0.95, label=r"FP32 $\mathrm{inv\_freq} \times \mathrm{pos}$ (before)")
    ax_d.plot(pos, err_fp64, color=ACAD_BLUE, lw=2.0, marker="s", ms=5.2,
              mec=KIMI_INK, mew=0.55, label="True 53-bit FP64 phase (after)")

    lbl_pos = [
        (1024, 1.580e-5, (14, 7), "center", r"$1.58{\times}10^{-5}$"),
        (32768, 5.065e-4, (0, 8), "center", r"$5.07{\times}10^{-4}$"),
        (131072, 1.765e-3, (0, 8), "center", r"$1.77{\times}10^{-3}$"),
        (1_000_000, 2.917e-2, (-8, 8), "right", r"$2.92{\times}10^{-2}$"),
    ]
    for px, py, offset, ha_v, txt in lbl_pos:
        ax_d.annotate(txt, (px, py), xytext=offset, textcoords="offset points",
                      ha=ha_v, fontsize=7.8, color=ACAD_ROSE)

    ax_d.annotate(r"$2.38{\times}10^{-7}$ (1 FP32 ULP flat)", (32768, 2.38e-7), xytext=(0, 8),
                  textcoords="offset points", ha="center", fontsize=8.1, color=ACAD_BLUE)
    ax_d.annotate("", xy=(1_000_000, 3.6e-7), xytext=(1_000_000, 2.1e-2),
                  arrowprops={"arrowstyle": "<->", "color": ACAD_PLUM, "lw": 1.0})
    ax_d.text(7.2e5, 3.0e-5, "$122{,}500\\times \\downarrow$\nat $\\mathrm{pos}=10^6$",
              ha="right", va="center", fontsize=8.3, color=ACAD_PLUM, linespacing=1.12)

    ax_d.set_xticks([1e3, 1e4, 1e5, 1e6])
    ax_d.set_xticklabels(["$10^3$", "$10^4$", "$10^5$", "$10^6$"])
    ax_d.set_xlim(650, 2.0e6)
    ax_d.set_ylim(8e-8, 0.25)
    ax_d.set_xlabel("Token position (log scale)", fontsize=9.4)
    ax_d.set_ylabel(r"Max abs. trig error vs. FP64 ($\downarrow$)", fontsize=9.4)
    ax_d.set_title(r"(d) Long-context RoPE phase precision up to $10^6$ tokens",
                   fontsize=10.0, loc="left", pad=8)
    leg_d = ax_d.legend(loc="upper left", fontsize=7.6, borderpad=0.4)
    _style_legend(leg_d)

    fig.tight_layout(h_pad=2.2, w_pad=2.2)
    out = ASSETS / "wave4-numerical-hardening.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


# =============================================================================
# Figure 4: Rust shrf-core v6 FFI Speedups, CPU Decode & Q4_0 Accuracy Lift
# =============================================================================
def plot_rust_ecosystem() -> Path:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 4.45), gridspec_kw={"width_ratios": [1.08, 1.10]},
    )
    fig.patch.set_facecolor(WHITE)

    # Panel (a): Log-Scale FFI & Tokenizer Speedup Bars
    ops = [
        "RustBpeTokenizer 512 (warm)",
        "RustEpisodicTier.export_bank",
        "RustBpeTokenizer 512 (cold)",
        "RustOmega v3 step_into",
        "RustEpisodicTier.nearest(k=5)",
        "RustOmega v2 step_into",
    ]
    gains = np.array([1600.0, 695.0, 123.0, 2.32, 2.26, 1.38])
    sub_lbls = [
        r"$\approx 23.4 \to 0.015$ ms",
        r"$34.33 \to 0.049$ ms",
        r"$\approx 24.1 \to 0.196$ ms",
        r"$272.5 \to 117.3\,\mu$s",
        r"$601.9 \to 266.9\,\mu$s",
        r"$51.9 \to 37.5\,\mu$s",
    ]
    cols_a = [ACAD_PLUM_LT, ACAD_BLUE_LT, ACAD_PLUM_LT, ACAD_TEAL_LT, ACAD_BLUE_LT, ACAD_TEAL_LT]
    y_a = np.arange(len(ops))[::-1]

    _clean_ax(ax1, grid_axis="x")
    ax1.set_xscale("log")
    ax1.barh(y_a, gains, height=0.56, color=cols_a, edgecolor=KIMI_INK, linewidth=0.75)
    for yi, gv, sl in zip(y_a, gains, sub_lbls, strict=True):
        gtxt = f"${gv:,.0f}\\times$" if gv >= 10 else f"${gv:.2f}\\times$"
        ax1.text(gv * 1.18, yi, f"{gtxt}  ({sl})", va="center", ha="left",
                 fontsize=8.2, color=KIMI_INK)

    ax1.set_yticks(y_a)
    ax1.set_yticklabels(ops, fontsize=8.5)
    ax1.set_xlim(1.0, 160000)
    ax1.set_xticks([1, 10, 100, 1000])
    ax1.set_xticklabels([r"$1\times$", r"$10\times$", r"$100\times$", r"$1{,}000\times$"])
    ax1.set_xlabel(r"Verified speedup vs. pre-audit baseline (log scale $\uparrow$)",
                   fontsize=9.6, labelpad=5)
    ax1.set_title(r"(a) Rust FFI bulk C-ABI & $O(L\,\log L)$ BPE speedups",
                  fontsize=10.2, loc="left", pad=9)

    # Panel (b): 8L d=512 V=4096 CPU Decode Throughput + Clean Academic Note
    _clean_ax(ax2, grid_axis="y")
    x_b = np.arange(4)
    lbls_b = ["PyTorch\nCPU FP32", "Rust v6\nF32", "Rust v6\nQ8_0", "Rust v6\nQ4_0*"]
    tps_b = [37.2, 138.8, 377.5, 514.5]
    cols_b = [ACAD_GRAY_LT, ACAD_BLUE_PALE, ACAD_BLUE_LT, ACAD_TEAL_LT]

    bars_b = ax2.bar(x_b, tps_b, width=0.52, color=cols_b, edgecolor=KIMI_INK, linewidth=0.75)
    mults = [r"$1.0\times$", r"$3.7\times$", r"$10.1\times$", r"$13.8\times$"]
    for bar, tv, mt in zip(bars_b, tps_b, mults, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2, tv + 12, f"{tv:.1f}\n({mt})",
                 ha="center", va="bottom", fontsize=8.4, color=KIMI_INK, linespacing=1.12)

    ax2.set_xticks(x_b)
    ax2.set_xticklabels(lbls_b, fontsize=8.7)
    ax2.set_ylim(0, 625)
    ax2.set_ylabel(r"CPU decode throughput (tok/s $\uparrow$, 8L $d=512$)", fontsize=9.6, labelpad=5)
    ax2.set_title(r"(b) Full decoder CPU throughput & $\mathrm{Q4\_0}$ fidelity lift",
                  fontsize=10.2, loc="left", pad=9)

    # Clean academic annotation box (plain white/off-white fill, sharp thin #444444 border)
    q4_box = (
        "*Q4_0 recurrent Q8_0 promotion (20 seeds):\n"
        "Legacy Q4_0 cosine: 0.939 (unstable)\n"
        "Wave-4 Q4_0 median: 0.995 (min 0.986, 20/20 > 0.985)\n"
        "71 extern \"C\" (64 ffi_guard! + 7 const) | 50/50 tests"
    )
    ax2.text(
        0.025, 0.955, q4_box, transform=ax2.transAxes, ha="left", va="top",
        fontsize=7.55, color=KIMI_INK, linespacing=1.34,
        bbox={"boxstyle": "square,pad=0.45", "facecolor": "#FAFAFA",
              "edgecolor": "#444444", "linewidth": 0.65},
    )

    fig.tight_layout(w_pad=2.4)
    out = ASSETS / "wave4-rust-ecosystem.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


# =============================================================================
# Figure 5: Kimi-Linear / DeepSeek Classic arXiv Circuit Architecture Diagram
# =============================================================================
def _kimi_box(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    label: str,
    fc: str,
    fontsize: float = 9.0,
    lw: float = 1.0,
    rounding: float = 1.0,
    zorder: int = 4,
    shadow: bool = False,
) -> None:
    x0, y0 = cx - w / 2, cy - h / 2
    if shadow:
        sh = mpatches.FancyBboxPatch(
            (x0 + 0.85, y0 + 0.85), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={rounding}",
            facecolor=KIMI_SHADOW, edgecolor="#888888", linewidth=0.75, zorder=zorder - 1,
        )
        ax.add_patch(sh)
    box = mpatches.FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=fc, edgecolor=KIMI_INK, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(box)
    if label:
        ax.text(cx, cy, label, ha="center", va="center", fontsize=fontsize,
                color=KIMI_INK, zorder=zorder + 1)


def _kimi_op(ax: plt.Axes, cx: float, cy: float, kind: str = "plus",
             r: float = 1.15, lw: float = 0.95, zorder: int = 6) -> None:
    circ = mpatches.Circle((cx, cy), r, facecolor=WHITE, edgecolor=KIMI_INK,
                           linewidth=lw, zorder=zorder)
    ax.add_patch(circ)
    if kind == "plus":
        ax.plot([cx - r * 0.65, cx + r * 0.65], [cy, cy], color=KIMI_INK, lw=lw, zorder=zorder + 1)
        ax.plot([cx, cx], [cy - r * 0.65, cy + r * 0.65], color=KIMI_INK, lw=lw, zorder=zorder + 1)
    else:
        d = r * 0.48
        ax.plot([cx - d, cx + d], [cy - d, cy + d], color=KIMI_INK, lw=lw, zorder=zorder + 1)
        ax.plot([cx - d, cx + d], [cy + d, cy - d], color=KIMI_INK, lw=lw, zorder=zorder + 1)


def _kimi_act(ax: plt.Axes, cx: float, cy: float, kind: str = "silu",
              r: float = 1.12, zorder: int = 6) -> None:
    bg = KIMI_SILU_BG if kind == "silu" else KIMI_SIG_BG
    fg = KIMI_SILU_FG if kind == "silu" else KIMI_SIG_FG
    circ = mpatches.Circle((cx, cy), r, facecolor=bg, edgecolor=KIMI_INK,
                           linewidth=0.9, zorder=zorder)
    ax.add_patch(circ)
    xs = np.linspace(-0.62, 0.62, 24)
    if kind == "silu":
        ys = 0.55 * xs / (1.0 + np.exp(-3.4 * xs)) + 0.14 * xs - 0.12
    else:
        ys = 0.95 / (1.0 + np.exp(-5.0 * xs)) - 0.475
    ax.plot(cx + xs * r, cy + ys * r, color=fg, lw=1.05, zorder=zorder + 1)


def _kimi_trapezoid(ax: plt.Axes, cx: float, y_bot: float, y_top: float,
                    w_bot: float, w_top: float, fc: str, lw: float = 0.95,
                    zorder: int = 4) -> None:
    pts = [
        (cx - w_bot / 2, y_bot),
        (cx + w_bot / 2, y_bot),
        (cx + w_top / 2, y_top),
        (cx - w_top / 2, y_top),
    ]
    poly = mpatches.Polygon(pts, closed=True, facecolor=fc, edgecolor=KIMI_INK,
                            linewidth=lw, joinstyle="round", zorder=zorder)
    ax.add_patch(poly)


def _kimi_rounded_path(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    radius: float = 1.3,
    lw: float = 1.0,
    ls: str = "-",
    arrow: bool = False,
    head_len: float = 1.45,
    head_w: float = 1.10,
    zorder: int = 3,
) -> None:
    """Draw a crisp orthogonal/polyline path with smooth rounded corners & optional arrowhead."""
    arr = [np.array(p, dtype=float) for p in pts]
    if len(arr) < 2:
        return
    verts: list[tuple[float, float]] = [tuple(arr[0])]
    codes: list[int] = [mpath.Path.MOVETO]

    for i in range(1, len(arr) - 1):
        p_prev, p_curr, p_next = arr[i - 1], arr[i], arr[i + 1]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        l1 = float(np.linalg.norm(v1))
        l2 = float(np.linalg.norm(v2))
        r = min(radius, l1 * 0.45, l2 * 0.45)
        p_in = p_curr + (v1 / l1) * r
        p_out = p_curr + (v2 / l2) * r
        verts.append(tuple(p_in))
        codes.append(mpath.Path.LINETO)
        verts.append(tuple(p_curr))
        codes.append(mpath.Path.CURVE3)
        verts.append(tuple(p_out))
        codes.append(mpath.Path.CURVE3)

    end_pt = arr[-1]
    prev_pt = arr[-2]
    if arrow:
        v_end = end_pt - prev_pt
        l_end = float(np.linalg.norm(v_end))
        u = v_end / max(l_end, 1e-9)
        shaft_end = end_pt - u * (head_len * 0.72)
        verts.append(tuple(shaft_end))
        codes.append(mpath.Path.LINETO)
        # Filled crisp triangular arrowhead
        perp = np.array([-u[1], u[0]])
        base = end_pt - u * head_len
        tri = mpatches.Polygon(
            [tuple(end_pt), tuple(base + perp * (head_w / 2)), tuple(base - perp * (head_w / 2))],
            closed=True, facecolor=KIMI_INK, edgecolor=KIMI_INK, linewidth=0.3, zorder=zorder + 2,
        )
        ax.add_patch(tri)
    else:
        verts.append(tuple(end_pt))
        codes.append(mpath.Path.LINETO)

    path = mpath.Path(verts, codes)
    patch = mpatches.PathPatch(
        path, facecolor="none", edgecolor=KIMI_INK, linewidth=lw, linestyle=ls,
        capstyle="round", joinstyle="round", zorder=zorder,
    )
    ax.add_patch(patch)


def _kimi_arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float,
                lw: float = 1.0, ls: str = "-", zorder: int = 3) -> None:
    _kimi_rounded_path(ax, [(x0, y0), (x1, y1)], radius=0.0, lw=lw, ls=ls,
                       arrow=True, zorder=zorder)


def plot_system_schemas() -> Path:
    """Authentic Kimi-Linear / DeepSeek classic arXiv bottom-to-top circuit diagram."""
    fig, ax = plt.subplots(figsize=(9.4, 8.8))
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 96)
    ax.set_aspect("equal")
    ax.axis("off")

    # =========================================================================
    # LEFT COLUMN: Hybrid Block Stack (Bottom 3x SHRF-Omega v4 -> Top 1x GQA)
    # =========================================================================
    cx = 21.0
    res_x = 11.4

    # Bottom outer container (3x SHRF-Omega v4 + MoE)
    bot_frame = mpatches.FancyBboxPatch(
        (8.8, 7.0), 24.4, 38.5,
        boxstyle="round,pad=0.0,rounding_size=2.4",
        facecolor=KIMI_BG, edgecolor=KIMI_INK, linewidth=1.15, zorder=1,
    )
    ax.add_patch(bot_frame)
    ax.text(5.4, 26.2, r"$3\times$", ha="center", va="center", fontsize=11.0, color=KIMI_INK)

    # Bottom entry spine + Residual 1
    _kimi_arrow(ax, cx, 2.0, cx, 12.0)
    _kimi_rounded_path(ax, [(cx, 9.6), (res_x, 9.6), (res_x, 24.5), (cx - 1.15, 24.5)],
                       radius=1.35, arrow=False)
    _kimi_box(ax, cx, 13.7, 14.8, 3.3, "Norm", KIMI_NORM, fontsize=9.2)
    _kimi_arrow(ax, cx, 15.35, cx, 17.7)
    _kimi_box(ax, cx, 19.9, 14.8, 4.3, "SHRF-Omega v4", KIMI_DELTA, fontsize=9.0)
    _kimi_arrow(ax, cx, 22.05, cx, 23.35)
    _kimi_op(ax, cx, 24.5, kind="plus")

    # Residual 2 + MoE / SwiGLU
    _kimi_arrow(ax, cx, 25.65, cx, 28.8)
    _kimi_rounded_path(ax, [(cx, 27.1), (res_x, 27.1), (res_x, 41.6), (cx - 1.15, 41.6)],
                       radius=1.35, arrow=False)
    _kimi_box(ax, cx, 30.5, 14.8, 3.3, "Norm", KIMI_NORM, fontsize=9.2)
    _kimi_arrow(ax, cx, 32.15, cx, 34.5)
    _kimi_box(ax, cx, 36.7, 14.8, 4.3, "MoE / SwiGLU", KIMI_MOE, fontsize=9.0)
    _kimi_arrow(ax, cx, 38.85, cx, 40.45)
    _kimi_op(ax, cx, 41.6, kind="plus")

    # Spine connecting bottom stack to top stack
    _kimi_arrow(ax, cx, 42.75, cx, 55.8)

    # Top outer container (1x GQA FlashDecode + MoE)
    top_frame = mpatches.FancyBboxPatch(
        (8.8, 50.8), 24.4, 38.5,
        boxstyle="round,pad=0.0,rounding_size=2.4",
        facecolor=KIMI_BG, edgecolor=KIMI_INK, linewidth=1.15, zorder=1,
    )
    ax.add_patch(top_frame)
    ax.text(5.4, 70.0, r"$1\times$", ha="center", va="center", fontsize=11.0, color=KIMI_INK)

    # Residual 3 + GQA (FlashDecode)
    _kimi_rounded_path(ax, [(cx, 53.4), (res_x, 53.4), (res_x, 68.3), (cx - 1.15, 68.3)],
                       radius=1.35, arrow=False)
    _kimi_box(ax, cx, 57.5, 14.8, 3.3, "Norm", KIMI_NORM, fontsize=9.2)
    _kimi_arrow(ax, cx, 59.15, cx, 61.5)
    _kimi_box(ax, cx, 63.7, 14.8, 4.3, "GQA (FlashDec)", KIMI_ATTN, fontsize=8.8)
    _kimi_arrow(ax, cx, 65.85, cx, 67.15)
    _kimi_op(ax, cx, 68.3, kind="plus")

    # Residual 4 + MoE
    _kimi_arrow(ax, cx, 69.45, cx, 72.6)
    _kimi_rounded_path(ax, [(cx, 70.9), (res_x, 70.9), (res_x, 85.4), (cx - 1.15, 85.4)],
                       radius=1.35, arrow=False)
    _kimi_box(ax, cx, 74.3, 14.8, 3.3, "Norm", KIMI_NORM, fontsize=9.2)
    _kimi_arrow(ax, cx, 75.95, cx, 78.3)
    _kimi_box(ax, cx, 80.5, 14.8, 4.3, "MoE", KIMI_MOE, fontsize=9.2)
    _kimi_arrow(ax, cx, 82.65, cx, 84.25)
    _kimi_op(ax, cx, 85.4, kind="plus")

    # Top exit arrow
    _kimi_arrow(ax, cx, 86.55, cx, 93.8)

    # =========================================================================
    # DASHED CALLOUT ARROWS (Left Stack -> Right Zoomed Circuit Frames)
    # =========================================================================
    _kimi_rounded_path(
        ax, [(28.4, 80.5), (37.8, 80.5), (37.8, 71.5), (43.0, 71.5)],
        radius=1.6, lw=1.05, ls=(0, (3.2, 2.2)), arrow=True, zorder=5,
    )
    _kimi_rounded_path(
        ax, [(28.4, 19.9), (37.8, 19.9), (37.8, 25.5), (43.0, 25.5)],
        radius=1.6, lw=1.05, ls=(0, (3.2, 2.2)), arrow=True, zorder=5,
    )

    # =========================================================================
    # TOP-RIGHT ZOOM FRAME: Aux-Loss-Free Routed Slots / MoE & Post-Bwd Hook
    # =========================================================================
    tr_frame = mpatches.FancyBboxPatch(
        (43.8, 54.0), 52.2, 35.3,
        boxstyle="round,pad=0.0,rounding_size=2.4",
        facecolor=KIMI_BG, edgecolor=KIMI_INK, linewidth=1.15, zorder=1,
    )
    ax.add_patch(tr_frame)

    # Top-right compact legend (exact Kimi style)
    _kimi_box(ax, 78.8, 86.4, 2.7, 2.7, "", KIMI_SHARED, lw=0.9, rounding=0.7)
    ax.text(81.0, 86.4, "Shared / Semantic", ha="left", va="center", fontsize=8.4, color=KIMI_INK)
    _kimi_box(ax, 78.8, 82.6, 2.7, 2.7, "", KIMI_ROUTED, lw=0.9, rounding=0.7)
    ax.text(81.0, 82.6, "Routed Slot / Expert", ha="left", va="center", fontsize=8.4, color=KIMI_INK)

    # Entry spine & shared branch
    r_cx = 69.0
    _kimi_arrow(ax, r_cx, 50.8, r_cx, 60.4)
    _kimi_rounded_path(ax, [(r_cx, 57.5), (49.4, 57.5), (49.4, 68.5)], radius=1.6)
    _kimi_rounded_path(ax, [(r_cx, 57.5), (56.8, 57.5), (56.8, 68.5)], radius=1.6)

    # Router + mini orange histogram
    _kimi_box(ax, r_cx, 62.0, 7.6, 3.1, "Router", KIMI_NORM, fontsize=8.8)
    hx0 = 74.6
    hy0 = 60.5
    bar_hs = [1.0, 2.4, 1.4, 3.3]
    for i, bh in enumerate(bar_hs):
        rect = mpatches.Rectangle(
            (hx0 + i * 1.05, hy0), 0.90, bh,
            facecolor=KIMI_BAR, edgecolor=KIMI_INK, linewidth=0.75, zorder=5,
        )
        ax.add_patch(rect)
    ax.plot([hx0 - 0.35, hx0 + 4.35], [hy0, hy0], color=KIMI_INK, lw=0.85, zorder=5)

    # Shared expert / semantic slots: 1 ... N_s
    _kimi_box(ax, 49.4, 70.8, 4.5, 4.5, "1", KIMI_SHARED, fontsize=9.2, rounding=0.95)
    ax.text(53.1, 70.8, r"$\cdots$", ha="center", va="center", fontsize=10.5, color="#888888")
    _kimi_box(ax, 56.8, 70.8, 4.5, 4.5, r"$N_s$", KIMI_SHARED, fontsize=9.2, rounding=0.95)

    # Routed experts / associative slots: 1, 2, 3 ... N_r
    _kimi_box(ax, 65.2, 70.8, 4.5, 4.5, "1", KIMI_ROUTED, fontsize=9.2, rounding=0.95)
    _kimi_box(ax, 71.5, 70.8, 4.5, 4.5, "2", KIMI_ROUTED, fontsize=9.2, rounding=0.95)
    _kimi_box(ax, 77.8, 70.8, 4.5, 4.5, "3", KIMI_ROUTED, fontsize=9.2, rounding=0.95)
    ax.text(81.55, 70.8, r"$\cdots$", ha="center", va="center", fontsize=10.5, color="#888888")
    _kimi_box(ax, 85.3, 70.8, 4.5, 4.5, r"$N_r$", KIMI_ROUTED, fontsize=9.2, rounding=0.95)

    # Solid routed connections out of Router top -> selected experts 2 & N_r
    _kimi_rounded_path(ax, [(r_cx, 63.55), (r_cx, 65.5), (71.5, 65.5), (71.5, 68.5)], radius=1.1)
    _kimi_rounded_path(ax, [(r_cx, 63.55), (r_cx, 65.5), (85.3, 65.5), (85.3, 68.5)], radius=1.1)

    # Gating circles above 2 & N_r + dashed score lines from orange histogram
    _kimi_op(ax, 71.5, 78.2, kind="times", r=1.08)
    _kimi_op(ax, 85.3, 78.2, kind="times", r=1.08)
    ax.plot([71.5, 71.5], [73.05, 77.12], color=KIMI_INK, lw=1.0, zorder=3)
    ax.plot([85.3, 85.3], [73.05, 77.12], color=KIMI_INK, lw=1.0, zorder=3)
    _kimi_rounded_path(
        ax, [(hx0 + 1.5, hy0 + 2.4), (hx0 + 1.5, 66.8), (74.65, 66.8), (74.65, 78.2), (72.58, 78.2)],
        radius=0.85, lw=0.9, ls=(0, (3.0, 2.0)), zorder=3,
    )
    _kimi_rounded_path(
        ax, [(hx0 + 3.6, hy0 + 3.3), (hx0 + 3.6, 66.8), (81.55, 66.8), (81.55, 78.2), (84.22, 78.2)],
        radius=0.85, lw=0.9, ls=(0, (3.0, 2.0)), zorder=3,
    )

    # Convergence to top sum node + exit arrow
    merge_x, merge_y = 69.0, 84.5
    _kimi_op(ax, merge_x, merge_y, kind="plus", r=1.12)
    ax.plot([49.4, merge_x - 0.85], [73.05, merge_y - 0.65], color=KIMI_INK, lw=1.0, zorder=3)
    ax.plot([56.8, merge_x - 0.60], [73.05, merge_y - 0.85], color=KIMI_INK, lw=1.0, zorder=3)
    ax.plot([71.5, merge_x + 0.35], [79.28, merge_y - 0.95], color=KIMI_INK, lw=1.0, zorder=3)
    ax.plot([85.3, merge_x + 0.95], [79.28, merge_y - 0.55], color=KIMI_INK, lw=1.0, zorder=3)
    _kimi_arrow(ax, merge_x, merge_y + 1.12, merge_x, 92.8)

    # Wave-4 Checkpoint/DDP-safe Post-Backward Callback feedback loop (clean & understated)
    _kimi_rounded_path(
        ax, [(hx0 + 4.35, 61.7), (93.2, 61.7), (93.2, 57.5), (71.4, 57.5), (71.4, 60.4)],
        radius=1.2, lw=0.85, ls=(0, (2.6, 2.0)), arrow=True, head_len=1.2, head_w=0.9, zorder=4,
    )
    ax.text(83.2, 55.6, "Post-Bwd Callback + AllReduce", ha="center", va="center",
            fontsize=7.5, style="italic", color=KIMI_INK, zorder=5)

    # =========================================================================
    # BOTTOM-RIGHT ZOOM FRAME: SHRF-Omega v4 Internal Circuit
    # =========================================================================
    br_frame = mpatches.FancyBboxPatch(
        (43.8, 4.0), 52.2, 44.5,
        boxstyle="round,pad=0.0,rounding_size=2.4",
        facecolor=KIMI_BG, edgecolor=KIMI_INK, linewidth=1.15, zorder=1,
    )
    ax.add_patch(br_frame)

    # Five bottom-to-top projection lanes
    x_qk, x_v, x_a, x_b, x_g = 52.8, 62.6, 72.2, 80.5, 89.0
    bus_y = 6.7
    entry_x = 69.0

    # Bottom entry & smooth bus fanout
    ax.plot([entry_x, entry_x], [1.2, bus_y], color=KIMI_INK, lw=1.0, zorder=3)
    for lx in (x_qk, x_v, x_a, x_b, x_g):
        _kimi_rounded_path(ax, [(entry_x, bus_y), (lx, bus_y), (lx, 9.6)], radius=1.25)

    # Lane 1 (q, k): stacked Linear -> Conv -> SiLU -> L2
    _kimi_box(ax, x_qk, 11.1, 7.6, 3.0, "Linear", KIMI_PROJ, fontsize=8.4, shadow=True)
    ax.plot([x_qk, x_qk], [12.6, 14.3], color=KIMI_INK, lw=1.0, zorder=3)
    _kimi_box(ax, x_qk, 15.8, 6.6, 3.0, "Conv", KIMI_ROUTED, fontsize=8.4, shadow=True)
    ax.plot([x_qk, x_qk], [17.3, 18.7], color=KIMI_INK, lw=1.0, zorder=3)
    _kimi_act(ax, x_qk, 19.8, kind="silu", r=1.08)
    ax.plot([x_qk, x_qk], [20.88, 22.0], color=KIMI_INK, lw=1.0, zorder=3)
    _kimi_box(ax, x_qk, 23.4, 5.8, 2.8, "L2", KIMI_ROUTED, fontsize=8.4, shadow=True)
    _kimi_arrow(ax, x_qk, 24.8, x_qk, 27.6)
    ax.text(x_qk - 2.6, 26.4, r"$q,k$", ha="center", va="center", fontsize=8.0, color=KIMI_INK)

    # Lane 2 (v): Linear -> Conv -> SiLU
    _kimi_box(ax, x_v, 11.1, 7.6, 3.0, "Linear", KIMI_PROJ, fontsize=8.4)
    ax.plot([x_v, x_v], [12.6, 14.3], color=KIMI_INK, lw=1.0, zorder=3)
    _kimi_box(ax, x_v, 15.8, 6.6, 3.0, "Conv", KIMI_ROUTED, fontsize=8.4)
    ax.plot([x_v, x_v], [17.3, 18.7], color=KIMI_INK, lw=1.0, zorder=3)
    _kimi_act(ax, x_v, 19.8, kind="silu", r=1.08)
    _kimi_arrow(ax, x_v, 20.88, x_v, 27.6)
    ax.text(x_v - 1.5, 26.2, r"$v$", ha="center", va="center", fontsize=8.2, color=KIMI_INK)

    # Lane 3 (pair-tied log-decay alpha): bowtie trapezoid -> rose sigmoid/exp
    _kimi_trapezoid(ax, x_a, 9.6, 12.1, 6.4, 2.5, KIMI_PROJ)
    _kimi_trapezoid(ax, x_a, 12.45, 14.95, 2.5, 6.4, KIMI_PROJ)
    ax.plot([x_a, x_a], [14.95, 18.7], color=KIMI_INK, lw=1.0, zorder=3)
    _kimi_act(ax, x_a, 19.8, kind="sigmoid", r=1.08)
    _kimi_arrow(ax, x_a, 20.88, x_a, 27.6)
    ax.text(x_a - 1.6, 26.2, r"$\alpha$", ha="center", va="center", fontsize=8.4, color=KIMI_INK)

    # Lane 4 (learning rate beta & surprise): funnel trapezoid -> rose sigmoid
    _kimi_trapezoid(ax, x_b, 9.6, 12.4, 6.2, 2.2, KIMI_PROJ)
    ax.plot([x_b, x_b], [12.4, 18.7], color=KIMI_INK, lw=1.0, zorder=3)
    _kimi_act(ax, x_b, 19.8, kind="sigmoid", r=1.08)
    _kimi_arrow(ax, x_b, 20.88, x_b, 27.6)
    ax.text(x_b - 1.6, 26.2, r"$\beta$", ha="center", va="center", fontsize=8.4, color=KIMI_INK)

    # Lane 5 (output gate g): green bowtie trapezoid -> act -> right bypass to otimes
    _kimi_trapezoid(ax, x_g, 9.6, 12.1, 6.4, 2.5, KIMI_PROJ_GREEN)
    _kimi_trapezoid(ax, x_g, 12.45, 14.95, 2.5, 6.4, KIMI_PROJ_GREEN)
    ax.plot([x_g, x_g], [14.95, 18.7], color=KIMI_INK, lw=1.0, zorder=3)
    _kimi_act(ax, x_g, 19.8, kind="sigmoid", r=1.08)

    # Wide SHRF-Omega v4 core -> Norm -> otimes -> Linear -> exit
    core_cx = 67.2
    _kimi_box(
        ax, core_cx, 29.9, 34.0, 4.5,
        "SHRF-Omega v4 (DeltaProduct / FP64 WY)", KIMI_DELTA, fontsize=8.8, rounding=1.1,
    )
    _kimi_arrow(ax, core_cx, 32.15, core_cx, 34.3)
    _kimi_box(ax, core_cx, 35.9, 14.6, 3.1, "Norm", KIMI_NORM, fontsize=9.0)
    ax.plot([core_cx, core_cx], [37.45, 39.2], color=KIMI_INK, lw=1.0, zorder=3)
    _kimi_op(ax, core_cx, 40.3, kind="times", r=1.08)
    _kimi_rounded_path(
        ax, [(x_g, 20.88), (x_g, 40.3), (core_cx + 1.08, 40.3)],
        radius=1.5, lw=1.0, arrow=False, zorder=3,
    )
    ax.plot([core_cx, core_cx], [41.38, 43.1], color=KIMI_INK, lw=1.0, zorder=3)
    _kimi_box(ax, core_cx, 44.7, 14.6, 3.2, "Linear", KIMI_SHARED, fontsize=9.0)
    _kimi_arrow(ax, core_cx, 46.3, core_cx, 51.6)

    out = ASSETS / "wave4-system-schemas.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def main() -> None:
    _apply_academic_style()
    ASSETS.mkdir(parents=True, exist_ok=True)
    generated = [
        plot_decode_speedups(),
        plot_layer_training_scaling(),
        plot_numerical_hardening(),
        plot_rust_ecosystem(),
        plot_system_schemas(),
    ]
    for path in generated:
        print(f"Generated {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
