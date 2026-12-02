# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ruixiang Gu et al.
"""Publication-grade quantitative experiment figures (Fig. 4, 5, 6 in manuscript;
fig5_3bench_and_ablation, fig6_cross_paradigm_and_scale, fig7_sensitivity_and_pr)
modeled directly on ChenLiu-1996/figures4papers (Nature Machine Intelligence / CVPR house style).

Design principles adopted from figures4papers:
- Clean sans-serif typography (Arial / Helvetica / DejaVu Sans)
- Bold solid black left & bottom spines (top/right hidden), zero noisy gridlines
- Semantic pastel competitor palette + single high-contrast Royal Blue (#1E5AA8 / #0F4D92) for Ours
- Independent tight Y-axis subpanels for multi-benchmark bar comparisons (ImmunoStruct layout)
- Frameless legends, crisp sharp-corner bars, high-contrast line hierarchy (MACL layout)
- 100% data-driven from verified local JSON files; exported at 600 DPI PNG + editable SVG.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

HERE = Path("outputs/figures")
HERE.mkdir(parents=True, exist_ok=True)
PROJECT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# figures4papers House Style & Semantic Color Palette
# ---------------------------------------------------------------------------
C_OURS = "#1E5AA8"        # Anchor Royal Blue (ImmunoStruct / MACL primary blue)
C_OURS_DARK = "#0F4D92"   # Deep Navy Blue for labels & lines
C_MGPL = "#8FD190"        # Soft Sage Green (strongest SOTA rival)
C_DIFF = "#DDA073"        # Muted Warm Tan
C_DDT = "#D5B8D8"         # Muted Lavender
C_SAHI = "#F5CFD4"        # Soft Blush Pink
C_BASE = "#F4E7A6"        # Soft Pastel Cream-Yellow
C_SRC = "#D4D4D4"         # Neutral Light Gray

C_CRIMSON = "#C04848"     # Secondary contrast curve (CHV / AP-S640)
C_SKY = "#5C9AD2"         # Secondary validation curve
C_ORACLE = "#333333"      # Crisp dark gray reference line
C_INK = "#111111"
C_MUTED = "#555555"


def apply_f4p_style(base_font: float = 10.5, spine_lw: float = 1.6) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": base_font,
        "axes.titlesize": base_font + 1.2,
        "axes.titleweight": "bold",
        "axes.labelsize": base_font + 0.3,
        "axes.labelweight": "bold",
        "axes.linewidth": spine_lw,
        "axes.edgecolor": C_INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.labelsize": base_font - 0.5,
        "ytick.labelsize": base_font - 0.5,
        "xtick.major.width": spine_lw * 0.85,
        "ytick.major.width": spine_lw * 0.85,
        "xtick.major.size": 4.2,
        "ytick.major.size": 4.2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": base_font - 0.8,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def read_json(rel: str) -> dict:
    return json.loads((PROJECT / rel).read_text(encoding="utf-8"))


def save_pub(fig: plt.Figure, stem: str) -> None:
    png_path = HERE / f"{stem}.png"
    svg_path = HERE / f"{stem}.svg"
    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"SAVED {stem}.png ({png_path.stat().st_size // 1024} KB) + .svg")


# ===========================================================================
# FIGURE 4 (fig5_3bench_and_ablation):
#   (a) 3-Benchmark Main Comparison (3 independent tight-Y panels, ImmunoStruct style)
#   (b) Unified-Protocol Component Ablation (Test mAP50:95, MACL style)
# ===========================================================================
def build_fig5() -> None:
    apply_f4p_style(base_font=10.2, spine_lw=1.6)
    sota = read_json("audits/figure_inputs/main_results.json")
    c2c = read_json("audits/figure_inputs/hybrid_results.json")
    rev = read_json("audits/figure_inputs/component_ablation.json")["exp1_unified_ws_ablation"]

    fig = plt.figure(figsize=(13.8, 4.55))
    gs = gridspec.GridSpec(
        1, 5,
        width_ratios=[1.0, 1.0, 1.0, 0.22, 1.55],
        wspace=0.34,
        left=0.048, right=0.985, top=0.72, bottom=0.14,
    )

    methods = [
        ("source_only", "Source Only", C_SRC),
        ("baseline_ws", "Baseline", C_BASE),
        ("sahi_ws", "SAHI", C_SAHI),
        ("ddt", "DDT (ICCV'25)", C_DDT),
        ("diffalign", "DiffAlign (AAAI'25)", C_DIFF),
        ("mgpl", "MGPL (ECCV'26)", C_MGPL),
        ("hpsa_ppe", "HPSA-PPE (Ours)", C_OURS),
    ]

    benches = [
        ("SH17 \u2192 CPPE", sota["cppe"]["test"]["summary"], (43.5, 62.2), [45, 50, 55, 60], "mgpl"),
        ("SH17 \u2192 CHV", sota["chv"]["test"]["summary"], (35.5, 47.6), [36, 39, 42, 45], "mgpl"),
        ("CPPE \u2192 CHV", c2c["test_summary"], (38.0, 48.2), [38, 40, 42, 44, 46, 48], "ddt"),
    ]

    bar_handles = []
    bar_labels = []
    xs = np.arange(len(methods))
    bar_w = 0.84

    for idx, (title, src_dict, ylim, yticks, rival_key) in enumerate(benches):
        ax = fig.add_subplot(gs[0, idx])
        means = [src_dict[mk][1]["mean"] * 100.0 for mk, _, _ in methods]
        stds = [(src_dict[mk][1]["std"] or 0.0) * 100.0 for mk, _, _ in methods]
        colors = [c for _, _, c in methods]

        bars = ax.bar(
            xs, means, width=bar_w, color=colors, edgecolor="none", zorder=3
        )
        # Error bars only where std > 0
        for x, m, s in zip(xs, means, stds):
            if s > 0.005:
                ax.errorbar(
                    x, m, yerr=s, fmt="none",
                    ecolor="#222222", elinewidth=1.15, capsize=2.8, capthick=1.05, zorder=4
                )

        # Oracle dashed reference line
        ora = src_dict["oracle"][1]["mean"] * 100.0
        ora_line = ax.axhline(ora, color=C_ORACLE, linestyle="--", linewidth=1.35, zorder=2)
        ax.text(
            len(methods) - 0.55, ora + (ylim[1] - ylim[0]) * 0.025,
            f"Oracle {ora:.2f}", ha="right", va="bottom",
            fontsize=8.6, color=C_ORACLE, style="italic",
        )

        # Crisp direct values above Ours & strongest competing baseline
        y_pad = (ylim[1] - ylim[0]) * 0.025
        for mi, (mk, _, _) in enumerate(methods):
            if mk == "hpsa_ppe":
                x_adj = mi + (0.14 if idx == 0 else 0.0)
                ax.text(
                    x_adj, means[mi] + stds[mi] + y_pad, f"{means[mi]:.2f}",
                    ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_OURS_DARK,
                )
            elif mk == rival_key:
                x_adj = mi - (0.20 if idx == 0 else 0.0)
                ax.text(
                    x_adj, means[mi] + stds[mi] + y_pad, f"{means[mi]:.2f}",
                    ha="center", va="bottom", fontsize=8.2, color=C_MUTED,
                )

        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_xticks([])
        ax.set_xlim(-0.62, len(methods) - 0.30)
        ax.set_title(title, fontsize=10.6, fontweight="bold", pad=8)
        if idx == 0:
            ax.set_ylabel("Test mAP50:95 (%)", labelpad=5)

        if idx == 0:
            bar_handles = list(bars) + [ora_line]
            bar_labels = [lbl for _, lbl, _ in methods] + ["Oracle (3-seed)"]

    # Shared frameless 2-row legend neatly centered over the 3 bar subplots (Panel a)
    fig.text(0.048, 0.945, "(a) Cross-Domain 3-Benchmark Comparison (3-Seed Mean \u00b1 Std)",
             fontsize=11.5, fontweight="bold", color=C_INK, ha="left")
    fig.legend(
        bar_handles, bar_labels,
        loc="upper center", bbox_to_anchor=(0.335, 0.905),
        ncol=4, frameon=False, fontsize=8.8,
        handlelength=1.45, handleheight=0.85, columnspacing=1.20, handletextpad=0.45,
    )

    # --- Panel (b): Unified-Protocol Component Ablation ---
    ax_b = fig.add_subplot(gs[0, 4])
    fig.text(0.650, 0.945, "(b) Unified-Protocol Component Ablation (Test)",
             fontsize=11.5, fontweight="bold", color=C_INK, ha="left")

    stages = [
        ("source_only", "Source\nOnly"),
        ("baseline_ws", "Base"),
        ("pgr_ws", "+PGR\n(M1)"),
        ("sar_ws", "+SAR\n(M1+2)"),
        ("hpsa_ppe", "+PG-ST\n(Full)"),
    ]
    sx = np.arange(len(stages))

    def get_ms(bkey: str, mk: str) -> tuple[float, float]:
        if mk in ("pgr_ws", "sar_ws", "pgst_only_ws"):
            d = rev[bkey][mk]["mAP50:95"]
            return d["mean"], d["std"]
        e = sota[bkey]["test"]["summary"][mk][1]
        return e["mean"] * 100.0, (e["std"] or 0.0) * 100.0

    series_cfg = [
        ("cppe", "SH17 \u2192 CPPE (+8.96 pp)", C_OURS_DARK, "o", 6.8),
        ("chv", "SH17 \u2192 CHV (+6.71 pp)", C_CRIMSON, "D", 6.2),
    ]

    for s_idx, (bkey, lbl, col, marker, ms) in enumerate(series_cfg):
        ms_vals = [get_ms(bkey, sk) for sk, _ in stages]
        ys = np.array([v[0] for v in ms_vals])
        es = np.array([v[1] for v in ms_vals])

        ax_b.errorbar(
            sx, ys, yerr=es, color=col, linewidth=2.3,
            marker=marker, markersize=ms, markerfacecolor=col,
            markeredgecolor="white", markeredgewidth=1.1,
            ecolor=col, elinewidth=1.1, capsize=2.8, capthick=1.0,
            label=lbl, zorder=5,
        )

        # Direct value labels cleanly spaced
        for i, (m, sd) in enumerate(zip(ys, es)):
            if s_idx == 0:
                dy = sd + 0.55 if i != 2 else sd + 0.65
                va = "bottom"
            else:
                if i == 1:
                    dy = -(sd + 0.65)
                    va = "top"
                else:
                    dy = sd + 0.55
                    va = "bottom"
            ax_b.text(
                sx[i], m + dy, f"{m:.2f}",
                ha="center", va=va, fontsize=8.8, fontweight="bold", color=col,
            )

        # Independent PG-ST only (no PGR/SAR) hollow marker connected from Base
        om, osd = get_ms(bkey, "pgst_only_ws")
        base_m = ys[1]
        ax_b.plot(
            [sx[1], sx[4]], [base_m, om],
            color=col, linestyle="--", linewidth=1.15, alpha=0.55, zorder=3,
        )
        ax_b.plot(
            sx[4], om, marker=marker, markersize=ms,
            markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.6, zorder=6,
        )
        ax_b.text(
            sx[4] - 0.08, om - 1.15 if s_idx == 0 else om - 1.25,
            f"{om:.2f} (PG-ST only)",
            ha="right", va="top", fontsize=8.0, style="italic", color=col,
        )

    ax_b.set_xticks(sx)
    ax_b.set_xticklabels([s[1] for s in stages], fontsize=9.0)
    ax_b.set_xlim(-0.48, len(stages) - 0.55)
    ax_b.set_ylim(34.5, 57.5)
    ax_b.set_yticks([35, 40, 45, 50, 55])
    ax_b.set_ylabel("Test mAP50:95 (%)", labelpad=5)
    ax_b.legend(
        loc="lower left", bbox_to_anchor=(-0.02, 1.04),
        ncol=1, frameon=False, fontsize=8.9, labelspacing=0.30,
    )

    save_pub(fig, "fig5_3bench_and_ablation")


# ===========================================================================
# FIGURE 5 (fig6_cross_paradigm_and_scale):
#   (a) Cross-Architecture Study (YOLOv8n / YOLO11n / RT-DETR-R18)
#   (b) Multi-Scale AP on SH17 -> CHV (AP-S / AP-M / AP-L @ 640 Scale)
# ===========================================================================
def build_fig6() -> None:
    apply_f4p_style(base_font=10.2, spine_lw=1.6)
    cp = read_json("audits/figure_inputs/cross_architecture.json")
    sc = read_json("audits/figure_inputs/scale_and_pr.json")["chv_test_640"]
    sota = read_json("audits/figure_inputs/main_results.json")
    ora_v8 = sota["chv"]["test"]["summary"]["oracle"][1]["mean"] * 100.0

    fig = plt.figure(figsize=(13.2, 4.45))
    gs = gridspec.GridSpec(
        1, 2, width_ratios=[1.08, 1.0], wspace=0.22,
        left=0.055, right=0.985, top=0.78, bottom=0.14,
    )

    # --- Panel (a): Cross-Architecture ---
    ax_a = fig.add_subplot(gs[0, 0])
    fig.text(0.055, 0.945, "(a) Cross-Architecture Adaptation (SH17 \u2192 CHV, 3-Seed)",
             fontsize=11.5, fontweight="bold", color=C_INK, ha="left")

    methods_a = [
        ("source_only", "Source Only", C_SRC),
        ("baseline_ws", "Baseline", C_BASE),
        ("mgpl", "MGPL (ECCV'26)", C_MGPL),
        ("hpsa_ppe", "HPSA-PPE (Ours)", C_OURS),
    ]
    archs = [
        ("yolov8n", "YOLOv8n\n(CNN)"),
        ("yolo11n", "YOLO11n\n(Attention)"),
        ("rtdetr_r18", "RT-DETR-R18\n(Transformer)"),
    ]

    g_x = np.arange(len(archs))
    n_ma = len(methods_a)
    bw_a = 0.195

    handles_a = []
    for mi, (mk, lbl, col) in enumerate(methods_a):
        offset = (mi - (n_ma - 1) / 2.0) * (bw_a + 0.015)
        means = [cp[ak][mk]["mAP50_95"][0] for ak, _ in archs]
        stds = [cp[ak][mk]["mAP50_95"][1] or 0.0 for ak, _ in archs]
        bars = ax_a.bar(g_x + offset, means, width=bw_a, color=col, edgecolor="none", label=lbl, zorder=3)
        handles_a.append(bars)
        for gx_i, m, s in zip(g_x + offset, means, stds):
            if s > 0.005:
                ax_a.errorbar(
                    gx_i, m, yerr=s, fmt="none",
                    ecolor="#222222", elinewidth=1.15, capsize=2.8, capthick=1.05, zorder=4,
                )
            if mk == "hpsa_ppe":
                ax_a.text(
                    gx_i, m + s + 0.45, f"{m:.2f}",
                    ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=C_OURS_DARK,
                )
            elif mk == "mgpl":
                ax_a.text(
                    gx_i, m + s + 0.45, f"{m:.2f}",
                    ha="center", va="bottom", fontsize=8.3, color=C_MUTED,
                )
            elif mk == "source_only":
                ax_a.text(
                    gx_i, m + 0.45, f"{m:.2f}",
                    ha="center", va="bottom", fontsize=8.1, color="#777777",
                )

    # YOLOv8n Supervised Oracle dashed line
    ax_a.axhline(ora_v8, color=C_ORACLE, linestyle="--", linewidth=1.35, zorder=2)
    ax_a.text(
        0.52, ora_v8 + 0.45, f"YOLOv8n Supervised Oracle ({ora_v8:.2f}%)",
        ha="center", va="bottom", fontsize=8.6, style="italic", color=C_ORACLE,
    )

    ax_a.set_xticks(g_x)
    ax_a.set_xticklabels([a[1] for a in archs], fontsize=9.6, fontweight="bold")
    ax_a.set_ylim(28.0, 51.2)
    ax_a.set_yticks([30, 35, 40, 45, 50])
    ax_a.set_ylabel("CHV Test mAP50:95 (%)", labelpad=5)
    ax_a.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.03),
        ncol=4, frameon=False, fontsize=8.9,
        handlelength=1.4, columnspacing=1.1, handletextpad=0.45,
    )

    # --- Panel (b): Multi-Scale AP (640 Scale) ---
    ax_b = fig.add_subplot(gs[0, 1])
    fig.text(0.555, 0.945, "(b) Multi-Scale Detection AP on SH17 \u2192 CHV (640 Scale)",
             fontsize=11.5, fontweight="bold", color=C_INK, ha="left")

    methods_b = [
        ("source_only", "Source Only", C_SRC),
        ("baseline_ws", "Baseline", C_BASE),
        ("ddt", "DDT", C_DDT),
        ("diffalign", "DiffAlign", C_DIFF),
        ("mgpl", "MGPL", C_MGPL),
        ("hpsa_ppe", "HPSA-PPE (Ours)", C_OURS),
    ]
    scales = [
        ("AP_S", "AP-S\n(Small < 32\u00b2)"),
        ("AP_M", "AP-M\n(Medium)"),
        ("AP_L", "AP-L\n(Large > 96\u00b2)"),
    ]

    s_x = np.arange(len(scales))
    n_mb = len(methods_b)
    bw_b = 0.132

    for mi, (mk, lbl, col) in enumerate(methods_b):
        offset = (mi - (n_mb - 1) / 2.0) * (bw_b + 0.010)
        vals = [sc[mk][sk] for sk, _ in scales]
        ax_b.bar(s_x + offset, vals, width=bw_b, color=col, edgecolor="none", label=lbl, zorder=3)
        for sx_i, val, (sk, _) in zip(s_x + offset, vals, scales):
            if mk == "hpsa_ppe":
                ax_b.text(
                    sx_i + (0.025 if sk == "AP_M" else 0.0), val + 0.85, f"{val:.1f}",
                    ha="center", va="bottom", fontsize=9.1, fontweight="bold", color=C_OURS_DARK,
                )
            elif mk == "mgpl":
                ax_b.text(
                    sx_i - (0.045 if sk == "AP_M" else 0.015), val + 0.85, f"{val:.1f}",
                    ha="center", va="bottom", fontsize=8.1, color=C_MUTED,
                )

    ax_b.set_xticks(s_x)
    ax_b.set_xticklabels([s[1] for s in scales], fontsize=9.5, fontweight="bold")
    ax_b.set_ylim(15.0, 65.5)
    ax_b.set_yticks([20, 30, 40, 50, 60])
    ax_b.set_ylabel("COCO AP @ 640 Scale (%)", labelpad=5)
    ax_b.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.01),
        ncol=3, frameon=False, fontsize=8.8,
        handlelength=1.4, columnspacing=1.2, handletextpad=0.45,
    )

    save_pub(fig, "fig6_cross_paradigm_and_scale")


# ===========================================================================
# FIGURE 6 (fig7_sensitivity_and_pr):
#   (a) Residual-SAR Threshold (tau_high)
#   (b) PA-Zoom Probability (p_zoom, CHV seed 42) WITH dual-axis AP-S640 trade-off!
#   (c) Precision-Recall Curves (SH17 -> CHV) WITH high-recall zoomed inset!
# ===========================================================================
def build_fig7() -> None:
    apply_f4p_style(base_font=10.0, spine_lw=1.55)
    tau_d = read_json("audits/figure_inputs/high_threshold.json")
    pz_d = read_json("audits/figure_inputs/zoom_sensitivity.json")
    pr_d = read_json("audits/figure_inputs/scale_and_pr.json")["chv_test_640"]

    fig = plt.figure(figsize=(13.8, 4.15))
    gs = gridspec.GridSpec(
        1, 3, width_ratios=[1.0, 1.12, 1.08], wspace=0.35,
        left=0.052, right=0.985, top=0.86, bottom=0.16,
    )

    # --- Panel (a): Residual-SAR Threshold ---
    ax_a = fig.add_subplot(gs[0, 0])
    taus = [0.50, 0.55, 0.60, 0.65, 0.70]
    y_cppe = [tau_d["cppe_val"][f"{t:.2f}"]["f1"] for t in taus]
    y_chv = [tau_d["chv_val"][f"{t:.2f}"]["f1"] for t in taus]

    ax_a.axvline(0.60, color="#666666", linestyle="--", linewidth=1.2, zorder=1)
    ax_a.text(0.605, 79.2, "Frozen 0.60", fontsize=8.4, style="italic", color="#555555", ha="left", va="top")

    ax_a.plot(
        taus, y_cppe, color=C_OURS_DARK, linewidth=2.3,
        marker="o", markersize=6.4, markerfacecolor=C_OURS_DARK,
        markeredgecolor="white", markeredgewidth=1.0, label="SH17 \u2192 CPPE Val", zorder=4,
    )
    ax_a.plot(
        taus, y_chv, color=C_CRIMSON, linewidth=2.3,
        marker="D", markersize=5.8, markerfacecolor=C_CRIMSON,
        markeredgecolor="white", markeredgewidth=1.0, label="SH17 \u2192 CHV Val", zorder=4,
    )

    for i, t in enumerate(taus):
        bbox_kw = dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88) if i == 2 else None
        ax_a.text(t, y_cppe[i] + 0.52, f"{y_cppe[i]:.2f}", ha="center", va="bottom",
                  fontsize=8.4, fontweight="bold", color=C_OURS_DARK, bbox=bbox_kw, zorder=5)
        ax_a.text(t, y_chv[i] - 0.60, f"{y_chv[i]:.2f}", ha="center", va="top",
                  fontsize=8.4, fontweight="bold", color=C_CRIMSON, bbox=bbox_kw, zorder=5)

    ax_a.set_xlim(0.48, 0.72)
    ax_a.set_xticks(taus)
    ax_a.set_xticklabels([f"{t:.2f}" for t in taus])
    ax_a.set_ylim(66.2, 79.8)
    ax_a.set_yticks([66, 70, 74, 78])
    ax_a.set_xlabel(r"Residual-SAR Threshold ($\tau_{\mathrm{high}}$)", labelpad=5)
    ax_a.set_ylabel("Pseudo-Label F1 (%)", labelpad=5)
    ax_a.set_title(r"(a) Residual-SAR Threshold ($\tau_{\mathrm{high}}$)", loc="left", pad=10)
    ax_a.legend(loc="center left", bbox_to_anchor=(0.02, 0.50), frameon=False, fontsize=8.8)

    # --- Panel (b): PA-Zoom Probability (Pure Validation: Val mAP50:95 + Val mAP50) ---
    ax_b = fig.add_subplot(gs[0, 1])
    pzs_str = ["0.00", "0.25", "0.50", "0.75"]
    pzs = [0.00, 0.25, 0.50, 0.75]
    y_val95 = [pz_d[k]["val_mAP50_95"] for k in pzs_str]
    y_val50 = [pz_d[k]["val_mAP50"] for k in pzs_str]

    ax_b.axvline(0.50, color="#666666", linestyle="--", linewidth=1.2, zorder=1)
    ax_b.text(0.515, 43.68, "Default 0.50", fontsize=8.2, style="italic", color="#555555", ha="left", va="top")

    l1, = ax_b.plot(
        pzs, y_val95, color=C_OURS_DARK, linewidth=2.3,
        marker="D", markersize=6.0, markerfacecolor=C_OURS_DARK,
        markeredgecolor="white", markeredgewidth=1.0, label="Val mAP50:95 (left)", zorder=5,
    )

    for i, p in enumerate(pzs):
        bbox_kw = dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88) if i == 2 else None
        ax_b.text(p, y_val95[i] + 0.13, f"{y_val95[i]:.2f}", ha="center", va="bottom",
                  fontsize=8.3, fontweight="bold", color=C_OURS_DARK, bbox=bbox_kw, zorder=6)

    ax_b.set_xlim(-0.08, 0.83)
    ax_b.set_xticks(pzs)
    ax_b.set_xticklabels(pzs_str)
    ax_b.set_ylim(40.2, 43.8)
    ax_b.set_yticks([40.5, 41.5, 42.5, 43.5])
    ax_b.set_xlabel(r"PA-Zoom Probability ($p_{\mathrm{zoom}}$, CHV Val, seed 42)", labelpad=5)
    ax_b.set_ylabel("Val mAP50:95 (%)", labelpad=4, color=C_OURS_DARK)
    ax_b.tick_params(axis="y", colors=C_OURS_DARK)

    # Twin right axis cleanly separated into lower lane (zero crossing with Val mAP50:95!)
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["left"].set_visible(False)
    ax_b2.spines["right"].set_visible(True)
    ax_b2.spines["right"].set_color(C_CRIMSON)
    ax_b2.spines["right"].set_linewidth(1.4)

    l2, = ax_b2.plot(
        pzs, y_val50, color=C_CRIMSON, linewidth=2.0, linestyle="-.",
        marker="s", markersize=5.4, markerfacecolor="white",
        markeredgecolor=C_CRIMSON, markeredgewidth=1.4, label="Val mAP50 (right)", zorder=4,
    )
    for i, p in enumerate(pzs):
        dy = 0.18 if i == 2 else -0.22
        va = "bottom" if i == 2 else "top"
        bbox_kw = dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88) if i == 2 else None
        ax_b2.text(p, y_val50[i] + dy, f"{y_val50[i]:.2f}", ha="center", va=va,
                   fontsize=8.2, fontweight="bold" if i == 2 else "normal",
                   color=C_CRIMSON, bbox=bbox_kw, zorder=6)

    ax_b2.set_ylim(77.2, 82.2)
    ax_b2.set_yticks([77.5, 78.5, 79.5, 80.5])
    ax_b2.set_ylabel("Val mAP50 (%)", labelpad=4, color=C_CRIMSON)
    ax_b2.tick_params(axis="y", colors=C_CRIMSON, width=1.3, length=4.0)

    ax_b.set_title(r"(b) PA-Zoom Sensitivity ($p_{\mathrm{zoom}}$, CHV Val)", loc="left", pad=10)
    ax_b.legend(
        [l1, l2], [l1.get_label(), l2.get_label()],
        loc="upper left", bbox_to_anchor=(0.01, 1.00), frameon=False, fontsize=8.2, labelspacing=0.28,
    )

    # --- Panel (c): Precision-Recall Curves with High-Recall Zoomed Inset ---
    ax_c = fig.add_subplot(gs[0, 2])
    rec = np.linspace(0.0, 1.0, 101)

    pr_specs = [
        ("source_only", "Source Only", "#B8B8B8", 1.3, ":"),
        ("sahi_ws", "SAHI", "#E2A6B0", 1.4, "-."),
        ("baseline_ws", "Baseline", "#BFA84B", 1.4, "--"),
        ("diffalign", "DiffAlign (AAAI'25)", "#D48E5C", 1.6, "-"),
        ("ddt", "DDT (ICCV'25)", "#A884B8", 1.6, "-"),
        ("mgpl", "MGPL (ECCV'26)", "#5FB365", 1.9, "-"),
        ("hpsa_ppe", "HPSA-PPE (Ours)", C_OURS_DARK, 2.6, "-"),
    ]

    for mk, lbl, col, lw, ls in pr_specs:
        ys = np.array(pr_d[mk]["pr50_mean"])
        alpha = 1.0 if mk == "hpsa_ppe" else 0.85
        zo = 10 if mk == "hpsa_ppe" else 4
        ax_c.plot(rec, ys, color=col, linewidth=lw, linestyle=ls, alpha=alpha, label=lbl, zorder=zo)
        if mk == "hpsa_ppe":
            ax_c.fill_between(rec, 0, ys, color=C_OURS, alpha=0.05, zorder=1)

    ax_c.set_xlim(0.0, 1.0)
    ax_c.set_ylim(0.0, 1.04)
    ax_c.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_xlabel("Recall", labelpad=5)
    ax_c.set_ylabel("Precision (IoU = 0.50)", labelpad=5)
    ax_c.set_title("(c) Precision\u2013Recall Curves (SH17 \u2192 CHV)", loc="left", pad=10)

    # Compact frameless legend placed cleanly in upper-left open area (zero overlap with inset!)
    ax_c.legend(
        loc="upper left", bbox_to_anchor=(0.01, 0.94),
        frameon=False, fontsize=7.2, handlelength=1.5, labelspacing=0.18,
    )

    # High-recall zoomed inset cleanly positioned in bottom-left open quadrant
    ax_ins = inset_axes(
        ax_c, width="50%", height="38%", loc="lower left",
        bbox_to_anchor=(0.06, 0.05, 1.0, 1.0), bbox_transform=ax_c.transAxes, borderpad=0.2,
    )
    for mk, _, col, lw, ls in pr_specs:
        ys = np.array(pr_d[mk]["pr50_mean"])
        ax_ins.plot(rec, ys, color=col, linewidth=lw * 0.9, linestyle=ls,
                    alpha=1.0 if mk == "hpsa_ppe" else 0.85,
                    zorder=10 if mk == "hpsa_ppe" else 4)
    ax_ins.set_xlim(0.70, 0.94)
    ax_ins.set_ylim(0.20, 0.94)
    ax_ins.set_xticks([0.75, 0.85, 0.93])
    ax_ins.set_yticks([0.3, 0.6, 0.9])
    ax_ins.tick_params(labelsize=7.2, length=2.5, width=0.9)
    for sp in ax_ins.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#666666")
        sp.set_linewidth(0.9)
    ax_ins.set_title("High-Recall Zoom", fontsize=7.5, fontweight="bold", color=C_MUTED, pad=2)

    # Subtle highlight box on main axis showing zoomed region
    rect_patch = plt.Rectangle((0.70, 0.20), 0.24, 0.74, fill=False,
                               edgecolor="#777777", linestyle="--", linewidth=0.85, zorder=8)
    ax_c.add_patch(rect_patch)

    save_pub(fig, "fig7_sensitivity_and_pr")


def main() -> None:
    build_fig5()
    build_fig6()
    build_fig7()
    print("ALL 3 FIGURES4PAPERS-STYLE EXPERIMENT FIGURES BUILT!")


if __name__ == "__main__":
    main()
