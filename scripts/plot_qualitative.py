"""Publication-grade qualitative figures (Fig. 7, 8, 9 in manuscript;
fig8_qualitative_chv.png, fig9_pseudo_evolution.png, fig10_failure_cases.png)
rendered directly from raw high-resolution CHV images and verified local JSONs.

Unified visual language with figures4papers-style Fig. 4-6:
- Clean sans-serif typography (Arial / Helvetica / DejaVu Sans), zero redundant suptitle
- Compact frameless top legend strip maximizing photo real estate
- High-contrast dual-stroke boxes: Vivid Emerald-Cyan (#00D6A0) for Helmet,
  Vivid Amber-Orange (#FF6B00) for Vest (crisp even over bright yellow vests!)
- Royal Blue (#0F4D92) header + accent frame highlighting HPSA-PPE (Ours) / PG-Evo
- Clean corner TP/GT stat badges + Row 3 far-field zoomed inset callout
- Equal-height GridSpec proportions eliminating dead white margins.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

HERE = Path("outputs/figures")
PROJECT = Path(".")
CHV_ROOT = Path("datasets/chv")

CHV_RAW_MAP = {0: 0, 1: 0, 2: 0, 3: 0, 4: 1}  # 0=Helmet, 1=Vest

# Unified publication palette
C_OURS = "#0F4D92"
C_HELMET = "#00D6A0"   # Crisp emerald-cyan
C_VEST = "#FF6B00"     # Vivid amber-orange (pops sharply on bright yellow vests!)
C_TP = "#00D6A0"
C_FN = "#FF2442"       # Crisp crimson dashed
C_FP = "#FF9500"       # Vivid orange solid
C_INK = "#111111"
C_BORDER = "#CBD5E1"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def load_chv(split: str) -> dict:
    out = {}
    img_dir = CHV_ROOT / "images" / split
    lbl_dir = CHV_ROOT / "labels" / split
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        with Image.open(p) as im:
            w, h = im.size
        lbl = lbl_dir / f"{p.stem}.txt"
        rows = []
        if lbl.is_file():
            for ln in lbl.read_text(encoding="utf-8-sig").splitlines():
                if not ln.strip():
                    continue
                cid, xc, yc, bw, bh = map(float, ln.split()[:5])
                cid = int(cid)
                if cid not in CHV_RAW_MAP:
                    continue
                x1 = max(0.0, (xc - bw / 2.0) * w)
                y1 = max(0.0, (yc - bh / 2.0) * h)
                x2 = min(float(w), (xc + bw / 2.0) * w)
                y2 = min(float(h), (yc + bh / 2.0) * h)
                if x2 > x1 and y2 > y1:
                    rows.append([CHV_RAW_MAP[cid], x1, y1, x2, y2])
        remote_key = p.as_posix()
        out[remote_key] = {"local": p, "size": (w, h), "truth": rows}
    return out


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-9)


def match_predictions(preds: list, gt: list, thresh: float = 0.35):
    ps = [r for r in preds if r.get("score", 1.0) >= thresh]
    ps_sorted = sorted(ps, key=lambda x: -x.get("score", 1.0))
    used_gt = set()
    matched_flags = []
    for r in ps_sorted:
        ok = False
        for gi, g in enumerate(gt):
            if gi not in used_gt and int(g[0]) == int(r["cls"]) and iou(r["box"], g[1:5]) >= 0.50:
                used_gt.add(gi)
                ok = True
                break
        matched_flags.append(ok)
    tp = len(used_gt)
    fp = len(ps_sorted) - tp
    fn = len(gt) - tp
    return ps_sorted, matched_flags, used_gt, tp, fp, fn


def read_rgb(path: Path, max_dim: int = 1400) -> tuple[np.ndarray, float]:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    sc = min(1.0, max_dim / max(w, h))
    if sc < 1.0:
        im = im.resize((round(w * sc), round(h * sc)), Image.Resampling.LANCZOS)
    return np.array(im), sc


def draw_dual_box(ax, x1, y1, x2, y2, color, lw=1.7, ls="-", halo_color="#111111"):
    # Crisp dark outer halo makes boxes pop on bright vests, white hats, and bright sky
    ax.add_patch(patches.Rectangle(
        (x1, y1), x2 - x1, y2 - y1,
        linewidth=lw + 1.1, edgecolor=halo_color, linestyle=ls,
        facecolor="none", alpha=0.72, zorder=4,
    ))
    ax.add_patch(patches.Rectangle(
        (x1, y1), x2 - x1, y2 - y1,
        linewidth=lw, edgecolor=color, linestyle=ls,
        facecolor="none", alpha=0.98, zorder=5,
    ))


def add_badge(ax, text: str, highlight: bool = False, pos: str = "tl", fontsize: float = 7.8):
    bg = C_OURS if highlight else "#1E293B"
    alpha = 0.92 if highlight else 0.80
    if pos == "tl":
        x, y, ha, va = 0.025, 0.965, "left", "top"
    elif pos == "bl":
        x, y, ha, va = 0.025, 0.035, "left", "bottom"
    else:
        x, y, ha, va = 0.975, 0.965, "right", "top"
    ax.text(
        x, y, text, transform=ax.transAxes,
        ha=ha, va=va, fontsize=fontsize, fontweight="bold", color="white",
        bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.18", facecolor=bg, edgecolor="none", alpha=alpha),
        zorder=10,
    )


def style_tile_frame(ax, highlight: bool = False):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(C_OURS if highlight else C_BORDER)
        sp.set_linewidth(2.0 if highlight else 0.7)


# ===========================================================================
# FIGURE 7 (fig8_qualitative_chv.png): 3x5 Qualitative Detection Comparison
# ===========================================================================
def build_fig8_qualitative(chv_test: dict) -> None:
    p_src = json.loads((PROJECT / "outputs/chv_initial/source_only/test/predictions.json").read_text())
    p_sahi = json.loads((PROJECT / "outputs/benchmarks/chv/sahi_ws_seed42/test/predictions.json").read_text())
    p_mgpl = json.loads((PROJECT / "outputs/benchmarks/chv/mgpl_seed42/test/predictions.json").read_text())
    p_ours = json.loads((PROJECT / "outputs/benchmarks/chv/hpsa_ppe_seed42/test/predictions.json").read_text())

    scored = []
    for k, item in chv_test.items():
        gt = item["truth"]
        if len(gt) < 4:
            continue
        _, _, _, tp_o, fp_o, _ = match_predictions(p_ours[k], gt)
        _, _, _, tp_m, _, _ = match_predictions(p_mgpl[k], gt)
        _, _, _, tp_s, _, _ = match_predictions(p_sahi[k], gt)
        _, _, _, tp_0, _, _ = match_predictions(p_src[k], gt)
        gain = (tp_o - tp_m) * 2.0 + (tp_o - tp_s) + (tp_o - tp_0) - 0.5 * fp_o
        scored.append((gain, tp_o, tp_m, tp_s, tp_0, len(gt), k))
    scored.sort(reverse=True)
    chosen = [x[6] for x in scored[:3]]

    # Preload RGB images and compute exact aspect ratios for tight zero-waste GridSpec
    row_data = []
    for r_idx, k in enumerate(chosen):
        img_rgb, sc = read_rgb(chv_test[k]["local"], max_dim=1400)
        h, w = img_rgb.shape[:2]
        row_data.append((k, img_rgb, sc, h / w))
        print(f"  [Fig 7 Row {r_idx+1}] {Path(k).name} {w}x{h} (GT={len(chv_test[k]['truth'])})")

    ratios = [d[3] for d in row_data]
    fig_w = 14.2
    # Compute natural figure height from exact aspect ratios of 5 columns + small legend/header room
    tile_w = (fig_w * 0.96) / 5.0
    total_img_h = sum(tile_w * r for r in ratios)
    fig_h = total_img_h + 0.85

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = gridspec.GridSpec(
        3, 5, height_ratios=ratios,
        wspace=0.045, hspace=0.065,
        left=0.025, right=0.992, top=0.915, bottom=0.012,
    )

    col_titles = [
        ("Ground Truth", False),
        ("Source Only", False),
        ("SAHI (W\u2192S)", False),
        ("MGPL (ECCV'26)", False),
        ("HPSA-PPE (Ours)", True),
    ]
    row_labels = ["Scene 1\nRebar Slab", "Scene 2\nDense Canopy", "Scene 3\nFar-Field Square"]

    for r_idx, (k, img_rgb, sc, _) in enumerate(row_data):
        gt = chv_test[k]["truth"]
        h, w = img_rgb.shape[:2]
        panels = [
            ("gt", gt),
            ("pred", p_src[k]),
            ("pred", p_sahi[k]),
            ("pred", p_mgpl[k]),
            ("pred", p_ours[k]),
        ]

        # For Row 3 (far-field square), compute tight crop box around far-left worker cluster for 2.2x zoom!
        zoom_box = None
        if r_idx == 2:
            left_gt = [g for g in gt if (g[1] * sc) < w * 0.35]
            if left_gt:
                zx1 = max(0, int(min(g[1] * sc for g in left_gt) - w * 0.018))
                zx2 = min(w, int(max(g[3] * sc for g in left_gt) + w * 0.022))
                zy1 = max(0, int(min(g[2] * sc for g in left_gt) - h * 0.06))
                zy2 = min(h, int(max(g[4] * sc for g in left_gt) + h * 0.14))
                zoom_box = (zx1, zy1, zx2, zy2)

        for c_idx, (kind, raw_boxes) in enumerate(panels):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            ax.imshow(img_rgb)
            is_ours = (c_idx == 4)

            if kind == "gt":
                boxes_to_draw = [(int(g[0]), g[1] * sc, g[2] * sc, g[3] * sc, g[4] * sc) for g in raw_boxes]
                badge_txt = f"GT: {len(gt)}"
            else:
                ps_sorted, _, _, tp, fp, _ = match_predictions(raw_boxes, gt, thresh=0.35)
                boxes_to_draw = [
                    (int(r["cls"]), r["box"][0] * sc, r["box"][1] * sc, r["box"][2] * sc, r["box"][3] * sc)
                    for r in ps_sorted
                ]
                badge_txt = f"TP: {tp}/{len(gt)}"

            for cls_id, x1, y1, x2, y2 in boxes_to_draw:
                col = C_HELMET if cls_id == 0 else C_VEST
                draw_dual_box(ax, x1, y1, x2, y2, col, lw=1.55)

            # Row 3 Far-Field Zoom Inset in top-center open sky/roof area
            if zoom_box is not None:
                zx1, zy1, zx2, zy2 = zoom_box
                # Dashed highlight on main image
                ax.add_patch(patches.Rectangle(
                    (zx1, zy1), zx2 - zx1, zy2 - zy1,
                    linewidth=1.1, edgecolor="white", linestyle="--", facecolor="none", zorder=7,
                ))
                # Inset placed cleanly in upper-middle open region (avoiding left workers & right worker!)
                ax_ins = ax.inset_axes([0.33, 0.44, 0.44, 0.52])
                ax_ins.imshow(img_rgb[zy1:zy2, zx1:zx2])
                for cls_id, x1, y1, x2, y2 in boxes_to_draw:
                    if x2 > zx1 and x1 < zx2 and y2 > zy1 and y1 < zy2:
                        col = C_HELMET if cls_id == 0 else C_VEST
                        draw_dual_box(ax_ins, x1 - zx1, y1 - zy1, x2 - zx1, y2 - zy1, col, lw=1.65)
                ax_ins.set_xlim(0, zx2 - zx1)
                ax_ins.set_ylim(zy2 - zy1, 0)
                ax_ins.set_xticks([])
                ax_ins.set_yticks([])
                for sp in ax_ins.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor(C_OURS if is_ours else "white")
                    sp.set_linewidth(1.6 if is_ours else 1.2)
                ax_ins.text(
                    0.97, 0.94, "2.2\u00d7 Zoom", transform=ax_ins.transAxes,
                    ha="right", va="top", fontsize=6.2, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="#111827", edgecolor="none", alpha=0.75),
                )

            # Place badge cleanly away from workers
            badge_pos = "bl" if r_idx == 2 else "tl"
            add_badge(ax, badge_txt, highlight=is_ours, pos=badge_pos, fontsize=7.6)
            style_tile_frame(ax, highlight=is_ours)

            if r_idx == 0:
                t_lbl, t_hi = col_titles[c_idx]
                ax.set_title(
                    t_lbl, fontsize=10.2, fontweight="bold",
                    color=C_OURS if t_hi else C_INK, pad=6,
                )
            if c_idx == 0:
                ax.set_ylabel(row_labels[r_idx], fontsize=8.8, fontweight="bold", color="#334155", labelpad=5)

    # Compact frameless top legend strip (zero suptitle!)
    leg_handles = [
        patches.Patch(facecolor="none", edgecolor=C_HELMET, linewidth=2.0, label="Helmet"),
        patches.Patch(facecolor="none", edgecolor=C_VEST, linewidth=2.0, label="Vest"),
        Line2D([0], [0], color="none", label="Display threshold: conf \u2265 0.35"),
    ]
    fig.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.51, 0.992),
        ncol=3, frameon=False, fontsize=9.2, handlelength=1.4, columnspacing=1.8,
    )

    out_p = HERE / "fig8_qualitative_chv.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"SAVED {out_p.name} ({out_p.stat().st_size // 1024} KB)")




# ===========================================================================
# FIGURE 8 (fig9_pseudo_evolution.png): 2x5 Pseudo-Label Evolution (Prototype)
# ===========================================================================


# ===========================================================================
# FIGURE 9 (fig10_failure_cases.png): 1x3 Equal-Height Failure Cases
# ===========================================================================
def build_fig10_failure_cases(chv_test: dict) -> None:
    p_ours = json.loads((PROJECT / "outputs/benchmarks/chv/hpsa_ppe_seed42/test/predictions.json").read_text())

    fails = []
    for k, item in chv_test.items():
        gt = item["truth"]
        if len(gt) < 3:
            continue
        _, _, _, tp, fp, fn = match_predictions(p_ours[k], gt, thresh=0.35)
        if fn >= 2:
            fails.append((fn + 0.5 * fp, fn, fp, tp, k))
    fails.sort(reverse=True)
    chosen = [x[4] for x in fails[:3]]

    panel_titles = [
        "(a) Non-standard Coveralls & Dark Formwork",
        "(b) Dense Vertical Rebar Occlusion",
        "(c) Crowd Overlap & Merged Vests",
    ]

    prepared = []
    for idx, k in enumerate(chosen):
        img_rgb, sc = read_rgb(chv_test[k]["local"], max_dim=1400)
        h, w = img_rgb.shape[:2]
        gt = chv_test[k]["truth"]
        ps_sorted, matched_flags, used_gt, tp, fp, fn = match_predictions(p_ours[k], gt, thresh=0.35)

        # Cleanly remove external white stock-photo footer strip below photo if present (Case 2)
        all_y2 = [g[4] * sc for g in gt] + [r["box"][3] * sc for r in ps_sorted]
        max_box_y = max(all_y2) if all_y2 else 0.0
        row_means = img_rgb.mean(axis=(1, 2))
        cut_y = h
        for yy in range(h - 1, int(h * 0.80), -1):
            if row_means[yy] > 225:
                cut_y = yy
            else:
                break
        if cut_y < h - 8 and cut_y > max_box_y + 6:
            # Trim 2 extra px of border line cleanly above white banner
            img_rgb = img_rgb[: max(int(max_box_y + 4), cut_y - 2), :, :]
            h = img_rgb.shape[0]
            print(f"  [Fig 9 Case {idx+1}] Trimmed external white footer at y={cut_y} (max_box_y={max_box_y:.1f})")
        else:
            print(f"  [Fig 9 Case {idx+1}] {Path(k).name} {w}x{h} (TP={tp}, FN={fn}, FP={fp})")

        prepared.append((img_rgb, sc, gt, ps_sorted, matched_flags, used_gt, tp, fp, fn))

    # Proportional width ratios so all 3 panels share the EXACT same rendered height!
    aspect_w = [im.shape[1] / im.shape[0] for im, *_ in prepared]
    fig_w = 14.2
    unit_h = (fig_w * 0.95) / sum(aspect_w)
    fig_h = unit_h + 0.88

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = gridspec.GridSpec(
        1, 3, width_ratios=aspect_w, wspace=0.055,
        left=0.012, right=0.988, top=0.84, bottom=0.02,
    )

    for idx, (img_rgb, sc, gt, ps_sorted, matched_flags, used_gt, tp, fp, fn) in enumerate(prepared):
        ax = fig.add_subplot(gs[0, idx])
        ax.imshow(img_rgb)

        for r, is_tp in zip(ps_sorted, matched_flags):
            x1, y1, x2, y2 = [c * sc for c in r["box"]]
            col = C_TP if is_tp else C_FP
            draw_dual_box(ax, x1, y1, x2, y2, col, lw=1.85)

        for gi, g in enumerate(gt):
            if gi not in used_gt:
                x1, y1, x2, y2 = [c * sc for c in g[1:5]]
                draw_dual_box(ax, x1, y1, x2, y2, C_FN, lw=2.0, ls="--", halo_color="#FFFFFF")

        add_badge(ax, f"TP {tp}  |  FN {fn}  |  FP {fp}", highlight=False, pos="tl", fontsize=8.0)
        style_tile_frame(ax, highlight=False)
        ax.set_title(panel_titles[idx], fontsize=9.8, fontweight="bold", color=C_INK, pad=6)

    leg_handles = [
        Line2D([0], [0], color=C_TP, linewidth=2.3, linestyle="-", label="True Positive (TP)"),
        Line2D([0], [0], color=C_FN, linewidth=2.3, linestyle="--", label="Missed Ground Truth (FN)"),
        Line2D([0], [0], color=C_FP, linewidth=2.3, linestyle="-", label="False Positive (FP)"),
    ]
    fig.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.50, 0.985),
        ncol=3, frameon=False, fontsize=9.3, handlelength=2.0, columnspacing=2.0,
    )

    out_p = HERE / "fig10_failure_cases.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"SAVED {out_p.name} ({out_p.stat().st_size // 1024} KB)")




def main():
    import argparse

    parser = argparse.ArgumentParser(description="Recreate the CHV comparison and failure panels.")
    parser.parse_args()
    HERE.mkdir(parents=True, exist_ok=True)
    chv_test = load_chv("test")
    if len(chv_test) != 133:
        raise ValueError("Expected the 133-image CHV test partition.")
    build_fig8_qualitative(chv_test)
    build_fig10_failure_cases(chv_test)


if __name__ == "__main__":
    main()
