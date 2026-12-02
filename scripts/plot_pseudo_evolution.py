"""Recreate the single-refresh CHV validation prototype panel from local predictions."""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from hpsa_ppe import _chv as chv_proto


def draw_boxes_on_ax(ax, img_rgb, boxes, is_gt=False, title=""):
    ax.imshow(img_rgb)
    colors = {0: "#00E676", 1: "#FFD600"}  # Helmet=bright green, Vest=bright yellow
    names = {0: "H", 1: "V"}
    for b in boxes:
        if is_gt:
            cls, x1, y1, x2, y2 = int(b[0]), b[1], b[2], b[3], b[4]
            sc = None
        else:
            cls = int(b["cls"])
            x1, y1, x2, y2 = b["box"]
            sc = b["score"]
            if sc < 0.35:
                continue
        col = colors.get(cls, "#FF5252")
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.6, edgecolor=col, facecolor="none")
        ax.add_patch(rect)
    ax.set_title(title, fontsize=9.5, fontweight="bold")
    ax.axis("off")


def make_fig4_pseudo_evolution(evolution, out):
    chv_val = chv_proto.chv_dataset("val")
    c_base = json.loads(Path("outputs/chv_initial/cache/chv_val_baseline.json").read_text())
    c_pgr = json.loads(Path("outputs/chv_initial/cache/chv_val_pgr.json").read_text())
    c_sar = json.loads(Path("outputs/chv_initial/cache/chv_val_sar.json").read_text())
    c_evo = json.loads(evolution.read_text(encoding="utf-8"))

    # Pick 2 CHV Val images with clear monotonic pseudo-label recall growth
    picks = []
    for k, item in chv_val.items():
        n_gt = len(item["truth"])
        nb, npg, nsa, nev = len(c_base[k]["positive"]), len(c_pgr[k]["positive"]), len(c_sar[k]["positive"]), len(c_evo[k]["positive"])
        if n_gt >= 5 and nev > nsa >= npg > nb:
            picks.append((nev - nb, k))
    picks.sort(reverse=True)
    chosen = [x[1] for x in picks[:2]]
    if len(chosen) < 2:
        chosen = list(chv_val.keys())[:2]

    fig, axes = plt.subplots(len(chosen), 5, figsize=(18, 6.4))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, 0)
    titles = ["Ground Truth", "Baseline Gen1", "+PGR (Module 1)", "+PGR+SAR (Module 1+2)", "PG-Evo Gen2 (Module 1+2+3)"]
    for r_i, k in enumerate(chosen):
        img_rgb = cv2.cvtColor(cv2.imread(k), cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        sc = min(1.0, 1200.0 / max(h, w))
        img_vis = cv2.resize(img_rgb, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA) if sc < 1.0 else img_rgb
        s_gt = [[r[0], r[1]*sc, r[2]*sc, r[3]*sc, r[4]*sc] for r in chv_val[k]["truth"]]
        def s_pl(d):
            return [{"cls": r["cls"], "score": 1.0, "box": [c*sc for c in r["box"]]} for r in d[k]["positive"]]
        for c_i, (bxs, is_gt) in enumerate([(s_gt, True), (s_pl(c_base), False), (s_pl(c_pgr), False), (s_pl(c_sar), False), (s_pl(c_evo), False)]):
            draw_boxes_on_ax(axes[r_i, c_i], img_vis, bxs, is_gt=is_gt, title=titles[c_i] if r_i == 0 else "")

    plt.suptitle("Progressive Pseudo-Label Evolution on SH17 → CHV Validation Set (Green: Helmet, Yellow: Vest)",
                 fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out, dpi=250, bbox_inches="tight")
    plt.close()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evolution-cache", type=Path, required=True,
                        help="Validation pseudo-labels after the single-refresh prototype.")
    parser.add_argument("--out", type=Path, default=Path("outputs/figures/pseudo_evolution.png"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    make_fig4_pseudo_evolution(args.evolution_cache, args.out)


if __name__ == "__main__":
    main()
