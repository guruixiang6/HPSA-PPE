"""Experiment 4: Image-Level 1,000x Paired Bootstrap Significance Test (Exact COCO mAP50:95, ~1-2 min).
Reads saved test/predictions.json for all 3 seeds (42/43/44) across all 3 benchmarks:
  - SH17 -> CPPE (200 test images)
  - SH17 -> CHV  (133 test images)
  - CPPE -> CHV  (133 test images)

Uses pycocotools.COCOeval.evaluate() ONCE per (method, seed) to precompute exact per-image IoU matching
arrays (dtMatches, dtScores, dtIgnore, gtIgnore), then runs exact COCO 101-point precision-recall
accumulation across B = 1,000 paired image-level bootstrap resamples (verified < 1e-6 against
COCOeval.stats[0] on the un-resampled full test set).
"""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from hpsa_ppe.data import CLASSES
from hpsa_ppe import _chv as chv_proto
from hpsa_ppe import _cppe as cppe_proto
from hpsa_ppe.train import SEEDS, read, store
from hpsa_ppe import _cppe_test as cppe_posthoc

ROOT = Path("outputs/ablation")
BASELINES = ("baseline_ws", "sahi_ws", "ddt", "diffalign", "mgpl")
N_BOOT = 1000
REC_THRS = np.linspace(0.0, 1.0, 101)


def _extract_per_image_matches(dataset, preds, class_names):
    """Run COCOeval.evaluate() once and return exact per-(class, img_idx) match caches + official mAP50:95."""
    keys = list(dataset.keys())
    categories = [{"id": i + 1, "name": n} for i, n in enumerate(class_names)]
    images, anns, dets = [], [], []
    for img_id, k in enumerate(keys, 1):
        h, w = dataset[k]["shape"]
        images.append({"id": img_id, "height": int(h), "width": int(w)})
        for cls, x1, y1, x2, y2 in dataset[k]["truth"]:
            anns.append({
                "id": len(anns) + 1, "image_id": img_id, "category_id": int(cls) + 1,
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "area": float((x2 - x1) * (y2 - y1)), "iscrowd": 0,
            })
        for r in preds[k]:
            x1, y1, x2, y2 = r["box"]
            dets.append({
                "image_id": img_id, "category_id": int(r["cls"]) + 1,
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(r["score"]),
            })

    with redirect_stdout(StringIO()):
        coco = COCO()
        coco.dataset = {"images": images, "categories": categories, "annotations": anns, "info": {}}
        coco.createIndex()
        dt = coco.loadRes(dets) if dets else COCO()
        if not dets:
            dt.dataset = {"images": images, "categories": categories, "annotations": []}
            dt.createIndex()
        ev = COCOeval(coco, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        official_map = float(ev.stats[0])

    # Extract areaRng='all' (a=0) and maxDet=100 (last maxDet) per (cat_idx, img_idx)
    n_cats = len(class_names)
    n_imgs = len(keys)
    n_areas = len(ev.params.areaRng)
    max_det = ev.params.maxDets[-1]

    # evalImgs layout in pycocotools: index = k * (n_areas * n_imgs) + a * n_imgs + i
    cache = []
    for k_idx in range(n_cats):
        cat_imgs = []
        base_offset = k_idx * n_areas * n_imgs  # areaRng index 0 = 'all'
        for i_idx in range(n_imgs):
            e = ev.evalImgs[base_offset + i_idx]
            if e is None:
                cat_imgs.append(None)
                continue
            dt_scores = np.asarray(e["dtScores"][:max_det], dtype=np.float64)
            dt_matches = np.asarray(e["dtMatches"][:, :max_det], dtype=np.float64) > 0
            dt_ignore = np.asarray(e["dtIgnore"][:, :max_det], dtype=bool)
            npig = int(np.sum(np.asarray(e["gtIgnore"]) == 0))
            cat_imgs.append((dt_scores, dt_matches, dt_ignore, npig))
        cache.append(cat_imgs)
    return cache, official_map


def _fast_coco_map(cache, img_indices):
    """Exact COCO mAP50:95 accumulation over an arbitrary multiset of image indices."""
    ap_vals = []
    for cat_imgs in cache:
        scores_l, matches_l, ignore_l = [], [], []
        npig = 0
        for idx in img_indices:
            entry = cat_imgs[idx]
            if entry is None:
                continue
            sc, mt, ig, n_gt = entry
            npig += n_gt
            if len(sc):
                scores_l.append(sc)
                matches_l.append(mt)
                ignore_l.append(ig)
        if npig == 0:
            continue
        if not scores_l:
            ap_vals.append(0.0)
            continue
        scores = np.concatenate(scores_l)
        order = np.argsort(-scores, kind="mergesort")
        dtm = np.concatenate(matches_l, axis=1)[:, order]
        dtig = np.concatenate(ignore_l, axis=1)[:, order]

        tps = np.logical_and(dtm, np.logical_not(dtig))
        fps = np.logical_and(np.logical_not(dtm), np.logical_not(dtig))
        tp_sum = np.cumsum(tps, axis=1, dtype=np.float64)
        fp_sum = np.cumsum(fps, axis=1, dtype=np.float64)

        eps = np.spacing(1)
        rc = tp_sum / npig
        pr = tp_sum / (tp_sum + fp_sum + eps)

        # Monotonic precision envelope (COCO standard right-to-left max)
        pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
        cat_t_aps = []
        for t in range(rc.shape[0]):
            inds = np.searchsorted(rc[t], REC_THRS, side="left")
            q = np.zeros(len(REC_THRS), dtype=np.float64)
            valid = inds < rc.shape[1]
            q[valid] = pr[t, inds[valid]]
            cat_t_aps.append(float(q.mean()))
        ap_vals.append(float(np.mean(cat_t_aps)))
    return float(np.mean(ap_vals)) if ap_vals else 0.0


def pred_path(bench, method, seed):
    if bench == "cppe":
        return Path(f"outputs/benchmarks/cppe/{method}_seed{seed}/test/predictions.json")
    if bench == "chv":
        return Path(f"outputs/benchmarks/chv/{method}_seed{seed}/test/predictions.json")
    if bench == "cppe_to_chv":
        return Path(f"outputs/cppe_to_chv/{method}_seed{seed}/test/predictions.json")
    raise ValueError(bench)


def run_benchmark(bench, dataset, class_names):
    n_imgs = len(dataset)
    rng = np.random.default_rng(2026)
    boot_indices = rng.integers(0, n_imgs, size=(N_BOOT, n_imgs))
    full_idx = np.arange(n_imgs)

    all_methods = ("hpsa_ppe",) + BASELINES
    caches = {}
    observed = {}
    for m_name in all_methods:
        caches[m_name] = {}
        observed[m_name] = {}
        for s in SEEDS:
            p = pred_path(bench, m_name, s)
            assert p.is_file(), f"Missing predictions.json: {p}"
            cache, off_map = _extract_per_image_matches(dataset, read(p), class_names)
            fast_map = _fast_coco_map(cache, full_idx)
            assert abs(fast_map - off_map) < 1e-6, f"Mismatch {bench} {m_name} s{s}: {fast_map} vs {off_map}"
            caches[m_name][s] = cache
            observed[m_name][s] = off_map * 100.0

    # Precompute B=1,000 bootstrap curves per (method, seed)
    boot_scores = {}
    for m_name in all_methods:
        arr = np.zeros((len(SEEDS), N_BOOT), dtype=np.float64)
        for si, s in enumerate(SEEDS):
            c = caches[m_name][s]
            for b in range(N_BOOT):
                arr[si, b] = _fast_coco_map(c, boot_indices[b]) * 100.0
        boot_scores[m_name] = arr

    res = {"n_test_images": n_imgs, "n_bootstrap": N_BOOT, "comparisons": {}}
    hpsa_mean_boot = boot_scores["hpsa_ppe"].mean(axis=0)
    hpsa_obs = float(np.mean([observed["hpsa_ppe"][s] for s in SEEDS]))

    for base in BASELINES:
        base_mean_boot = boot_scores[base].mean(axis=0)
        base_obs = float(np.mean([observed[base][s] for s in SEEDS]))
        diffs = hpsa_mean_boot - base_mean_boot
        obs_diff = hpsa_obs - base_obs
        ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
        # Paired bootstrap (resampling with replacement, conditioned on the 3 trained seed models)
        # two-sided tail probability with +1 continuity smoothing (distinct from an exact permutation test):
        # 2 * (min(k_le0, k_ge0) + 1) / (B + 1)
        k_le0 = int(np.sum(diffs <= 0.0))
        k_ge0 = int(np.sum(diffs >= 0.0))
        p_ps = min(1.0, 2.0 * (min(k_le0, k_ge0) + 1) / (N_BOOT + 1))

        per_seed = {}
        for si, s in enumerate(SEEDS):
            sd = boot_scores["hpsa_ppe"][si] - boot_scores[base][si]
            s_lo, s_hi = np.percentile(sd, [2.5, 97.5])
            sk_le = int(np.sum(sd <= 0.0))
            sk_ge = int(np.sum(sd >= 0.0))
            s_p = min(1.0, 2.0 * (min(sk_le, sk_ge) + 1) / (N_BOOT + 1))
            per_seed[str(s)] = {
                "obs_diff": round(observed["hpsa_ppe"][s] - observed[base][s], 3),
                "ci95": [round(float(s_lo), 3), round(float(s_hi), 3)],
                "k_le0": sk_le,
                "p_two_sided": round(s_p, 5),
            }

        res["comparisons"][base] = {
            "hpsa_obs_mean": round(hpsa_obs, 3),
            "base_obs_mean": round(base_obs, 3),
            "obs_diff": round(obs_diff, 3),
            "boot_mean_diff": round(float(diffs.mean()), 3),
            "boot_std_diff": round(float(diffs.std(ddof=1)), 3),
            "ci95_low": round(float(ci_lo), 3),
            "ci95_high": round(float(ci_hi), 3),
            "k_le0": k_le0,
            "prob_hpsa_gt_base": round(float(np.mean(diffs > 0.0)), 4),
            "p_two_sided": round(p_ps, 5),
            "per_seed": per_seed,
        }
        print(
            f"[BOOT {bench:11s}] HPSA vs {base:11s} | obs={obs_diff:+.2f} pp | "
            f"95% CI=[{ci_lo:+.2f}, {ci_hi:+.2f}] | k<=0={k_le0}/{N_BOOT} | p={p_ps:.4f}",
            flush=True,
        )

    # Holm-Bonferroni step-down adjustment across the 5 comparisons within this benchmark
    ordered = sorted(BASELINES, key=lambda m: res["comparisons"][m]["p_two_sided"])
    m_tests = len(ordered)
    running_max = 0.0
    for rank, m_name in enumerate(ordered):
        adj = min(1.0, res["comparisons"][m_name]["p_two_sided"] * (m_tests - rank))
        running_max = max(running_max, adj)
        res["comparisons"][m_name]["p_holm"] = round(running_max, 5)
    return res


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Compute the paper image-level paired bootstrap comparisons.")
    parser.add_argument("--bench", choices=("cppe", "chv", "cppe_to_chv", "all"), default="all")
    parser.add_argument("--output", type=Path, default=ROOT / "paired_bootstrap.json")
    args = parser.parse_args()
    benchmarks = ("cppe", "chv", "cppe_to_chv") if args.bench == "all" else (args.bench,)
    out = {
        "protocol": "Image-level 1,000x paired bootstrap on exact COCO mAP50:95, conditioned on the three trained seeds",
        "p_value_formula": "Two-sided +1-smoothed bootstrap tail probability; Holm-Bonferroni per benchmark (m=5)",
        "benchmarks": {},
    }
    for bench in benchmarks:
        if bench == "cppe":
            dataset = cppe_posthoc.dataset(cppe_proto.cfg_for(42))
            classes = CLASSES
        else:
            dataset = chv_proto.chv_dataset("test")
            classes = chv_proto.CHV_CLASSES
        out["benchmarks"][bench] = run_benchmark(bench, dataset, classes)
    store(args.output, out)
    print("SAVED:", args.output, flush=True)


if __name__ == "__main__":
    main()
