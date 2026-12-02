"""Experiment 2: Offline Residual-SAR Mechanism & Classifier Ablation (Zero YOLO retraining, ~2-3 min).
Compares 5 strictly source-calibrated (SH17 280-fit / 120-cal disjoint split) residual filters on:
  1. SH17 Held-Out Source Calibration (120 imgs)
  2. SH17 -> CPPE Target Val (100 imgs)
  3. SH17 -> CHV Target Val (133 imgs)

Variants:
  - score_only_5v : Raw detector leader_score threshold rule on 5-view residual pool (no 22-dim features)
  - mlp_3view     : 3-view (no horizontal flip) 3-layer MLP
  - logreg_5view  : 5-view 22-dim L2-regularized Logistic Regression (linear)
  - rf_5view      : 5-view 22-dim Random Forest (200 trees, depth 6, sqrt features)
  - mlp_5view_ours: Exact frozen outputs/sar/sar_v6.pt (5-view 22-dim 3-layer MLP, tau_high=0.60)
"""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO

import hpsa_ppe._detections as pgr
from hpsa_ppe.data import config
from hpsa_ppe.evaluate import validation
from hpsa_ppe import _chv as chv_proto
from hpsa_ppe._chv_prepare import measure_2cls
from hpsa_ppe import _cppe as cppe_proto
from hpsa_ppe import _sar_features as sar
from hpsa_ppe._fusion import trace_merge
from hpsa_ppe import pgr as flip
from hpsa_ppe._candidate_metrics import measure as measure_3cls
from hpsa_ppe import residual_sar as v6
from hpsa_ppe.train import read, store

ROOT = Path("outputs/ablation")
CACHE = ROOT / "cache"


def _chv_truth_to_pgr(truth_rows):
    return [[chv_proto.TO_PGR_CLS[int(r[0])], r[1], r[2], r[3], r[4]] for r in truth_rows]


def extract_chv_val_items():
    """Extract & cache 3-view and 5-view CHV Val (133 imgs) residual candidate pools using frozen SH17 YOLOv8n."""
    cache_p = CACHE / "chv_val_sar_items.json"
    if cache_p.is_file():
        return read(cache_p)

    cfg = cppe_proto.cfg_for(42)
    chv_val = chv_proto.chv_dataset("val")
    teacher = YOLO("weights/sh17_yolo8n.pt")
    files = chv_proto.chv_files("val")
    poses = read(chv_proto.CACHE / "chv_val_pose.json")
    orig_pr, orig_fb, orig_pred, flip_pred = pgr.pose_regions, pgr.fallback_regions, pgr.predict_boxes, flip.PREDICT

    def pr_hv(people, w, h):
        return [r for r in orig_pr(people, w, h) if r.cls in (0, 2)]

    def fb_hv(regions, dets):
        orig_fb(regions, dets)
        regions[:] = [r for r in regions if r.cls in (0, 2)]

    def pred_hv(mod, ims, c, sz, conf, cls, batch=16):
        return orig_pred(mod, ims, c, sz, conf, chv_proto.CHV_SOURCE_IDS if sz == 320 else cls, batch=batch)

    def flip_hv(mod, ims, c, sz, conf, cls, batch=16):
        return flip_pred(mod, ims, c, sz, conf, chv_proto.CHV_SOURCE_IDS if sz == 320 else cls, batch=batch)

    items3, items5 = {}, {}
    with patch.object(pgr, "pose_regions", pr_hv), patch.object(pgr, "fallback_regions", fb_hv):
        for i in range(0, len(files), 8):
            group = files[i:i + 8]
            ims = [pgr.read_image(x) for x in group]
            full = orig_pred(teacher, ims, cfg, 640, 0.10, (*chv_proto.CHV_SOURCE_IDS, *pgr.SUPPORT))
            ppl = [poses[x.as_posix()] for x in group]
            with patch.object(pgr, "merge", flip.capture):
                with patch.object(pgr, "predict_boxes", pred_hv):
                    originals = pgr.candidates_for_batch(teacher, ims, full, ppl, cfg)
                with patch.object(pgr, "predict_boxes", flip.flip_predictions), patch.object(flip, "PREDICT", flip_hv):
                    mirrored = pgr.candidates_for_batch(teacher, ims, full, ppl, cfg)
            for key, gr, old, new in zip(group, full, originals, mirrored, strict=True):
                k = key.as_posix()
                det, regions, selected, w, h = old
                reflected = [dict(p, view=p["view"] + "_flip") for p in new[0] if p["view"] != "global"]
                three = [r for r in trace_merge(*old) if r["cls"] in (0, 2)]
                five = [r for r in flip.merge(det + reflected, regions, selected, w, h) if r["cls"] in (0, 2)]
                anchors = [dict(row, cls=pgr.COMMON[row["raw_cls"]], q=1.0) for row in gr
                           if row["raw_cls"] in chv_proto.CHV_SOURCE_IDS and row["score"] >= 0.50]
                high = v6.high_set(anchors, three)
                low3 = sar.residual([p for p in three if 0.10 <= p["score"] < 0.50], high)
                low5 = sar.residual([p for p in five if 0.10 <= p["score"] < 0.50], high)
                truth_pgr = _chv_truth_to_pgr(chv_val[k]["truth"])
                items3[k] = {"shape": [h, w], "anchors": anchors, "high": high, "low": low3, "truth": truth_pgr}
                items5[k] = {"shape": [h, w], "anchors": anchors, "high": high, "low": low5, "truth": truth_pgr}

    out = {"3": items3, "5": items5}
    store(cache_p, out)
    return out


def extract_xy(items, view):
    rows, quality = [], []
    for x in items.values():
        low = x["low"]
        _, hits = sar.assignment(x["high"], low, x["truth"])
        rows.extend(low)
        quality.extend(hits[i][1] if i in hits else 0.0 for i in range(len(low)))
    with v6.feature_scope(view):
        x_raw = sar.matrix(rows)
        center, scale = sar.fit_transform(x_raw)
        x_norm = sar.normalize(x_raw, center, scale)
    return x_norm, np.asarray(quality, dtype=np.float32), center, scale


def score_with_fn(items, view, center, scale, prob_fn):
    scored = {}
    with v6.feature_scope(view):
        for k, x in items.items():
            low = x["low"]
            if not low:
                scored[k] = []
                continue
            mat = sar.normalize(sar.matrix(low), center, scale)
            probs = prob_fn(mat)
            scored[k] = [dict(r, q=float(q)) for r, q in zip(low, probs, strict=True)]
    return scored


def score_raw_confidence(items):
    return {k: [dict(r, q=float(r["score"])) for r in x["low"]] for k, x in items.items()}


def fit_logreg(x_norm, y_arr):
    torch.manual_seed(42)
    model = nn.Linear(x_norm.shape[1], 1)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.005)
    loss_fn = nn.BCEWithLogitsLoss()
    y_t = torch.tensor(y_arr, dtype=torch.float32)
    for _ in range(120):
        for batch in torch.randperm(len(x_norm)).split(128):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_norm[batch]).squeeze(-1), y_t[batch])
            loss.backward()
            opt.step()
    model.eval()

    def predict(mat):
        with torch.no_grad():
            return torch.sigmoid(model(mat).squeeze(-1)).cpu().numpy()

    return predict


class _SimpleTree:
    def __init__(self, max_depth=6, min_leaf=4, max_features=5, rng=None):
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.max_features = max_features
        self.rng = rng or np.random.default_rng(42)
        self.node = None

    def _fit(self, X, y, depth):
        if depth >= self.max_depth or len(y) < 2 * self.min_leaf or np.var(y) < 1e-8:
            return float(y.mean())
        feats = self.rng.choice(X.shape[1], size=min(self.max_features, X.shape[1]), replace=False)
        best_sse, best_split = float("inf"), None
        for f in feats:
            vals = np.unique(X[:, f])
            if len(vals) <= 1:
                continue
            thrs = (vals[:-1] + vals[1:]) * 0.5
            if len(thrs) > 24:
                thrs = np.quantile(vals, np.linspace(0.05, 0.95, 24))
            for thr in thrs:
                left = X[:, f] <= thr
                nl = int(left.sum())
                nr = len(y) - nl
                if nl < self.min_leaf or nr < self.min_leaf:
                    continue
                yl, yr = y[left], y[~left]
                sse = float(((yl - yl.mean()) ** 2).sum() + ((yr - yr.mean()) ** 2).sum())
                if sse < best_sse:
                    best_sse = sse
                    best_split = (int(f), float(thr), left)
        if best_split is None:
            return float(y.mean())
        f, thr, left = best_split
        return (f, thr, self._fit(X[left], y[left], depth + 1), self._fit(X[~left], y[~left], depth + 1))

    def fit(self, X, y):
        self.node = self._fit(X, y, 0)
        return self

    def _pred1(self, row, node):
        while isinstance(node, tuple):
            f, thr, l, r = node
            node = l if row[f] <= thr else r
        return node

    def predict(self, X):
        return np.asarray([self._pred1(r, self.node) for r in X], dtype=np.float32)


def fit_random_forest(x_norm, y_arr):
    X = x_norm.cpu().numpy()
    try:
        from sklearn.ensemble import RandomForestRegressor
        rf = RandomForestRegressor(n_estimators=200, max_depth=6, max_features="sqrt", min_samples_leaf=3, random_state=42)
        rf.fit(X, y_arr)
        return lambda mat: np.clip(rf.predict(mat.cpu().numpy()), 0.0, 1.0)
    except ImportError:
        rng = np.random.default_rng(42)
        trees = []
        n = len(X)
        mf = max(1, int(round(np.sqrt(X.shape[1]))))
        for _ in range(100):
            idx = rng.integers(0, n, size=n)
            trees.append(_SimpleTree(max_depth=6, min_leaf=3, max_features=mf, rng=rng).fit(X[idx], y_arr[idx]))
        return lambda mat: np.clip(np.mean([t.predict(mat.cpu().numpy()) for t in trees], axis=0), 0.0, 1.0)


def calibrate_source(cal_items, scored, grid_range):
    val = {k: {"truth": x["truth"], "shape": x["shape"]} for k, x in cal_items.items()}
    base, _, _ = v6.evaluated(val, cal_items, v6.plain(cal_items, "high"))
    wbf, _ = v6.outputs(cal_items, scored, 1.01, 1.01)
    only, wbf_hit, _ = v6.evaluated(val, cal_items, wbf)
    eligible = []
    for hi in grid_range:
        _, doc = v6.outputs(cal_items, scored, hi, hi)
        m, hit, _ = v6.evaluated(val, cal_items, doc)
        additional = sum(len(set(hit[k]) - set(wbf_hit[k])) for k in hit)
        added = m["predicted"] - only["predicted"]
        inc_p = additional / max(added, 1)
        admissible = (m["precision"] >= base["precision"] - 0.015 or (added > 0 and inc_p >= 0.80))
        if admissible:
            eligible.append({"high": round(hi, 4), "metrics": m, "added": added, "added_tp": additional})
    assert eligible, "No admissible working point on source calibration!"
    selected = max(eligible, key=lambda x: (x["metrics"]["f1"], x["metrics"]["precision"], x["high"]))
    return selected["high"], selected, only


def eval_split(items, scored, tau, mode, gt_dict=None):
    roc, pr = v6.auc(items, scored)
    wbf_doc, full_doc = v6.outputs(items, scored, tau, tau)
    if mode == "sh17":
        val = {k: {"truth": x["truth"], "shape": x["shape"]} for k, x in items.items()}
        m_wbf, _, _ = v6.evaluated(val, items, wbf_doc)
        m_full, _, _ = v6.evaluated(val, items, full_doc)
    elif mode == "cppe":
        anchors = {k: x["anchors"] for k, x in items.items()}
        m_wbf, _, _ = measure_3cls(gt_dict, anchors, wbf_doc)
        m_full, _, _ = measure_3cls(gt_dict, anchors, full_doc)
    elif mode == "chv":
        map_wbf = {k: {"positive": [dict(r, cls=chv_proto.FROM_PGR_CLS[r["cls"]], q=1.0) for r in d["positive"]], "uncertain": []} for k, d in wbf_doc.items()}
        map_full = {k: {"positive": [dict(r, cls=chv_proto.FROM_PGR_CLS[r["cls"]], q=1.0) for r in d["positive"]], "uncertain": []} for k, d in full_doc.items()}
        m_wbf = measure_2cls(gt_dict, map_wbf)
        m_full = measure_2cls(gt_dict, map_full)
    else:
        raise ValueError(mode)

    added_boxes = int(m_full["predicted"] - m_wbf["predicted"])
    added_tp = int(m_full["tp"] - m_wbf["tp"])
    added_fp = added_boxes - added_tp
    return {
        "roc_auc": round(roc, 4) if roc is not None else None,
        "pr_auc": round(pr, 4) if pr is not None else None,
        "precision": round(m_full["precision"] * 100.0, 2),
        "recall": round(m_full["recall"] * 100.0, 2),
        "f1": round(m_full["f1"] * 100.0, 2),
        "small_recall": round(m_full["small_recall"] * 100.0, 2),
        "predicted": int(m_full["predicted"]),
        "tp": int(m_full["tp"]),
        "added_boxes": added_boxes,
        "added_tp": added_tp,
        "added_fp": added_fp,
    }


def main():
    torch.set_num_threads(4)
    fit3, cal3 = (v6.dataset(s, 3) for s in v6.SOURCE)
    fit5, cal5 = (v6.dataset(s, 5) for s in v6.SOURCE)
    assert len(fit5) == 280 and len(cal5) == 120 and not (set(fit5) & set(cal5))

    # Target CPPE Val (100 imgs) with GT attached for AUC computation
    cppe_gt = validation(config())
    cppe3 = v6.dataset("target_val", 3, True)
    cppe5 = v6.dataset("target_val", 5, True)
    for d in (cppe3, cppe5):
        for k in d:
            d[k]["truth"] = cppe_gt[k]["truth"]

    # Target CHV Val (133 imgs)
    chv_gt = chv_proto.chv_dataset("val")
    chv_all = extract_chv_val_items()
    chv3, chv5 = chv_all["3"], chv_all["5"]

    x5_fit, y5_fit, c5, s5 = extract_xy(fit5, 5)

    # 1. Score-only 5-view rule (calibrate raw score threshold in [0.10, 0.50])
    sc_cal_raw = score_raw_confidence(cal5)
    tau_score, _, _ = calibrate_source(cal5, sc_cal_raw, [i / 100.0 for i in range(10, 51)])

    # 2. 3-view MLP (no flip)
    m3, c3, s3, _, _ = v6.fit(fit3, 3)
    sc_cal_m3, _ = v6.score(cal3, 3, m3, c3, s3)
    tau_m3, _, _ = calibrate_source(cal3, sc_cal_m3, [i / 100.0 for i in range(26, 101)])

    # 3. 5-view Logistic Regression (22-dim linear)
    lr_fn = fit_logreg(x5_fit, y5_fit)
    sc_cal_lr = score_with_fn(cal5, 5, c5, s5, lr_fn)
    tau_lr, _, _ = calibrate_source(cal5, sc_cal_lr, [i / 100.0 for i in range(26, 101)])

    # 4. 5-view Random Forest (22-dim tree ensemble)
    rf_fn = fit_random_forest(x5_fit, y5_fit)
    sc_cal_rf = score_with_fn(cal5, 5, c5, s5, rf_fn)
    tau_rf, _, _ = calibrate_source(cal5, sc_cal_rf, [i / 100.0 for i in range(26, 101)])

    # 5. Exact frozen 5-view 3-layer MLP (Ours, sar_v6.pt, tau_high=0.60)
    snap = torch.load("outputs/sar/sar_v6.pt", map_location="cpu", weights_only=True)
    m5 = pgr.SAR(len(v6.SCHEMA[5][0]))
    m5.load_state_dict(snap["model"])
    m5.eval()
    c5_ours, s5_ours = snap["center"], snap["scale"]
    sc_cal_m5, _ = v6.score(cal5, 5, m5, c5_ours, s5_ours)
    tau_m5 = 0.60

    variants = [
        ("score_only_5v", "仅置信度阈值 (5视角)", tau_score,
         (cal5, sc_cal_raw), (cppe5, score_raw_confidence(cppe5)), (chv5, score_raw_confidence(chv5))),
        ("mlp_3view", "3层MLP (三视角无翻转)", tau_m3,
         (cal3, sc_cal_m3), (cppe3, v6.score(cppe3, 3, m3, c3, s3)[0]), (chv3, v6.score(chv3, 3, m3, c3, s3)[0])),
        ("logreg_5view", "逻辑回归 (五视角22维)", tau_lr,
         (cal5, sc_cal_lr), (cppe5, score_with_fn(cppe5, 5, c5, s5, lr_fn)), (chv5, score_with_fn(chv5, 5, c5, s5, lr_fn))),
        ("rf_5view", "随机森林 (五视角22维)", tau_rf,
         (cal5, sc_cal_rf), (cppe5, score_with_fn(cppe5, 5, c5, s5, rf_fn)), (chv5, score_with_fn(chv5, 5, c5, s5, rf_fn))),
        ("mlp_5view_ours", "Residual-SAR 3层MLP (五视角22维)", tau_m5,
         (cal5, sc_cal_m5), (cppe5, v6.score(cppe5, 5, m5, c5_ours, s5_ours)[0]), (chv5, v6.score(chv5, 5, m5, c5_ours, s5_ours)[0])),
    ]

    results = {"source_fit_images": 280, "source_cal_images": 120, "variants": {}}
    for key, label, tau, (i_sh, sc_sh), (i_cp, sc_cp), (i_ch, sc_ch) in variants:
        row = {
            "label": label,
            "source_tau_high": tau,
            "sh17_cal_120": eval_split(i_sh, sc_sh, tau, "sh17"),
            "cppe_val_100": eval_split(i_cp, sc_cp, tau, "cppe", cppe_gt),
            "chv_val_133": eval_split(i_ch, sc_ch, tau, "chv", chv_gt),
        }
        results["variants"][key] = row
        print(
            f"[SAR-ABL] {key:15s} tau={tau:.2f} | "
            f"SH17 AUC={row['sh17_cal_120']['roc_auc']:.4f} F1={row['sh17_cal_120']['f1']:.2f}% | "
            f"CPPE AUC={row['cppe_val_100']['roc_auc']:.4f} F1={row['cppe_val_100']['f1']:.2f}% (+{row['cppe_val_100']['added_tp']}/{row['cppe_val_100']['added_boxes']}) | "
            f"CHV AUC={row['chv_val_133']['roc_auc']:.4f} F1={row['chv_val_133']['f1']:.2f}% (+{row['chv_val_133']['added_tp']}/{row['chv_val_133']['added_boxes']})",
            flush=True,
        )

    out_p = ROOT / "sar_offline_ablation.json"
    store(out_p, results)
    print("SAVED:", out_p, flush=True)


if __name__ == "__main__":
    main()
