"""Zero-tuning offline pseudo-label generation on CHV using frozen SH17 Teacher, Pose, and SAR."""
from collections import Counter
import time
from unittest.mock import patch

import torch
from ultralytics import YOLO

import hpsa_ppe._detections as pgr
from hpsa_ppe._sar_features import residual
from hpsa_ppe._fusion import trace_merge
from hpsa_ppe import pgr as flip
from hpsa_ppe import residual_sar as v6
from hpsa_ppe.baselines.sahi import fuse as sahi_fuse, grid as sahi_grid
from hpsa_ppe._chv import CACHE, CHV_CLASSES, CHV_SOURCE_IDS, FROM_PGR_CLS, ROOT, V6_SAR, cfg_for, chv_dataset, chv_files, eval_2cls, read, sha, store


def measure_2cls(val_ds, doc):
    tp = pred_n = gt_n = stp = sgt = 0
    by_cls = {n: Counter() for n in CHV_CLASSES}
    for k, item in val_ds.items():
        truth = item["truth"]
        h, w = item["shape"]
        sc = 640.0 / max(w, h)
        small = {j for j, g in enumerate(truth) if (g[3] - g[1]) * (g[4] - g[2]) * (sc ** 2) < 1024.0}
        preds = doc[k]["positive"]
        hits = pgr.match(preds, truth)
        hit_gt = {j for j, _ in hits.values()}
        tp += len(hit_gt)
        pred_n += len(preds)
        gt_n += len(truth)
        stp += len(hit_gt & small)
        sgt += len(small)
        for ci, cn in enumerate(CHV_CLASSES):
            c_gt = {j for j, g in enumerate(truth) if g[0] == ci}
            by_cls[cn].update(
                truth=len(c_gt), tp=len(c_gt & hit_gt), pred=sum(p["cls"] == ci for p in preds),
                small_truth=len(c_gt & small), small_tp=len(c_gt & small & hit_gt),
            )
    prec = tp / max(pred_n, 1)
    rec = tp / max(gt_n, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {
        "precision": prec, "recall": rec, "f1": f1,
        "small_recall": stp / max(sgt, 1),
        "tp": tp, "predicted": pred_n, "truth": gt_n, "small_tp": stp, "small_truth": sgt,
        "classes": {k: dict(v) for k, v in by_cls.items()},
    }


def build_pose(pose, split, cfg):
    p = CACHE / f"chv_{split}_pose.json"
    if p.is_file():
        return read(p), 0.0
    files = chv_files(split)
    poses = {}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(0, len(files), 8):
        group = files[i:i + 8]
        imgs = [pgr.read_image(x) for x in group]
        preds = pgr.predict_pose(pose, imgs, cfg)
        for f, r in zip(group, preds, strict=True):
            poses[f.as_posix()] = r
    torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    store(p, poses)
    return poses, sec


def build_sahi_and_baseline(teacher, split, cfg):
    files = chv_files(split)
    raw_to_2 = {10: 0, 16: 1}
    base_out, sahi_out = {}, {}
    tiles = 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(0, len(files), 8):
        group = files[i:i + 8]
        imgs = [pgr.read_image(x) for x in group]
        full = pgr.predict_boxes(teacher, imgs, cfg, 640, 0.10, CHV_SOURCE_IDS)
        crops, positions = [], []
        for idx, im in enumerate(imgs):
            h, w = im.shape[:2]
            for x, y, r, b in sahi_grid(w, h):
                crops.append(im[y:b, x:r].copy())
                positions.append((idx, x, y))
        tiles += len(crops)
        local_rows = [[] for _ in group]
        for st in range(0, len(crops), 24):
            found = pgr.predict_boxes(teacher, crops[st:st + 24], cfg, 320, 0.50, CHV_SOURCE_IDS, batch=24)
            for (idx, x, y), rs in zip(positions[st:st + 24], found, strict=True):
                for item in rs:
                    a, b, c, d = item["box"]
                    local_rows[idx].append(dict(item, cls=raw_to_2[item["raw_cls"]], box=[a + x, b + y, c + x, d + y]))
        for f, whole, local in zip(group, full, local_rows, strict=True):
            anchors = [dict(x, cls=raw_to_2[x["raw_cls"]], q=1.0) for x in whole if x["score"] >= 0.50]
            base_out[f.as_posix()] = {"positive": anchors, "uncertain": []}
            sahi_out[f.as_posix()] = sahi_fuse(anchors, local)
    torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    store(CACHE / f"chv_{split}_baseline.json", base_out)
    store(CACHE / f"chv_{split}_sahi.json", sahi_out)
    return base_out, sahi_out, {"images": len(files), "tiles": tiles, "seconds": sec}


def pgr_and_sar_2cls(teacher, split, poses, cfg, sar_model, center, scale):
    """Run exact frozen V6/V7 PGR + 5-view Residual-SAR restricted strictly to Helmet (0) & Vest (2)."""
    files = chv_files(split)
    pgr_out, items = {}, {}
    tiles_3 = tiles_5 = 0
    orig_predict = pgr.predict_boxes
    flip_predict = flip.PREDICT
    orig_pose_regions = pgr.pose_regions
    orig_fallback = pgr.fallback_regions

    # Restrict Pose ROIs & fallback ROIs strictly to Helmet (0) and Vest (2) — skip Gloves (1) on CHV!
    def pose_regions_hv(people, w, h):
        return [r for r in orig_pose_regions(people, w, h) if r.cls in (0, 2)]

    def fallback_hv(regions, detections):
        orig_fallback(regions, detections)
        regions[:] = [r for r in regions if r.cls in (0, 2)]

    def count_3(model, imgs, c, size, conf, classes, batch=16):
        nonlocal tiles_3
        if size == 320:
            tiles_3 += len(imgs)
        return orig_predict(model, imgs, c, size, conf, CHV_SOURCE_IDS if size == 320 else classes, batch=batch)

    def count_5(model, imgs, c, size, conf, classes, batch=16):
        nonlocal tiles_5
        if size == 320:
            tiles_5 += len(imgs)
        return flip_predict(model, imgs, c, size, conf, CHV_SOURCE_IDS if size == 320 else classes, batch=batch)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with patch.object(pgr, "pose_regions", pose_regions_hv), patch.object(pgr, "fallback_regions", fallback_hv):
        for i in range(0, len(files), 8):
            group = files[i:i + 8]
            imgs = [pgr.read_image(x) for x in group]
            full = orig_predict(teacher, imgs, cfg, 640, 0.10, (*CHV_SOURCE_IDS, *pgr.SUPPORT))
            people = [poses[x.as_posix()] for x in group]
            with patch.object(pgr, "merge", flip.capture):
                with patch.object(pgr, "predict_boxes", count_3):
                    originals = pgr.candidates_for_batch(teacher, imgs, full, people, cfg)
                with patch.object(pgr, "predict_boxes", flip.flip_predictions), patch.object(flip, "PREDICT", count_5):
                    mirrored = pgr.candidates_for_batch(teacher, imgs, full, people, cfg)
            for key, global_rows, old, new in zip(group, full, originals, mirrored, strict=True):
                det, regions, selected, w, h = old
                reflected = [dict(p, view=p["view"] + "_flip") for p in new[0] if p["view"] != "global"]
                three = [r for r in trace_merge(*old) if r["cls"] in (0, 2)]
                five = [r for r in flip.merge(det + reflected, regions, selected, w, h) if r["cls"] in (0, 2)]
                anchors = [dict(row, cls=pgr.COMMON[row["raw_cls"]], q=1.0) for row in global_rows
                           if row["raw_cls"] in CHV_SOURCE_IDS and row["score"] >= 0.50]
                high = v6.high_set(anchors, three)
                pgr_out[key.as_posix()] = {
                    "positive": [dict(r, cls=FROM_PGR_CLS[r["cls"]], q=1.0) for r in high],
                    "uncertain": [],
                }
                low = residual([p for p in five if 0.10 <= p["score"] < 0.50], high)
                items[key.as_posix()] = {"shape": [h, w], "high": high, "low": low}

    scores, _ = v6.score(items, 5, sar_model, center, scale)
    # EXACT frozen SH17-calibrated threshold tau_high = 0.60 (ZERO CHV tuning!)
    _, sar_raw = v6.outputs(items, scores, 0.60, 0.60)
    sar_out = {
        k: {"positive": [dict(r, cls=FROM_PGR_CLS[r["cls"]], q=1.0) for r in doc["positive"]], "uncertain": []}
        for k, doc in sar_raw.items()
    }
    torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    return pgr_out, sar_out, {"images": len(files), "tiles_3view": tiles_3, "tiles_5view": tiles_3 + tiles_5, "seconds": sec}


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    cfg = cfg_for(42)
    teacher = YOLO(cfg["teacher"])
    pose = YOLO(cfg["pose"])

    weights = torch.load(V6_SAR, map_location="cpu", weights_only=True)
    sar_model = pgr.SAR(len(v6.SCHEMA[5][0]))
    sar_model.load_state_dict(weights["model"])
    sar_model.eval()
    center, scale = weights["center"], weights["scale"]

    # Check exact SHA-256 isolation across CHV splits & SH17 source_train
    sh17_hashes = {v["original_sha256"] for v in read("datasets/sh17/training_pixels.json")["images"].values()}
    tr_h = {sha(p) for p in chv_files("train")}
    va_h = {sha(p) for p in chv_files("val")}
    overlap_audit = {
        "train_val_exact_overlap": len(tr_h & va_h),
        "train_sh17_exact_overlap": len(tr_h & sh17_hashes),
        "val_sh17_exact_overlap": len(va_h & sh17_hashes),
    }
    print("CHV isolation audit:", overlap_audit, flush=True)

    # Warm GPU
    first = pgr.read_image(chv_files("train")[0])
    pgr.predict_boxes(teacher, [first], cfg, 640, 0.10, CHV_SOURCE_IDS)
    pgr.predict_boxes(teacher, [first], cfg, 320, 0.50, CHV_SOURCE_IDS)
    pgr.predict_pose(pose, [first], cfg)

    timings = {}
    for split in ("train", "val"):
        poses, pose_sec = build_pose(pose, split, cfg)
        base_out, sahi_out, sahi_t = build_sahi_and_baseline(teacher, split, cfg)
        pgr_out, sar_out, pgr_t = pgr_and_sar_2cls(teacher, split, poses, cfg, sar_model, center, scale)
        store(CACHE / f"chv_{split}_pgr.json", pgr_out)
        store(CACHE / f"chv_{split}_sar.json", sar_out)
        timings[split] = {"pose_seconds": pose_sec, "sahi": sahi_t, "pgr_sar": pgr_t}
        print(f"CHV offline {split}: base={sum(len(v['positive']) for v in base_out.values())}, "
              f"sahi={sum(len(v['positive']) for v in sahi_out.values())}, "
              f"pgr={sum(len(v['positive']) for v in pgr_out.values())}, "
              f"sar={sum(len(v['positive']) for v in sar_out.values())}", flush=True)

    val_ds = chv_dataset("val")
    src_m = eval_2cls(cfg["teacher"], ROOT / "source_only/val", cfg, val_ds)
    print("CHV Source Only Val:", src_m["original_coordinates"], "640 AP-S:", src_m["input_640"]["AP-S"], flush=True)

    quality = {name: measure_2cls(val_ds, read(CACHE / f"chv_val_{name}.json"))
               for name in ("baseline", "sahi", "pgr", "sar")}
    store(ROOT / "offline_receipt.json", {
        "sar_checkpoint": str(V6_SAR), "sar_sha256": sha(V6_SAR),
        "frozen_tau_high": 0.60, "zero_target_tuning": True,
        "overlap_audit": overlap_audit, "timings": timings, "val_pseudo_quality": quality,
    })
    print("CHV OFFLINE VAL PSEUDO QUALITY:", {k: (round(v["precision"]*100,2), round(v["recall"]*100,2), round(v["f1"]*100,2), round(v["small_recall"]*100,2)) for k, v in quality.items()}, flush=True)


if __name__ == "__main__":
    main()
