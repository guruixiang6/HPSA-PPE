"""Frozen zero-tuning unified Weak->Strong protocol for Benchmark 3: Construction-PPE -> CHV
(Different Source Domain: 12-class cppe_yolo8n.pt + cppe-fitted sar_cppe.pt -> CHV 2 classes Helmet/Vest)."""
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

import hpsa_ppe._detections as pgr
import hpsa_ppe.evaluate as ev
from hpsa_ppe import _chv as chv_proto
from hpsa_ppe._sar_features import residual
from hpsa_ppe._fusion import trace_merge
from hpsa_ppe import pgr as flip
from hpsa_ppe import residual_sar as v6

ROOT = Path("outputs/cppe_to_chv")
CACHE = ROOT / "cache"
WEIGHTS_DIR = ROOT / "weights"
SOURCE_CKPT = WEIGHTS_DIR / "cppe_yolo8n.pt"
SAR_CKPT = WEIGHTS_DIR / "sar_cppe.pt"
COCO_INIT = Path("weights/yolov8n.pt")

# Construction-PPE 12-class native IDs: 0=helmet, 1=gloves, 2=vest, 5=Person
CPPE_CHV_SOURCE_IDS = (0, 2)  # Active shared channels in 12-class head
CPPE_SUPPORT_IDS = (5,)       # Person box fallback
CHV_CLASSES = ("Helmet", "Vest")
RAW_TO_2 = {0: 0, 2: 1}
FROM_PGR_CLS = {0: 0, 2: 1}

EPOCHS = 20
STEPS_PER_EPOCH = 133
STEPS = EPOCHS * STEPS_PER_EPOCH  # 2660
REFRESH_STEPS = (7 * STEPS_PER_EPOCH, 14 * STEPS_PER_EPOCH)  # 931, 1862
LR, ETA_MIN = 1e-4, 1e-5
SEEDS = (42, 43, 44)
UDA_METHODS = ("hpsa_ppe", "baseline_ws", "sahi_ws", "ddt", "diffalign", "mgpl")
ALL_RUNS = tuple((m, s) for s in SEEDS for m in UDA_METHODS) + tuple(("oracle", s) for s in SEEDS)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def store(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cfg_for(seed):
    cfg = chv_proto.cfg_for(seed)
    cfg["epochs"] = EPOCHS
    cfg["seed"] = seed
    return cfg


def folder(method, seed):
    return ROOT / f"{method}_seed{seed}"


def primary_ckpt(method):
    return "last.pt" if method == "oracle" else "ema_last.pt"


def init_from_cppe(cfg):
    from ultralytics.cfg import get_cfg
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    yolo = YOLO(str(SOURCE_CKPT))
    model = yolo.model
    assert model.model[-1].nc == 12, f"Expected 12-class cppe head, got {model.model[-1].nc}"
    model.args = get_cfg()
    device = torch.device(cfg["device"])
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(True)
    return model, device


def sequence_for(seed):
    p = ROOT / f"sequence_seed{seed}.json"
    if p.is_file():
        return read(p)
    rng_s = random.Random(seed)
    rng_t = random.Random(seed + 1)
    rng_f = random.Random(seed + 2)
    ns, nt = 700, 1064  # Construction-PPE train = 700, CHV train = 1,064
    target_batches = []
    for _ in range(EPOCHS):
        order = list(range(nt))
        rng_t.shuffle(order)
        target_batches.extend(order[j:j + 8] for j in range(0, nt, 8))
    assert len(target_batches) == STEPS
    source_exposure = STEPS * 8
    source_order = []
    while len(source_order) < source_exposure:
        order = list(range(ns))
        rng_s.shuffle(order)
        source_order.extend(order)
    source_order = source_order[:source_exposure]
    source_batches = [source_order[j:j + 8] for j in range(0, source_exposure, 8)]
    source = [[(i, rng_f.random() < 0.5) for i in b] for b in source_batches]
    target = [[(i, rng_f.random() < 0.5) for i in b] for b in target_batches]
    digest = hashlib.sha256(json.dumps({"source": source, "target": target}, separators=(",", ":")).encode()).hexdigest()
    doc = {"seed": seed, "steps": STEPS, "sha256": digest, "source": source, "target": target}
    store(p, doc)
    return doc


def person_fallback_hv(regions, detections):
    """Fallback ROIs from Construction-PPE's Person class (raw_cls==5) when Pose misses a worker."""
    for det in detections:
        if det["raw_cls"] != 5 or det["score"] < 0.30:
            continue
        x1, y1, x2, y2 = det["box"]
        pw, ph = x2 - x1, y2 - y1
        if pw < 8 or ph < 12:
            continue
        # Head ROI (cls=0)
        head_box = np.array([x1 + 0.15 * pw, y1, x2 - 0.15 * pw, y1 + 0.25 * ph])
        if not any(r.cls == 0 and r.distance(head_box) <= 1.0 for r in regions):
            hc = (head_box[:2] + head_box[2:]) / 2.0
            hs = np.maximum((head_box[2:] - head_box[:2]) * 1.8, 24.0)
            regions.append(pgr.ROI(0, hc, hs, 0.0, len(regions), False))
        # Torso ROI (cls=2)
        torso_box = np.array([x1 + 0.05 * pw, y1 + 0.18 * ph, x2 - 0.05 * pw, y1 + 0.65 * ph])
        if not any(r.cls == 2 and r.distance(torso_box) <= 1.0 for r in regions):
            tc = (torso_box[:2] + torso_box[2:]) / 2.0
            ts = np.maximum((torso_box[2:] - torso_box[:2]) * 1.4, 24.0)
            regions.append(pgr.ROI(2, tc, ts, 0.0, len(regions), False))


def run_pgr_sar_cppe_2cls(teacher, files, poses, cfg, sar_ckpt_path):
    """Run exact frozen PGR + 5-view Residual-SAR (sar_cppe.pt, tau_high=0.60) with 12-class cppe teacher."""
    weights = torch.load(sar_ckpt_path, map_location="cpu", weights_only=True)
    sar_model = pgr.SAR(len(v6.SCHEMA[5][0]))
    sar_model.load_state_dict(weights["model"])
    sar_model.eval()
    center, scale = weights["center"], weights["scale"]

    orig_pose_regions = pgr.pose_regions
    orig_predict = pgr.predict_boxes
    flip_predict = flip.PREDICT
    cppe_common = {0: 0, 2: 2}

    def pose_regions_hv(people, w, h):
        return [r for r in orig_pose_regions(people, w, h) if r.cls in (0, 2)]

    def pred_hv(model, imgs, c, size, conf, classes, batch=16):
        return orig_predict(model, imgs, c, size, conf, CPPE_CHV_SOURCE_IDS if size == 320 else classes, batch=batch)

    def flip_hv(model, imgs, c, size, conf, classes, batch=16):
        return flip_predict(model, imgs, c, size, conf, CPPE_CHV_SOURCE_IDS if size == 320 else classes, batch=batch)

    pgr_out, items = {}, {}
    with (
        patch.object(pgr, "COMMON", cppe_common),
        patch.object(pgr, "SOURCE_IDS", CPPE_CHV_SOURCE_IDS),
        patch.object(pgr, "SUPPORT", CPPE_SUPPORT_IDS),
        patch.object(pgr, "pose_regions", pose_regions_hv),
        patch.object(pgr, "fallback_regions", person_fallback_hv),
    ):
        for i in range(0, len(files), 8):
            group = files[i:i + 8]
            imgs = [pgr.read_image(x) for x in group]
            full = orig_predict(teacher, imgs, cfg, 640, 0.10, (*CPPE_CHV_SOURCE_IDS, *CPPE_SUPPORT_IDS), batch=8)
            people = [poses[x.as_posix()] for x in group]
            with patch.object(pgr, "merge", flip.capture):
                with patch.object(pgr, "predict_boxes", pred_hv):
                    originals = pgr.candidates_for_batch(teacher, imgs, full, people, cfg)
                with patch.object(pgr, "predict_boxes", flip.flip_predictions), patch.object(flip, "PREDICT", flip_hv):
                    mirrored = pgr.candidates_for_batch(teacher, imgs, full, people, cfg)
            for key, global_rows, old, new in zip(group, full, originals, mirrored, strict=True):
                det, regions, selected, w, h = old
                reflected = [dict(p, view=p["view"] + "_flip") for p in new[0] if p["view"] != "global"]
                three = [r for r in trace_merge(*old) if r["cls"] in (0, 2)]
                five = [r for r in flip.merge(det + reflected, regions, selected, w, h) if r["cls"] in (0, 2)]
                anchors = [dict(row, cls=cppe_common[row["raw_cls"]], q=1.0) for row in global_rows
                           if row["raw_cls"] in cppe_common and row["score"] >= 0.50]
                high = v6.high_set(anchors, three)
                low = residual([p for p in five if 0.10 <= p["score"] < 0.50], high)
                pgr_out[key.as_posix()] = {
                    "positive": [dict(r, cls=FROM_PGR_CLS[r["cls"]], q=1.0) for r in high],
                    "uncertain": [],
                }
                items[key.as_posix()] = {"shape": [h, w], "high": high, "low": low}

    scores, _ = v6.score(items, 5, sar_model, center, scale)
    _, sar_raw = v6.outputs(items, scores, 0.60, 0.60)
    sar_out = {
        k: {"positive": [dict(r, cls=FROM_PGR_CLS[r["cls"]], q=1.0) for r in doc["positive"]], "uncertain": []}
        for k, doc in sar_raw.items()
    }
    return pgr_out, sar_out


def eval_cppe_2cls(checkpoint, dest, cfg, dataset):
    """Evaluate 12-class cppe_yolo8n checkpoint strictly on CHV's 2 shared classes (0=Helmet, 2=Vest)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "metrics.json").is_file():
        return read(dest / "metrics.json")

    model = YOLO(checkpoint)
    assert model.model.model[-1].nc == 12
    keys = list(dataset)
    preds = {}
    for i in range(0, len(keys), 8):
        ks = keys[i:i + 8]
        bs = pgr.predict_boxes(model, [pgr.read_image(k) for k in ks], cfg, cfg["imgsz"], 0.001, CPPE_CHV_SOURCE_IDS)
        for k, rows in zip(ks, bs, strict=True):
            preds[k] = [dict(r, cls=RAW_TO_2[r["raw_cls"]]) for r in rows]

    def run_coco(input_scale):
        categories = [{"id": i + 1, "name": n} for i, n in enumerate(CHV_CLASSES)]
        images, anns, dets = [], [], []
        for img_id, (k, item) in enumerate(dataset.items(), 1):
            h, w = item["shape"]
            sc = 640.0 / max(w, h) if input_scale else 1.0
            images.append({"id": img_id, "height": round(h * sc), "width": round(w * sc)})
            for cls, x1, y1, x2, y2 in item["truth"]:
                anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": cls + 1,
                             "bbox": [x1 * sc, y1 * sc, (x2 - x1) * sc, (y2 - y1) * sc],
                             "area": (x2 - x1) * (y2 - y1) * (sc ** 2), "iscrowd": 0})
            for r in preds[k]:
                x1, y1, x2, y2 = r["box"]
                dets.append({"image_id": img_id, "category_id": r["cls"] + 1,
                             "bbox": [x1 * sc, y1 * sc, (x2 - x1) * sc, (y2 - y1) * sc], "score": r["score"]})
        with redirect_stdout(StringIO()):
            coco = COCO()
            coco.dataset = {"images": images, "categories": categories, "annotations": anns, "info": {}}
            coco.createIndex()
            dt = coco.loadRes(dets) if dets else COCO()
            if not dets:
                dt.dataset = {"images": images, "categories": categories, "annotations": []}
                dt.createIndex()
            ev_obj = COCOeval(coco, dt, "bbox")
            ev_obj.evaluate()
            ev_obj.accumulate()
            ev_obj.summarize()
        st = ev_obj.stats
        out = {
            "mAP50": float(st[1]) if st[1] >= 0 else None,
            "mAP50:95": float(st[0]) if st[0] >= 0 else None,
            "AP-S": float(st[3]) if st[3] >= 0 else None,
            "AR-S": float(st[9]) if st[9] >= 0 else None,
            "small_instances": sum(len(ev.small_truth(x, input_scale)) for x in dataset.values()),
        }
        for i, name in enumerate(CHV_CLASSES):
            p = ev_obj.eval["precision"][:, :, i, 0, -1]
            p = p[p >= 0]
            out[f"AP-{name}"] = float(p.mean()) if len(p) else None
        return out

    res = {"original_coordinates": run_coco(False), "input_640": run_coco(True)}
    store(dest / "predictions.json", preds)
    store(dest / "metrics.json", res)
    return res
