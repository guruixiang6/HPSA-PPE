"""Frozen zero-tuning V7.0 protocol for the blind high-res target domain: SH17 -> CHV."""
import hashlib
import json
from pathlib import Path
import random

from PIL import Image
import torch
from ultralytics.utils.loss import make_anchors

from hpsa_ppe.data import annotations, boxes_pixels, read_json
from hpsa_ppe import _cppe as formal
from hpsa_ppe._yolo import CommonLoss, padded

ROOT = Path("outputs/chv_initial")
CHV_ROOT = Path("datasets/chv")
CACHE = ROOT / "cache"
V6_SAR = Path("outputs/sar/sar_v6.pt")

# Verified CHV class mapping: 0,1,2,3 (4 helmet colors) -> 0 (Helmet); 4 (vest) -> 1 (Vest); 5 (person) ignored.
CHV_CLASSES = ("Helmet", "Vest")
CHV_SOURCE_IDS = (10, 16)  # SH17 raw IDs: 10=helmet, 16=safety-vest
CHV_RAW_MAP = {0: 0, 1: 0, 2: 0, 3: 0, 4: 1}
# Map between 2-class training IDs (0=Helmet, 1=Vest) and PGR's internal 3-class IDs (0=Helmet, 2=Vest)
TO_PGR_CLS = {0: 0, 1: 2}
FROM_PGR_CLS = {0: 0, 2: 1}

# CHV train = 1,064 images = 133 exact batches of 8 -> 20 epochs = 2,660 updates (matches Construction-PPE's 2,640!)
EPOCHS = 20
STEPS_PER_EPOCH = 133
STEPS = EPOCHS * STEPS_PER_EPOCH  # 2660
MID = (EPOCHS // 2) * STEPS_PER_EPOCH  # 1330 (Epoch 10 midpoint)
LR, ETA_MIN = 1e-4, 1e-5
SEEDS = (42, 43, 44)
UDA_MODES = ("baseline", "strong_ema_mt", "sahi", "pgr", "sar", "v7_full")
EMA_MODES = {"strong_ema_mt", "v7_full"}
ZOOM_MODES = {"v7_full"}
ALL_RUNS = tuple((m, s) for m in UDA_MODES for s in SEEDS) + (("oracle", 42),)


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
    cfg = formal.cfg_for(seed)
    cfg["epochs"] = EPOCHS
    cfg["seed"] = seed
    return cfg


def chv_files(split):
    from hpsa_ppe.data import split_paths
    name = "adapt" if split == "train" else split
    paths = split_paths("chv", name, f"images/{split}")
    expected = {"train": 1064, "val": 133, "test": 133}[split]
    if len(paths) != expected:
        raise ValueError(f"Expected {expected} CHV {split} images, got {len(paths)}")
    return paths


def chv_boxes_2cls(label_file, w, h):
    rows = []
    if not label_file.is_file():
        return rows
    for line in label_file.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        cid, xc, yc, bw, bh = map(float, line.split()[:5])
        cid = int(cid)
        if cid not in CHV_RAW_MAP:
            continue
        x1 = max(0.0, min(w, (xc - bw / 2.0) * w))
        y1 = max(0.0, min(h, (yc - bh / 2.0) * h))
        x2 = max(0.0, min(w, (xc + bw / 2.0) * w))
        y2 = max(0.0, min(h, (yc + bh / 2.0) * h))
        if x2 > x1 and y2 > y1:
            rows.append([CHV_RAW_MAP[cid], float(x1), float(y1), float(x2), float(y2)])
    return rows


def chv_dataset(split):
    out = {}
    for p in chv_files(split):
        with Image.open(p) as im:
            w, h = im.size
        lbl = CHV_ROOT / "labels" / split / (p.stem + ".txt")
        out[p.as_posix()] = {"shape": (h, w), "truth": chv_boxes_2cls(lbl, w, h)}
    return out


def sequence_for(seed):
    p = ROOT / f"sequence_seed{seed}.json"
    if p.is_file():
        return read(p)
    rng_s = random.Random(seed)
    rng_t = random.Random(seed + 1)
    rng_f = random.Random(seed + 2)
    ns, nt = 6479, 1064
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


def eval_2cls(checkpoint, dest, cfg, dataset):
    """Evaluate 17-class YOLO checkpoint strictly on the 2 shared CHV classes (Helmet=10, Vest=16)."""
    from contextlib import redirect_stdout
    from io import StringIO
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from ultralytics import YOLO
    import hpsa_ppe._detections as pgr
    import hpsa_ppe.evaluate as ev

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "metrics.json").is_file():
        return read(dest / "metrics.json")

    model = YOLO(checkpoint)
    assert model.model.model[-1].nc == 17
    keys = list(dataset)
    preds = {}
    raw_to_2 = {10: 0, 16: 1}
    for i in range(0, len(keys), 8):
        ks = keys[i:i + 8]
        bs = pgr.predict_boxes(model, [pgr.read_image(k) for k in ks], cfg, cfg["imgsz"], 0.001, CHV_SOURCE_IDS)
        for k, rows in zip(ks, bs, strict=True):
            preds[k] = [dict(r, cls=raw_to_2[r["raw_cls"]]) for r in rows]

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
