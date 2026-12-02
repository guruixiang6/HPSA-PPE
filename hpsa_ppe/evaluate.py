"""Target-val-only COCO and pseudolabel evaluations."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

from hpsa_ppe.data import CLASSES, COLORS, SOURCE_IDS, annotations, boxes_pixels, config, ids_for, label_path, names
from hpsa_ppe.data import paths, read_json, save_json
from hpsa_ppe._detections import COMMON, iou, match, predict_boxes, read_image


def validation(cfg):
    class_ids = ids_for(names(cfg["target_yaml"]))
    result = {}
    for path in paths("target_val"):
        with Image.open(path) as pic:
            width, height = pic.size
        result[path.as_posix()] = {
            "shape": (height, width),
            "truth": boxes_pixels(annotations(label_path(path), class_ids), width, height),
        }
    return result


def gap_closure(adapted, source_only, oracle):
    """Express the improvement as a fraction of the source-to-oracle gap."""
    gap = oracle - source_only
    if gap <= 0:
        raise ValueError("Oracle AP must exceed source-only AP.")
    return (adapted - source_only) / gap


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def small_truth(info, at_input_scale=False):
    scale = 640 / max(info["shape"]) if at_input_scale else 1
    return {i for i, g in enumerate(info["truth"]) if area(g[1:]) * scale**2 < 32**2}


def coco_metrics(dataset, predictions, input_scale=False):
    categories = [{"id": i + 1, "name": name} for i, name in enumerate(CLASSES)]
    images, annotations_coco, detections = [], [], []
    for image_id, (path, item) in enumerate(dataset.items(), 1):
        height, width = item["shape"]
        scale = 640 / max(width, height) if input_scale else 1.0
        images.append({"id": image_id, "height": round(height * scale), "width": round(width * scale)})

        def bbox(xyxy):
            x1, y1, x2, y2 = xyxy
            return [x1 * scale, y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale]

        for cls, *xyxy in item["truth"]:
            annotations_coco.append({"id": len(annotations_coco) + 1, "image_id": image_id, "category_id": cls + 1,
                                     "bbox": bbox(xyxy), "area": area(xyxy) * scale**2, "iscrowd": 0})
        for p in predictions[path]:
            detections.append({"image_id": image_id, "category_id": p["cls"] + 1,
                               "bbox": bbox(p["box"]), "score": p["score"]})
    with redirect_stdout(StringIO()):
        coco = COCO()
        coco.dataset = {"images": images, "categories": categories, "annotations": annotations_coco, "info": {}}
        coco.createIndex()
        if detections:
            dt = coco.loadRes(detections)
        else:
            dt = COCO()
            dt.dataset = {"images": images, "categories": categories, "annotations": []}
            dt.createIndex()
        evaluator = COCOeval(coco, dt, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    stats = evaluator.stats

    def valid(value):
        return float(value) if value >= 0 else None

    metrics = {"mAP50": valid(stats[1]), "mAP50:95": valid(stats[0]),
               "AP-S": valid(stats[3]), "AR-S": valid(stats[9]),
               "small_instances": sum(len(small_truth(x, input_scale)) for x in dataset.values())}
    for i, name in enumerate(CLASSES):
        p = evaluator.eval["precision"][:, :, i, 0, -1]
        p = p[p >= 0]
        metrics[f"AP-{name}"] = float(p.mean()) if len(p) else None
        metrics[f"small_{name}"] = sum(sum(x["truth"][j][0] == i for j in small_truth(x, input_scale))
                                        for x in dataset.values())
    return metrics


def evaluate_model(checkpoint, group, cfg):
    predictions = {}
    dataset = validation(cfg)
    keys = list(dataset)
    model = YOLO(checkpoint)
    if model.model.model[-1].nc != 17:
        raise ValueError(f"Incompatible detection head in {checkpoint}")
    for start in range(0, len(keys), 8):
        files = keys[start:start + 8]
        boxes = predict_boxes(model, [read_image(p) for p in files], cfg, cfg["imgsz"], 0.001, SOURCE_IDS)
        predictions.update({key: [dict(box, cls=COMMON[box["raw_cls"]]) for box in result]
                            for key, result in zip(files, boxes)})
    save_json(f"evaluation/{group}_predictions.json", predictions)
    native = coco_metrics(dataset, predictions)
    small_640 = coco_metrics(dataset, predictions, input_scale=True)
    save_json(f"evaluation/{group}_metrics.json", {"original_coordinates": native, "input_640": small_640})
    print(group, native, flush=True)
