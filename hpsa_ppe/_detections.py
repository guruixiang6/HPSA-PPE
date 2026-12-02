"""Offline frozen-Teacher inference, part-guided recovery, and SAR training."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
from ultralytics import YOLO

from hpsa_ppe.data import SOURCE_IDS, annotations, boxes_pixels, config, ids_for, label_path, names
from hpsa_ppe.data import paths, read_json, save_json


IMAGE_MODE = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
COMMON = dict(zip(SOURCE_IDS, range(3)))
SUPPORT = (0, 11, 12)  # Person, hands, and head in the verified SH17 checkpoint
POSE_MIN = 0.35


def read_image(path):
    image = cv2.imread(str(path), IMAGE_MODE)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    overlap = (np.minimum(a[..., 2:], b[..., 2:]) -
               np.maximum(a[..., :2], b[..., :2])).clip(0).prod(axis=-1)
    a_area = (a[..., 2:] - a[..., :2]).prod(axis=-1)
    b_area = (b[..., 2:] - b[..., :2]).prod(axis=-1)
    return overlap / np.maximum(a_area + b_area - overlap, 1e-8)


def match(predictions, truth, threshold=0.5):
    """Greedy same-class matching in descending prediction-score order."""
    assigned = {}
    used = set()
    by_class = defaultdict(list)
    for j, gt in enumerate(truth):
        by_class[int(gt[0])].append(j)
    for i in sorted(range(len(predictions)), key=lambda j: -predictions[j]["score"]):
        pred = predictions[i]
        allowed = [j for j in by_class[pred["cls"]] if j not in used]
        if allowed:
            scores = iou(pred["box"], [truth[j][1:] for j in allowed])
            best = int(np.argmax(scores))
            if scores[best] >= threshold:
                gt = allowed[best]
                assigned[i] = (gt, float(scores[best]))
                used.add(gt)
    return assigned


@dataclass
class ROI:
    cls: int
    center: np.ndarray
    size: np.ndarray
    visibility: float
    group: int
    pose: bool

    def crop(self, width, height, factor=1.0):
        half = np.maximum(self.size * factor, 24.0) / 2
        x1, y1 = np.floor(self.center - half).astype(int)
        x2, y2 = np.ceil(self.center + half).astype(int)
        return max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)

    def distance(self, box):
        xy = np.asarray(box)
        center = (xy[:2] + xy[2:]) / 2
        return float(np.linalg.norm((center - self.center) / np.maximum(self.size / 2, 1)))


def pose_regions(people, width, height):
    regions = []
    for person in people:
        x1, y1, x2, y2 = person["box"]
        person_w, person_h = x2 - x1, y2 - y1
        keypoints = np.asarray(person["keypoints"])
        xy, conf = keypoints[:, :2], keypoints[:, 2]
        valid = conf >= POSE_MIN

        def add(cls, center, size, visibility):
            center = np.clip(center, [0, 0], [width - 1, height - 1])
            size = np.clip(size, [24, 24], [width, height])
            regions.append(ROI(cls, center, size, float(visibility), len(regions), True))

        if valid[:5].any():
            face = xy[:5][valid[:5]]
            spread = np.ptp(face, axis=0)
            head_size = max(spread[0] * 2.2, person_w * 0.28, person_h * 0.12)
            center = face.mean(axis=0) - [0, 0.25 * head_size]
            add(0, center, [head_size * 1.35, head_size * 1.25], conf[:5][valid[:5]].mean())
        for wrist, elbow in ((9, 7), (10, 8)):
            if valid[wrist]:
                offset = xy[wrist] - xy[elbow] if valid[elbow] else np.zeros(2)
                center = xy[wrist] + 0.2 * offset
                size = max(np.linalg.norm(offset) * 0.95, person_h * 0.13, person_w * 0.16)
                visibility = min(conf[wrist], conf[elbow]) if valid[elbow] else conf[wrist] * 0.75
                add(1, center, [size, size], visibility)
        torso_indices = [5, 6, 11, 12]
        if valid[[5, 6]].any() and valid[[11, 12]].any():
            visible = keypoints[torso_indices][valid[torso_indices]]
            torso_xy = visible[:, :2]
            spread = np.maximum(np.ptp(torso_xy, axis=0), [person_w * 0.5, person_h * 0.22])
            add(2, torso_xy.mean(axis=0), spread * [1.45, 1.30], visible[:, 2].mean())
    return regions


def fallback_regions(regions, detections):
    for detection in detections:
        if detection["raw_cls"] not in (11, 12) or detection["score"] < 0.3:
            continue
        cls = 1 if detection["raw_cls"] == 11 else 0
        box = np.asarray(detection["box"])
        if any(r.cls == cls and r.distance(box) <= 1.0 for r in regions):
            continue
        center = (box[:2] + box[2:]) / 2
        size = np.maximum((box[2:] - box[:2]) * 2.1, 24)
        regions.append(ROI(cls, center, size, 0.0, len(regions), False))


def predict_boxes(model, images, cfg, size, conf, classes, batch=16):
    results = model.predict(images, imgsz=size, conf=conf, iou=0.7, rect=False, max_det=300,
                            classes=list(classes), device=cfg["device"], batch=batch, verbose=False)
    return [[{"box": [float(x) for x in row[:4]], "score": float(row[4]), "raw_cls": int(row[5])}
             for row in result.boxes.data.cpu().tolist()] for result in results]


def predict_pose(model, images, cfg):
    results = model.predict(images, imgsz=cfg["imgsz"], conf=0.25, iou=0.7, rect=False,
                            max_det=50, device=cfg["device"], verbose=False)
    return [[{"box": box, "keypoints": keypoints}
             for box, keypoints in zip(r.boxes.xyxy.cpu().tolist(), r.keypoints.data.cpu().tolist())]
            for r in results]


def candidates_for_batch(teacher, images, global_boxes, people, cfg):
    detections = []
    all_regions = []
    selected_regions = []
    views = []
    crops = []
    for index, (image, full, pose) in enumerate(zip(images, global_boxes, people)):
        height, width = image.shape[:2]
        scale = cfg["imgsz"] / max(width, height)
        regions = pose_regions(pose, width, height)
        fallback_regions(regions, full)
        all_regions.append(regions)
        selected = set()
        selected_regions.append(selected)
        per_image = []
        for item in full:
            if item["raw_cls"] not in COMMON:
                continue
            cls = COMMON[item["raw_cls"]]
            nearby = min((r for r in regions if r.cls == cls), key=lambda r: r.distance(item["box"]), default=None)
            owner = nearby.group if nearby is not None and nearby.distance(item["box"]) <= 1.25 else None
            per_image.append(dict(item, cls=cls, view="global", group=owner, scale=scale))
        detections.append(per_image)
        for region in regions:
            existing = [p for p in per_image if p["group"] == region.group]
            reliable = any(p["score"] >= 0.65 and (min(np.subtract(p["box"][2:], p["box"][:2])) * scale >= 20)
                           for p in existing)
            if reliable:
                continue
            for view, factor in (("roi", 1.0), ("expanded", 1.35)):
                x1, y1, x2, y2 = region.crop(width, height, factor)
                if x2 - x1 < 12 or y2 - y1 < 12:
                    continue
                selected.add(region.group)
                crops.append(image[y1:y2, x1:x2].copy())
                views.append((index, region, view, (x1, y1), cfg["roi_imgsz"] / max(x2 - x1, y2 - y1)))
    for start in range(0, len(crops), 24):
        local = predict_boxes(teacher, crops[start:start + 24], cfg, cfg["roi_imgsz"], cfg["candidate_conf"],
                              SOURCE_IDS, batch=24)
        for proposals, (index, region, view, (x, y), scale) in zip(local, views[start:start + 24]):
            for p in proposals:
                if COMMON[p["raw_cls"]] != region.cls:
                    continue
                box = (np.asarray(p["box"]) + [x, y, x, y]).tolist()
                if region.distance(box) > 1.45:
                    continue
                # When two wrists share a crop, attach a detection only to the closer wrist.
                if region.cls == 1:
                    nearest = min((r for r in all_regions[index] if r.cls == 1), key=lambda r: r.distance(box))
                    if nearest.group != region.group:
                        continue
                detections[index].append(dict(p, box=box, cls=region.cls, view=view, group=region.group, scale=scale))
    outputs = []
    for image, per_image, regions, selected in zip(images, detections, all_regions, selected_regions):
        height, width = image.shape[:2]
        outputs.append(merge(per_image, regions, selected, width, height))
    return outputs


def merge(detections, regions, selected, width, height):
    remaining = sorted(detections, key=lambda d: -d["score"])
    output = []
    while remaining:
        leader, *rest = remaining
        support, remaining = [leader], []
        for other in rest:
            assigned_to_different_hands = (leader["cls"] == 1 and leader["group"] is not None
                                          and other["group"] is not None and leader["group"] != other["group"])
            threshold = 0.65 if leader["cls"] == 1 else 0.55
            if other["cls"] == leader["cls"] and not assigned_to_different_hands and iou(leader["box"], other["box"]) >= threshold:
                support.append(other)
            else:
                remaining.append(other)
        by_view = {}
        for p in support:
            by_view.setdefault(p["view"], p)
        per_view = [by_view.get(key) for key in ("global", "roi", "expanded")]
        scores = [p["score"] if p else 0.0 for p in per_view]
        agreements = [float(iou(a["box"], b["box"])) for i, a in enumerate(by_view.values())
                      for b in list(by_view.values())[i + 1:]]
        cls = leader["cls"]
        box = leader["box"]
        nearest = min((r for r in regions if r.cls == cls), key=lambda r: r.distance(box), default=None)
        area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-6)
        search_ran = nearest is not None and nearest.group in selected
        spatial = math.exp(-0.5 * nearest.distance(box)**2) if nearest else 0
        features = [
            leader["score"], *scores, *(float(p is not None) for p in per_view),
            max(agreements, default=0.0), float(np.mean(agreements)) if agreements else 0.0,
            float(bool(agreements)), len(by_view) / (3 if search_ran or len(by_view) > 1 else 1),
            float(search_ran), spatial, float(nearest is not None),
            nearest.visibility if nearest else 0.0, float(nearest is not None and nearest.pose),
            math.log1p(math.sqrt(area)), math.log1p(math.sqrt(area) * 640 / max(width, height)),
            math.log1p(math.sqrt(area) * leader["scale"]), *(float(cls == i) for i in range(3)),
        ]
        output.append(dict(leader, features=features, views={k: v["score"] for k, v in by_view.items()}))
    return output


def collect(split, teacher, pose, cfg, use_local):
    files = paths(split)
    Path("outputs/cppe_initial/cache").mkdir(parents=True, exist_ok=True)
    persons_path = Path("outputs/cppe_initial/cache", f"{split}_pose.json")
    cached_people = read_json(persons_path) if use_local and persons_path.is_file() else {}
    people = {} if use_local else None
    full_results, ours = {}, {}
    started = time.perf_counter()
    pose_seconds = local_seconds = full_seconds = 0.0
    for start in range(0, len(files), 8):
        selected = files[start:start + 8]
        images = [read_image(p) for p in selected]
        t = time.perf_counter()
        class_ids = (*SOURCE_IDS, *SUPPORT) if use_local else SOURCE_IDS
        boxes = predict_boxes(teacher, images, cfg, cfg["imgsz"], cfg["candidate_conf"], class_ids)
        full_seconds += time.perf_counter() - t
        for path, image, candidates in zip(selected, images, boxes):
            full_results[path.as_posix()] = {
                "shape": list(image.shape[:2]),
                "labels": [dict(p, cls=COMMON[p["raw_cls"]]) for p in candidates if p["raw_cls"] in COMMON],
            }
        if use_local:
            t = time.perf_counter()
            pending = [(p, im) for p, im in zip(selected, images) if p.as_posix() not in cached_people]
            if pending:
                predictions = predict_pose(pose, [im for _, im in pending], cfg)
                cached_people.update({p.as_posix(): r for (p, _), r in zip(pending, predictions)})
            batch_people = [cached_people[p.as_posix()] for p in selected]
            people.update({p.as_posix(): r for p, r in zip(selected, batch_people)})
            pose_seconds += time.perf_counter() - t
            t = time.perf_counter()
            optim = candidates_for_batch(teacher, images, boxes, batch_people, cfg)
            local_seconds += time.perf_counter() - t
            ours.update(dict(zip((p.as_posix() for p in selected), optim)))
        if start % 80 == 0:
            print(split, min(start + 8, len(files)), "/", len(files), flush=True)
    if use_local:
        save_json(persons_path, people)
        save_json(Path("outputs/cppe_initial/cache", f"{split}_candidates.json"), ours)
    save_json(Path("outputs/cppe_initial/cache", f"{split}_global.json"), full_results)
    save_json(Path("outputs/cppe_initial/cache", f"{split}_{'pgr' if use_local else 'baseline'}_time.json"), {
        "images": len(files), "wall_seconds": time.perf_counter() - started, "full_seconds": full_seconds,
        "pose_seconds": pose_seconds, "local_seconds": local_seconds,
    })
    return full_results, ours


class SAR(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(size, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.mlp(x).squeeze(-1)
