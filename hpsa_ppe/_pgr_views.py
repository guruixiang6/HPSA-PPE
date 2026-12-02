"""Use the frozen PGR implementation and record ROI-relative V5 features."""

import math
from pathlib import Path
import time
from unittest.mock import patch

from ultralytics import YOLO

import hpsa_ppe._detections as pgr
from hpsa_ppe.data import paths, read_json, save_json


ROOT = Path("outputs/three_views")
CACHE = ROOT / "cache"
SOURCE = ROOT / "sh17_sar_v5"
SOURCE_SPLITS = ("sar_fit_v5", "sar_cal_v5")
TARGET_SPLITS = ("target_train", "target_val")
FEATURES = (
    "teacher", "global_score", "roi_score", "expanded_score", "has_global",
    "has_roi", "has_exp", "max_agreement", "mean_agreement", "has_agree",
    "view_fraction", "search_ran", "spatial", "has_nearest", "visibility", "is_pose",
    "relative_image_size", "relative_roi_size", "log_area_640", "log_area_eff",
)
BINARY = tuple(FEATURES.index(key) for key in (
    "has_global", "has_roi", "has_exp", "has_agree", "search_ran", "has_nearest", "is_pose",
))
_BASE_MERGE = pgr.merge


def features_v5(detections, regions, selected, width, height):
    rows = _BASE_MERGE(detections, regions, selected, width, height)
    for row in rows:
        x1, y1, x2, y2 = row["box"]
        side = math.sqrt(max((x2 - x1) * (y2 - y1), 1e-6))
        nearest = min((r for r in regions if r.cls == row["cls"]),
                      key=lambda r: r.distance(row["box"]), default=None)
        relative_roi = side / math.sqrt(float(nearest.size[0] * nearest.size[1])) if nearest else 0.0
        prior = row["features"]
        if len(prior) != 22 or bool(prior[13]) != (nearest is not None):
            raise ValueError("Unexpected frozen PGR feature layout")
        row["features"] = prior[:16] + [side / max(width, height), relative_roi] + prior[17:19]
    return rows


def files_for(split):
    if split in SOURCE_SPLITS or split in TARGET_SPLITS:
        return paths(split)
    raise ValueError(f"Unsupported split {split}")


def collect(split, teacher, pose, cfg):
    output = CACHE / f"{split}_input.json"
    files = files_for(split)
    if output.is_file():
        document = read_json(output)
        if list(document["data"]) == [p.as_posix() for p in files] and document["features"] == list(FEATURES):
            return document["data"]
        raise ValueError(f"Existing V5 cache does not match {split}")
    stored_pose = Path("outputs/cppe_initial/cache", f"{split}_pose.json")
    pose_cache = read_json(stored_pose) if split in TARGET_SPLITS and stored_pose.is_file() else {}
    document = {}
    started = time.perf_counter()
    for start in range(0, len(files), 8):
        group = files[start:start + 8]
        images = [pgr.read_image(path) for path in group]
        full = pgr.predict_boxes(teacher, images, cfg, cfg["imgsz"], cfg["candidate_conf"],
                                 (*pgr.SOURCE_IDS, *pgr.SUPPORT))
        missing = [(f, image) for f, image in zip(group, images) if f.as_posix() not in pose_cache]
        if missing:
            people = pgr.predict_pose(pose, [x[1] for x in missing], cfg)
            pose_cache.update({f.as_posix(): p for (f, _), p in zip(missing, people)})
        with patch.object(pgr, "merge", features_v5):
            candidates = pgr.candidates_for_batch(
                teacher, images, full, [pose_cache[f.as_posix()] for f in group], cfg,
            )
        for path, image, boxes, rows in zip(group, images, full, candidates):
            document[path.as_posix()] = {
                "shape": list(image.shape[:2]),
                "global": [dict(p, cls=pgr.COMMON[p["raw_cls"]]) for p in boxes if p["raw_cls"] in pgr.COMMON],
                "pgr": rows,
            }
        if start % 80 == 0:
            print(split, min(start + len(group), len(files)), "/", len(files), flush=True)
    save_json(output, {"features": list(FEATURES), "seconds": time.perf_counter() - started, "data": document})
    return document


def load_frozen(cfg):
    teacher, pose = YOLO(cfg["teacher"]), YOLO(cfg["pose"])
    if teacher.model.model[-1].nc != 17 or tuple(teacher.names[i] for i in pgr.SOURCE_IDS) != (
        "helmet", "gloves", "safety-vest",
    ):
        raise ValueError("Unexpected frozen SH17 teacher checkpoint")
    return teacher, pose
