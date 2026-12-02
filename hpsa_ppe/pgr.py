"""Five-view pose-guided ROI refinement and candidate consistency features."""

from hashlib import file_digest
from itertools import combinations, product
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

import hpsa_ppe._detections as pgr
from hpsa_ppe.data import read_json, save_json
from hpsa_ppe import _pgr_views as v5
from hpsa_ppe._fusion import edge_flags


ROOT = Path("outputs/five_views")
CACHE = ROOT / "cache"
CONT_NAMES = ("leader_score", "global_score", "local_orig_max", "local_flip_max", "max_agreement",
              "mean_agreement", "local_flip_iou", "view_fraction", "spatial", "visibility", "relative_image_size",
              "relative_roi_size", "log_area_640", "log_area_eff")
BIN_NAMES = ("has_global", "has_local_orig", "has_local_flip", "has_local_flip_agree", "has_agree",
             "search_ran", "has_nearest", "is_pose")
FEATURES = CONT_NAMES + BIN_NAMES
BINARY = tuple(range(len(CONT_NAMES), len(FEATURES)))
CONTINUOUS = tuple(range(len(CONT_NAMES)))
VIEWS = ("global", "roi", "roi_flip", "expanded", "expanded_flip")
ORIGINAL = ("roi", "expanded")
FLIPPED = ("roi_flip", "expanded_flip")
ZOOM = {"roi": 1.0, "roi_flip": 1.0, "expanded": 1.35, "expanded_flip": 1.35}
PREDICT = pgr.predict_boxes


def mirror_box(box, width):
    x1, y1, x2, y2 = box
    return [width - x2, y1, width - x1, y2]


def project(box, crop):
    x1, y1 = crop[:2]
    return [box[0] + x1, box[1] + y1, box[2] + x1, box[3] + y1]


def tests():
    crop = (21, 7, 121, 67)
    shape = (80, 160)
    local = [2, 11, 48, 29]
    flipped = mirror_box(local, 100)
    assert flipped == [52, 11, 98, 29]
    restored = project(mirror_box(flipped, 100), crop)
    assert restored == [23, 18, 69, 36] == project(local, crop)
    assert edge_flags({"box": restored, "crop": crop}, shape, .03) == ["left"]
    assert edge_flags({"box": project(flipped, crop), "crop": crop}, shape, .03) == ["right"]
    boundary = (0, 7, 100, 67)
    assert edge_flags({"box": project(local, boundary), "crop": boundary}, shape, .03) == []
    save_json(ROOT / "flip_tests.json", {"passed": True, "non_symmetric_box": local, "restored": restored,
                                         "body": "round trip, flipped edge swap, full-image edge excluded"})
    print("PASS: non-symmetric ROI flip round trip and crop-edge consistency.", flush=True)


def flip_predictions(model, crops, cfg, size, conf, classes, batch=16):
    mirrored = [np.ascontiguousarray(crop[:, ::-1]) for crop in crops]
    detections = PREDICT(model, mirrored, cfg, size, conf, classes, batch=batch)
    return [[dict(item, box=mirror_box(item["box"], crop.shape[1])) for item in found]
            for crop, found in zip(crops, detections, strict=True)]


def capture(detections, regions, selected, width, height):
    return detections, regions, selected, width, height


def merge(detections, regions, selected, width, height):
    remaining = sorted(detections, key=lambda row: -row["score"])
    groups = {r.group: r for r in regions}
    output = []
    while remaining:
        leader, *rest = remaining
        by_view = {leader["view"]: leader}
        remaining = []
        threshold = .65 if leader["cls"] == 1 else .55
        for other in rest:
            separate_hands = (leader["cls"] == 1 and leader["group"] is not None and other["group"] is not None
                              and leader["group"] != other["group"])
            if other["cls"] == leader["cls"] and not separate_hands and pgr.iou(leader["box"], other["box"]) >= threshold:
                by_view.setdefault(other["view"], other)
            else:
                remaining.append(other)
        output.append(describe(leader, by_view, regions, groups, selected, width, height))
    return output


def describe(leader, views, regions, groups, selected, width, height):
    def agreement(x, y):
        return float(pgr.iou(x["box"], y["box"]))

    originals = [views[v] for v in ORIGINAL if v in views]
    flips = [views[v] for v in FLIPPED if v in views]
    agreement_all = [agreement(a, b) for a, b in combinations(views.values(), 2)]
    agreement_flip = [agreement(a, b) for a, b in product(originals, flips)]
    score_orig = max((r["score"] for r in originals), default=0.)
    score_flip = max((r["score"] for r in flips), default=0.)
    nearest = min((r for r in regions if r.cls == leader["cls"]), key=lambda r: r.distance(leader["box"]), default=None)
    x1, y1, x2, y2 = leader["box"]
    side = math.sqrt(max((x2 - x1) * (y2 - y1), 1e-6))
    searched = nearest is not None and nearest.group in selected
    spatial = math.exp(-0.5 * nearest.distance(leader["box"])**2) if nearest else 0.
    roi_relative = side / math.sqrt(float(nearest.size[0] * nearest.size[1])) if nearest else 0.
    features = [
        leader["score"], views.get("global", {}).get("score", 0.), score_orig, score_flip,
        max(agreement_all, default=0.), float(np.mean(agreement_all)) if agreement_all else 0.,
        max(agreement_flip, default=0.), len(views) / (5 if searched or len(views) > 1 else 1),
        spatial, nearest.visibility if nearest else 0., side / max(width, height), roi_relative,
        math.log1p(side * 640 / max(width, height)), math.log1p(side * leader["scale"]),
        *map(float, ("global" in views, bool(originals), bool(flips), bool(agreement_flip),
                     bool(agreement_all), searched, nearest is not None, nearest is not None and nearest.pose)),
    ]
    trace = {}
    for view, row in views.items():
        crop = groups[row["group"]].crop(width, height, ZOOM[view]) if view in ZOOM else None
        trace[view] = dict(box=row["box"], score=row["score"], crop=[int(x) for x in crop] if crop else None)
    return dict(leader, features=features, view_boxes=trace, views={view: row["score"] for view, row in views.items()})


def collect(split, teacher, pose, cfg):
    file = CACHE / f"{split}_input.json"
    files = v5.files_for(split)
    source = split in v5.SOURCE_SPLITS
    expected_count = {"sar_fit_v5": 280, "sar_cal_v5": 120, "target_train": 700, "target_val": 100}
    if len(files) != expected_count[split] or len(set(files)) != len(files):
        raise ValueError(f"Unexpected split {split}")
    if file.is_file():
        frozen = read_json(file)
        if frozen["features"] != list(FEATURES) or list(frozen["data"]) != [p.as_posix() for p in files]:
            raise ValueError("Incompatible V5.3 replay cache")
        return frozen["data"]

    pose_file = CACHE / f"{split}_pose.json" if source else Path("outputs/cppe_initial/cache", f"{split}_pose.json")
    poses = read_json(pose_file) if pose_file.is_file() else {}
    frozen_original = read_json(v5.CACHE / f"{split}_input.json")["data"]
    entries = {}
    for offset in range(0, len(files), 8):
        group = files[offset:offset + 8]
        imgs = [pgr.read_image(p) for p in group]
        full = PREDICT(teacher, imgs, cfg, cfg["imgsz"], cfg["candidate_conf"], (*pgr.SOURCE_IDS, *pgr.SUPPORT))
        missing = [(p, image) for p, image in zip(group, imgs, strict=True) if p.as_posix() not in poses]
        if missing:
            inferred = pgr.predict_pose(pose, [image for _, image in missing], cfg)
            poses.update((p.as_posix(), result) for (p, _), result in zip(missing, inferred, strict=True))
        people = [poses[p.as_posix()] for p in group]
        with patch.object(pgr, "merge", capture):
            originals = pgr.candidates_for_batch(teacher, imgs, full, people, cfg)
            with patch.object(pgr, "predict_boxes", flip_predictions):
                reflected = pgr.candidates_for_batch(teacher, imgs, full, people, cfg)
        for path, full_rows, original, reflect in zip(group, full, originals, reflected, strict=True):
            key = path.as_posix()
            old_detections, regions, selected, width, height = original
            detections = old_detections + [dict(row, view=row["view"] + "_flip") for row in reflect[0] if row["view"] != "global"]
            if reflect[2:] != original[2:]:
                raise ValueError(f"Flipped and unflipped replay used different ROI searches: {key}")
            shape = [height, width]
            globals_ = [dict(p, cls=pgr.COMMON[p["raw_cls"]]) for p in full_rows if p["raw_cls"] in pgr.COMMON]
            replay = {"shape": shape, "global": globals_, "pgr": v5.features_v5(*original)}
            if replay != frozen_original[key]:
                raise ValueError(f"Unflipped replay differs from frozen V5 candidates: {key}")
            entries[key] = {"shape": shape, "global": globals_,
                            "pgr": merge(detections, regions, selected, width, height)}
        if offset % 80 == 0:
            print(split, min(offset + len(group), len(files)), "/", len(files), flush=True)
    save_json(pose_file, poses)
    save_json(file, {"features": list(FEATURES), "original_v5_reproduced": True, "data": entries})
    return entries
