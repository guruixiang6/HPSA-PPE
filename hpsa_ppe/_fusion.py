"""Replay frozen PGR, fuse accepted coordinates, and audit source and target separately."""

import argparse
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch

import hpsa_ppe._detections as pgr
from hpsa_ppe.data import CLASSES, config, read_json, save_json
from hpsa_ppe.evaluate import validation
from hpsa_ppe import _pgr_views as v5
from hpsa_ppe import _sar_features as sar


ROOT = Path("outputs/three_view_fusion")
CACHE = ROOT / "cache"
MODEL = v5.ROOT / "weights/sar_v5.pt"
FROZEN = ROOT / "frozen_rule.json"
MERGE_V5 = v5.features_v5
ZOOM = {"roi": 1.0, "expanded": 1.35}
# Try the requested example first. Any fallback uses only the SH17 calibration set.
SOURCE_RULES = ((.03, .15), (.02, .15), (.04, .15), (.03, .10), (.03, .25))


def trace_merge(detections, regions, selected, width, height):
    rows = MERGE_V5(detections, regions, selected, width, height)
    remaining = sorted(detections, key=lambda d: -d["score"])
    roi_by_group = {r.group: r for r in regions}
    for row in rows:
        leader, *rest = remaining
        by_view, remaining = {leader["view"]: leader}, []
        threshold = .65 if leader["cls"] == 1 else .55
        for other in rest:
            different_hands = (leader["cls"] == 1 and leader["group"] is not None
                               and other["group"] is not None and leader["group"] != other["group"])
            if other["cls"] == leader["cls"] and not different_hands and pgr.iou(leader["box"], other["box"]) >= threshold:
                by_view.setdefault(other["view"], other)
            else:
                remaining.append(other)
        if (any(row[key] != value for key, value in leader.items())
                or row["views"] != {view: p["score"] for view, p in by_view.items()}):
            raise ValueError("Traced PGR clustering differs from the frozen merge")
        row["view_boxes"] = {}
        for view, p in by_view.items():
            crop = roi_by_group[p["group"]].crop(width, height, ZOOM[view]) if view in ZOOM else None
            row["view_boxes"][view] = {"box": p["box"], "score": p["score"],
                                       "crop": [int(coord) for coord in crop] if crop else None}
    if remaining:
        raise ValueError("Trace left unmatched PGR candidates")
    return rows


def edge_flags(view, shape, fraction):
    if view["crop"] is None:
        return []
    height, width = shape
    l, t, r, b = view["crop"]
    x1, y1, x2, y2 = view["box"]
    dx, dy = fraction * (r - l), fraction * (b - t)
    return [name for name, artificial, distance, margin in (
        ("left", l > 0, x1 - l, dx), ("top", t > 0, y1 - t, dy),
        ("right", r < width, r - x2, dx), ("bottom", b < height, b - y2, dy),
    ) if artificial and distance <= margin]
