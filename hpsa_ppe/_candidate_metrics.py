"""Fit on SH17, freeze V5.3, then evaluate the prespecified target gates."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch

import hpsa_ppe._detections as pgr
from hpsa_ppe.data import CLASSES, config, read_json, save_json
from hpsa_ppe.evaluate import small_truth, validation
from hpsa_ppe import _sar_features as sar
from hpsa_ppe._fusion import edge_flags
from hpsa_ppe import pgr as flip


ROOT, CACHE = flip.ROOT, flip.CACHE
FROZEN = ROOT / "frozen_rule.json"
WEIGHT = ROOT / "weights/sar_v5_3.pt"
SMALL_ALPHA = .05


def measure(truth_by_file, anchors_by_file, output):
    counters = {name: Counter() for name in CLASSES}
    ious = []
    matched, small_by_file = {}, {}
    for key, doc in truth_by_file.items():
        truth = doc["truth"]
        small = small_truth(doc, at_input_scale=True)
        anchor = anchors_by_file[key]
        positive = output[key]["positive"]
        if any(a["box"] != r["box"] or a["cls"] != r["cls"] for a, r in zip(anchor, positive[:len(anchor)], strict=True)):
            raise ValueError("A frozen Teacher anchor changed")
        extra = positive[len(anchor):]
        initial, increments = sar.assignment(anchor, extra, truth)
        hits = {j: None for j in initial}
        hits.update({j: extra[i] for i, (j, _) in increments.items()})
        ious.extend(value for _, value in increments.values())
        matched[key] = hits
        small_by_file[key] = len(small & hits.keys())
        for idx, name in enumerate(CLASSES):
            ids = {j for j, obj in enumerate(truth) if obj[0] == idx}
            counters[name].update(truth=len(ids), small_truth=len(ids & small), tp=len(ids & hits.keys()),
                                  small_tp=len(ids & small & hits.keys()),
                                  predicted=sum(row["cls"] == idx for row in positive),
                                  increment_tp=sum(j in ids for j, _ in increments.values()),
                                  increment_high=sum(j in ids and x >= .75 for j, x in increments.values()),
                                  uncertain=sum(row["cls"] == idx for row in output[key]["uncertain"]))
    total = {field: sum(v[field] for v in counters.values()) for field in next(iter(counters.values()))}
    classes = {name: {**row, **sar.metrics(row["tp"], row["predicted"], row["truth"]),
                      "small_recall": row["small_tp"] / max(1, row["small_truth"])}
               for name, row in counters.items()}
    result = {**total, **sar.metrics(total["tp"], total["predicted"], total["truth"]),
              "small_recall": total["small_tp"] / max(1, total["small_truth"]),
              "added_median_iou": median(ious) if ious else None,
              "added_rate_iou75": total["increment_high"] / len(ious) if ious else 0.,
              "classes": classes}
    return result, matched, small_by_file
