"""Fit and freeze source-only SAR, then evaluate the prespecified target gate."""

from collections import Counter
from pathlib import Path

import torch

from hpsa_ppe._detections import SAR, iou, match
from hpsa_ppe.data import CLASSES, SOURCE_IDS, annotations, boxes_pixels, config, label_path, read_json, save_json
from hpsa_ppe.evaluate import small_truth, validation
from hpsa_ppe._pgr_views import BINARY, CACHE, FEATURES, ROOT, SOURCE_SPLITS, TARGET_SPLITS, collect, load_frozen


FLOOR = 0.1
HIGH_GRID = tuple(x / 100 for x in range(35, 101))
CONTINUOUS = tuple(i for i in range(len(FEATURES)) if i not in BINARY)
NEAREST = FEATURES.index("has_nearest")


def matrix(rows):
    x = torch.tensor([p["features"] for p in rows], dtype=torch.float32).reshape(-1, len(FEATURES))
    if not torch.isfinite(x).all() or not ((x[:, BINARY] == 0) | (x[:, BINARY] == 1)).all():
        raise ValueError("Invalid raw SAR features")
    return x


def fit_transform(x):
    return x[:, CONTINUOUS].mean(0), x[:, CONTINUOUS].std(0, unbiased=False).clamp_min(FLOOR)


def normalize(x, center, scale):
    z = x.clone()
    z[:, CONTINUOUS] = (x[:, CONTINUOUS] - center) / scale
    if not torch.isfinite(z).all() or not torch.equal(z[:, BINARY], x[:, BINARY]):
        raise ValueError("SAR normalization changed binary indicators or produced non-finite values")
    return z


def overlap(row, positives):
    peers = [p["box"] for p in positives if p["cls"] == row["cls"]]
    return bool(peers and (iou(row["box"], peers) >= 0.5).any())


def residual(candidates, anchors):
    return [row for row in candidates if not overlap(row, anchors)]


def assignment(anchors, rows, truth):
    initial = {j for j, _ in match(anchors, truth).values()}
    remaining = [j for j in range(len(truth)) if j not in initial]
    return initial, {i: (remaining[j], overlap) for i, (j, overlap) in
                     match(rows, [truth[j] for j in remaining]).items()}


def numeric_stats(x, z, q):
    missing = x[:, NEAREST] == 0
    values = q[missing]
    return {
        "rows": int(missing.sum()),
        "nonzero_q": int((values > 0).sum()),
        "min_q": float(values.min()) if len(values) else None,
        "max_q": float(values.max()) if len(values) else None,
        "max_abs_normalized": float(z[missing].abs().max()) if len(values) else None,
        "finite": bool(torch.isfinite(z).all() and torch.isfinite(q).all()),
        "binary_identity": bool(torch.equal(x[:, BINARY], z[:, BINARY])),
    }


def score(model, center, scale, inputs):
    flat = [r for v in inputs.values() for r in v["pgr"]]
    x = matrix(flat)
    z = normalize(x, center, scale)
    with torch.inference_mode():
        q = model(z).sigmoid()
    numbers = iter(q.tolist())
    results = {k: [dict(row, q=next(numbers)) for row in v["pgr"]] for k, v in inputs.items()}
    return results, numeric_stats(x, z, q)


def source_data(inputs, threshold):
    sources = {}
    for key, item in inputs.items():
        source_label = label_path(Path(key))
        if not source_label.is_file():
            raise FileNotFoundError(source_label)
        h, w = item["shape"]
        truth = boxes_pixels(annotations(source_label, SOURCE_IDS), w, h)
        anchors = [r for r in item["global"] if r["score"] >= threshold]
        sources[key] = {"truth": truth, "anchors": anchors, "residual": residual(item["pgr"], anchors)}
    return sources


def metrics(tp, predicted, truth):
    return {"tp": tp, "predicted": predicted, "truth": truth,
            "precision": tp / max(predicted, 1), "recall": tp / max(truth, 1),
            "f1": 2 * tp / max(predicted + truth, 1)}
