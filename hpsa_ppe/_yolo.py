"""Fixed-step YOLOv8 source/target optimization with optional UAS."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from ultralytics.cfg import get_cfg
from ultralytics.utils.loss import v8DetectionLoss, make_anchors

from hpsa_ppe._detections import read_image
from hpsa_ppe.data import SOURCE_IDS, annotations, boxes_pixels, config, label_path, paths, read_json, save_json


def transform(image, targets, size, flip):
    height, width = image.shape[:2]
    factor = size / max(height, width)
    new_w, new_h = round(width * factor), round(height * factor)
    left, top = round((size - new_w) / 2 - 0.1), round((size - new_h) / 2 - 0.1)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top + new_h, left:left + new_w] = resized
    rows = np.asarray(targets, dtype=np.float32).reshape(-1, 6)
    rows[:, [1, 3]] = rows[:, [1, 3]] * (new_w / width) + left
    rows[:, [2, 4]] = rows[:, [2, 4]] * (new_h / height) + top
    if flip:
        canvas = canvas[:, ::-1]
        rows[:, [1, 3]] = size - rows[:, [3, 1]]
    canvas = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1))
    return torch.from_numpy(canvas), torch.from_numpy(rows)


class TrainingImages(Dataset):
    def __init__(self, split, size, group=None):
        self.files = paths(split)
        self.size = size
        self.pseudo = read_json(f"cache/{split}_{group}.json") if group else None
        if group and set(self.pseudo) != {p.as_posix() for p in self.files}:
            raise ValueError(f"{group} pseudo-label keys must include every target image")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, key):
        index, flip = key
        path = self.files[index]
        image = read_image(path)
        if self.pseudo is None:
            height, width = image.shape[:2]
            positive = boxes_pixels(annotations(label_path(path), SOURCE_IDS), width, height)
            rows = [box + [1.0] for box in positive]
            uncertain_count = 0
        else:
            pseudo = self.pseudo[path.as_posix()]
            positives = [[p["cls"], *p["box"], p.get("q", 1.0)] for p in pseudo["positive"]]
            uncertain = [[p["cls"], *p["box"], 1.0] for p in pseudo["uncertain"]]
            rows = positives + uncertain
            uncertain_count = len(uncertain)
        pixels, boxes = transform(image, rows, self.size, flip)
        cut = len(boxes) - uncertain_count
        return pixels, boxes[:cut], boxes[cut:]


def collate(rows):
    pixels, positive, uncertain = zip(*rows)
    return torch.stack(pixels), positive, uncertain


def schedule(cfg, ns, nt):
    rng_s = random.Random(cfg["seed"])
    rng_t = random.Random(cfg["seed"] + 1)
    flip = random.Random(cfg["seed"] + 2)
    target_epochs = []
    target_batch = cfg["target_batch"]
    for _ in range(cfg["epochs"]):
        order = list(range(nt))
        rng_t.shuffle(order)
        tail = -nt % target_batch
        order += order[:tail]
        target_epochs.extend(order[j:j + target_batch] for j in range(0, len(order), target_batch))
    source_exposure = len(target_epochs) * cfg["source_batch"]
    source_order = []
    while len(source_order) < source_exposure:
        order = list(range(ns))
        rng_s.shuffle(order)
        source_order.extend(order)
    source_order = source_order[:source_exposure]
    source_batches = [source_order[j:j + cfg["source_batch"]] for j in range(0, source_exposure, cfg["source_batch"])]
    probability = cfg["flip_probability"]
    source = [[(i, flip.random() < probability) for i in batch] for batch in source_batches]
    target = [[(i, flip.random() < probability) for i in batch] for batch in target_epochs]
    return source, target


def padded(rows, device):
    count = max(map(len, rows), default=0)
    result = torch.zeros((len(rows), count, 6), dtype=torch.float32)
    valid = torch.zeros((len(rows), count), dtype=torch.bool)
    for i, boxes in enumerate(rows):
        result[i, :len(boxes)] = boxes
        valid[i, :len(boxes)] = True
    return result.to(device), valid.to(device)


class CommonLoss(v8DetectionLoss):
    """Preserve YOLOv8's assignment and soft labels, with three active class channels."""

    def __init__(self, model, eta):
        super().__init__(model)
        self.common = torch.tensor(SOURCE_IDS, dtype=torch.long, device=self.device)
        self.eta = eta

    def class_weights_for_image(self, axes, uncertain, fg_mask, labels, quality):
        weights = torch.ones((len(axes), 3), device=self.device)
        if len(uncertain):
            boxes = uncertain[:, 1:5]
            inside = ((axes[None, :, :] >= boxes[:, None, :2]) &
                      (axes[None, :, :] <= boxes[:, None, 2:])).all(dim=-1)
            affected = (inside[:, :, None] & (uncertain[:, 0, None, None] ==
                                               torch.arange(3, device=self.device)[None, None, :])).any(0)
            weights.masked_fill_(affected, self.eta)
        for index, label in enumerate(SOURCE_IDS):
            positive = fg_mask & (labels == label)
            weights[:, index] = torch.where(positive, quality, weights[:, index])
        return weights

    def forward(self, preds, positive, uncertain):
        distributions = preds["boxes"].permute(0, 2, 1).contiguous()
        scores = preds["scores"].permute(0, 2, 1).contiguous()
        anchors, strides = make_anchors(preds["feats"], self.stride, 0.5)
        gt, mask = padded(positive, self.device)
        gt_classes = self.common[gt[..., 0].long()].unsqueeze(-1)
        pred_boxes = self.bbox_decode(anchors, distributions)
        labels, boxes, target_scores, fg_mask, matched = self.assigner(
            scores.detach().sigmoid(), (pred_boxes.detach() * strides).float(),
            anchors * strides, gt_classes, gt[..., 1:5], mask.unsqueeze(-1),
        )
        denominator = target_scores.sum().clamp(min=1.0)
        if gt.shape[1]:
            qualities = torch.where(fg_mask, gt[..., 5].gather(1, matched.long()), 1.0)
        else:
            qualities = torch.ones_like(fg_mask, dtype=torch.float32)
        coords = (anchors * strides).float()
        active_scores = target_scores.index_select(-1, self.common)
        classification = self.bce(scores.index_select(-1, self.common), active_scores.to(scores.dtype))
        weights = torch.stack([
            self.class_weights_for_image(coords, u.to(self.device), f, l, q)
            for u, f, l, q in zip(uncertain, fg_mask, labels, qualities)
        ])
        cls = (classification * weights).sum() / denominator
        # BboxLoss uses target score sums as its per-anchor numerator weights.
        # The classification targets and shared denominator retain the ordinary TAL values.
        imgsz = torch.tensor(preds["feats"][0].shape[-2:], device=self.device) * self.stride[0]
        box, dfl = self.bbox_loss(
            distributions, pred_boxes, anchors, boxes / strides,
            target_scores * qualities.unsqueeze(-1), denominator, fg_mask, imgsz, strides,
        )
        terms = torch.stack((box * self.hyp.box, cls * self.hyp.cls, dfl * self.hyp.dfl))
        return terms.sum(), terms.detach()


def prediction_slice(pred, slc):
    return {"boxes": pred["boxes"][slc], "scores": pred["scores"][slc], "feats": [x[slc] for x in pred["feats"]]}


def smoke(criterion):
    coordinates = torch.tensor([[3.0, 3.0], [5.0, 5.0], [9.0, 9.0]], device=criterion.device)
    roi = torch.tensor([[1, 2, 2, 6, 6, 1]], device=criterion.device)
    positives = torch.tensor([False, True, False], device=criterion.device)
    ids = torch.tensor([0, 9, 0], device=criterion.device)
    q = torch.tensor([1, 0.8, 1], device=criterion.device)
    actual = criterion.class_weights_for_image(coordinates, roi, positives, ids, q)
    expected = torch.tensor([[1, criterion.eta, 1], [1, 0.8, 1], [1, 1, 1]], device=criterion.device)
    torch.testing.assert_close(actual, expected)
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    _, projected = transform(image, [[1, 10, 20, 50, 40, 0.8]], 640, True)
    torch.testing.assert_close(projected, torch.tensor([[1, 480, 224, 608, 288, 0.8]]))
    logits = torch.zeros((1, 17, 84), device=criterion.device, requires_grad=True)
    distribution = torch.zeros((1, 64, 84), device=criterion.device, requires_grad=True)
    feats = [torch.empty((1, 1, size, size), device=criterion.device) for size in (8, 4, 2)]
    empty = torch.empty((0, 6))
    p = torch.tensor([[1, 0, 0, 55, 55, 0.8]])
    u = torch.tensor([[1, 0, 0, 32, 32, 1]])
    pred = {"boxes": distribution, "scores": logits, "feats": feats}
    value, _ = criterion.forward(pred, (p,), (u,))
    value.backward()
    inactive = [i for i in range(17) if i not in SOURCE_IDS]
    if not torch.isfinite(value) or not torch.isfinite(distribution.grad).all() or logits.grad[:, inactive].abs().max() != 0:
        raise AssertionError("Gradient check failed")
    _, terms = criterion.forward(pred, (empty,), (u,))
    if terms[0] != 0 or terms[2] != 0:
        raise AssertionError("Uncertain-only annotations contributed box/DFL supervision")
