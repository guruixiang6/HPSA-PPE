"""Oracle-only target loader. Ground truth remains in the isolated input directory."""

import math
from pathlib import Path

import torch

from hpsa_ppe._detections import read_image
from hpsa_ppe.data import annotations, boxes_pixels, ids_for, names
from hpsa_ppe._yolo import TrainingImages, transform


LABEL_ROOT = Path("datasets/cppe/audit_only_labels/train")


class OracleImages(TrainingImages):
    def __init__(self, cfg):
        super().__init__("target_train", cfg["imgsz"])
        self.ids = ids_for(names(cfg["target_yaml"]))
        root = LABEL_ROOT.resolve(strict=True)
        self.labels = [LABEL_ROOT / image.with_suffix(".txt").name for image in self.files]
        if (len(self.files) != 700 or len(set(self.labels)) != 700
                or any(not path.is_file() or path.resolve().parent != root for path in self.labels)):
            raise ValueError("Oracle ground truth must cover only the 700 frozen training images")

    def __getitem__(self, key):
        index, flip = key
        image = read_image(self.files[index])
        height, width = image.shape[:2]
        rows = [box + [1.] for box in boxes_pixels(annotations(self.labels[index], self.ids), width, height)]
        pixels, positive = transform(image, rows, self.size, flip)
        return pixels, positive, torch.empty((0, 6))

    def preflight(self):
        examples = {}
        for index, label in enumerate(self.labels):
            objects = annotations(label, self.ids)
            if any(not all(math.isfinite(v) for v in row[1:]) or min(row[3:]) <= 0 for row in objects):
                raise ValueError("Invalid normalized Oracle box")
            examples.setdefault(bool(objects), index)
        if set(examples) != {False, True}:
            raise ValueError("Oracle inputs must contain valid backgrounds and PPE positives")
        for index in examples.values():
            _, positive, uncertain = self[index, True]
            if positive.shape[1] != 6 or len(uncertain) or not torch.all(positive[:, 5] == 1.0):
                raise ValueError("Oracle loader must produce unit quality and zero uncertain boxes")
        return {"images": len(self.files), "uncertain": 0, "positive_q": 1.0,
                "target_label_access": "read-only, in Oracle training process"}
