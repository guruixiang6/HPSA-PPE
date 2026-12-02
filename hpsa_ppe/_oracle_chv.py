"""Train the complete 20e (2,660-update) Cosine 3-seed ladder + isolated Oracle on SH17 -> CHV."""
import argparse
from copy import deepcopy
import math
import time
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader
from ultralytics import YOLO

import hpsa_ppe._detections as pgr
from hpsa_ppe.data import annotations, boxes_pixels, label_path, paths
from hpsa_ppe._initialize import initialize
from hpsa_ppe import _yolo_init as v5
from hpsa_ppe._sar_features import residual
from hpsa_ppe._fusion import trace_merge
from hpsa_ppe import pgr as flip
from hpsa_ppe import residual_sar as v6
from hpsa_ppe import pg_st as m
from hpsa_ppe._yolo import transform
from hpsa_ppe._chv_prepare import measure_2cls
from hpsa_ppe._chv import CHV_ROOT, chv_boxes_2cls, chv_files


class CHVOracleTarget(torch.utils.data.Dataset):
    """Isolated Oracle dataset reading CHV train ground truth ONLY after all 18 UDA runs finish."""
    def __init__(self, size):
        self.files = chv_files("train")
        self.size = size
        assert len(self.files) == 1064

    def __len__(self):
        return len(self.files)

    def __getitem__(self, key):
        index, flip_flag, _, _ = key
        p = self.files[index]
        img = pgr.read_image(p)
        h, w = img.shape[:2]
        lbl = CHV_ROOT / "labels/train" / (p.stem + ".txt")
        rows = [box + [1.0] for box in chv_boxes_2cls(lbl, w, h)]
        pixels, labels = transform(img, rows, self.size, flip_flag)
        return pixels, labels, torch.empty((0, 6))
