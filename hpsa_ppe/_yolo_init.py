"""One gated V5 target-loss trial, reusing V4's fixed training inputs."""

import argparse
from copy import deepcopy
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

from hpsa_ppe.data import SOURCE_IDS, paths, read_json, save_json
from hpsa_ppe._detections import COMMON, predict_boxes, read_image
from hpsa_ppe.evaluate import coco_metrics, validation
from hpsa_ppe._yolo import CommonLoss, TrainingImages, collate, make_anchors, padded, prediction_slice, schedule, smoke
from hpsa_ppe._pgr_views import CACHE, ROOT


FROZEN_SEQUENCE = "3565ac0932447145192e1b4ac076571a898d7fe052407a0d5a5bba2eb6aa4f44"
FROZEN_MANIFEST = "d710a855997f5f48c006e1951ad69823603a30ef839b53c8a257121fb1b6284f"
FROZEN_TEACHER = "5449f62bd7cf30c01c7fd138db2729a38abcb4d5120449773fba475d54f30b62"
RUN = ROOT / "student"


def model_for(cfg, device):
    model = YOLO(cfg["teacher"]).model.float().to(device).requires_grad_(True)
    if model.model[-1].nc != 17:
        raise ValueError("Unexpected detection head")
    model.args = get_cfg(overrides={"box": 7.5, "cls": 0.5, "dfl": 1.5})
    for name, parameter in model.named_parameters():
        if ".dfl." in name:
            parameter.requires_grad_(False)
    return model
