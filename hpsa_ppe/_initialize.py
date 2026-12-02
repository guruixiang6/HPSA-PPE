"""Run an uninterrupted 60e Student with mAP evaluation in a separate process."""

import argparse
from copy import deepcopy
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from hpsa_ppe import _yolo_init as v5


def initialize(cfg):
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    random.seed(cfg["seed"])
    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(cfg["device"])
    return v5.model_for(cfg, device), device
