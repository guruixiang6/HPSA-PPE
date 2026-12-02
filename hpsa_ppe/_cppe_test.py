"""One post-hoc pass on the previously opened, read-only test split."""
from datetime import datetime,timezone
import json
from pathlib import Path,PurePosixPath

from PIL import Image
from hpsa_ppe.data import annotations, boxes_pixels, ids_for, names
from hpsa_ppe._cppe_eval import pred_and_metrics


def dataset(cfg):
    from hpsa_ppe.data import label_path, paths
    ids = ids_for(names(cfg["target_yaml"]))
    docs = {}
    for path in paths("target_test"):
        label = label_path(path)
        if not label.is_file():
            raise FileNotFoundError(label)
        with Image.open(path) as img:
            width, height = img.size
        docs[path.as_posix()] = {
            "shape": (height, width),
            "truth": boxes_pixels(annotations(label, ids), width, height),
        }
    if len(docs) != 200:
        raise ValueError("Expected all 200 fixed test images")
    return docs
