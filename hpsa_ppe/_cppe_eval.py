"""Validate last.pt on Val, seal the run manifest, then open the test archive once."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image
from hpsa_ppe._records import store
import hpsa_ppe.evaluate as ev
from hpsa_ppe.data import CLASSES, IMAGE_SUFFIXES, annotations, boxes_pixels, ids_for, names, paths


def pred_and_metrics(checkpoint, dest, cfg, dataset, label):
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/"metrics.json").exists():
        raise FileExistsError(f"Refusing to repeat evaluation: {dest}")
    captured={}
    def capture(path,value):
        key="predictions" if str(path).endswith("_predictions.json") else "metrics"
        captured[key]=value
    with patch.multiple(ev, validation=lambda _:dataset, save_json=capture):
        ev.evaluate_model(checkpoint,label,cfg)
    if set(captured)!={"predictions","metrics"} or set(captured["predictions"])!=set(dataset):
        raise ValueError(f"Incomplete evaluation: {dest}")
    store(dest/"predictions.json",captured["predictions"])
    store(dest/"metrics.json",captured["metrics"])
