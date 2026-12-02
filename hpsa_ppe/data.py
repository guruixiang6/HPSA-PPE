"""Prepare fixed splits and audit annotations without exposing target labels to training."""

import argparse
import hashlib
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import yaml


CLASSES = ("Helmet", "Gloves", "Vest")
SOURCE_IDS = (10, 9, 16)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLORS = ("#ffb74d", "#63d9fa", "#c3f278")
TARGET_NAMES = ("helmet", "gloves", "vest", "boots", "goggles", "Person",
                "no_helmet", "no_goggle", "no_gloves", "no_boots", "forklift", "no_vest")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def config():
    return yaml.safe_load(Path("configs/paper.yaml").read_text(encoding="utf-8"))


def names(path):
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))["names"]
    return {int(k): str(v) for k, v in (raw.items() if isinstance(raw, dict) else enumerate(raw))}


def normalized_name(name):
    return name.lower().replace("-", "").replace("_", "").replace(" ", "")


def ids_for(dataset_names):
    lookup = {normalized_name(v): int(k) for k, v in dataset_names.items()}
    vest = "safetyvest" if "safetyvest" in lookup else "vest"
    return lookup["helmet"], lookup["gloves"], lookup[vest]


def paths(split):
    mapping = {
        "source_train": ("sh17", "train", "images/train"),
        "sar_fit_v5": ("sh17", "sar_fit", "sar/images"),
        "sar_cal_v5": ("sh17", "sar_calibration", "sar/images"),
        "target_train": ("cppe", "adapt", "images/train"),
        "target_val": ("cppe", "val", "images/train"),
        "target_test": ("cppe", "test", "images/val"),
    }
    dataset, name, directory = mapping[split]
    return split_paths(dataset, name, directory)


def split_paths(dataset, split, directory):
    manifest = Path("splits") / dataset / f"{split}.txt"
    names = manifest.read_text(encoding="utf-8").splitlines()
    if not names or any(Path(name).name != name for name in names) or len(names) != len(set(names)):
        raise ValueError(f"Invalid filename list: {manifest}")
    return [Path("datasets") / dataset / directory / name for name in names]


def image_files(directory):
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())


def label_path(image):
    parts = list(image.parts)
    parts[parts.index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")


def audit_label_path(image):
    parts = list(image.parts)
    parts[parts.index("images")] = "audit_only_labels"
    return Path(*parts).with_suffix(".txt")


def annotations(path, class_ids):
    """Read YOLO labels and retain the evaluation order, including empty images."""
    mapped = {value: index for index, value in enumerate(class_ids)}
    objects = []
    if not path.exists():
        return objects
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = map(float, line.split())
        if int(cls) in mapped:
            objects.append((mapped[int(cls)], x, y, w, h))
    return objects


def boxes_pixels(objects, width, height):
    result = []
    for cls, x, y, w, h in objects:
        left, right = np.clip([(x - w / 2) * width, (x + w / 2) * width], 0, width)
        top, bottom = np.clip([(y - h / 2) * height, (y + h / 2) * height], 0, height)
        if right > left and bottom > top:
            result.append([int(cls), float(left), float(top), float(right), float(bottom)])
    return result


def media_fingerprint(path, perceptual):
    with Image.open(path) as header:
        width, height = header.size
        header.verify()
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if not perceptual:
        return width, height, digest, None, None
    with Image.open(path) as image:
        small = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS))
    low = cv2.dct(small.astype(np.float32))[:8, :8].ravel()[1:]
    bits = int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")
    return width, height, digest, bits, small


def scan_media(files, perceptual=False):
    def inspect(path):
        try:
            return media_fingerprint(path, perceptual)
        except (OSError, ValueError) as error:
            return str(error)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = dict(zip(files, pool.map(inspect, files)))
    corrupt = {str(p): result for p, result in results.items() if isinstance(result, str)}
    if corrupt:
        save_json("outputs/audit/corrupt_images.json", corrupt)
        raise ValueError(f"{len(corrupt)} unreadable images, see outputs/audit/corrupt_images.json")
    return results


def near_duplicates(files, media):
    groups = {p: p for p in files}

    def root(path):
        while groups[path] != path:
            path = groups[path]
        return path

    pairs = []
    for i, left in enumerate(files):
        lw, lh, lsha, lhash, lv = media[left]
        for right in files[i + 1:]:
            rw, rh, rsha, rhash, rv = media[right]
            if lsha == rsha or (
                (lhash ^ rhash).bit_count() <= 7
                and abs(lw / lh - rw / rh) <= 0.12
                and np.abs(lv.astype(float) - rv).mean() <= 9
            ):
                groups[root(right)] = root(left)
                pairs.append([str(left), str(right)])
    return {p: root(p) for p in files}, pairs
