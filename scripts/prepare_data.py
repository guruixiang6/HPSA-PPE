# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ruixiang Gu et al.
"""Materialize this repository's fixed SH17 and CPPE layouts from official archives."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
from zipfile import ZipFile

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def names(dataset, split):
    return (Path("splits") / dataset / f"{split}.txt").read_text(encoding="utf-8").splitlines()


def put(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def find_members(archive, directory, suffixes):
    matches = {}
    for item in archive.infolist():
        path = PurePosixPath(item.filename)
        if item.is_dir() or len(path.parts) < len(directory) + 1:
            continue
        if path.parts[-len(directory)-1:-1] == directory and path.suffix.lower() in suffixes:
            if path.name in matches:
                raise ValueError(f"Ambiguous archive member {path.name}")
            matches[path.name] = item
    return matches


def materialize_cppe(archive_path, root):
    expected = json.loads(Path("audits/split_audit.json").read_text(encoding="utf-8"))["cppe"]["archive_sha256"]
    with archive_path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Expected the November 2026 archive SHA-256 {expected}, got {actual}.")

    with ZipFile(archive_path) as archive:
        yaml_files = [n for n in archive.namelist() if PurePosixPath(n).name == "data.yaml"]
        if len(yaml_files) != 1:
            raise ValueError("Expected one CPPE data.yaml.")
        put(root / "data.yaml", archive.read(yaml_files[0]))
        for source_split, selected in (("train", names("cppe", "adapt") + names("cppe", "val")),
                                       ("val", names("cppe", "test"))):
            images = find_members(archive, ("images", source_split), IMAGE_SUFFIXES)
            labels = find_members(archive, ("labels", source_split), {".txt"})
            if set(images) != set(selected):
                raise ValueError(f"CPPE archive membership mismatch for {source_split}.")
            label_dir = "audit_only_labels" if source_split == "train" else "labels"
            for name in selected:
                put(root / "images" / source_split / name, archive.read(images[name]))
                label = Path(name).with_suffix(".txt").name
                put(root / label_dir / source_split / label, archive.read(labels[label]))


def materialize_sh17(archive_path, root):
    import cv2
    import numpy as np

    cv2.setNumThreads(0)
    training_names = names("sh17", "train")
    sar_names = names("sh17", "sar_fit") + names("sh17", "sar_calibration")
    with ZipFile(archive_path) as archive:
        images = find_members(archive, ("images",), IMAGE_SUFFIXES)
        labels = find_members(archive, ("labels",), {".txt"})
        by_stem = {Path(name).stem: name for name in images}
        if len(by_stem) != len(images):
            raise ValueError("SH17 image stems are ambiguous.")
        members = {PurePosixPath(name).name: name for name in archive.namelist()
                   if PurePosixPath(name).name in ("sh17.yaml", "train_files.txt", "val_files.txt", "test_files.txt")}
        val_key = "val_files.txt" if "val_files.txt" in members else "test_files.txt"
        raw_train = archive.read(members["train_files.txt"])
        raw_val = archive.read(members[val_key])
        doc_names = lambda raw: [PurePosixPath(s.strip().replace("\\", "/")).name
                                 for s in raw.decode("utf-8-sig").splitlines() if s.strip()]
        official_train = doc_names(raw_train)
        official_val = doc_names(raw_val)
        if len(official_train) != 6479 or len(official_val) != 1620:
            raise ValueError("Unexpected SH17 official pool sizes.")
        if [Path(n).with_suffix(".webp").name for n in official_train] != training_names:
            raise ValueError("Official SH17 training order differs from the paper manifest.")
        if not set(sar_names) <= set(official_val):
            raise ValueError("A SAR image is missing from the SH17 official holdout.")
        put(root / "sh17.yaml", archive.read(members["sh17.yaml"]))
        put(root / "train_files.txt", raw_train)
        put(root / "val_files.txt", raw_val)

        records = {}
        for count, name in enumerate(training_names, 1):
            source_name = by_stem[Path(name).stem]
            raw = archive.read(images[source_name])
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if image is None:
                raise ValueError(f"Cannot decode SH17 image {source_name}")
            height, width = image.shape[:2]
            scale = 640 / max(height, width)
            pixels = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_LINEAR)
            success, encoded = cv2.imencode(".webp", pixels, [cv2.IMWRITE_WEBP_QUALITY, 101])
            if not success or not np.array_equal(cv2.imdecode(encoded, cv2.IMREAD_COLOR), pixels):
                raise ValueError(f"Lossless WebP check failed for {source_name}.")
            put(root / "images/train" / name, encoded.tobytes())
            label = Path(name).with_suffix(".txt").name
            put(root / "labels/train" / label, archive.read(labels[label]))
            records[source_name] = {"path": f"images/train/{name}", "original_width": width,
                                    "original_height": height, "original_sha256": hashlib.sha256(raw).hexdigest()}
            if count % 500 == 0:
                print(f"Prepared {count}/{len(training_names)} SH17 training images.", flush=True)

        for directory, selected in (("sar", sar_names), ("", random.Random(42).sample(sorted(official_val), 200))):
            for name in selected:
                label = Path(name).with_suffix(".txt").name
                put(root / directory / "images" / name, archive.read(images[name]))
                put(root / directory / "labels" / label, archive.read(labels[label]))
        put(root / "training_pixels.json", (json.dumps({"images": records}, indent=2) + "\n").encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("sh17", "cppe"))
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    root = Path("datasets") / args.dataset
    if args.dataset == "sh17":
        materialize_sh17(args.archive, root)
    else:
        materialize_cppe(args.archive, root)
    print(f"Prepared {args.dataset} under {root}.")


if __name__ == "__main__":
    main()
