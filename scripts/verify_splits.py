"""Validate immutable file lists and, when supplied, the local benchmark images."""
import argparse
from itertools import combinations
import hashlib
import json
from pathlib import Path

MAP = {
    "sh17": {"train": "images/train", "sar_fit": "sar/images", "sar_calibration": "sar/images"},
    "cppe": {"adapt": "images/train", "val": "images/train", "test": "images/val"},
    "chv": {"adapt": "images/train", "val": "images/val", "test": "images/test"},
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(repo, data_root, selected, manifests_only, dct):
    audit_root = repo / "audits"
    expected = json.loads((audit_root / "split_audit.json").read_text(encoding="utf-8"))
    image_files = {}
    all_names = {}
    all_hashes = {}
    for dataset in selected:
        all_names[dataset] = {}
        all_hashes[dataset] = {}
        for split, rel in MAP[dataset].items():
            manifest = repo / "splits" / dataset / f"{split}.txt"
            rows = manifest.read_text(encoding="utf-8").splitlines()
            spec = expected["manifests"][dataset][split]
            if len(rows) != spec["images"] or sha(manifest) != spec["manifest_sha256"]:
                raise ValueError(f"Modified fixed manifest: {dataset}/{split}")
            if len(set(rows)) != len(rows) or any(Path(name).name != name for name in rows):
                raise ValueError(f"Unsafe or duplicate filename: {dataset}/{split}")
            all_names[dataset][split] = set(Path(name).stem for name in rows)
            if not manifests_only:
                image_files[dataset, split] = [data_root / dataset / rel / name for name in rows]
                all_hashes[dataset][split] = {p.name: sha(p) for p in image_files[dataset, split]}
            print(f"{dataset}/{split}: {len(rows)} files, manifest SHA-256 verified")
        for left, right in combinations(MAP[dataset], 2):
            if all_names[dataset][left] & all_names[dataset][right]:
                raise ValueError(f"Filename overlap: {dataset}/{left} and {right}")
            if not manifests_only and set(all_hashes[dataset][left].values()) & set(all_hashes[dataset][right].values()):
                raise ValueError(f"Exact image overlap: {dataset}/{left} and {right}")

    if manifests_only:
        return
    for dataset, split, spec in (
        ("chv", None, "chv_image_sha256.json"),
        ("cppe", "test", "cppe_test_image_sha256.json"),
    ):
        if dataset in selected:
            reference = json.loads((audit_root / spec).read_text(encoding="utf-8"))
            observed = all_hashes[dataset] if split is None else all_hashes[dataset][split]
            if reference != observed:
                raise ValueError(f"Image bytes differ from the frozen digest for {dataset}/{split or 'all'}")
            print(f"{dataset}/{split or 'all'}: expected image SHA-256 values verified")

    if "sh17" in selected:
        frozen = json.loads((audit_root / "sh17_sar_image_sha256.json").read_text(encoding="utf-8"))
        for split in ("sar_fit", "sar_calibration"):
            if all_hashes["sh17"][split] != frozen[split]:
                raise ValueError(f"SH17 image bytes differ from the frozen digest for {split}.")
        print("SH17: 400 source fitting and calibration image SHA-256 values verified.")
        original = json.loads((data_root / "sh17/training_pixels.json").read_text(encoding="utf-8"))["images"]
        raw_train = {row["original_sha256"] for row in original.values()}
        if len(original) != expected["manifests"]["sh17"]["train"]["images"]:
            raise ValueError("SH17 raw-to-preprocessed digest metadata has an unexpected count.")
        for dataset in selected:
            for split, hashes in all_hashes[dataset].items():
                if (dataset, split) != ("sh17", "train") and raw_train & set(hashes.values()):
                    raise ValueError(f"Original SH17 source-training bytes overlap {dataset}/{split}.")
        print("Original SH17 training digests checked against all available held-out images.")

    if dct and "cppe" in selected:
        from hpsa_ppe.data import near_duplicates, scan_media

        adapt = image_files["cppe", "adapt"]
        val = image_files["cppe", "val"]
        groups, pairs = near_duplicates(adapt + val, scan_media(adapt + val, perceptual=True))
        if {groups[name] for name in adapt} & {groups[name] for name in val}:
            raise ValueError("A DCT near-duplicate group spans CPPE adaptation and validation.")
        print(f"CPPE adapt/val: 0 cross-split DCT groups, {len(pairs)} related pairs across the official train pool")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    parser.add_argument("--dataset", choices=(*MAP, "all"), default="all")
    parser.add_argument("--manifests-only", action="store_true")
    parser.add_argument("--dct", action="store_true", help="Re-run the CPPE 63-bit DCT, aspect and grayscale check.")
    args = parser.parse_args()
    datasets = tuple(MAP) if args.dataset == "all" else (args.dataset,)
    verify(Path(__file__).resolve().parents[1], args.datasets, datasets, args.manifests_only, args.dct)


if __name__ == "__main__":
    main()
