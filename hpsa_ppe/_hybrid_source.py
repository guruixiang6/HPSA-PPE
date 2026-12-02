"""Stage 1: Train 100-epoch source YOLOv8n (cppe_yolo8n.pt) strictly on Construction-PPE 700 train / 100 val,
and fit source-only class-agnostic 5-view Residual-SAR (sar_cppe.pt) strictly on Construction-PPE 100 held-out val."""
import os
from pathlib import Path
import shutil
from unittest.mock import patch

import torch
from ultralytics import YOLO

import hpsa_ppe._detections as pgr
from hpsa_ppe.data import annotations, boxes_pixels, paths
from hpsa_ppe import _sar_features as sar
from hpsa_ppe._sar_features import residual
from hpsa_ppe._fusion import trace_merge
from hpsa_ppe import pgr as flip
from hpsa_ppe import residual_sar as v6

from hpsa_ppe._hybrid_protocol import COCO_INIT, ROOT, SAR_CKPT, SOURCE_CKPT, WEIGHTS_DIR, cfg_for, person_fallback_hv, read, sha, store

AUDIT_LABELS = Path("datasets/cppe/audit_only_labels/train")
STD_LABELS = Path("datasets/cppe/labels/train")


def find_cppe_label(img_path):
    name = Path(img_path).with_suffix(".txt").name
    for d in (AUDIT_LABELS, STD_LABELS):
        p = d / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"Missing label for {img_path}")


def build_cppe_dataset():
    ds_root = (ROOT / "cppe_yolo_ds").resolve()
    yaml_p = ds_root / "data.yaml"
    if yaml_p.is_file() and len(list((ds_root / "images/train").iterdir())) == 700 and len(list((ds_root / "images/val").iterdir())) == 100:
        return yaml_p

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (ds_root / sub).mkdir(parents=True, exist_ok=True)

    for split_name, key in (("train", "target_train"), ("val", "target_val")):
        for img_p in paths(key):
            src_img = img_p.resolve()
            src_lbl = find_cppe_label(img_p).resolve()
            dst_img = ds_root / "images" / split_name / src_img.name
            dst_lbl = ds_root / "labels" / split_name / src_lbl.name
            if not dst_img.exists():
                os.symlink(src_img, dst_img)
            if not dst_lbl.exists():
                os.symlink(src_lbl, dst_lbl)

    yaml_text = f"""path: {ds_root.as_posix()}
train: images/train
val: images/val
names:
  0: helmet
  1: gloves
  2: vest
  3: boots
  4: goggles
  5: Person
  6: no_helmet
  7: no_goggle
  8: no_gloves
  9: no_boots
  10: forklift
  11: no_vest
"""
    yaml_p.write_text(yaml_text, encoding="utf-8")
    return yaml_p


def train_source_detector():
    if SOURCE_CKPT.is_file():
        print("SKIP ALREADY TRAINED:", SOURCE_CKPT, sha(SOURCE_CKPT), flush=True)
        return
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    yaml_p = build_cppe_dataset()
    assert COCO_INIT.is_file(), f"Missing COCO init: {COCO_INIT}"
    model = YOLO(str(COCO_INIT))
    model.train(
        data=str(yaml_p),
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        seed=42,
        deterministic=True,
        close_mosaic=10,
        project=str((ROOT / "source_train_run").resolve()),
        name="cppe_100e",
        exist_ok=True,
        verbose=False,
    )
    best_p = ROOT / "source_train_run/cppe_100e/weights/best.pt"
    assert best_p.is_file(), f"Training finished without best.pt: {best_p}"
    shutil.copy2(best_p, SOURCE_CKPT)
    print("TRAINED CPPE 100e SOURCE TEACHER:", SOURCE_CKPT, sha(SOURCE_CKPT), flush=True)


def fit_source_sar():
    """Fit 5-view class-agnostic Residual-SAR strictly on Construction-PPE 100 held-out val images."""
    if SAR_CKPT.is_file():
        print("SKIP ALREADY FITTED:", SAR_CKPT, sha(SAR_CKPT), flush=True)
        return
    cfg = cfg_for(42)
    teacher = YOLO(str(SOURCE_CKPT))
    val_files = paths("target_val")
    poses = read("outputs/cppe_initial/cache/target_val_pose.json")
    assert len(val_files) == 100

    # Use all 3 PPE classes (0=helmet, 1=gloves, 2=vest) on source held-out val for class-agnostic SAR
    cppe_3_ids = (0, 1, 2)
    cppe_3_common = {0: 0, 1: 1, 2: 2}
    orig_predict = pgr.predict_boxes
    flip_predict = flip.PREDICT

    def pred_3(m, imgs, c, size, conf, classes, batch=16):
        return orig_predict(m, imgs, c, size, conf, cppe_3_ids if size == 320 else classes, batch=batch)

    def flip_3(m, imgs, c, size, conf, classes, batch=16):
        return flip_predict(m, imgs, c, size, conf, cppe_3_ids if size == 320 else classes, batch=batch)

    items = {}
    with (
        patch.object(pgr, "COMMON", cppe_3_common),
        patch.object(pgr, "SOURCE_IDS", cppe_3_ids),
        patch.object(pgr, "SUPPORT", (5,)),
        patch.object(pgr, "fallback_regions", person_fallback_hv),
    ):
        for i in range(0, len(val_files), 8):
            group = val_files[i:i + 8]
            imgs = [pgr.read_image(x) for x in group]
            full = orig_predict(teacher, imgs, cfg, 640, 0.10, (*cppe_3_ids, 5), batch=8)
            people = [poses[x.as_posix()] for x in group]
            with patch.object(pgr, "merge", flip.capture):
                with patch.object(pgr, "predict_boxes", pred_3):
                    originals = pgr.candidates_for_batch(teacher, imgs, full, people, cfg)
                with patch.object(pgr, "predict_boxes", flip.flip_predictions), patch.object(flip, "PREDICT", flip_3):
                    mirrored = pgr.candidates_for_batch(teacher, imgs, full, people, cfg)
            for key, im, global_rows, old, new in zip(group, imgs, full, originals, mirrored, strict=True):
                h, w = im.shape[:2]
                det, regions, selected, _, _ = old
                reflected = [dict(p, view=p["view"] + "_flip") for p in new[0] if p["view"] != "global"]
                three = trace_merge(*old)
                five = flip.merge(det + reflected, regions, selected, w, h)
                anchors = [dict(row, cls=cppe_3_common[row["raw_cls"]], q=1.0) for row in global_rows
                           if row["raw_cls"] in cppe_3_common and row["score"] >= 0.50]
                high = v6.high_set(anchors, three)
                low = residual([p for p in five if 0.10 <= p["score"] < 0.50], high)
                lbl = find_cppe_label(key)
                truth = boxes_pixels(annotations(lbl, cppe_3_ids), w, h)
                items[key.as_posix()] = {"shape": [h, w], "high": high, "low": low, "truth": truth}

    torch.manual_seed(42)
    rows, quality = [], []
    for x in items.values():
        low = x["low"]
        _, hits = sar.assignment(x["high"], low, x["truth"])
        rows.extend(low)
        quality.extend(hits[i][1] if i in hits else 0.0 for i in range(len(low)))
    assert len(rows) > 20 and sum(q > 0 for q in quality) > 5, f"Too few residual SAR samples: {len(rows)}"

    with v6.feature_scope(5):
        x_mat = sar.matrix(rows)
        center, scale = sar.fit_transform(x_mat)
        x_norm = sar.normalize(x_mat, center, scale)
    y = torch.tensor(quality, dtype=torch.float32)
    sar_model = pgr.SAR(len(v6.SCHEMA[5][0]))
    opt = torch.optim.AdamW(sar_model.parameters(), lr=0.003, weight_decay=0.0005)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for _ in range(60):
        for batch in torch.randperm(len(x_norm)).split(128):
            opt.zero_grad(set_to_none=True)
            obj = loss_fn(sar_model(x_norm[batch]), y[batch])
            obj.backward()
            opt.step()
    assert torch.isfinite(obj)
    sar_model.eval()

    torch.save({"model": sar_model.state_dict(), "center": center, "scale": scale, "views": 5, "tau_high": 0.60}, SAR_CKPT)
    info = {
        "source_ckpt": str(SOURCE_CKPT), "source_sha256": sha(SOURCE_CKPT),
        "sar_ckpt": str(SAR_CKPT), "sar_sha256": sha(SAR_CKPT),
        "residual_samples": len(rows), "residual_positives": int(sum(q > 0 for q in quality)),
        "frozen_tau_high": 0.60, "zero_target_tuning": True,
    }
    store(ROOT / "source_prep_receipt.json", info)
    print("FITTED SOURCE-ONLY CPPE SAR:", info, flush=True)


def main():
    train_source_detector()
    fit_source_sar()


if __name__ == "__main__":
    main()
