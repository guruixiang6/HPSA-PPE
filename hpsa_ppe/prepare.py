"""Prepare the frozen inputs used by the published training protocols."""
from pathlib import Path
from unittest.mock import patch

import torch

from hpsa_ppe import _chv, _chv_prepare, _cppe, _cppe_test, _detections
from hpsa_ppe import _pgr_views, pgr, residual_sar
from hpsa_ppe._cppe_eval import pred_and_metrics
from hpsa_ppe._fusion import trace_merge
from hpsa_ppe.baselines import sahi
from hpsa_ppe.data import config, read_json, save_json
from hpsa_ppe.evaluate import validation

CPPE_CACHE = Path("outputs/cppe_initial/cache")


def calibrate_sh17():
    """Fit the residual model and choose the operating point on SH17 only."""
    if residual_sar.POLICY.is_file():
        policy = read_json(residual_sar.POLICY)
        checkpoint = residual_sar.ROOT / "sar_v6.pt"
        if residual_sar.sha(checkpoint) != policy["sar_sha256"]:
            raise ValueError("The local Residual-SAR checkpoint differs from the frozen policy.")
        return policy
    cfg = config()
    teacher, pose = _pgr_views.load_frozen(cfg)
    for split in _pgr_views.SOURCE_SPLITS:
        _pgr_views.collect(split, teacher, pose, cfg)
        pgr.collect(split, teacher, pose, cfg)
    trace_dir = Path("outputs/three_view_fusion/cache")
    with patch.multiple(_pgr_views, CACHE=trace_dir, features_v5=trace_merge):
        _pgr_views.collect("sar_cal_v5", teacher, pose, cfg)
    residual_sar.source_stage()
    policy = read_json(residual_sar.POLICY)
    if policy["views"] != 5 or policy["high"] != 0.60:
        raise ValueError(f"Source calibration did not recover the paper working point: {policy}")
    return policy


def prepare_cppe():
    """Recreate baseline, sliced and five-view pseudo-labels for the fixed CPPE splits."""
    cfg = _cppe.cfg_for(42)
    teacher, pose = _pgr_views.load_frozen(cfg)
    checkpoint = residual_sar.ROOT / "sar_v6.pt"
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = _detections.SAR(len(pgr.FEATURES))
    model.load_state_dict(weights["model"])
    model.eval()
    for split in ("target_train", "target_val"):
        full, _ = _detections.collect(split, teacher, None, cfg, use_local=False)
        baseline = {
            key: {"positive": [r for r in row["labels"] if r["score"] >= 0.50], "uncertain": []}
            for key, row in full.items()
        }
        save_json(CPPE_CACHE / f"{split}_baseline.json", baseline)
        three = _pgr_views.collect(split, teacher, pose, cfg)
        pgr.collect(split, teacher, pose, cfg)
        pgr_only = {
            key: {"positive": residual_sar.high_set(baseline[key]["positive"], value["pgr"]), "uncertain": []}
            for key, value in three.items()
        }
        save_json(residual_sar.ABL / f"{split}.json", pgr_only)
        items = residual_sar.dataset(split, 5, target=True)
        scored, _ = residual_sar.score(items, 5, model, weights["center"], weights["scale"])
        _, increment = residual_sar.outputs(items, scored, 0.60, 0.60)
        positive = {
            key: {"positive": [dict(row, q=1.0) for row in doc["positive"]], "uncertain": []}
            for key, doc in increment.items()
        }
        save_json(residual_sar.CACHE / f"{split}_sar_no_uas.json", positive)
        tiled, _ = sahi.sahi(split, teacher, cfg)
        save_json(sahi.CACHE / f"{split}_sahi.json", tiled)


def prepare(bench, arch):
    calibrate_sh17()
    if bench == "cppe":
        prepare_cppe()
        return
    _chv_prepare.main()
    cfg = _chv.cfg_for(42)
    source_only = _chv.ROOT / "source_only/test"
    if not (source_only / "predictions.json").is_file():
        _chv.eval_2cls(cfg["teacher"], source_only, cfg, _chv.chv_dataset("test"))
    if bench == "cppe-to-chv":
        from hpsa_ppe import _hybrid_prepare, _hybrid_source

        prepare_cppe()
        _hybrid_source.main()
        _hybrid_prepare.main()
    elif arch == "yolo11n":
        from hpsa_ppe import _yolo11

        checkpoint = _yolo11.pretrain_sh17("yolo11n")
        _yolo11.build_offline_caches("yolo11n", checkpoint)
    elif arch == "rtdetr-r18":
        from hpsa_ppe import _rtdetr

        _rtdetr.pretrain_sh17_rtdetr()
        _rtdetr.build_rtdetr_offline()


def evaluate_checkpoint(bench, arch, checkpoint):
    """Score an exported detector on the paper validation and held-out test splits."""
    base = Path("outputs/evaluation") / bench / arch / checkpoint.stem
    cfg = _cppe.cfg_for(42)
    if bench == "cppe":
        for split, dataset in (("val", validation(cfg)), ("test", _cppe_test.dataset(cfg))):
            pred_and_metrics(checkpoint, base / split, cfg, dataset, checkpoint.stem)
    elif arch == "rtdetr-r18":
        from hpsa_ppe import _rtdetr

        model = _rtdetr.build_rtdetr().cuda()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
        model.eval()
        for split in ("val", "test"):
            _rtdetr.eval_rtdetr(model, base / split, _chv.chv_dataset(split))
    else:
        evaluator = _chv.eval_2cls
        if bench == "cppe-to-chv":
            from hpsa_ppe._hybrid_protocol import eval_cppe_2cls as evaluator
        for split in ("val", "test"):
            evaluator(checkpoint, base / split, cfg, _chv.chv_dataset(split))
