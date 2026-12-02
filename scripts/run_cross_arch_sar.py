"""Experiment 3: Cross-Detector Frozen Residual-SAR Transfer Audit (~2 min).
Directly audits how the EXACT SAME SH17-YOLOv8n-fitted frozen Residual-SAR (outputs/sar/sar_v6.pt, tau_high=0.60)
performs on residual pools extracted by three distinct detector paradigms on SH17 -> CHV Val (133 images):
  - YOLOv8n     (CNN single-stage, weights/sh17_yolo8n.pt)
  - YOLO11n     (Attention single-stage, outputs/cross_arch/weights/sh17_yolo11n.pt)
  - RT-DETR-R18 (End-to-End NMS-Free Transformer, outputs/cross_arch/rtdetr_r18/sh17_rtdetr_r18.pth)

Reports for each detector:
  - Baseline / +PGR / +PGR+Frozen-SAR pseudo-label Precision, Recall, F1, Small-Recall@640
  - Added residual boxes, Added TP, Added FP, Lost TP
  - Residual pool ranking ROC-AUC & PR-AUC: Frozen SAR vs. raw detector confidence score-only
"""
from pathlib import Path
from unittest.mock import patch

import torch
from ultralytics import YOLO

import hpsa_ppe._detections as pgr
from hpsa_ppe import _chv as chv_proto
from hpsa_ppe._chv_prepare import measure_2cls
from hpsa_ppe import _rtdetr as rt
from hpsa_ppe import _cppe as cppe_proto
from hpsa_ppe.train import read, store
from hpsa_ppe._sar_features import residual
from hpsa_ppe._fusion import trace_merge
from hpsa_ppe import pgr as flip
from hpsa_ppe import residual_sar as v6

ROOT = Path("outputs/ablation")


def _chv_truth_to_pgr(truth_rows):
    return [[chv_proto.TO_PGR_CLS[int(r[0])], r[1], r[2], r[3], r[4]] for r in truth_rows]


def extract_yolo_chv_val(ckpt_path, files, poses, chv_val, cfg):
    teacher = YOLO(str(ckpt_path))
    orig_pr, orig_fb, orig_pred, flip_pred = pgr.pose_regions, pgr.fallback_regions, pgr.predict_boxes, flip.PREDICT

    def pr_hv(people, w, h):
        return [r for r in orig_pr(people, w, h) if r.cls in (0, 2)]

    def fb_hv(regions, dets):
        orig_fb(regions, dets)
        regions[:] = [r for r in regions if r.cls in (0, 2)]

    def pred_hv(mod, ims, c, sz, conf, cls, batch=16):
        return orig_pred(mod, ims, c, sz, conf, chv_proto.CHV_SOURCE_IDS if sz == 320 else cls, batch=batch)

    def flip_hv(mod, ims, c, sz, conf, cls, batch=16):
        return flip_pred(mod, ims, c, sz, conf, chv_proto.CHV_SOURCE_IDS if sz == 320 else cls, batch=batch)

    items = {}
    with patch.object(pgr, "pose_regions", pr_hv), patch.object(pgr, "fallback_regions", fb_hv):
        for i in range(0, len(files), 8):
            grp = files[i:i + 8]
            ims = [pgr.read_image(x) for x in grp]
            full = orig_pred(teacher, ims, cfg, 640, 0.10, (*chv_proto.CHV_SOURCE_IDS, *pgr.SUPPORT))
            ppl = [poses[x.as_posix()] for x in grp]
            with patch.object(pgr, "merge", flip.capture):
                with patch.object(pgr, "predict_boxes", pred_hv):
                    originals = pgr.candidates_for_batch(teacher, ims, full, ppl, cfg)
                with patch.object(pgr, "predict_boxes", flip.flip_predictions), patch.object(flip, "PREDICT", flip_hv):
                    mirrored = pgr.candidates_for_batch(teacher, ims, full, ppl, cfg)
            for key, gr, old, new in zip(grp, full, originals, mirrored, strict=True):
                k = key.as_posix()
                det, regions, selected, w, h = old
                reflected = [dict(p, view=p["view"] + "_flip") for p in new[0] if p["view"] != "global"]
                three = [r for r in trace_merge(*old) if r["cls"] in (0, 2)]
                five = [r for r in flip.merge(det + reflected, regions, selected, w, h) if r["cls"] in (0, 2)]
                anchors = [dict(row, cls=pgr.COMMON[row["raw_cls"]], q=1.0) for row in gr
                           if row["raw_cls"] in chv_proto.CHV_SOURCE_IDS and row["score"] >= 0.50]
                high = v6.high_set(anchors, three)
                low = residual([p for p in five if 0.10 <= p["score"] < 0.50], high)
                items[k] = {"shape": [h, w], "anchors": anchors, "high": high, "low": low,
                            "truth": _chv_truth_to_pgr(chv_val[k]["truth"])}
    return items


def extract_rtdetr_chv_val(ckpt_path, files, poses, chv_val, cfg):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = rt.build_rtdetr(num_classes=2).to(device)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
    model.eval()

    orig_pr = pgr.pose_regions

    def pr_hv(people, w, h):
        return [r for r in orig_pr(people, w, h) if r.cls in (0, 2)]

    def fb_noop(regions, dets):
        regions[:] = [r for r in regions if r.cls in (0, 2)]

    def pred_adapter(m_obj, ims, c, sz, conf, cls, batch=16):
        return rt.rtdetr_predict_boxes(m_obj, ims, conf=conf, batch=16)

    items = {}
    with patch.object(pgr, "pose_regions", pr_hv), patch.object(pgr, "fallback_regions", fb_noop):
        for i in range(0, len(files), 8):
            grp = files[i:i + 8]
            ims = [pgr.read_image(x) for x in grp]
            full = rt.rtdetr_predict_boxes(model, ims, conf=0.10, batch=8)
            ppl = [poses[x.as_posix()] for x in grp]
            with patch.object(pgr, "merge", flip.capture):
                with patch.object(pgr, "predict_boxes", pred_adapter):
                    originals = pgr.candidates_for_batch(model, ims, full, ppl, cfg)
                with patch.object(pgr, "predict_boxes", flip.flip_predictions), patch.object(flip, "PREDICT", pred_adapter):
                    mirrored = pgr.candidates_for_batch(model, ims, full, ppl, cfg)
            for key, gr, old, new in zip(grp, full, originals, mirrored, strict=True):
                k = key.as_posix()
                det, regions, selected, w, h = old
                reflected = [dict(p, view=p["view"] + "_flip") for p in new[0] if p["view"] != "global"]
                three = [r for r in trace_merge(*old) if r["cls"] in (0, 2)]
                five = [r for r in flip.merge(det + reflected, regions, selected, w, h) if r["cls"] in (0, 2)]
                anchors = [dict(row, cls=pgr.COMMON[row["raw_cls"]], q=1.0) for row in gr if row["score"] >= 0.50]
                high = v6.high_set(anchors, three)
                low = residual([p for p in five if 0.10 <= p["score"] < 0.50], high)
                items[k] = {"shape": [h, w], "anchors": anchors, "high": high, "low": low,
                            "truth": _chv_truth_to_pgr(chv_val[k]["truth"])}
    return items


def audit_items(items, chv_val, sar_m, center, scale):
    scored_sar, _ = v6.score(items, 5, sar_m, center, scale)
    scored_raw = {k: [dict(r, q=float(r["score"])) for r in x["low"]] for k, x in items.items()}
    roc_sar, pr_sar = v6.auc(items, scored_sar)
    roc_raw, pr_raw = v6.auc(items, scored_raw)

    base_doc = v6.plain(items, "anchors")
    pgr_doc = v6.plain(items, "high")
    wbf_doc, full_doc = v6.outputs(items, scored_sar, 0.60, 0.60)

    def fmt(doc):
        mapped = {
            k: {"positive": [dict(r, cls=chv_proto.FROM_PGR_CLS[r["cls"]], q=1.0) for r in d["positive"]], "uncertain": []}
            for k, d in doc.items()
        }
        m = measure_2cls(chv_val, mapped)
        return {
            "precision": round(m["precision"] * 100.0, 2),
            "recall": round(m["recall"] * 100.0, 2),
            "f1": round(m["f1"] * 100.0, 2),
            "small_recall": round(m["small_recall"] * 100.0, 2),
            "predicted": int(m["predicted"]),
            "tp": int(m["tp"]),
        }

    m_base = fmt(base_doc)
    m_pgr = fmt(pgr_doc)
    m_wbf = fmt(wbf_doc)
    m_sar = fmt(full_doc)
    added_boxes = m_sar["predicted"] - m_wbf["predicted"]
    added_tp = m_sar["tp"] - m_wbf["tp"]
    n_low = sum(len(x["low"]) for x in items.values())
    return {
        "residual_candidates": n_low,
        "frozen_sar_roc_auc": round(roc_sar, 4) if roc_sar is not None else None,
        "frozen_sar_pr_auc": round(pr_sar, 4) if pr_sar is not None else None,
        "score_only_roc_auc": round(roc_raw, 4) if roc_raw is not None else None,
        "score_only_pr_auc": round(pr_raw, 4) if pr_raw is not None else None,
        "baseline": m_base,
        "pgr": m_pgr,
        "pgr_plus_frozen_sar": m_sar,
        "added_boxes": added_boxes,
        "added_tp": added_tp,
        "added_fp": added_boxes - added_tp,
        "added_precision": round(100.0 * added_tp / max(added_boxes, 1), 2) if added_boxes > 0 else None,
    }


def main():
    cfg = cppe_proto.cfg_for(42)
    files = chv_proto.chv_files("val")
    poses = read(chv_proto.CACHE / "chv_val_pose.json")
    chv_val = chv_proto.chv_dataset("val")

    snap = torch.load(chv_proto.V6_SAR, map_location="cpu", weights_only=True)
    sar_m = pgr.SAR(len(v6.SCHEMA[5][0]))
    sar_m.load_state_dict(snap["model"])
    sar_m.eval()
    center, scale = snap["center"], snap["scale"]

    out = {"dataset": "SH17 -> CHV Val (133 images)", "frozen_sar": str(chv_proto.V6_SAR), "tau_high": 0.60, "architectures": {}}

    specs = [
        ("yolov8n", Path("weights/sh17_yolo8n.pt"), extract_yolo_chv_val),
        ("yolo11n", Path("outputs/cross_arch/weights/sh17_yolo11n.pt"), extract_yolo_chv_val),
        ("rtdetr_r18", Path("outputs/cross_arch/rtdetr_r18/sh17_rtdetr_r18.pth"), extract_rtdetr_chv_val),
    ]
    for name, ckpt, fn in specs:
        assert ckpt.is_file(), f"Missing source weight for {name}: {ckpt}"
        items = fn(ckpt, files, poses, chv_val, cfg)
        res = audit_items(items, chv_val, sar_m, center, scale)
        out["architectures"][name] = res
        print(
            f"[CROSS-ARCH SAR] {name:10s} | low={res['residual_candidates']:4d} | "
            f"ROC-AUC: SAR={res['frozen_sar_roc_auc']:.4f} vs Raw={res['score_only_roc_auc']:.4f} | "
            f"PR-AUC: SAR={res['frozen_sar_pr_auc']:.4f} vs Raw={res['score_only_pr_auc']:.4f} | "
            f"F1: Base={res['baseline']['f1']:.2f} -> PGR={res['pgr']['f1']:.2f} -> +SAR={res['pgr_plus_frozen_sar']['f1']:.2f} "
            f"(+{res['added_tp']}/{res['added_boxes']})",
            flush=True,
        )

    out_p = ROOT / "cross_arch_sar_audit.json"
    store(out_p, out)
    print("SAVED:", out_p, flush=True)


if __name__ == "__main__":
    main()
