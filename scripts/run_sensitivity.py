"""AUTCON Finishing Touch 1: Hyperparameter sensitivity analysis:
  (A) Offline Residual-SAR tau_high sweep {0.50, 0.55, 0.60, 0.65, 0.70} on CPPE Val & CHV Val.
  (B) PA-Zoom probability p_zoom sweep {0.0, 0.25, 0.50, 0.75} on SH17 -> CHV (seed 42, unified Weak->Strong).
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader
from ultralytics import YOLO

import hpsa_ppe._detections as pgr
from hpsa_ppe import _chv as chv_proto
from hpsa_ppe._chv_prepare import measure_2cls
from hpsa_ppe import _cppe as cppe_proto
from hpsa_ppe._initialize import initialize
from hpsa_ppe.baselines.weak_strong import OnlineEma, SharedCommonLoss, strong_photometric_aug
from hpsa_ppe.train import PAZoomTargetDataset, SourceDataset, pgr_sar_refresh_train, read, run_dir, save_ckpt, store
from hpsa_ppe import _yolo_init as v5
from hpsa_ppe._sar_features import residual
from hpsa_ppe._fusion import trace_merge
from hpsa_ppe import pgr as flip
from hpsa_ppe._candidate_metrics import measure as measure_3cls
from hpsa_ppe import residual_sar as v6
from hpsa_ppe import pg_st as m
from hpsa_ppe.evaluate import validation
from hpsa_ppe._yolo import transform

OUT_ROOT = Path("outputs/finishing")


def sweep_tau_high():
    """Offline sweep of frozen sar_v6.pt tau_high in {0.50, 0.55, 0.60, 0.65, 0.70} on CPPE Val & CHV Val."""
    taus = (0.50, 0.55, 0.60, 0.65, 0.70)
    weights = torch.load("outputs/sar/sar_v6.pt", map_location="cpu", weights_only=True)
    sar_model = pgr.SAR(len(v6.SCHEMA[5][0]))
    sar_model.load_state_dict(weights["model"])
    sar_model.eval()
    center, scale = weights["center"], weights["scale"]
    res = {"taus": list(taus), "cppe_val": {}, "chv_val": {}}

    # 1. Construction-PPE Val (100 images) using existing frozen 5-view cache
    cfg = cppe_proto.cfg_for(42)
    cppe_val = validation(cfg)
    cppe_items = v6.dataset("target_val", 5, target=True)
    cppe_scores, _ = v6.score(cppe_items, 5, sar_model, center, scale)
    cppe_anchors = {k: x["anchors"] for k, x in cppe_items.items()}
    for tau in taus:
        _, out = v6.outputs(cppe_items, cppe_scores, tau, tau)
        metrics, _, _ = measure_3cls(cppe_val, cppe_anchors, out)
        res["cppe_val"][f"{tau:.2f}"] = {
            "precision": round(metrics["precision"] * 100.0, 2),
            "recall": round(metrics["recall"] * 100.0, 2),
            "f1": round(metrics["f1"] * 100.0, 2),
            "small_recall": round(metrics["small_recall"] * 100.0, 2),
            "boxes": sum(len(v["positive"]) for v in out.values()),
        }

    # 2. CHV Val (133 images)
    chv_val = chv_proto.chv_dataset("val")
    teacher = YOLO("weights/sh17_yolo8n.pt")
    files = chv_proto.chv_files("val")
    poses = read(chv_proto.CACHE / "chv_val_pose.json")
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

    chv_items = {}
    with patch.object(pgr, "pose_regions", pr_hv), patch.object(pgr, "fallback_regions", fb_hv):
        for i in range(0, len(files), 8):
            group = files[i:i + 8]
            ims = [pgr.read_image(x) for x in group]
            full = orig_pred(teacher, ims, cfg, 640, 0.10, (*chv_proto.CHV_SOURCE_IDS, *pgr.SUPPORT))
            ppl = [poses[x.as_posix()] for x in group]
            with patch.object(pgr, "merge", flip.capture):
                with patch.object(pgr, "predict_boxes", pred_hv):
                    originals = pgr.candidates_for_batch(teacher, ims, full, ppl, cfg)
                with patch.object(pgr, "predict_boxes", flip.flip_predictions), patch.object(flip, "PREDICT", flip_hv):
                    mirrored = pgr.candidates_for_batch(teacher, ims, full, ppl, cfg)
            for key, gr, old, new in zip(group, full, originals, mirrored, strict=True):
                det, regions, selected, w, h = old
                reflected = [dict(p, view=p["view"] + "_flip") for p in new[0] if p["view"] != "global"]
                three = [r for r in trace_merge(*old) if r["cls"] in (0, 2)]
                five = [r for r in flip.merge(det + reflected, regions, selected, w, h) if r["cls"] in (0, 2)]
                anchors = [dict(row, cls=pgr.COMMON[row["raw_cls"]], q=1.0) for row in gr
                           if row["raw_cls"] in chv_proto.CHV_SOURCE_IDS and row["score"] >= 0.50]
                high = v6.high_set(anchors, three)
                low = residual([p for p in five if 0.10 <= p["score"] < 0.50], high)
                chv_items[key.as_posix()] = {"shape": [h, w], "high": high, "low": low}

    chv_scores, _ = v6.score(chv_items, 5, sar_model, center, scale)
    for tau in taus:
        _, out = v6.outputs(chv_items, chv_scores, tau, tau)
        mapped = {
            k: {"positive": [dict(r, cls=chv_proto.FROM_PGR_CLS[r["cls"]], q=1.0) for r in doc["positive"]], "uncertain": []}
            for k, doc in out.items()
        }
        qm = measure_2cls(chv_val, mapped)
        res["chv_val"][f"{tau:.2f}"] = {
            "precision": round(qm["precision"] * 100.0, 2),
            "recall": round(qm["recall"] * 100.0, 2),
            "f1": round(qm["f1"] * 100.0, 2),
            "small_recall": round(qm["small_recall"] * 100.0, 2),
            "boxes": sum(len(v["positive"]) for v in mapped.values()),
        }

    store(OUT_ROOT / "tau_high_sensitivity.json", res)
    print("TAU_HIGH SENSITIVITY DONE:", json.dumps(res, indent=2), flush=True)
    return res


class ParamPAZoomDataset(PAZoomTargetDataset):
    def __init__(self, files, size, pseudo, seed, p_zoom):
        super().__init__(files, size, pseudo, seed)
        self.p_zoom = float(p_zoom)

    def __getitem__(self, key):
        index, flip_flag, step, slot = key
        p = self.files[index]
        img = pgr.read_image(p)
        rows = self.pseudo[p.as_posix()]["positive"]
        if self.p_zoom > 0.0 and rows:
            rng = m.private_rng(self.seed, step, slot, index)
            if rng.random() < self.p_zoom:
                h, w = img.shape[:2]
                win = m.zoom_window(rows, w, h, rng)
                if win is not None:
                    x, y, r, b = win
                    clipped = m.clip_rows(rows, win)
                    if clipped:
                        pixels, labels = transform(img[y:b, x:r], clipped, self.size, flip_flag)
                        return pixels, labels, torch.empty((0, 6))
        pixels, labels = transform(img, [[r["cls"], *r["box"], 1.0] for r in rows], self.size, flip_flag)
        return pixels, labels, torch.empty((0, 6))


def run_pzoom_one(p_zoom):
    tag = f"pzoom_{int(round(p_zoom * 100)):02d}"
    work = OUT_ROOT / "pzoom_sweep_chv" / tag
    if (work / "test/metrics.json").is_file() and (work / "val/metrics.json").is_file():
        print(f"SKIP ALREADY DONE: {tag}", flush=True)
        return read(work / "val/metrics.json"), read(work / "test/metrics.json")

    seed = 42
    cfg = chv_proto.cfg_for(seed)
    seq = chv_proto.sequence_for(seed)
    src_ids = tuple(chv_proto.CHV_SOURCE_IDS)
    steps = chv_proto.STEPS
    r1, r2 = 931, 1862
    work.mkdir(parents=True, exist_ok=True)

    model, device = initialize(cfg)
    src_ds = SourceDataset(cfg["imgsz"], src_ids)
    src_loader = iter(DataLoader(src_ds, batch_sampler=seq["source"], num_workers=cfg["workers"],
                                 pin_memory=True, collate_fn=v5.collate))
    files = chv_proto.chv_files("train")
    aug_keys = m.augment_keys(seq["target"])
    cur_labels = read(chv_proto.CACHE / "chv_train_sar.json")

    def make_it(labels, keys, offset=0):
        ds = ParamPAZoomDataset(files, cfg["imgsz"], labels, seed, p_zoom)
        kw = dict(num_workers=cfg["workers"], pin_memory=True, collate_fn=v5.collate, batch_sampler=keys)
        if offset:
            kw["generator"] = torch.Generator().manual_seed(seed + offset)
        return iter(DataLoader(ds, **kw))

    tgt_loader = make_it(cur_labels, aug_keys[:r1])
    s_loss = SharedCommonLoss(model, src_ids)
    t_loss = SharedCommonLoss(model, src_ids)
    ema = OnlineEma(model, decay=0.996)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps - 1, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, growth_interval=100000, enabled=True)
    aug_gen = torch.Generator(device=device).manual_seed(seed * 1009 + 17)
    model.train()
    bn = [p for n, p in model.named_buffers() if n.endswith(("running_mean", "running_var", "num_batches_tracked"))]

    for step, s in enumerate(src_loader, 1):
        t = next(tgt_loader)
        s_pix = s[0].to(device, non_blocking=True, dtype=torch.float32) / 255.0
        t_weak = t[0].to(device, non_blocking=True, dtype=torch.float32) / 255.0
        t_strong = strong_photometric_aug(t_weak, aug_gen)
        pixels = torch.cat((s_pix, t_strong), dim=0)
        saved = [p.clone() for p in bn]
        while True:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = model(pixels)
                sl, _ = s_loss.forward(v5.prediction_slice(pred, slice(0, 8)), s[1])
                tl, _ = t_loss.forward(v5.prediction_slice(pred, slice(8, None)), t[1])
                loss = sl + 0.5 * tl
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(params, 10.0)
            if torch.isfinite(norm):
                scaler.step(opt)
                scaler.update()
                break
            sc = scaler.get_scale()
            with torch.no_grad():
                for p, old in zip(bn, saved, strict=True):
                    p.copy_(old)
            scaler.update(new_scale=sc / 2)
        ema.update(step)
        if step < steps:
            sched.step()
        if step in (r1, r2):
            del tgt_loader
            stage = 1 if step == r1 else 2
            ckpt_mid = work / f"ema_stage{stage}.pt"
            save_ckpt(ema.model, ckpt_mid, cfg["imgsz"])
            cur_labels, info = pgr_sar_refresh_train("chv", ckpt_mid, cur_labels, cfg)
            next_slice = aug_keys[r1:r2] if stage == 1 else aug_keys[r2:]
            tgt_loader = make_it(cur_labels, next_slice, offset=27000 * stage)
            model.train()

    save_ckpt(ema.model, work / "ema_last.pt", cfg["imgsz"])
    vm = chv_proto.eval_2cls(work / "ema_last.pt", work / "val", cfg, chv_proto.chv_dataset("val"))
    tm = chv_proto.eval_2cls(work / "ema_last.pt", work / "test", cfg, chv_proto.chv_dataset("test"))
    print(
        f"PZOOM {p_zoom:.2f} CHV s42 | VAL mAP50:95={vm['original_coordinates']['mAP50:95']*100:.2f} "
        f"| TEST mAP50={tm['original_coordinates']['mAP50']*100:.2f} mAP50:95={tm['original_coordinates']['mAP50:95']*100:.2f}",
        flush=True,
    )
    return vm, tm


def sweep_pzoom():
    out = {}
    for pz in (0.0, 0.25, 0.50, 0.75):
        if abs(pz - 0.50) < 1e-6:
            vm = read(run_dir("chv", "hpsa_ppe", 42) / "val/metrics.json")
            tm = read(run_dir("chv", "hpsa_ppe", 42) / "test/metrics.json")
        else:
            vm, tm = run_pzoom_one(pz)
        out[f"{pz:.2f}"] = {
            "val_mAP50": round(vm["original_coordinates"]["mAP50"] * 100.0, 2),
            "val_mAP50_95": round(vm["original_coordinates"]["mAP50:95"] * 100.0, 2),
            "test_mAP50": round(tm["original_coordinates"]["mAP50"] * 100.0, 2),
            "test_mAP50_95": round(tm["original_coordinates"]["mAP50:95"] * 100.0, 2),
            "test_APS640": round(tm["input_640"]["AP-S"] * 100.0, 2),
        }
    store(OUT_ROOT / "pzoom_sensitivity.json", out)
    print("PZOOM SENSITIVITY DONE:", json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    sweep_tau_high()
    sweep_pzoom()
