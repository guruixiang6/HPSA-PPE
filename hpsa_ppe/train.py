"""Unified weak-to-strong training and evaluation for SH17 to CPPE and SH17 to CHV."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO

import hpsa_ppe._detections as pgr
from hpsa_ppe.data import SOURCE_IDS, annotations, boxes_pixels, label_path, paths
from hpsa_ppe.evaluate import validation
from hpsa_ppe import _chv as chv_proto
from hpsa_ppe import _cppe as cppe_proto
from hpsa_ppe._cppe_eval import pred_and_metrics
from hpsa_ppe._initialize import initialize
from hpsa_ppe import _yolo_init as v5
from hpsa_ppe._sar_features import residual
from hpsa_ppe._fusion import trace_merge
from hpsa_ppe import pgr as flip
from hpsa_ppe import residual_sar as v6
from hpsa_ppe import pg_st as m
from hpsa_ppe import _cppe_state as v7_proto
from hpsa_ppe import _cppe_refresh as v7_refresh
from hpsa_ppe import _cppe_test as cppe_posthoc
from hpsa_ppe._yolo import transform

from hpsa_ppe.baselines.weak_strong import DiffAlignModule, DualRateEma, MGPLTracker, OnlineEma, SharedCommonLoss, decode_teacher_boxes, strong_photometric_aug

ROOT = Path("outputs/benchmarks")
METHODS = ("hpsa_ppe", "ddt", "diffalign", "mgpl")
BENCHMARKS = ("cppe", "chv")
SEEDS = (42, 43, 44)
LR, ETA_MIN = 1e-4, 1e-5


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def store(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_ckpt(model, path, imgsz):
    tmp = path.with_suffix(".pt.part")
    torch.save({"model": deepcopy(model).cpu().float(), "train_args": {"imgsz": imgsz}}, tmp)
    tmp.replace(path)
    return sha(path)


class SourceDataset(Dataset):
    def __init__(self, size, source_ids):
        self.files = paths("source_train")
        self.size = size
        self.source_ids = tuple(source_ids)
        assert len(self.files) == 6479

    def __len__(self):
        return len(self.files)

    def __getitem__(self, key):
        index, flip_flag = key
        p = self.files[index]
        img = pgr.read_image(p)
        h, w = img.shape[:2]
        pos = boxes_pixels(annotations(label_path(p), self.source_ids), w, h)
        rows = [box + [1.0] for box in pos]
        pixels, boxes = transform(img, rows, self.size, flip_flag)
        return pixels, boxes, torch.empty((0, 6))


class UnlabeledTargetDataset(Dataset):
    """Loads ONLY raw target images (zero target GT labels touched)."""

    def __init__(self, files, size):
        self.files = list(files)
        self.size = size

    def __len__(self):
        return len(self.files)

    def __getitem__(self, key):
        index, flip_flag = key
        p = self.files[index]
        img = pgr.read_image(p)
        pixels, _ = transform(img, [], self.size, flip_flag)
        return pixels, torch.empty((0, 6)), torch.empty((0, 6))


class PAZoomTargetDataset(Dataset):
    """HPSA-PPE PA-Zoom target dataset: deterministic original-resolution part-aware zoom-in crops."""

    def __init__(self, files, size, pseudo, seed):
        self.files = list(files)
        self.size = size
        self.pseudo = pseudo
        self.seed = seed
        assert set(pseudo) == {p.as_posix() for p in self.files}

    def __len__(self):
        return len(self.files)

    def __getitem__(self, key):
        index, flip_flag, step, slot = key
        p = self.files[index]
        img = pgr.read_image(p)
        rows = self.pseudo[p.as_posix()]["positive"]
        if rows:
            rng = m.private_rng(self.seed, step, slot, index)
            if rng.random() < 0.5:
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


def run_dir(bench, method, seed):
    return ROOT / bench / f"{method}_seed{seed}"


def bench_spec(bench, seed):
    if bench == "cppe":
        cfg = cppe_proto.cfg_for(seed)
        seq, _ = cppe_proto.sequence(seed)
        return {
            "cfg": cfg,
            "seq": seq,
            "source_ids": tuple(SOURCE_IDS),
            "target_files": paths("target_train"),
            "steps": cppe_proto.STEPS,  # 2640
            "steps_per_epoch": 88,
            "epochs": 30,
            "refresh_steps": (880, 1760),  # ep10 (1/3) and ep20 (2/3)
            "gen1_path": v7_proto.V6 / "cache/target_train_sar_no_uas.json",
        }
    if bench == "chv":
        cfg = chv_proto.cfg_for(seed)
        seq = chv_proto.sequence_for(seed)
        return {
            "cfg": cfg,
            "seq": seq,
            "source_ids": tuple(chv_proto.CHV_SOURCE_IDS),
            "target_files": chv_proto.chv_files("train"),
            "steps": chv_proto.STEPS,  # 2660
            "steps_per_epoch": chv_proto.STEPS_PER_EPOCH,  # 133
            "epochs": chv_proto.EPOCHS,  # 20
            "refresh_steps": (931, 1862),  # ep7 (1/3) and ep14 (2/3)
            "gen1_path": chv_proto.CACHE / "chv_train_sar.json",
        }
    raise ValueError(bench)


def pgr_sar_refresh_train(bench, teacher_ckpt, current_labels, cfg):
    """Non-destructive PG-Evo refresh using frozen Pose + frozen Residual-SAR (sar_v6.pt)."""
    teacher = YOLO(teacher_ckpt)
    t0 = time.perf_counter()
    if bench == "cppe":
        proposals = v7_refresh.proposals(teacher, "target_train", "v7_full", cfg)
    else:
        weights = torch.load(chv_proto.V6_SAR, map_location="cpu", weights_only=True)
        sar_model = pgr.SAR(len(v6.SCHEMA[5][0]))
        sar_model.load_state_dict(weights["model"])
        sar_model.eval()
        center, scale = weights["center"], weights["scale"]
        orig_pose_regions = pgr.pose_regions
        orig_fallback = pgr.fallback_regions
        orig_predict = pgr.predict_boxes
        flip_predict = flip.PREDICT

        def pose_regions_hv(people, w, h):
            return [r for r in orig_pose_regions(people, w, h) if r.cls in (0, 2)]

        def fallback_hv(regions, detections):
            orig_fallback(regions, detections)
            regions[:] = [r for r in regions if r.cls in (0, 2)]

        def pred_hv(model, imgs, c, size, conf, classes, batch=16):
            return orig_predict(model, imgs, c, size, conf, chv_proto.CHV_SOURCE_IDS if size == 320 else classes, batch=batch)

        def flip_hv(model, imgs, c, size, conf, classes, batch=16):
            return flip_predict(model, imgs, c, size, conf, chv_proto.CHV_SOURCE_IDS if size == 320 else classes, batch=batch)

        files = chv_proto.chv_files("train")
        poses = read(chv_proto.CACHE / "chv_train_pose.json")
        items = {}
        with patch.object(pgr, "pose_regions", pose_regions_hv), patch.object(pgr, "fallback_regions", fallback_hv):
            for i in range(0, len(files), 8):
                group = files[i:i + 8]
                imgs = [pgr.read_image(x) for x in group]
                full = orig_predict(teacher, imgs, cfg, 640, 0.10, (*chv_proto.CHV_SOURCE_IDS, *pgr.SUPPORT))
                people = [poses[x.as_posix()] for x in group]
                with patch.object(pgr, "merge", flip.capture):
                    with patch.object(pgr, "predict_boxes", pred_hv):
                        originals = pgr.candidates_for_batch(teacher, imgs, full, people, cfg)
                    with patch.object(pgr, "predict_boxes", flip.flip_predictions), patch.object(flip, "PREDICT", flip_hv):
                        mirrored = pgr.candidates_for_batch(teacher, imgs, full, people, cfg)
                for key, global_rows, old, new in zip(group, full, originals, mirrored, strict=True):
                    det, regions, selected, w, h = old
                    reflected = [dict(p, view=p["view"] + "_flip") for p in new[0] if p["view"] != "global"]
                    three = [r for r in trace_merge(*old) if r["cls"] in (0, 2)]
                    five = [r for r in flip.merge(det + reflected, regions, selected, w, h) if r["cls"] in (0, 2)]
                    anchors = [dict(row, cls=pgr.COMMON[row["raw_cls"]], q=1.0) for row in global_rows
                               if row["raw_cls"] in chv_proto.CHV_SOURCE_IDS and row["score"] >= 0.50]
                    high = v6.high_set(anchors, three)
                    low = residual([p for p in five if 0.10 <= p["score"] < 0.50], high)
                    items[key.as_posix()] = {"shape": [h, w], "high": high, "low": low}
        scores, _ = v6.score(items, 5, sar_model, center, scale)
        _, out = v6.outputs(items, scores, 0.60, 0.60)
        proposals = {
            k: [dict(r, cls=chv_proto.FROM_PGR_CLS[r["cls"]], q=1.0) for r in doc["positive"]]
            for k, doc in out.items()
        }

    merged = {
        k: {"positive": m.merge_one(v["positive"], proposals[k]), "uncertain": []}
        for k, v in current_labels.items()
    }
    n0 = sum(len(v["positive"]) for v in current_labels.values())
    n1 = sum(len(v["positive"]) for v in merged.values())
    dt = time.perf_counter() - t0
    return merged, {"before": n0, "after": n1, "added": n1 - n0, "seconds": dt}


def preflight():
    """Verify forward/backward/AMP, 0-box edge case, DiffAlign, DDT layer-matched AEMA, MGPL, and HPSA-PPE."""
    cfg = cppe_proto.cfg_for(42)
    model, device = initialize(cfg)
    assert device.type == "cuda"
    model.train()

    for bench, src_ids in (("cppe", SOURCE_IDS), ("chv", chv_proto.CHV_SOURCE_IDS)):
        loss_fn = SharedCommonLoss(model, src_ids)
        x_s = torch.rand(2, 3, 640, 640, device=device)
        x_t = torch.rand(2, 3, 640, 640, device=device)
        pos_s = [torch.tensor([[0.0, 100.0, 100.0, 180.0, 180.0, 1.0]]), torch.empty((0, 6))]
        pos_empty = [torch.empty((0, 6)), torch.empty((0, 6))]
        da = DiffAlignModule(channels=(64, 128, 256), source_ids=src_ids).to(device)
        ema_ddt = DualRateEma(model)
        mgpl = MGPLTracker(src_ids)
        gen = torch.Generator(device=device).manual_seed(42)
        t_strong = strong_photometric_aug(x_t, gen)
        assert t_strong.shape == x_t.shape and float(t_strong.min()) >= 0.0 and float(t_strong.max()) <= 1.0

        with torch.no_grad():
            t_dec, t_raw = ema_ddt.model(x_t)
        thrs, img_pres = mgpl.update_and_thresholds(t_dec)
        assert len(thrs) == len(src_ids) and img_pres.shape == (2, len(src_ids))
        boxes_dec = decode_teacher_boxes(t_dec, src_ids, thrs, soft_mode="mgpl", img_presence=img_pres)
        assert len(boxes_dec) == 2

        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(torch.cat((x_s, t_strong)))
            ps = v5.prediction_slice(pred, slice(0, 2))
            pt = v5.prediction_slice(pred, slice(2, 4))
            sl, _ = loss_fn.forward(ps, pos_s)
            tl_empty, _ = loss_fn.forward(pt, pos_empty)
            l_adv = da(ps, pt, t_raw["scores"], progress=0.5)
            l_img = mgpl.image_level_loss(pt["scores"], img_pres)
            tot = sl + 0.5 * tl_empty + 0.01 * l_adv + 0.25 * l_img
        assert torch.isfinite(tot), f"Non-finite preflight loss on {bench}"
        tot.backward()
        model.zero_grad(set_to_none=True)

        # Verify DDT fast vs slow weights AND per-layer BN buffers match their own group rates
        wf0 = ema_ddt.fast_pairs[0][0].clone()
        ws0 = ema_ddt.slow_pairs[0][0].clone()
        bf0 = next(s for s, _ in ema_ddt.fast_buffers if s.is_floating_point()).clone()
        bs0 = next(s for s, _ in ema_ddt.slow_buffers if s.is_floating_point()).clone()
        with torch.no_grad():
            ema_ddt.fast_pairs[0][1].add_(1.0)
            ema_ddt.slow_pairs[0][1].add_(1.0)
            next(l for s, l in ema_ddt.fast_buffers if s.is_floating_point()).add_(1.0)
            next(l for s, l in ema_ddt.slow_buffers if s.is_floating_point()).add_(1.0)
        ema_ddt.update(1)
        df = float((ema_ddt.fast_pairs[0][0] - wf0).abs().mean())
        ds = float((ema_ddt.slow_pairs[0][0] - ws0).abs().mean())
        dbf = float((next(s for s, _ in ema_ddt.fast_buffers if s.is_floating_point()) - bf0).abs().mean())
        dbs = float((next(s for s, _ in ema_ddt.slow_buffers if s.is_floating_point()) - bs0).abs().mean())
        assert abs(df - 0.010) < 1e-4 and abs(ds - 0.001) < 1e-4, f"Bad DDT weight rates: {df} {ds}"
        assert abs(dbf - 0.010) < 1e-4 and abs(dbs - 0.001) < 1e-4, f"Bad DDT BN rates: {dbf} {dbs}"

        # Verify HPSA-PPE Gen1 caches exist
        spec = bench_spec(bench, 42)
        assert spec["gen1_path"].is_file(), f"Missing Gen1 cache: {spec['gen1_path']}"
        model, device = initialize(cfg)
        model.train()

    store(ROOT / "preflight.json", {"passed": True, "methods": list(METHODS), "benchmarks": list(BENCHMARKS)})
    print("UNIFIED WEAK->STRONG PREFLIGHT PASSED (HPSA-PPE + DDT ICCV25 + DiffAlign AAAI25 + MGPL ECCV26)!", flush=True)


def evaluate_run(bench, method, seed, ckpt_path, work, cfg):
    if bench == "cppe":
        val_ds = validation(cfg)
        pred_and_metrics(ckpt_path, work / "val", cfg, val_ds, f"{method}_s{seed}_cppe_val")
        test_ds = cppe_posthoc.dataset(cfg)
        pred_and_metrics(ckpt_path, work / "test", cfg, test_ds, f"{method}_s{seed}_cppe_test")
        val_m = read(work / "val/metrics.json")
        test_m = read(work / "test/metrics.json")
    else:
        val_ds = chv_proto.chv_dataset("val")
        val_m = chv_proto.eval_2cls(ckpt_path, work / "val", cfg, val_ds)
        test_ds = chv_proto.chv_dataset("test")
        test_m = chv_proto.eval_2cls(ckpt_path, work / "test", cfg, test_ds)
    vo, v6 = val_m["original_coordinates"], val_m["input_640"]
    to, t6 = test_m["original_coordinates"], test_m["input_640"]
    print(
        f"EVAL {bench.upper()} {method} s{seed} | "
        f"VAL mAP50={vo['mAP50']*100:.2f} mAP50:95={vo['mAP50:95']*100:.2f} AP-S640={v6['AP-S']*100:.2f} | "
        f"TEST mAP50={to['mAP50']*100:.2f} mAP50:95={to['mAP50:95']*100:.2f} AP-S640={t6['AP-S']*100:.2f}",
        flush=True,
    )


def make_hpsa_target_iter(files, size, labels, seed, batch_keys, workers, seed_offset=0):
    ds = PAZoomTargetDataset(files, size, labels, seed)
    kw = dict(num_workers=workers, pin_memory=True, collate_fn=v5.collate, batch_sampler=batch_keys)
    if seed_offset:
        kw["generator"] = torch.Generator().manual_seed(seed + seed_offset)
    return iter(DataLoader(ds, **kw))


def train_one(bench, method, seed):
    work = run_dir(bench, method, seed)
    if (work / "test/metrics.json").is_file() and (work / "val/metrics.json").is_file() and (work / "training.json").is_file():
        print(f"SKIP ALREADY DONE: {bench} {method} s{seed}", flush=True)
        return

    spec = bench_spec(bench, seed)
    cfg = spec["cfg"]
    seq = spec["seq"]
    src_ids = spec["source_ids"]
    steps = spec["steps"]
    spe = spec["steps_per_epoch"]
    work.mkdir(parents=True, exist_ok=True)

    if (work / "ema_last.pt").is_file() and (work / "training.json").is_file():
        evaluate_run(bench, method, seed, work / "ema_last.pt", work, cfg)
        return

    model, device = initialize(cfg)
    src_ds = SourceDataset(cfg["imgsz"], src_ids)
    src_loader = iter(DataLoader(src_ds, batch_sampler=seq["source"], num_workers=cfg["workers"],
                                 pin_memory=True, collate_fn=v5.collate))

    is_hpsa = (method == "hpsa_ppe")
    if is_hpsa:
        aug_keys = m.augment_keys(seq["target"])
        cur_labels = read(spec["gen1_path"])
        r1, r2 = spec["refresh_steps"]
        tgt_loader = make_hpsa_target_iter(spec["target_files"], cfg["imgsz"], cur_labels, seed, aug_keys[:r1], cfg["workers"])
        refresh_log = []
    else:
        tgt_ds = UnlabeledTargetDataset(spec["target_files"], cfg["imgsz"])
        tgt_loader = iter(DataLoader(tgt_ds, batch_sampler=seq["target"], num_workers=cfg["workers"],
                                     pin_memory=True, collate_fn=v5.collate))

    s_loss = SharedCommonLoss(model, src_ids)
    t_loss = SharedCommonLoss(model, src_ids)

    ema = DualRateEma(model) if method == "ddt" else OnlineEma(model, decay=0.996)
    da_mod = DiffAlignModule(channels=(64, 128, 256), source_ids=src_ids).to(device) if method == "diffalign" else None
    mgpl_trk = MGPLTracker(src_ids) if method == "mgpl" else None

    params = [p for p in model.parameters() if p.requires_grad]
    if da_mod is not None:
        param_groups = [
            {"params": params, "lr": LR, "weight_decay": 0.0005},
            {"params": list(da_mod.parameters()), "lr": LR * 2.0, "weight_decay": 0.0005},
        ]
    else:
        param_groups = [{"params": params, "lr": LR, "weight_decay": 0.0005}]

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps - 1, eta_min=ETA_MIN)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, growth_interval=100000, enabled=True)
    aug_gen = torch.Generator(device=device).manual_seed(seed * 1009 + (17 if bench == "chv" else 7))

    model.train()
    if da_mod is not None:
        da_mod.train()
    bn = [p for n, p in model.named_buffers() if n.endswith(("running_mean", "running_var", "num_batches_tracked"))]
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    t0 = time.perf_counter()
    hist, retries, first_lr = [], 0, None
    pseudo_box_total = 0

    for step, s in enumerate(src_loader, 1):
        t = next(tgt_loader)
        lr = opt.param_groups[0]["lr"]
        if step == 1:
            first_lr = lr

        s_pix = s[0].to(device, non_blocking=True, dtype=torch.float32) / 255.0
        t_weak = t[0].to(device, non_blocking=True, dtype=torch.float32) / 255.0
        t_strong = strong_photometric_aug(t_weak, aug_gen)

        if is_hpsa:
            t_boxes = t[1]
            t_raw = None
            img_pres = None
        else:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                t_dec, t_raw = ema.model(t_weak)
            if method == "mgpl":
                thrs, img_pres = mgpl_trk.update_and_thresholds(t_dec)
                t_boxes = decode_teacher_boxes(t_dec, src_ids, thrs, soft_mode="mgpl", img_presence=img_pres)
            elif method == "ddt":
                thrs = [0.50] * len(src_ids)
                img_pres = None
                t_boxes = decode_teacher_boxes(t_dec, src_ids, thrs, soft_mode="score")
            else:  # diffalign
                thrs = [0.50] * len(src_ids)
                img_pres = None
                t_boxes = decode_teacher_boxes(t_dec, src_ids, thrs, soft_mode="const")

        pseudo_box_total += sum(len(b) for b in t_boxes)
        pixels = torch.cat((s_pix, t_strong), dim=0)
        saved = [p.clone() for p in bn]
        progress = float(step - 1) / max(1, steps - 1)

        while True:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = model(pixels)
                ps = v5.prediction_slice(pred, slice(0, 8))
                pt = v5.prediction_slice(pred, slice(8, None))
                sl, _ = s_loss.forward(ps, s[1])
                tl, _ = t_loss.forward(pt, t_boxes)
                aux = torch.zeros((), device=device, dtype=sl.dtype)
                if method == "diffalign":
                    aux = da_mod(ps, pt, t_raw["scores"], progress)
                    loss = sl + 0.5 * tl + 0.01 * aux
                elif method == "mgpl":
                    aux = mgpl_trk.image_level_loss(pt["scores"], img_pres)
                    loss = sl + 0.5 * tl + 0.25 * aux
                else:
                    loss = sl + 0.5 * tl

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at {bench} {method} s{seed} step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            all_p = params + (list(da_mod.parameters()) if da_mod is not None else [])
            norm = torch.nn.utils.clip_grad_norm_(all_p, 10.0)
            if torch.isfinite(norm):
                scaler.step(opt)
                scaler.update()
                break
            sc = scaler.get_scale()
            if sc <= 1:
                raise FloatingPointError(f"Non-finite grad at {bench} {method} s{seed} step {step}")
            with torch.no_grad():
                for p, old in zip(bn, saved, strict=True):
                    p.copy_(old)
            scaler.update(new_scale=sc / 2)
            retries += 1

        ema.update(step)
        if step < steps:
            sched.step()

        totals += torch.stack((sl.detach(), tl.detach(), aux.detach(), norm.detach()))
        if step % spe == 0:
            a, b, ax, gn = (totals / spe).tolist()
            ep = step // spe
            row = {
                "epoch": ep, "updates": step, "source_loss": a, "target_loss": b,
                "aux_loss": ax, "grad_norm": gn, "lr": lr,
                "avg_pseudo_per_img": pseudo_box_total / (spe * 8.0),
            }
            if method == "mgpl":
                row["mgpl_mu"] = [round(x, 4) for x in mgpl_trk.mu]
            hist.append(row)
            totals.zero_()
            pseudo_box_total = 0
            store(work / "history.json", hist)
            if ep in (1, spec["epochs"] // 3, (2 * spec["epochs"]) // 3, spec["epochs"]):
                print(
                    f"{bench.upper()} {method} s{seed} ep{ep}: src={a:.3f} tgt={b:.3f} "
                    f"aux={ax:.3f} pl/img={row['avg_pseudo_per_img']:.2f} lr={lr:.6f}",
                    flush=True,
                )

        # Periodic non-destructive PG-Evo refresh at 1/3 and 2/3 for HPSA-PPE
        if is_hpsa and step in (r1, r2):
            del tgt_loader
            stage = 1 if step == r1 else 2
            ckpt_mid = work / f"ema_stage{stage}.pt"
            save_ckpt(ema.model, ckpt_mid, cfg["imgsz"])
            cur_labels, info = pgr_sar_refresh_train(bench, ckpt_mid, cur_labels, cfg)
            store(work / f"merged_stage{stage}.json", cur_labels)
            refresh_log.append({"stage": stage, "step": step, **info})
            print(
                f"PG-Evo REFRESH {bench.upper()} s{seed} stage{stage} (step {step}): "
                f"{info['before']} -> {info['after']} (+{info['added']} boxes, {info['seconds']:.1f}s)",
                flush=True,
            )
            next_slice = aug_keys[r1:r2] if stage == 1 else aug_keys[r2:]
            tgt_loader = make_hpsa_target_iter(
                spec["target_files"], cfg["imgsz"], cur_labels, seed, next_slice,
                cfg["workers"], seed_offset=27000 * stage,
            )
            model.train()

    assert step == steps and math.isclose(first_lr, LR, abs_tol=1e-12) and math.isclose(lr, ETA_MIN, abs_tol=1e-12)
    hashes = {
        "last.pt": save_ckpt(model, work / "last.pt", cfg["imgsz"]),
        "ema_last.pt": save_ckpt(ema.model, work / "ema_last.pt", cfg["imgsz"]),
    }
    meta = {
        "benchmark": bench, "method": method, "seed": seed, "updates": step,
        "sequence_sha256": seq["sha256"], "first_lr": first_lr, "last_lr": lr,
        "sha256": hashes, "amp_retries": retries, "seconds": time.perf_counter() - t0,
    }
    if is_hpsa:
        meta["pg_evo_refreshes"] = refresh_log
    store(work / "training.json", meta)

    evaluate_run(bench, method, seed, work / "ema_last.pt", work, cfg)


def train_all():
    for bench in BENCHMARKS:
        for seed in SEEDS:
            for method in METHODS:
                train_one(bench, method, seed)
    print("ALL 24 UNIFIED WEAK->STRONG SOTA RUNS COMPLETE!", flush=True)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "prepare", "train", "evaluate"))
    parser.add_argument("--bench", choices=(*BENCHMARKS, "cppe-to-chv"), default="cppe")
    parser.add_argument("--arch", choices=("yolov8n", "yolo11n", "rtdetr-r18"), default="yolov8n")
    parser.add_argument("--method", choices=(*METHODS, "baseline_ws", "sahi_ws", "oracle"), default="hpsa_ppe")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()

    if args.arch != "yolov8n" and args.bench != "chv":
        parser.error("Cross-architecture experiments were run on SH17 to CHV.")
    if args.arch != "yolov8n" and args.method not in ("hpsa_ppe", "baseline_ws", "mgpl"):
        parser.error("Cross-architecture methods are hpsa_ppe, baseline_ws and mgpl.")
    if args.action == "prepare":
        from hpsa_ppe.prepare import prepare
        prepare(args.bench, args.arch)
    elif args.action == "preflight":
        if args.arch != "yolov8n":
            parser.error("Use prepare for the detector-specific setup.")
        if args.bench == "cppe-to-chv":
            from hpsa_ppe._hybrid_train import preflight as hybrid_preflight
            hybrid_preflight()
        else:
            preflight()
    elif args.action == "evaluate":
        if not args.checkpoint:
            parser.error("--checkpoint is required for evaluate.")
        from hpsa_ppe.prepare import evaluate_checkpoint
        evaluate_checkpoint(args.bench, args.arch, args.checkpoint)
    elif args.arch == "yolo11n":
        from hpsa_ppe import _yolo11 as yolo11
        model = yolo11.pretrain_sh17("yolo11n")
        yolo11.build_offline_caches("yolo11n", model)
        yolo11.train_one("yolo11n", model, args.method, args.seed)
    elif args.arch == "rtdetr-r18":
        from hpsa_ppe import _rtdetr as rtdetr
        rtdetr.pretrain_sh17_rtdetr()
        rtdetr.build_rtdetr_offline()
        rtdetr.adapt_one(args.method, args.seed)
    elif args.bench == "cppe-to-chv":
        from hpsa_ppe._hybrid_train import train_one as hybrid_train
        hybrid_train(args.method, args.seed)
    elif args.method in METHODS:
        train_one(args.bench, args.method, args.seed)
    else:
        from hpsa_ppe.baselines.fixed_pseudo import train_supplement_one
        train_supplement_one(args.bench, args.method, args.seed)


if __name__ == "__main__":
    main()
