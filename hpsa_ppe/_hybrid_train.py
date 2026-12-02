"""Stage 3: Train & evaluate all 21 runs (6 unified Weak->Strong UDA methods x 3 seeds + 3 Oracle seeds)
for Benchmark 3: Construction-PPE -> CHV (12-class cppe_yolo8n.pt + sar_cppe.pt -> CHV 2 classes)."""
import argparse
from copy import deepcopy
import math
import time

import torch
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO

import hpsa_ppe._detections as pgr
from hpsa_ppe.data import annotations, boxes_pixels, paths
from hpsa_ppe import _chv as chv_proto
from hpsa_ppe._oracle_chv import CHVOracleTarget
from hpsa_ppe.baselines.weak_strong import DiffAlignModule, DualRateEma, MGPLTracker, OnlineEma, SharedCommonLoss, decode_teacher_boxes, strong_photometric_aug
from hpsa_ppe.train import PAZoomTargetDataset, UnlabeledTargetDataset
from hpsa_ppe import _yolo_init as v5
from hpsa_ppe import pg_st as m
from hpsa_ppe._yolo import transform

from hpsa_ppe._hybrid_protocol import ALL_RUNS, CACHE, CPPE_CHV_SOURCE_IDS, EPOCHS, ETA_MIN, LR, REFRESH_STEPS, ROOT, SAR_CKPT, SEEDS, STEPS, STEPS_PER_EPOCH, UDA_METHODS, cfg_for, eval_cppe_2cls, folder, init_from_cppe, primary_ckpt, read, run_pgr_sar_cppe_2cls, sequence_for, sha, store
from hpsa_ppe._hybrid_source import find_cppe_label


class CPPESource2Class(Dataset):
    """Construction-PPE 700 source training images filtered to shared CHV classes (0=Helmet, 2=Vest)."""

    def __init__(self, size):
        self.files = paths("target_train")
        self.size = size
        assert len(self.files) == 700
        self.labels = [find_cppe_label(p) for p in self.files]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, key):
        index, flip_flag = key
        p = self.files[index]
        img = pgr.read_image(p)
        h, w = img.shape[:2]
        pos = boxes_pixels(annotations(self.labels[index], CPPE_CHV_SOURCE_IDS), w, h)
        rows = [box + [1.0] for box in pos]
        pixels, boxes = transform(img, rows, self.size, flip_flag)
        return pixels, boxes, torch.empty((0, 6))


class CHVStaticTarget(Dataset):
    def __init__(self, size, cache_path):
        self.files = chv_proto.chv_files("train")
        self.size = size
        self.pseudo = read(cache_path)
        assert set(self.pseudo) == {p.as_posix() for p in self.files}

    def __len__(self):
        return len(self.files)

    def __getitem__(self, key):
        index, flip_flag = key
        p = self.files[index]
        img = pgr.read_image(p)
        rows = [[r["cls"], *r["box"], 1.0] for r in self.pseudo[p.as_posix()]["positive"]]
        pixels, labels = transform(img, rows, self.size, flip_flag)
        return pixels, labels, torch.empty((0, 6))


class CHVOracleAdapter(Dataset):
    def __init__(self, size):
        self.inner = CHVOracleTarget(size)

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, key):
        index, flip_flag = key
        return self.inner[(index, flip_flag, 0, 0)]


def save_ckpt(model, path, imgsz):
    tmp = path.with_suffix(".pt.part")
    torch.save({"model": deepcopy(model).cpu().float(), "train_args": {"imgsz": imgsz}}, tmp)
    tmp.replace(path)
    return sha(path)


def make_hpsa_iter(files, size, labels, seed, batch_keys, workers, seed_offset=0):
    ds = PAZoomTargetDataset(files, size, labels, seed)
    kw = dict(num_workers=workers, pin_memory=True, collate_fn=v5.collate, batch_sampler=batch_keys)
    if seed_offset:
        kw["generator"] = torch.Generator().manual_seed(seed + seed_offset)
    return iter(DataLoader(ds, **kw))


def preflight():
    cfg = cfg_for(42)
    for s in SEEDS:
        sequence_for(s)
    model, device = init_from_cppe(cfg)
    assert device.type == "cuda"
    model.train()
    loss_fn = SharedCommonLoss(model, CPPE_CHV_SOURCE_IDS)
    da = DiffAlignModule(channels=(64, 128, 256), source_ids=CPPE_CHV_SOURCE_IDS).to(device)
    ema_ddt = DualRateEma(model)
    mgpl = MGPLTracker(CPPE_CHV_SOURCE_IDS)
    x_s = torch.rand(2, 3, 640, 640, device=device)
    x_t = torch.rand(2, 3, 640, 640, device=device)
    pos_s = [torch.tensor([[0.0, 100.0, 100.0, 150.0, 150.0, 1.0]]), torch.empty((0, 6))]
    with torch.no_grad():
        t_dec, t_raw = ema_ddt.model(x_t)
    thrs, img_pres = mgpl.update_and_thresholds(t_dec)
    t_boxes = decode_teacher_boxes(t_dec, CPPE_CHV_SOURCE_IDS, thrs, soft_mode="mgpl", img_presence=img_pres)
    with torch.autocast("cuda", dtype=torch.float16):
        pred = model(torch.cat((x_s, x_t)))
        ps = v5.prediction_slice(pred, slice(0, 2))
        pt = v5.prediction_slice(pred, slice(2, 4))
        sl, _ = loss_fn.forward(ps, pos_s)
        tl, _ = loss_fn.forward(pt, t_boxes)
        l_adv = da(ps, pt, t_raw["scores"], 0.5)
        l_img = mgpl.image_level_loss(pt["scores"], img_pres)
        tot = sl + 0.5 * tl + 0.01 * l_adv + 0.25 * l_img
    assert torch.isfinite(tot)
    tot.backward()
    print("CPPE->CHV 12-CLASS-HEAD PREFLIGHT PASSED!", flush=True)


def evaluate_both(method, seed, ckpt_path, work, cfg):
    val_ds = chv_proto.chv_dataset("val")
    test_ds = chv_proto.chv_dataset("test")
    vm = eval_cppe_2cls(ckpt_path, work / "val", cfg, val_ds)
    tm = eval_cppe_2cls(ckpt_path, work / "test", cfg, test_ds)
    vo, v6_ = vm["original_coordinates"], vm["input_640"]
    to, t6 = tm["original_coordinates"], tm["input_640"]
    print(
        f"EVAL CPPE->CHV {method} s{seed} | "
        f"VAL mAP50={vo['mAP50']*100:.2f} mAP50:95={vo['mAP50:95']*100:.2f} AP-S640={v6_['AP-S']*100:.2f} | "
        f"TEST mAP50={to['mAP50']*100:.2f} mAP50:95={to['mAP50:95']*100:.2f} AP-S640={t6['AP-S']*100:.2f}",
        flush=True,
    )


def train_one(method, seed):
    work = folder(method, seed)
    if (work / "test/metrics.json").is_file() and (work / "val/metrics.json").is_file() and (work / "training.json").is_file():
        print(f"SKIP ALREADY DONE: cppe->chv {method} s{seed}", flush=True)
        return
    if method == "oracle":
        for um in UDA_METHODS:
            for us in SEEDS:
                assert (folder(um, us) / "test/metrics.json").is_file(), f"Refusing Oracle before {um} s{us}"

    cfg = cfg_for(seed)
    seq = sequence_for(seed)
    work.mkdir(parents=True, exist_ok=True)
    is_oracle = (method == "oracle")
    is_hpsa = (method == "hpsa_ppe")
    is_online = method in ("ddt", "diffalign", "mgpl")
    ckpt_name = primary_ckpt(method)

    if (work / ckpt_name).is_file() and (work / "training.json").is_file():
        evaluate_both(method, seed, work / ckpt_name, work, cfg)
        return

    model, device = init_from_cppe(cfg)
    src_ds = CPPESource2Class(cfg["imgsz"])
    src_loader = iter(DataLoader(src_ds, batch_sampler=seq["source"], num_workers=cfg["workers"],
                                 pin_memory=True, collate_fn=v5.collate))

    files = chv_proto.chv_files("train")
    if is_hpsa:
        aug_keys = m.augment_keys(seq["target"])
        cur_labels = read(CACHE / "chv_train_sar.json")
        r1, r2 = REFRESH_STEPS
        tgt_loader = make_hpsa_iter(files, cfg["imgsz"], cur_labels, seed, aug_keys[:r1], cfg["workers"])
        refresh_log = []
    elif is_oracle:
        tgt_loader = iter(DataLoader(CHVOracleAdapter(cfg["imgsz"]), batch_sampler=seq["target"],
                                     num_workers=cfg["workers"], pin_memory=True, collate_fn=v5.collate))
    elif is_online:
        tgt_loader = iter(DataLoader(UnlabeledTargetDataset(files, cfg["imgsz"]), batch_sampler=seq["target"],
                                     num_workers=cfg["workers"], pin_memory=True, collate_fn=v5.collate))
    else:
        cpath = CACHE / ("chv_train_baseline.json" if method == "baseline_ws" else "chv_train_sahi.json")
        tgt_loader = iter(DataLoader(CHVStaticTarget(cfg["imgsz"], cpath), batch_sampler=seq["target"],
                                     num_workers=cfg["workers"], pin_memory=True, collate_fn=v5.collate))

    s_loss = SharedCommonLoss(model, CPPE_CHV_SOURCE_IDS)
    t_loss = SharedCommonLoss(model, CPPE_CHV_SOURCE_IDS)
    ema = None if is_oracle else (DualRateEma(model) if method == "ddt" else OnlineEma(model, decay=0.996))
    da_mod = DiffAlignModule(channels=(64, 128, 256), source_ids=CPPE_CHV_SOURCE_IDS).to(device) if method == "diffalign" else None
    mgpl_trk = MGPLTracker(CPPE_CHV_SOURCE_IDS) if method == "mgpl" else None

    params = [p for p in model.parameters() if p.requires_grad]
    param_groups = (
        [{"params": params, "lr": LR, "weight_decay": 0.0005},
         {"params": list(da_mod.parameters()), "lr": LR * 2.0, "weight_decay": 0.0005}]
        if da_mod is not None else [{"params": params, "lr": LR, "weight_decay": 0.0005}]
    )
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS - 1, eta_min=ETA_MIN)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, growth_interval=100000, enabled=True)
    aug_gen = torch.Generator(device=device).manual_seed(seed * 1009 + 41)

    model.train()
    if da_mod is not None:
        da_mod.train()
    bn = [p for n, p in model.named_buffers() if n.endswith(("running_mean", "running_var", "num_batches_tracked"))]
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    t0 = time.perf_counter()
    hist, retries, first_lr, pl_cnt = [], 0, None, 0

    for step, s in enumerate(src_loader, 1):
        t = next(tgt_loader)
        lr = opt.param_groups[0]["lr"]
        if step == 1:
            first_lr = lr
        s_pix = s[0].to(device, non_blocking=True, dtype=torch.float32) / 255.0
        t_weak = t[0].to(device, non_blocking=True, dtype=torch.float32) / 255.0
        t_pix = t_weak if is_oracle else strong_photometric_aug(t_weak, aug_gen)

        if is_online:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                t_dec, t_raw = ema.model(t_weak)
            if method == "mgpl":
                thrs, img_pres = mgpl_trk.update_and_thresholds(t_dec)
                t_boxes = decode_teacher_boxes(t_dec, CPPE_CHV_SOURCE_IDS, thrs, soft_mode="mgpl", img_presence=img_pres)
            elif method == "ddt":
                img_pres = None
                t_boxes = decode_teacher_boxes(t_dec, CPPE_CHV_SOURCE_IDS, [0.50, 0.50], soft_mode="score")
            else:
                img_pres = None
                t_boxes = decode_teacher_boxes(t_dec, CPPE_CHV_SOURCE_IDS, [0.50, 0.50], soft_mode="const")
        else:
            t_boxes, t_raw, img_pres = t[1], None, None

        pl_cnt += sum(len(b) for b in t_boxes)
        pixels = torch.cat((s_pix, t_pix), dim=0)
        saved = [p.clone() for p in bn]
        progress = float(step - 1) / max(1, STEPS - 1)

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
                raise FloatingPointError(f"Non-finite loss at cppe->chv {method} s{seed} step {step}")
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
                raise FloatingPointError(f"Non-finite grad at cppe->chv {method} s{seed} step {step}")
            with torch.no_grad():
                for p, old in zip(bn, saved, strict=True):
                    p.copy_(old)
            scaler.update(new_scale=sc / 2)
            retries += 1

        if ema is not None:
            ema.update(step)
        if step < STEPS:
            sched.step()
        totals += torch.stack((sl.detach(), tl.detach(), aux.detach(), norm.detach()))
        if step % STEPS_PER_EPOCH == 0:
            a, b, ax, gn = (totals / STEPS_PER_EPOCH).tolist()
            ep = step // STEPS_PER_EPOCH
            row = {"epoch": ep, "updates": step, "source_loss": a, "target_loss": b, "aux_loss": ax,
                   "grad_norm": gn, "lr": lr, "avg_pseudo_per_img": pl_cnt / (STEPS_PER_EPOCH * 8.0)}
            hist.append(row)
            totals.zero_()
            pl_cnt = 0
            store(work / "history.json", hist)
            if ep in (1, 7, 14, EPOCHS):
                print(f"CPPE->CHV {method} s{seed} ep{ep}: src={a:.3f} tgt={b:.3f} aux={ax:.3f} pl/img={row['avg_pseudo_per_img']:.2f} lr={lr:.6f}", flush=True)

        if is_hpsa and step in REFRESH_STEPS:
            del tgt_loader
            stage = 1 if step == REFRESH_STEPS[0] else 2
            ckpt_mid = work / f"ema_stage{stage}.pt"
            save_ckpt(ema.model, ckpt_mid, cfg["imgsz"])
            tr_t0 = time.perf_counter()
            poses = read(chv_proto.CACHE / "chv_train_pose.json")
            _, proposals = run_pgr_sar_cppe_2cls(YOLO(str(ckpt_mid)), files, poses, cfg, SAR_CKPT)
            merged = {k: {"positive": m.merge_one(v["positive"], proposals[k]["positive"]), "uncertain": []}
                      for k, v in cur_labels.items()}
            n0 = sum(len(v["positive"]) for v in cur_labels.values())
            n1 = sum(len(v["positive"]) for v in merged.values())
            cur_labels = merged
            info = {"stage": stage, "step": step, "before": n0, "after": n1, "added": n1 - n0, "seconds": time.perf_counter() - tr_t0}
            store(work / f"merged_stage{stage}.json", cur_labels)
            refresh_log.append(info)
            print(f"PG-Evo REFRESH CPPE->CHV s{seed} stage{stage}: {n0} -> {n1} (+{n1-n0} boxes, {info['seconds']:.1f}s)", flush=True)
            next_slice = aug_keys[r1:r2] if stage == 1 else aug_keys[r2:]
            tgt_loader = make_hpsa_iter(files, cfg["imgsz"], cur_labels, seed, next_slice, cfg["workers"], seed_offset=27000 * stage)
            model.train()

    assert step == STEPS and math.isclose(first_lr, LR, abs_tol=1e-12) and math.isclose(lr, ETA_MIN, abs_tol=1e-12)
    hashes = {"last.pt": save_ckpt(model, work / "last.pt", cfg["imgsz"])}
    if ema is not None:
        hashes["ema_last.pt"] = save_ckpt(ema.model, work / "ema_last.pt", cfg["imgsz"])
    meta = {
        "method": method, "seed": seed, "updates": step, "sequence_sha256": seq["sha256"],
        "first_lr": first_lr, "last_lr": lr, "sha256": hashes, "amp_retries": retries,
        "seconds": time.perf_counter() - t0,
    }
    if is_hpsa:
        meta["pg_evo_refreshes"] = refresh_log
    store(work / "training.json", meta)
    evaluate_both(method, seed, work / ckpt_name, work, cfg)


def train_all():
    for method, seed in ALL_RUNS:
        train_one(method, seed)
    print("ALL 21 CPPE->CHV RUNS COMPLETE!", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("preflight", "train_all"))
    a = p.parse_args()
    preflight() if a.action == "preflight" else train_all()
