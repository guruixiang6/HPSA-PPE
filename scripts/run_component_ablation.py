"""Experiments 1 & 5:
  - Exp 1 (Unified Weak->Strong Ablation + Orthogonal PG-ST-only, 18 runs):
      pgr_ws       : +PGR static pseudo-labels under unified Weak->Strong + Smooth-BN EMA
      sar_ws       : +PGR+Residual-SAR static pseudo-labels under unified Weak->Strong + Smooth-BN EMA
      pgst_only_ws : Orthogonal ablation (NO PGR, NO SAR): global baseline pseudo-labels + PA-Zoom +
                     global-only non-destructive PG-Evo refresh at T/3 and 2T/3 under Weak->Strong
  - Exp 5 (Original Source-Free DDT, 6 runs):
      ddt_sf       : Dual-Rate Dynamic Teacher (ICCV 2025) with ZERO source replay (target-only UDA)

Bit-for-bit identical initialization, seeds (42/43/44), sampling sequences, LR schedule (1e-4 -> 1e-5),
Smooth-BN EMA (0.996 / DualRate 0.990+0.999), and evaluators as outputs/benchmarks.
"""
import argparse
import math
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader
from ultralytics import YOLO

import hpsa_ppe._detections as pgr
from hpsa_ppe import _chv as chv_proto
from hpsa_ppe._initialize import initialize
from hpsa_ppe.baselines.weak_strong import DualRateEma, OnlineEma, SharedCommonLoss, decode_teacher_boxes, strong_photometric_aug
from hpsa_ppe.baselines.fixed_pseudo import StaticPseudoTarget
from hpsa_ppe.train import BENCHMARKS, ETA_MIN, LR, SEEDS, SourceDataset, UnlabeledTargetDataset, bench_spec, evaluate_run, make_hpsa_target_iter, read, save_ckpt, store
from hpsa_ppe import _yolo_init as v5
from hpsa_ppe import pg_st as m

ROOT = Path("outputs/ablation")
EXP1_METHODS = ("pgr_ws", "sar_ws", "pgst_only_ws")
EXP5_METHODS = ("ddt_sf",)
ALL_METHODS = EXP1_METHODS + EXP5_METHODS


def run_dir(bench, method, seed):
    return ROOT / bench / f"{method}_seed{seed}"


def cache_for(bench, method):
    if bench == "cppe":
        if method == "pgr_ws":
            return Path("outputs/pgr_only/target_train.json")
        if method == "sar_ws":
            return Path("outputs/sar/cache/target_train_sar_no_uas.json")
        if method == "pgst_only_ws":
            return Path("outputs/cppe_initial/cache/target_train_baseline.json")
    elif bench == "chv":
        if method == "pgr_ws":
            return chv_proto.CACHE / "chv_train_pgr.json"
        if method == "sar_ws":
            return chv_proto.CACHE / "chv_train_sar.json"
        if method == "pgst_only_ws":
            return chv_proto.CACHE / "chv_train_baseline.json"
    raise ValueError(f"Unsupported cache_for({bench}, {method})")


def global_only_refresh(bench, teacher_ckpt, current_labels, cfg, files, src_ids):
    """Global-only 640x640 non-destructive refresh (NO PGR, NO Residual-SAR) for +PG-ST-only ablation."""
    teacher = YOLO(teacher_ckpt)
    t0 = time.perf_counter()
    raw_to_local = {raw_id: idx for idx, raw_id in enumerate(src_ids)}
    proposals = {}
    for i in range(0, len(files), 8):
        grp = files[i:i + 8]
        imgs = [pgr.read_image(x) for x in grp]
        preds = pgr.predict_boxes(teacher, imgs, cfg, cfg["imgsz"], 0.50, src_ids, batch=8)
        for p, rows in zip(grp, preds, strict=True):
            proposals[p.as_posix()] = [
                {"cls": raw_to_local[r["raw_cls"]], "box": r["box"], "score": float(r["score"]), "q": 1.0}
                for r in rows
                if r["raw_cls"] in raw_to_local and r["score"] >= 0.50
            ]
    merged = {
        k: {"positive": m.merge_one(v["positive"], proposals[k]), "uncertain": []}
        for k, v in current_labels.items()
    }
    n0 = sum(len(v["positive"]) for v in current_labels.values())
    n1 = sum(len(v["positive"]) for v in merged.values())
    return merged, {"before": n0, "after": n1, "added": n1 - n0, "seconds": time.perf_counter() - t0}


def train_static_ws(bench, method, seed):
    """Train +PGR (W->S) or +PGR+SAR (W->S) under exact unified Weak->Strong Smooth-BN EMA protocol."""
    work = run_dir(bench, method, seed)
    if (work / "test/metrics.json").is_file() and (work / "val/metrics.json").is_file() and (work / "training.json").is_file():
        print(f"SKIP ALREADY DONE: {bench} {method} s{seed}", flush=True)
        return

    spec = bench_spec(bench, seed)
    cfg, seq, src_ids = spec["cfg"], spec["seq"], spec["source_ids"]
    steps, spe = spec["steps"], spec["steps_per_epoch"]
    work.mkdir(parents=True, exist_ok=True)

    if (work / "ema_last.pt").is_file() and (work / "training.json").is_file():
        evaluate_run(bench, method, seed, work / "ema_last.pt", work, cfg)
        return

    cache_p = cache_for(bench, method)
    assert cache_p.is_file(), f"Missing pseudo-label cache: {cache_p}"

    model, device = initialize(cfg)
    src_ds = SourceDataset(cfg["imgsz"], src_ids)
    src_loader = iter(DataLoader(src_ds, batch_sampler=seq["source"], num_workers=cfg["workers"],
                                 pin_memory=True, collate_fn=v5.collate))
    tgt_ds = StaticPseudoTarget(spec["target_files"], cfg["imgsz"], cache_p)
    tgt_loader = iter(DataLoader(tgt_ds, batch_sampler=seq["target"], num_workers=cfg["workers"],
                                 pin_memory=True, collate_fn=v5.collate))

    s_loss = SharedCommonLoss(model, src_ids)
    t_loss = SharedCommonLoss(model, src_ids)
    ema = OnlineEma(model, decay=0.996)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps - 1, eta_min=ETA_MIN)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, growth_interval=100000, enabled=True)
    aug_gen = torch.Generator(device=device).manual_seed(seed * 1009 + (17 if bench == "chv" else 7))

    model.train()
    bn = [p for n, p in model.named_buffers() if n.endswith(("running_mean", "running_var", "num_batches_tracked"))]
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    t0 = time.perf_counter()
    hist, retries, first_lr = [], 0, None

    for step, s in enumerate(src_loader, 1):
        t = next(tgt_loader)
        lr = opt.param_groups[0]["lr"]
        if step == 1:
            first_lr = lr
        s_pix = s[0].to(device, non_blocking=True, dtype=torch.float32) / 255.0
        t_pix = strong_photometric_aug(t[0].to(device, non_blocking=True, dtype=torch.float32) / 255.0, aug_gen)
        pixels = torch.cat((s_pix, t_pix), dim=0)
        saved = [p.clone() for p in bn]
        while True:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = model(pixels)
                sl, _ = s_loss.forward(v5.prediction_slice(pred, slice(0, 8)), s[1])
                tl, _ = t_loss.forward(v5.prediction_slice(pred, slice(8, None)), t[1])
                loss = sl + 0.5 * tl
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at {bench} {method} s{seed} step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(params, 10.0)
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
        totals += torch.stack((sl.detach(), tl.detach(), norm.detach()))
        if step % spe == 0:
            a, b, gn = (totals / spe).tolist()
            ep = step // spe
            hist.append({"epoch": ep, "updates": step, "source_loss": a, "target_loss": b, "grad_norm": gn, "lr": lr})
            totals.zero_()
            store(work / "history.json", hist)
            if ep in (1, spec["epochs"] // 2, spec["epochs"]):
                print(f"ABL {bench.upper()} {method} s{seed} ep{ep}: src={a:.3f} tgt={b:.3f} lr={lr:.6f}", flush=True)

    assert step == steps and math.isclose(first_lr, LR, abs_tol=1e-12) and math.isclose(lr, ETA_MIN, abs_tol=1e-12)
    hashes = {
        "last.pt": save_ckpt(model, work / "last.pt", cfg["imgsz"]),
        "ema_last.pt": save_ckpt(ema.model, work / "ema_last.pt", cfg["imgsz"]),
    }
    store(work / "training.json", {
        "benchmark": bench, "method": method, "seed": seed, "updates": step,
        "pseudo_cache": cache_p.as_posix(), "sequence_sha256": seq["sha256"],
        "first_lr": first_lr, "last_lr": lr, "sha256": hashes,
        "amp_retries": retries, "seconds": time.perf_counter() - t0,
    })
    evaluate_run(bench, method, seed, work / "ema_last.pt", work, cfg)


def train_pgst_only_ws(bench, seed):
    """Orthogonal ablation (+PG-ST only, NO PGR, NO Residual-SAR) under unified Weak->Strong protocol."""
    method = "pgst_only_ws"
    work = run_dir(bench, method, seed)
    if (work / "test/metrics.json").is_file() and (work / "val/metrics.json").is_file() and (work / "training.json").is_file():
        print(f"SKIP ALREADY DONE: {bench} {method} s{seed}", flush=True)
        return

    spec = bench_spec(bench, seed)
    cfg, seq, src_ids = spec["cfg"], spec["seq"], spec["source_ids"]
    steps, spe = spec["steps"], spec["steps_per_epoch"]
    r1, r2 = spec["refresh_steps"]
    work.mkdir(parents=True, exist_ok=True)

    if (work / "ema_last.pt").is_file() and (work / "training.json").is_file():
        evaluate_run(bench, method, seed, work / "ema_last.pt", work, cfg)
        return

    cache_p = cache_for(bench, method)
    assert cache_p.is_file(), f"Missing baseline cache: {cache_p}"

    model, device = initialize(cfg)
    src_ds = SourceDataset(cfg["imgsz"], src_ids)
    src_loader = iter(DataLoader(src_ds, batch_sampler=seq["source"], num_workers=cfg["workers"],
                                 pin_memory=True, collate_fn=v5.collate))
    aug_keys = m.augment_keys(seq["target"])
    cur_labels = read(cache_p)
    tgt_loader = make_hpsa_target_iter(spec["target_files"], cfg["imgsz"], cur_labels, seed, aug_keys[:r1], cfg["workers"])

    s_loss = SharedCommonLoss(model, src_ids)
    t_loss = SharedCommonLoss(model, src_ids)
    ema = OnlineEma(model, decay=0.996)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps - 1, eta_min=ETA_MIN)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, growth_interval=100000, enabled=True)
    aug_gen = torch.Generator(device=device).manual_seed(seed * 1009 + (17 if bench == "chv" else 7))

    model.train()
    bn = [p for n, p in model.named_buffers() if n.endswith(("running_mean", "running_var", "num_batches_tracked"))]
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    t0 = time.perf_counter()
    hist, refresh_log, retries, first_lr = [], [], 0, None

    for step, s in enumerate(src_loader, 1):
        t = next(tgt_loader)
        lr = opt.param_groups[0]["lr"]
        if step == 1:
            first_lr = lr
        s_pix = s[0].to(device, non_blocking=True, dtype=torch.float32) / 255.0
        t_pix = strong_photometric_aug(t[0].to(device, non_blocking=True, dtype=torch.float32) / 255.0, aug_gen)
        pixels = torch.cat((s_pix, t_pix), dim=0)
        saved = [p.clone() for p in bn]
        while True:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = model(pixels)
                sl, _ = s_loss.forward(v5.prediction_slice(pred, slice(0, 8)), s[1])
                tl, _ = t_loss.forward(v5.prediction_slice(pred, slice(8, None)), t[1])
                loss = sl + 0.5 * tl
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at {bench} {method} s{seed} step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(params, 10.0)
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
        totals += torch.stack((sl.detach(), tl.detach(), norm.detach()))
        if step % spe == 0:
            a, b, gn = (totals / spe).tolist()
            ep = step // spe
            hist.append({"epoch": ep, "updates": step, "source_loss": a, "target_loss": b, "grad_norm": gn, "lr": lr})
            totals.zero_()
            store(work / "history.json", hist)
            if ep in (1, spec["epochs"] // 3, (2 * spec["epochs"]) // 3, spec["epochs"]):
                print(f"ABL {bench.upper()} {method} s{seed} ep{ep}: src={a:.3f} tgt={b:.3f} lr={lr:.6f}", flush=True)

        if step in (r1, r2):
            del tgt_loader
            stage = 1 if step == r1 else 2
            ckpt_mid = work / f"ema_stage{stage}.pt"
            save_ckpt(ema.model, ckpt_mid, cfg["imgsz"])
            cur_labels, info = global_only_refresh(bench, ckpt_mid, cur_labels, cfg, spec["target_files"], src_ids)
            store(work / f"merged_stage{stage}.json", cur_labels)
            refresh_log.append({"stage": stage, "step": step, **info})
            print(f"GLOBAL REFRESH {bench.upper()} {method} s{seed} stage{stage}: {info['before']} -> {info['after']} (+{info['added']})", flush=True)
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
    store(work / "training.json", {
        "benchmark": bench, "method": method, "seed": seed, "updates": step,
        "pseudo_cache": cache_p.as_posix(), "sequence_sha256": seq["sha256"],
        "first_lr": first_lr, "last_lr": lr, "sha256": hashes,
        "global_refreshes": refresh_log, "amp_retries": retries, "seconds": time.perf_counter() - t0,
    })
    evaluate_run(bench, method, seed, work / "ema_last.pt", work, cfg)


def train_ddt_source_free(bench, seed):
    """Exp 5: Original Source-Free DDT (ICCV 2025) — DualRateEma with ZERO source-domain image replay."""
    method = "ddt_sf"
    work = run_dir(bench, method, seed)
    if (work / "test/metrics.json").is_file() and (work / "val/metrics.json").is_file() and (work / "training.json").is_file():
        print(f"SKIP ALREADY DONE: {bench} {method} s{seed}", flush=True)
        return

    spec = bench_spec(bench, seed)
    cfg, seq, src_ids = spec["cfg"], spec["seq"], spec["source_ids"]
    steps, spe = spec["steps"], spec["steps_per_epoch"]
    work.mkdir(parents=True, exist_ok=True)

    if (work / "ema_last.pt").is_file() and (work / "training.json").is_file():
        evaluate_run(bench, method, seed, work / "ema_last.pt", work, cfg)
        return

    model, device = initialize(cfg)
    tgt_ds = UnlabeledTargetDataset(spec["target_files"], cfg["imgsz"])
    tgt_loader = iter(DataLoader(tgt_ds, batch_sampler=seq["target"], num_workers=cfg["workers"],
                                 pin_memory=True, collate_fn=v5.collate))

    t_loss = SharedCommonLoss(model, src_ids)
    ema = DualRateEma(model)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps - 1, eta_min=ETA_MIN)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, growth_interval=100000, enabled=True)
    aug_gen = torch.Generator(device=device).manual_seed(seed * 1009 + (17 if bench == "chv" else 7))

    model.train()
    bn = [p for n, p in model.named_buffers() if n.endswith(("running_mean", "running_var", "num_batches_tracked"))]
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    t0 = time.perf_counter()
    hist, retries, first_lr, pseudo_box_total = [], 0, None, 0
    thrs = [0.50] * len(src_ids)

    for step, t in enumerate(tgt_loader, 1):
        lr = opt.param_groups[0]["lr"]
        if step == 1:
            first_lr = lr
        t_weak = t[0].to(device, non_blocking=True, dtype=torch.float32) / 255.0
        t_strong = strong_photometric_aug(t_weak, aug_gen)

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            t_dec, _ = ema.model(t_weak)
        t_boxes = decode_teacher_boxes(t_dec, src_ids, thrs, soft_mode="score")
        pseudo_box_total += sum(len(b) for b in t_boxes)

        saved = [p.clone() for p in bn]
        while True:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                pt = model(t_strong)
                tl, _ = t_loss.forward(pt, t_boxes)
                loss = 0.5 * tl
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at {bench} {method} s{seed} step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(params, 10.0)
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
        totals += torch.stack((tl.detach(), norm.detach()))
        if step % spe == 0:
            b, gn = (totals / spe).tolist()
            ep = step // spe
            hist.append({
                "epoch": ep, "updates": step, "target_loss": b, "grad_norm": gn,
                "lr": lr, "avg_pseudo_per_img": pseudo_box_total / (spe * 8.0),
            })
            totals.zero_()
            pseudo_box_total = 0
            store(work / "history.json", hist)
            if ep in (1, spec["epochs"] // 2, spec["epochs"]):
                print(f"SF-DDT {bench.upper()} s{seed} ep{ep}: tgt={b:.3f} pl/img={hist[-1]['avg_pseudo_per_img']:.2f}", flush=True)

    assert step == steps and math.isclose(first_lr, LR, abs_tol=1e-12) and math.isclose(lr, ETA_MIN, abs_tol=1e-12)
    hashes = {
        "last.pt": save_ckpt(model, work / "last.pt", cfg["imgsz"]),
        "ema_last.pt": save_ckpt(ema.model, work / "ema_last.pt", cfg["imgsz"]),
    }
    store(work / "training.json", {
        "benchmark": bench, "method": method, "seed": seed, "updates": step,
        "source_replay": False, "sequence_sha256": seq["sha256"],
        "first_lr": first_lr, "last_lr": lr, "sha256": hashes,
        "amp_retries": retries, "seconds": time.perf_counter() - t0,
    })
    evaluate_run(bench, method, seed, work / "ema_last.pt", work, cfg)


def run_one(bench, method, seed):
    if method in ("pgr_ws", "sar_ws"):
        train_static_ws(bench, method, seed)
    elif method == "pgst_only_ws":
        train_pgst_only_ws(bench, seed)
    elif method == "ddt_sf":
        train_ddt_source_free(bench, seed)
    else:
        raise ValueError(method)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", choices=("exp1", "exp5", "all"), default="all")
    p.add_argument("--bench", choices=("cppe", "chv", "all"), default="all")
    p.add_argument("--method", choices=ALL_METHODS + ("all",), default="all")
    p.add_argument("--seed", type=int, default=0, help="0 means all seeds (42,43,44)")
    a = p.parse_args()

    benches = BENCHMARKS if a.bench == "all" else (a.bench,)
    seeds = SEEDS if a.seed == 0 else (a.seed,)
    if a.method != "all":
        methods = (a.method,)
    elif a.exp == "exp1":
        methods = EXP1_METHODS
    elif a.exp == "exp5":
        methods = EXP5_METHODS
    else:
        methods = ALL_METHODS

    for bench in benches:
        for method in methods:
            for seed in seeds:
                run_one(bench, method, seed)
    print(f"DONE exp1_unified_ws_ablation ({a.exp})", flush=True)


if __name__ == "__main__":
    main()
