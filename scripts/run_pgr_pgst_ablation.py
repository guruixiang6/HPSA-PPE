"""Experiment 6: Causal Residual-SAR Isolation (PGR + PG-ST WITHOUT Residual-SAR; row √ | × | √).
Runs 9 total unified Weak->Strong experiments (3 seeds: 42/43/44 across all 3 benchmarks):
  1. SH17 -> CPPE  : Gen0 = +PGR cache; PG-Evo at T/3 & 2T/3 uses PGR + Truncation-Only WBF (NO SAR)
  2. SH17 -> CHV   : Gen0 = +PGR cache; PG-Evo at T/3 & 2T/3 uses PGR + Truncation-Only WBF (NO SAR)
  3. CPPE -> CHV   : Gen0 = +PGR cache; PG-Evo at T/3 & 2T/3 uses PGR-only (pgr_out from run_pgr_sar_cppe_2cls, NO SAR)

Bit-for-bit identical initialization, sampling sequences, PA-Zoom (p_zoom=0.50), strong_photometric_aug,
Smooth-BN EMA (0.996), SharedCommonLoss, LR schedule, and evaluators as HPSA-PPE.
"""
import argparse
import math
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader
from ultralytics import YOLO

import hpsa_ppe._detections as pgr
from hpsa_ppe.data import paths
from hpsa_ppe import _chv as chv_proto
from hpsa_ppe import _hybrid_protocol as c2c_proto
from hpsa_ppe._hybrid_train import CPPESource2Class, evaluate_both as eval_c2c, make_hpsa_iter
from hpsa_ppe._initialize import initialize
from hpsa_ppe.baselines.weak_strong import OnlineEma, SharedCommonLoss, strong_photometric_aug
from hpsa_ppe.train import ETA_MIN, LR, SEEDS, SourceDataset, bench_spec, evaluate_run, make_hpsa_target_iter, read, save_ckpt, store
from hpsa_ppe import _yolo_init as v5
from hpsa_ppe._fusion import trace_merge
from hpsa_ppe import pgr as flip
from hpsa_ppe import residual_sar as v6
from hpsa_ppe import pg_st as m

ROOT = Path("outputs/ablation")
METHOD = "pgr_pgst_no_sar"


def pgr_only_refresh_sh17(bench, teacher_ckpt, current_labels, cfg):
    """Non-destructive PG-Evo refresh using PGR + Truncation-Only WBF ONLY (ZERO Residual-SAR)."""
    teacher = YOLO(teacher_ckpt)
    t0 = time.perf_counter()
    if bench == "cppe":
        files = paths("target_train")
        poses = read("outputs/cppe_initial/cache/target_train_pose.json")
        items = {}
        for i in range(0, len(files), 8):
            keys = files[i:i + 8]
            images = [pgr.read_image(p) for p in keys]
            full = pgr.predict_boxes(teacher, images, cfg, 640, 0.10, (*pgr.SOURCE_IDS, *pgr.SUPPORT))
            people = [poses[p.as_posix()] for p in keys]
            with patch.object(pgr, "merge", flip.capture):
                originals = pgr.candidates_for_batch(teacher, images, full, people, cfg)
            for key, global_rows, old in zip(keys, full, originals, strict=True):
                det, regions, selected, w, h = old
                three = trace_merge(*old)
                anchors = [dict(row, cls=pgr.COMMON[row["raw_cls"]], q=1.0) for row in global_rows
                           if row["raw_cls"] in pgr.COMMON and row["score"] >= 0.50]
                high = v6.high_set(anchors, three)
                items[key.as_posix()] = {"shape": [h, w], "high": high, "low": []}
        empty_scores = {k: [] for k in items}
        wbf_only, _ = v6.outputs(items, empty_scores, 1.01, 1.01)
        proposals = {k: [dict(row, q=1.0) for row in doc["positive"]] for k, doc in wbf_only.items()}
    else:
        orig_pr, orig_fb, orig_pred = pgr.pose_regions, pgr.fallback_regions, pgr.predict_boxes

        def pr_hv(people, w, h):
            return [r for r in orig_pr(people, w, h) if r.cls in (0, 2)]

        def fb_hv(regions, dets):
            orig_fb(regions, dets)
            regions[:] = [r for r in regions if r.cls in (0, 2)]

        def pred_hv(mod, ims, c, sz, conf, cls, batch=16):
            return orig_pred(mod, ims, c, sz, conf, chv_proto.CHV_SOURCE_IDS if sz == 320 else cls, batch=batch)

        files = chv_proto.chv_files("train")
        poses = read(chv_proto.CACHE / "chv_train_pose.json")
        items = {}
        with patch.object(pgr, "pose_regions", pr_hv), patch.object(pgr, "fallback_regions", fb_hv):
            for i in range(0, len(files), 8):
                grp = files[i:i + 8]
                ims = [pgr.read_image(x) for x in grp]
                full = orig_pred(teacher, ims, cfg, 640, 0.10, (*chv_proto.CHV_SOURCE_IDS, *pgr.SUPPORT))
                ppl = [poses[x.as_posix()] for x in grp]
                with patch.object(pgr, "merge", flip.capture), patch.object(pgr, "predict_boxes", pred_hv):
                    originals = pgr.candidates_for_batch(teacher, ims, full, ppl, cfg)
                for key, gr, old in zip(grp, full, originals, strict=True):
                    det, regions, selected, w, h = old
                    three = [r for r in trace_merge(*old) if r["cls"] in (0, 2)]
                    anchors = [dict(row, cls=pgr.COMMON[row["raw_cls"]], q=1.0) for row in gr
                               if row["raw_cls"] in chv_proto.CHV_SOURCE_IDS and row["score"] >= 0.50]
                    high = v6.high_set(anchors, three)
                    items[key.as_posix()] = {"shape": [h, w], "high": high, "low": []}
        empty_scores = {k: [] for k in items}
        wbf_only, _ = v6.outputs(items, empty_scores, 1.01, 1.01)
        proposals = {
            k: [dict(r, cls=chv_proto.FROM_PGR_CLS[r["cls"]], q=1.0) for r in doc["positive"]]
            for k, doc in wbf_only.items()
        }

    merged = {
        k: {"positive": m.merge_one(v["positive"], proposals[k]), "uncertain": []}
        for k, v in current_labels.items()
    }
    n0 = sum(len(v["positive"]) for v in current_labels.values())
    n1 = sum(len(v["positive"]) for v in merged.values())
    return merged, {"before": n0, "after": n1, "added": n1 - n0, "seconds": time.perf_counter() - t0}


def train_sh17_bench(bench, seed):
    work = ROOT / bench / f"{METHOD}_seed{seed}"
    if (work / "test/metrics.json").is_file() and (work / "val/metrics.json").is_file() and (work / "training.json").is_file():
        print(f"SKIP ALREADY DONE: {bench} {METHOD} s{seed}", flush=True)
        return

    spec = bench_spec(bench, seed)
    cfg, seq, src_ids = spec["cfg"], spec["seq"], spec["source_ids"]
    steps, spe = spec["steps"], spec["steps_per_epoch"]
    r1, r2 = spec["refresh_steps"]
    work.mkdir(parents=True, exist_ok=True)

    if (work / "ema_last.pt").is_file() and (work / "training.json").is_file():
        evaluate_run(bench, METHOD, seed, work / "ema_last.pt", work, cfg)
        return

    gen0_path = (
        Path("outputs/pgr_only/target_train.json")
        if bench == "cppe"
        else chv_proto.CACHE / "chv_train_pgr.json"
    )
    assert gen0_path.is_file(), f"Missing PGR cache: {gen0_path}"

    model, device = initialize(cfg)
    src_ds = SourceDataset(cfg["imgsz"], src_ids)
    src_loader = iter(DataLoader(src_ds, batch_sampler=seq["source"], num_workers=cfg["workers"],
                                 pin_memory=True, collate_fn=v5.collate))
    aug_keys = m.augment_keys(seq["target"])
    cur_labels = read(gen0_path)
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
                raise FloatingPointError(f"Non-finite loss at {bench} {METHOD} s{seed} step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(params, 10.0)
            if torch.isfinite(norm):
                scaler.step(opt)
                scaler.update()
                break
            sc = scaler.get_scale()
            if sc <= 1:
                raise FloatingPointError(f"Non-finite grad at {bench} {METHOD} s{seed} step {step}")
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
                print(f"NO-SAR {bench.upper()} s{seed} ep{ep}: src={a:.3f} tgt={b:.3f} lr={lr:.6f}", flush=True)

        if step in (r1, r2):
            del tgt_loader
            stage = 1 if step == r1 else 2
            ckpt_mid = work / f"ema_stage{stage}.pt"
            save_ckpt(ema.model, ckpt_mid, cfg["imgsz"])
            cur_labels, info = pgr_only_refresh_sh17(bench, ckpt_mid, cur_labels, cfg)
            store(work / f"merged_stage{stage}.json", cur_labels)
            refresh_log.append({"stage": stage, "step": step, **info})
            print(f"PGR-ONLY REFRESH {bench.upper()} s{seed} stage{stage}: {info['before']} -> {info['after']} (+{info['added']})", flush=True)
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
        "benchmark": bench, "method": METHOD, "seed": seed, "updates": step,
        "pseudo_cache": gen0_path.as_posix(), "sequence_sha256": seq["sha256"],
        "first_lr": first_lr, "last_lr": lr, "sha256": hashes,
        "pgr_only_refreshes": refresh_log, "amp_retries": retries, "seconds": time.perf_counter() - t0,
    })
    evaluate_run(bench, METHOD, seed, work / "ema_last.pt", work, cfg)


def train_cppe_to_chv(seed):
    """CPPE -> CHV: PGR + PG-ST WITHOUT Residual-SAR (exact counterpart to cppe_to_chv_benchmark hpsa_ppe)."""
    work = ROOT / "cppe_to_chv" / f"{METHOD}_seed{seed}"
    if (work / "test/metrics.json").is_file() and (work / "val/metrics.json").is_file() and (work / "training.json").is_file():
        print(f"SKIP ALREADY DONE: cppe_to_chv {METHOD} s{seed}", flush=True)
        return

    cfg = c2c_proto.cfg_for(seed)
    seq = c2c_proto.sequence_for(seed)
    steps, spe = c2c_proto.STEPS, c2c_proto.STEPS_PER_EPOCH
    r1, r2 = c2c_proto.REFRESH_STEPS
    work.mkdir(parents=True, exist_ok=True)

    if (work / "ema_last.pt").is_file() and (work / "training.json").is_file():
        eval_c2c(METHOD, seed, work / "ema_last.pt", work, cfg)
        return

    gen0_path = c2c_proto.CACHE / "chv_train_pgr.json"
    assert gen0_path.is_file(), f"Missing CPPE->CHV PGR cache: {gen0_path}"
    target_files = chv_proto.chv_files("train")
    poses = read(chv_proto.CACHE / "chv_train_pose.json")

    model, device = c2c_proto.init_from_cppe(cfg)
    src_ds = CPPESource2Class(cfg["imgsz"])
    src_loader = iter(DataLoader(src_ds, batch_sampler=seq["source"], num_workers=cfg["workers"],
                                 pin_memory=True, collate_fn=v5.collate))
    aug_keys = m.augment_keys(seq["target"])
    cur_labels = read(gen0_path)
    tgt_loader = make_hpsa_iter(target_files, cfg["imgsz"], cur_labels, seed, aug_keys[:r1], cfg["workers"])

    s_loss = SharedCommonLoss(model, c2c_proto.CPPE_CHV_SOURCE_IDS)
    t_loss = SharedCommonLoss(model, c2c_proto.CPPE_CHV_SOURCE_IDS)
    ema = OnlineEma(model, decay=0.996)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=c2c_proto.LR, weight_decay=0.0005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps - 1, eta_min=c2c_proto.ETA_MIN)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, growth_interval=100000, enabled=True)
    aug_gen = torch.Generator(device=device).manual_seed(seed * 1009 + 29)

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
                raise FloatingPointError(f"Non-finite loss at cppe_to_chv {METHOD} s{seed} step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(params, 10.0)
            if torch.isfinite(norm):
                scaler.step(opt)
                scaler.update()
                break
            sc = scaler.get_scale()
            if sc <= 1:
                raise FloatingPointError(f"Non-finite grad at cppe_to_chv {METHOD} s{seed} step {step}")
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
            if ep in (1, c2c_proto.EPOCHS // 3, (2 * c2c_proto.EPOCHS) // 3, c2c_proto.EPOCHS):
                print(f"NO-SAR CPPE->CHV s{seed} ep{ep}: src={a:.3f} tgt={b:.3f} lr={lr:.6f}", flush=True)

        if step in (r1, r2):
            del tgt_loader
            stage = 1 if step == r1 else 2
            ckpt_mid = work / f"ema_stage{stage}.pt"
            save_ckpt(ema.model, ckpt_mid, cfg["imgsz"])
            tr0 = time.perf_counter()
            teacher_mid = YOLO(ckpt_mid)
            pgr_out, sar_out = c2c_proto.run_pgr_sar_cppe_2cls(teacher_mid, target_files, poses, cfg, c2c_proto.SAR_CKPT)
            n_pgr = sum(len(v["positive"]) for v in pgr_out.values())
            n_sar = sum(len(v["positive"]) for v in sar_out.values())
            n0 = sum(len(v["positive"]) for v in cur_labels.values())
            cur_labels = {
                k: {"positive": m.merge_one(v["positive"], pgr_out[k]["positive"]), "uncertain": []}
                for k, v in cur_labels.items()
            }
            n1 = sum(len(v["positive"]) for v in cur_labels.values())
            store(work / f"merged_stage{stage}.json", cur_labels)
            info = {
                "stage": stage, "step": step, "before": n0, "after": n1, "added": n1 - n0,
                "pgr_prop_boxes": n_pgr, "sar_prop_boxes": n_sar, "sar_delta": n_sar - n_pgr,
                "seconds": time.perf_counter() - tr0,
            }
            refresh_log.append(info)
            print(
                f"PGR-ONLY REFRESH CPPE->CHV s{seed} stage{stage}: {n0} -> {n1} (+{n1-n0}; sar_delta={n_sar-n_pgr})",
                flush=True,
            )
            next_slice = aug_keys[r1:r2] if stage == 1 else aug_keys[r2:]
            tgt_loader = make_hpsa_iter(
                target_files, cfg["imgsz"], cur_labels, seed, next_slice,
                cfg["workers"], seed_offset=27000 * stage,
            )
            model.train()

    assert step == steps and math.isclose(first_lr, c2c_proto.LR, abs_tol=1e-12) and math.isclose(lr, c2c_proto.ETA_MIN, abs_tol=1e-12)
    hashes = {
        "last.pt": save_ckpt(model, work / "last.pt", cfg["imgsz"]),
        "ema_last.pt": save_ckpt(ema.model, work / "ema_last.pt", cfg["imgsz"]),
    }
    store(work / "training.json", {
        "benchmark": "cppe_to_chv", "method": METHOD, "seed": seed, "updates": step,
        "pseudo_cache": gen0_path.as_posix(), "sequence_sha256": seq["sha256"],
        "first_lr": first_lr, "last_lr": lr, "sha256": hashes,
        "pgr_only_refreshes": refresh_log, "amp_retries": retries, "seconds": time.perf_counter() - t0,
    })
    eval_c2c(METHOD, seed, work / "ema_last.pt", work, cfg)


def summarize():
    out = {}
    for bench in ("cppe", "chv", "cppe_to_chv"):
        m50, m95, aps, val95 = [], [], [], []
        for s in SEEDS:
            d = ROOT / bench / f"{METHOD}_seed{s}"
            tm = read(d / "test/metrics.json")
            vm = read(d / "val/metrics.json")
            m50.append(tm["original_coordinates"]["mAP50"] * 100.0)
            m95.append(tm["original_coordinates"]["mAP50:95"] * 100.0)
            aps.append(tm["input_640"]["AP-S"] * 100.0)
            val95.append(vm["original_coordinates"]["mAP50:95"] * 100.0)
        out[bench] = {
            "mAP50": {"mean": round(statistics.mean(m50), 2), "std": round(statistics.stdev(m50), 2), "raw": [round(x, 3) for x in m50]},
            "mAP50:95": {"mean": round(statistics.mean(m95), 2), "std": round(statistics.stdev(m95), 2), "raw": [round(x, 3) for x in m95]},
            "AP-S640": {"mean": round(statistics.mean(aps), 2), "std": round(statistics.stdev(aps), 2), "raw": [round(x, 3) for x in aps]},
            "val_mAP50:95": {"mean": round(statistics.mean(val95), 2), "std": round(statistics.stdev(val95), 2)},
        }
        print(
            f"[SUMMARY {bench:11s}] PGR+PG-ST (no SAR): "
            f"mAP50={out[bench]['mAP50']['mean']:.2f}±{out[bench]['mAP50']['std']:.2f} | "
            f"mAP50:95={out[bench]['mAP50:95']['mean']:.2f}±{out[bench]['mAP50:95']['std']:.2f} | "
            f"AP-S640={out[bench]['AP-S640']['mean']:.2f}±{out[bench]['AP-S640']['std']:.2f}",
            flush=True,
        )
    store(ROOT / "exp6_pgr_pgst_no_sar_summary.json", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bench", choices=("cppe", "chv", "cppe_to_chv", "all"), default="all")
    a = p.parse_args()
    benches = ("cppe", "chv", "cppe_to_chv") if a.bench == "all" else (a.bench,)
    for bench in benches:
        for seed in SEEDS:
            if bench == "cppe_to_chv":
                train_cppe_to_chv(seed)
            else:
                train_sh17_bench(bench, seed)
    if a.bench == "all":
        summarize()


if __name__ == "__main__":
    main()
