"""Final 16-run supplement for 100% publication-grade Main Tables:
  1. Oracle seeds 43 & 44 on CPPE & CHV (4 runs) -> full 3-seed Mean ± Std Oracle on both benchmarks.
  2. Baseline (Weak->Strong + Smooth-BN EMA) seeds 42/43/44 on CPPE & CHV (6 runs).
  3. SAHI (Weak->Strong + Smooth-BN EMA) seeds 42/43/44 on CPPE & CHV (6 runs).
Generates final_paper_tables.md & final_paper_tables.json cleanly separating:
  - Main Table 1 & 2 (100% unified Weak->Strong Smooth-BN EMA + 3-seed Oracle)
  - Ablation Table 3 (100% unified standard-flip monotonic ablation ladder + Weak->Strong row).
"""
import argparse
import math
from pathlib import Path
import statistics
import time

import torch
from torch.utils.data import DataLoader, Dataset

import hpsa_ppe._detections as pgr
from hpsa_ppe.data import paths
from hpsa_ppe._oracle_cppe import OracleImages
from hpsa_ppe import _chv as chv_proto
from hpsa_ppe._oracle_chv import CHVOracleTarget
from hpsa_ppe._initialize import initialize
from hpsa_ppe import _yolo_init as v5
from hpsa_ppe._yolo import transform

from hpsa_ppe.baselines.weak_strong import OnlineEma, SharedCommonLoss, strong_photometric_aug
from hpsa_ppe.train import BENCHMARKS, ETA_MIN, LR, ROOT, SEEDS, SourceDataset, bench_spec, evaluate_run, read, run_dir, save_ckpt, store


class StaticPseudoTarget(Dataset):
    def __init__(self, files, size, pseudo_path):
        self.files = list(files)
        self.size = size
        self.pseudo = read(pseudo_path)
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


class CHVOracleKeyAdapter(Dataset):
    def __init__(self, size):
        self.inner = CHVOracleTarget(size)

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, key):
        index, flip_flag = key
        return self.inner[(index, flip_flag, 0, 0)]


def cache_for(bench, method):
    if bench == "cppe":
        return Path("outputs/cppe_initial/cache/target_train_baseline.json") if method == "baseline_ws" else Path("outputs/cppe_sahi/cache/target_train_sahi.json")
    return chv_proto.CACHE / ("chv_train_baseline.json" if method == "baseline_ws" else "chv_train_sahi.json")


def train_supplement_one(bench, method, seed):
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

    is_oracle = (method == "oracle")
    ckpt_name = "last.pt" if is_oracle else "ema_last.pt"
    if (work / ckpt_name).is_file() and (work / "training.json").is_file():
        evaluate_run(bench, method, seed, work / ckpt_name, work, cfg)
        return

    model, device = initialize(cfg)
    src_ds = SourceDataset(cfg["imgsz"], src_ids)
    src_loader = iter(DataLoader(src_ds, batch_sampler=seq["source"], num_workers=cfg["workers"],
                                 pin_memory=True, collate_fn=v5.collate))

    if is_oracle:
        if bench == "cppe":
            tgt_ds = OracleImages(cfg)
            tgt_ds.preflight()
        else:
            tgt_ds = CHVOracleKeyAdapter(cfg["imgsz"])
    else:
        tgt_ds = StaticPseudoTarget(spec["target_files"], cfg["imgsz"], cache_for(bench, method))

    tgt_loader = iter(DataLoader(tgt_ds, batch_sampler=seq["target"], num_workers=cfg["workers"],
                                 pin_memory=True, collate_fn=v5.collate))

    s_loss = SharedCommonLoss(model, src_ids)
    t_loss = SharedCommonLoss(model, src_ids)
    ema = None if is_oracle else OnlineEma(model, decay=0.996)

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
        t_pix = t[0].to(device, non_blocking=True, dtype=torch.float32) / 255.0
        if not is_oracle:
            t_pix = strong_photometric_aug(t_pix, aug_gen)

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

        if ema is not None:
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
                print(f"SUPP {bench.upper()} {method} s{seed} ep{ep}: src={a:.3f} tgt={b:.3f} lr={lr:.6f}", flush=True)

    assert step == steps and math.isclose(first_lr, LR, abs_tol=1e-12) and math.isclose(lr, ETA_MIN, abs_tol=1e-12)
    hashes = {"last.pt": save_ckpt(model, work / "last.pt", cfg["imgsz"])}
    if ema is not None:
        hashes["ema_last.pt"] = save_ckpt(ema.model, work / "ema_last.pt", cfg["imgsz"])
    store(work / "training.json", {
        "benchmark": bench, "method": method, "seed": seed, "updates": step,
        "sequence_sha256": seq["sha256"], "first_lr": first_lr, "last_lr": lr,
        "sha256": hashes, "amp_retries": retries, "seconds": time.perf_counter() - t0,
    })
    evaluate_run(bench, method, seed, work / ckpt_name, work, cfg)
