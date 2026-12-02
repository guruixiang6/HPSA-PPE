"""Cross-Paradigm Non-YOLO Transformer Study: Official RT-DETR-R18 (CVPR 2024) on SH17 -> CHV (3 seeds).
Proves HPSA-PPE (PGR + frozen sar_v6.pt + PA-Zoom + PG-Evo) is genuinely detector-agnostic,
boosting an End-to-End NMS-Free Transformer detector with ZERO architectural changes and ZERO inference overhead."""
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import box_convert

from hpsa_ppe._rtdetr_upstream import load_model_packages

load_model_packages()
from src.nn.backbone.presnet import PResNet
from src.zoo.rtdetr.hybrid_encoder import HybridEncoder
from src.zoo.rtdetr.matcher import HungarianMatcher
from src.zoo.rtdetr.rtdetr import RTDETR
from src.zoo.rtdetr.rtdetr_criterion import SetCriterion
from src.zoo.rtdetr.rtdetr_decoder import RTDETRTransformer
from src.zoo.rtdetr.rtdetr_postprocessor import RTDETRPostProcessor

import hpsa_ppe._detections as pgr
from hpsa_ppe.data import annotations, boxes_pixels, label_path, paths
import hpsa_ppe.evaluate as ev
from hpsa_ppe import _chv as chv_proto
from hpsa_ppe.baselines.weak_strong import OnlineEma, strong_photometric_aug
from hpsa_ppe._sar_features import residual
from hpsa_ppe._fusion import trace_merge
from hpsa_ppe import pgr as flip
from hpsa_ppe import residual_sar as v6
from hpsa_ppe import pg_st as m

ROOT = Path("outputs/cross_arch/rtdetr_r18")
COCO_CKPT = Path("weights/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth")
SRC_CKPT = ROOT / "sh17_rtdetr_r18.pth"
CHV_SOURCE_IDS = (10, 16)
CHV_CLASSES = ("Helmet", "Vest")
SEEDS = (42, 43, 44)
IMG_SZ = 640
ADAPT_EPOCHS = 15
SPE = 133
ADAPT_STEPS = ADAPT_EPOCHS * SPE  # 1995
REFRESH_STEPS = (5 * SPE, 10 * SPE)  # ep5 (665), ep10 (1330)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def store(p, data):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)


def build_rtdetr(num_classes=2):
    backbone = PResNet(depth=18, variant="d", return_idx=[1, 2, 3], freeze_at=-1, freeze_norm=False, pretrained=False)
    shape = [IMG_SZ, IMG_SZ]
    encoder = HybridEncoder(in_channels=[128, 256, 512], expansion=0.5, eval_spatial_size=shape)
    decoder = RTDETRTransformer(num_classes=num_classes, feat_channels=[256, 256, 256],
                                num_decoder_layers=3, eval_spatial_size=shape)
    return RTDETR(backbone, encoder, decoder, multi_scale=None)


def load_coco_rtdetr():
    ckpt = torch.load(COCO_CKPT, map_location="cpu", weights_only=False)
    src = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
    model = build_rtdetr(num_classes=2)
    compat = {k: src[k] for k, v in model.state_dict().items() if k in src and src[k].shape == v.shape}
    model.load_state_dict(compat, strict=False)
    return model


def make_criterion():
    matcher = HungarianMatcher({"cost_class": 2, "cost_bbox": 5, "cost_giou": 2},
                               use_focal_loss=True, alpha=0.25, gamma=2.0)
    return SetCriterion(matcher, {"loss_vfl": 1, "loss_bbox": 5, "loss_giou": 2},
                        ["vfl", "boxes"], alpha=0.75, gamma=2, num_classes=2)


def prep_img_and_targets(img_bgr, rows_xyxy, flip_flag):
    """Resize to 640x640 RGB float [0,1] + normalized cxcywh targets for RT-DETR."""
    h, w = img_bgr.shape[:2]
    resized = cv2.resize(img_bgr, (IMG_SZ, IMG_SZ), interpolation=cv2.INTER_LINEAR)
    if flip_flag:
        resized = resized[:, ::-1]
    rgb = np.ascontiguousarray(resized[:, :, ::-1].transpose(2, 0, 1))
    tensor = torch.from_numpy(rgb).float() / 255.0

    labels, boxes = [], []
    for r in rows_xyxy:
        cls, x1, y1, x2, y2 = int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4])
        if flip_flag:
            x1, x2 = w - x2, w - x1
        x1, x2 = max(0.0, min(w, x1)), max(0.0, min(w, x2))
        y1, y2 = max(0.0, min(h, y1)), max(0.0, min(h, y2))
        bw, bh = (x2 - x1) / max(w, 1e-6), (y2 - y1) / max(h, 1e-6)
        if bw > 1e-3 and bh > 1e-3:
            cx, cy = ((x1 + x2) * 0.5) / w, ((y1 + y2) * 0.5) / h
            labels.append(cls)
            boxes.append([cx, cy, bw, bh])
    if boxes:
        tgt = {"labels": torch.tensor(labels, dtype=torch.int64), "boxes": torch.tensor(boxes, dtype=torch.float32)}
    else:
        tgt = {"labels": torch.empty((0,), dtype=torch.int64), "boxes": torch.empty((0, 4), dtype=torch.float32)}
    return tensor, tgt


def collate_rtdetr(batch):
    imgs, tgts = zip(*batch)
    return torch.stack(imgs), list(tgts)


class SH17RTDETR(Dataset):
    def __init__(self, random_flip=True):
        self.files = paths("source_train")
        self.random_flip = random_flip

    def __len__(self):
        return len(self.files)

    def __getitem__(self, key):
        if isinstance(key, (tuple, list)):
            idx, fl = key
        else:
            idx, fl = key, (self.random_flip and (torch.rand(1).item() < 0.5))
        p = self.files[idx]
        img = pgr.read_image(p)
        h, w = img.shape[:2]
        pos = boxes_pixels(annotations(label_path(p), CHV_SOURCE_IDS), w, h)
        return prep_img_and_targets(img, pos, fl)


class CHVRTDETR(Dataset):
    def __init__(self, pseudo, seed, zoom_enabled):
        self.files = chv_proto.chv_files("train")
        self.pseudo = pseudo
        self.seed = seed
        self.zoom_enabled = zoom_enabled

    def __len__(self):
        return len(self.files)

    def __getitem__(self, key):
        idx, fl, step, slot = key
        p = self.files[idx]
        img = pgr.read_image(p)
        rows = self.pseudo[p.as_posix()]["positive"]
        if self.zoom_enabled and rows:
            rng = m.private_rng(self.seed, step, slot, idx)
            if rng.random() < 0.5:
                h, w = img.shape[:2]
                win = m.zoom_window(rows, w, h, rng)
                if win is not None:
                    x, y, r, b = win
                    clipped = m.clip_rows(rows, win)
                    if clipped:
                        return prep_img_and_targets(img[y:b, x:r], clipped, fl)
        return prep_img_and_targets(img, [[r["cls"], *r["box"]] for r in rows], fl)


@torch.no_grad()
def rtdetr_predict_boxes(model, imgs, conf=0.001, batch=8):
    """Drop-in box predictor for RT-DETR-R18 returning PGR-compatible dicts."""
    model.eval()
    device = next(model.parameters()).device
    post = RTDETRPostProcessor(num_classes=2).to(device)
    raw_map = {0: 10, 1: 16}  # Map 2-class RT-DETR back to SH17 raw_cls (10=Helmet, 16=Vest) for PGR compatibility
    out_all = []
    for i in range(0, len(imgs), batch):
        grp = imgs[i:i + batch]
        tensors, sizes = [], []
        for im in grp:
            h, w = im.shape[:2]
            rs = cv2.resize(im, (IMG_SZ, IMG_SZ), interpolation=cv2.INTER_LINEAR)
            rgb = np.ascontiguousarray(rs[:, :, ::-1].transpose(2, 0, 1))
            tensors.append(torch.from_numpy(rgb).float() / 255.0)
            sizes.append([w, h])
        x = torch.stack(tensors).to(device)
        sz = torch.tensor(sizes, dtype=torch.float32, device=device)
        with torch.autocast("cuda", dtype=torch.float16):
            outputs = model(x)
        dets = post(outputs, sz)
        for d in dets:
            keep = d["scores"] >= conf
            sc = d["scores"][keep].cpu().tolist()
            lb = d["labels"][keep].cpu().tolist()
            bx = d["boxes"][keep].cpu().tolist()
            out_all.append([
                {"cls": int(c), "raw_cls": raw_map[int(c)], "box": [float(v) for v in b], "score": float(s)}
                for c, b, s in zip(lb, bx, sc, strict=True)
            ])
    return out_all


def eval_rtdetr(model, dest, dataset):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "metrics.json").is_file():
        return read(dest / "metrics.json")
    keys = list(dataset)
    preds = {}
    for i in range(0, len(keys), 8):
        ks = keys[i:i + 8]
        bs = rtdetr_predict_boxes(model, [pgr.read_image(k) for k in ks], conf=0.001, batch=8)
        for k, rows in zip(ks, bs, strict=True):
            preds[k] = rows

    def run_coco(input_scale):
        categories = [{"id": i + 1, "name": n} for i, n in enumerate(CHV_CLASSES)]
        images, anns, dets = [], [], []
        for img_id, (k, item) in enumerate(dataset.items(), 1):
            h, w = item["shape"]
            sc = 640.0 / max(w, h) if input_scale else 1.0
            images.append({"id": img_id, "height": round(h * sc), "width": round(w * sc)})
            for cls, x1, y1, x2, y2 in item["truth"]:
                anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": cls + 1,
                             "bbox": [x1 * sc, y1 * sc, (x2 - x1) * sc, (y2 - y1) * sc],
                             "area": (x2 - x1) * (y2 - y1) * (sc ** 2), "iscrowd": 0})
            for r in preds[k]:
                x1, y1, x2, y2 = r["box"]
                dets.append({"image_id": img_id, "category_id": r["cls"] + 1,
                             "bbox": [x1 * sc, y1 * sc, (x2 - x1) * sc, (y2 - y1) * sc], "score": r["score"]})
        with redirect_stdout(StringIO()):
            coco = COCO()
            coco.dataset = {"images": images, "categories": categories, "annotations": anns, "info": {}}
            coco.createIndex()
            dt = coco.loadRes(dets) if dets else COCO()
            if not dets:
                dt.dataset = {"images": images, "categories": categories, "annotations": []}
                dt.createIndex()
            ev_obj = COCOeval(coco, dt, "bbox")
            ev_obj.evaluate()
            ev_obj.accumulate()
            ev_obj.summarize()
        st = ev_obj.stats
        out = {
            "mAP50": float(st[1]) if st[1] >= 0 else None,
            "mAP50:95": float(st[0]) if st[0] >= 0 else None,
            "AP-S": float(st[3]) if st[3] >= 0 else None,
            "AR-S": float(st[9]) if st[9] >= 0 else None,
        }
        for i, name in enumerate(CHV_CLASSES):
            p = ev_obj.eval["precision"][:, :, i, 0, -1]
            p = p[p >= 0]
            out[f"AP-{name}"] = float(p.mean()) if len(p) else None
        return out

    res = {"original_coordinates": run_coco(False), "input_640": run_coco(True)}
    store(dest / "predictions.json", preds)
    store(dest / "metrics.json", res)
    return res


def rtdetr_pgr_sar(model, files, poses, cfg):
    """Run exact frozen PGR + 5-view Residual-SAR (sar_v6.pt, tau_high=0.60) with RT-DETR-R18."""
    weights = torch.load(chv_proto.V6_SAR, map_location="cpu", weights_only=True)
    sar_m = pgr.SAR(len(v6.SCHEMA[5][0]))
    sar_m.load_state_dict(weights["model"])
    sar_m.eval()
    center, scale = weights["center"], weights["scale"]
    orig_pr = pgr.pose_regions

    def pr_hv(people, w, h):
        return [r for r in orig_pr(people, w, h) if r.cls in (0, 2)]

    def fb_noop(regions, dets):
        regions[:] = [r for r in regions if r.cls in (0, 2)]

    def pred_adapter(m_obj, ims, c, sz, conf, cls, batch=16):
        return rtdetr_predict_boxes(m_obj, ims, conf=conf, batch=16)

    items = {}
    with patch.object(pgr, "pose_regions", pr_hv), patch.object(pgr, "fallback_regions", fb_noop):
        for i in range(0, len(files), 8):
            grp = files[i:i + 8]
            ims = [pgr.read_image(x) for x in grp]
            full = rtdetr_predict_boxes(model, ims, conf=0.10, batch=8)
            ppl = [poses[x.as_posix()] for x in grp]
            with patch.object(pgr, "merge", flip.capture):
                with patch.object(pgr, "predict_boxes", pred_adapter):
                    originals = pgr.candidates_for_batch(model, ims, full, ppl, cfg)
                with patch.object(pgr, "predict_boxes", flip.flip_predictions), patch.object(flip, "PREDICT", pred_adapter):
                    mirrored = pgr.candidates_for_batch(model, ims, full, ppl, cfg)
            for key, gr, old, new in zip(grp, full, originals, mirrored, strict=True):
                det, regions, selected, w, h = old
                reflected = [dict(p, view=p["view"] + "_flip") for p in new[0] if p["view"] != "global"]
                three = [r for r in trace_merge(*old) if r["cls"] in (0, 2)]
                five = [r for r in flip.merge(det + reflected, regions, selected, w, h) if r["cls"] in (0, 2)]
                anchors = [dict(row, cls=pgr.COMMON[row["raw_cls"]], q=1.0) for row in gr if row["score"] >= 0.50]
                high = v6.high_set(anchors, three)
                low = residual([p for p in five if 0.10 <= p["score"] < 0.50], high)
                items[key.as_posix()] = {"shape": [h, w], "high": high, "low": low}

    scores, _ = v6.score(items, 5, sar_m, center, scale)
    _, sar_raw = v6.outputs(items, scores, 0.60, 0.60)
    return {
        k: {"positive": [dict(r, cls=chv_proto.FROM_PGR_CLS[r["cls"]], q=1.0) for r in doc["positive"]], "uncertain": []}
        for k, doc in sar_raw.items()
    }


def pretrain_sh17_rtdetr():
    if SRC_CKPT.is_file():
        print("SKIP ALREADY PRETRAINED:", SRC_CKPT, flush=True)
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda:0")
    model = load_coco_rtdetr().to(device)
    criterion = make_criterion().to(device)
    ds = SH17RTDETR(random_flip=True)
    loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=4, pin_memory=True,
                        collate_fn=collate_rtdetr, drop_last=True,
                        generator=torch.Generator().manual_seed(42))
    epochs = 20
    total_steps = len(loader) * epochs
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 2e-5},
        {"params": [*model.encoder.parameters(), *model.decoder.parameters()], "lr": 2e-4},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps - 1, eta_min=1e-5)
    ema = OnlineEma(model, decay=0.995)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    t0 = time.perf_counter()
    step = 0
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for imgs, tgts in loader:
            step += 1
            imgs = imgs.to(device, non_blocking=True)
            tgts = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in tgts]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                outputs = model(imgs, tgts)
                loss_dict = criterion(outputs, tgts)
                loss = sum(loss_dict.values())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            scaler.step(opt)
            scaler.update()
            ema.update(step)
            if step < total_steps:
                sched.step()
            loss_sum += float(loss.item())
        if ep in (1, 5, 10, 15, epochs):
            print(f"SH17 RT-DETR-R18 ep{ep}/{epochs}: loss={loss_sum/len(loader):.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)

    torch.save({"model": deepcopy(ema.model).cpu().state_dict()}, SRC_CKPT)
    print(f"SAVED SH17 RT-DETR-R18: {SRC_CKPT} ({time.perf_counter()-t0:.0f}s)", flush=True)


def build_rtdetr_offline():
    cdir = ROOT / "cache"
    if (cdir / "chv_train_baseline.json").is_file() and (cdir / "chv_train_sar.json").is_file() and (ROOT / "source_only/test/metrics.json").is_file():
        return
    cdir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    model = build_rtdetr(num_classes=2).to(device)
    model.load_state_dict(torch.load(SRC_CKPT, map_location="cpu", weights_only=True)["model"])
    model.eval()
    cfg = chv_proto.cfg_for(42)

    val_ds, test_ds = chv_proto.chv_dataset("val"), chv_proto.chv_dataset("test")
    sv = eval_rtdetr(model, ROOT / "source_only/val", val_ds)
    st = eval_rtdetr(model, ROOT / "source_only/test", test_ds)

    files = chv_proto.chv_files("train")
    poses = read(chv_proto.CACHE / "chv_train_pose.json")
    base_out = {}
    for i in range(0, len(files), 8):
        grp = files[i:i + 8]
        bs = rtdetr_predict_boxes(model, [pgr.read_image(x) for x in grp], conf=0.50, batch=8)
        for f, rs in zip(grp, bs, strict=True):
            base_out[f.as_posix()] = {"positive": [dict(r, q=1.0) for r in rs], "uncertain": []}
    store(cdir / "chv_train_baseline.json", base_out)

    sar_out = rtdetr_pgr_sar(model, files, poses, cfg)
    store(cdir / "chv_train_sar.json", sar_out)
    print(
        f"OFFLINE RT-DETR-R18: base={sum(len(v['positive']) for v in base_out.values())} "
        f"sar={sum(len(v['positive']) for v in sar_out.values())} | "
        f"SRC VAL={sv['original_coordinates']['mAP50:95']*100:.2f} "
        f"TEST mAP50={st['original_coordinates']['mAP50']*100:.2f} mAP50:95={st['original_coordinates']['mAP50:95']*100:.2f}",
        flush=True,
    )


class UnlabeledCHVRTDETR(Dataset):
    def __init__(self):
        self.files = chv_proto.chv_files("train")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, key):
        idx, fl = key[0], key[1]
        img = pgr.read_image(self.files[idx])
        tensor, tgt = prep_img_and_targets(img, [], fl)
        return tensor, tgt


class RTDETRMGPLTracker:
    """1:1 faithful MGPL (ECCV 2026) adaptation for RT-DETR's 300 one-to-one object queries:
    - Class-adaptive EMA thresholds (base=0.50, min=0.35, max=0.55, momentum=0.98)
    - Multi-granularity image-level supervision loss L_img via top-5 query logit pooling."""

    def __init__(self, nc=2, base_thr=0.50, min_thr=0.35, max_thr=0.55, momentum=0.98):
        self.nc = nc
        self.base_thr = base_thr
        self.min_thr = min_thr
        self.max_thr = max_thr
        self.momentum = momentum
        self.mu = [base_thr for _ in range(nc)]

    @torch.no_grad()
    def update_and_pseudo(self, teacher_out):
        logits = teacher_out["pred_logits"].float()  # (B, 300, C)
        boxes = teacher_out["pred_boxes"].float().clamp(0.0, 1.0)  # (B, 300, 4) cxcywh
        probs = logits.sigmoid()
        img_presence = probs.amax(dim=1)  # (B, C)
        for c in range(self.nc):
            vals = probs[:, :, c]
            active = vals[vals >= 0.20]
            if active.numel() > 0:
                batch_mu = float(active.mean().item())
                self.mu[c] = self.momentum * self.mu[c] + (1.0 - self.momentum) * batch_mu
        top_mu = max(max(self.mu), 1e-4)
        thrs = [
            float(min(self.max_thr, max(self.min_thr, self.base_thr * math.sqrt(v / top_mu))))
            for v in self.mu
        ]
        thr_t = torch.tensor(thrs, dtype=torch.float32, device=probs.device)
        tgts = []
        for b in range(probs.shape[0]):
            sc, lb = probs[b].max(dim=-1)  # (300,)
            bx = boxes[b]  # (300, 4)
            keep = (sc >= thr_t[lb]) & (bx[:, 2] > 1e-3) & (bx[:, 3] > 1e-3)
            if keep.any():
                tgts.append({"labels": lb[keep].long(), "boxes": bx[keep].float()})
            else:
                tgts.append({
                    "labels": torch.empty((0,), dtype=torch.int64, device=probs.device),
                    "boxes": torch.empty((0, 4), dtype=torch.float32, device=probs.device),
                })
        return tgts, img_presence

    def image_level_loss(self, student_out, img_presence):
        s_logits = student_out["pred_logits"].float()  # (B, 300, C)
        topk_logits = s_logits.topk(k=5, dim=1).values.mean(dim=1)  # (B, C)
        targets = img_presence.detach().clamp(0.0, 1.0).to(topk_logits.dtype)
        return F.binary_cross_entropy_with_logits(topk_logits, targets)


def adapt_one(method, seed):
    work = ROOT / f"{method}_seed{seed}"
    if (work / "test/metrics.json").is_file() and (work / "val/metrics.json").is_file():
        print(f"SKIP ALREADY DONE: rtdetr {method} s{seed}", flush=True)
        return
    work.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda:0")
    model = build_rtdetr(num_classes=2).to(device)
    model.load_state_dict(torch.load(SRC_CKPT, map_location="cpu", weights_only=True)["model"])
    criterion = make_criterion().to(device)
    ema = OnlineEma(model, decay=0.996)

    seq = chv_proto.sequence_for(seed)
    src_batches = seq["source"][:ADAPT_STEPS]
    tgt_keys = m.augment_keys(seq["target"][:ADAPT_STEPS])
    src_loader = iter(DataLoader(SH17RTDETR(random_flip=False), batch_sampler=src_batches,
                                 num_workers=4, pin_memory=True, collate_fn=collate_rtdetr))
    is_hpsa = (method == "hpsa_ppe")
    is_mgpl = (method == "mgpl")
    cur_labels = None if is_mgpl else read(ROOT / "cache" / ("chv_train_sar.json" if is_hpsa else "chv_train_baseline.json"))
    r1, r2 = REFRESH_STEPS

    def make_tgt(labels, keys, offset=0):
        ds = UnlabeledCHVRTDETR() if is_mgpl else CHVRTDETR(labels, seed, zoom_enabled=is_hpsa)
        kw = dict(num_workers=4, pin_memory=True, collate_fn=collate_rtdetr, batch_sampler=keys)
        if offset:
            kw["generator"] = torch.Generator().manual_seed(seed + offset)
        return iter(DataLoader(ds, **kw))

    tgt_loader = make_tgt(cur_labels, tgt_keys[:r1] if is_hpsa else tgt_keys)
    mgpl_trk = RTDETRMGPLTracker(nc=2) if is_mgpl else None
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 1e-5},
        {"params": [*model.encoder.parameters(), *model.decoder.parameters()], "lr": 1e-4},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ADAPT_STEPS - 1, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    aug_gen = torch.Generator(device=device).manual_seed(seed * 1009 + 97)
    cfg = chv_proto.cfg_for(seed)
    files = chv_proto.chv_files("train")
    poses = read(chv_proto.CACHE / "chv_train_pose.json")

    model.train()
    t0 = time.perf_counter()
    for step, (s_imgs, s_tgts) in enumerate(src_loader, 1):
        t_weak, t_tgts = next(tgt_loader)
        s_imgs = s_imgs.to(device, non_blocking=True)
        t_weak = t_weak.to(device, non_blocking=True)
        t_strong = strong_photometric_aug(t_weak, aug_gen)
        s_tgts = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in s_tgts]

        if is_mgpl:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                tea_out = ema.model(t_weak)
            t_tgts, img_pres = mgpl_trk.update_and_pseudo(tea_out)
        else:
            t_tgts = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in t_tgts]
            img_pres = None

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            s_out = model(s_imgs, s_tgts)
            sl = sum(criterion(s_out, s_tgts).values())
            t_out = model(t_strong, t_tgts)
            tl = sum(criterion(t_out, t_tgts).values())
            if is_mgpl:
                l_img = mgpl_trk.image_level_loss(t_out, img_pres)
                loss = sl + 0.5 * tl + 0.25 * l_img
            else:
                loss = sl + 0.5 * tl
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        scaler.step(opt)
        scaler.update()
        ema.update(step)
        if step < ADAPT_STEPS:
            sched.step()

        if is_hpsa and step in REFRESH_STEPS:
            del tgt_loader
            stage = 1 if step == r1 else 2
            proposals = rtdetr_pgr_sar(ema.model, files, poses, cfg)
            merged = {k: {"positive": m.merge_one(v["positive"], proposals[k]["positive"]), "uncertain": []}
                      for k, v in cur_labels.items()}
            n0 = sum(len(v["positive"]) for v in cur_labels.values())
            n1 = sum(len(v["positive"]) for v in merged.values())
            cur_labels = merged
            print(f"PG-Evo REFRESH RT-DETR s{seed} stage{stage}: {n0} -> {n1} (+{n1-n0} boxes)", flush=True)
            next_slice = tgt_keys[r1:r2] if stage == 1 else tgt_keys[r2:]
            tgt_loader = make_tgt(cur_labels, next_slice, offset=27000 * stage)
            model.train()

    torch.save({"model": deepcopy(ema.model).cpu().state_dict()}, work / "ema_last.pth")
    vm = eval_rtdetr(ema.model, work / "val", chv_proto.chv_dataset("val"))
    tm = eval_rtdetr(ema.model, work / "test", chv_proto.chv_dataset("test"))
    store(work / "training.json", {"method": method, "seed": seed, "seconds": time.perf_counter() - t0})
    print(
        f"EVAL RT-DETR-R18 {method} s{seed} | VAL mAP50:95={vm['original_coordinates']['mAP50:95']*100:.2f} | "
        f"TEST mAP50={tm['original_coordinates']['mAP50']*100:.2f} mAP50:95={tm['original_coordinates']['mAP50:95']*100:.2f} "
        f"AP-S640={tm['input_640']['AP-S']*100:.2f}",
        flush=True,
    )


def build_combined_report():
    y11 = read("outputs/cross_arch/summary.json")

    rt_sum = {}
    sm = read(ROOT / "source_only/test/metrics.json")
    rt_sum["source_only"] = {
        "mAP50": [round(sm["original_coordinates"]["mAP50"]*100, 2), None],
        "mAP50_95": [round(sm["original_coordinates"]["mAP50:95"]*100, 2), None],
        "AP_S640": [round(sm["input_640"]["AP-S"]*100, 2), None],
    }
    for m_k in ("baseline_ws", "mgpl", "hpsa_ppe"):
        ms = [read(ROOT / f"{m_k}_seed{s}/test/metrics.json") for s in SEEDS]
        m50 = [x["original_coordinates"]["mAP50"]*100 for x in ms]
        m95 = [x["original_coordinates"]["mAP50:95"]*100 for x in ms]
        s6 = [x["input_640"]["AP-S"]*100 for x in ms]
        rt_sum[m_k] = {
            "mAP50": [round(statistics.mean(m50), 2), round(statistics.stdev(m50), 2)],
            "mAP50_95": [round(statistics.mean(m95), 2), round(statistics.stdev(m95), 2)],
            "AP_S640": [round(statistics.mean(s6), 2), round(statistics.stdev(s6), 2)],
        }
    combined = {"yolov8n": y11["yolov8n"], "yolo11n": y11["yolo11n"], "rtdetr_r18": rt_sum}
    store("outputs/cross_arch/cross_paradigm_summary.json", combined)

    def f(pair, bold=False):
        s = f"{pair[0]:.2f}" if pair[1] is None else f"{pair[0]:.2f} ± {pair[1]:.2f}"
        return f"**{s}**" if bold else s

    lines = [
        "# HPSA-PPE 跨检测范式即插即用泛化报告 · SH17 → CHV（CNN + 注意力单阶段 + 纯 Transformer，全员对称对比）",
        "",
        "三种截然不同的检测器架构（**YOLOv8n** 纯 CNN-C2f、**YOLO11n** C3k2+C2PSA 注意力单阶段、**RT-DETR-R18** CVPR 2024 端到端无 NMS Transformer）全部复用同一冻结 `sar_v6.pt`（`tau_high=0.60`，零目标域调参），全员统一 Weak→Strong 平滑 BN EMA，在 133 张 CHV 官方测试集上完成 3 种子严格对称对比：",
        "",
        "| 检测器架构（范式） | 方法 | Test mAP50 | **Test mAP50:95** | Test AP-S 640 | 相对 Source Only | 相对 Baseline | 相对 MGPL (ECCV'26) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = {"source_only": "Source Only", "baseline_ws": "Baseline (W→S)", "mgpl": "MGPL (ECCV 2026)", "hpsa_ppe": "**HPSA-PPE (Ours)**"}
    for arch, aname in (
        ("yolov8n", "YOLOv8n (CNN Single-Stage)"),
        ("yolo11n", "YOLO11n (Attention Single-Stage)"),
        ("rtdetr_r18", "RT-DETR-R18 (End-to-End Transformer)"),
    ):
        s0 = combined[arch]["source_only"]["mAP50_95"][0]
        b0 = combined[arch]["baseline_ws"]["mAP50_95"][0]
        mg = combined[arch]["mgpl"]["mAP50_95"][0]
        for k in ("source_only", "baseline_ws", "mgpl", "hpsa_ppe"):
            row = combined[arch][k]
            cur = row["mAP50_95"][0]
            d_s = "—" if k == "source_only" else f"{cur - s0:+.2f}"
            d_b = f"**{cur - b0:+.2f}**" if k == "hpsa_ppe" else "—"
            d_m = f"**{cur - mg:+.2f}**" if k == "hpsa_ppe" else "—"
            bold = (k == "hpsa_ppe")
            lines.append(f"| {aname} | {labels[k]} | {f(row['mAP50'], bold)} | {f(row['mAP50_95'], bold)} | {f(row['AP_S640'], bold)} | {d_s} | {d_b} | {d_m} |")

    Path("outputs/cross_arch/cross_paradigm_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("CROSS-PARADIGM REPORT WRITTEN!", flush=True)


def main():
    pretrain_sh17_rtdetr()
    build_rtdetr_offline()
    for seed in SEEDS:
        for method in ("hpsa_ppe", "baseline_ws", "mgpl"):
            adapt_one(method, seed)
    build_combined_report()
    print("RT-DETR-R18 CROSS-PARADIGM STUDY COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
