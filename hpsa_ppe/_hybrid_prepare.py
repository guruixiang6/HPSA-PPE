"""Stage 2: Offline CHV Gen1 pseudo-label generation (Baseline, SAHI, PGR, PGR+SAR)
using cppe_yolo8n.pt + sar_cppe.pt (tau_high=0.60, 100% zero CHV tuning)."""
import time

from ultralytics import YOLO

import hpsa_ppe._detections as pgr
from hpsa_ppe.data import paths
from hpsa_ppe import _chv as chv_proto
from hpsa_ppe._chv_prepare import measure_2cls, sahi_fuse, sahi_grid

from hpsa_ppe._hybrid_protocol import CACHE, CPPE_CHV_SOURCE_IDS, RAW_TO_2, ROOT, SAR_CKPT, SOURCE_CKPT, cfg_for, eval_cppe_2cls, read, run_pgr_sar_cppe_2cls, sha, store


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    cfg = cfg_for(42)

    # SHA-256 overlap audit: Construction-PPE train/val vs CHV train/val/test
    cppe_tr_h = {sha(p) for p in paths("target_train")}
    cppe_va_h = {sha(p) for p in paths("target_val")}
    chv_tr_h = {sha(p) for p in chv_proto.chv_files("train")}
    chv_va_h = {sha(p) for p in chv_proto.chv_files("val")}
    chv_te_h = {sha(p) for p in chv_proto.chv_files("test")}
    audit = {
        "cppe_train_vs_chv_train": len(cppe_tr_h & chv_tr_h),
        "cppe_train_vs_chv_val": len(cppe_tr_h & chv_va_h),
        "cppe_train_vs_chv_test": len(cppe_tr_h & chv_te_h),
        "cppe_val_vs_chv_test": len(cppe_va_h & chv_te_h),
    }
    print("CPPE->CHV isolation audit:", audit, flush=True)

    teacher = YOLO(str(SOURCE_CKPT))
    timings = {}
    for split in ("train", "val"):
        files = chv_proto.chv_files(split)
        poses = read(chv_proto.CACHE / f"chv_{split}_pose.json")

        # Baseline + SAHI
        base_out, sahi_out = {}, {}
        t0 = time.perf_counter()
        for i in range(0, len(files), 8):
            group = files[i:i + 8]
            imgs = [pgr.read_image(x) for x in group]
            full = pgr.predict_boxes(teacher, imgs, cfg, 640, 0.10, CPPE_CHV_SOURCE_IDS)
            crops, positions = [], []
            for idx, im in enumerate(imgs):
                h, w = im.shape[:2]
                for x, y, r, b in sahi_grid(w, h):
                    crops.append(im[y:b, x:r].copy())
                    positions.append((idx, x, y))
            local_rows = [[] for _ in group]
            for st in range(0, len(crops), 24):
                found = pgr.predict_boxes(teacher, crops[st:st + 24], cfg, 320, 0.50, CPPE_CHV_SOURCE_IDS, batch=24)
                for (idx, x, y), rs in zip(positions[st:st + 24], found, strict=True):
                    for item in rs:
                        a, b, c, d = item["box"]
                        local_rows[idx].append(dict(item, cls=RAW_TO_2[item["raw_cls"]], box=[a + x, b + y, c + x, d + y]))
            for f, whole, local in zip(group, full, local_rows, strict=True):
                anchors = [dict(x, cls=RAW_TO_2[x["raw_cls"]], q=1.0) for x in whole if x["score"] >= 0.50]
                base_out[f.as_posix()] = {"positive": anchors, "uncertain": []}
                sahi_out[f.as_posix()] = sahi_fuse(anchors, local)
        sahi_sec = time.perf_counter() - t0
        store(CACHE / f"chv_{split}_baseline.json", base_out)
        store(CACHE / f"chv_{split}_sahi.json", sahi_out)

        # PGR + source-only Residual-SAR
        t0 = time.perf_counter()
        pgr_out, sar_out = run_pgr_sar_cppe_2cls(teacher, files, poses, cfg, SAR_CKPT)
        pgr_sec = time.perf_counter() - t0
        store(CACHE / f"chv_{split}_pgr.json", pgr_out)
        store(CACHE / f"chv_{split}_sar.json", sar_out)

        timings[split] = {"sahi_sec": sahi_sec, "pgr_sar_sec": pgr_sec}
        print(
            f"CPPE->CHV offline {split}: base={sum(len(v['positive']) for v in base_out.values())} "
            f"sahi={sum(len(v['positive']) for v in sahi_out.values())} "
            f"pgr={sum(len(v['positive']) for v in pgr_out.values())} "
            f"sar={sum(len(v['positive']) for v in sar_out.values())}",
            flush=True,
        )

    val_ds = chv_proto.chv_dataset("val")
    test_ds = chv_proto.chv_dataset("test")
    sv = eval_cppe_2cls(str(SOURCE_CKPT), ROOT / "source_only/val", cfg, val_ds)
    st = eval_cppe_2cls(str(SOURCE_CKPT), ROOT / "source_only/test", cfg, test_ds)
    q = {name: measure_2cls(val_ds, read(CACHE / f"chv_val_{name}.json")) for name in ("baseline", "sahi", "pgr", "sar")}
    print(
        f"CPPE->CHV Source Only | VAL mAP50={sv['original_coordinates']['mAP50']*100:.2f} "
        f"mAP50:95={sv['original_coordinates']['mAP50:95']*100:.2f} | "
        f"TEST mAP50={st['original_coordinates']['mAP50']*100:.2f} "
        f"mAP50:95={st['original_coordinates']['mAP50:95']*100:.2f}",
        flush=True,
    )
    print(
        "CPPE->CHV Val Pseudo Quality (P/R/F1/SmallR):",
        {k: (round(v["precision"]*100, 2), round(v["recall"]*100, 2), round(v["f1"]*100, 2), round(v["small_recall"]*100, 2)) for k, v in q.items()},
        flush=True,
    )
    store(ROOT / "offline_receipt.json", {
        "source_ckpt": str(SOURCE_CKPT), "source_sha256": sha(SOURCE_CKPT),
        "sar_ckpt": str(SAR_CKPT), "sar_sha256": sha(SAR_CKPT),
        "overlap_audit": audit, "timings": timings, "val_pseudo_quality": q,
    })


if __name__ == "__main__":
    main()
