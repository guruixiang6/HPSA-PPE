# HPSA-PPE

**Human part-guided and scale-aware pseudo-label adaptation for cross-domain small personal protective equipment detection on construction sites**

Ruixiang Gu, Xianjin Fang\*, Yunyun Sun, and Jinmeng Ma (马金萌)

Anhui University of Science and Technology, Huainan 232001, China

\* Corresponding author. Manuscript under review at *Automation in Construction* (2026).

HPSA-PPE adapts personal protective equipment (PPE) detectors to unlabeled construction sites. **PGR** uses head, hand and torso landmarks to propose two-scale crops and applies truncation-aware fusion. **Residual-SAR** fits and freezes a 22-feature, five-view residual refiner on source images and uses it to add candidates to the high-confidence set. **PG-ST** combines part-aware zoom, photometric augmentation, Smooth-BN EMA and two progressive pseudo-label refreshes. Deployment exports a single detector with its original topology and no additional inference FLOPs from the adaptation modules.

![HPSA-PPE architecture showing the PGR, Residual-SAR and PG-ST training paths and the single-detector export](assets/architecture.png)

## Reported results

The main results are mean ± sample standard deviation over seeds 42, 43 and 44. Gains are in percentage points (pp) over the full-image weak-to-strong Baseline.

| Transfer task | YOLOv8n mAP50:95 | Gain vs. Baseline |
|---|---:|---:|
| SH17 → CPPE | **54.10 ± 0.02%** | +4.56 pp |
| SH17 → CHV | **43.73 ± 0.32%** | +6.10 pp |
| CPPE → CHV (hybrid-to-real) | **42.38 ± 0.44%** | +1.46 pp |

On SH17 → CHV, HPSA-PPE closed 76.88% of the mAP50:95 gap between Source Only and Oracle. On CPPE → CHV, it was the only evaluated adaptation method that improved over Source Only. The `baselines/` package implements the core SAHI, DDT, DiffAlign and MGPL mechanisms within the shared experimental protocol.

| Detector on SH17 → CHV | mAP50:95 |
|---|---:|
| YOLOv8n | 43.73% |
| YOLO11n | 42.68% |
| RT-DETR-R18 | 47.22% |

| Single exported YOLOv8n at 640 × 640 | Latency per image | Throughput |
|---|---:|---:|
| RTX 4080 SUPER, FP32, batch 1 | 5.18 ms | 192.9 FPS |
| RTX 4080 SUPER, FP16, batch 16 | 0.39 ms | 2,550.9 FPS |
| CPU, FP32, batch 1, four threads | 56.02 ms | 17.9 FPS |

These are model-forward measurements for the 3.014M-parameter, 8.21-GFLOP YOLOv8n graph. The archived timing run used the SH17-initialized checkpoint for this graph. The batch-16 latency is amortized per image.

## Environment

The experiments used Python 3.12, PyTorch 2.8.0 with CUDA 12.8 and Ultralytics 8.4.174. Run the commands from the repository root in a virtual environment.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Place locally obtained upstream initialization files in `weights/`. The SH17 experiments use the dataset authors' 17-class YOLOv8n checkpoint at `weights/sh17_yolo8n.pt` and the Ultralytics pose checkpoint at `weights/yolov8n-pose.pt`. The hybrid source training uses `weights/yolov8n.pt`. YOLO11n source pretraining uses `weights/yolo11n.pt`. Exact published scores depend on the checkpoint and data bytes.

For the RT-DETR-R18 experiment, use the official [RT-DETR repository](https://github.com/lyuwenyu/RT-DETR) at revision `df2a96c8c3a098567a1149bf0248da6efe6d495d` in `third_party/RT-DETR`. Use the environment above. The adapter loads the pinned upstream model and loss modules with this repository's dataset loader. Put the official R18 COCO initialization at `weights/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth`. The R18 runner uses that upstream implementation rather than the Ultralytics RT-DETR variants.

## Datasets and fixed splits

| Dataset | Acquisition and terms | Paper split |
|---|---|---|
| SH17 | [Authors' repository and downloads](https://github.com/ahmadmughees/SH17dataset), CC BY-NC-SA 4.0 | 6,479 source-training images, plus 280 fitting and 120 disjoint calibration images from the official holdout |
| Ultralytics Construction-PPE (CPPE) | [November 2026 dataset](https://docs.ultralytics.com/datasets/detect/construction-ppe/), CC BY 4.0. Use the `november-2026-1000` archive. | 700 adaptation / 100 validation from official train, plus 200 official validation images held out as test |
| Color Helmet and Vest (CHV) | [Authors' repository and downloads](https://github.com/ZijianWang-ZW/PPE_detection). The release describes free use and requests citation. Consult the original terms for redistribution. | 1,064 adaptation / 133 validation / 133 test, shared across both CHV transfers |

```text
datasets/
├── archives/
│   ├── sh17.zip
│   └── construction-ppe.zip
├── sh17/
│   ├── images/train/ and labels/train/
│   └── sar/images/ and sar/labels/
├── cppe/
│   ├── images/train/ and audit_only_labels/train/
│   └── images/val/ and labels/val/
└── chv/
    ├── images/{train,val,test}/
    └── labels/{train,val,test}/
```

Use the original CHV images and native class IDs. The loader merges the four helmet colors into Helmet, maps Vest to the second shared class, and excludes Person from the evaluation label space. The SH17 adaptation uses Helmet, Gloves and Vest for CPPE, and Helmet and Vest for CHV. CPPE adaptation labels remain in the audit-only folder and are used for validation, the supervised Oracle, and the CPPE-as-source protocol.

```bash
python -m scripts.prepare_data sh17 ./datasets/archives/sh17.zip
python -m scripts.prepare_data cppe ./datasets/archives/construction-ppe.zip
python -m scripts.verify_splits --manifests-only
python -m scripts.verify_splits --datasets ./datasets --dct
```

Each manifest contains only filenames. [Audit records](audits/) include SHA-256 checks for the frozen manifests, SH17 calibration-pool, CHV and CPPE test image digests, and the recorded CPPE 63-bit DCT check for its adaptation and validation partitions. The local validator checks the supplied bytes and reports the scope of each check.

## Reproduce the experiments

1. Fit and freeze the residual gate on SH17. Keep the source and pose initializations fixed.

   ```bash
   python -m scripts.calibrate_residual_sar
   ```

2. Prepare initial pseudo-labels and run the main experiments. Pass `--seed 43` and `--seed 44` for the remaining runs. The hybrid preparation additionally trains the CPPE source detector and fits its independent gate.

   ```bash
   python -m hpsa_ppe.train prepare --bench cppe
   python -m hpsa_ppe.train prepare --bench chv
   python -m hpsa_ppe.train prepare --bench cppe-to-chv

   python -m hpsa_ppe.train train --bench cppe --method hpsa_ppe --seed 42
   python -m hpsa_ppe.train train --bench chv --method hpsa_ppe --seed 42
   python -m hpsa_ppe.train train --bench cppe-to-chv --method hpsa_ppe --seed 42
   ```

   Use `--method baseline_ws`, `sahi_ws`, `ddt`, `diffalign` or `mgpl` to generate the paired baseline predictions with the same seed and benchmark. Use `--method oracle` for the target-supervised reference. Training evaluates the final detector on validation and test. To re-score an existing export:

   ```bash
   python -m hpsa_ppe.train evaluate --bench chv --checkpoint ./outputs/benchmarks/chv/hpsa_ppe_seed42/ema_last.pt
   ```

3. Run the alternate detector experiments on SH17 → CHV. The same commands accept `baseline_ws` or `mgpl` as the comparison method.

   ```bash
   python -m hpsa_ppe.train train --bench chv --arch yolo11n --method hpsa_ppe --seed 42
   python -m hpsa_ppe.train train --bench chv --arch rtdetr-r18 --method hpsa_ppe --seed 42
   ```

4. Recompute image-level significance from the three-seed test predictions. The script uses 1,000 paired resamples and Holm correction within each benchmark. Use the published aggregate inputs to redraw the benchmark, cross-architecture and sensitivity figures without training.

   ```bash
   python -m scripts.run_bootstrap_stats
   python -m scripts.run_sar_ablation
   python -m scripts.plot_figures
   python -m scripts.summarize_results
   python -m scripts.benchmark_speed --checkpoint ./outputs/benchmarks/chv/hpsa_ppe_seed42/ema_last.pt
   ```

   [Archived aggregate results](audits/) include the bootstrap comparisons, residual-classifier ablation and forward-speed summary. The bootstrap script recomputes from local predictions and reference labels.
Run `python -m scripts.plot_qualitative` after generating the seed-42 CHV predictions for Source Only, SAHI, MGPL and HPSA-PPE. The single-refresh prototype panel can be rebuilt from its validation pseudo-label JSON with `python -m scripts.plot_pseudo_evolution --evolution-cache PATH`.

## Checkpoints

Pre-trained model checkpoints and source-frozen Residual-SAR weights will be released via GitHub Releases upon paper acceptance.

## License and citation

The complete training integration is distributed under [GNU AGPL-3.0](LICENSE). The independent data preparation and quantitative figure scripts are additionally available under [MIT](LICENSE-MIT) where marked. The upstream RT-DETR implementation uses Apache 2.0. Upstream software, checkpoint files, datasets and the photographic examples in the architecture figure retain their respective terms.

```bibtex
@unpublished{gu2026hpsappe,
  title  = {Human part-guided and scale-aware pseudo-label adaptation for cross-domain small personal protective equipment detection on construction sites},
  author = {Gu, Ruixiang and Fang, Xianjin and Sun, Yunyun and Ma, Jinmeng},
  year   = {2026},
  note   = {Automation in Construction, Under Review},
  url    = {https://github.com/guruixiang6/HPSA-PPE}
}
```
