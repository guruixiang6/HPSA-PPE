"""Measure raw 640 x 640 YOLO forward latency on GPU and a four-thread CPU."""
import argparse
import json
from pathlib import Path
from time import perf_counter


def measure(model, device, batch, use_fp16, warmup, repeats):
    import torch

    model = model.to(device=device, dtype=torch.float32).eval()
    images = torch.randn(batch, 3, 640, 640, device=device)
    synchronize = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
        for _ in range(warmup):
            model(images)
        synchronize()
        start = perf_counter()
        for _ in range(repeats):
            model(images)
        synchronize()
    seconds = perf_counter() - start
    ms = 1000 * seconds / (repeats * batch)
    return {"batch": batch, "ms_per_image": ms, "images_per_second": 1000 / ms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("outputs/efficiency/speed.json"))
    args = parser.parse_args()
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    if not args.checkpoint.is_file():
        parser.error(f"Supply a local detector checkpoint: {args.checkpoint}")
    if not args.cpu_only and not torch.cuda.is_available():
        parser.error("GPU measurements need CUDA. Use --cpu-only for the CPU measurement.")
    model = YOLO(str(args.checkpoint)).model
    report = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "gflops_640": get_flops(model, imgsz=640),
        "checkpoint_bytes": args.checkpoint.stat().st_size,
        "image_size": [640, 640],
    }
    if not args.cpu_only:
        gpu = torch.device("cuda:0")
        report["gpu"] = torch.cuda.get_device_name(gpu)
        report["gpu_single_stream_fp32"] = measure(model, gpu, 1, False, 30, 200)
        report["gpu_batched_fp16"] = measure(model, gpu, 16, True, 30, 100)
    torch.set_num_threads(4)
    report["cpu_threads"] = torch.get_num_threads()
    report["cpu_single_stream_fp32"] = measure(model, torch.device("cpu"), 1, False, 5, 30)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
