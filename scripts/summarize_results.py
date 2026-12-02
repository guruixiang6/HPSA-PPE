"""Regenerate the main paper tables from the supplied aggregate experiment records."""
import argparse
import json
from pathlib import Path

RECORDS = Path("audits")
METHODS = {
    "source_only": "Source Only",
    "baseline_ws": "Baseline",
    "sahi_ws": "SAHI",
    "ddt": "DDT",
    "diffalign": "DiffAlign",
    "mgpl": "MGPL",
    "hpsa_ppe": "HPSA-PPE",
    "oracle": "Oracle",
}


def read(rel):
    return json.loads((RECORDS / rel).read_text(encoding="utf-8"))


def display(stat):
    mean = f"{100 * stat['mean']:.2f}"
    std = stat["std"]
    return mean if std is None else f"{mean} ± {100 * std:.2f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    standard = read("figure_inputs/main_results.json")
    hybrid = read("figure_inputs/hybrid_results.json")
    suites = (
        ("SH17 → CPPE", standard["cppe"]["test"]["summary"]),
        ("SH17 → CHV", standard["chv"]["test"]["summary"]),
        ("CPPE → CHV", hybrid["test_summary"]),
    )
    rows = [
        "| Method | SH17 → CPPE | SH17 → CHV | CPPE → CHV |",
        "|---|---:|---:|---:|",
    ]
    for key, label in METHODS.items():
        values = [display(stats[key][1]) for _, stats in suites]
        rows.append("| " + " | ".join([label, *values]) + " |")
    rows.extend(("", "mAP50:95 (%/pp), mean ± sample standard deviation.", "",
                 "| Benchmark | Comparator | Difference (pp) | 95% CI | Holm p |",
                 "|---|---|---:|---|---:|"))
    for task, stats in read("bootstrap_results.json")["benchmarks"].items():
        for method, row in stats["comparisons"].items():
            ci = f"[{row['ci95_low']:+.2f}, {row['ci95_high']:+.2f}]"
            rows.append(f"| {task} | {METHODS[method]} | {row['obs_diff']:+.2f} | {ci} | {row['p_holm']:.3f} |")
    rows.extend(("", "| Runtime | ms/image | FPS |", "|---|---:|---:|"))
    speed = read("forward_speed.json")["inference_deployment"]
    for key, label in (("fp32_bs1", "GPU FP32, batch 1"), ("fp16_bs16", "GPU FP16, batch 16"),
                       ("cpu_4thread_bs1", "CPU FP32, four threads")):
        rows.append(f"| {label} | {speed[key]['ms_per_img']:.2f} | {speed[key]['fps']:.1f} |")
    markdown = "\n".join(rows) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(markdown, encoding="utf-8")
    else:
        print(markdown, end="")


if __name__ == "__main__":
    main()
