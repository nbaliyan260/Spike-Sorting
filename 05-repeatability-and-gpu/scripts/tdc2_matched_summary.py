"""Compare the two 30-run TDC 2 cohorts on full C14."""
import json
import statistics
import sys
from itertools import combinations
from pathlib import Path


def read_condition(path, expected_detector):
    data = json.loads(Path(path).read_text())
    if data["detector"] != expected_detector:
        raise ValueError(f"Unexpected detector in {path}")
    rows = data["runs"]
    ids = list(range(1, 31))
    if [r["run"] for r in rows] != ids or data["n_runs"] != 30:
        raise ValueError(f"Incomplete run list in {path}")
    pairs = data["pairs"]
    if sorted((r["run_a"], r["run_b"]) for r in pairs) != list(combinations(ids, 2)):
        raise ValueError(f"Incomplete pair list in {path}")
    for r in rows:
        tp, fp, fn = (r[k] for k in ("matched", "extra", "missed"))
        if tp + fn != 5428 or abs(100 * tp / (tp + fp + fn) - r["accuracy_percent"]) > 1e-9:
            raise ValueError(f"Accuracy mismatch in run {r['run']} of {path}")
    return data


def compare(cpu_path, gpu_path):
    cpu = read_condition(cpu_path, "locally_exclusive on CPU")
    gpu = read_condition(gpu_path, "locally_exclusive_torch on cuda:0")
    for k in ("node", "input_sha256", "cpu_workers", "seed", "sample_tolerance", "accuracy_tolerance_samples"):
        if cpu[k] != gpu[k]:
            raise ValueError(f"Unmatched {k}")
    out = {"recording": "full C14", "node": cpu["node"], "seed": cpu["seed"], "hardware_gpu": gpu["hardware"]}
    for name, condition in (("cpu", cpu), ("gpu_detection", gpu)):
        rows = condition["runs"]
        accuracies = [r["accuracy_percent"] for r in rows]
        out[name] = dict(n=30, mean_accuracy_percent=statistics.mean(accuracies),
                         accuracy_sd_pp=statistics.stdev(accuracies), min_accuracy_percent=min(accuracies),
                         max_accuracy_percent=max(accuracies), mean_seconds=statistics.mean(r["runtime_seconds"] for r in rows),
                         mean_repeatability=statistics.mean(r["repeatability"] for r in condition["pairs"]),
                         exact_pairs=sum(p["exact"] for p in condition["pairs"]), pairs=435)
    left, right = out["cpu"], out["gpu_detection"]
    out["gpu_minus_cpu"] = dict(accuracy_pp=right["mean_accuracy_percent"]-left["mean_accuracy_percent"],
                                repeatability=right["mean_repeatability"]-left["mean_repeatability"],
                                seconds=right["mean_seconds"]-left["mean_seconds"])
    out["interpretation"] = ("Independent repeated runs on the same recording. The GPU condition changes peak detector "
                             "implementation, device and detector worker count. Other sorter stages use the CPU. "
                             "The 435 within-condition pair scores reuse the same 30 runs.")
    return out


if __name__ == "__main__":
    print(json.dumps(compare(*sys.argv[1:]), indent=2))
