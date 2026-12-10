"""Verify the 30 saved spike arrays, score the known neuron, and plot run variation."""
import argparse
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, stdev
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from evaluate_spike_sorting import repeatability
from verify_c14_benchmark import independent_best_cluster

ROOT = SCRIPTS.parent


def summarize(folder, cpu_reference=None):
    spec = json.loads((ROOT / "benchmarks/c14/dataset.json").read_text())
    gt_path = ROOT / "Data Sets/c14" / Path(spec["ground_truth_file"]).name
    assert hashlib.sha256(gt_path.read_bytes()).hexdigest() == spec["metadata_sha256"][gt_path.name]
    gt = np.sort(np.load(gt_path).ravel().astype(np.int64))
    base = ROOT / "results/c14_full_spikesift_296783/run-1"
    times = np.load(base / "spike_times.npy")
    normalized = np.load(base / "spike_clusters.npy")
    mapping = json.loads((base / "unit_id_mapping.json").read_text())
    labels = np.asarray([int(mapping[str(i)]) for i in normalized], dtype=np.int64)
    order = np.lexsort((labels, times))
    base_times, base_labels = times[order], labels[order]
    rows, outputs, nodes, pids, jobs = [], [], set(), set(), set()
    signatures = set()
    affinity = set()
    filter_counts = []
    filter_values = []
    for i in range(1, 31):
        stem = f"run_{i:02d}"
        info = json.loads((folder / (stem + ".json")).read_text())
        assert info["run"] == i and info["seed"] == 42
        affinity.add(tuple(info["allowed_cpus"]))
        if cpu_reference:
            assert info["gpu_filter_calls"] > 0 and info["gpu_filtered_values"] > 0
            filter_counts.append(info["gpu_filter_calls"])
            filter_values.append(info["gpu_filtered_values"])
        else:
            assert "gpu_filter_calls" not in info
        signatures.add(json.dumps([info["versions"], info["parameters"]], sort_keys=True))
        nodes.add(info["node"])
        pids.add(info["pid"])
        jobs.add(info["job"])
        with np.load(folder / (stem + ".npz")) as arrays:
            t, c = arrays["times"], arrays["labels"]
        assert len(t) == len(c) and len(t) > 0
        assert np.all(t >= 0) and np.all(t < spec["full_samples_per_channel"])
        assert np.all(t[1:] >= t[:-1]) and sorted(np.unique(c)) == info["unit_ids"]
        best = independent_best_cluster(gt, t, c, 30)
        digest = hashlib.sha256(t.tobytes() + c.tobytes()).hexdigest()
        units = {int(u): t[c == u] for u in np.unique(c)}
        outputs.append((t, c, units, digest))
        rows.append(dict(run=i, spike_count=len(t), groups=len(units), best_unit=best["matched_unit"],
                         matched=best["tp"], extra=best["fp"], missed=best["fn"],
                         accuracy_percent=100 * best["accuracy"], output_sha256=digest,
                         exact_baseline=bool(np.array_equal(t, base_times) and np.array_equal(c, base_labels))))
    assert len(nodes) == len(jobs) == len(signatures) == 1 and len(pids) == 30
    with (folder / "accuracy_by_run.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    exact_pairs = 0
    scores = []
    cache = {}
    for a, b in combinations(outputs, 2):
        exact_pairs += int(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))
        key = tuple(sorted((a[3], b[3])))
        if key not in cache:
            cache[key] = repeatability(a[2], b[2])["reproducibility_score"]
        scores.append(cache[key])
    accuracy = [r["accuracy_percent"] for r in rows]
    avg, sd = mean(accuracy), stdev(accuracy)
    summary = dict(algorithm="Original SpikeSift 0.1.1", recording="full C14", job=next(iter(jobs)),
                   node=next(iter(nodes)), cpu_runs=len(rows), python_numpy_seed=42, cpu_threads_per_run=1,
                   parallel_workers=len(affinity), reference_spikes=len(gt), tolerance_samples=30,
                   accuracy_percent_mean=avg, accuracy_sd_percentage_points=sd,
                   accuracy_percent_range=[min(accuracy),max(accuracy)],
                   exact_matches_to_previous_baseline=sum(r["exact_baseline"] for r in rows),
                   distinct_outputs=len(set(r["output_sha256"] for r in rows)),
                   all_pairs=len(scores), exact_pairs=exact_pairs,
                   weighted_repeatability_range=[min(scores), max(scores)],
                   error_bar="One sample standard deviation across 30 runs on the same recording.")
    if cpu_reference:
        summary["algorithm"] = "SpikeSift 0.1.1 with GPU bandpass filter"
        summary["gpu_filter_runs"] = summary.pop("cpu_runs")
        summary["gpu_filter_calls_range"] = [min(filter_counts), max(filter_counts)]
        summary["gpu_filtered_values_per_run_range"] = [min(filter_values), max(filter_values)]
        cross_exact = 0
        cross_count = 0
        for i in range(1, 31):
            stem = f"run_{i:02d}"
            cpu_info = json.loads((cpu_reference / (stem + ".json")).read_text())
            assert cpu_info["node"] in nodes and cpu_info["seed"] == 42
            assert json.dumps([cpu_info["versions"], cpu_info["parameters"]], sort_keys=True) in signatures
            with np.load(cpu_reference / (stem + ".npz")) as ref:
                ref_times, ref_labels = ref["times"], ref["labels"]
            for t, c, _, _ in outputs:
                cross_count += 1
                cross_exact += int(np.array_equal(t, ref_times) and np.array_equal(c, ref_labels))
        summary["cpu_reference_job"] = json.loads((cpu_reference / "summary.json").read_text())["job"]
        summary["cpu_gpu_comparisons"] = cross_count
        summary["exact_cpu_gpu_comparisons"] = cross_exact
    (folder / "summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    fig, ax = plt.subplots(figsize=(9,4.3),layout="constrained")
    ax.scatter(range(1,31), accuracy, color="#186c70", s=27, zorder=3)
    ax.axvline(31.4, color="#cbd6d4", linewidth=1)
    ax.errorbar(33, avg, yerr=sd, fmt="D", ms=6, capsize=6,color="#9c3b5b",zorder=4)
    ax.annotate(f"{avg:.3f}%\nSD {sd:.3f} pp", (33, avg), xytext=(-1,13),
                textcoords="offset points", ha="center",size=9,color="#76273f")
    ax.set_title("SpikeSift accuracy on the known C14 neuron",loc="left",size=17,pad=14)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Independent GPU-filter run" if cpu_reference else "Independent CPU run")
    ax.set_xlim(0,35)
    ax.set_ylim(0, max(5, max(accuracy)*1.25, avg+sd+0.5))
    ax.set_xticks([1,5,10,15,20,25,30,33], ["1","5","10","15","20","25","30","Mean"])
    ax.grid(axis="y",color="#dce4e3",linewidth=.8)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(folder/"accuracy_with_error_bar.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--cpu-reference", type=Path)
    args = parser.parse_args()
    summarize(args.folder, args.cpu_reference)
