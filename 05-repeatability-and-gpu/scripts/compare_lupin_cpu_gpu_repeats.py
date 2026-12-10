"""Verify and compare the two archived 30-run Lupin studies on full C14."""

import hashlib
import json
import math
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev


def load_condition(folder, job, gpu):
    summary_path = folder / "summary.json"
    summary = json.loads(summary_path.read_text())
    trials = json.loads((folder / "verified_trials.json").read_text())
    ids = list(range(1, 31))
    assert summary["recording"] == "full C14" and summary["sorter"] == "Original SpikeInterface Lupin"
    assert summary["seed"] == 42 and summary["workers"] == 4
    assert summary["node"] == "compute-node-03" and ("CUDA" in summary["device"]) == gpu
    assert [r["run"] for r in trials] == [r["run"] for r in summary["runs"]] == ids
    settings = set()
    output_hashes = {}
    for trial, row in zip(trials, summary["runs"]):
        assert trial["job"] == str(job) and trial["node"] == summary["node"]
        score = trial["accuracy"]
        tp, fp, fn = (score[key] for key in ("tp", "fp", "fn"))
        assert (tp, fp, fn) == (row["matched"], row["extra"], row["missed"])
        assert tp + fn == 5428 and math.isclose(100 * tp / (5428 + fp), row["accuracy_percent"])
        assert math.isclose(trial["seconds"], row["runtime_seconds"]) and trial["seconds"] > 0
        if gpu:
            assert trial["cuda"]["cuda_objective_calls"] > 0 and trial["cuda"]["peak_torch_cuda_bytes"] > 0
        hashes = trial["hashes"]
        settings.add((hashes["input_mapping.json"], hashes["parameters.json"]))
        output_hashes[trial["run"]] = tuple(hashes[name] for name in (
            "spike_times.npy", "spike_clusters.npy", "unit_id_mapping.json"
        ))
    assert len(settings) == 1
    pairs = summary["pairs"]
    assert sorted((p["run_a"], p["run_b"]) for p in pairs) == list(combinations(ids, 2))
    for pair in pairs:
        assert pair["exact"] == (output_hashes[pair["run_a"]] == output_hashes[pair["run_b"]])
        score = 0.4 * pair["recovery"] + 0.4 * pair["paired_f1"] + 0.2 * pair["pooled_f1"]
        assert math.isclose(pair["repeatability"], score) and 0 <= score <= 1
    acc = [r["accuracy_percent"] for r in summary["runs"]]
    times = [r["runtime_seconds"] for r in summary["runs"]]
    metrics = dict(mean_accuracy_percent=mean(acc), sd_accuracy_pp=stdev(acc),
                   mean_runtime_seconds=mean(times), mean_repeatability=mean(p["repeatability"] for p in pairs),
                   exact_pairs=sum(p["exact"] for p in pairs))
    assert all(math.isclose(summary[k], v) for k, v in metrics.items())
    metrics.update(job=str(job), runs=len(trials), pairs=len(pairs), accuracy_range_percent=[min(acc), max(acc)],
                   runtime_range_seconds=[min(times), max(times)],
                   summary_sha256=hashlib.sha256(summary_path.read_bytes()).hexdigest())
    return metrics, settings


if __name__ == "__main__":
    reports = Path(__file__).resolve().parents[1] / "reports"
    cpu_folder = reports / "lupin_c14_cpu30_358378"
    cpu, cpu_settings = load_condition(cpu_folder, 358378, False)
    gpu, gpu_settings = load_condition(reports / "lupin_c14_gpu30_358482", 358482, True)
    assert cpu_settings == gpu_settings
    mapping_hash, parameters_hash = next(iter(cpu_settings))
    result = dict(
        recording="full C14", known_neuron_spikes=5428, accuracy_tolerance_samples=30,
        repeatability_tolerance_samples=1, node="compute-node-03", seed=42, allocated_cpus=4,
        saved_input_mapping_sha256=mapping_hash, saved_parameters_sha256=parameters_hash,
        cpu=cpu, gpu_scoring=gpu,
        gpu_minus_cpu=dict(
            mean_accuracy_pp=gpu["mean_accuracy_percent"] - cpu["mean_accuracy_percent"],
            mean_runtime_seconds=gpu["mean_runtime_seconds"] - cpu["mean_runtime_seconds"],
            mean_runtime_percent=100 * (gpu["mean_runtime_seconds"] / cpu["mean_runtime_seconds"] - 1),
            mean_repeatability=gpu["mean_repeatability"] - cpu["mean_repeatability"],
        ),
        scope="Separate repeated runs on one recording. Accuracy covers the known neuron. "
              "Repeatability uses 435 pairs within each condition. Runtime covers the full sorting worker "
              "and export. The GPU condition uses Torch CUDA for Wobble scoring and one matching worker, "
              "with the other stages on CPU. This comparison measures the two configurations together.",
    )
    path = cpu_folder / "cpu_gpu_comparison.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(path)
