"""Compare the original full-C14 CPU sorter with and without the calibration seed."""
import argparse
import functools
from importlib.metadata import version
from itertools import combinations
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from evaluate_spike_sorting import load_run, sha256
from hpc_c14_ks4_baseline import paired_accuracy, save_report
from hpc_spykingcircus2_c14 import c14_inputs, worker, VERSIONS
from seed_circus2_matched_filter import install
from verify_c14_benchmark import independent_best_cluster


def setup(study):
    spec, window, raw, _ = c14_inputs("full")
    digest = sha256(raw)
    if digest != window["sha256"]:
        raise ValueError("Full C14 input checksum mismatch")
    installed = {name: version(name) for name in VERSIONS}
    if installed != VERSIONS:
        raise ValueError(f"Unexpected versions: {installed}")
    save_report(study / "input.json", dict(versions=installed, raw_sha256=digest,
                frames=window["n_samples_per_channel"], ground_truth=window["ground_truth_count"],
                sampling_hz=spec["sampling_frequency_hz"], node=socket.gethostname()))


def trial(study, index):
    import spikeinterface.sortingcomponents.peak_detection as detector
    config = json.loads((study / "input.json").read_text())
    if socket.gethostname() != config["node"] or os.environ["SLURM_CPUS_PER_TASK"] != "4":
        raise ValueError("Study requires one shared node and four CPUs per trial")
    condition = "calibration_seed_42" if index % 4 in (1, 2) else "baseline"
    repetition = 1 + index // 2
    target = study / f"{condition}-{repetition:02d}"
    if target.exists():
        record = json.loads((target / "trial.json").read_text())
        if (record["condition"] != condition or record["run"] != repetition
                or record["raw_sha256"] != config["raw_sha256"] or record["node"] != config["node"]
                or any(sha256(target / (name + ".npy")) != record[name + "_sha256"]
                       for name in ("spike_times", "spike_clusters"))):
            raise ValueError(f"Existing trial failed verification: {target}")
        print(f"Verified previously completed trial {target.name}", flush=True)
        return
    calls = []
    original = detector.detect_peaks

    @functools.wraps(original)
    def record_call(*args, **kwargs):
        if kwargs.get("method") == "matched_filtering":
            options = kwargs.get("method_kwargs") or {}
            calls.append(options.get("random_chunk_kwargs", {}).copy())
        return original(*args, **kwargs)

    detector.detect_peaks = record_call
    if condition == "calibration_seed_42":
        install(42)
    _, window, _, gt = c14_inputs("full")
    with tempfile.TemporaryDirectory(prefix=f"sc2-{index:02d}-") as workdir, \
            tempfile.TemporaryDirectory(prefix=f"stage-{index:02d}-", dir=study) as staging:
        output = Path(workdir) / "sort"
        started = time.perf_counter()
        worker(SimpleNamespace(window="full", output=output, seed=42))
        elapsed = time.perf_counter() - started
        expected = 42 if condition == "calibration_seed_42" else None
        if not calls or any(item.get("seed") != expected or item.get("num_chunks_per_segment", 5) != 5 for item in calls):
            raise ValueError(f"Unexpected matched-filter calibration calls: {calls}")
        params = json.loads((output / "parameters.json").read_text())
        if params["deterministic_peaks_detection"] or params["seed"] != 42:
            raise ValueError("Unplanned change in the common sorter settings")
        times, labels, units = load_run(output, window["n_samples_per_channel"])
        score = paired_accuracy(gt, units, 30)
        independent = independent_best_cluster(gt, times, labels, 30)
        if any(score[k] != v for k, v in independent.items()):
            raise ValueError("Independent C14 accuracy check disagrees")
        bundle = Path(staging) / "verified"
        bundle.mkdir()
        for name in ("spike_times.npy", "spike_clusters.npy", "parameters.json", "input_mapping.json", "unit_id_mapping.json"):
            shutil.move(output / name, bundle / name)
        save_report(bundle / "trial.json", dict(condition=condition, run=repetition,
                    node=socket.gethostname(), job=os.environ["SLURM_JOB_ID"], accuracy=score,
                    temporary_storage=str(Path(workdir).parent),
                    sort_seconds=elapsed, matched_filter_calls=calls, raw_sha256=config["raw_sha256"],
                    spike_times_sha256=sha256(bundle / "spike_times.npy"),
                    spike_clusters_sha256=sha256(bundle / "spike_clusters.npy")))
        bundle.rename(target)


def summarize(study):
    from compare_lupin_port import agreement
    config = json.loads((study / "input.json").read_text())
    result = dict(input=config, accuracy_error_bars="sample standard deviation across 30 runs",
                  repeatability="all 435 within-condition pairs, one sample tolerance",
                  conditions={})
    common_params = common_mapping = None
    for condition in ("baseline", "calibration_seed_42"):
        rows, outputs = [], {}
        for index in range(1, 31):
            path = study / f"{condition}-{index:02d}"
            record = json.loads((path / "trial.json").read_text())
            params = json.loads((path / "parameters.json").read_text())
            params["cache_preprocessing"].pop("folder")
            mapping = json.loads((path / "input_mapping.json").read_text())
            if common_params is None:
                common_params, common_mapping = params, mapping
            if (params != common_params or mapping != common_mapping or record["node"] != config["node"]
                    or record["raw_sha256"] != config["raw_sha256"] or record["condition"] != condition
                    or record["run"] != index):
                raise ValueError(f"Trial provenance mismatch: {path}")
            key = tuple(sha256(path / (name + ".npy")) for name in ("spike_times", "spike_clusters"))
            if key != (record["spike_times_sha256"], record["spike_clusters_sha256"]):
                raise ValueError(f"Output checksum mismatch: {path}")
            if key not in outputs:
                outputs[key] = load_run(path, config["frames"])
            rows.append((record, key))
        cache, comparisons = {}, []
        for (a, key_a), (b, key_b) in combinations(rows, 2):
            if key_a == key_b:
                score = 1.0
            else:
                pair = (key_a, key_b)
                if pair not in cache:
                    cache[pair] = agreement(outputs[key_a], outputs[key_b])["repeatability"]
                score = cache[pair]
            comparisons.append(dict(a=a["run"], b=b["run"], exact=key_a == key_b, repeatability=score))
        accuracies = [r["accuracy"]["accuracy"] for r, _ in rows]
        scores = [p["repeatability"] for p in comparisons]
        result["conditions"][condition] = dict(runs=[r for r, _ in rows], pairs=comparisons,
            mean_accuracy=float(np.mean(accuracies)), sd_accuracy=float(np.std(accuracies, ddof=1)),
            min_accuracy=min(accuracies), max_accuracy=max(accuracies), unique_outputs=len(outputs),
            exact_pairs=sum(p["exact"] for p in comparisons), mean_repeatability=float(np.mean(scores)),
            min_repeatability=min(scores), max_repeatability=max(scores))
    save_report(study / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["setup", "trial", "summarize"])
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    if args.action == "trial":
        trial(args.study.resolve(), int(os.environ["SLURM_ARRAY_TASK_ID"]))
    elif args.action == "setup":
        setup(args.study.resolve())
    else:
        summarize(args.study.resolve())
