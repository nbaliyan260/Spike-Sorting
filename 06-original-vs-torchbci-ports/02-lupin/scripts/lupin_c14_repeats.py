"""Run and verify the original Lupin CPU baseline on full C14."""
import argparse
import csv
import json
import os
from itertools import combinations
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
from compare_lupin_port import agreement
from evaluate_spike_sorting import load_run, sha256
from hpc_c14_ks4_baseline import paired_accuracy, save_report
from hpc_herdingspikes_c14 import paired_inputs
from verify_c14_benchmark import independent_best_cluster
from verify_tridesclous2_export import verify_run


def read(path):
    return json.loads(path.read_text())


def trial(study, index, manifest, frames, truth, cuda=False):
    dest = study / f"run-{index:02d}"
    if dest.exists():
        record = read(dest / "trial.json")
        if record["run"] != index or any(sha256(dest / k) != v for k, v in record["hashes"].items()):
            raise ValueError(f"Corrupt existing result: {dest}")
        return
    with tempfile.TemporaryDirectory(prefix="lupin-") as tmp, tempfile.TemporaryDirectory(dir=study, prefix=".publish-") as stage:
        run = Path(stage) / dest.name
        env = dict(os.environ, LUPIN_SORTER_SCRATCH=tmp)
        worker_script = "lupin_wobble_cuda.py" if cuda else "hpc_lupin_c14.py"
        command = [sys.executable, str(Path(__file__).with_name(worker_script)), "full",
                   "--worker", "--manifest", str(manifest), "--output", str(run), "--seed", "42"]
        with (study / f"{dest.name}.log").open("a") as log:
            start = time.monotonic()
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
            elapsed = time.monotonic() - start
        native = Path(tmp) / "full" / dest.name / "sorter/sorter_output"
        retained = run / "sorter/sorter_output"
        retained.mkdir(parents=True)
        for name in ["sorting", "sorting_pre_peeler", "noise_levels.npy", "all_peaks.npy", "peaks.npy",
                     "clustering_label.npy", "spikes.npy", "templates.zarr"]:
            shutil.move(str(native / name), str(retained / name))
        verify_run(run)
        times, labels, units = load_run(run, frames)
        score = paired_accuracy(truth, units, 30)
        check = independent_best_cluster(truth, times, labels, 30)
        if any(score[key] != value for key, value in check.items()):
            raise ValueError("Accuracy cross-check failed")
        hashes = {key: sha256(run / key) for key in ["spike_times.npy", "spike_clusters.npy",
                  "unit_id_mapping.json", "input_mapping.json", "parameters.json"]}
        if cuda:
            proof = read(run / "cuda_execution.json")
            if proof["cuda_objective_calls"] < 1 or proof["peak_torch_cuda_bytes"] <= 0:
                raise ValueError("Expected recorded CUDA execution")
            hashes["cuda_execution.json"] = sha256(run / "cuda_execution.json")
        save_report(run / "trial.json", dict(run=index, seconds=elapsed, accuracy=score, hashes=hashes,
                    node=os.environ["SLURMD_NODENAME"], job=os.environ["SLURM_JOB_ID"]))
        run.rename(dest)
        print(f"{dest.name}: {100 * score['accuracy']:.2f}% in {elapsed:.1f} s", flush=True)


def summarize(study, frames, cuda=False):
    rows, outputs, exact_keys, pairs = [], [], [], []
    for i in range(1, 31):
        path = study / f"run-{i:02d}"
        data = read(path / "trial.json")
        hashes = data["hashes"]
        if any(sha256(path / key) != value for key, value in hashes.items()):
            raise ValueError(f"Changed output: {path}")
        settings = (data["node"], hashes["input_mapping.json"], hashes["parameters.json"])
        if i == 1:
            reference = settings
        if reference != settings:
            raise ValueError("Inconsistent settings, input or node")
        outputs.append(load_run(path, frames))
        exact_keys.append(tuple(hashes[k] for k in ["spike_times.npy","spike_clusters.npy","unit_id_mapping.json"]))
        a = data["accuracy"]
        rows.append(dict(run=i, accuracy_percent=100*a["accuracy"], runtime_seconds=data["seconds"],
                         matched=a["tp"], extra=a["fp"], missed=a["fn"]))
    with (study / "per_run.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=rows[0].keys())
        table.writeheader()
        table.writerows(rows)
    for a,b in combinations(range(30), 2):
        pairs.append(dict(run_a=a+1, run_b=b+1, exact=exact_keys[a]==exact_keys[b], **agreement(outputs[a],outputs[b])))
    acc = [r["accuracy_percent"] for r in rows]
    save_report(study / "summary.json", dict(sorter="Original SpikeInterface Lupin", recording="full C14",
                node=reference[0], seed=42, device="CUDA Wobble scoring with CPU stages" if cuda else "CPU", workers=4, mean_accuracy_percent=statistics.mean(acc),
                sd_accuracy_pp=statistics.stdev(acc), mean_runtime_seconds=statistics.mean(r["runtime_seconds"] for r in rows),
                mean_repeatability=statistics.mean(p["repeatability"] for p in pairs),
                exact_pairs=sum(p["exact"] for p in pairs), runs=rows, pairs=pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--cuda-wobble", action="store_true")
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    root = manifest.parents[2]
    spec, window, raw, truth = paired_inputs("full", manifest, root)
    if spec["dataset"] != "C14" or len(truth)!=5428 or sha256(raw)!=window["sha256"]:
        raise ValueError("Unexpected C14 input")
    frames = window["n_samples_per_channel"]
    for index in range(1,31):
        trial(args.study.resolve(), index, manifest, frames, truth, cuda=args.cuda_wobble)
    study = args.study.resolve()
    summarize(study, frames, cuda=args.cuda_wobble)
    plot_python = os.environ.get("LUPIN_PLOT_PYTHON", str(root / ".venv/bin/python"))
    subprocess.run([str(plot_python), str(Path(__file__).with_name("lupin_c14_accuracy_plot.py")),
                    str(study)], check=True)
