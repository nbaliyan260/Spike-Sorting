"""Verify C14 accuracy counts and compare every pair within one detector condition."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
import statistics

import numpy as np

from compare_lupin_port import agreement
from evaluate_spike_sorting import load_run, sha256
from hpc_c14_ks4_baseline import save_report
from verify_c14_benchmark import independent_best_cluster

def summarize(folder, device="gpu"):
    manifest = json.loads(Path("benchmarks/c14/dataset.json").read_text())
    reference = Path(manifest["ground_truth_file"])
    assert sha256(reference) == manifest["metadata_sha256"][reference.name]
    truth = np.sort(np.load(reference).ravel().astype(np.int64))
    assert len(truth) == 5428
    rows, outputs, hashes = [], [], []
    settings = None
    for i in range(1, 31):
        run = folder / f"run-{i:02d}"
        data = json.loads((run / "single.json").read_text())
        sort = run / "sort"
        params = json.loads((sort / "parameters.json").read_text())
        if settings is None:
            settings = params
        assert params == settings
        times, labels, units = load_run(sort, manifest["full_samples_per_channel"])
        independent = independent_best_cluster(truth, times, labels, 30)
        assert all(data["accuracy"][key] == v for key,v in independent.items())
        hashes.append((sha256(sort / "spike_times.npy"),sha256(sort / "spike_clusters.npy")))
        outputs.append((times,labels,units))
        rows.append(dict(run=i,accuracy_percent=100*independent["accuracy"],runtime_seconds=data["seconds"],
                         matched=independent["tp"],extra=independent["fp"],missed=independent["fn"],
                         candidates=data["candidates"],spikes=len(times),units=len(units)))
    with (folder / "per_run.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pairs = []
    for a,b in combinations(range(30),2):
        scores=agreement(outputs[a],outputs[b])
        pairs.append(dict(run_a=a+1,run_b=b+1,exact=hashes[a]==hashes[b],**scores))
    assert len(pairs) == 435
    scores=[p["repeatability"] for p in pairs]
    acc=[r["accuracy_percent"] for r in rows]
    durations=[r["runtime_seconds"] for r in rows]
    save_report(folder / "summary.json",dict(node=(folder/"node").read_text().strip(), n_runs=len(rows),
                hardware=(next(folder.glob("gpu-*.csv")).read_text().splitlines()[-1]
                          if device == "gpu" else (folder/"cpu_model").read_text().strip()),
                input_sha256=manifest["windows"]["full"]["sha256"], cpu_workers=4,
                detector="locally_exclusive_torch on cuda:0" if device == "gpu" else "locally_exclusive on CPU",
                seed=settings["seed"], sample_tolerance=1, accuracy_tolerance_samples=30,
                mean_accuracy_percent=statistics.mean(acc),sample_sd_accuracy_pp=statistics.stdev(acc),
                mean_runtime_seconds=statistics.mean(durations),min_runtime_seconds=min(durations),max_runtime_seconds=max(durations),
                mean_repeatability=statistics.mean(scores),min_repeatability=min(scores),max_repeatability=max(scores),
                exact_pairs=sum(p["exact"] for p in pairs),runs=rows,pairs=pairs))

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    args = parser.parse_args()
    summarize(args.folder, args.device)
