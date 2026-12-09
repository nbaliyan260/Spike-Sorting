"""Run the upstream YASS pipeline twice and score the native spike trains on C14."""
import argparse
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time

import numpy as np
import yaml
from scipy.io import loadmat
from hpc_tridesclous2_c14 import ROOT, c14_inputs
from hpc_c14_ks4_baseline import paired_accuracy, save_report
from evaluate_spike_sorting import load_run, repeatability, sha256


def prepare(spec, window, raw, inputs):
    inputs.mkdir()
    mat = loadmat(ROOT / spec["probe_file"])
    connected = mat["connected"].ravel().astype(bool)
    ids = mat["chanMap0ind"].ravel()[connected].astype(int)
    xy = np.column_stack((mat["xcoords"].ravel(), mat["ycoords"].ravel()))[connected]
    assert sorted(ids.tolist()) == sorted(set(range(384)) - set(spec["excluded_channel_ids_0_based"]))
    assert xy.shape == (374, 2) and np.isfinite(xy).all()
    np.save(inputs / "geometry.npy", xy)
    signal = np.memmap(raw, dtype="<i2", mode="r", shape=(window["n_samples_per_channel"], 384))
    with (inputs / "signal.bin").open("xb") as stream:
        for start in range(0, len(signal), 30000):
            np.ascontiguousarray(signal[start:start + 30000, ids]).tofile(stream)
    assert (inputs / "signal.bin").stat().st_size == len(signal) * len(ids) * 2
    return {"raw_channel_ids": ids.tolist(), "geometry_sha256": sha256(inputs / "geometry.npy"),
            "signal_sha256": sha256(inputs / "signal.bin")}


def worker(folder, out):
    import torch
    from yass.pipeline import run
    params = yaml.safe_load((folder / "config.yaml").read_text())
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    out.mkdir()
    run(str(folder / "config.yaml"), output_dir=str(out / "native"))
    native = np.load(out / "native/output/spike_train.npy", allow_pickle=False)
    if native.ndim != 2 or native.shape[1] != 2 or not len(native) or not np.isfinite(native).all() or not (native == np.rint(native)).all():
        raise ValueError("Invalid final YASS spike train")
    events = native.astype(np.int64)
    events = events[np.lexsort((events[:, 1], events[:, 0]))]
    for i, name in enumerate(("spike_times", "spike_clusters")):
        np.save(out / name, events[:, i])
    assert np.array_equal(np.column_stack([np.load(out / n) for n in ("spike_times.npy", "spike_clusters.npy")]), events)
    save_report(out / "parameters.json", params)
    (out / "input_mapping.json").write_bytes((folder / "input_mapping.json").read_bytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("window", choices=["first30s", "full"])
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker.parent, args.worker)
        return
    spec, window, raw, gt = c14_inputs(args.window)
    job = os.environ["SLURM_JOB_ID"]
    folder = ROOT / "results" / f"c14_{args.window}_yass_{job}"
    folder.mkdir(exist_ok=False)
    assert sha256(raw) == window["sha256"]
    mapping = prepare(spec, window, raw, folder / "inputs")
    save_report(folder / "input_mapping.json", mapping)
    config = yaml.safe_load((ROOT / "repos/yass/examples/config_sample.yaml").read_text())
    config["data"].update(root_folder=str(folder / "inputs"), recordings="signal.bin", geometry="geometry.npy")
    config["recordings"].update(dtype="int16", sampling_rate=30000, n_channels=374, clustering_chunk=[0, min(300, window["n_samples_per_channel"] // 30000)], final_deconv_chunk=None)
    model = "NeuroPixels_30000Hz_3ms_40um"
    for stage in ("detect", "denoise"):
        config["neuralnetwork"][stage]["filename"] = str(ROOT / "repos/yass/src/yass/assets/nn_models" / model / f"{stage}_{model}.pt")
    config["recordings"].update(spatial_radius=40, spike_size_ms=3, center_spike_size_ms=2)
    config["resources"].update(n_processors=4, n_gpu_processors=1, gpu_id=int(os.environ["CUDA_VISIBLE_DEVICES"]))
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    report = dict(algorithm="YASS", window=args.window, job_id=job, node=socket.gethostname(), seed=42,
                  accuracy_scope="Best matching cluster for one paired neuron", raw_sha256=window["sha256"],
                  accuracy_tolerance_samples=30, timing_scope="Worker wall time including imports and export, excluding input conversion and scoring",
                  status="running", runs=[])
    save_report(folder / "benchmark.json", report)
    loaded = []
    for i in (1, 2):
        out = folder / f"run-{i}"
        start = time.perf_counter()
        subprocess.run([sys.executable, __file__, args.window, "--worker", str(out)], check=True)
        elapsed = time.perf_counter() - start
        events = load_run(out, window["n_samples_per_channel"])
        loaded.append(events)
        report["runs"].append(dict(process_seconds=elapsed, paired_accuracy=paired_accuracy(gt, events[2], 30)))
        save_report(folder / "benchmark.json", report)
    first, second = loaded
    report["repeatability"] = dict(repeatability(first[2], second[2], 1, .95),
                                   exact_spike_times=bool(np.array_equal(first[0], second[0])),
                                   exact_labels=bool(np.array_equal(first[1], second[1])))
    report["status"] = "completed"
    save_report(folder / "benchmark.json", report)


if __name__ == "__main__":
    main()
