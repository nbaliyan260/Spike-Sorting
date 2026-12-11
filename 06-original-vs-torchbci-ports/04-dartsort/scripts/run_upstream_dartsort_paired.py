#!/usr/bin/env python3
"""Benchmark original DARTsort on a validated paired-recording window."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import socket
import subprocess
import sys
import time

import numpy as np
from scipy.io import loadmat

from evaluate_spike_sorting import load_integer_array, load_run, repeatability, sha256
from hpc_c14_ks4_baseline import paired_accuracy, save_report

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = {"dartsort": "0.5.33", "spikeinterface": "0.105.4", "torch": "2.6.0+cu124"}


def worker(args):
    import dataclasses
    import dartsort
    import torch
    from hpc_herdingspikes_c14 import make_recording, paired_inputs
    root = args.manifest.resolve().parents[2]
    spec, window, raw, _ = paired_inputs(args.window, args.manifest, root)
    assert sha256(raw) == window["sha256"]
    recording, mapping = make_recording(spec, window, raw, root=root)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("DARTsort benchmark requires the allocated GPU")
    cpus = int(os.environ["SLURM_CPUS_PER_TASK"])
    torch.set_num_threads(cpus)
    # Explicit raw-input preprocessing, upstream scientific defaults, bounded
    # concurrency. No accuracy tuning and no upstream source patches.
    cfg = dartsort.DARTsortUserConfig(
        already_preprocessed="no", preprocessing="ibllikecmr", seed=args.seed,
        device="cuda:0", n_jobs_cpu=cpus, n_jobs_gpu=1,
        motion_n_jobs_gpu=1, n_jobs_small=cpus, n_jobs_small_gpu=1,
        work_in_tmpdir=False, copy_recording_to_tmpdir="if_preprocessing",
        tmpdir_parent=os.environ["TMPDIR"],
    )
    params = dataclasses.asdict(cfg)
    save_report(out / "input_mapping.json", mapping)
    save_report(out / "parameters.json", params)
    result = dartsort.dartsort(recording, out / "sorter", cfg=cfg)
    final = result["sorting"]
    # Upstream conversion excludes negative (unassigned/noise) labels and does
    # not drop double spikes by default. Score final labels, not matching1.h5.
    sorting = final.to_numpy_sorting(drop_doubles=False)
    save_report(out / "export_policy.json", {
        "source": "sorter/dartsort_sorting.npz", "exclude_labels_below": 0,
        "drop_doubles": False, "output_sample_clock_hz": spec["sampling_frequency_hz"],
        "excluded_spikes": int(np.sum(final.labels < 0)),
        "gpu": torch.cuda.get_device_name(0),
    })
    if sorting.get_num_segments() != 1 or sorting.get_sampling_frequency() != spec["sampling_frequency_hz"]:
        raise ValueError("Sorter output has an unexpected segment count or sampling rate")
    trains, labels, id_map = [], [], {}
    for normalized_id, original_id in enumerate(sorting.get_unit_ids()):
        st = np.asarray(sorting.get_unit_spike_train(original_id))
        if (st.ndim != 1 or not np.isfinite(st).all() or np.any(st != np.rint(st))
                or np.any(st < 0) or np.any(st >= window["n_samples_per_channel"])):
            raise ValueError(f"Invalid spike sample indices for unit {original_id}")
        if st.size:
            trains.append(st.astype(np.int64))
            labels.append(np.full(len(st), normalized_id, dtype=np.int64))
            id_map[str(normalized_id)] = str(original_id)
    if not trains:
        raise ValueError("Sorter produced no spikes; do not treat this as a successful baseline")
    times, clusters = np.concatenate(trains), np.concatenate(labels)
    order = np.argsort(times, kind="stable")
    np.save(out / "spike_times.npy", times[order])
    np.save(out / "spike_clusters.npy", clusters[order])
    save_report(out / "unit_id_mapping.json", id_map)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("window", choices=["first30s", "full"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    assert all(version(name) == expected for name, expected in VERSIONS.items())
    worker(parser.parse_args())
