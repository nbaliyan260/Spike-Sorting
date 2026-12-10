"""One fresh full-C14 SpikeSift run, optionally using the validated GPU filter."""
import argparse
from contextlib import ExitStack
from unittest.mock import patch
import json
import os
import random
import socket
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat
from spikesift import Recording, perform_spike_sorting
from hpc_spikesift_c14 import c14_inputs, ROOT, VERSIONS, version
from profile_spikesift_c14 import BASE, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--run", type=int)
    parser.add_argument("--gpu-library", type=Path)
    args = parser.parse_args()
    versions = {name: version(name) for name in VERSIONS}
    if versions != VERSIONS:
        raise ValueError(f"Unexpected software versions {versions}")
    spec, window, raw, _ = c14_inputs("full")
    n = window["n_samples_per_channel"]
    mat = loadmat(ROOT / spec["probe_file"])
    connected = mat["connected"].ravel().astype(bool)
    ids = mat["chanMap0ind"].ravel()[connected]
    pos = np.column_stack([mat[k].ravel() for k in ["xcoords", "ycoords"]])[connected]
    if args.run is None:
        prepare(args.binary, raw, spec, n, ids)
        return

    random.seed(42)
    np.random.seed(42)
    rec = Recording(binary_file=str(args.binary), data_type="int16", probe_geometry=pos,
                    sampling_frequency=spec["sampling_frequency_hz"], num_samples=n)
    params = json.loads((BASE / "parameters.json").read_text())
    params["verbose"] = False
    device_info = {}
    with ExitStack() as stack:
        if args.gpu_library:
            from compare import DeviceFilter
            import spikesift._core as core

            device_filter = DeviceFilter(args.gpu_library)
            device_info = dict(gpu_filter_calls=0, gpu_filtered_values=0,
                               cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))

            def filter_chunk(**kwargs):
                device_filter(**kwargs)
                device_info["gpu_filter_calls"] += 1
                device_info["gpu_filtered_values"] += kwargs["filtered_data"].size

            stack.enter_context(patch.object(core, "apply_bandpass_filter", filter_chunk))
        start = perf_counter()
        public = perform_spike_sorting(rec, **params).all_spikes()
        duration = perf_counter() - start
    original_ids = sorted(public)
    times = np.concatenate([np.asarray(public[i], dtype="<i8") for i in original_ids])
    labels = np.concatenate([np.full(len(public[i]), i, dtype="<i8") for i in original_ids])
    order = np.lexsort((labels, times))
    name = f"run_{args.run:02d}"
    np.savez_compressed(args.out / (name + ".npz"), times=times[order], labels=labels[order])
    info = dict(run=args.run, seed=42, versions=versions, parameters=params, node=socket.gethostname(),
                job=os.environ["SLURM_JOB_ID"], pid=os.getpid(), allowed_cpus=sorted(os.sched_getaffinity(0)),
                seconds_during_concurrent_execution=duration, unit_ids=[int(i) for i in original_ids], **device_info)
    (args.out / (name + ".json")).write_text(json.dumps(info, indent=2) + "\n")
    print(f"Completed {name}", flush=True)


if __name__ == "__main__":
    main()
