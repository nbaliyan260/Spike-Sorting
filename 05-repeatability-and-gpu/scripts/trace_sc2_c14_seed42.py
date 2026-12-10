"""Read-only checkpoints for full-C14 original SC2 runs with calibration seed 42."""
import argparse
from functools import wraps
from importlib import import_module
from importlib.metadata import version
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile
from types import SimpleNamespace

import numpy as np

from evaluate_spike_sorting import sha256, load_run
from hpc_c14_ks4_baseline import paired_accuracy, save_report
from hpc_spykingcircus2_c14 import c14_inputs, VERSIONS, worker
from verify_c14_benchmark import independent_best_cluster


def fingerprint(values):
    arr = np.asarray(values)
    # Structured dtypes can contain unused padding: compare only the named fields.
    if arr.dtype.names:
        return {name: fingerprint(arr[name]) for name in arr.dtype.names}
    if arr.dtype.hasobject:
        raise TypeError(f"Expected numeric data, got {arr.dtype}")
    return dict(shape=list(arr.shape), dtype=arr.dtype.str,
                sha256=hashlib.sha256(memoryview(np.ascontiguousarray(arr)).cast("B")).hexdigest())


def observe(module, name, callback):
    original = getattr(module, name)

    @wraps(original)
    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        callback(args, kwargs, result)
        return result

    setattr(module, name, wrapped)


def install_trace(folder):
    sorter = import_module("spikeinterface.sorters.internal.spyking_circus2")
    tools = import_module("spikeinterface.sortingcomponents.tools")
    core = import_module("spikeinterface.core.node_pipeline")

    def note(name, **fields):
        with (folder / "stages.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(stage=name, **fields)) + "\n")

    def events(name, peaks):
        ids = np.column_stack([peaks[k] for k in ("segment_index", "sample_index", "channel_index")])
        np.save(folder / (name + ".npy"), ids)
        note(name, count=len(peaks), events=fingerprint(peaks))

    def cache(args, kwargs, result):
        datafiles = sorted(Path(result[1]["folder"]).glob("*.raw"))
        assert len(datafiles) == 1
        raw = datafiles[0]
        assert raw.stat().st_size == result[0].get_num_samples() * result[0].get_num_channels() * result[0].get_dtype().itemsize
        note("preprocessed signal", bytes=raw.stat().st_size, sha256=sha256(raw))

    def motion(args, kwargs, result):
        source = Path(kwargs["folder"])
        for name in ("peaks.npy", "peak_locations.npy"):
            note("motion " + name, data=fingerprint(np.load(source / name)))
        files = sorted((source / "motion").rglob("*.npy"))
        assert files
        note("motion estimate", arrays={str(f.relative_to(source)):fingerprint(np.load(f)) for f in files})

    def pipeline(args, kwargs, result):
        if "proto" in str(kwargs.get("job_name", "")).lower() and kwargs.get("skip_after_n_peaks"):
            note("prototype chunk order", chunks=fingerprint(kwargs["slices"]),
                 peak_target=kwargs["skip_after_n_peaks"])
            events("prototype candidate pool", result[0])

    def prototype(args, kwargs, result):
        shape, waveforms, peaks = result
        events("prototype selected examples", peaks)
        note("prototype waveforms", data=fingerprint(waveforms))
        note("prototype shape", data=fingerprint(shape))

    def detect(args, kwargs, result):
        method = kwargs.get("method")
        if method == "matched_filtering":
            chunks = kwargs["method_kwargs"]["random_chunk_kwargs"]
            assert chunks["seed"] == 42 and chunks["num_chunks_per_segment"] == 5
        note("detected " + str(method), count=len(result), data=fingerprint(result))

    observe(sorter, "whiten", lambda a, k, r: note("whitening matrix", weights=fingerprint(r._kwargs["W"])))
    observe(sorter, "get_noise_levels", lambda a, k, r: note("noise levels", levels=fingerprint(r)))
    observe(sorter, "correct_motion", motion)
    observe(sorter, "cache_preprocessing", cache)
    observe(core, "run_node_pipeline", pipeline)
    for name in ("get_prototype_and_waveforms_from_recording", "get_prototype_and_waveforms_from_peaks"):
        observe(tools, name, prototype)
    observe(import_module("spikeinterface.sortingcomponents.peak_detection"), "detect_peaks", detect)
    selection = import_module("spikeinterface.sortingcomponents.peak_selection")
    observe(selection, "select_peaks", lambda a, k, r: note("selected peaks", data=fingerprint(r[0] if isinstance(r, tuple) else r)))
    cluster = import_module("spikeinterface.sortingcomponents.clustering")
    observe(cluster, "find_clusters_from_peaks", lambda a, k, r: note("clustering", labels=fingerprint(r[1])))
    match = import_module("spikeinterface.sortingcomponents.matching")
    observe(match, "find_spikes_from_templates",
            lambda a, k, r: note("template matching", templates=fingerprint(a[1].templates_array), spikes=fingerprint(r)))


def run(study, condition, number):
    installed = {pkg:version(pkg) for pkg in VERSIONS}
    assert installed == VERSIONS and os.environ["SLURM_CPUS_PER_TASK"] == "4"
    dest = study / f"{condition}-{number}"
    dest.mkdir()
    spec, window, raw, truth = c14_inputs("full")
    assert sha256(raw) == window["sha256"]
    install_trace(dest)
    if condition == "deterministic":
        from hpc_spykingcircus2_seeded_parallel_c14 import worker as sorter_worker
    else:
        from seed_circus2_matched_filter import install
        install(42)
        sorter_worker = worker
    with tempfile.TemporaryDirectory(prefix="sc2-trace-") as tmp:
        out = Path(tmp) / "sort"
        sorter_worker(SimpleNamespace(window="full", seed=42, output=out))
        times, labels, units = load_run(out, window["n_samples_per_channel"])
        score = paired_accuracy(truth, units, 30)
        check = independent_best_cluster(truth, times, labels, 30)
        assert all(score[k] == v for k, v in check.items())
        for name in ("spike_times.npy", "spike_clusters.npy", "parameters.json", "input_mapping.json", "unit_id_mapping.json"):
            shutil.copyfile(out / name, dest / name)
        params = json.loads((dest / "parameters.json").read_text())
        assert params["seed"] == 42 and params["deterministic_peaks_detection"] == (condition == "deterministic")
        save_report(dest / "trial.json", dict(condition=condition, run=number, accuracy=score,
                    original_seed=42, calibration_seed=42, data_sha256=window["sha256"], versions=installed,
                    ground_truth=spec["ground_truth_count_full"], node=socket.gethostname(), job=os.environ["SLURM_JOB_ID"],
                    spike_times_sha256=sha256(dest / "spike_times.npy"), spike_clusters_sha256=sha256(dest / "spike_clusters.npy")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("condition", choices=["usual", "deterministic"])
    parser.add_argument("number", type=int, choices=[1,2])
    args = parser.parse_args()
    run(args.study.resolve(), args.condition, args.number)
