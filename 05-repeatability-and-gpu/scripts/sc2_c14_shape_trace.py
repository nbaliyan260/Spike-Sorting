"""Replay C14 group 157's shape estimate and change only its calibration examples."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import spikeinterface as si
from sklearn.decomposition import TruncatedSVD
from spikeinterface.core import BinaryRecordingExtractor, Templates, get_channel_distances
from spikeinterface.sortingcomponents.clustering.tools import get_templates_from_peaks_and_svd
from spikeinterface.sortingcomponents.matching import find_spikes_from_templates
from spikeinterface.sortingcomponents.peak_selection import select_peaks
from spikeinterface.sortingcomponents.waveforms.temporal_pca import TemporalPCAProjection

from evaluate_spike_sorting import sha256
from hpc_c14_ks4_baseline import save_report
from hpc_herdingspikes_c14 import make_recording
from hpc_spykingcircus2_seeded_parallel_c14 import c14_inputs
from verify_c14_benchmark import independent_best_cluster


PRIOR = Path.home() / 'frontier_lab_sc2_full_matching_inputs_20261208'
PORT_SIGNAL = Path.home() / 'frontier_lab_sc2_port/full-raw-pair-325127/run-1/work/corrected.bin'
PEAK_DTYPE = [(field, "i8") for field in ("sample_index", "channel_index", "segment_index")]
GROUP = 157
SEED = 42
BEFORE, AFTER = 15, 45
FIT_COUNT = 5000
NAMES = ("reference", "port")


def load_checked(name, filename, field):
    root = PRIOR / name
    meta = json.loads((root / "complete.json").read_text())
    if sha256(root / filename) != meta[field]:
        raise ValueError(f"Changed {name} checkpoint: {filename}")
    with np.load(root / filename, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def event_vector(cluster):
    peaks = np.zeros(len(cluster["times"]), dtype=PEAK_DTYPE)
    peaks["sample_index"] = cluster["times"]
    peaks["channel_index"] = cluster["channels"]
    return peaks


def event_keys(events, n_channels):
    return events["sample_index"] * n_channels + events["channel_index"]


def choose_by_identity(peaks, recording):
    # A seeded per-event priority stays fixed if an unrelated row moves or disappears.
    n_channels = recording.get_num_channels()
    frames = recording.get_num_frames()
    valid = peaks[(peaks["sample_index"] > BEFORE) & (peaks["sample_index"] < frames - AFTER)]
    keys = event_keys(valid, n_channels)
    unique, first = np.unique(keys, return_index=True)
    seed_bytes = SEED.to_bytes(8, "little")
    priorities = np.fromiter((int.from_bytes(hashlib.blake2b(
        int(key).to_bytes(8, "little"), key=seed_bytes, digest_size=8).digest(), "little")
        for key in unique), dtype=np.uint64, count=len(unique))
    take = np.lexsort((unique, priorities))[:FIT_COUNT]
    return valid[first[np.sort(take)]]


def fit_and_trace(samples, events, local_waveforms, group, recording, neighbourhood):
    train = np.stack([samples[t-BEFORE:t+AFTER, ch] for t, ch, _ in events])
    valid = np.argmax(np.abs(train), axis=1) == BEFORE
    signed = train[valid].copy()
    signed *= -np.sign(signed[:, BEFORE, None])
    model = TruncatedSVD(n_components=5, random_state=SEED).fit(signed)
    projection = SimpleNamespace(pca_model=model, n_components=5, dtype=np.dtype("float32"))
    features = TemporalPCAProjection.compute(projection, None, group, local_waveforms)
    labels = np.full(len(group), GROUP, dtype=np.int64)
    dense, mask = get_templates_from_peaks_and_svd(
        recording, group, labels, .5, 1.5, model, features, neighbourhood, operator="median")
    return dict(training_keys=event_keys(events, recording.get_num_channels()), training_waveforms=train,
                kept=valid, components=model.components_, median_features=np.median(features, axis=0),
                shape=dense.templates_array[0], neighbourhood=mask[0])


def replay_one_shape(name, condition, recording, bank, row, candidate_shape, truth, folder):
    mask = bank["mask"][row]
    original_values = bank["values"]
    values = original_values.copy()
    values[row, :, :int(mask.sum())] = candidate_shape[:, mask]
    assert np.array_equal(np.delete(values, row, axis=0), np.delete(original_values, row, axis=0))
    template_bank = Templates(templates_array=values, sparsity_mask=bank["mask"], unit_ids=bank["ids"],
                              channel_ids=bank["channels"], nbefore=int(bank["nbefore"]),
                              sampling_frequency=float(bank["fs"]), is_in_uV=bool(bank["is_in_uV"]),
                              probe=recording.get_probe())
    jobs = dict(n_jobs=4, chunk_duration="1s", max_threads_per_worker=1, mp_context="fork", progress_bar=False)
    spikes = find_spikes_from_templates(recording, template_bank, "circus-omp",
                                         method_kwargs={"shared_memory":False}, job_kwargs=jobs)
    times = spikes["sample_index"]
    groups = bank["ids"][spikes["cluster_index"]]
    score = independent_best_cluster(truth, times, groups, 30)
    # Keep the spike train for the tracked group even if another group wins.
    np.save(folder / f"{condition}_group_times.npy", np.sort(times[groups == GROUP]))
    save_report(folder / f"{condition}_score.json", dict(input=name, calibration=condition,
                original_matcher=True, changed_only_group=GROUP, fixed_mask=mask.tolist(),
                total_events=len(spikes), best=score, group_train_sha256=sha256(folder/f"{condition}_group_times.npy")))


def main(study, name):
    if si.__version__ != "0.105.4" or os.environ["SLURM_CPUS_PER_TASK"] != "4":
        raise ValueError("Expected the pinned CPU environment with four workers")
    folder = study / name
    folder.mkdir(exist_ok=True)
    spec, window, raw_path, truth = c14_inputs("full")
    raw, _ = make_recording(spec, window, raw_path)
    signal = PRIOR / "reference/signal.bin" if name == "reference" else PORT_SIGNAL
    signal_info = json.loads((PRIOR/"reference/signals.json").read_text())
    if sha256(signal) != signal_info[f"corrected_{name}_sha256"]:
        raise ValueError("Corrected input failed its full-recording checksum")
    rec = BinaryRecordingExtractor(file_paths=[signal], dtype="float32", num_channels=raw.get_num_channels(),
                                   sampling_frequency=raw.sampling_frequency, channel_ids=raw.channel_ids)
    raw.copy_metadata(rec)
    samples = np.memmap(signal, mode="r", dtype="<f4", shape=(rec.get_num_frames(),rec.get_num_channels()))
    neighbourhood = get_channel_distances(rec) <= 100.
    training = {}
    groups = {}
    for source in NAMES:
        cluster = load_checked(source, "clusters.npz", "cluster_sha256")
        peaks = event_vector(cluster)
        training[source] = select_peaks(peaks, recording=rec, method="uniform", n_peaks=FIT_COUNT,
                                         margin=(BEFORE, AFTER), seed=SEED)
        groups[source] = peaks[cluster["labels"] == GROUP]
        if source == name:
            training["stable"] = choose_by_identity(peaks, rec)
    group = groups[name]
    if (len(group) != 9834 or not np.array_equal(groups["reference"], groups["port"]) or
            np.unique(group["channel_index"]).tolist() != [157]):
        raise ValueError("Tracked candidate membership differs from the verified comparison")
    local_channels = np.flatnonzero(neighbourhood[157])
    waveforms = np.stack([samples[t-BEFORE:t+AFTER, :][:, local_channels] for t in group["sample_index"]])
    np.save(folder/"group_waveforms.npy", waveforms)
    bank = load_checked(name, "bank.npz", "bank_sha256")
    row, = np.flatnonzero(bank["ids"] == GROUP)
    mask = bank["mask"][row]
    if (not np.array_equal(bank["channels"],rec.channel_ids) or int(bank["nbefore"]) != BEFORE or
            bank["values"].shape[1] != BEFORE + AFTER or not np.all(neighbourhood[157,mask])):
        raise ValueError("Inconsistent template coordinates")
    archive = bank["values"][row, :, :int(mask.sum())]
    shapes = {}
    for condition, events in training.items():
        trace = fit_and_trace(samples, events, waveforms, group, rec, neighbourhood)
        np.savez(folder/f"{condition}_fit.npz", **trace, group_times=group["sample_index"],
                 local_channels=local_channels, final_mask=mask, archive_shape=archive)
        shapes[condition] = trace["shape"]
    rebuilt = shapes[name][:,mask]
    difference = np.linalg.norm(rebuilt.astype(float)-archive) / np.linalg.norm(archive.astype(float))
    save_report(folder/"trace.json", dict(native_relative_error=float(difference),
                native_max_error=float(np.max(np.abs(rebuilt-archive))), unit=GROUP, job=os.environ["SLURM_JOB_ID"],
                signal_sha256=signal_info[f"corrected_{name}_sha256"],
                waveforms_sha256=sha256(folder/"group_waveforms.npy"), calibration_counts={k:len(v) for k,v in training.items()}))
    if difference > 1e-5:
        raise ValueError(f"Native replay differs from archived shape: {difference}")
    opposite = "reference" if name == "port" else "port"
    replay_one_shape(name, opposite, rec, bank, row, shapes[opposite], truth, folder)
    if name == "port":
        replay_one_shape(name, "stable", rec, bank, row, shapes["stable"], truth, folder)
    save_report(folder/"complete.json", dict(job=os.environ["SLURM_JOB_ID"], signal=name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("name", choices=NAMES)
    args = parser.parse_args()
    main(args.study, args.name)
