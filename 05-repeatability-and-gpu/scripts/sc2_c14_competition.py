"""Full-C14 CPU interventions using the archived TorchBCI spike shapes and output."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import spikeinterface as si
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from spikeinterface.core import BinaryRecordingExtractor, Templates
from spikeinterface.sortingcomponents.matching import find_spikes_from_templates
from threadpoolctl import threadpool_limits

from evaluate_spike_sorting import sha256
from hpc_c14_ks4_baseline import save_report
from hpc_herdingspikes_c14 import make_recording
from hpc_spykingcircus2_seeded_parallel_c14 import c14_inputs


PRIOR = Path.home() / 'frontier_lab_sc2_full_matching_inputs_20261208/port'
ARCHIVE = Path.home() / 'frontier_lab_sc2_port/full-raw-pair-325127/run-1'
TARGET = 157


def split_waveforms(rec, bank, meta, dest):
    if sha256(ARCHIVE/"native.npz") != meta["validated_against_archive"]["archived_native_sha256"]:
        raise ValueError("Original saved output has changed")
    with np.load(ARCHIVE/"native.npz", allow_pickle=False) as old:
        events = old["spikes"]
        times = np.sort(events["sample_index"][old["unit_ids"][events["unit_index"]] == TARGET])
    if sha256(PRIOR/"native.npy") != meta["native_spikes_sha256"]:
        raise ValueError("Pre-merge output has changed")
    matched = np.load(PRIOR/"native.npy")
    before = np.sort(matched["sample_index"][bank.unit_ids[matched["cluster_index"]] == TARGET])
    if len(times) != 12320 or not np.array_equal(before, times):
        raise ValueError("Expected the verified before- and after-merge event train")
    channel_mask = bank.sparsity.mask[np.flatnonzero(bank.unit_ids==TARGET).item()]
    traces = np.memmap(ARCHIVE/"work/corrected.bin", mode="r", dtype="<f4",
                       shape=(rec.get_num_frames(), rec.get_num_channels()))
    if times[0]<bank.nbefore or times[-1]+bank.nafter>rec.get_num_frames():
        raise ValueError("Unexpected waveform at recording boundary")
    snippets = np.stack([traces[t-bank.nbefore:t+bank.nafter, :][:,channel_mask] for t in times])
    # Remove each electrode's local voltage offset. Preserve spike amplitudes.
    snippets -= np.median(snippets[:,:8,:], axis=1, keepdims=True)
    data = snippets.reshape(len(times),-1)
    cut = rec.get_num_frames() // 2
    train = times < cut
    with threadpool_limits(limits=1):
        pca = PCA(n_components=6, svd_solver="full").fit(data[train])
        features = pca.transform(data)
        model = KMeans(n_clusters=2, n_init=20, random_state=42).fit(features[train])
        labels = model.predict(features)
    np.savez_compressed(dest, times=times, labels=labels, cut=cut, channels=bank.channel_ids[channel_mask],
                        pca_explained=pca.explained_variance_ratio_, centers=model.cluster_centers_)
    return dict(events=len(times), train_events=int(train.sum()), cut=cut,
                test_events=int((~train).sum()), groups=np.bincount(labels,minlength=2).tolist())


def remove_shape(rec, bank, uid, dest):
    if np.count_nonzero(bank.unit_ids==uid) != 1:
        raise ValueError(f"Missing or duplicated template {uid}")
    subset = bank.select_units(bank.unit_ids[bank.unit_ids!=uid])
    jobs = dict(n_jobs=4, chunk_duration="1s", max_threads_per_worker=1, mp_context="fork", progress_bar=False)
    events = find_spikes_from_templates(rec, subset, "circus-omp", method_kwargs={"shared_memory":False},
                                        job_kwargs=jobs)
    if np.any(events["segment_index"]!=0) or np.any(np.diff(events["sample_index"])<0):
        raise ValueError("Expected chronological single-segment events")
    units = subset.unit_ids[events["cluster_index"]]
    np.savez_compressed(dest, times=events["sample_index"], units=units)
    return dict(removed_id=uid, events=len(units), templates=len(subset.unit_ids))


def run(folder, mode, uid):
    if si.__version__!="0.105.4" or os.environ["SLURM_CPUS_PER_TASK"]!="4":
        raise ValueError("Expected the pinned environment and four CPUs")
    meta = json.loads((PRIOR/"complete.json").read_text())
    path = ARCHIVE/"work/corrected.bin"
    if (sha256(path)!=meta["validated_against_archive"]["corrected_sha256"] or
            sha256(PRIOR/"bank.npz")!=meta["bank_sha256"]):
        raise ValueError("Port signal or shapes failed checksum verification")
    spec, window, raw_path, _ = c14_inputs("full")
    raw, _ = make_recording(spec, window, raw_path)
    rec = BinaryRecordingExtractor(file_paths=[path], dtype="float32", num_channels=raw.get_num_channels(),
                                   sampling_frequency=raw.sampling_frequency, channel_ids=raw.channel_ids)
    raw.copy_metadata(rec)
    with np.load(PRIOR/"bank.npz", allow_pickle=False) as b:
        bank = Templates(templates_array=b["values"], sparsity_mask=b["mask"], unit_ids=b["ids"],
                         channel_ids=b["channels"], nbefore=int(b["nbefore"]),sampling_frequency=float(b["fs"]),
                         is_in_uV=bool(b["is_in_uV"]),probe=rec.get_probe())
    if not np.array_equal(bank.channel_ids,rec.channel_ids):
        raise ValueError("Different electrode order")
    name = f"without_{uid}" if mode=="remove" else "waveform_split"
    dest = folder/(name+".npz")
    report = remove_shape(rec,bank,uid,dest) if mode=="remove" else split_waveforms(rec,bank,meta,dest)
    save_report(folder/(name+".json"), dict(**report,job=os.environ["SLURM_JOB_ID"],sha256=sha256(dest)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("mode",choices=["remove","split"])
    p.add_argument("uid",type=int,nargs="?",default=TARGET)
    a=p.parse_args()
    run(a.folder,a.mode,a.uid)
