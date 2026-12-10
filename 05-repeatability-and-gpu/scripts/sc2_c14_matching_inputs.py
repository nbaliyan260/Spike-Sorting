"""Full C14 checkpoints and independent matcher replays for the archived CPU port."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace

import numpy as np
import spikeinterface as si
import torch

from evaluate_spike_sorting import sha256
from hpc_c14_ks4_baseline import save_report
from hpc_herdingspikes_c14 import make_recording
from hpc_spykingcircus2_seeded_parallel_c14 import c14_inputs, worker
from trace_sc2_c14_seed42 import observe


ARCHIVE = Path.home() / 'frontier_lab_sc2_port/full-raw-pair-325127'
PORT_SIGNAL = ARCHIVE / "run-1/work/corrected.bin"
CONTROL = Path.home() / 'frontier_lab_sc2_stage_accuracy_20261208/deterministic'
TRACE = Path.home() / 'frontier_lab_sc2_stage_trace_20261208/deterministic-1/stages.jsonl'


def read(path):
    return json.loads(path.read_text())


def bank_file(path, bank):
    np.savez(path, values=bank.templates_array, mask=bank.sparsity.mask, ids=bank.unit_ids,
             channels=bank.channel_ids, nbefore=bank.nbefore, fs=bank.sampling_frequency,
             is_in_uV=bank.is_in_uV)


def cluster_file(path, peaks, labels):
    if peaks.shape != labels.shape or np.any(peaks["segment_index"] != 0):
        raise ValueError("Cluster inputs must be aligned single-segment events")
    np.savez(path, times=peaks["sample_index"], channels=peaks["channel_index"], labels=labels)


def signal_comparison(folder, recording):
    frames, channels = recording.get_num_frames(), recording.get_num_channels()
    if PORT_SIGNAL.stat().st_size != frames*channels*4:
        raise ValueError("Port corrected signal length differs from reference")
    old = np.memmap(PORT_SIGNAL, mode="r", dtype="<f4", shape=(frames, channels))
    original_hash, port_hash = hashlib.sha256(), hashlib.sha256()
    different = 0
    squared_error = squared_reference = maximum = 0.
    with (folder/"signal.bin").open("wb") as out:
        for start in range(0, frames, 30000):
            end = min(start+30000, frames)
            a = np.ascontiguousarray(recording.get_traces(start_frame=start, end_frame=end))
            b = old[start:end]
            if a.dtype != np.dtype("<f4") or not (np.isfinite(a).all() and np.isfinite(b).all()):
                raise ValueError("Unexpected corrected signal dtype or nonfinite values")
            original_hash.update(memoryview(a).cast("B"))
            port_hash.update(memoryview(b).cast("B"))
            a.tofile(out)
            diff = np.subtract(a, b, dtype=np.float64)
            different += np.count_nonzero(diff)
            maximum = max(maximum, float(np.max(np.abs(diff))))
            squared_error += float(np.einsum("ij,ij->",diff,diff))
            squared_reference += float(np.einsum("ij,ij->",a,a,dtype=np.float64))
    n = frames*channels
    return dict(frames=int(frames), channels=int(channels), values=int(n), different_values=int(different),
                maximum_absolute_difference=maximum, rms_difference=(squared_error/n)**.5,
                reference_rms=(squared_reference/n)**.5, relative_rms_difference=(squared_error/squared_reference)**.5,
                corrected_reference_sha256=original_hash.hexdigest(), corrected_port_sha256=port_hash.hexdigest())


def capture_reference(folder, scratch):
    import spikeinterface.sortingcomponents.clustering as cluster
    import spikeinterface.sortingcomponents.matching as matching
    expected = [json.loads(line) for line in TRACE.read_text().splitlines()]
    def clustered(args, kwargs, result):
        cluster_file(folder/"clusters.npz",args[1],result[1])
    def matched(args, kwargs, spikes):
        recording, bank = args[:2]
        bank_file(folder/"bank.npz",bank)
        np.save(folder/"native.npy",spikes)
        report = signal_comparison(folder,recording)
        if report["corrected_reference_sha256"] != next(r["sha256"] for r in expected if r["stage"]=="preprocessed signal"):
            raise ValueError("Reference corrected signal does not reproduce the independent control")
        bank_digest = hashlib.sha256(np.ascontiguousarray(bank.templates_array).tobytes()).hexdigest()
        if bank_digest != next(r["templates"]["sha256"] for r in expected if r["stage"]=="template matching"):
            raise ValueError("Reference bank differs from the independent full-C14 trace")
        save_report(folder/"signals.json",report)
    observe(cluster,"find_clusters_from_peaks",clustered)
    observe(matching,"find_spikes_from_templates",matched)
    out=scratch/"sort"
    worker(SimpleNamespace(window="full", seed=42, output=out))
    hashes=read(CONTROL/"provenance.json")["export_hashes"]
    if not all(sha256(out/name)==digest for name,digest in hashes.items()):
        raise ValueError("Original final export failed to reproduce the deterministic C14 cohort")
    return hashes


def capture_port(folder, scratch, raw):
    import torchbci.spykingcircus2.sorter as sorter
    report = read(ARCHIVE/"report.json")
    for name,digest in report["source_sha256"].items():
        if sha256(Path(sorter.__file__).parent/name) != digest:
            raise ValueError(f"Archived port source mismatch: {name}")
    def clustered(args,kwargs,c):
        cluster_file(folder/"clusters.npz",args[2][c.selected_indices],c.peak_labels)
    def bank_ready(args,kwargs,bank):
        bank_file(folder/"bank.npz",bank)
    def matched(args,kwargs,spikes):
        np.save(folder/"native.npy",spikes)
    observe(sorter.IterativeHDBSCAN,"forward",clustered)
    observe(sorter,"matching_templates",bank_ready)
    observe(sorter.OrthogonalMatchingPursuit,"match_recording",matched)
    torch.set_num_threads(1)
    work=scratch/"work"
    sorting=sorter.run_spykingcircus2(raw,work,seed=42,n_jobs=4,mp_context="fork").sorting
    corrected=sha256(work/"corrected.bin")
    if corrected != sha256(PORT_SIGNAL):
        raise ValueError("Port's corrected signal did not reproduce archived full-C14 bytes")
    run=report["runs"][0]
    with np.load(ARCHIVE/"run-1/native.npz", allow_pickle=False) as old:
        if (sha256(ARCHIVE/"run-1/native.npz")!=run["native.npz_sha256"]
                or not np.array_equal(sorting.unit_ids,old["unit_ids"])
                or not np.array_equal(sorting.to_spike_vector(),old["spikes"])):
            raise ValueError("Port final output did not reproduce archived run")
    return dict(corrected_sha256=corrected, archived_native_sha256=run["native.npz_sha256"])


def replay(study, engine, signal, shapes, raw):
    from spikeinterface.sortingcomponents.matching import find_spikes_from_templates
    from spikeinterface.core import BinaryRecordingExtractor, Templates
    from torchbci.spykingcircus2 import OrthogonalMatchingPursuit
    path=PORT_SIGNAL if signal=="port" else study/"reference/signal.bin"
    verified=read(study/"reference/signals.json")
    if sha256(path)!=verified["corrected_"+signal+"_sha256"]:
        raise ValueError("Replay signal differs from the measured input")
    recording=BinaryRecordingExtractor(file_paths=[path], dtype="float32", sampling_frequency=raw.sampling_frequency,
                                       num_channels=raw.get_num_channels(),channel_ids=raw.channel_ids)
    raw.copy_metadata(recording)
    bank_path=study/shapes/"bank.npz"
    if sha256(bank_path)!=read(study/shapes/"complete.json")["bank_sha256"]:
        raise ValueError("Replay bank checksum mismatch")
    with np.load(bank_path) as d:
        bank=Templates(templates_array=d["values"], sparsity_mask=d["mask"], unit_ids=d["ids"], channel_ids=d["channels"],
                       nbefore=int(d["nbefore"]), sampling_frequency=float(d["fs"]), is_in_uV=bool(d["is_in_uV"]),
                       probe=recording.get_probe())
    if not np.array_equal(bank.channel_ids,recording.channel_ids):
        raise ValueError("Mismatch in electrode order")
    if engine=="reference":
        jobs=dict(n_jobs=4,chunk_duration="1s",max_threads_per_worker=1,mp_context="fork",progress_bar=False)
        spikes=find_spikes_from_templates(recording,bank,"circus-omp",method_kwargs={"shared_memory":False},job_kwargs=jobs)
    else:
        torch.set_num_threads(1)
        block=OrthogonalMatchingPursuit(recording,bank)
        block.enable_runtime_measure(False)
        spikes=block.match_recording(recording,int(recording.sampling_frequency))
    label=f"{engine}_on_{signal}_signal_{shapes}_bank"
    dest=study/(label+".npy")
    np.save(dest,spikes)
    save_report(study/(label+".json"),dict(events=len(spikes),sha256=sha256(dest),job=os.environ["SLURM_JOB_ID"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("action",choices=["capture","replay"])
    p.add_argument("engine",choices=["reference","port"])
    p.add_argument("inputs",nargs="*",choices=None)
    args=p.parse_args()
    if si.__version__!="0.105.4" or torch.__version__!="2.6.0+cpu" or os.environ["SLURM_CPUS_PER_TASK"]!="4":
        raise ValueError("Expected pinned CPU environment and four workers")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    spec,window,raw_path,_=c14_inputs("full")
    raw,_=make_recording(spec,window,raw_path)
    if args.action=="replay":
        if len(args.inputs)!=2 or not set(args.inputs)<={"reference","port"}:
            raise ValueError("Expected signal source and bank source")
        replay(args.study,args.engine,*args.inputs,raw)
        return
    if args.inputs or sha256(raw_path)!=window["sha256"] or read(ARCHIVE/"report.json")["input_sha256"]!=window["sha256"]:
        raise ValueError("Capture requires the known full-C14 raw input")
    folder=args.study/args.engine
    folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sc2-input-check-") as scratch:
        if args.engine=="reference":
            hashes=capture_reference(folder,Path(scratch))
        else:
            hashes=capture_port(folder,Path(scratch),raw)
    save_report(folder/"complete.json",dict(raw_sha256=window["sha256"],bank_sha256=sha256(folder/"bank.npz"),
                cluster_sha256=sha256(folder/"clusters.npz"), native_spikes_sha256=sha256(folder/"native.npy"),
                validated_against_archive=hashes, job=os.environ["SLURM_JOB_ID"]))


if __name__=="__main__":
    main()
