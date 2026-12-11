"""Do two independent full-C14 Lupin CPU sorts with the verified detector output."""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256 as digest
from importlib import import_module
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment

from compare_lupin_port import agreement
from evaluate_spike_sorting import load_run, sha256
from hpc_c14_ks4_baseline import paired_accuracy, save_report
from hpc_lupin_c14 import benchmark_inputs, worker, VERSIONS
from verify_c14_benchmark import independent_best_cluster
from verify_tridesclous2_export import verify_run

REPLAY = Path("/l/users/nazish.baliyan/frontier_lab_lupin_detection_replay_358378/replay-362383")
FILES = {"A":"A/native_peaks.npy", "B":"B/both_shared_peaks.npy"}
PEAK_HASH = "bcfb9a21a0054f4eafaeab8d92e06a9b48d7f3a27b98092a3e72cacd048e53df"
MANIFEST = Path("/home/nazish.baliyan/frontier_lab/benchmarks/c14/dataset.json")
COUNT = 726451


def read(path):
    return json.loads(path.read_text())


def run(study, name):
    dest = study/name
    args = SimpleNamespace(window="full", seed=42, manifest=MANIFEST, output=dest)
    _, spec, window, raw, truth = benchmark_inputs(args)
    replay = read(REPLAY/"comparison.json")
    source = REPLAY/FILES[name]
    assert sha256(source) == PEAK_HASH and replay["full_detection_vs_A"]["both_shared"]["all_fields_in_order"]
    assert {k:version(k) for k in VERSIONS} == VERSIONS
    assert spec["dataset"]=="C14" and len(truth)==5428 and os.environ["SLURM_CPUS_PER_TASK"]=="4"
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and os.environ["SLURMD_NODENAME"]=="ws-l1-008"
    assert sha256(raw)==window["sha256"]==replay["archived"]["raw_sha256"]
    reference=np.load(source,allow_pickle=False)
    assert len(reference)==COUNT
    sorter=import_module("spikeinterface.sorters.internal.lupin")
    detect=import_module("spikeinterface.sortingcomponents.peak_detection")
    select=import_module("spikeinterface.sortingcomponents.peak_selection")
    orig_select,orig_cache=select.select_peaks,sorter.cache_preprocessing
    supplied=None
    idx=None
    prep_hash=None

    def cache(*args, **kwargs):
        nonlocal prep_hash
        recording,info=orig_cache(*args,**kwargs)
        path,=Path(info["folder"]).glob("*.raw")
        prep_hash=sha256(path)
        assert prep_hash==replay["traces"][0]["preprocessed_sha256"]
        return recording,info

    def fixed_detections(recording, **kwargs):
        nonlocal supplied
        assert supplied is None and kwargs["method"]=="matched_filtering"
        assert recording.get_num_samples()==window["n_samples_per_channel"] and recording.get_num_channels()==374
        supplied=reference.copy()
        return supplied

    def select_with_indices(peaks, *args, **kwargs):
        nonlocal idx
        if supplied is None or peaks is not supplied:
            return orig_select(peaks,*args,**kwargs)
        assert idx is None and not kwargs.get("return_indices",False)
        chosen,idx=orig_select(peaks,*args,**dict(kwargs,return_indices=True))
        assert np.array_equal(chosen,reference[idx])
        return chosen

    with tempfile.TemporaryDirectory(prefix="lupin-group-") as tmp, ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ,{"LUPIN_SORTER_SCRATCH":tmp}))
        stack.enter_context(patch.object(sorter,"cache_preprocessing",cache))
        stack.enter_context(patch.object(detect,"detect_peaks",fixed_detections))
        stack.enter_context(patch.object(select,"select_peaks",select_with_indices))
        worker(args)
        native=Path(tmp)/"full"/name/"sorter/sorter_output"
        assert supplied is not None and idx is not None and prep_hash is not None
        assert np.array_equal(np.load(native/"all_peaks.npy"),reference)
        assert np.array_equal(np.load(native/"noise_levels.npy"),np.load(REPLAY/"A/noise.npy"))
        labels=np.load(native/"clustering_label.npy")
        assert labels.shape==idx.shape and np.array_equal(np.sort(idx),np.arange(COUNT))
        aligned=np.empty(COUNT,dtype=labels.dtype)
        aligned[idx]=labels
        np.save(dest/"cluster_for_each_detection.npy",aligned)
        saved=dest/"sorter/sorter_output"
        saved.mkdir(parents=True)
        for f in ("sorting","sorting_pre_peeler","templates.zarr","spikes.npy","peaks.npy","clustering_label.npy"):
            shutil.move(str(native/f),str(saved/f))
        proof=verify_run(dest)
    times,labels,units=load_run(dest,window["n_samples_per_channel"])
    acc=paired_accuracy(truth,units,30)
    check=independent_best_cluster(truth,times,labels,30)
    assert all(acc[k]==v for k,v in check.items())
    assert acc["tp"]+acc["fn"]==5428 and np.isclose(acc["accuracy"],acc["tp"]/(5428+acc["fp"]))
    hashes={f:sha256(dest/f) for f in ("input_mapping.json","parameters.json","cluster_for_each_detection.npy",
                                              "spike_times.npy","spike_clusters.npy","unit_id_mapping.json")}
    reference_run=REPLAY.parents[1]/"frontier_lab_lupin_cpu30_20261208/cpu-358378/run-01"
    for f in ("parameters.json","input_mapping.json"):
        assert hashes[f]==sha256(reference_run/f)
    result=dict(run=name,job=os.environ["SLURM_JOB_ID"],source=str(source),input_sha256=PEAK_HASH,
                raw_sha256=window["sha256"],preprocessed_sha256=prep_hash,frames=window["n_samples_per_channel"],
                detections_used=len(idx),accuracy=acc,hashes=hashes,export=proof)
    save_report(dest/"verified.json",result)
    print(name,acc,flush=True)


def compare_groups(a,b):
    # Use detection row identities before time shifts or template matching.
    # Optimize a one-to-one pairing so renamed clusters count as the same group.
    assigned_a,assigned_b=a>=0,b>=0
    ua=np.unique(a[assigned_a])
    ub=np.unique(b[assigned_b])
    both=assigned_a & assigned_b
    counts=np.zeros((len(ua),len(ub)),dtype=np.int64)
    np.add.at(counts,(np.searchsorted(ua,a[both]),np.searchsorted(ub,b[both])),1)
    rows,cols=linear_sum_assignment(counts,maximize=True)
    matched=int(counts[rows,cols].sum())
    rejected=int(np.count_nonzero(~assigned_a & ~assigned_b))
    return dict(detections=len(a),groups_A=len(ua),groups_B=len(ub),assigned_both=int(both.sum()),
                unassigned_both=rejected,assigned_A_only=int((assigned_a & ~assigned_b).sum()),
                assigned_B_only=int((assigned_b & ~assigned_a).sum()),same_matched_group=matched,
                assigned_both_different_matched_group=int(both.sum())-matched,
                different_assignment_or_rejection=len(a)-matched-rejected,
                identical_up_to_renaming=matched+rejected==len(a),raw_labels_identical=bool(np.array_equal(a,b)))


def compare(study):
    records=[read(study/name/"verified.json") for name in FILES]
    outputs=[]
    assignments=[]
    for name,record in zip(FILES,records):
        folder=study/name
        assert record["detections_used"]==COUNT and record["input_sha256"]==PEAK_HASH
        for path,value in record["hashes"].items():
            assert sha256(folder/path)==value
        outputs.append(load_run(folder,record["frames"]))
        assignments.append(np.load(folder/"cluster_for_each_detection.npy"))
    a,b=outputs
    def final_groups(units):
        return Counter(digest(np.sort(t).astype("<i8").tobytes()).hexdigest() for t in units.values())
    final=dict(identical_up_to_renaming=final_groups(a[2])==final_groups(b[2]),
               identical_times=bool(np.array_equal(np.sort(a[0]),np.sort(b[0]))),**agreement(a,b))
    report=dict(sorter="Original SpikeInterface Lupin",version=VERSIONS,recording="full C14",known_spikes=5428,
                accuracy_tolerance_samples=30,seed=42,device="CPU",workers=4,node=os.environ["SLURMD_NODENAME"],
                source_job="362383",runs=records,clustering=compare_groups(*assignments),final=final)
    save_report(study/"comparison.json",report)
    print(report["clustering"],report["final"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["A","B","compare"])
    parser.add_argument("study",type=Path)
    args=parser.parse_args()
    if args.action=="compare":
        compare(args.study)
    else:
        run(args.study,args.action)
