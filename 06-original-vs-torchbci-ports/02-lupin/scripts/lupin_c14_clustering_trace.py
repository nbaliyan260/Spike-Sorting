"""Replay the previous clusterings and test seeding the pre-clustering peak selection."""
import argparse
from contextlib import ExitStack
from hashlib import sha256 as new_hash
from importlib import import_module
from importlib.metadata import version
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hpc_c14_ks4_baseline import save_report
from hpc_lupin_c14 import benchmark_inputs, worker, VERSIONS
from lupin_c14_shared_peaks import COUNT, MANIFEST, PEAK_HASH, REPLAY, compare_groups, read, sha256

PRIOR = Path("/l/users/nazish.baliyan/frontier_lab_lupin_shared_peaks_362383/shared-362489")
MODES = ("original_A", "original_B", "seeded_A", "seeded_B")


def digest(values):
    values = np.ascontiguousarray(values)
    return new_hash(memoryview(values).cast("B")).hexdigest()


def in_detection_order(values, indices):
    result = np.empty_like(values)
    result[indices] = values
    return result


def archive(study):
    reference = np.load(REPLAY/"A/native_peaks.npy")
    args = SimpleNamespace(manifest=MANIFEST, window="full")
    _, spec, window, raw, truth = benchmark_inputs(args)
    assert spec["dataset"] == "C14" and len(truth) == 5428
    assert sha256(raw) == window["sha256"] == read(REPLAY/"comparison.json")["archived"]["raw_sha256"]
    assert len(reference) == COUNT and sha256(REPLAY/"A/native_peaks.npy") == PEAK_HASH
    # Selection returns every detection sorted by its original sample. Lupin later
    # shifts sample_index in-place, so recover tied-row identities from the other
    # fields. Check those reconstructed rows against the independent archived labels.
    times = reference["sample_index"]
    assert np.all(reference["segment_index"] == 0)
    tie_fields = [k for k in reference.dtype.names if k not in ("sample_index", "segment_index")]
    def identity_order(peaks, samples):
        return np.lexsort(tuple(peaks[k] for k in tie_fields) + (samples,))
    source_order = identity_order(reference, times)
    duplicate = np.diff(times[source_order]) == 0
    for k in tie_fields:
        duplicate &= reference[k][source_order[1:]] == reference[k][source_order[:-1]]
    if duplicate.any():
        raise ValueError("Some archived detection identities are ambiguous")
    orders = []
    for side in ("A","B"):
        folder = PRIOR/side
        proof = read(folder/"verified.json")
        frozen = folder/"cluster_for_each_detection.npy"
        assert sha256(frozen) == proof["hashes"][frozen.name] and proof["input_sha256"] == PEAK_HASH
        native = folder/"sorter/sorter_output"
        shifted = np.load(native/"peaks.npy")
        target_order = identity_order(shifted,np.sort(times))
        order = np.empty_like(source_order)
        order[target_order] = source_order
        assert np.array_equal(np.sort(order),np.arange(COUNT))
        assert np.all(times[order][1:] >= times[order][:-1])
        for k in tie_fields:
            assert np.array_equal(shifted[k], reference[k][order])
        assert np.array_equal(in_detection_order(np.load(native/"clustering_label.npy"),order), np.load(frozen))
        np.save(study/("order_"+side+".npy"),order)
        orders.append(order)
    a,b = orders
    assert np.array_equal(times[a],times[b])
    mismatch = a != b
    _, counts = np.unique(times,return_counts=True)
    note = dict(source_job="362489", source_detections_job="362383", count=COUNT, source_sha256=PEAK_HASH,
                configuration_seed=42, selection_seed_in_original=None, identical_input_set=True,
                identical_sample_order=True, ambiguous_identities=0, tied_samples=int((counts>1).sum()),
                detections_at_tied_samples=int(counts[counts>1].sum()),
                differently_ordered_rows=int(mismatch.sum()), affected_sample_times=len(np.unique(times[a][mismatch])),
                historical_labels_verified=True)
    save_report(study/"archive.json",note)
    print(note,flush=True)


class ClusteringFinished(BaseException):
    """Stop before the downstream sorter changes the clustering outputs."""


def trial(study, mode):
    folder = study/mode
    folder.mkdir()
    side = mode[-1]
    original_order = mode.startswith("original")
    reference = np.load(REPLAY/"A/native_peaks.npy")
    assert len(reference)==COUNT and sha256(REPLAY/"A/native_peaks.npy")==PEAK_HASH
    assert {pkg:version(pkg) for pkg in VERSIONS} == VERSIONS
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.environ["SLURM_CPUS_PER_TASK"] == "4"
    assert os.environ["SLURMD_NODENAME"] == "ws-l1-008"
    sorter=import_module("spikeinterface.sorters.internal.lupin")
    detection=import_module("spikeinterface.sortingcomponents.peak_detection")
    selection=import_module("spikeinterface.sortingcomponents.peak_selection")
    main=import_module("spikeinterface.sortingcomponents.clustering.main")
    iso=import_module("spikeinterface.sortingcomponents.clustering.iterative_isosplit")
    svd=import_module("spikeinterface.sortingcomponents.waveforms.peak_svd")
    cache, select, fit_select = sorter.cache_preprocessing, selection.select_peaks, svd.select_peaks
    extract, waves = iso.extract_peaks_svd, svd.extract_waveform_at_max_channel
    split, templates = iso.split_clusters, iso.get_templates_from_peaks_and_svd
    merge, cluster = iso.merge_peak_labels_from_templates, main.find_clusters_from_peaks
    supplied = order = None
    trace = {}
    def check_cache(*args, **kwargs):
        recording, info = cache(*args,**kwargs)
        path,=Path(info["folder"]).glob("*.raw")
        trace["preprocessed_signal"]=sha256(path)
        assert trace["preprocessed_signal"]==read(REPLAY/"A/trace.json")["preprocessed_sha256"]
        return recording,info
    def provide(recording, **kwargs):
        nonlocal supplied
        assert supplied is None and kwargs["method"]=="matched_filtering"
        supplied=reference.copy()
        return supplied
    def select_rows(peaks,*args,**kwargs):
        nonlocal order
        if supplied is None or peaks is not supplied:
            return select(peaks,*args,**kwargs)
        assert order is None and kwargs.get("seed") is None and kwargs["n_peaks"]>=COUNT
        if original_order:
            order=np.load(study/("order_"+side+".npy"))
            chosen=peaks[order]
        else:
            chosen,order=select(peaks,*args,**dict(kwargs,seed=42,return_indices=True))
        assert np.array_equal(np.sort(order),np.arange(COUNT)) and np.array_equal(chosen,reference[order])
        trace["selection_order"]=digest(order)
        np.save(folder/"order.npy",order)
        return chosen
    def training(peaks,*args,**kwargs):
        assert kwargs["seed"]==42 and kwargs["n_peaks"]==5000
        result,idx=fit_select(peaks,*args,**dict(kwargs,return_indices=True))
        training_ids=order[idx]
        trace["training_id_order"]=digest(training_ids)
        np.save(folder/"training_ids.npy",training_ids)
        return result
    def capture_waves(*args,**kwargs):
        result=waves(*args,**kwargs)
        trace["training_waveforms"]=digest(result)
        return result
    def capture_features(*args,**kwargs):
        features,mask,model=extract(*args,**kwargs)
        trace["waveform_model"]=digest(model.components_)
        trace["feature_mask"]=digest(mask)
        # Hash features by original detection identity, ignoring differences
        # caused solely by moving a row to another position.
        inverse=np.argsort(order)
        h=new_hash()
        for start in range(0,len(inverse),8192):
            h.update(np.ascontiguousarray(features[inverse[start:start+8192]]))
        trace["waveform_features"]=h.hexdigest()
        return features,mask,model
    def save_labels(stage,labels):
        aligned=in_detection_order(np.asarray(labels),order)
        np.save(folder/(stage+".npy"),aligned)
        trace[stage]=digest(aligned)
    def capture_split(labels,*args,**kwargs):
        save_labels("channel_groups",labels)
        result=split(labels,*args,**kwargs)
        save_labels("recursive_split",result[0])
        return result
    def capture_templates(*args,**kwargs):
        result=templates(*args,**kwargs)
        trace["split_templates"]=digest(result[0].templates_array)
        return result
    def capture_merge(peaks, labels,*args,**kwargs):
        save_labels("after_template_cleaning",labels)
        result=merge(peaks,labels,*args,**kwargs)
        save_labels("after_merging",result[0])
        return result
    def capture_clustering(recording, peaks, **kwargs):
        assert kwargs["method"]=="iterative-isosplit" and kwargs["method_kwargs"]["seed"]==42
        assert np.array_equal(peaks,reference[order])
        noise=kwargs["method_kwargs"]["noise_levels"]
        assert np.array_equal(noise,np.load(REPLAY/"A/noise.npy"))
        result=cluster(recording,peaks,**kwargs)
        save_labels("final_clustering",result[1])
        raise ClusteringFinished

    with tempfile.TemporaryDirectory(prefix="lupin-clust-") as tmp, ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ,{"LUPIN_SORTER_SCRATCH":tmp}))
        for module,attr,fn in ((sorter,"cache_preprocessing",check_cache),(detection,"detect_peaks",provide),
                               (selection,"select_peaks",select_rows),(svd,"select_peaks",training),
                               (svd,"extract_waveform_at_max_channel",capture_waves),(iso,"extract_peaks_svd",capture_features),
                               (iso,"split_clusters",capture_split),(iso,"get_templates_from_peaks_and_svd",capture_templates),
                               (iso,"merge_peak_labels_from_templates",capture_merge),(main,"find_clusters_from_peaks",capture_clustering)):
            stack.enter_context(patch.object(module,attr,fn))
        dest=Path(tmp)/"original"
        try:
            worker(SimpleNamespace(window="full",seed=42,manifest=MANIFEST,output=dest))
        except ClusteringFinished:
            for f in ("parameters.json","input_mapping.json"):
                assert sha256(dest/f) == read(PRIOR/side/"verified.json")["hashes"][f]
        else:
            raise RuntimeError("Did not intercept the end of clustering")
    if original_order:
        trace["matches_previous_run"]=compare_groups(np.load(folder/"final_clustering.npy"),
                                                      np.load(PRIOR/side/"cluster_for_each_detection.npy"))
    save_report(folder/"trace.json",trace)
    print(mode,trace,flush=True)


def compare(study):
    report=dict(job=os.environ["SLURM_JOB_ID"],source=read(study/"archive.json"),seed=42,
                node=os.environ["SLURMD_NODENAME"],versions=VERSIONS,device="CPU",workers=4,
                intervention="Pass seed=42 only to the uniform selection immediately before clustering, then rerun clustering independently.")
    for case in ("original","seeded"):
        a,b=[study/(case+"_"+side) for side in ("A","B")]
        ta,tb=[read(f/"trace.json") for f in (a,b)]
        result=dict(equal={k:ta[k]==tb[k] for k in ta if k!="matches_previous_run"})
        ia,ib=[np.load(f/"training_ids.npy") for f in (a,b)]
        result["training"] = dict(A=len(ia),B=len(ib),common=len(np.intersect1d(ia,ib)))
        result["groups"]={stage:compare_groups(np.load(a/(stage+".npy")),np.load(b/(stage+".npy")))
                          for stage in ("channel_groups","recursive_split","after_template_cleaning","after_merging","final_clustering")}
        if case=="original":
            result["historical_reproduction"]={side:tr["matches_previous_run"] for side,tr in zip(("A","B"),(ta,tb))}
        report[case]=result
    save_report(study/"comparison.json",report)
    print({k:report[k]["groups"]["final_clustering"] for k in ("original","seeded")},flush=True)


if __name__=="__main__":
    stage,folder=sys.argv[1:]
    study=Path(folder)
    if stage=="archive":
        archive(study)
    elif stage=="compare":
        compare(study)
    elif stage in MODES:
        trial(study,stage)
    else:
        raise ValueError(stage)
