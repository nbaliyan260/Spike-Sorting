"""Trace two original Lupin CPU detector runs and replay their two sampled inputs."""
import argparse
from contextlib import ExitStack
from importlib import import_module
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from evaluate_spike_sorting import sha256
from hpc_c14_ks4_baseline import save_report
from hpc_lupin_c14 import benchmark_inputs, worker

ARCHIVE = Path("/l/users/nazish.baliyan/frontier_lab_lupin_cpu30_20261208/cpu-358378")
MANIFEST = Path("/home/nazish.baliyan/frontier_lab/benchmarks/c14/dataset.json")
CHANNELS = 374


def read(path):
    return json.loads(path.read_text())


def event_keys(peaks):
    assert np.all(peaks["segment_index"] == 0)
    channels = peaks["channel_index"].astype(np.int64)
    assert np.all((channels >= 0) & (channels < CHANNELS))
    return peaks["sample_index"].astype(np.int64) * CHANNELS + channels


def compare_events(a, b):
    # Count exact sample/channel matches, keeping any duplicate events.
    ka, kb = event_keys(a), event_keys(b)
    unique_a, count_a = np.unique(ka, return_counts=True)
    unique_b, count_b = np.unique(kb, return_counts=True)
    _, ia, ib = np.intersect1d(unique_a, unique_b, assume_unique=True, return_indices=True)
    shared = int(np.minimum(count_a[ia], count_b[ib]).sum())
    return dict(a=len(a), b=len(b), common=shared, only_a=len(a)-shared, only_b=len(b)-shared,
                identical_events=shared == len(a) == len(b), same_order=bool(np.array_equal(ka,kb)),
                all_fields_in_order=bool(np.array_equal(a,b)))


def archived(study):
    spec, window, raw, truth = benchmark_inputs(SimpleNamespace(manifest=MANIFEST, window="full"))[1:]
    assert spec["dataset"] == "C14" and len(truth) == 5428 and sha256(raw) == window["sha256"]
    data = []
    for number in (1, 2):
        folder = ARCHIVE / f"run-{number:02d}"
        trial = read(folder/"trial.json")
        assert trial["job"] == "358378" and trial["run"] == number
        assert trial["node"] == os.environ["SLURMD_NODENAME"]
        for name, digest in trial["hashes"].items():
            assert sha256(folder/name) == digest
        params = read(folder/"parameters.json")
        assert params["seed"] == 42 and params["job_kwargs"]["n_jobs"] == 4
        data.append(folder/"sorter/sorter_output")
    a,b = data
    result = dict(job="358378", runs=[1,2], raw_sha256=window["sha256"], frames=window["n_samples_per_channel"],
                  noise_equal=bool(np.array_equal(np.load(a/"noise_levels.npy"),np.load(b/"noise_levels.npy"))),
                  saved_detection=compare_events(np.load(a/"all_peaks.npy"),np.load(b/"all_peaks.npy")),
                  files=[sorted(p.name for p in folder.iterdir()) for folder in data])
    save_report(study/"archived.json",result)
    print("Saved trial checkpoints:",result["saved_detection"],flush=True)


class DetectionComplete(BaseException):
    """Exit the original worker immediately after its full-recording detection step."""


def traced_run(study, name):
    folder = study/name
    folder.mkdir()
    a = study/"A"
    detail = dict(job=os.environ["SLURM_JOB_ID"],node=os.environ["SLURMD_NODENAME"],
                  seed=42, allocated_cpus=4, versions={k:version(k) for k in ("spikeinterface","torch")})
    assert detail["versions"] == {"spikeinterface":"0.105.4","torch":"2.6.0+cpu"}
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.environ["SLURM_CPUS_PER_TASK"] == "4"
    sorter = import_module("spikeinterface.sorters.internal.lupin")
    tools = import_module("spikeinterface.sortingcomponents.tools")
    pipeline = import_module("spikeinterface.core.node_pipeline")
    detector = import_module("spikeinterface.sortingcomponents.peak_detection")
    matched = import_module("spikeinterface.sortingcomponents.peak_detection.matched_filtering")
    sampling = import_module("spikeinterface.core.time_series_tools")
    original_cache, original_whiten = sorter.cache_preprocessing, sorter.whiten
    original_learn, original_pipeline = tools.get_prototype_and_waveforms_from_recording, pipeline.run_node_pipeline
    original_detect, original_slices = detector.detect_peaks, sampling.get_random_sample_slices
    original_init = matched.MatchedFilteringPeakDetector.__init__
    learning_args = {}

    def cache(*args, **kwargs):
        recording, info = original_cache(*args, **kwargs)
        raw, = Path(info["folder"]).glob("*.raw")
        assert raw.stat().st_size == recording.get_num_samples()*CHANNELS*recording.get_dtype().itemsize
        detail["preprocessed_sha256"] = sha256(raw)
        return recording, info

    def whiten(*args, **kwargs):
        rec = original_whiten(*args, **kwargs)
        np.save(folder/"whitening.npy",rec._kwargs["W"])
        return rec

    def learn(recording, **kwargs):
        learning_args.update(kwargs)
        assert kwargs["seed"] == 42 and kwargs["n_peaks"] == 10000
        np.save(folder/"noise.npy",kwargs["noise_levels"])
        def capture(*args, **options):
            pool, waves = original_pipeline(*args, **options)
            assert options["skip_after_n_peaks"] == 10000 and options["job_name"] == "get protoype waveforms"
            np.save(folder/"planned_slices.npy",options["slices"])
            np.save(folder/"pool.npy",pool)
            np.save(folder/"pool_waves.npy",waves)
            return pool, waves
        with patch.object(pipeline,"run_node_pipeline",capture):
            proto,waves,examples = original_learn(recording, **kwargs)
        for label, array in (("prototype",proto),("selected",examples),("selected_waves",waves)):
            np.save(folder/(label+".npy"),array)
        return proto,waves,examples

    def relearn_on_a_examples(recording):
        # Reread A's contributing signal windows from B's independently prepared recording.
        a_pool = np.load(a/"pool.npy")
        wanted = event_keys(a_pool)
        plan = np.load(a/"planned_slices.npy")
        chunk_size = int(round(recording.sampling_frequency))
        contributing = np.unique(a_pool["sample_index"]//chunk_size)
        chosen = [tuple(map(int,s)) for s in plan if s[1]//chunk_size in contributing]
        assert all(start%chunk_size == 0 and stop-start <= chunk_size for _,start,stop in chosen)
        assert len(chosen) == len(contributing)
        def fixed_windows(*args, **options):
            options.update(slices=chosen,skip_after_n_peaks=None)
            pool,waves = original_pipeline(*args, **options)
            keys = event_keys(pool)
            assert len(np.unique(keys)) == len(keys) == len(wanted)
            order = np.argsort(keys)
            assert np.array_equal(keys[order],np.sort(wanted))
            index = order[np.searchsorted(keys[order],wanted)]
            assert np.array_equal(pool[index],a_pool)
            assert np.array_equal(waves[index],np.load(a/"pool_waves.npy"))
            detail["shared_training_windows"] = len(chosen)
            detail["restored_saved_example_order"] = not np.array_equal(keys,wanted)
            return pool[index],waves[index]
        with patch.object(pipeline,"run_node_pipeline",fixed_windows):
            proto,waves,examples = original_learn(recording,**learning_args)
        assert np.array_equal(waves,np.load(a/"selected_waves.npy"))
        assert np.array_equal(examples,np.load(a/"selected.npy")) and np.array_equal(proto,np.load(a/"prototype.npy"))
        return proto

    def detect(recording, **kwargs):
        assert kwargs["method"] == "matched_filtering"
        def execute(label, proto, slices_file=None):
            def slices(*args, **options):
                assert options.get("seed") is None
                spans = original_slices(*args,**options) if slices_file is None else np.load(slices_file).tolist()
                assert len(spans)==5
                np.save(folder/(label+"_calibration.npy"),spans)
                return spans
            def init(self,*args,**options):
                original_init(self,*args,**options)
                np.save(folder/(label+"_thresholds.npy"),self.abs_thresholds)
            params = dict(kwargs["method_kwargs"],prototype=proto)
            with patch.object(sampling,"get_random_sample_slices",slices), patch.object(matched.MatchedFilteringPeakDetector,"__init__",init):
                peaks = original_detect(recording,**dict(kwargs,method_kwargs=params))
            assert (folder/(label+"_calibration.npy")).is_file()
            np.save(folder/(label+"_peaks.npy"),peaks)
            print(name,label,len(peaks),flush=True)
        native = kwargs["method_kwargs"]["prototype"]
        execute("native",native)
        if name=="B":
            shared = relearn_on_a_examples(recording)
            execute("shared_training_only",shared,folder/"native_calibration.npy")
            execute("shared_calibration_only",native,a/"native_calibration.npy")
            execute("both_shared",shared,a/"native_calibration.npy")
        raise DetectionComplete

    with tempfile.TemporaryDirectory(prefix="lupin-det-") as tmp, ExitStack() as stack:
        out = Path(tmp)/"original"
        stack.enter_context(patch.dict(os.environ,{"LUPIN_SORTER_SCRATCH":tmp}))
        for module, attr, replacement in [(sorter,"whiten",whiten),(sorter,"cache_preprocessing",cache),
                                         (tools,"get_prototype_and_waveforms_from_recording",learn),
                                         (detector,"detect_peaks",detect)]:
            stack.enter_context(patch.object(module,attr,replacement))
        try:
            worker(SimpleNamespace(window="full",manifest=MANIFEST,seed=42,output=out))
        except DetectionComplete:
            for n in (1,2):
                source=ARCHIVE/f"run-{n:02d}"
                for filename in ("parameters.json","input_mapping.json"):
                    assert sha256(source/filename)==sha256(out/filename)
                orig_noise = np.load(source/"sorter/sorter_output/noise_levels.npy")
                assert np.array_equal(np.load(folder/"noise.npy"),orig_noise)
        else:
            raise RuntimeError("Original detector hook did not execute")
    save_report(folder/"trace.json",detail)


def summarize(study):
    a,b = study/"A",study/"B"
    details = [read(p/"trace.json") for p in (a,b)]
    result = dict(archived=read(study/"archived.json"), traces=details)
    def same(left,right):
        return bool(np.array_equal(np.load(left),np.load(right)))
    names = ("whitening","noise","planned_slices","pool","pool_waves","selected","selected_waves","prototype",
             "native_calibration","native_thresholds")
    result["stage_equal"] = {name:same(a/(name+".npy"),b/(name+".npy")) for name in names}
    result["preprocessed_signal_equal"] = details[0]["preprocessed_sha256"]==details[1]["preprocessed_sha256"]
    result["training_pool"] = compare_events(np.load(a/"pool.npy"),np.load(b/"pool.npy"))
    result["selected_examples"] = compare_events(np.load(a/"selected.npy"),np.load(b/"selected.npy"))
    result["calibration_samples"] = [np.load(p/"native_calibration.npy").tolist() for p in (a,b)]
    reference=np.load(a/"native_peaks.npy")
    result["full_detection_vs_A"]={}
    for label in ("native","shared_training_only","shared_calibration_only","both_shared"):
        test=np.load(b/(label+"_peaks.npy"))
        result["full_detection_vs_A"][label]=compare_events(reference,test)
        result["full_detection_vs_A"][label]["thresholds_equal"]=same(a/"native_thresholds.npy",b/(label+"_thresholds.npy"))
    result["scope"]="Original CPU Lupin detection on full C14. The archived runs did not save their training examples or calibration chunks. A and B are fresh instrumented runs using the archived settings and inputs. Candidate detections precede clustering and template matching."
    save_report(study/"comparison.json",result)
    print(json.dumps(result["full_detection_vs_A"],indent=2),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("archived","A","B","summarize"))
    parser.add_argument("study",type=Path)
    args=parser.parse_args()
    if args.action=="archived":
        archived(args.study)
    elif args.action=="summarize":
        summarize(args.study)
    else:
        traced_run(args.study,args.action)
