#!/usr/bin/env python3
"""C14 Klusta reference benchmark with explicitly recorded spatial grouping."""
import argparse
from importlib.metadata import version
import json, os, platform, random, socket, subprocess, sys, time
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from evaluate_spike_sorting import load_run, repeatability, sha256
from hpc_c14_ks4_baseline import paired_accuracy, save_report
from hpc_herdingspikes_c14 import c14_inputs
ROOT=Path(__file__).resolve().parents[1]
VERSIONS={"klusta":"3.0.16", "klustakwik2":"0.2.7"}
PRESET_SOURCE = {
    'repository': 'https://github.com/SpikeInterface/spikeinterface',
    'commit': '49a72b9cfb541e1b20dc16df141e714a61f6a4ad',
    'files': ['src/spikeinterface/sorters/external/klusta.py',
              'src/spikeinterface/sorters/external/klusta_config_default.prm'],
    'note': 'Detection/clustering preset from the pinned integration; custom explicit spatial grouping and CPU count.',
}

def reference_parameters(detection_defaults, clustering_defaults, cpus):
    detection=dict(detection_defaults)
    detection.update(chunk_size_seconds=3, threshold_strong_std_factor=5,
                     threshold_weak_std_factor=2, detect_spikes='negative',
                     extract_s_before=16, extract_s_after=32,
                     n_features_per_channel=3, pca_n_waveforms_max=10000)
    clustering=dict(clustering_defaults)
    clustering.update(num_starting_clusters=50, num_cpus=cpus)
    return detection,clustering

def build_probe_groups(m):
    ids=m['chanMap0ind'].ravel().astype(int); connected=m['connected'].ravel().astype(bool)
    xy=np.c_[m['xcoords'].ravel(),m['ycoords'].ravel()].astype(np.float64); shanks=m['shankInd'].ravel()
    assert len(np.unique(ids))==384 and np.array_equal(np.sort(ids),np.arange(384))
    assert connected.sum()==374 and np.isfinite(xy).all()
    groups={}; mapping=[]
    for shank in np.unique(shanks[connected]):
        indices=np.flatnonzero(connected & (shanks==shank))
        indices=indices[np.lexsort((xy[indices,0],xy[indices,1]))]
        for start in range(0,len(indices),64):
            ind=indices[start:start+64]; channels=ids[ind].tolist()
            edges=[(int(ids[a]),int(ids[b])) for j,a in enumerate(ind) for b in ind[j+1:]
                   if np.linalg.norm(xy[a]-xy[b])<=100]
            # Reject disconnected geometry before running the upstream sorter.
            neighbors={channel:set() for channel in channels}
            for a,b in edges:
                neighbors[a].add(b); neighbors[b].add(a)
            visited=set(); stack=[channels[0]]
            while stack:
                channel=stack.pop()
                if channel in visited: continue
                visited.add(channel); stack.extend(neighbors[channel]-visited)
            if visited!=set(channels):
                raise ValueError('Probe graph is disconnected within a spatial group')
            groups[len(groups)]={'channels':channels,'graph':edges,
                'geometry':{int(ids[a]):xy[a].tolist() for a in ind}}
            mapping.extend(channels)
    assert sorted(mapping)==sorted(ids[connected].tolist()) and len(set(mapping))==374
    return groups

def worker(args):
    import h5py
    from klusta.launch import klusta
    from klusta import add_default_handler
    add_default_handler("INFO")
    from klusta.traces.default_settings import spikedetekt
    from klustakwik2.default_parameters import default_parameters
    spec,window,raw,_=c14_inputs(args.window)
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    random.seed(args.seed); np.random.seed(args.seed)
    m=loadmat(ROOT/spec['probe_file'])
    groups=build_probe_groups(m)
    probe=out/'probe.prb';probe.write_text('channel_groups = '+repr(groups)+'\n')
    detection,clustering=reference_parameters(spikedetekt,default_parameters,int(os.environ['SLURM_CPUS_PER_TASK']))
    params={'detection':detection,'clustering':clustering,'seed':args.seed,
        'preset_source':PRESET_SOURCE,
        'grouping':'Non-overlapping depth-ordered groups <=64 within each shank; all 374 connected channels included',
        'adjacency_radius_um':100,'coordinate_arithmetic':'float64; connected graph validated per group','groups':groups,'noise_policy':'Exclude KlustaKwik2 noise cluster 0; retain MUA and uncurated clusters',
        'boundary_note':'No cross-group merging; grouping can split units near boundaries. This is an explicit configuration, not a joint 374-channel sorter.'}
    save_report(out/'parameters.json',params)
    raw_dat=out/'recording.dat'; raw_dat.symlink_to(raw)
    prm=out/'recording.prm'
    prm.write_text('experiment_name = "recording"\nprb_file = '+repr(str(probe))+'\ntraces = '+repr(dict(raw_data_files=[str(raw_dat)],sample_rate=30000,n_channels=384,dtype='int16'))+'\nspikedetekt = '+repr(detection)+'\nklustakwik2 = '+repr({key:clustering[key] for key in ('num_cpus','num_starting_clusters')})+'\n')
    klusta(str(prm),output_dir=str(out))
    times=[];labels=[];unit_map={};next_id=0
    with h5py.File(out/'recording.kwik','r') as f:
        for group in sorted(f['channel_groups'],key=int):
            base=f['channel_groups'][group]
            t=np.asarray(base['spikes/time_samples']);cl=np.asarray(base['spikes/clusters/main'])
            assert t.shape==cl.shape and np.isfinite(t).all() and (t==np.rint(t)).all()
            assert (t>=0).all() and (t<window['n_samples_per_channel']).all()
            for unit in np.unique(cl):
                if unit==0: continue
                mask=cl==unit; times.append(t[mask].astype(np.int64));labels.append(np.full(mask.sum(),next_id,dtype=np.int64))
                unit_map[str(next_id)]={'group':int(group),'original_cluster':int(unit)};next_id+=1
    if not times: raise ValueError('No non-noise spikes')
    t=np.concatenate(times);cl=np.concatenate(labels);order=np.argsort(t,kind='stable')
    np.save(out/'spike_times.npy',t[order]);np.save(out/'spike_clusters.npy',cl[order])
    save_report(out/'unit_id_mapping.json',unit_map)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", choices=("first30s", "full"))
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    installed = {name: version(name) for name in VERSIONS}
    if installed != VERSIONS:
        raise SystemExit(f"Expected pinned reference versions {VERSIONS}, got {installed}")
    if args.worker:
        if args.output is None:
            parser.error("--worker requires --output")
        worker(args)
        return
    if args.runs not in (1, 2):
        parser.error("Use one initial run or two independent repeatability runs")
    spec, window, raw, gt = c14_inputs(args.window)
    protocol = json.loads((ROOT / "benchmarks/ks4/confirmed_protocol.json").read_text())
    digest = sha256(raw)
    if window.get("sha256") and digest != window["sha256"]:
        raise ValueError("C14 recording checksum mismatch")
    job = os.environ["SLURM_JOB_ID"]
    out = ROOT / "results" / f"c14_{args.window}_klusta_{job}"
    out.mkdir(parents=True, exist_ok=False)
    report_file = out / "benchmark.json"
    tolerance_ms = protocol["accuracy"]["tolerance_ms"]
    tolerance = round(spec["sampling_frequency_hz"] * tolerance_ms / 1000)
    report = {
        "algorithm": "Klusta", "implementation": "upstream Klusta/SpikeDetekt and KlustaKwik2; fixed spatial groups of at most 64 connected channels",
        "versions": installed, "source_url": "https://github.com/kwikteam/klusta",
        "dataset": "C14", "window": args.window, "scope": window["purpose"],
        "duration_seconds": window["n_samples_per_channel"] / spec["sampling_frequency_hz"],
        "sampling_frequency_hz": spec["sampling_frequency_hz"], "raw_sha256": digest,
        "metadata_sha256": spec["metadata_sha256"], "n_raw_channels": spec["n_channels"],
        "n_connected_channels": spec["connected_channels"], "ground_truth_count": len(gt),
        "ground_truth_clock": spec["ground_truth_clock"], "accuracy_tolerance_ms": tolerance_ms,
        "accuracy_tolerance_samples": tolerance,
        "accuracy_scope": "Best cluster against C14's one labelled neuron; other clusters are unlabelled",
        "seed": args.seed, "seed_scope": "Python and NumPy globals reset in each independent worker; no claim that every upstream RNG is controlled",
        "job_id": job, "node": socket.gethostname(), "compute": "CPU", "python": platform.python_version(),
        "allocated_cpus": os.environ["SLURM_CPUS_PER_TASK"],
        "timing_scope": "Independent worker process wall time including imports, input/probe setup, upstream sorting and saving; excludes scoring and raw checksumming. Diagnostic, not a repeated timing study.",
        "runner_sha256": sha256(__file__), "evaluator_sha256": sha256(ROOT / "scripts/evaluate_spike_sorting.py"),
        "preset_source": PRESET_SOURCE,
        "status": "running", "runs": [],
    }
    save_report(report_file, report)
    loaded = []
    try:
        for i in range(1, args.runs + 1):
            run_dir = out / f"run-{i}"
            command = [sys.executable, str(Path(__file__).resolve()), args.window,
                       "--worker", "--seed", str(args.seed), "--output", str(run_dir)]
            started = time.perf_counter()
            proc = subprocess.run(command, cwd=ROOT, check=False)
            item = {"command": command, "exit_code": proc.returncode,
                    "process_seconds": time.perf_counter() - started}
            report["runs"].append(item)
            save_report(report_file, report)
            if proc.returncode:
                raise RuntimeError(f"Klusta worker {i} failed with exit code {proc.returncode}")
            times, labels, units = load_run(run_dir, window["n_samples_per_channel"])
            item.update(paired_accuracy=paired_accuracy(gt, units, tolerance),
                        spike_times_sha256=sha256(run_dir / "spike_times.npy"),
                        spike_clusters_sha256=sha256(run_dir / "spike_clusters.npy"),
                        parameters=json.loads((run_dir / "parameters.json").read_text()))
            loaded.append((times, labels, units))
            save_report(report_file, report)
        if len(loaded) == 2:
            a, b = loaded
            settings = protocol["unchanged_working_settings"]
            identical = np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
            if identical and len(a[0]):
                agreement = {"defined": True, "reproducibility_score": 1.0,
                             "R_units": 1.0, "R_F1": 1.0, "R_spikes": 1.0,
                             "tolerance_samples": settings["repeatability_tolerance_samples"],
                             "good_unit_f1_strictly_greater_than": settings["unit_match_f1_threshold_strict"]}
            else:
                agreement = repeatability(a[2], b[2], settings["repeatability_tolerance_samples"],
                                          settings["unit_match_f1_threshold_strict"])
            report["repeatability"] = {**agreement, "exact_spike_times": bool(np.array_equal(a[0], b[0])),
                                      "exact_labels": bool(np.array_equal(a[1], b[1]))}
        report["raw_unchanged"] = sha256(raw) == digest
        if not report["raw_unchanged"]:
            raise RuntimeError("Source recording checksum changed")
        report["status"] = "completed"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        save_report(report_file, report)
        raise
    save_report(report_file, report)
    print(f"Klusta C14 result: {report_file}", flush=True)


if __name__ == "__main__":
    main()
