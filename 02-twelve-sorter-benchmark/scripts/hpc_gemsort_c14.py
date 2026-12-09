"""C14 adapter for the published GEMsort Neuropixels notebook (CPU)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy import signal, spatial, stats
from scipy.io import loadmat

from evaluate_spike_sorting import load_run, repeatability, sha256
from hpc_c14_ks4_baseline import paired_accuracy, save_report
from hpc_tridesclous2_c14 import ROOT, c14_inputs

REPO = ROOT / "repos/gemsort"
REVISION = "3ace6a09dda5374872f44f489a50ccb1c9748141"
EXAMPLE = REPO / "Sorting_Neuropixels_data"
NOTEBOOK = EXAMPLE / "GEMsort_sorting_ real_data.ipynb"
sys.path.insert(0, str(EXAMPLE))
from data_func import cut
from GEMsortfunc_for_multi import GEMsort


@lru_cache()
def notebook_cell(index):
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    return "".join(cells[index]["source"])


def preprocess(raw, spec, frames, path):
    """Use the notebook's normalized filter coefficients and preserve state across blocks."""
    channels = spec["n_channels"]
    samples = np.memmap(raw, dtype="<i2", mode="r", shape=(frames, channels))
    filtered = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=(channels, frames))
    b, a = signal.butter(2, [100 / 5000, 800 / 5000], btype="band")
    state = np.zeros((channels, len(a) - 1))
    for start in range(0, frames, 30000):
        block = samples[start:start + 30000].T * 0.195
        block -= np.median(block, axis=0)
        result, state = signal.lfilter(b, a, block, axis=1, zi=state)
        filtered[:, start:start + block.shape[1]] = result
    filtered.flush()


def detect(trace):
    sigma = np.median(np.abs(trace) / 0.6745)
    return signal.find_peaks(np.abs(trace), height=4.2 * sigma, distance=150)[0]


def reduce_peaks(traces, peaks):
    """Notebook cell 9 compares exact coincidences in overlapping channel groups."""
    kept = [p.copy() for p in peaks]
    for start in range(0, len(peaks), 5):
        end = min(start + 5, len(peaks) - 1)
        common = kept[start]
        for ch in range(start + 1, end + 1):
            common = np.intersect1d(common, kept[ch])
        for ch in range(start + 1, min(start + 5, len(peaks))):
            remove = []
            for sample in common:
                first = cut(traces[start], sample, 82)[0]
                other = cut(traces[ch], sample, 82)[0]
                if stats.pearsonr(first, other)[0] > 0.8 and first.max() > other.max():
                    remove.append(sample)
            if remove:
                kept[ch] = np.setdiff1d(kept[ch], remove, assume_unique=True)
    return kept


def cluster_channel(task):
    ch, path, peaks = task
    if round(len(peaks) / 50) < 2:
        # The upstream network starts with two nodes and has no one-node fit.
        return ch, [], []
    random.seed(42 + ch)
    np.random.seed(42 + ch)
    trace = np.load(path, mmap_mode="r")[ch]
    waves = np.stack([cut(trace, sample, 82)[0] for sample in peaks])
    # Reuse the original grouping/assignment cell. Keep rows indexed by the
    # post-reduction timestamps. An economy SVD avoids an unused M-by-M matrix.
    code = notebook_cell(12).split("#plot spikes in every cluster")[0]
    code = code.replace("ch0 = 0", "ch0 = ch").replace("channels_num = 384", "channels_num = ch + 1")
    code = code.replace("svd(varcovmat)", "svd(varcovmat, full_matrices=False)")
    code = code.replace("if a!= []:", "if len(a):")
    ctx = dict(ch=ch, ch_ref=(), np=np, time=time, svd=np.linalg.svd, GEMsort=GEMsort,
               cut_ch={ch: waves}, GEMsort_all_times={ch: peaks},
               GEMsort_cluster={ch: []}, GEMsort_clusters_times={ch: []}, GEMsort_ave_cluster={ch: []})
    exec(compile(code, str(NOTEBOOK) + "#12", "exec"), ctx)
    times = ctx["GEMsort_clusters_times"][ch]
    means = ctx["GEMsort_ave_cluster"][ch]
    # A graph component without assigned spikes has no waveform for cosine
    # similarity. Exclude only those components, keeping the other IDs in order.
    present = [j for j, events in enumerate(times) if len(events)]
    return ch, [np.asarray(times[j], dtype=np.int64) for j in present], [means[j] for j in present]


def sort_run(window, output):
    spec = json.loads((ROOT / "benchmarks/c14/dataset.json").read_text())
    info = spec["windows"][window]
    raw = ROOT / info["raw_file"]
    nchan = spec["n_channels"]
    probe = loadmat(ROOT / spec["probe_file"])
    connected = set(probe["chanMap0ind"].ravel()[probe["connected"].ravel().astype(bool)].tolist())
    exclude = sorted(set(range(nchan)) - connected)
    assert exclude == sorted(spec["excluded_channel_ids_0_based"])
    output.mkdir()
    with tempfile.TemporaryDirectory(prefix="gemsort-", dir=os.environ.get("SLURM_TMPDIR")) as scratch:
        filtered = Path(scratch) / "filtered.npy"
        preprocess(raw, spec, info["n_samples_per_channel"], filtered)
        traces = np.load(filtered, mmap_mode="r")
        detected = [detect(trace) for trace in traces]
        kept = reduce_peaks(traces, detected)
        np.savez(output / "retained_peaks.npz", **{str(c): p for c, p in enumerate(kept)})
        print("Detected and retained peaks:", sum(map(len, detected)), sum(map(len, kept)), flush=True)
        if window == "first30s":
            # Compare streamed preprocessing and detections to the one-shot notebook
            # calculation on three physical channels, including both probe ends.
            block = np.memmap(raw, dtype="<i2", mode="r").reshape(-1, nchan)
            med = np.concatenate([np.median(block[i:i+10000] * .195, axis=1)
                                  for i in range(0, len(block), 10000)])
            b, a = signal.butter(2, [0.02, 0.16], btype="band")
            for c in (0, 191, 383):
                direct = signal.lfilter(b, a, block[:, c] * .195 - med)
                np.testing.assert_allclose(direct, traces[c], rtol=1e-10, atol=1e-9)
                np.testing.assert_array_equal(detect(direct), detected[c])
        times, means = [[] for _ in range(nchan)], [[] for _ in range(nchan)]
        tasks = [(ch, filtered, kept[ch]) for ch in sorted(connected)]
        with ProcessPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
            for ch, groups, averages in pool.map(cluster_channel, tasks):
                times[ch], means[ch] = groups, averages

    # Execute the two original merge passes using precomputed mean waveforms.
    # Labels remain in channel order; preserve upstream's comparison and tie order.
    ids = []
    offset = 0
    for groups in times:
        ids.append(list(range(offset, offset + len(groups))))
        offset += len(groups)
    ctx = dict(np=np, spatial=spatial, ch_ref=exclude, GEMsort_clust_id=ids, means=means)
    for index in (16, 17):
        code = notebook_cell(index)
        for variable in ("ch", "ch+i+1", "ch+1", "ch+2", "ch+3"):
            for group in ("p", "t"):
                code = code.replace(f"np.mean(GEMsort_cluster[{variable}][{group}],axis=0)",
                                    f"means[{variable}][{group}]")
        code = code.replace("if (np.array(GEMsort_clust_id[ch+3])", "if ch + 3 < 384 and (np.array(GEMsort_clust_id[ch+3])")
        exec(compile(code, str(NOTEBOOK) + f"#{index}", "exec"), ctx)
    # Retain the native channel/group membership and final label map separately
    # from the flattened arrays consumed by the common benchmark scorer.
    native = {f"{ch}_{j}": p for ch in range(nchan) for j, p in enumerate(times[ch])}
    np.savez(output / "cluster_times.npz", **native)
    save_report(output / "cluster_labels.json", ids)
    pairs = [(p, np.full(p.size, ids[ch][j], np.int64)) for ch in range(nchan)
             for j, p in enumerate(times[ch]) if len(p)]
    if not pairs:
        raise ValueError("Reference sorter exported no assigned spikes")
    samples, labels = [np.concatenate(items) for items in zip(*pairs)]
    order = np.lexsort((labels, samples))
    np.save(output / "spike_times.npy", samples[order])
    np.save(output / "spike_clusters.npy", labels[order])
    save_report(output / "input_mapping.json", dict(raw_sha256=info["sha256"], excluded=exclude,
                channels=nchan, sampling_rate=30000, time_unit="zero-based native sample"))
    save_report(output / "parameters.json", dict(commit=REVISION, notebook_sha256=sha256(NOTEBOOK),
                channel_seed="42 + raw channel ID", nodes="round(retained peaks / 50)", waveform_samples=82,
                threshold=4.2, reference_amplitude_multiplier=.195, filter_normalized_edges=[.02,.16],
                channels_below_two_nodes=[c for c in sorted(connected) if round(len(kept[c])/50) < 2]))


def verify_native(folder):
    ids = json.loads((folder / "cluster_labels.json").read_text())
    by_label = {}
    with np.load(folder / "retained_peaks.npz") as peaks, np.load(folder / "cluster_times.npz") as groups:
        for ch, labels in enumerate(ids):
            members = []
            for j, label in enumerate(labels):
                p = groups[f"{ch}_{j}"]
                assert np.isin(p, peaks[str(ch)]).all()
                members.extend(p.tolist())
                by_label.setdefault(label, []).extend(p.tolist())
            assert len(members) == len(set(members)), f"Ambiguous channel {ch} membership"
    t = np.load(folder / "spike_times.npy")
    u = np.load(folder / "spike_clusters.npy")
    assert len(t) == sum(map(len, by_label.values()))
    for label, members in by_label.items():
        np.testing.assert_array_equal(np.sort(t[u == label]), np.sort(members))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("window", choices=("first30s", "full"))
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if args.worker:
        sort_run(args.window, args.worker)
        return
    assert subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip() == REVISION
    spec, window, raw, gt = c14_inputs(args.window)
    assert sha256(raw) == window["sha256"]
    job = os.environ["SLURM_JOB_ID"]
    folder = ROOT / "results" / f"c14_{args.window}_gemsort_{job}"
    folder.mkdir(exist_ok=False)
    report = dict(algorithm="GEMsort (Neuropixels notebook adapter)", window=args.window, job_id=job,
                  node=socket.gethostname(), seed=42, raw_sha256=window["sha256"],
                  accuracy_tolerance_samples=30, accuracy_scope="One paired C14 neuron",
                  timing_scope="CPU worker wall time including preprocessing and export", status="running", runs=[])
    save_report(folder / "benchmark.json", report)
    outputs = []
    for i in (1, 2):
        out = folder / f"run-{i}"
        start = time.perf_counter()
        subprocess.run([sys.executable, __file__, args.window, "--worker", str(out)], check=True)
        elapsed = time.perf_counter()-start
        verify_native(out)
        result = load_run(out, window["n_samples_per_channel"])
        outputs.append(result)
        report["runs"].append(dict(process_seconds=elapsed, paired_accuracy=paired_accuracy(gt,result[2],30)))
        save_report(folder / "benchmark.json", report)
    a,b = outputs
    report["repeatability"] = dict(repeatability(a[2],b[2],1,.95),
                                   exact_spike_times=bool(np.array_equal(a[0],b[0])),
                                   exact_labels=bool(np.array_equal(a[1],b[1])))
    report["status"]="completed"
    save_report(folder / "benchmark.json", report)


if __name__ == "__main__":
    main()
