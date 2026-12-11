"""Replay deterministic full C14, compare local templates and audit the refined output."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch
import json
import os

import numpy as np
import torchbci.tridesclous2 as port
import torchbci.tridesclous2.sorter as sorter

from evaluate_spike_sorting import sha256
from hpc_herdingspikes_c14 import paired_inputs
from hpc_sc2_port_pair import run_worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "reference", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--target", type=int, default=802)
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=False)
    _, window, source, _ = paired_inputs("full", args.manifest, args.manifest.parents[2])
    if sha256(source) != window["sha256"]:
        raise ValueError("Recording checksum mismatch")
    cap = {}
    cluster, match = sorter.cluster_peaks, sorter.match_recording

    def retain_clusters(*a, **kw):
        peaks, labels, ids = cluster(*a, **kw)
        cap["seeds"] = np.sort(peaks["sample_index"][labels == args.target])
        return peaks, labels, ids

    def retain_matching(rec, bank, *a, **kw):
        events, check = match(rec, bank, *a, **kw)
        cap.update(rec=rec, bank=bank, events=events)
        return events, check

    with patch.object(port, "run_tridesclous2", partial(port.run_tridesclous2, deterministic_sampling=True)), patch.object(
        sorter, "cluster_peaks", retain_clusters
    ), patch.object(sorter, "match_recording", retain_matching):
        run_worker("full", out / "export", args.manifest, "tdc2")

    names = ["spike_times.npy", "spike_clusters.npy"]
    for name in names:
        if sha256(out / "export" / name) != sha256(args.reference / name):
            raise ValueError("Baseline changed: " + name)
    times, labels = [np.load(out / "export" / n) for n in names]
    target_times = times[labels == args.target]
    from tdc2_score_rival_shapes import score_alternatives
    data = score_alternatives(cap["rec"], cap["bank"], cap["events"], cap["seeds"], args.target, target_times)
    np.savez_compressed(out / "fits.npz", **data)
    write_refined(out, args.reference, args.target, data, window["sha256"], os.environ["SLURM_JOB_ID"])


def write_refined(out, reference, target, data, input_hash, job):
    names = ["spike_times.npy", "spike_clusters.npy"]
    for name in names:
        if sha256(out / "export" / name) != sha256(reference / name):
            raise ValueError("Unexpected baseline: " + name)
    times, labels = [np.load(out / "export" / name) for name in names]
    group_positions = np.flatnonzero(labels == target)
    positions = data["group_positions"]
    assert np.all(np.diff(positions)>0) and np.array_equal(times[group_positions[positions]],data["times"])
    keep = np.ones(len(times), dtype=bool)
    keep[group_positions[positions[data["flag"]]]] = False
    np.save(out / names[0], times[keep])
    np.save(out / names[1], labels[keep])
    summary = dict(job=job, target=target, input_sha256=input_hash,
                   baseline={n:sha256(reference/n) for n in names}, refined={n:sha256(out/n) for n in names},
                   target_events=len(group_positions), unsupported=len(positions),
                   competitors=len(data["units"])-1, flagged=int(data["flag"].sum()), fits_sha256=sha256(out/"fits.npz"))
    (out/"complete.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    main()
