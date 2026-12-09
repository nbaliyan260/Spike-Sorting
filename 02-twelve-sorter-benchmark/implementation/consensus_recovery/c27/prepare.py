"""Prepare isolated C27 versions of the pinned C14 benchmark drivers on the HPC."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

LAB = (Path.home() / "frontier_lab")
EXPERIMENT = (Path.home() / "frontier_lab_consensus_recovery")
ROOT = EXPERIMENT / "c27"
DATA = ROOT / "data"
HASHES = {
    "c27_expt_meta.csv": "45f0846b19192982a1b7a289c0b14af0eef8774d5435bd2ca450e28b0c1bd14b",
    "c27_extracellular_spikes.npy": "32fef1b2d02b168bec9dfca074d27b981d8b860225baf47ebbe5998fdec822de",
    "chanMap.mat": "d18486b0d7634fc139fec90b10ef1aea0424ec7d70b1f9a07eeebd0848a921a1",
}
SAMPLES, CHANNELS = 24301026, 384
FROZEN = "d6fad7416de0286f0968e1f8bf1ada589b84eb2caf9c3ce24e86e7f94b6e94a6"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def link(src, dest):
    if dest.exists():
        if dest.resolve() != src.resolve():
            raise ValueError(f"Unexpected existing path {dest}")
    else:
        dest.symlink_to(src)


def setup():
    for name in ("scripts", "results", "benchmarks/c27", "implementation/consensus_recovery", "Data Sets"):
        (ROOT/name).mkdir(parents=True, exist_ok=True)
    link(LAB/"data/c14/chanMap.mat", DATA/"chanMap.mat")
    link(LAB/"benchmarks/ks4", ROOT/"benchmarks/ks4")
    link(LAB/"repos", ROOT/"repos")
    link(DATA, ROOT/"Data Sets/c27")
    for name, expected in HASHES.items():
        assert digest(DATA/name) == expected, name
    for name in ("hpc_dartsort_c14.py", "hpc_herdingspikes_c14.py", "hpc_c14_ks4_baseline.py",
                 "hpc_spyking_circus_v1.py"):
        # Isolate recording selectors, report labels and filenames. Source sorter settings stay pinned.
        src = LAB/"scripts"/name
        text = src.read_text().replace("c14", "c27").replace("C14", "C27")
        if name == "hpc_c14_ks4_baseline.py":
            text = text.replace("is_relative_to(repo)", "is_relative_to(repo.resolve())")
        (ROOT/"scripts"/name.replace("c14", "c27")).write_text(text)
    for name in ("evaluate_spike_sorting.py", "verify_c14_benchmark.py", "verify_dartsort_export.py"):
        link(LAB/"scripts"/name, ROOT/"scripts"/name)
    method = EXPERIMENT/"implementation/consensus_recovery"
    assert digest(method/"recover.py") == FROZEN
    link(method/"recover.py", ROOT/"implementation/consensus_recovery/recover.py")
    # Keep the shared evaluator's logic and import. Substitute only the dataset locations and title.
    scorer = (method/"evaluate.py").read_text().replace("benchmarks/c14/", "benchmarks/c27/").replace(
        "Data Sets/c14", "Data Sets/c27").replace("C14", "C27")
    (ROOT/"implementation/consensus_recovery/evaluate.py").write_text(scorer)
    gt = np.load(DATA/"c27_extracellular_spikes.npy")
    assert gt.dtype.kind in "iu" and len(np.unique(gt)) == gt.size == 2262
    assert gt.min() >= 0 and gt.max() < SAMPLES
    print(f"Verified {gt.size} labelled C27 spikes and the collection probe map.")


def manifest():
    raw = DATA/"c27_npx_raw.bin"
    if not raw.is_file() or raw.stat().st_size != CHANNELS*SAMPLES*2:
        raise SystemExit("Awaiting full 18,663,187,968-byte C27 binary. Sorting has not started.")
    with raw.open("rb") as f:
        assert f.read(128) == (DATA/"probe.partial").read_bytes()
    assert (DATA/"probe.partial").stat().st_size == 128
    # Independent whole-file identity from the DataLad SPE-1 git-annex record.
    md5 = hashlib.md5()
    with raw.open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            md5.update(block)
    if md5.hexdigest() != "3e4e46080e4fc73ac17bb0d643d836a2":
        raise ValueError("Full recording differs from the SPE-1 C27 archive")
    connected = int(loadmat(DATA/"chanMap.mat")["connected"].sum())
    spec = dict(dataset="C27", sampling_frequency_hz=30000, n_channels=CHANNELS,
                connected_channels=connected, data_dtype="<i2", full_samples_per_channel=SAMPLES,
                metadata_sha256=HASHES, probe_file=str(DATA/"chanMap.mat"),
                ground_truth_file=str(DATA/"c27_extracellular_spikes.npy"),
                ground_truth_clock="Extracellular sample indices at 30 kHz",
                metadata_file=str(DATA/"c27_expt_meta.csv"),
                source_folder="https://drive.google.com/drive/folders/1JBa_hihm24U8d-XNEMZayLIsQfkO5QIf",
                windows={"full": dict(raw_file=str(raw), start_sample=0, n_samples_per_channel=SAMPLES,
                                      expected_bytes=raw.stat().st_size, sha256=digest(raw),
                                      ground_truth_count=2262, purpose="Full C27 recording")})
    (ROOT/"benchmarks/c27/dataset.json").write_text(json.dumps(spec, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-raw", action="store_true")
    args = parser.parse_args()
    setup()
    if args.verify_raw:
        manifest()
