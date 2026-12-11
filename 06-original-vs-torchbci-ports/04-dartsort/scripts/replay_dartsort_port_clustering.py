"""Replay initial clustering on the same archived detections; record numerical checkpoints."""
import argparse
import json
import os
from pathlib import Path
import random
import shutil

import numpy as np
import torch
from dartsort import DARTsortSorting, DARTsortUserConfig
from dartsort.clustering import mixture
from dartsort.util.internal_config import to_internal_config
from dartsort.util.motion import MotionInfo
from torchbci.dartsort.clustering import cluster

from hpc_herdingspikes_c14 import paired_inputs, make_recording
from torchbci.dartsort.preprocessing import preprocess
from trace_dartsort_port_repeat import digest, install_trace


def fingerprint(tensor):
    if isinstance(tensor, slice):
        return str(tensor)
    if torch.is_tensor(tensor):
        tensor = tensor.detach().cpu().numpy()
    return digest(tensor)


def instrument(target):
    sequence = []

    def record(stage, **arrays):
        sequence.append({"stage": stage, **{k: fingerprint(v) for k, v in arrays.items()}})
        (target / "numerics.json").write_text(json.dumps(sequence, indent=2) + "\n")

    get_data = mixture.get_full_neighborhood_data

    def capture_data(**kwargs):
        result = get_data(**kwargs)
        record("waveform_features_and_sampling", features=result[1], train=result[3], validation=result[5])
        return result

    mixture.get_full_neighborhood_data = capture_data
    kmeans = mixture.truncated_kmeanspp

    def capture_kmeans(**kwargs):
        result = kmeans(**kwargs)
        record("initial_centres_and_groups", centres=result.centroid_ixs, labels=result.full_labels)
        return result

    mixture.truncated_kmeanspp = capture_kmeans
    mass = mixture._truncated_kmeanspp_uncovered_mass
    captured_mass = False

    def capture_mass(distsq, neighborhood_ids, n_neighborhoods, stop_distsq, buf):
        nonlocal captured_mass
        result = mass(distsq, neighborhood_ids, n_neighborhoods, stop_distsq, buf)
        if not captured_mass:
            record("first_neighborhood_weight_sum", distance=distsq, neighborhood=neighborhood_ids,
                   weights=buf, sums=result)
            captured_mass = True
        return result

    mixture._truncated_kmeanspp_uncovered_mass = capture_mass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    dest = args.destination
    dest.mkdir()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(4)
    spec, window, raw, _ = paired_inputs("full", args.manifest, args.manifest.parents[2])
    rec, _ = make_recording(spec, window, raw, root=args.manifest.parents[2])
    cfg = to_internal_config(DARTsortUserConfig(already_preprocessed="no", preprocessing="ibllikecmr",
        seed=42, device="cuda:0", n_jobs_cpu=4, n_jobs_gpu=1, n_jobs_small=4, n_jobs_small_gpu=1,
        motion_n_jobs_gpu=1, tmpdir_parent=os.environ["TMPDIR"],
        work_in_tmpdir=False, copy_recording_to_tmpdir="if_preprocessing"))
    scratch = Path(os.environ["TMPDIR"]) / dest.name
    scratch.mkdir()
    for name in ("subtraction.h5", "motion.pkl"):
        shutil.copy2(args.source / name, scratch / name)
    shutil.copytree(args.source / "subtraction_models", scratch / "subtraction_models")
    sorting = DARTsortSorting.from_peeling_hdf5(scratch / "subtraction.h5", load_simple_features=False)
    motion = MotionInfo.try_load(scratch)
    assert motion is not None and len(sorting) == 681445
    instrument(dest)
    install_trace(dest)
    steps = [cfg.pre_refinement_cfg, cfg.initial_refinement_cfg, *cfg.post_refinement_cfgs, cfg.clean_cfg]
    result = cluster(preprocess(rec), sorting, motion, cfg, cfg.clustering_cfg, cfg.clustering_features_cfg, steps)
    np.save(dest / "cleaned_labels.npy", result.labels)


if __name__ == "__main__":
    main()
