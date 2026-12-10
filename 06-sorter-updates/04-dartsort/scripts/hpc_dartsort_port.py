"""Run one independent raw recording in a fresh process and export final DARTsort assignments."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from evaluate_spike_sorting import sha256
from hpc_herdingspikes_c14 import paired_inputs, make_recording
from hpc_c14_ks4_baseline import save_report
import torchbci.dartsort as port


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("window", choices=["first30s", "full"])
    p.add_argument("output", type=Path)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--consensus", action="store_true", help="Check group assignments with a second fit")
    args = p.parse_args()
    root = args.manifest.resolve().parents[2]
    spec, window, raw, _ = paired_inputs(args.window, args.manifest, root)
    if sha256(raw) != window["sha256"]:
        raise ValueError("Input recording checksum mismatch")
    recording, mapping = make_recording(spec, window, raw, root=root)
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    gpu = torch.cuda.get_device_name(0)
    if "RTX 5000 Ada" not in gpu or version("torch") != "2.6.0+cu124":
        raise ValueError(f"Unexpected GPU or PyTorch build: {gpu}, {version('torch')}")
    controls = dict(seed=42, workers=4, device="cuda:0", tmpdir=os.environ["TMPDIR"])
    save_report(folder / "parameters.json", controls)
    save_report(folder / "input_mapping.json", mapping)
    overrides = {}
    if args.consensus:
        overrides["consensus"] = True
        save_report(folder / "consensus.json", dict(enabled=True, fits=2))
    if args.audit:
        from check_dartsort_port_stages import CheckedDetector, CheckedMatcher, check_preprocessing, checked_clean
        audit_dir = folder / "audit"
        audit_dir.mkdir()
        os.environ["DARTSORT_AUDIT_DIR"] = str(audit_dir)
        check_preprocessing(recording)
        overrides.update(detector_class=CheckedDetector, matcher_class=CheckedMatcher, clean_stage=checked_clean)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(4)
    started = time.monotonic()
    result = port.run_dartsort(recording, folder / "sorter", **controls, **overrides)
    if args.audit:
        for stage in ("preprocessing", "detection", "matching", "initial_clean", "final_clean"):
            if not json.loads((audit_dir / (stage + ".json")).read_text())["exact"]:
                raise ValueError(f"Pilot stage check failed: {stage}")
    sorting = result.to_numpy_sorting(drop_doubles=False)
    if sorting.get_num_segments() != 1 or sorting.sampling_frequency != spec["sampling_frequency_hz"]:
        raise ValueError("Unexpected native output clock")
    vector = sorting.to_spike_vector()
    ids = sorting.unit_ids
    if not len(vector) or np.any(vector["segment_index"] != 0):
        raise ValueError("Expected a nonempty single-segment sorting")
    order = np.lexsort((vector["unit_index"], vector["sample_index"]))
    np.save(folder / "spike_times.npy", vector["sample_index"][order])
    np.save(folder / "spike_clusters.npy", vector["unit_index"][order])
    save_report(folder / "unit_id_mapping.json", {str(i):str(unit) for i,unit in enumerate(ids)})
    save_report(folder / "run.json", dict(dataset=spec["dataset"], window=args.window, job=os.environ["SLURM_JOB_ID"],
                raw_sha256=window["sha256"], gpu=gpu, pid=os.getpid(), seconds=time.monotonic()-started,
                spikes=len(vector), units=len(ids), source={f.name: sha256(f) for f in Path(port.__file__).parent.glob("*.py")}))


if __name__ == "__main__":
    main()
