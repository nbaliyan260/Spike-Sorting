#!/usr/bin/env python3
"""Verify the thesis GPU environment and MEArec0 inputs inside an allocation."""

import argparse
import datetime
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    report = {
        "checked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": platform.node(),
        "python": sys.version,
        "python_executable": sys.executable,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sorter_executed": False,
        "checks": {},
    }
    try:
        modules = ["torch", "numpy", "scipy", "cupy", "faiss", "isosplit6", "numba", "sklearn", "psutil"]
        report["imports"] = {name: getattr(importlib.import_module(name), "__version__", "imported") for name in modules}
        import numpy as np
        import torch
        import cupy as cp
        import faiss
        from torchbci.algorithms.kilosort_ported import KS4Pipeline
        from torchbci.kilosort4.io import load_probe

        report["checks"]["pipeline_import"] = callable(KS4Pipeline)
        report["faiss_gpu_count"] = faiss.get_num_gpus() if hasattr(faiss, "get_num_gpus") else 0
        report["torch_cuda_runtime"] = torch.version.cuda
        report["checks"]["cuda_available"] = torch.cuda.is_available()
        if not torch.cuda.is_available():
            raise RuntimeError("No allocated CUDA GPU is visible")
        report["gpu"] = torch.cuda.get_device_name(0)
        report["gpu_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
        a = torch.arange(4, dtype=torch.float32, device="cuda").reshape(2, 2)
        torch.cuda.synchronize()
        report["checks"]["torch_cuda_computation"] = bool(torch.equal((a @ a).cpu(), torch.tensor([[2., 3.], [6., 11.]])))
        b = cp.arange(4, dtype=cp.float32).reshape(2, 2)
        cp.cuda.get_current_stream().synchronize()
        report["checks"]["cupy_cuda_computation"] = bool(np.array_equal(cp.asnumpy(b @ b), [[2., 3.], [6., 11.]]))

        spec = json.loads((root / "benchmarks/mearec0/dataset.json").read_text())
        raw_path = Path(spec["raw_file"])
        expected_bytes = spec["n_samples_per_channel"] * spec["n_channels"] * np.dtype(spec["dtype"]).itemsize
        report["checks"]["raw_bytes_match"] = raw_path.stat().st_size == expected_bytes
        report["raw_sha256"] = hashlib.file_digest(raw_path.open("rb"), "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(raw_path.read_bytes()).hexdigest()
        probe = load_probe(spec["probe_file"])
        report["checks"]["probe_has_32_channels"] = len(probe["chanMap"]) == spec["n_channels"]
        report["checks"]["probe_channel_order"] = bool(np.array_equal(probe["chanMap"], np.arange(spec["n_channels"])))
        units = [np.load(path, allow_pickle=False) for path in spec["ground_truth_files_by_unit"].values()]
        report["ground_truth_counts"] = [len(unit) for unit in units]
        report["checks"]["seven_ground_truth_units"] = len(units) == 7
        report["checks"]["ground_truth_sorted_in_bounds"] = all(unit.ndim == 1 and np.issubdtype(unit.dtype, np.integer) and np.all(unit >= 0) and np.all(unit < spec["n_samples_per_channel"]) and np.all(np.diff(unit) > 0) for unit in units)
        report["checks"]["ground_truth_union"] = bool(np.array_equal(np.sort(np.concatenate(units)), np.load(spec["combined_ground_truth_file"], allow_pickle=False)))
        report["torchbci_commit"] = subprocess.check_output(["git", "-C", str(root / "repos/lab/torchbci"), "rev-parse", "HEAD"], text=True).strip()
        report["dataset_assumptions"] = {key: spec[key] for key in ("binary_format_evidence", "probe_mapping_assumption")}
    except Exception:
        report["error"] = traceback.format_exc()
    report["passed"] = bool(report["checks"]) and all(report["checks"].values()) and "error" not in report
    dest = root / "reports" / ("hpc_gpu_check_" + str(report["slurm_job_id"] or "manual") + ".json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
