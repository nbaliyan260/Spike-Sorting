#!/usr/bin/env python3
"""Run the existing Kilosort4 CLI once on MEArec0 to verify remote setup."""

import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    root = Path(__file__).resolve().parents[1]
    spec = json.loads((root / "benchmarks/mearec0/dataset.json").read_text())
    tag = os.environ.get("SLURM_JOB_ID") or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = root / "results" / ("mearec0_setup_" + tag)
    if output.exists():
        raise SystemExit("Refusing to overwrite existing run: " + str(output))
    cmd = [sys.executable, "-m", "torchbci.kilosort4", "run",
           "--filename", spec["raw_file"], "--probe-path", spec["probe_file"],
           "--results-dir", str(output), "--n-chan-bin", str(spec["n_channels"]),
           "--fs", str(spec["sampling_frequency_hz"]), "--data-dtype", spec["dtype"],
           "--seed", "42", "--determinism-mode", "relaxed-determinism",
           "--device", "cuda", "--optimize-memory"]
    report = {
        "purpose": "Setup smoke test; not an official benchmark result",
        "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "command": cmd,
        "results_dir": str(output),
        "accuracy": None,
        "repeatability": None,
        "torchbci_commit": subprocess.check_output(["git", "-C", str(root / "repos/lab/torchbci"), "rev-parse", "HEAD"], text=True).strip(),
        "dataset_assumptions": {k: spec[k] for k in ("binary_format_evidence", "probe_mapping_assumption")},
    }
    start = time.perf_counter()
    completed = subprocess.run(cmd, cwd=root)
    report["process_elapsed_seconds"] = time.perf_counter() - start
    report["timing_scope"] = "Single CLI process wall time including imports, setup, pipeline, saving and export; diagnostic only"
    report["exit_code"] = completed.returncode
    required = [output / filename for filename in ("spike_times.npy", "spike_clusters.npy", "ks4_cli_run.json")]
    report["output_files_present"] = {str(p): p.is_file() for p in required}
    report["passed"] = completed.returncode == 0 and all(report["output_files_present"].values())
    target = root / "reports" / ("mearec0_smoke_" + tag + ".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
