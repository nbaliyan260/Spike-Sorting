#!/usr/bin/env python3
"""Check baseline prerequisites without producing or implying benchmark scores."""

import argparse
import datetime
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "benchmarks/ks4/datasets.json")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/ks4_preflight.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    blockers = []
    if sys.version_info < (3, 10):
        blockers.append("Current official TorchBCI requires Python >=3.10")
    source = Path(config["torchbci_root"])
    if not source.is_absolute():
        source = ROOT / source
    if not (source / "torchbci/kilosort4/cli.py").is_file():
        blockers.append("Official TorchBCI CLI not found")
    commit = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        capture_output=True, text=True, timeout=10,
    )
    modules = {m: importlib.util.find_spec(m) is not None for m in
               ("torch", "numpy", "scipy", "isosplit6", "cupy", "faiss", "numba", "sklearn", "psutil")}
    for name, installed in modules.items():
        if not installed:
            blockers.append("Missing runtime dependency: " + name)
    cuda = {"available": False}
    if modules["torch"]:
        probe = subprocess.run(
            [sys.executable, "-c", "import torch,json; print(json.dumps({"
             "'torch_version':torch.__version__,'available':torch.cuda.is_available(),"
             "'cuda_version':torch.version.cuda,'device_count':torch.cuda.device_count(),"
             "'devices':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}))"],
            capture_output=True, text=True, timeout=45,
        )
        if probe.returncode == 0:
            cuda = json.loads(probe.stdout)
        else:
            cuda["probe_error"] = probe.stderr[-1500:]
    if not cuda["available"]:
        blockers.append("No CUDA device accessible to this Python process")
    datasets = {}
    for name in ("C14", "C27", "C46"):
        spec = config["datasets"].get(name, {})
        missing = []
        for field in ("raw_file", "ground_truth_file", "probe_file"):
            value = spec.get(field)
            if not value:
                missing.append(field + " not supplied")
            else:
                path = Path(value).expanduser()
                if not path.is_absolute():
                    path = ROOT / path
                if not path.is_file():
                    missing.append(field + " not readable at " + str(path))
        for field in ("sampling_frequency_hz", "n_channels", "dtype"):
            if spec.get(field) is None:
                missing.append(field + " not supplied")
        datasets[name] = {"missing": missing, "inputs_present": not missing}
        blockers.extend(name + ": " + item for item in missing)
    for field in ("accuracy_evaluator", "accuracy_tolerance_samples", "ground_truth_time_units"):
        if config.get(field) is None:
            blockers.append("Scoring decision required: " + field)
    report = {
        "checked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "torchbci_root": str(source),
        "torchbci_commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "modules": modules, "cuda": cuda, "datasets": datasets,
        "ready_for_baseline": not blockers, "blockers": blockers,
        "benchmark_executed": False,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 2 if blockers else 0


if __name__ == "__main__":
    raise SystemExit(main())
