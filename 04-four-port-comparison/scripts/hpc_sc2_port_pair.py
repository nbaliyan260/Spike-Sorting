"""Run and score two fresh paired-recording TorchBCI workers from the same raw recording."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time

import numpy as np
from evaluate_spike_sorting import load_run, repeatability, sha256
from hpc_c14_ks4_baseline import paired_accuracy, save_report
from hpc_herdingspikes_c14 import ROOT, paired_inputs, make_recording


def run_worker(window_name, folder, manifest, sorter):
    import spikeinterface as si
    import torch
    if sorter == "tdc2":
        from torchbci.tridesclous2 import run_tridesclous2 as run_sorter
    elif sorter == "lupin":
        from torchbci.lupin import run_lupin as run_sorter
    else:
        from torchbci.spykingcircus2 import run_spykingcircus2 as run_sorter

    if si.__version__ != "0.105.4":
        raise ValueError("Use SpikeInterface 0.105.4")
    folder.mkdir(exist_ok=False)
    root = manifest.parents[2]
    spec, window, path, _ = paired_inputs(window_name, manifest, root)
    raw, _ = make_recording(spec, window, path, root=root)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    started = time.monotonic()
    work = folder / "work"
    options = {}
    if sorter in ("tdc2", "lupin"):
        scratch_key = "TDC2_PORT_SCRATCH" if sorter == "tdc2" else "LUPIN_PORT_SCRATCH"
        work = Path(os.environ.get(scratch_key, folder)) / folder.name / "work"
        options["check_reference"] = window_name == "first30s"
    result = run_sorter(raw, work, seed=42, n_jobs=4, mp_context="fork", **options)
    native = result.sorting.to_spike_vector()
    ids = np.asarray(result.sorting.unit_ids)
    times, labels = native["sample_index"], ids[native["unit_index"]]
    if not len(times) or np.any(native["segment_index"] != 0):
        raise ValueError("Expected a nonempty single-segment sorting")
    order = np.lexsort((labels, times))
    np.savez(folder / "native.npz", spikes=native, unit_ids=ids)
    np.save(folder / "spike_times.npy", times[order])
    np.save(folder / "spike_clusters.npy", labels[order])
    save_report(folder / "run.json", dict(stage_counts=result.stage_counts, units=len(ids), spikes=len(times),
                seconds_sort_and_export=time.monotonic()-started, pid=os.getpid(), torch=torch.__version__,
                spikeinterface=si.__version__, node=socket.gethostname()))


def launch(window, base, number, manifest, sorter):
    with (base / f"run-{number}.log").open("x") as log:
        subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), window, str(base / f"run-{number}"),
                        "--manifest", str(manifest), "--sorter", sorter, "--worker"], stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("window", choices=["first30s", "full"])
    p.add_argument("output", type=Path)
    p.add_argument("--manifest", type=Path, default=ROOT / "benchmarks/c14/dataset.json")
    p.add_argument("--sorter", choices=("sc2", "lupin", "tdc2"), default="sc2")
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()
    base = args.output.resolve()
    manifest = args.manifest.resolve()
    if args.worker:
        run_worker(args.window, base, manifest, args.sorter)
        return
    base.mkdir(exist_ok=False)
    spec, window, path, gt = paired_inputs(args.window, manifest, manifest.parents[2])
    digest = sha256(path)
    if window["sha256"] != digest:
        raise ValueError("Recording input checksum mismatch")
    if args.sorter == "tdc2":
        import torchbci.tridesclous2 as port
        algorithm = "TorchBCI Tridesclous2"
    elif args.sorter == "lupin":
        import torchbci.lupin as port
        algorithm = "TorchBCI Lupin"
    else:
        import torchbci.spykingcircus2 as port
        algorithm = "TorchBCI SpyKING CIRCUS 2"
    source_dir = Path(port.__file__).parent
    report = dict(dataset=spec["dataset"], algorithm=algorithm, window=args.window, seed=42, cpus_per_run=4,
                  node=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID"), source_sha256={
                      f.name: sha256(f) for f in sorted(source_dir.glob("*.py"))},
                  runner_sha256=sha256(__file__), evaluator_sha256=sha256(Path(sys.modules["evaluate_spike_sorting"].__file__)),
                  input_sha256=digest, status="running", runs=[])
    save_report(base/"report.json", report)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(launch, args.window, base, i, manifest, args.sorter) for i in (1, 2)]
            for future in futures:
                future.result()
        outputs = []
        for i in (1, 2):
            folder = base / f"run-{i}"
            times, labels, units = load_run(folder, window["n_samples_per_channel"])
            summary = json.loads((folder / "run.json").read_text())
            summary["accuracy"] = paired_accuracy(gt, units, round(spec["sampling_frequency_hz"] * .001))
            for file in ("native.npz", "spike_times.npy", "spike_clusters.npy"):
                summary[file + "_sha256"] = sha256(folder / file)
            report["runs"].append(summary)
            outputs.append((times, labels, units))
        a, b = outputs
        report["repeatability"] = repeatability(a[2], b[2], tolerance=1, threshold=.95)
        report["exact_spike_times_and_ids"] = np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        if sha256(path) != digest:
            raise RuntimeError("Recording changed during the experiment")
        report["status"] = "completed"
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        save_report(base/"report.json", report)


if __name__ == "__main__":
    main()
