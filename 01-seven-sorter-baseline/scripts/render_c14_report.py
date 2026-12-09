#!/usr/bin/env python3
"""Render the recorded C14 comparison as a plain-text progress report."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def render(data):
    lines = [
        "C14 BENCHMARK REPORT",
        f"Recorded update: {data['updated_at_utc']}",
        f"Status: {data['status']}",
        "",
        f"Input: full C14, {data['duration_seconds']:.3f} seconds at {data['sampling_frequency_hz']:,} Hz.",
        f"Reference: {data['ground_truth_spikes']:,} labelled spikes from ONE paired neuron.",
        f"Accuracy window: {data['accuracy_tolerance_ms']} ms ({data['accuracy_tolerance_samples']} samples).",
        "Accuracy = TP / (TP + FP + FN) for the best matching recovered cluster.",
        "",
        "Algorithm | Completed runs | Accuracy per run | Repeatability | Compute",
    ]
    for row in data["sorters"]:
        runs = row.get("runs", [])
        scores = ", ".join(f"{r['accuracy']['accuracy']:.2%}" for r in runs) or "not yet scored"
        agreement = row.get("repeatability") or {}
        score = agreement.get("reproducibility_score")
        repeat = f"{score:.6f}" if score is not None else "pending"
        if agreement.get("exact_spike_times") and agreement.get("exact_labels"):
            repeat += "; identical spike times and labels"
        lines.append(f"{row['algorithm']} | {len(runs)} | {scores} | {repeat} | {row['compute']}")
    lines += ["", "RUN DETAILS"]
    for row in data["sorters"]:
        lines += ["", f"{row['algorithm']} (job {row['job_id']}, status {row['status']})"]
        for i, run in enumerate(row.get("runs", []), 1):
            score = run["accuracy"]
            lines.append(f"  Run {i}: TP={score['tp']}, FP={score['fp']}, FN={score['fn']}; "
                         f"{score['total_sorted_units']} detected clusters; "
                         f"diagnostic process time={run['process_seconds']:.2f} seconds.")
        lines.append(f"  Result: {row['result']}")
        if row.get("independent_verification"):
            lines.append(f"  Independent check: {row['independent_verification']}")
        if row.get("verification_scope"):
            lines.append(f"  Verification scope: {row['verification_scope']}")
        for note in row.get("configuration_notes", []):
            lines.append(f"  Configuration: {note}")
    lines += [
        "", "INTERPRETATION",
        "These scores evaluate the one labelled neuron, not every detected cluster or every dataset.",
        "The first Circus attempt (289507) exceeded 64 GiB CPU RAM during clustering. The retry uses",
        "the original 1.1.0 code with a documented memory_usage override targeting 30-second chunks.",
        "Chunk boundaries can affect sampling and outputs; this is a recorded execution setting.",
        "HerdingSpikes2's low score is retained as measured; it is not hidden or tuned against this ground truth.",
        "The process times are diagnostic. CPU/GPU resources and timer boundaries differ; no controlled",
        "speedup or completed 30-run timing study is claimed. The individual manifests define the timers.",
        "Additional upstream sorters use benchmark adapters; native TorchBCI rewrites and",
        "dashboard integration are separate future work.",
        "", "No new MountainSort, Combinato or Kilosort3 implementation was undertaken.",
        "Data, software and HPC access are available for these C14 experiments.",
        "The run records include software versions, settings and verification results.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "reports/c14_full_comparison.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/C14_BENCHMARK_REPORT.txt")
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(data))
    print(args.output)


if __name__ == "__main__":
    main()
