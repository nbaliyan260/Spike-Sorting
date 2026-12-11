#!/usr/bin/env python3
"""Score complete simulated ground truth and compare two independent sorter runs.

Accuracy follows TP/(TP+FP+FN) with Hungarian unit assignment. Spike events
are matched one-to-one, avoiding the legacy accuracy helper's many-to-one
corner case. Repeatability follows the current TorchBCI reference equations.
"""

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_integer_array(path, upper_bound=None):
    values = np.load(path, allow_pickle=False)
    if values.ndim > 2 or (values.ndim == 2 and 1 not in values.shape):
        raise ValueError(f"Expected a vector: {path}")
    values = values.reshape(-1)
    if values.dtype.kind not in "iuf" or not np.all(np.isfinite(values)):
        raise ValueError(f"Expected finite numerical values: {path}")
    if np.any(values != np.rint(values)) or np.any(values < 0):
        raise ValueError(f"Expected nonnegative integer samples/labels: {path}")
    if upper_bound is not None and np.any(values >= upper_bound):
        raise ValueError(f"Spike outside recording: {path}")
    return values.astype(np.int64)


def load_run(path, n_samples):
    path = Path(path).resolve()
    times = load_integer_array(path / "spike_times.npy", n_samples)
    labels = load_integer_array(path / "spike_clusters.npy")
    if times.size != labels.size:
        raise ValueError(f"Spike/label counts differ: {path}")
    units = {int(label): np.sort(times[labels == label]) for label in np.unique(labels)}
    return times, labels, units


def count_matches(a, b, tolerance):
    """Maximum cardinality one-to-one match for sorted integer event lists."""
    if tolerance < 0:
        raise ValueError("Tolerance must be nonnegative")
    i = j = matches = 0
    while i < len(a) and j < len(b):
        delta = int(a[i]) - int(b[j])
        if abs(delta) <= tolerance:
            matches += 1
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    return matches


def metrics(tp, fp, fn):
    if min(tp, fp, fn) < 0:
        raise ValueError("Negative event count")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "accuracy": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
        "precision": precision, "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def accuracy(ground_truth, sorted_units, tolerance):
    gt_ids, unit_ids = list(ground_truth), list(sorted_units)
    gt = [np.sort(ground_truth[k]) for k in gt_ids]
    units = [np.sort(sorted_units[k]) for k in unit_ids]
    tp_matrix = np.array([[count_matches(a, b, tolerance) for b in units] for a in gt], dtype=np.int64)
    tp_matrix = tp_matrix.reshape(len(gt), len(units))
    gt_counts = np.array([len(a) for a in gt])
    unit_counts = np.array([len(b) for b in units])
    denominator = gt_counts[:, None] + unit_counts[None, :] - tp_matrix
    scores = np.divide(tp_matrix, denominator, out=np.zeros(tp_matrix.shape, dtype=float), where=denominator > 0)
    pairs = {}
    if len(gt) and len(units):
        rows, columns = linear_sum_assignment(-scores)
        pairs = {int(i): int(j) for i, j in zip(rows, columns) if scores[i, j] > 0}
    assignments = []
    for i, gt_id in enumerate(gt_ids):
        j = pairs.get(i)
        tp = int(tp_matrix[i, j]) if j is not None else 0
        fp = len(units[j]) - tp if j is not None else 0
        fn = len(gt[i]) - tp
        assignments.append({"gt_unit_id": gt_id, "sorted_unit_id": unit_ids[j] if j is not None else None,
                            "n_ground_truth_spikes": len(gt[i]),
                            "n_sorted_spikes": len(units[j]) if j is not None else 0,
                            **metrics(tp, fp, fn)})
    used = set(pairs.values())
    extras = [{"sorted_unit_id": unit_ids[j], "n_spikes": len(units[j])}
              for j in range(len(units)) if j not in used]
    total_gt, total_sorted = int(gt_counts.sum()), int(unit_counts.sum())
    total_tp = sum(row["tp"] for row in assignments)
    return {
        "n_gt_units": len(gt), "n_sorted_units": len(units),
        "n_ground_truth_spikes": total_gt, "n_sorted_spikes": total_sorted,
        "unit_assignment": "Hungarian; maximize summed per-unit TP/(TP+FP+FN); discard zero-overlap pairs",
        "accuracy_tolerance_samples": tolerance,
        "per_gt_unit": assignments,
        "macro_over_all_gt_units": {key: float(np.mean([row[key] for row in assignments])) if assignments else None
                                    for key in ("accuracy", "precision", "recall", "f1")},
        "micro_all_sorted_spikes": metrics(total_tp, total_sorted - total_tp, total_gt - total_tp),
        "unmatched_sorted_units": extras,
        "extra_sorted_unit_count": len(extras),
        "extra_sorted_spike_count": sum(item["n_spikes"] for item in extras),
        "aggregation_policy": "Macro includes every GT unit, including missing units. Micro counts all unmatched sorted spikes as FP and all unmatched GT spikes as FN. No good-unit filtering.",
    }


def repeatability(units_a, units_b, tolerance=1, threshold=0.95):
    if not 0 <= threshold <= 1:
        raise ValueError("Unit match threshold must be in [0,1]")
    ids_a, ids_b = list(units_a), list(units_b)
    a = [np.sort(units_a[k]) for k in ids_a]
    b = [np.sort(units_b[k]) for k in ids_b]
    f1 = np.zeros((len(a), len(b)), dtype=np.float32)
    for i, left in enumerate(a):
        for j, right in enumerate(b):
            count = count_matches(left, right, tolerance)
            f1[i, j] = metrics(count, len(right) - count, len(left) - count)["f1"]
    rows, columns = linear_sum_assignment(1.0 - f1)
    matched = f1[rows, columns]
    mean_f1 = float(np.mean(matched)) if matched.size else 0.0
    denominator = 0.5 * (len(a) + len(b))
    unit_recovery = float((matched > threshold).sum() / denominator) if denominator else 0.0
    all_a = np.sort(np.concatenate(a)) if a else np.array([], dtype=np.int64)
    all_b = np.sort(np.concatenate(b)) if b else np.array([], dtype=np.int64)
    count = count_matches(all_a, all_b, tolerance)
    global_f1 = metrics(count, len(all_b) - count, len(all_a) - count)["f1"]
    defined = bool(all_a.size and all_b.size)
    return {
        "defined": defined,
        "reproducibility_score": 0.4 * unit_recovery + 0.4 * mean_f1 + 0.2 * global_f1 if defined else None,
        "R_units": unit_recovery, "R_F1": mean_f1, "R_spikes": global_f1,
        "weights": {"R_units": 0.4, "R_F1": 0.4, "R_spikes": 0.2},
        "tolerance_samples": tolerance, "good_unit_f1_strictly_greater_than": threshold,
        "n_units_a": len(a), "n_units_b": len(b),
        "matched_units": [{"unit_a": ids_a[i], "unit_b": ids_b[j], "f1": float(f1[i, j])}
                          for i, j in zip(rows.tolist(), columns.tolist())],
        "empty_result_policy": "Score undefined if either run has no spikes",
    }


def canonical_command(report):
    command = list(report["command"])
    command[command.index("--results-dir") + 1] = "<separate-output-directory>"
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-a", type=Path, required=True)
    parser.add_argument("--run-b", type=Path, required=True)
    parser.add_argument("--run-report-a", type=Path, required=True)
    parser.add_argument("--run-report-b", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--accuracy-ms", type=float, default=1.0)
    parser.add_argument("--repeatability-samples", type=int, default=1)
    args = parser.parse_args()
    spec = json.loads(args.config.read_text())
    fs = spec.get("sampling_frequency_hz")
    if not fs or fs <= 0 or args.accuracy_ms < 0 or args.repeatability_samples < 0:
        raise ValueError("Positive sampling rate and nonnegative matching tolerances required")
    tolerance = int(round(fs * args.accuracy_ms / 1000))
    gt = {key: load_integer_array(path, spec["n_samples_per_channel"])
          for key, path in spec["ground_truth_files_by_unit"].items()}
    a_times, a_labels, a_units = load_run(args.run_a, spec["n_samples_per_channel"])
    b_times, b_labels, b_units = load_run(args.run_b, spec["n_samples_per_channel"])
    run_a = json.loads(args.run_report_a.read_text())
    run_b = json.loads(args.run_report_b.read_text())
    if not run_a["passed"] or not run_b["passed"]:
        raise ValueError("Only successfully completed sorting runs can be evaluated")
    same_command = canonical_command(run_a) == canonical_command(run_b)
    same_revision = run_a["torchbci_commit"] == run_b["torchbci_commit"]
    if not same_command or not same_revision:
        raise ValueError("Repeated runs must use identical commands and source revisions")
    result_a = accuracy(gt, a_units, tolerance)
    result_b = accuracy(gt, b_units, tolerance)
    agreement = repeatability(a_units, b_units, args.repeatability_samples)
    agreement["exact_spike_time_array_equality"] = bool(np.array_equal(a_times, b_times))
    agreement["exact_cluster_label_array_equality"] = bool(np.array_equal(a_labels, b_labels))
    agreement["byte_identical_spike_time_files"] = sha256(args.run_a / "spike_times.npy") == sha256(args.run_b / "spike_times.npy")
    agreement["byte_identical_cluster_label_files"] = sha256(args.run_a / "spike_clusters.npy") == sha256(args.run_b / "spike_clusters.npy")
    repo = ROOT / "repos/lab/torchbci"
    report = {
        "evaluated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset": spec["dataset"], "sampling_frequency_hz": fs,
        "accuracy_tolerance_requested_ms": args.accuracy_ms,
        "accuracy_tolerance_actual_ms": 1000 * tolerance / fs,
        "accuracy_tolerance_samples": tolerance,
        "protocol_status": "Provisional 1 ms accuracy tolerance; no lab approval inferred",
        "ground_truth_files_sha256": {str(k): sha256(v) for k, v in spec["ground_truth_files_by_unit"].items()},
        "raw_recording_sha256": sha256(spec["raw_file"]),
        "input_config": str(args.config.resolve()),
        "run_a": str(args.run_a.resolve()), "run_b": str(args.run_b.resolve()),
        "same_command_except_results_path": same_command, "same_torchbci_commit": same_revision,
        "torchbci_commit": run_a["torchbci_commit"],
        "accuracy_a": result_a, "accuracy_b": result_b, "repeatability": agreement,
        "timing_scope": "Diagnostic per-process times only; no 30-run official timing study",
        "diagnostic_process_seconds": {"a": run_a["process_elapsed_seconds"], "b": run_b["process_elapsed_seconds"]},
        "dataset_assumptions": {k: spec[k] for k in ("binary_format_evidence", "probe_mapping_assumption")},
        "evaluator_provenance": {
            "script": str(Path(__file__).resolve()), "script_sha256": sha256(__file__),
            "accuracy_reference_sha256": sha256(repo / "evaluation/compare_spikes.py"),
            "repeatability_reference_sha256": sha256(repo / "evaluation/reproducibility.py"),
            "event_matching": "One-to-one two-pointer matching; legacy accuracy helper can count two GT spikes against one detected spike",
            "reference_metric": "Mohamed thesis Sections 2.6 and 3.7; current repository Hungarian assignment and weighted reproducibility equations",
        },
        "interpretation_limits": ["One simulated recording and one repeat pair", "Ground-truth comparison is distinct from output repeatability", "Binary encoding/channel-order assumptions remain documented", "No new algorithm port or real-recording baseline implied"],
    }
    args.out_dir.mkdir(parents=True, exist_ok=False)
    (args.out_dir / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    micro = result_a["micro_all_sorted_spikes"]
    lines = ["# MEArec0 initial accuracy and repeatability", "", "Provisional accuracy tolerance: 1 ms (32 samples at 32 kHz).", "",
             "| Measure | First run | Repeat run |", "| --- | --- | --- |"]
    for title, key in [("Overall accuracy (all sorted spikes)", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")]:
        lines.append(f"| {title} | {result_a['micro_all_sorted_spikes'][key]:.4%} | {result_b['micro_all_sorted_spikes'][key]:.4%} |")
    lines += [f"| Mean per-ground-truth-unit accuracy | {result_a['macro_over_all_gt_units']['accuracy']:.4%} | {result_b['macro_over_all_gt_units']['accuracy']:.4%} |", "",
              f"Run-agreement score: **{agreement['reproducibility_score']}**. Components: units={agreement['R_units']}, matched-unit F1={agreement['R_F1']}, global spike F1={agreement['R_spikes']}.", "",
              f"First-run counts: TP={micro['tp']}, FP={micro['fp']}, FN={micro['fn']}. Extra sorted units: {result_a['extra_sorted_unit_count']} ({result_a['extra_sorted_spike_count']} spikes), included in overall FP.", "",
              "## Per-neuron results for the first run", "", "| GT neuron | Sorted unit | TP | FP | FN | Accuracy |", "| --- | --- | --- | --- | --- | --- |"]
    for row in result_a["per_gt_unit"]:
        lines.append(f"| {row['gt_unit_id']} | {row['sorted_unit_id']} | {row['tp']} | {row['fp']} | {row['fn']} | {row['accuracy']:.4%} |")
    lines += ["", "Accuracy uses one-to-one spike and unit matching. All seven GT units are included. Overall accuracy includes unmatched sorted spikes as FP. Repeatability uses the reference 0.4/0.4/0.2 weighted score, one-sample timing tolerance and F1 > 0.95 unit threshold.", "",
              "Exact array/file equality and full provenance are in evaluation.json. These are initial results from one simulation and two runs; repeated timing and real-data evaluation remain separate work.", ""]
    (args.out_dir / "SUMMARY.md").write_text("\n".join(lines))
    print(json.dumps({"report": str(args.out_dir / 'evaluation.json'), "accuracy_a": micro, "mean_per_gt_accuracy_a": result_a["macro_over_all_gt_units"]["accuracy"], "repeatability": agreement["reproducibility_score"], "exact_spike_times": agreement["exact_spike_time_array_equality"], "exact_labels": agreement["exact_cluster_label_array_equality"]}, indent=2))


if __name__ == "__main__":
    main()
