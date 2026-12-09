"""Verify SC2 peak selection and cluster assignments on the seeded 30-second C14 pilot."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import spikeinterface as si
from spikeinterface.core import get_noise_levels
from spikeinterface.sortingcomponents.clustering import find_clusters_from_peaks
from spikeinterface.sortingcomponents.peak_selection import select_peaks
from verify_spykingcircus2_port_detection import ARCHIVE, JOBS, c14_inputs, digest, make_recording, recording, sha256

CLEAN = dict(min_snr=5, max_jitter_ms=0.2, sparsify_threshold=1, mean_sd_ratio_threshold=3, remove_empty=True)
KEY = ["sample_index", "channel_index", "z", "segment_index"]


def run_reference(rec, peaks, noise):
    peak_limit = max(100000, 5000 * rec.get_num_channels())
    selected = select_peaks(peaks, seed=42, method="uniform", n_peaks=peak_limit, select_per_channel=False)
    params = dict(seed=42, noise_levels=noise, peaks_svd=dict(ms_before=0.5, ms_after=1.5, radius_um=100.),
                  clean_templates=CLEAN)
    ids, labels, extra = find_clusters_from_peaks(rec, selected, method="iterative-hdbscan",
                                                  method_kwargs=params, extra_outputs=True, job_kwargs=JOBS)
    return selected, ids, labels, extra["time_shifts"]


def compare_assignments(reference, peaks, ids, labels, shifts):
    """Compare event partitions independently of cluster numbering or peak row order."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import adjusted_rand_score

    def order(data):
        return np.lexsort(tuple(data[k] for k in reversed(KEY)))

    a, b = order(reference["peaks"]), order(peaks)
    events_match = np.array_equal(reference["peaks"][KEY][a], peaks[KEY][b])
    if not events_match:
        raise RuntimeError("The selected event sets differ; clustering comparison has no common sample")
    x, y = reference["labels"][a], labels[b]
    units_a, units_b = np.unique(x[x >= 0]), np.unique(y[y >= 0])
    both = (x >= 0) & (y >= 0)
    counts = np.zeros((len(units_a), len(units_b)), dtype=int)
    np.add.at(counts, (np.searchsorted(units_a, x[both]), np.searchsorted(units_b, y[both])), 1)
    ia, ib = linear_sum_assignment(counts, maximize=True)
    assigned_match = int(counts[ia, ib].sum())
    rejected_match = int(np.sum((x == -1) & (y == -1)))
    mismatches = len(x) - assigned_match - rejected_match
    shift_errors = int(np.count_nonzero(reference["shifts"][a] != shifts[b]))
    return dict(peaks=len(x), clusters=len(ids), assigned=int((y >= 0).sum()), rejected=int((y < 0).sum()),
                matching_assigned=assigned_match, matching_rejected=rejected_match, assignment_differences=mismatches,
                noise_status_differences=int(np.count_nonzero((x < 0) != (y < 0))), time_shift_differences=shift_errors,
                adjusted_rand_index=float(adjusted_rand_score(x, y)), exact_partition=mismatches == 0,
                identical_numeric_labels=bool(np.array_equal(x, y)))


def verify_port(args, raw, ref_peaks):
    from torchbci.spykingcircus2 import MatchedFilterDetection, IterativeHDBSCAN
    reference = np.load(args.reference / "reference.npz")
    ref_report = json.loads((args.reference / "report.json").read_text())
    assert all(ref_report[k] for k in ("archive_ids_match", "archive_labels_match", "archive_shifts_match"))
    checks = {}
    for name, signal in [("same_stage_input", "reference"), ("torchbci_signal_path", "port")]:
        rec = recording(args.inputs, signal, raw)
        noise = get_noise_levels(rec, return_in_uV=False, random_slices_kwargs={"seed": 42}, **JOBS)
        incoming = ref_peaks
        if signal == "port":
            detector = MatchedFilterDetection.fit(rec, noise_levels=noise, seed=42, calibration_seed=42,
                                                  reference_tie_order=True, job_kwargs=JOBS)
            detector.enable_runtime_measure(False)
            def read(start, end):
                return rec.get_traces(start_frame=start, end_frame=end)
            chunks = []
            for vectors in detector.detect_chunks(read, rec.get_num_frames(), int(rec.sampling_frequency)):
                part = np.zeros(len(vectors[0]), dtype=ref_peaks.dtype)
                for k, v in zip(["sample_index", "channel_index", "z", "amplitude"], vectors):
                    part[k] = v.numpy()
                chunks.append(part)
            incoming = np.concatenate(chunks)
            np.save(args.output / "ordered_detector_peaks.npy", incoming)
        block = IterativeHDBSCAN(seed=42)
        result = block(rec, incoming, noise_levels=noise, job_kwargs=JOBS)
        selected = incoming[result.selected_indices]
        np.savez(args.output / f"{name}.npz", peaks=selected, labels=result.peak_labels,
                 unit_ids=result.unit_ids, shifts=result.time_shifts, selected_indices=result.selected_indices,
                 svd_components=result.svd_model.components_, features=result.peaks_svd, sparse_mask=result.sparse_mask)
        checks[name] = compare_assignments(reference, selected, result.unit_ids, result.peak_labels, result.time_shifts)
        checks[name]["incoming_event_order_matches_archive"] = bool(np.array_equal(incoming[KEY], ref_peaks[KEY]))
        checks[name]["selected_event_order_matches_archive"] = bool(np.array_equal(selected[KEY], reference["peaks"][KEY]))
        print(name, checks[name], flush=True)
    return dict(stage="iterative_hdbscan_clustering", recording="C14 first 30 seconds", job=os.environ.get("SLURM_JOB_ID"),
                spikeinterface=si.__version__, seed=42, reference=ref_report, checks=checks,
                passed=all(x["exact_partition"] and x["time_shift_differences"] == 0 for x in checks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["reference", "port"])
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    assert si.__version__ == "0.105.4"
    spec, window, path, _ = c14_inputs("first30s")
    inputs = json.loads((args.inputs / "inputs.json").read_text())
    assert sha256(path) == inputs["recording_sha256"] == window["sha256"] and inputs["reference_reproduces_archive"]
    raw, _ = make_recording(spec, window, path)
    args.output.mkdir(exist_ok=False)
    ref_peaks = np.load(args.inputs / "reference_peaks.npy")
    assert digest(ref_peaks) == inputs["archived_detector"]["sha256"]
    if args.mode == "reference":
        rec = recording(args.inputs, "reference", raw)
        noise = get_noise_levels(rec, return_in_uV=False, random_slices_kwargs={"seed": 42}, **JOBS)
        peaks, ids, labels, shifts = run_reference(rec, ref_peaks, noise)
        np.savez(args.output / "reference.npz", peaks=peaks, labels=labels, unit_ids=ids, shifts=shifts)
        audit = [json.loads(x) for x in (ARCHIVE / "stage_audit.jsonl").read_text().splitlines()]
        old = next(x["result"] for x in audit if x["stage"].endswith("find_clusters_from_peaks"))
        result = dict(reference_job=293022, job=os.environ.get("SLURM_JOB_ID"), clusters=len(ids), peaks=len(peaks),
                      assigned=int((labels >= 0).sum()), noise_sha256=digest(noise),
                      archive_ids_match=digest(ids)==old[0]["sha256"], archive_labels_match=digest(labels)==old[1]["sha256"],
                      archive_shifts_match=digest(shifts)==old[2]["time_shifts"]["sha256"])
    else:
        result = verify_port(args, raw, ref_peaks)
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)
    if args.mode == "port" and not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
