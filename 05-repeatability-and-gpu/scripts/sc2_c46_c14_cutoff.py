"""Replay the archived full-C46 CPU port and score the frozen C14 amplitude rule."""

import argparse
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from evaluate_spike_sorting import count_matches, metrics, sha256
from hpc_c14_ks4_baseline import save_report
from verify_c14_benchmark import independent_best_cluster


def score(truth, times, unit):
    matches = count_matches(truth, times, 30)
    result = metrics(matches, len(times) - matches, len(truth) - matches)
    if len(times):
        verify = independent_best_cluster(truth, times, np.full(len(times), unit), 30)
        assert all(result[k] == verify[k] for k in ("tp", "fp", "fn", "accuracy"))
    return result


def run(study, c46, archive, c14_rule):
    import hpc_sc2_port_pair
    import torchbci.spykingcircus2.sorter as sorter
    from hpc_sc2_port_pair import run_worker
    from hpc_herdingspikes_c14 import paired_inputs

    if os.environ.get("SLURM_CPUS_PER_TASK") != "4":
        raise ValueError("Expected four CPUs as in the C46 archive")
    rule = json.loads(c14_rule.read_text())["weak_fit_check"]
    cutoff = rule["selected_cutoff"]
    assert cutoff == 1.0 and rule["native_lower_bound"] == 0.6
    expected = json.loads((archive / "report.json").read_text())
    manifest = c46 / "benchmarks/c46/dataset.json"
    spec, window, raw, truth = paired_inputs("full", manifest, c46)
    truth = np.sort(truth)
    assert (
        expected["window"] == "full"
        and expected["exact_spike_times_and_ids"]
        and sha256(raw) == window["sha256"] == expected["input_sha256"]
    )
    assert sha256(hpc_sc2_port_pair.__file__) == expected["runner_sha256"]
    for filename, digest in expected["source_sha256"].items():
        assert sha256(Path(sorter.__file__).parent / filename) == digest, filename
    target = expected["runs"][0]["accuracy"]["matched_unit"]
    assert target == 557 and len(truth) == 6803
    original = sorter.GreedyMerging.forward
    captured = {}

    def capture(self, recording, templates, spikes, *args, **kwargs):
        cleaned = original(self, recording, templates, spikes, *args, **kwargs)
        # Match event identities to the final, independently archived unit. If
        # cleaning altered this train, do not silently align amplitudes by row.
        rows = templates.unit_ids[spikes["cluster_index"]] == target
        order = np.argsort(spikes["sample_index"][rows], kind="stable")
        times = spikes["sample_index"][rows][order]
        amplitudes = spikes["amplitude"][rows][order]
        final = cleaned.sorting.get_unit_spike_train(target)
        if not np.array_equal(times, final) or not np.all(np.diff(times) > 0):
            raise ValueError(
                "C46 target train changed during cleaning or has ambiguous timestamps"
            )
        assert np.isfinite(amplitudes).all() and np.all(amplitudes > 0.6)
        captured.update(times=times.copy(), amplitudes=amplitudes.copy())
        return cleaned

    with tempfile.TemporaryDirectory(prefix="sc2-c46-replay-", dir=study) as scratch:
        folder = Path(scratch) / "replay"
        with patch.object(sorter.GreedyMerging, "forward", capture):
            run_worker("full", folder, manifest)
        with np.load(folder / "native.npz", allow_pickle=False) as replay:
            for number, saved in enumerate(expected["runs"], 1):
                path = archive / f"run-{number}" / "native.npz"
                assert sha256(path) == saved["native.npz_sha256"]
                with np.load(path, allow_pickle=False) as historical:
                    for field in ("spikes", "unit_ids"):
                        assert np.array_equal(replay[field], historical[field]), (
                            number,
                            field,
                        )
    times, amplitudes = captured["times"], captured["amplitudes"]
    retained = amplitudes > cutoff
    before, after = score(truth, times, target), score(truth, times[retained], target)
    assert all(
        before[k] == expected["runs"][0]["accuracy"][k]
        for k in ("tp", "fp", "fn", "accuracy")
    )
    assert before["tp"] - after["tp"] + before["fp"] - after["fp"] == int(
        (~retained).sum()
    )
    data = study / "unit557_fitted_amplitudes.npz"
    np.savez_compressed(data, sample_index=times, fitted_amplitude=amplitudes)
    save_report(
        study / "cutoff_result.json",
        dict(
            dataset="full C46",
            unit=target,
            ground_truth=len(truth),
            c14_rule_sha256=sha256(c14_rule),
            keep_fitted_amplitude_strictly_above=cutoff,
            archive_sha256=sha256(archive / "report.json"),
            input_sha256=window["sha256"],
            truth_sha256=sha256(c46 / spec["ground_truth_file"]),
            native_exports_matched=[1, 2],
            saved_events_sha256=sha256(data),
            total_flagged=int((~retained).sum()),
            before=before,
            after=after,
            extra_spikes_removed=before["fp"] - after["fp"],
            known_matches_lost=before["tp"] - after["tp"],
            accuracy_change_percentage_points=100
            * (after["accuracy"] - before["accuracy"]),
            job=os.environ["SLURM_JOB_ID"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("study", "c46", "archive", "c14_rule"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.study, args.c46, args.archive, args.c14_rule)
