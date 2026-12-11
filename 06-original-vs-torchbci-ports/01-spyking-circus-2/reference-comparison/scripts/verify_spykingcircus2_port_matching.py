"""Check C14 matching against the matching-stage output of the archived seed-42 pilot."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import spikeinterface as si
from sklearn.decomposition import TruncatedSVD
from spikeinterface.core import get_noise_levels
from spikeinterface.sortingcomponents.clustering.tools import get_templates_from_peaks_and_svd, remove_small_cluster
from spikeinterface.sortingcomponents.matching import find_spikes_from_templates
from spikeinterface.sortingcomponents.tools import clean_templates
from verify_spykingcircus2_port_clustering import CLEAN
from verify_spykingcircus2_port_detection import ARCHIVE, JOBS, c14_inputs, digest, make_recording, recording, sha256


def reference_bank(rec, data, noise, num_candidates):
    model = TruncatedSVD(n_components=5)
    model.components_ = data["svd_components"]
    peaks, labels = data["peaks"], data["labels"].copy()
    dense, support, spread = get_templates_from_peaks_and_svd(
        rec, peaks, labels, .5, 1.5, model, data["features"], data["sparse_mask"],
        operator="median", return_max_std_per_channel=True)
    bank = clean_templates(dense.to_sparse(support), noise_levels=noise, max_std_per_channel=spread,
                           verbose=False, **CLEAN)
    labels[~np.isin(labels, bank.unit_ids)] = -1
    _, keep = remove_small_cluster(rec, peaks, labels, min_firing_rate=.1,
                                   subsampling_factor=num_candidates / len(peaks))
    return bank.select_units(keep)


def verify_port(args, raw, count):
    import torch
    from torchbci.spykingcircus2 import OrthogonalMatchingPursuit, matching_templates
    from torchbci.spykingcircus2.clustering import ClusterResult

    torch.set_num_threads(1)
    assert json.loads((args.reference / "report.json").read_text())["passed"]
    reference = np.load(args.reference / "reference.npz")
    checks = {}
    for name, signal in [("same_stage_input", "reference"), ("torchbci_signal_path", "port")]:
        rec = recording(args.inputs, signal, raw)
        data = np.load(args.clusters / f"{name}.npz")
        peaks = data["peaks"]
        assert len(peaks) == count
        noise = get_noise_levels(rec, return_in_uV=False, random_slices_kwargs={"seed": 42}, **JOBS)
        model = TruncatedSVD(n_components=5)
        model.components_ = data["svd_components"]
        # This checkpoint already contains the selected peaks in cluster-input order.
        clusters = ClusterResult(np.arange(len(peaks)), data["unit_ids"], data["labels"], data["shifts"],
                                 model, data["features"], data["sparse_mask"])
        bank = matching_templates(rec, peaks, clusters, noise)
        block = OrthogonalMatchingPursuit(rec, bank)
        block.enable_runtime_measure(False)
        spikes = block.match_recording(rec, int(rec.get_sampling_frequency()))
        np.savez(args.output / f"{name}.npz", spikes=spikes, unit_ids=bank.unit_ids, mask=bank.sparsity.mask,
                 templates=bank.templates_array)
        expected = reference["spikes"]
        fields = ["segment_index", "sample_index", "cluster_index", "channel_index"]
        def canonical(events):
            return np.sort(events, order=fields + ["amplitude"])
        a, b = canonical(spikes), canonical(expected)
        exact = np.array_equal(a[fields], b[fields])
        maximum = float(np.max(np.abs(a["amplitude"] - b["amplitude"]))) if exact else None
        same_ids = np.array_equal(bank.unit_ids, reference["unit_ids"])
        same_support = np.array_equal(bank.sparsity.mask, reference["mask"])
        same_waveforms = (same_support and np.allclose(bank.templates_array, reference["templates"],
                                                       atol=1e-4, rtol=1e-5))
        amps_pass = exact and np.allclose(a["amplitude"], b["amplitude"], atol=1e-4, rtol=1e-5)
        checks[name] = dict(templates=len(bank.unit_ids), events=len(spikes), identities_match=exact,
                            same_unit_ids=same_ids, same_support=same_support, waveforms_match=bool(same_waveforms),
                            maximum_amplitude_error=maximum, amplitudes_match=bool(amps_pass),
                            passed=bool(same_ids and same_waveforms and amps_pass))
        print(name, checks[name], flush=True)
    return dict(paths=checks, passed=all(c["passed"] for c in checks.values()),
                reference_job=json.loads((args.reference / "report.json").read_text())["job"],
                absolute_tolerance=1e-4, relative_tolerance=1e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["reference", "native-reference", "port"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--inputs", type=Path, default=Path("detection-inputs-325014"))
    parser.add_argument("--clusters", type=Path, default=Path("cluster-port-325036"))
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    assert si.__version__ == "0.105.4"
    spec, window, raw_path, _ = c14_inputs("first30s")
    assert sha256(raw_path) == window["sha256"]
    raw, _ = make_recording(spec, window, raw_path)
    cluster_report = json.loads((args.clusters / "report.json").read_text())
    assert cluster_report["passed"]
    count = cluster_report["reference"]["peaks"]  # all detected peaks selected on this 30 s pilot
    args.output.mkdir(exist_ok=False)
    if args.mode in ("reference", "native-reference"):
        native = args.mode == "native-reference"
        rec = recording(args.inputs, "port" if native else "reference", raw)
        data = np.load(args.clusters / ("torchbci_signal_path.npz" if native else "same_stage_input.npz"))
        noise = get_noise_levels(rec, return_in_uV=False, random_slices_kwargs={"seed":42}, **JOBS)
        bank = reference_bank(rec, data, noise, count)
        spikes = find_spikes_from_templates(rec, bank, "circus-omp", method_kwargs={"shared_memory": False}, job_kwargs=JOBS)
        np.savez(args.output / "reference.npz", spikes=spikes, unit_ids=bank.unit_ids, mask=bank.sparsity.mask,
                 templates=bank.templates_array)
        lines = [json.loads(x) for x in (ARCHIVE / "stage_audit.jsonl").read_text().splitlines()]
        log = next(x for x in lines if x["stage"].endswith("find_spikes_from_templates"))
        result = dict(templates=len(bank.unit_ids), events=len(spikes), template_sha256=digest(bank.templates_array),
                      spike_sha256=digest(spikes), archive_job=293022)
        result["passed"] = (result["template_sha256"] == log["args"][1]["templates"]["sha256"]
                            and result["spike_sha256"] == log["result"]["sha256"])
        if native:
            result["matches_archived_input_result"] = result.pop("passed")
            result["input"] = "TorchBCI corrected signal and clustering checkpoint"
    else:
        result = verify_port(args, raw, count)
    result.update(job=os.environ.get("SLURM_JOB_ID"), recording="C14 first 30 seconds", seed=42,
                  sha256=window["sha256"], spikeinterface=si.__version__)
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)
    if result.get("passed") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
