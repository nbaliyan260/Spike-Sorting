"""Compare two complete full-C14 traces per peak-detection setting."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from compare_lupin_port import agreement
from evaluate_spike_sorting import load_run, sha256
from hpc_c14_ks4_baseline import save_report
from verify_c14_benchmark import independent_best_cluster


def compare_pair(folders, inputs, truth):
    stages = [[json.loads(line) for line in (f / "stages.jsonl").read_text().splitlines()] for f in folders]
    stage_names = [s["stage"] for s in stages[0]]
    assert stage_names == [s["stage"] for s in stages[1]]
    assert {"whitening matrix", "motion estimate", "preprocessed signal", "prototype selected examples",
            "prototype shape", "detected matched_filtering", "clustering", "template matching"} <= set(stage_names)
    counts = Counter()
    comparisons = []
    for left, right in zip(*stages):
        name = left["stage"]
        counts[name] += 1
        row = dict(stage=name, occurrence=counts[name], identical=left==right)
        if "count" in left:
            row["counts"] = [left["count"],right["count"]]
        comparisons.append(row)
    shared = {}
    for name in ("prototype candidate pool", "prototype selected examples"):
        if name in stage_names:
            events = [np.load(f / (name+".npy")) for f in folders]
            # Count matching (segment, sample, channel) events with their multiplicities.
            multisets = [Counter(map(tuple, a.tolist())) for a in events]
            shared[name] = dict(counts=[len(a) for a in events],
                                same_events=sum((multisets[0] & multisets[1]).values()))
    outputs, records, configs = [], [], []
    for f in folders:
        record = json.loads((f / "trial.json").read_text())
        assert record["node"] == inputs["node"] and record["data_sha256"] == inputs["raw_sha256"]
        assert record["versions"] == inputs["versions"]
        for key in ("spike_times", "spike_clusters"):
            assert sha256(f / (key+".npy")) == record[key+"_sha256"]
        output = load_run(f, inputs["frames"])
        check = independent_best_cluster(truth, *output[:2], tolerance=30)
        assert all(record["accuracy"][k] == v for k,v in check.items())
        outputs.append(output)
        records.append(record)
        config = json.loads((f / "parameters.json").read_text())
        config["cache_preprocessing"].pop("folder")
        configs.append(config)
    assert configs[0] == configs[1]
    equal = [bool(np.array_equal(outputs[0][i],outputs[1][i])) for i in (0,1)]
    return dict(trials=records, comparisons=comparisons, shared_prototype_events=shared,
                first_different_checkpoint=next((c["stage"] for c in comparisons if not c["identical"]),None),
                exact_times=equal[0], exact_labels=equal[1], agreement=agreement(*outputs)), configs[0]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    inputs=json.loads((root / "reports/sc2_c14_calibration_351441/input.json").read_text())
    spec=json.loads((root / "benchmarks/c14/dataset.json").read_text())
    gt=root / "Data Sets/c14" / Path(spec["ground_truth_file"]).name
    assert sha256(gt)==spec["metadata_sha256"][gt.name]
    truth=np.sort(np.load(gt).ravel().astype(np.int64))
    result, configs = {}, []
    for condition in ("usual","deterministic"):
        pair, params = compare_pair([args.folder/f"{condition}-{i}" for i in (1,2)],inputs,truth)
        result[condition]=pair
        configs.append(params)
    assert configs[0].pop("deterministic_peaks_detection") is False
    assert configs[1].pop("deterministic_peaks_detection") is True
    assert configs[0] == configs[1]
    mappings = [json.loads(f.read_text()) for f in args.folder.glob("*/input_mapping.json")]
    assert len(mappings)==4 and all(m == mappings[0] for m in mappings)
    reference=root/"results/c14_full_spykingcircus2_seeded_parallel_293029/run-1"
    if reference.is_dir():
        result["matches_prior_deterministic_run"] = all(
            sha256(reference/(key+".npy")) == trial[key+"_sha256"]
            for trial in result["deterministic"]["trials"] for key in ("spike_times","spike_clusters"))
    save_report(args.folder/"comparison.json",result)


if __name__=="__main__":
    main()
