"""Check the C14 cleaning block against SI on both saved matching-stage inputs."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import spikeinterface as si
from spikeinterface.core import NumpySorting, Templates, get_noise_levels
from spikeinterface.core.base import minimum_spike_dtype
from spikeinterface.preprocessing.motion import load_motion_info
from spikeinterface.sorters.internal.spyking_circus2 import final_cleaning_circus
from torchbci.spykingcircus2 import GreedyMerging
from hpc_c14_ks4_baseline import paired_accuracy
from verify_spykingcircus2_port_detection import ARCHIVE, JOBS, c14_inputs, make_recording, recording, sha256


def export(sorting):
    v = sorting.to_spike_vector()
    times = v["sample_index"]
    labels = sorting.unit_ids[v["unit_index"]]
    order = np.lexsort((labels, times))
    return times[order], labels[order], sorting.unit_ids


def archive_export():
    times = np.load(ARCHIVE / "spike_times.npy")
    normalized = np.load(ARCHIVE / "spike_clusters.npy")
    mapping = json.loads((ARCHIVE / "unit_id_mapping.json").read_text())
    labels = np.array([int(mapping[str(i)]) for i in normalized.ravel()])
    order = np.lexsort((labels, times.ravel()))
    return times.ravel()[order], labels[order], np.array([int(mapping[k]) for k in sorted(mapping, key=int)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assert si.__version__ == "0.105.4"
    spec, window, path, gt = c14_inputs("first30s")
    assert sha256(path) == window["sha256"]
    raw, _ = make_recording(spec, window, path)
    args.output.mkdir(exist_ok=False)
    paths = {}
    archive = archive_export()
    for signal, checkpoint, motion in (
        ("reference", "same_stage_input", ARCHIVE / "sorter/sorter_output/motion"),
        ("port", "torchbci_signal_path", Path("motion-324989.fit")),
    ):
        rec = recording(Path("detection-inputs-325014"), signal, raw)
        field = load_motion_info(motion)["motion"]
        displacement = float(np.max(np.abs(field.displacement[0])))
        data = np.load(Path("match-port-325068") / f"{checkpoint}.npz")
        spikes = data["spikes"]
        bank = Templates(data["templates"], rec.sampling_frequency, 15, unit_ids=data["unit_ids"],
                         sparsity_mask=data["mask"], channel_ids=rec.channel_ids, probe=rec.get_probe())
        noise = get_noise_levels(rec, return_in_uV=False, random_slices_kwargs={"seed": 42}, **JOBS)
        vector = np.zeros(len(spikes), dtype=minimum_spike_dtype)
        vector["sample_index"], vector["unit_index"] = spikes["sample_index"], spikes["cluster_index"]
        sorting = NumpySorting(vector, rec.sampling_frequency, bank.unit_ids)
        baseline = final_cleaning_circus(rec, sorting, bank, amplitude_scalings=spikes["amplitude"],
                                         noise_levels=noise, max_distance_um=max(50., 2*displacement), job_kwargs=JOBS)
        expected = export(baseline.sorting)
        block = GreedyMerging()
        result = block(rec, bank, spikes, max_motion_um=displacement, noise_levels=noise, job_kwargs=JOBS)
        actual = export(result.sorting)
        for kind, arrays in (("spikeinterface", expected), ("torchbci", actual)):
            np.savez(args.output / f"{signal}_{kind}.npz", samples=arrays[0], labels=arrays[1], unit_ids=arrays[2])
        equal = all(np.array_equal(x, y) for x, y in zip(expected, actual))
        archive_equal = all(np.array_equal(x, y) for x, y in zip(archive, actual))
        score = paired_accuracy(gt, {int(u): actual[0][actual[1] == u] for u in actual[2]}, 30)
        paths[signal] = dict(input_templates=len(bank.unit_ids), input_events=len(spikes),
                             input_active_units=int(len(np.unique(spikes["cluster_index"]))),
                             final_events=len(actual[0]), final_units=len(actual[2]), equal_to_si=equal,
                             equal_to_archive=archive_equal, paired_accuracy=score, max_motion_um=displacement,
                             merges=[dict(threshold=t, group=list(map(int, g)), new_id=int(u))
                                     for t, g, u in result.merge_history])
        print(signal, paths[signal], flush=True)
    report = dict(job=os.getenv("SLURM_JOB_ID"), spikeinterface=si.__version__, recording="C14 first 30 seconds",
                  input_sha256=window["sha256"], accuracy_tolerance_samples=30, paths=paths,
                  passed=all(p["equal_to_si"] for p in paths.values()) and paths["reference"]["equal_to_archive"])
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
