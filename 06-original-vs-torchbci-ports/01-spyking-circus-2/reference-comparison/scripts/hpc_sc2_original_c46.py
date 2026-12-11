"""Run the unmodified SpikeInterface sorter on the complete C46 recording."""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import spikeinterface
import spikeinterface.sorters as ss
import torch

from evaluate_spike_sorting import sha256
from hpc_herdingspikes_c14 import make_recording, paired_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.manifest.resolve().parents[2]
    spec, window, raw, _ = paired_inputs("full", args.manifest, root)
    assert spec["dataset"] == "C46" and sha256(raw) == window["sha256"]
    assert spikeinterface.__version__ == "0.105.4"
    recording, mapping = make_recording(spec, window, raw, root=root)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    params = ss.get_default_sorter_params("spykingcircus2")
    seed = params["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    params["job_kwargs"] = dict(n_jobs=4, chunk_duration="1s", max_threads_per_worker=1)
    params["cache_preprocessing"] = dict(mode="folder", folder=str(out / "cache"))
    Path(params["cache_preprocessing"]["folder"]).parent.mkdir(parents=True, exist_ok=True)
    (out / "parameters.json").write_text(json.dumps(params, indent=2))
    (out / "input_mapping.json").write_text(json.dumps(mapping, indent=2))
    sorting = ss.run_sorter("spykingcircus2", recording, folder=out/"sorter", verbose=True, **params)
    assert sorting.get_num_segments() == 1 and sorting.sampling_frequency == spec["sampling_frequency_hz"]
    vector = sorting.to_spike_vector()
    assert len(vector) and np.all(vector["segment_index"] == 0)
    times = vector["sample_index"]
    labels = vector["unit_index"]
    assert np.all(np.diff(times) >= 0) and times[0] >= 0 and times[-1] < window["n_samples_per_channel"]
    np.savez(out / "native.npz", spikes=vector, unit_ids=sorting.unit_ids)
    np.save(out / "spike_times.npy", times)
    np.save(out / "spike_clusters.npy", labels)
    (out/"run.json").write_text(json.dumps(dict(job=os.environ["SLURM_JOB_ID"], raw_sha256=window["sha256"],
        sorter_version=spikeinterface.__version__, spikes=len(times), units=len(sorting.unit_ids)), indent=2))


if __name__ == "__main__":
    main()
