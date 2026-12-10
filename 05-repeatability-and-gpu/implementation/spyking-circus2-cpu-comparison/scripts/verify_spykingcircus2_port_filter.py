"""Compare every sample of the first 30 s of C14 with the pinned sorter front end."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import spikeinterface
from spikeinterface.preprocessing import bandpass_filter, common_reference
from spikeinterface.sorters import get_default_sorter_params
import torch

from evaluate_spike_sorting import sha256
from hpc_herdingspikes_c14 import c14_inputs, make_recording
from torchbci.spykingcircus2 import BandpassCMR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    if spikeinterface.__version__ != "0.105.4":
        raise RuntimeError("Use the original C14 SpikeInterface 0.105.4 environment")
    spec, window, raw, _ = c14_inputs("first30s")
    if sha256(raw) != window["sha256"]:
        raise ValueError("Unexpected recording checksum")
    recording, mapping = make_recording(spec, window, raw)
    fs = spec["sampling_frequency_hz"]
    params = get_default_sorter_params("spykingcircus2")["filtering"]
    filtered = bandpass_filter(recording, dtype="float32", **params)
    reference = common_reference(filtered)
    block = BandpassCMR(fs)
    block.enable_runtime_measure(False)
    if filtered.margin_samples != block.margin_samples:
        raise ValueError(f"Reference margin {filtered.margin_samples}, port {block.margin_samples}")
    total = recording.get_num_frames()
    atol, rtol = 1e-4, 1e-6
    worst, mismatch, count = 0.0, 0, 0
    for start in range(0, total, fs):
        end = min(start + fs, total)
        lo = max(0, start - block.margin_samples)
        hi = min(total, end + block.margin_samples)
        traces = recording.get_traces(start_frame=lo, end_frame=hi)
        actual = block(torch.from_numpy(traces), start - lo, hi - end).numpy()
        expected = reference.get_traces(start_frame=start, end_frame=end)
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise ValueError("Port output dimensions or dtype differ from reference")
        worst = max(worst, float(np.max(np.abs(actual - expected))))
        mismatch += int(np.count_nonzero(~np.isclose(actual, expected, rtol=rtol, atol=atol)))
        count += expected.size
    report = dict(stage="bandpass_and_common_median_reference", recording="C14 first 30 s",
                  job=os.environ.get("SLURM_JOB_ID"), sha256=window["sha256"],
                  spikeinterface=spikeinterface.__version__, torch=str(torch.__version__),
                  parameters=params, samples=total, connected_channels=len(mapping["raw_channel_ids"]),
                  chunk_samples=fs, margin_samples=block.margin_samples, values_compared=count,
                  absolute_tolerance=atol, relative_tolerance=rtol, maximum_absolute_error=worst,
                  values_outside_tolerance=mismatch, passed=mismatch == 0)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    if mismatch:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
