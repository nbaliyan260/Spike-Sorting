"""Verify fitted whitening weights and the ported filter-to-whitening path on C14."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import spikeinterface
from spikeinterface.preprocessing import bandpass_filter, common_reference, whiten
from spikeinterface.sorters import get_default_sorter_params

from evaluate_spike_sorting import sha256
from hpc_herdingspikes_c14 import c14_inputs, make_recording
from torchbci.spykingcircus2 import BandpassCMR, LocalWhitening


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    assert spikeinterface.__version__ == "0.105.4"
    spec, window, raw, _ = c14_inputs("first30s")
    assert sha256(raw) == window["sha256"]
    rec, _ = make_recording(spec, window, raw)
    fs, total = spec["sampling_frequency_hz"], rec.get_num_frames()
    params = get_default_sorter_params("spykingcircus2")
    filtered = common_reference(bandpass_filter(rec, dtype="float32", **params["filtering"]))
    ref = whiten(filtered, dtype="float32", seed=42, **params["whitening"])
    front = BandpassCMR(fs)
    front.enable_runtime_measure(False)

    def read_filtered(start, end):
        lo, hi = max(0, start - front.margin_samples), min(total, end + front.margin_samples)
        raw_chunk = rec.get_traces(start_frame=lo, end_frame=hi)
        return front(torch.from_numpy(raw_chunk), start - lo, hi - end)

    block = LocalWhitening.fit(read_filtered, total, fs, rec.get_channel_locations(), seed=42)
    block.enable_runtime_measure(False)
    ref_weights = np.asarray(ref._kwargs["W"], dtype=np.float32)
    weights = block.weights.numpy()
    # Fixed float32 tolerances for fitted ZCA coefficients and whitened amplitudes.
    watol, wrtol, atol, rtol = 1e-5, 1e-5, 1e-4, 1e-5
    weight_bad = int((~np.isclose(weights, ref_weights, atol=watol, rtol=wrtol)).sum())
    worst, bad, count = 0., 0, 0
    for start in range(0, total, fs):
        end = min(total, start + fs)
        expected = ref.get_traces(start_frame=start, end_frame=end)
        actual = block(read_filtered(start, end)).numpy()
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        worst = max(worst, float(np.max(np.abs(actual - expected))))
        bad += int((~np.isclose(actual, expected, atol=atol, rtol=rtol)).sum())
        count += actual.size
    result = dict(stage="filter_cmr_local_whitening", recording="C14 first 30 s",
                  job=os.environ.get("SLURM_JOB_ID"), sha256=window["sha256"],
                  spikeinterface=spikeinterface.__version__, torch=str(torch.__version__),
                  weights_compared=int(weights.size), weights_outside_tolerance=weight_bad,
                  max_weight_error=float(np.max(np.abs(weights-ref_weights))),
                  weight_atol=watol, weight_rtol=wrtol, sample_atol=atol, sample_rtol=rtol,
                  samples=total, channels=rec.get_num_channels(), values_compared=count,
                  values_outside_tolerance=bad, max_sample_error=worst, passed=not (bad or weight_bad))
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
