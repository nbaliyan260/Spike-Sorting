"""Verify the intervention and the original per-recording driver before sorting."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import spikeinterface
from spikeinterface.preprocessing import bandpass_filter, common_reference
from spikeinterface.sorters import get_default_sorter_params
from torchbci.spykingcircus2 import recording as adapter
from evaluate_spike_sorting import sha256
from hpc_herdingspikes_c14 import c14_inputs, make_recording


def main():
    root, previous, output = map(Path,sys.argv[1:])
    recorded = json.loads((previous / "report.json").read_text())
    source = Path(adapter.__file__).resolve().parent
    if source != root.resolve() / "torchbci/spykingcircus2":
        raise ValueError(f"Wrong port imported from {source}")
    actual = {f.name:sha256(f) for f in source.glob("*.py")}
    assert actual.keys() == recorded["source_sha256"].keys()
    assert [k for k in actual if actual[k] != recorded["source_sha256"][k]] == ["recording.py"]
    assert sha256(root / "hpc_sc2_port_pair.py") == recorded["runner_sha256"]
    assert sha256(Path(sys.modules["evaluate_spike_sorting"].__file__)) == recorded["evaluator_sha256"]
    assert spikeinterface.__version__ == recorded["runs"][0]["spikeinterface"]
    assert torch.__version__ == recorded["runs"][0]["torch"]
    torch.set_num_threads(1)
    spec, window, raw, _ = c14_inputs("full")
    assert recorded["input_sha256"] == window["sha256"]
    rec,_ = make_recording(spec,window,raw)
    params = get_default_sorter_params("spykingcircus2")["filtering"]
    target = common_reference(bandpass_filter(rec,dtype="float32",**params))
    experimental = adapter.BandpassRecording(rec)
    frames = rec.get_num_frames()
    for start in [0, 175000, frames-2000]:
        end = start+2000
        ref = target.get_traces(start_frame=start,end_frame=end)
        new = experimental.get_traces(start_frame=start,end_frame=end)
        np.testing.assert_array_equal(ref,new)
    output.write_text(json.dumps(dict(original_filter_params=params, version=spikeinterface.__version__,
        torch=torch.__version__, archive_job=recorded["job"], worker_source_sha256=recorded["runner_sha256"],
        code_sha256=actual, original_filter_and_median_exact_on_3_windows=True,
        frames=frames, input_sha256=window["sha256"]),indent=2)+"\n")


if __name__ == "__main__":
    main()
