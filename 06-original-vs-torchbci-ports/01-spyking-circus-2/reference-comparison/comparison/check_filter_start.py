"""Isolate filtering before the common median on the first C14 chunk and its 1,000-sample right margin."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.signal import sosfiltfilt
import torch
from torchbci.spykingcircus2 import BandpassCMR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_prefix", type=Path)
    parser.add_argument("channel_mapping", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = np.fromfile(args.raw_prefix, dtype="<i2").reshape(31000, 384)
    channels = json.loads(args.channel_mapping.read_text())["raw_channel_ids"]
    torch.set_num_threads(1)
    block = BandpassCMR()
    block.enable_runtime_measure(False)
    x = raw[:,channels].copy()
    # Fewer than 32 channels disables CMR in the port, exposing its per-channel bandpass output.
    parts = [block(torch.from_numpy(x[:,i:i+16]),0,1000).numpy() for i in range(0,len(channels),16)]
    port = np.concatenate(parts,axis=1)
    reference = sosfiltfilt(block._sos,x,axis=0)[:30000].astype("float32")
    locations = np.argwhere(reference != port)
    diff = np.abs(reference - port)
    deviations = dict(values=int(diff.size), changed=int(len(locations)), max_abs=float(diff.max()))
    if len(locations):
        frame,ch = map(int,locations[0])
        deviations["first_observed"] = dict(sample=frame, connected_channel_index=ch, raw_channel=channels[ch],
                                             reference=float(reference[frame,ch]), port=float(port[frame,ch]))
    full_port = block(torch.from_numpy(x),0,1000).numpy()
    ref_cmr = reference - np.median(reference, axis=1, keepdims=True)
    from_port = port - np.median(port, axis=1, keepdims=True)
    report = dict(scipy=scipy.__version__, torch=torch.__version__, raw_prefix_sha256=hashlib.sha256(
        args.raw_prefix.read_bytes()).hexdigest(), bandpass=deviations,
        after_reference=int(np.count_nonzero(full_port!=ref_cmr)),
        port_median_recreated_exactly=bool(np.array_equal(from_port,full_port)))
    args.output.write_text(json.dumps(report,indent=2)+"\n")

if __name__ == "__main__":
    main()
