"""Compare downloaded OMP checkpoints by unit ID and sample, retaining multiplicity."""
import argparse
from collections import Counter
import hashlib
import json

import numpy as np


def events(checkpoint):
    spikes = checkpoint["spikes"]
    ids = checkpoint["unit_ids"][spikes["cluster_index"]]
    return Counter(zip(spikes["segment_index"].tolist(), spikes["sample_index"].tolist(), ids.tolist()))


def compare(left, right):
    a, b = events(left), events(right)
    common = sum((a & b).values())
    counts = [sum(counter.values()) for counter in (a, b)]
    spike_key = ["segment_index", "sample_index", "cluster_index", "channel_index", "amplitude"]
    same_ids = np.array_equal(left["unit_ids"], right["unit_ids"])
    x, y = (np.sort(item["spikes"], order=spike_key) for item in (left, right))
    return dict(events=counts, shared_events=common, only_left=counts[0]-common, only_right=counts[1]-common,
                event_f1=2*common/sum(counts) if sum(counts) else 1.,
                equal_spikes_including_amplitudes=bool(same_ids and np.array_equal(x, y)),
                equal_template_banks=all(np.array_equal(left[k], right[k]) for k in ("unit_ids", "mask", "templates")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archived_reference", "port_on_reference_input", "reference_on_port_input", "port_on_port_input"):
        parser.add_argument(key)
    args = parser.parse_args()
    archive, port_a, reference_b, port_b = (np.load(path, allow_pickle=False) for path in vars(args).values())
    result = dict(artifacts=vars(args), stage="template matching before final cleanup", recording="C14 first 30 seconds",
                  reference_input=compare(archive, port_a), torchbci_input=compare(reference_b, port_b),
                  between_input_paths=compare(archive, port_b),
                  reference_spike_sha256=hashlib.sha256(archive["spikes"].tobytes()).hexdigest())
    print(json.dumps(result, indent=2))
