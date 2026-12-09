"""Check benchmark arrays against DARTsort's final saved NPZ, not intermediate labels."""
import argparse
import json
from pathlib import Path
import numpy as np
from evaluate_spike_sorting import sha256

def verify(folder):
    proofs = []
    for i in (1, 2):
        run = folder / f"run-{i}"
        source = run / "sorter/dartsort_sorting.npz"
        d = np.load(source, allow_pickle=False)
        t, c = d["times_samples"], d["labels"]
        mapping = json.loads((run / "unit_id_mapping.json").read_text())
        ts, cs = [], []
        assert {int(v) for v in mapping.values()} == set(np.unique(c[c >= 0]).tolist())
        for normal, upstream in mapping.items():
            train = np.sort(t[c == int(upstream)], kind="stable")
            ts.append(train)
            cs.append(np.full(len(train), int(normal), dtype=np.int64))
        times, labels = np.concatenate(ts), np.concatenate(cs)
        order = np.argsort(times, kind="stable")
        assert np.array_equal(times[order], np.load(run / "spike_times.npy"))
        assert np.array_equal(labels[order], np.load(run / "spike_clusters.npy"))
        proofs.append({"run":i,"verified":True,"source_sha256":sha256(source),
                       "excluded_negative_labels":int(np.sum(c < 0)),"units":len(mapping)})
    (folder / "export_verification.json").write_text(json.dumps(proofs, indent=2)+"\n")
    print(json.dumps(proofs), flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    verify(p.parse_args().folder)
