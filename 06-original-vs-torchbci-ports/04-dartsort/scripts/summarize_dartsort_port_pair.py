"""Confirm local and HPC scoring and source provenance, then save a compact handover row."""
import argparse
import json
from pathlib import Path

import numpy as np
from evaluate_spike_sorting import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    folder = args.folder
    def read(name):
        return json.loads((folder / name).read_text())
    remote = read("benchmark_hpc.json")
    local = read("benchmark.json")
    assert len(local["accuracy"]) == 2 and local["accuracy"] == remote["accuracy"]
    repo = Path(__file__).resolve().parents[1] / "repos/torchbci-official/torchbci/dartsort"
    assert {f.name:sha256(f) for f in repo.glob("*.py")} == local["source"] == remote["source"]
    for key in ("R_units", "R_F1", "R_spikes", "reproducibility_score"):
        values = [r[key] for r in (remote["repeatability"], local["repeatability"],
                                    read("repeatability_proof.json"), read("repeatability_hpc.json"))]
        assert np.allclose(values, values[0], rtol=0, atol=2e-7), (key, values)
    verified = dict(dataset=local["dataset"], window=local["window"], implementation="TorchBCI DARTsort",
                    job=local["job"], accuracy=local["accuracy"],
                    repeatability=local["repeatability"]["reproducibility_score"],
                    units=[r["units"] for r in local["runs"]], spikes=[r["spikes"] for r in local["runs"]],
                    accuracy_tolerance_ms=1, repeatability_tolerance_samples=1, verified_local_and_hpc=True)
    args.output.write_text(json.dumps(verified, indent=2) + "\n")
    print(json.dumps(verified))


if __name__ == "__main__":
    main()
