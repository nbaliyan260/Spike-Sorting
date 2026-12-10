"""Replay the published two-fit assignments and verify all eight label arrays."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/torchbci/dartsort"))
from consensus import refine_pair


class Fit(SimpleNamespace):
    def ephemeral_replace(self, **updates):
        return Fit(**(vars(self) | updates))


def load_fit(path):
    with np.load(path) as arrays:
        return Fit(**dict(arrays))


def main():
    for report in sorted((ROOT / "evidence/dartsort_consensus_20261210/port_pairs").glob("*.json")):
        data = json.loads(report.read_text())
        folder = ROOT / "exports" / f"{data['dataset']}_{data['window']}"
        a, b = (load_fit(folder / f"fit-{i}.npz") for i in (1, 2))
        for i, (primary, guide) in enumerate(((a, b), (b, a)), 1):
            reviewed = refine_pair(primary, guide)
            digest = hashlib.sha256(np.ascontiguousarray(reviewed.labels)).hexdigest()
            if digest != data["scores"][i - 1]["labels_sha256"]:
                raise ValueError(f"{folder.name}, primary {i}: HPC label hash differs")
            with np.load(folder / f"reviewed-{i}.npz") as saved:
                for key in ("times_samples", "channels", "labels"):
                    np.testing.assert_array_equal(saved[key], getattr(reviewed, key))
            print(f"{folder.name}, primary {i}: every reviewed label matches the HPC export")


if __name__ == "__main__":
    main()
