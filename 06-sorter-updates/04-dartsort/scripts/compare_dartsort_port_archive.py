"""Compare saved detector arrays with NaN-aware equality and unpacked model tensors."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import h5py
import numpy as np


def compare_arrays(a, b):
    if a.shape != b.shape:
        return {"shapes": [a.shape, b.shape]}
    total = 0
    first = None
    for start in range(0, len(a), 4096):
        x, y = a[start:start + 4096], b[start:start + 4096]
        different = x != y
        if np.issubdtype(x.dtype, np.floating):
            different &= ~(np.isnan(x) & np.isnan(y))
        count = int(different.sum())
        if count and first is None:
            idx = np.unravel_index(different.argmax(), different.shape)
            first = [start + int(idx[0]), *map(int, idx[1:])]
        total += count
    return {"shape": a.shape, "different_values": total, "first_difference": first}


def model_content(path):
    with zipfile.ZipFile(path) as archive:
        return {name.split("/", 1)[1]: hashlib.sha256(archive.read(name)).hexdigest()
                for name in archive.namelist() if "/data/" in name or name.endswith("/data.pkl")}


def compare(pair):
    a, b = [pair / f"run-{i}" / "sorter" for i in (1, 2)]
    report = {"pair": str(pair), "models": {}, "subtraction": {}}
    for model in sorted((a / "subtraction_models").glob("*.pt")):
        x, y = model_content(model), model_content(b / "subtraction_models" / model.name)
        report["models"][model.name] = {"compared": len(set(x) | set(y)),
            "different_entries": sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))}
    with h5py.File(a / "subtraction.h5") as x, h5py.File(b / "subtraction.h5") as y:
        for key in ("times_samples", "channels", "time_shifts", "collisioncleaned_voltages",
                    "denoised_ptp_amplitudes", "point_source_localizations",
                    "collisioncleaned_tpca_features", "residual_times_seconds", "residual"):
            report["subtraction"][key] = compare_arrays(x[key], y[key])
    report["motion_file_identical"] = (a / "motion.pkl").read_bytes() == (b / "motion.pkl").read_bytes()
    report["stage_counts"] = [json.loads((d / "stage_counts.json").read_text()) for d in (a, b)]
    with np.load(a / "matching1_models/template_data.npz") as x, np.load(b / "matching1_models/template_data.npz") as y:
        report["template_shapes"] = [x["templates"].shape, y["templates"].shape]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.pair), indent=2))
