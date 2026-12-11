"""Run the archived port worker with stage tracing and controlled PyTorch reductions."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from dartsort.clustering.clustering import Clusterer, Refinement
from hpc_dartsort_port import main as port_worker
from torchbci.dartsort import sorter


def digest(array):
    arr = np.ascontiguousarray(array)
    return hashlib.sha256(arr.view(np.uint8)).hexdigest()


def install_trace(folder):
    sequence = []

    def record(name, result):
        labels = result.labels
        entry = dict(stage=name, events=len(result), times=digest(result.times_samples),
                     channels=digest(result.channels))
        if labels is not None:
            entry.update(labels=digest(labels), units=int(np.unique(labels[labels >= 0]).size))
            np.save(folder / f"{len(sequence):02d}-{name}-labels.npy", labels)
        sequence.append(entry)
        (folder / "stages.json").write_text(json.dumps(sequence, indent=2) + "\n")
        return result

    def wrap(module, name, use_class=False):
        func = getattr(module, name)

        def traced(*args, **kwargs):
            result = func(*args, **kwargs)
            label = type(args[0]).__name__ if use_class else name
            return record(label, result)

        setattr(module, name, traced)

    for name in ("detect", "cluster", "match"):
        wrap(sorter, name)
    wrap(Clusterer, "cluster", use_class=True)
    wrap(Refinement, "refine", use_class=True)


if __name__ == "__main__":
    trace = Path(sys.argv[3] + "-trace")
    trace.mkdir()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("Set the cuBLAS workspace before starting Python")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Any kernels lacking a deterministic implementation are recorded in the Slurm log.
    torch.use_deterministic_algorithms(True, warn_only=True)
    install_trace(trace)
    port_worker()
