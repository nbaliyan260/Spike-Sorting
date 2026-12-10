"""Paired CPU/GPU experiment on the saved SpikeSift 0.1.1 C14 configuration."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
import socket
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.io import loadmat
from spikesift import Recording, perform_spike_sorting
import spikesift._core as core
from hpc_spikesift_c14 import ROOT, c14_inputs, sha256, VERSIONS, version
from profile_spikesift_c14 import prepare, matches, BASE


class DeviceFilter:
    def __init__(self, path):
        self.lib = ctypes.CDLL(str(path.resolve()))
        self.lib.filter.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.lib.error_text.argtypes = [ctypes.c_int]
        self.lib.error_text.restype = ctypes.c_char_p
        self.check(self.lib.initialize())

    def check(self, code):
        if code:
            raise RuntimeError(self.lib.error_text(code).decode())

    def __call__(self, *, raw_data, filtered_data, narrow, wide, detection_polarity):
        rows, channels = raw_data.shape
        if not (raw_data.dtype == np.int16 and filtered_data.dtype == np.float32 and
                raw_data.flags.c_contiguous and filtered_data.flags.c_contiguous and
                filtered_data.flags.writeable and (narrow, wide, detection_polarity) == (3, 6, -1) and
                rows > 48 and filtered_data.shape == (rows - 48, channels)):
            raise ValueError("Expected the full C14 30 kHz int16 filter configuration")
        self.check(self.lib.filter(raw_data.ctypes.data, filtered_data.ctypes.data, rows, channels))


def run(args):
    if {k: version(k) for k in VERSIONS} != VERSIONS:
        raise ValueError("Reference environment differs from baseline")
    random.seed(42)
    np.random.seed(42)
    spec, window, raw, truth = c14_inputs("full")
    mat = loadmat(ROOT / spec["probe_file"])
    mask = mat["connected"].ravel().astype(bool)
    ids = mat["chanMap0ind"].ravel()[mask]
    positions = np.column_stack([mat[k].ravel() for k in ["xcoords", "ycoords"]])[mask]
    n = window["n_samples_per_channel"]
    if args.mode == "prepare":
        return prepare(args.binary, raw, spec, n, ids)
    cpu = core.apply_bandpass_filter
    gpu = None
    if args.mode in ["gpu", "validate", "pilot"]:
        gpu = DeviceFilter(args.library)
    rec = Recording(binary_file=str(args.binary), data_type="int16", probe_geometry=positions,
                    sampling_frequency=30000, num_samples=n)
    if args.mode == "pilot":
        rec.validate(verbose=False)
        results = []
        for offset, rows in [(0, 128), (6711, 17015), (n // 2, 19999)]:
            data = rec.read(start=offset, num_samples=rows)
            a = np.empty((rows - 48, len(ids)), np.float32)
            b = np.empty_like(a)
            kw = dict(raw_data=data, narrow=3, wide=6, detection_polarity=-1)
            cpu(filtered_data=a, **kw)
            gpu(filtered_data=b, **kw)
            results.append(dict(offset=offset, values=a.size, different=int(np.count_nonzero(a != b)),
                                max_error=float(np.max(np.abs(a-b)))))
        args.report.write_text(json.dumps(results, indent=2))
        print("pilot", results, flush=True)
        return

    time_filter = 0.
    n_calls = n_values = different = repeat_different = 0
    max_error = 0.
    detector = hashlib.sha256()
    detector_calls = 0
    unpatched_detect = core.detect_spike_peaks

    def detect(**kwargs):
        nonlocal detector_calls
        a = unpatched_detect(**kwargs)
        detector.update(len(a).to_bytes(8, "little"))
        detector.update(memoryview(np.ascontiguousarray(a, np.int64)).cast("B"))
        detector_calls += 1
        return a

    def measured(**kwargs):
        nonlocal time_filter, n_calls, n_values, different, repeat_different, max_error
        f = cpu if args.mode in ("cpu", "reftrace") else gpu
        start = perf_counter()
        f(**kwargs)
        time_filter += perf_counter() - start
        n_calls += 1
        out = kwargs["filtered_data"]
        n_values += out.size
        if args.mode == "validate":
            other = np.empty_like(out)
            kw = dict(kwargs, filtered_data=other)
            cpu(**kw)
            # Small slices bound temporary memory on the largest chunks.
            for start_row in range(0, len(out), 4096):
                part = slice(start_row, start_row + 4096)
                a, b = out[part], other[part]
                different += int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32)))
                max_error = max(max_error, float(np.max(np.abs(a-b))))
            gpu(**kw)
            for start_row in range(0, len(out), 4096):
                part = slice(start_row, start_row + 4096)
                repeat_different += int(np.count_nonzero(out[part].view(np.uint32) != other[part].view(np.uint32)))

    from contextlib import ExitStack
    params = json.loads((BASE / "parameters.json").read_text())
    params["verbose"] = False
    with ExitStack() as stack:
        stack.enter_context(patch.object(core, "apply_bandpass_filter", measured))
        if args.mode in ("reftrace", "validate"):
            stack.enter_context(patch.object(core, "detect_spike_peaks", detect))
        start = perf_counter()
        result = perform_spike_sorting(rec, **params)
        public = result.all_spikes()
        elapsed = perf_counter() - start
    times, labels = (np.load(BASE / file) for file in ("spike_times.npy","spike_clusters.npy"))
    mapping = json.loads((BASE / "unit_id_mapping.json").read_text())
    exact = set(public) == {int(i) for i in mapping.values()}
    for label, unit in mapping.items():
        exact = exact and np.array_equal(np.sort(public[int(unit)]), times[labels == int(label)])
    digest = hashlib.sha256()
    units = []
    for unit in sorted(public):
        t = np.sort(public[unit]).astype("<i8")
        digest.update(np.array([unit, len(t)], dtype="<i8").tobytes())
        digest.update(t.tobytes())
        m = matches(t, truth)
        units.append(dict(unit=int(unit), matched=m, extra=len(t)-m, missed=len(truth)-m,
                          accuracy=m/(len(t)+len(truth)-m)))
    info = dict(job=os.environ["SLURM_JOB_ID"], node=socket.gethostname(), mode=args.mode,
                filter_seconds=time_filter, sort_and_export_seconds=elapsed,
                calls=n_calls, values=n_values, exact_saved_baseline=bool(exact),
                groups=len(public), spikes=sum(map(len,public.values())),
                output_sha256=digest.hexdigest(), best_unit=max(units,key=lambda x:x["accuracy"]) if units else None)
    if args.mode in ["reftrace", "validate"]:
        info.update(detector_call_sha256=detector.hexdigest(), detector_calls=detector_calls)
    if args.mode == "validate":
        info.update(different_cpu_gpu_bits=different, different_gpu_replay_bits=repeat_different,
                    max_abs_error=max_error)
    args.report.write_text(json.dumps(info,indent=2)+"\n")
    print(info, flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare","pilot","cpu","gpu","validate","reftrace"])
    parser.add_argument("binary",type=Path)
    parser.add_argument("library",type=Path)
    parser.add_argument("report",type=Path)
    run(parser.parse_args())
