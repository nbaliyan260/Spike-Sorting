"""Negative, locally exclusive threshold crossings for TDC 2."""
import numpy as np
import torch
from spikeinterface.core.node_pipeline import PeakDetector, run_node_pipeline


class LocallyExclusiveDetection(PeakDetector):
    def __init__(self, recording, noise):
        super().__init__(recording, return_output=True)
        self.threshold = torch.as_tensor(5 * noise)
        coords = torch.as_tensor(recording.get_channel_locations(), dtype=torch.float64)
        self.near = torch.cdist(coords, coords, compute_mode="donot_use_mm_for_euclid_dist") <= 150.
        self.sweep = int(.0015 * recording.sampling_frequency)

    def get_margin(self):
        return self.sweep + 1

    def compute(self, traces, start_frame, end_frame, segment_index, max_margin):
        x = torch.as_tensor(traces)
        center = x[1:-1]
        t, c = torch.where((center <= -self.threshold) & (center < x[:-2]) & (center <= x[2:]))
        t += 1
        strength = x[t, c].abs() / self.threshold[c]
        keep = (t > self.sweep) & (t < len(x) - self.sweep - 1)
        lo = torch.searchsorted(t, t - self.sweep)
        hi = torch.searchsorted(t, t + self.sweep, right=True)
        for start in range(0, len(t), 512):
            rows = torch.arange(start, min(start + 512, len(t)))
            lengths = hi[rows] - lo[rows]
            left = torch.repeat_interleave(rows, lengths)
            offsets = lo[rows] - (lengths.cumsum(0) - lengths)
            right = torch.arange(len(left)) + offsets[left - start]
            # Equal normalized amplitudes at the same sample survive on both channels.
            suppressed = (strength[right] > strength[left]) | (
                (strength[right] == strength[left]) & (t[right] < t[left]))
            keep[left[suppressed & self.near[c[left], c[right]]]] = False
        t, c = t[keep], c[keep]
        peaks = np.zeros(len(t), dtype=self.get_dtype())
        peaks["sample_index"], peaks["channel_index"] = t.numpy(), c.numpy()
        peaks["amplitude"], peaks["segment_index"] = x[t, c].numpy(), segment_index
        return (peaks,)


def detect_candidates(recording, noise, jobs, check_reference):
    node = LocallyExclusiveDetection(recording, noise)
    peaks = run_node_pipeline(recording, [node], jobs, job_name="TDC 2 locally exclusive peaks",
                              squeeze_output=True, gather_mode="memory", names=["peaks"])
    if check_reference:
        from spikeinterface.sortingcomponents.peak_detection import detect_peaks
        reference = detect_peaks(recording, method="locally_exclusive", method_kwargs=dict(
            noise_levels=noise, peak_sign="neg", detect_threshold=5., exclude_sweep_ms=1.5,
            radius_um=150.), job_kwargs=jobs)
        if not len(peaks) or not np.array_equal(peaks, reference):
            raise ValueError(f"Detection parity failed on shared traces: {len(peaks)} vs {len(reference)}")
    return peaks
