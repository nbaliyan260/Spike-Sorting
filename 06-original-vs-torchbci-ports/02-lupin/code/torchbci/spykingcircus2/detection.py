"""Matched-filter peak detection for the negative-spike, single-segment SC2 pipeline."""
from functools import lru_cache

import numpy as np
import torch

from ..block.block import Block


@lru_cache(maxsize=1)
def _reference_frame_sort():
    # Numba's quicksort has a specific equal-key order. The upstream peak
    # sampler subsequently draws rows by index, making that order observable.
    from numba import njit

    @njit
    def argsort(frames):
        return np.argsort(frames)

    return argsort


class MatchedFilterDetection(Block):
    """Use a calibrated prototype to find local maxima that win against nearby channels."""

    def __init__(self, prototype, positions_um, sampling_frequency, ms_before=0.5,
                 exclude_sweep_ms=1.5, radius_um=50., reference_tie_order=False):
        super().__init__()
        prototype = torch.as_tensor(prototype, dtype=torch.float32)
        positions = torch.as_tensor(positions_um, dtype=torch.float64, device=prototype.device)
        if positions.ndim != 2 or not len(positions) or not positions.isfinite().all():
            raise ValueError("Expected finite probe coordinates in channel order")
        if sampling_frequency <= 0 or exclude_sweep_ms <= 0 or radius_um < 0:
            raise ValueError("Invalid sampling frequency, exclusion interval or probe radius")
        self.reference_tie_order = reference_tie_order
        self.nbefore = int(round(ms_before * sampling_frequency / 1000))
        self.sweep = int(exclude_sweep_ms * sampling_frequency / 1000)
        if (prototype.ndim != 1 or not 0 <= self.nbefore < len(prototype) or
                not prototype.isfinite().all() or prototype[self.nbefore] >= 0):
            raise ValueError("Expected a finite waveform with a negative spike at ms_before")
        self.register_buffer("prototype", prototype / torch.linalg.vector_norm(prototype))
        self.sampling_frequency = float(sampling_frequency)
        distances = torch.cdist(positions, positions)
        self.register_buffer("neighbours", distances <= radius_um)
        depths = torch.linspace(0, 120, 5, dtype=positions.dtype, device=positions.device)
        distance3d = (distances.square() + depths[:, None, None].square()).sqrt()
        weights = (-distance3d / 2.5).exp().float()
        # Each hypothetical source is first normalized over observed channels.
        # The float32 operations (including very small weights) follow the reference.
        def normalize(w):
            return torch.nan_to_num(w / w.square().sum(1, keepdim=True).sqrt(), posinf=0.)
        weights = normalize(weights)
        weights[weights < 0.5 / len(positions)**0.5] = 0
        weights = normalize(weights)
        self.register_buffer("weights", weights.flatten(0, 1).to_sparse_csr())
        self.register_buffer("thresholds", torch.zeros((len(depths), len(positions)), device=positions.device))
        self.margin = self.sweep + len(prototype) + 1

    @classmethod
    def fit(cls, recording, noise_levels=None, seed=42, deterministic_prototype=True,
            calibration_seed=42, job_kwargs=None, reference_tie_order=False):
        """Fit on a corrected SI recording, reusing its SC2 prototype-training routines.

        Pass pre-cache corrected-signal noise levels if available. Otherwise
        estimate them from the supplied motion-corrected recording. The
        default reproduces the controlled benchmark. For upstream sampling use
        deterministic_prototype=False and calibration_seed=None.
        """
        from spikeinterface.core import get_noise_levels
        from spikeinterface.sortingcomponents.peak_detection import detect_peaks
        from spikeinterface.sortingcomponents.tools import (
            get_prototype_and_waveforms_from_peaks, get_prototype_and_waveforms_from_recording,
        )

        if recording.get_num_segments() != 1:
            raise ValueError("Expected one corrected recording segment")
        if noise_levels is None:
            noise_levels = get_noise_levels(recording, return_in_uV=False, force_recompute=True,
                                           random_slices_kwargs={"seed": seed}, **(job_kwargs or {}))
        detection = dict(noise_levels=noise_levels, detect_threshold=5, radius_um=50.,
                         exclude_sweep_ms=1.5, peak_sign="neg")
        training = dict(n_peaks=10000, ms_before=0.5, ms_after=1.5, seed=seed, job_kwargs=job_kwargs)
        if deterministic_prototype:
            coarse = detect_peaks(recording, method="locally_exclusive", method_kwargs=detection,
                                 job_kwargs=job_kwargs)
            prototype, _, _ = get_prototype_and_waveforms_from_peaks(recording, coarse, **training)
        else:
            prototype, _, _ = get_prototype_and_waveforms_from_recording(recording, **training, **detection)
        block = cls(prototype, recording.get_channel_locations(), recording.sampling_frequency,
                    reference_tie_order=reference_tie_order)
        def read(start, end):
            return recording.get_traces(start_frame=start, end_frame=end)
        return block.calibrate(read, recording.get_num_frames(), seed=calibration_seed)

    def _scores(self, traces):
        # Valid cross-correlation at the start frame of each template.
        width = len(self.prototype)
        if traces.ndim != 2 or traces.shape[1] != self.neighbours.shape[0] or len(traces) < width:
            raise ValueError("Expected a trace chunk at least as long as the prototype, in fitted channel order")
        size = 1 << (len(traces) + width - 2).bit_length()
        template_fft = torch.fft.rfft(self.prototype.flip((0,)), n=size)
        spectrum = torch.fft.rfft(traces.to(self.prototype).T.contiguous(), n=size)
        temporal = torch.fft.irfft(spectrum * template_fft, n=size)[:, width - 1:len(traces)].contiguous()
        return torch.sparse.mm(self.weights, temporal)

    def calibrate(self, read, num_frames, seed=42, detect_threshold=5.):
        """Fit thresholds on five half-second slices of the corrected recording.

        read(start, end) returns samples by channels. A fixed seed reproduces the
        controlled SC2 baseline; seed=None retains independent random sampling.
        """
        if num_frames < 2 or detect_threshold <= 0:
            raise ValueError("Expected positive calibration duration and threshold")
        length = int(0.5 * self.sampling_frequency)
        if length > num_frames:
            length = num_frames - 1
        starts = np.sort(np.random.default_rng(seed).integers(0, num_frames - length + 1, size=5))
        data = torch.cat([torch.as_tensor(read(int(s), int(s) + length)) for s in starts])
        scores = self._scores(data)
        # Bound sorting scratch space while retaining the exact even-sample median.
        fitted = []
        for group in scores.split(16):
            med = torch.quantile(group, 0.5, dim=1, keepdim=True)
            mad = torch.quantile((group - med).abs(), 0.5, dim=1)
            fitted.append(mad / 0.6744897501960817 * detect_threshold)
        thresholds = torch.cat(fitted).reshape_as(self.thresholds)
        if not thresholds.isfinite().all() or (thresholds <= 0).any():
            raise ValueError("Matched-filter calibration requires nonzero noise on each template")
        self.thresholds.copy_(thresholds)
        return self

    def _winners(self, scores):
        """Return depth, channel and time indices. Every candidate can suppress its neighbours."""
        mid = scores[..., 1:-1]
        depth, channel, frame = torch.where((mid >= self.thresholds[..., None]) &
                                             (mid > scores[..., :-2]) & (mid >= scores[..., 2:]))
        frame = frame + 1
        if self.reference_tie_order:
            order = torch.as_tensor(_reference_frame_sort()(frame.cpu().numpy()), device=frame.device)
        else:
            order = torch.argsort(frame, stable=True)
        depth, channel, frame = depth[order], channel[order], frame[order]
        strength = scores[depth, channel, frame] / self.thresholds[depth, channel]
        lo = torch.searchsorted(frame, frame - self.sweep)
        hi = torch.searchsorted(frame, frame + self.sweep, right=True)
        winner = (frame > self.sweep) & (frame < scores.shape[-1] - self.sweep - 1)
        # Compare all candidate pairs within the short temporal window in bounded batches.
        for start in range(0, len(frame), 512):
            end = min(start + 512, len(frame))
            lengths = hi[start:end] - lo[start:end]
            ids = torch.arange(start, end, device=frame.device)
            left = torch.repeat_interleave(ids, lengths)
            offsets = lo[start:end] - (lengths.cumsum(0) - lengths)
            right = torch.arange(len(left), device=frame.device) + offsets[left-start]
            higher = strength[right] > strength[left]
            tied = strength[right] == strength[left]
            earlier = (frame[right] < frame[left]) | ((frame[right] == frame[left]) & (depth[right] < depth[left]))
            loses = self.neighbours[channel[left], channel[right]] & (higher | (tied & earlier))
            winner[left[loses]] = False
        return depth[winner], channel[winner], frame[winner]

    def forward(self, padded_traces, first_frame):
        """Detect in one margin-extended chunk. first_frame is the absolute frame of its first row."""
        if not (self.thresholds > 0).all():
            raise ValueError("Calibrate the matched filter before detection")
        width = len(self.prototype)
        scores = self._scores(padded_traces)[:, width:-width]
        depth, channel, index = self._winners(scores.reshape(*self.thresholds.shape, scores.shape[-1]))
        index = index + width + self.nbefore
        amplitudes = padded_traces[index, channel]
        return index + first_frame, channel, depth, amplitudes

    def detect_chunks(self, read, num_frames, chunk_frames):
        """Yield (frame, channel, depth index, amplitude) tensor vectors in recording coordinates."""
        if chunk_frames <= 0 or num_frames < 0:
            raise ValueError("Expected a positive chunk size and nonnegative recording length")
        for start in range(0, num_frames, chunk_frames):
            end = min(num_frames, start + chunk_frames)
            lo, hi = max(0, start-self.margin), min(num_frames, end+self.margin)
            traces = torch.as_tensor(read(lo, hi), device=self.prototype.device, dtype=self.prototype.dtype)
            padded = torch.nn.functional.pad(traces, (0, 0, self.margin-start+lo, end+self.margin-hi))
            yield self(padded, start-self.margin)
