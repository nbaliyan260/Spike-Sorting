"""Single-segment y-drift correction for the SC2 dredge_fast configuration."""
import math

import torch

from ..block.block import Block


class MotionCorrection(Block):
    """Apply a fitted displacement field to whitened chunks in recording coordinates.

    The DREDGE fit uses optional SpikeInterface components. Kernel construction,
    depth interpolation, time-bin selection and signal resampling use PyTorch.
    Frame zero denotes time zero, as on C14.
    """

    def __init__(self, positions_um, displacement_um, depths_um, time_edges_s, sampling_frequency,
                 time_centers_s=None):
        super().__init__()
        positions, shifts, depths, edges = [
            torch.as_tensor(x, dtype=torch.float64)
            for x in (positions_um, displacement_um, depths_um, time_edges_s)
        ]
        if positions.ndim != 2 or positions.shape[1] != 2 or not len(positions):
            raise ValueError("Expected channel positions in x, y order")
        if depths.ndim != 1 or not len(depths) or edges.ndim != 1 or len(edges) < 2:
            raise ValueError("Expected nonempty time and depth grids")
        if shifts.shape != (len(edges) - 1, len(depths)):
            raise ValueError("Displacement must have one row per time bin and one column per depth")
        if any(not torch.isfinite(x).all() for x in (positions, shifts, depths, edges)):
            raise ValueError("Motion grids and coordinates must be finite")
        if (depths.diff() <= 0).any() or (edges.diff() <= 0).any():
            raise ValueError("Time and depth grids must be strictly increasing")
        if not math.isfinite(sampling_frequency) or sampling_frequency <= 0:
            raise ValueError("Expected a positive sampling frequency")
        # SI 0.105.4 passes the bin *edges* to trace interpolation. Its
        # outer edges equal the first and last fitted centers, so even for
        # uniform DREDGE bins the two outer evaluation times shift inward.
        query = (edges[1:] + edges[:-1]) / 2
        centers = query if time_centers_s is None else torch.as_tensor(time_centers_s, dtype=edges.dtype,
                                                                        device=edges.device)
        if centers.shape != query.shape or not centers.isfinite().all() or (centers.diff() <= 0).any():
            raise ValueError("Expected one increasing motion sample time per bin")
        self.register_buffer("time_centers_s", centers)
        self.sampling_frequency = float(sampling_frequency)
        self.register_buffer("positions", positions)
        self.register_buffer("time_edges_s", edges)
        self.register_buffer("depths_um", depths)
        self.register_buffer("displacement_um", shifts)
        covariance = self._covariance(positions, positions)
        covariance.diagonal().add_(1e-6)
        self.register_buffer("precision", torch.linalg.inv(covariance))

    @staticmethod
    def _covariance(a, b):
        return torch.exp(-(torch.cdist(a, b) / 20.0).square())

    @classmethod
    def fit(cls, whitened_recording, seed=42, motion_folder=None, **job_kwargs):
        """Fit the reference DREDGE estimator on a whitened SI BaseRecording."""
        from spikeinterface.core import get_noise_levels
        from spikeinterface.preprocessing.motion import compute_motion

        if whitened_recording.get_num_segments() != 1 or whitened_recording.sample_index_to_time(0) != 0:
            raise ValueError("Expected one recording segment starting at time zero")
        get_noise_levels(whitened_recording, return_in_uV=False, force_recompute=True,
                         random_slices_kwargs={"seed": seed}, **job_kwargs)
        field = compute_motion(whitened_recording, preset="dredge_fast", folder=motion_folder, raise_error=True, **job_kwargs)
        return cls(whitened_recording.get_channel_locations(), field.displacement[0],
                   field.spatial_bins_um, field.temporal_bin_edges_s[0], whitened_recording.sampling_frequency,
                   time_centers_s=field.temporal_bins_s[0])

    @classmethod
    def fit_from_raw(cls, recording, seed=42, motion_folder=None, **job_kwargs):
        """Calibrate DREDGE with reference CPU whitening after TorchBCI filter/CMR.

        The resulting block operates on ordinary TorchBCI-whitened chunks.
        Reproducing the calibration arithmetic matters near DREDGE depth-bin edges.
        """
        from spikeinterface.preprocessing import whiten
        from .recording import BandpassRecording

        calibration = whiten(BandpassRecording(recording), mode="local", regularize=False,
                             dtype="float32", seed=seed)
        return cls.fit(calibration, seed=seed, motion_folder=motion_folder, **job_kwargs)

    def _kernel(self, bin_index):
        if len(self.time_centers_s) == 1:
            shifts = self.displacement_um[0]
        else:
            time = self.time_edges_s[bin_index:bin_index + 2].mean()
            time = time.clamp(self.time_centers_s[0], self.time_centers_s[-1])
            hi = torch.searchsorted(self.time_centers_s, time).clamp(1, len(self.time_centers_s) - 1)
            lo = hi - 1
            fraction = (time - self.time_centers_s[lo]) / (self.time_centers_s[hi] - self.time_centers_s[lo])
            shifts = torch.lerp(self.displacement_um[lo], self.displacement_um[hi], fraction)
        targets = self.positions.clone()
        if len(self.depths_um) == 1:
            targets[:, 1] += shifts[0]
        else:
            depths = targets[:, 1].clamp(self.depths_um[0], self.depths_um[-1])
            hi = torch.searchsorted(self.depths_um, depths.contiguous()).clamp(1, len(shifts) - 1)
            lo = hi - 1
            fraction = (depths - self.depths_um[lo]) / (self.depths_um[hi] - self.depths_um[lo])
            targets[:, 1] += torch.lerp(shifts[lo], shifts[hi], fraction)
        weights = self._covariance(targets, self.positions) @ self.precision
        # Only targets inside the probe bounds have unit-sum weights.
        inside = ((targets >= self.positions.amin(0)) & (targets <= self.positions.amax(0))).all(1)
        weights[inside] /= weights[inside].sum(1, keepdim=True)
        return weights.T.contiguous()

    def forward(self, traces, start_frame):
        """Correct a float32 samples-by-channels chunk starting at an absolute frame."""
        if traces.ndim != 2 or traces.shape[1] != len(self.positions) or traces.dtype != torch.float32:
            raise ValueError("Expected float32 traces in fitted channel order")
        if start_frame < 0 or not isinstance(start_frame, int):
            raise ValueError("Expected a nonnegative integer start_frame")
        times = torch.arange(start_frame, start_frame + len(traces), device=self.positions.device,
                             dtype=torch.float64) / self.sampling_frequency
        bins = torch.bucketize(times, self.time_edges_s[1:-1], right=True)
        indices, lengths = torch.unique_consecutive(bins, return_counts=True)
        corrected = torch.empty_like(traces)
        start = 0
        for index, length in zip(indices.tolist(), lengths.tolist()):
            end = start + length
            corrected[start:end] = traces[start:end] @ self._kernel(index).to(traces)
            start = end
        return corrected
