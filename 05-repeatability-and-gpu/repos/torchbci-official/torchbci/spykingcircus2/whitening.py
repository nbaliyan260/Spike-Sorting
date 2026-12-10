"""Local, uncentered whitening for the SpyKING CIRCUS 2 reference configuration."""
import numpy as np
import torch

from ..block.block import Block


class LocalWhitening(Block):
    """Fit once on filtered calibration slices and reuse the weights on every chunk."""

    def __init__(self, weights):
        super().__init__()
        if weights.ndim != 2 or weights.shape[0] != weights.shape[1]:
            raise ValueError("Expected a square whitening matrix")
        self.register_buffer("weights", weights)

    @classmethod
    def fit(cls, read_filtered, num_samples, sampling_frequency, positions_um, seed=42, radius_um=100.0):
        """Fit one recording segment. read_filtered(start, end) returns samples by channels."""
        if num_samples < 2 or sampling_frequency < 2 or radius_um < 0:
            raise ValueError("Invalid segment length, sampling frequency or channel radius")
        length = int(0.5 * sampling_frequency)
        if length > num_samples:
            length = num_samples - 1
        starts = np.random.default_rng(seed).integers(0, num_samples - length + 1, size=20)
        data = torch.cat([read_filtered(int(s), int(s) + length) for s in np.sort(starts)]).float()
        positions = torch.as_tensor(positions_um, dtype=torch.float64, device=data.device)
        if positions.ndim != 2 or data.ndim != 2 or len(positions) != data.shape[1]:
            raise ValueError("Channel coordinates must follow the trace column order")
        if not torch.isfinite(positions).all() or not torch.isfinite(data).all():
            raise ValueError("Whitening requires finite coordinates and calibration traces")
        covariance = (data.T @ data) / len(data)
        # Match the reference's scale-dependent epsilon and even-count median.
        epsilon = 1e-16
        if int((data.abs() >= 1).sum()) <= data.numel() // 2:
            squared = data.square().reshape(-1)
            middle = squared.numel() // 2
            hi = squared.kthvalue(middle + 1).values
            lo = squared.kthvalue((squared.numel() + 1) // 2).values
            median = float((hi + lo) * 0.5)
            if 0 < median < 1:
                epsilon = max(epsilon, median * 1e-3)
        weights = torch.zeros_like(covariance)
        for channel, point in enumerate(positions):
            indices = torch.where(torch.linalg.vector_norm(positions - point, dim=1) <= radius_um)[0]
            local = covariance[indices[:, None], indices]
            u, values, vh = torch.linalg.svd(local, full_matrices=False)
            row = u[indices == channel] * torch.rsqrt(values + epsilon)
            weights[indices, channel] = (row @ vh).squeeze(0)
        return cls(weights)

    def forward(self, traces):
        return traces.to(self.weights) @ self.weights
