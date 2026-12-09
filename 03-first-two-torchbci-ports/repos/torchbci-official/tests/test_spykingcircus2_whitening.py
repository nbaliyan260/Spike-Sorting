import numpy as np
import pytest
import torch

from torchbci.spykingcircus2 import LocalWhitening


@pytest.mark.parametrize("scale", [0.005, 5.0])
def test_fit_uses_seeded_slices_and_local_uncentered_covariance(scale):
    signals = np.random.default_rng(14).normal(size=(400, 4)).astype("float32") * scale
    signals[:, 1] += signals[:, 0] + scale
    positions = np.array([[0, 0], [0, 100], [0, 101], [0, 250]])
    observed = []

    def read(start, end):
        observed.append(start)
        return torch.from_numpy(signals[start:end])

    block = LocalWhitening.fit(read, 400, 100, positions, seed=10)
    starts = np.sort(np.random.default_rng(10).integers(0, 351, size=20))
    np.testing.assert_array_equal(observed, starts)
    x = np.concatenate([signals[s:s+50] for s in starts])
    cov = x.T @ x / len(x)
    median = np.median(x*x)
    eps = max(1e-16, median*1e-3) if 0 < median < 1 else 1e-16
    w = np.zeros_like(cov)
    for channel, point in enumerate(positions):
        idx = np.flatnonzero(np.linalg.norm(positions-point, axis=1) <= 100)
        u, s, vh = np.linalg.svd(cov[np.ix_(idx, idx)])
        w[idx, channel] = ((u / np.sqrt(s+eps)) @ vh)[idx == channel][0]
    np.testing.assert_allclose(block(torch.from_numpy(signals)).numpy(), signals @ w, atol=2e-5)
    assert block.weights[0, 2] == 0
