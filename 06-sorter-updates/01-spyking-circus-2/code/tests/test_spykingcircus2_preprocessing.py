import numpy as np
import pytest
import torch
from scipy.signal import iirfilter, sosfiltfilt

from torchbci.spykingcircus2 import BandpassCMR


@pytest.mark.parametrize("channels", [1, 31, 32, 35, 374])
@pytest.mark.parametrize("margins", [(0, 0), (120, 31)])
def test_filter_and_reference(channels, margins):
    rng = np.random.default_rng(42)
    raw = rng.integers(-1200, 1200, (1300, channels), dtype=np.int16)
    coefficients = iirfilter(2, [150, 7000], fs=30000, btype="bandpass", ftype="bessel", output="sos")
    left, right = margins
    expected = sosfiltfilt(coefficients, raw, axis=0)[left:len(raw) - right].astype("float32")
    if channels >= 32:
        expected -= np.median(expected, axis=1, keepdims=True)
    block = BandpassCMR()
    actual = block(torch.from_numpy(raw), left, right)
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-6, atol=1e-4)
