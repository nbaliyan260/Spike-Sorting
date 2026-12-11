"""SpyKING CIRCUS 2 bandpass filtering and global common-median reference."""
from functools import lru_cache

import numpy as np
import torch
from scipy.fft import next_fast_len
from scipy.signal import iirfilter, sosfilt

from ..block.block import Block


class BandpassCMR(Block):
    """Filter a samples-by-connected-channels block, including its real margins.

    Supply up to margin_samples on both sides, clipped at recording boundaries.
    The returned float32 tensor includes only the requested samples. SciPy
    designs the Bessel response; the forward and reverse signal passes use torch.
    """

    def __init__(self, sampling_frequency=30000.0, freq_min=150.0, freq_max=7000.0):
        super().__init__()
        self._sos = iirfilter(2, [freq_min, freq_max], fs=sampling_frequency,
                              btype="bandpass", ftype="bessel", output="sos")
        self.margin_samples = int((5 * (1000.0 / freq_min)) * sampling_frequency / 1000.0)
        self._pad = 3 * (2 * len(self._sos) + 1)

    @lru_cache(maxsize=4)
    def _response(self, length, device):
        # A causal convolution needs only the first 'length' impulse samples.
        impulse = np.zeros(length)
        impulse[0] = 1.0
        response = torch.as_tensor(sosfilt(self._sos, impulse), device=device)
        fft_size = next_fast_len(2 * length - 1)
        return torch.fft.rfft(response, n=fft_size), fft_size

    def forward(self, traces, left_margin=0, right_margin=0):
        if traces.ndim != 2 or traces.shape[1] == 0 or traces.shape[0] <= self._pad:
            raise ValueError("Expected samples by channels with enough samples for filter padding")
        if min(left_margin, right_margin) < 0 or left_margin + right_margin >= len(traces):
            raise ValueError("Invalid margins for this chunk")
        pad = self._pad
        # Odd reflection matches the reference filter's boundary treatment.
        left = 2 * traces[:1] - traces[1:pad + 1].flip((0,))
        right = 2 * traces[-1:] - traces[-pad - 1:-1].flip((0,))
        padded = torch.cat((left, traces, right), dim=0)
        length = len(padded)
        spectrum, fft_size = self._response(length, traces.device)
        pieces = []
        for columns in padded.split(32, dim=1):
            signal = columns.T.to(torch.float64).contiguous()
            for _ in range(2):
                # Subtract the initial constant to initialize at steady state.
                # A bandpass has zero DC gain, so no constant is added back.
                bins = torch.fft.rfft(signal - signal[:, :1], n=fft_size)
                signal = torch.fft.irfft(bins * spectrum, n=fft_size)[:, :length].flip((1,))
            pieces.append(signal[:, pad + left_margin:length - pad - right_margin].T.float())
        filtered = torch.cat(pieces, dim=1)
        if filtered.shape[1] >= 32:
            # NumPy median averages the middle pair for an even channel count.
            middle = filtered.shape[1] // 2
            lower = filtered.kthvalue((filtered.shape[1] + 1) // 2, dim=1, keepdim=True).values
            median = lower
            if filtered.shape[1] % 2 == 0:
                upper = filtered.kthvalue(middle + 1, dim=1, keepdim=True).values
                median = (lower + upper) * 0.5
            filtered = filtered - median
        return filtered
