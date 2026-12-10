"""Lazy adapter for passing TorchBCI whitening output to the DREDGE estimator."""
import numpy as np
import torch
from spikeinterface.preprocessing.basepreprocessor import BasePreprocessor, BasePreprocessorSegment

from .preprocessing import BandpassCMR
from .whitening import LocalWhitening


class WhitenedRecording(BasePreprocessor):
    """Single-segment CPU input with original frame numbering and probe geometry."""

    # Forking an initialized PyTorch CPU thread pool can deadlock workers.
    def get_preferred_mp_context(self):
        return "spawn" if torch.get_num_threads() > 1 else None

    def __init__(self, recording, seed=42, weights=None, freq_max=7000.):
        if recording.get_num_segments() != 1:
            raise ValueError("Expected one segment")
        super().__init__(recording, dtype="float32")
        segment = _WhitenedSegment(recording, seed, weights, freq_max)
        self.add_recording_segment(segment)
        self.annotate(is_filtered=True)
        # Worker processes can reconstruct the recording without refitting.
        self._kwargs = dict(recording=recording, seed=seed, weights=segment.whitening.weights.numpy(), freq_max=freq_max)


class _BandpassSegment(BasePreprocessorSegment):
    def __init__(self, recording, freq_max=7000.):
        super().__init__(recording._recording_segments[0])
        self.num_channels = recording.get_num_channels()
        self.front = BandpassCMR(recording.sampling_frequency, freq_max=freq_max)
        self.front.enable_runtime_measure(False)

    def read_filtered(self, start, end):
        lo = max(0, start - self.front.margin_samples)
        hi = min(self.get_num_samples(), end + self.front.margin_samples)
        raw = self.parent_recording_segment.get_traces(lo, hi, slice(None))
        return self.front(torch.from_numpy(raw), start - lo, hi - end)

    def get_traces(self, start_frame, end_frame, channel_indices):
        if start_frame == end_frame:
            return np.empty((0, self.num_channels), dtype=np.float32)[:, channel_indices]
        return self.read_filtered(start_frame, end_frame).numpy()[:, channel_indices]


class _WhitenedSegment(_BandpassSegment):
    def __init__(self, recording, seed, weights, freq_max):
        super().__init__(recording, freq_max=freq_max)
        fs = recording.sampling_frequency
        if weights is None:
            self.whitening = LocalWhitening.fit(self.read_filtered, self.get_num_samples(), fs,
                                                recording.get_channel_locations(), seed=seed)
        else:
            self.whitening = LocalWhitening(torch.as_tensor(weights, dtype=torch.float32))
        self.whitening.enable_runtime_measure(False)

    def get_traces(self, start_frame, end_frame, channel_indices):
        if start_frame == end_frame:
            return np.empty((0, len(self.whitening.weights)), dtype=np.float32)[:, channel_indices]
        return self.whitening(self.read_filtered(start_frame, end_frame)).numpy()[:, channel_indices]


class BandpassRecording(BasePreprocessor):
    """TorchBCI filter and CMR exposed to reference CPU whitening for DREDGE."""

    def __init__(self, recording):
        if recording.get_num_segments() != 1:
            raise ValueError("Expected one segment")
        super().__init__(recording, dtype="float32")
        self.add_recording_segment(_BandpassSegment(recording))
        self.annotate(is_filtered=True)
        self._kwargs = dict(recording=recording)

    def get_preferred_mp_context(self):
        return "spawn" if torch.get_num_threads() > 1 else None
