"""DARTsort's two common-median references and noise normalization on raw recordings."""
import numpy as np
import torch
import spikeinterface.full as si
from spikeinterface.preprocessing.basepreprocessor import BasePreprocessor, BasePreprocessorSegment


def common_median(traces):
    channels = traces.shape[1]
    lower = traces.kthvalue((channels + 1) // 2, dim=1, keepdim=True).values
    if channels % 2 == 0:
        upper = traces.kthvalue(channels // 2 + 1, dim=1, keepdim=True).values
        lower = (lower + upper) * 0.5
    return traces - lower


class MedianRecording(BasePreprocessor):
    def __init__(self, recording, gain=None):
        super().__init__(recording, dtype="float32")
        for segment in recording._recording_segments:
            self.add_recording_segment(_MedianSegment(segment, gain))
        self._kwargs = dict(recording=recording, gain=gain)

    def get_preferred_mp_context(self):
        return "spawn"


class _MedianSegment(BasePreprocessorSegment):
    def __init__(self, segment, gain):
        super().__init__(segment)
        self.gain = None if gain is None else torch.as_tensor(gain)

    def get_traces(self, start_frame, end_frame, channel_indices):
        traces = self.parent_recording_segment.get_traces(start_frame, end_frame, slice(None))
        samples = torch.from_numpy(np.asarray(traces))
        if self.gain is not None:
            samples = (samples * self.gain).float()
        return common_median(samples).numpy()[:, channel_indices]


def preprocess(recording):
    filtered = si.highpass_filter(recording.astype("float32"))
    if "inter_sample_shift" in filtered.get_property_keys():
        filtered = si.phase_shift(filtered)
    if filtered.has_scaleable_traces():
        bad_channels, _ = si.detect_bad_channels(filtered, seed=0)
        filtered = filtered.remove_channels(bad_channels)
    referenced = MedianRecording(filtered)
    noise = si.get_noise_levels(referenced, return_in_uV=False,
                                random_slices_kwargs=dict(seed=0, num_chunks_per_segment=100))
    if not np.all(np.isfinite(noise) & (noise > 0)):
        raise ValueError("DARTsort requires positive, finite noise estimates")
    return MedianRecording(referenced, gain=1.0 / noise)
