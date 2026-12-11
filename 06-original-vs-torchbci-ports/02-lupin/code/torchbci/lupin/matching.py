"""Augmented matching pursuit, retaining Lupin's fitted Wobble templates and subtraction kernels."""
import numpy as np
import torch
from spikeinterface.core.node_pipeline import run_node_pipeline
from spikeinterface.sortingcomponents.matching.wobble import WobbleMatch, compute_objective


class AugmentedMatchingPursuit(WobbleMatch):
    """Fit spikes in batches until subtracting them reveals no further candidates."""

    def compute_matching(self, traces, start_frame, end_frame, segment_index):
        if not self.is_pushed:
            self._push_to_torch()
        objective = compute_objective(traces, self.template_data, self.params.approx_rank, self.engine, self.torch_device)
        normalized = (2 * torch.from_numpy(objective) - torch.from_numpy(self.template_data.norm_squared)[:, None]).numpy()
        history = []
        for _ in range(self.params.max_iter):
            events, scale, _ = self.find_peaks(objective, normalized, np.asarray(history), self.params,
                                               self.template_data, self.template_meta)
            if not len(events):
                break
            history.extend(events)
            objective, normalized = self.subtract_spike_train(events, scale, self.template_data, objective,
                                                               normalized, self.params, self.template_meta, self.sparsity)
        spikes = np.zeros(len(history), dtype=self.get_dtype())
        if history:
            events = np.asarray(history)
            events = events[np.argsort(events[:, 0])]
            frames = events[:, 0] + self.nbefore
            spikes["sample_index"] = frames
            spikes["cluster_index"] = events[:, 1] // self.params.jitter_factor
            magnitudes, channels = torch.from_numpy(traces[frames]).abs().max(dim=1)
            spikes["channel_index"], spikes["amplitude"] = channels.numpy(), magnitudes.numpy()
        return spikes


def match_recording(recording, bank, jobs, check_reference=False):
    node = AugmentedMatchingPursuit(recording, templates=bank)
    try:
        checked = None
        if check_reference:
            traces = recording.get_traces(start_frame=0, end_frame=min(int(recording.sampling_frequency),
                                                                       recording.get_num_frames()))
            args = (traces, 0, len(traces), 0)
            reference = WobbleMatch.compute_matching(node, *args)
            actual = node.compute_matching(*args)
            if not len(reference) or not np.array_equal(reference, actual):
                raise ValueError("Augmented pursuit differs from the original on the shared first chunk")
            checked = len(actual)
        spikes = run_node_pipeline(recording, [node], jobs, job_name="Lupin augmented matching pursuit",
                                   squeeze_output=True, names=["spikes"], gather_mode="memory")
        return spikes, checked
    finally:
        node.clean()
