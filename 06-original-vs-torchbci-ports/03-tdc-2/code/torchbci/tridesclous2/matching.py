"""TDC 2 greedy pursuit on the residual signal using the pinned per-level fit."""
import numpy as np
from spikeinterface.core.node_pipeline import run_node_pipeline
from spikeinterface.sortingcomponents.matching.tdc_peeler import TridesclousPeeler


class GreedyPursuit(TridesclousPeeler):
    def compute_matching(self, traces, start_frame, end_frame, segment_index):
        # DREDGE, when enabled, has already resampled the input recording.
        if self.motion_aware:
            return super().compute_matching(traces, start_frame, end_frame, segment_index)
        residual = np.array(traces, dtype=self.dtype, copy=True)
        history = np.zeros(0, dtype=self.get_dtype())
        for level in range(self.max_peeler_loop):
            events = self._find_spikes_one_level(residual, history, False, level, None)
            if not events.size:
                break
            history = np.concatenate((history, events))
        if self.use_fine_detector:
            final = self._find_spikes_one_level(residual, history, True, self.max_peeler_loop - 1, None)
            history = np.concatenate((history, final))
        return history[np.argsort(history["sample_index"])]


def match_recording(recording, bank, noise, jobs, check_reference, *, fine_detection_seed=None):
    node = GreedyPursuit(recording, templates=bank, noise_levels=noise)
    try:
        if fine_detection_seed is not None and node.use_fine_detector:
            # SI 0.105.4 fits these thresholds inside the peeler constructor,
            # which does not expose the fine detector's sampling seed.
            from spikeinterface.core.recording_tools import get_random_data_chunks
            detector = node.fine_spike_detector
            chunks = get_random_data_chunks(recording, return_in_uV=False,
                                            num_chunks_per_segment=5, seed=fine_detection_seed)
            values = detector.get_convolved_traces(chunks)
            detector.medians = np.median(values, axis=1)[:, None]
            deviation = np.median(np.abs(values - detector.medians), axis=1) / .6744897501960817
            detector.abs_thresholds = (deviation * detector.detect_threshold).reshape(
                detector.num_z_factors, detector.num_templates)
            del chunks, values
        checked = None
        if check_reference:
            end = min(recording.get_num_frames(), int(recording.sampling_frequency))
            args = (recording.get_traces(start_frame=0, end_frame=end), 0, end, 0)
            original = TridesclousPeeler.compute_matching(node, *args)
            if not len(original) or not np.array_equal(original, node.compute_matching(*args)):
                raise ValueError("Greedy pursuit differs from the original on shared traces and templates")
            checked = len(original)
        events = run_node_pipeline(recording, [node], jobs, job_name="TDC 2 greedy pursuit",
                                   squeeze_output=True, gather_mode="memory", names=["spikes"])
        return events, checked
    finally:
        node.clean()
