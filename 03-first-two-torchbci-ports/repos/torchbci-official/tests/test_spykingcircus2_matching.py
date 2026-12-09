"""Known-template checks independent of the external template fitter."""
import numpy as np
import pytest
import torch

from torchbci.spykingcircus2 import OrthogonalMatchingPursuit


class Recording:
    def __init__(self, samples):
        self.samples = samples

    def get_num_segments(self):
        return 1

    def get_num_frames(self):
        return len(self.samples)

    def get_traces(self, start_frame, end_frame):
        return self.samples[start_frame:end_frame]


def impulse_matcher():
    # Two independent, unit-norm templates with a unit impulse at their centre.
    block = OrthogonalMatchingPursuit.__new__(OrthogonalMatchingPursuit)
    torch.nn.Module.__init__(block)
    block.width, block.before, block.channels = 3, 1, 2
    block.unit_ids = np.array([12, 91])
    block.spatial = np.eye(2, dtype="f4")[None, :, :]
    block.singular = np.ones((1, 2, 1), dtype="f4")
    block.temporal = np.array([[[0, 1, 0], [0, 1, 0]]], dtype="f4")
    block.norms = np.ones(2, dtype="f4")
    block.neighbours = {0: np.array([0]), 1: np.array([1])}
    block.lookup = {0: np.array([0, 0]), 1: np.array([0, 0])}
    block.overlaps = [np.array([[0, 0, 1, 0, 0]], dtype="f4")] * 2
    return block


def test_match_handles_segment_ends_chunk_edges_and_simultaneous_units():
    block = impulse_matcher()
    samples = np.zeros((32, 2), dtype="f4")
    samples[[0, 7, 8, 31], 0] = 1
    samples[[8, 16], 1] = 1.5
    result = block.match_recording(Recording(samples), chunk_frames=8)
    assert sorted(zip(result["sample_index"], block.unit_ids[result["cluster_index"]])) == [
        (0, 12), (7, 12), (8, 12), (8, 91), (16, 91), (31, 12)]
    np.testing.assert_allclose(result["amplitude"], np.where(result["cluster_index"] == 0, 1, 1.5), atol=1e-5)


def test_subthreshold_and_empty_recording():
    block = impulse_matcher()
    samples = np.zeros((15, 2), dtype="f4")
    samples[7, 1] = .5
    assert not len(block.match_recording(Recording(samples), 10))
    assert not len(block.match_recording(Recording(samples[:0]), 10))
    with pytest.raises(ValueError):
        block.match_recording(Recording(samples), 0)


def test_joint_amplitudes_for_simultaneous_overlapping_templates():
    block = impulse_matcher()
    # The two unit-norm shapes share a channel, so a single correlation
    # overestimates the first spike's amplitude until the joint fit.
    block.spatial = np.array([[[1., 0.], [.6, .8]]], dtype="f4")
    block.neighbours = {u: np.array([0, 1]) for u in range(2)}
    block.lookup = block.neighbours
    gram = block.spatial[0] @ block.spatial[0].T
    block.overlaps = [np.zeros((2, 5), dtype="f4") for _ in range(2)]
    for unit in range(2):
        block.overlaps[unit][:, 2] = gram[unit]
    samples = np.zeros((18, 2), dtype="f4")
    samples[8] = [1.2 + .6, .8]
    result = block.match_recording(Recording(samples), 9)
    np.testing.assert_array_equal(result["sample_index"], [8, 8])
    result.sort(order="cluster_index")
    np.testing.assert_allclose(result["amplitude"], [1.2, 1.], atol=2e-6)
