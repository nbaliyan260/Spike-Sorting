import numpy as np
import pytest
import torch

from torchbci.spykingcircus2 import MatchedFilterDetection


def detector():
    return MatchedFilterDetection(torch.tensor([0., -1., 0.]), [[0., 0.], [0., 20.], [0., 100.]],
                                  1000, ms_before=1., exclude_sweep_ms=2., radius_um=30.)


def test_correlation_alignment_and_split_at_absolute_frames():
    block = detector()
    block.thresholds.fill_(2.)
    data = torch.zeros(96, 3)
    data[14, 0], data[48, 2], data[54, 2], data[78, 1] = -7., -9., -8., -6.
    # SI crops the valid convolution on both sides of each chunk. With
    # this 3-sample prototype its first frame falls in that cropped region.
    batches = list(block.detect_chunks(lambda lo, hi: data[lo:hi], len(data), chunk_frames=48))
    frames, channels, _, amps = (torch.cat(col) for col in zip(*batches))
    assert frames.tolist() == [14, 54, 78]
    assert channels.tolist() == [0, 2, 1]
    assert amps.tolist() == [-7., -8., -6.]


def test_normalized_competition_with_ties_and_distant_channels():
    block = detector()
    block.thresholds.fill_(1)
    block.thresholds[2, 1] = 4
    scores = torch.zeros(5, 3, 26)
    scores[0, 0, 8] = scores[1, 0, 8] = 6
    scores[2, 1, 9] = 20  # higher raw value, lower normalized score
    scores[3, 2, 9] = 3   # distant channel survives
    scores[0, 1, 10] = 6  # loses a tie to the earlier peak
    z, c, t = block._winners(scores)
    assert list(zip(t.tolist(), c.tolist(), z.tolist())) == [(8, 0, 0), (9, 2, 3)]


def test_seeded_mad_calibration_and_even_sample_medians():
    block = detector()
    samples = torch.from_numpy(np.random.default_rng(253).normal(size=(1800, 3)).astype("float32"))
    starts = []
    def read(start, end):
        starts.append(start)
        return samples[start:end]
    block.calibrate(read, len(samples), seed=42)
    expected_starts = np.sort(np.random.default_rng(42).integers(0, 1301, size=5))
    np.testing.assert_array_equal(starts, expected_starts)
    data = torch.cat([samples[s:s+500] for s in starts])
    scores = block._scores(data).numpy()
    mad = np.median(np.abs(scores - np.median(scores, axis=1, keepdims=True)), axis=1)
    np.testing.assert_allclose(block.thresholds.numpy().ravel(), mad / .6744897501960817 * 5, rtol=1e-6)


def test_uncalibrated_detector_rejects_call():
    with pytest.raises(ValueError, match="Calibrate"):
        detector()(torch.randn(100, 3), 0)
