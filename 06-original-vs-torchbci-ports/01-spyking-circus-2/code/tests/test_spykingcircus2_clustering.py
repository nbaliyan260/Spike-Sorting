import numpy as np
import pytest

from torchbci.spykingcircus2 import IterativeHDBSCAN


def events(frames):
    peaks = np.zeros(len(frames), dtype=[("sample_index", "i8"), ("segment_index", "i8")])
    peaks["sample_index"] = frames
    return peaks


def test_selection_retains_seeded_order_for_simultaneous_peaks():
    peaks = events([6, 2, 2, 5, 2, 3, 6])
    # The upstream selector draws without replacement even below the cap.
    shuffled = np.random.default_rng(42).choice(len(peaks), len(peaks), replace=False)
    expected = sorted(shuffled, key=lambda i: peaks[i]["sample_index"])
    selected = IterativeHDBSCAN().select_indices(peaks, 3)
    np.testing.assert_array_equal(selected, expected)
    assert len(set(selected)) == len(peaks)


@pytest.mark.parametrize("channels, limit", [(2, 100000), (21, 105000)])
def test_selection_caps_large_recordings(channels, limit):
    peaks = events(np.arange(110000))
    selected = IterativeHDBSCAN().select_indices(peaks, channels)
    assert len(selected) == limit
    assert (np.diff(selected) > 0).all()
    assert IterativeHDBSCAN().select_indices(peaks[:0], channels).size == 0
