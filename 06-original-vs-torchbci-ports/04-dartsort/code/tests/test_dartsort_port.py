"""Regression checks for port-specific numerical details in the pinned environment."""
import importlib.util
import unittest

import numpy as np
import torch


@unittest.skipUnless(importlib.util.find_spec("dartsort"), "requires the optional DARTsort environment")
class TestDARTsort(unittest.TestCase):
    def test_median_including_even_channel_pair(self):
        from torchbci.dartsort.preprocessing import common_median

        for channels in (1, 3, 4, 374):
            with self.subTest(channels=channels):
                data = np.random.default_rng(42).normal(size=(17, channels)).astype("float32")
                expected = data - np.median(data, axis=1, keepdims=True)
                np.testing.assert_array_equal(common_median(torch.from_numpy(data)).numpy(), expected)

    def test_pca_score_matches_reference_across_time_tiles(self):
        from dartsort.peel.subtract_util import LinearMatchedFilterProposer
        from torchbci.dartsort.detection import TemporalPCAProposer

        generator = torch.Generator().manual_seed(42)
        filters = torch.randn(3, 11, generator=generator)
        signal = torch.randn(80, 8, generator=generator)
        proposer = TemporalPCAProposer(
            filters=filters, filter_trough_offset=4, threshold=49., relative_peak_radius=5,
            detect_dedup_radius=10, peak_channel_index=None, remove_exact_duplicates=True,
            trough_offset_samples=4, spike_length_samples=11, field_patch_channel_index=torch.arange(8)[:, None],
            time_chunk=13)
        reference = LinearMatchedFilterProposer.dense(proposer, signal)
        torch.testing.assert_close(proposer.dense(signal), reference, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
