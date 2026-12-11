import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("dartsort"), "requires the optional DARTsort environment")
class TestDARTsortConsensus(unittest.TestCase):
    def make_fits(self):
        from dartsort.util.data_util import DARTsortSorting
        times = np.arange(240, dtype=np.int64) * 100
        units = np.arange(240, dtype=np.int32) % 2
        wrong = units.copy()
        wrong[0:2] = wrong[0:2][::-1]
        results = []
        for labels in (wrong, units + 20):
            p = np.full(len(times), .99)
            if labels is wrong:
                p[:2] = [.7, .99]
            results.append(DARTsortSorting(times_samples=times, channels=np.zeros_like(times),
                labels=labels, ephemeral_features=dict(geom=np.zeros((1, 2)),
                    gmm_candidates=labels[:, None], gmm_responsibilities=np.column_stack((p, 1-p)))))
        return results

    def test_entry_point_and_native_round_trip(self):
        from dartsort.util.data_util import DARTsortSorting
        from torchbci.dartsort import run_dartsort
        primary, guide = self.make_fits()
        with TemporaryDirectory() as temp:
            out = Path(temp) / "result"
            with patch("torchbci.dartsort.sorter._run_single_fit", side_effect=[primary, guide]) as fit:
                result = run_dartsort(object(), out, consensus=True)
            self.assertEqual(fit.call_count, 2)
            self.assertEqual([call.args[1].name for call in fit.call_args_list], ["primary", "guide"])
            self.assertIs(fit.call_args_list[0].args[0], fit.call_args_list[1].args[0])
            saved = DARTsortSorting.load(out / "dartsort_sorting.npz")
            for sorting in (result, saved):
                self.assertEqual(sorting.labels[0], 0)
                np.testing.assert_array_equal(sorting.labels[1:], primary.labels[1:])
                np.testing.assert_array_equal(sorting.labels_before_consensus, primary.labels)
                np.testing.assert_array_equal(sorting.times_samples, primary.times_samples)

    def test_reject_collisions_even_between_incoming_events(self):
        from torchbci.dartsort.consensus import _apply_moves
        t = np.array([0, 7, 100, 107, 300], dtype=np.int64)
        labels = np.array([10, 20, 20, 30, 30], dtype=np.int32)
        result = _apply_moves(t, labels, np.array([1, 2, 3, 4]), np.full(4, 10), 8)
        np.testing.assert_array_equal(result, [10, 20, 20, 30, 10])
