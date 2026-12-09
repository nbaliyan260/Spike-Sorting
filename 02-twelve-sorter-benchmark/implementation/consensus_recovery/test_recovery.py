import unittest

import numpy as np

from evaluate import count_matches
from recover import coincidence_counts, recover_events


class RecoveryTests(unittest.TestCase):
    def test_matching_in_dense_and_tied_events(self):
        rng = np.random.default_rng(17)
        for tolerance in (0, 1, 8):
            for _ in range(10):
                t1 = np.sort(rng.integers(0, 60, size=100))
                t2 = np.sort(rng.integers(0, 60, size=80))
                u1, u2 = rng.integers(0, 4, len(t1)), rng.integers(0, 3, len(t2))
                actual = coincidence_counts(t1, u1, t2, u2, 4, 3, tolerance)
                expected = [[count_matches(t1[u1 == i], t2[u2 == j], tolerance)
                             for j in range(3)] for i in range(4)]
                np.testing.assert_array_equal(actual, expected)

    def test_support_jitter_duplicates_and_single_sorter_events(self):
        anchor = np.array([50, 200])
        a = np.array([51, 98, 105, 130, 270])
        b = np.array([52, 102, 107, 190, 280])
        recovered = recover_events(anchor, a, b, window=4, guard=12)
        np.testing.assert_array_equal(recovered, [50, 100, 200])


if __name__ == "__main__":
    unittest.main()
