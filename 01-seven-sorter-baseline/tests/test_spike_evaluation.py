"""Scientific checks for matching, missing/extra units, and label invariance."""

import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_spike_sorting import accuracy, count_matches, repeatability


def oracle(a, b, tolerance):
    # Independent dynamic-programming maximum-cardinality assignment oracle.
    table = np.zeros((len(a) + 1, len(b) + 1), dtype=int)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            table[i, j] = max(table[i - 1, j], table[i, j - 1])
            if abs(a[i - 1] - b[j - 1]) <= tolerance:
                table[i, j] = max(table[i, j], table[i - 1, j - 1] + 1)
    return table[-1, -1]


class EvaluationTests(unittest.TestCase):
    def test_one_detected_event_cannot_match_two_ground_truth_events(self):
        self.assertEqual(count_matches([100, 102], [101], 1), 1)
        self.assertEqual(count_matches([101], [100, 102], 1), 1)

    def test_matches_agree_with_independent_assignment_oracle(self):
        trains = [p for size in range(4) for p in itertools.combinations_with_replacement(range(4), size)]
        for a, b, tol in itertools.product(trains, trains, (0, 1)):
            with self.subTest(a=a, b=b, tolerance=tol):
                self.assertEqual(count_matches(a, b, tol), oracle(a, b, tol))

    def test_hungarian_assignment_recovers_permuted_unit_labels(self):
        gt = {"a": np.array([10, 20]), "b": np.array([100, 200])}
        units = {9: gt["b"], 4: gt["a"]}
        result = accuracy(gt, units, 0)
        self.assertEqual(result["micro_all_sorted_spikes"]["accuracy"], 1)
        self.assertEqual([r["sorted_unit_id"] for r in result["per_gt_unit"]], [4, 9])

    def test_extra_and_missing_units_are_penalized(self):
        gt = {"a": np.array([10, 20]), "b": np.array([100, 200])}
        units = {9: np.array([10, 20]), 4: np.array([300])}
        result = accuracy(gt, units, 0)
        self.assertEqual(result["micro_all_sorted_spikes"], {"tp": 2, "fp": 1, "fn": 2, "accuracy": 0.4, "precision": 2/3, "recall": 0.5, "f1": 4/7})
        self.assertEqual(result["macro_over_all_gt_units"]["accuracy"], 0.5)
        self.assertEqual(result["extra_sorted_unit_count"], 1)

    def test_repeatability_is_invariant_to_label_permutation(self):
        a = {1: np.array([10, 20]), 2: np.array([100, 200])}
        b = {8: np.array([100, 200]), 9: np.array([10, 20])}
        result = repeatability(a, b, 0)
        self.assertEqual(result["reproducibility_score"], 1)

    def test_repeatability_detects_reassigned_spikes(self):
        a = {1: np.array([10, 20]), 2: np.array([100, 200])}
        b = {8: np.array([10, 100]), 9: np.array([20, 200])}
        result = repeatability(a, b, 0)
        self.assertEqual(result["R_spikes"], 1)
        self.assertLess(result["reproducibility_score"], 1)

    def test_empty_sorting_is_not_perfect_accuracy_or_repeatability(self):
        result = accuracy({"a": np.array([10])}, {}, 0)
        self.assertEqual(result["micro_all_sorted_spikes"]["accuracy"], 0)
        self.assertEqual(result["micro_all_sorted_spikes"]["fn"], 1)
        self.assertIsNone(repeatability({}, {})["reproducibility_score"])


if __name__ == "__main__":
    unittest.main()
