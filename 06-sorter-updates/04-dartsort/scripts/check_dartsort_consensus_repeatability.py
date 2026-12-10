"""Compare 15 disjoint two-fit outputs with their 15 single-fit primaries on C14."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

from numba import njit
import numpy as np
from scipy.optimize import linear_sum_assignment
from score_dartsort_port_checkpoints import count


@njit
def group_match_counts(t, u, s, v, na, nb):
    # The ordinary two-pointer matcher runs independently for each unit pair.
    # Visit only windows with a possible +/-1 sample match.
    counts = np.zeros((na, nb), dtype=np.int64)
    last_a = np.full((na, nb), -1, dtype=np.int64)
    last_b = np.full((na, nb), -1, dtype=np.int64)
    left = 0
    for i in range(len(t)):
        while left < len(s) and s[left] < t[i] - 1:
            left += 1
        j = left
        a = u[i]
        while j < len(s) and s[j] <= t[i] + 1:
            b = v[j]
            if last_a[a,b] != i and last_b[a,b] < j:
                counts[a,b] += 1
                last_a[a,b], last_b[a,b] = i, j
            j += 1
    return counts


def vector(sorting):
    active = np.flatnonzero(sorting.labels >= 0)
    rows = active[np.lexsort((sorting.labels[active], sorting.times_samples[active]))]
    _, ids, sizes = np.unique(sorting.labels[rows], return_inverse=True, return_counts=True)
    return sorting.times_samples[rows], ids.ravel(), sizes


def agreement(a, b):
    t, u, lu = a
    s, v, lv = b
    matched = group_match_counts(t, u, s, v, len(lu), len(lv))
    matrix = (2 * matched / (lu[:, None] + lv)).astype(np.float32)
    indices = linear_sum_assignment(1. - matrix)
    paired = matrix[indices]
    recovered = np.count_nonzero(paired > .95) / ((len(lu) + len(lv)) / 2)
    pooled = 2 * count(t, s, 1) / (len(t) + len(s))
    return float(.4 * recovered + .4 * float(paired.mean()) + .2 * pooled)


def main():
    from validate_dartsort_consensus import load_native
    from torchbci.dartsort.consensus import refine_pair

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with (args.study / "pairs.csv").open() as stream:
        reference = {(int(r["run_a"]), int(r["run_b"])):float(r["repeatability"])
                     for r in csv.DictReader(stream)}
    outputs = {}
    for run in range(1,31,2):
        primary, guide = [load_native(args.study/f"run-{i:02d}"/"sorter/dartsort_sorting.npz")
                          for i in (run, run+1)]
        outputs[run] = vector(primary), vector(refine_pair(primary, guide))
    comparisons = []
    for a,b in combinations(outputs, 2):
        old = agreement(outputs[a][0], outputs[b][0])
        if abs(old - reference[a,b]) > 1e-6:
            raise AssertionError(f"Baseline repeatability mismatch for {a} and {b}")
        new = agreement(outputs[a][1], outputs[b][1])
        comparisons.append(dict(primary_a=a, primary_b=b, baseline=old, updated=new,
                                identical_spike_times=np.array_equal(outputs[a][1][0], outputs[b][1][0])))
    result = dict(independent_outputs=len(outputs), comparisons=comparisons,
                  baseline_mean=float(np.mean([r["baseline"] for r in comparisons])),
                  updated_mean=float(np.mean([r["updated"] for r in comparisons])))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("105 baseline pairs reproduced.", result["baseline_mean"], result["updated_mean"])


if __name__ == "__main__":
    main()
