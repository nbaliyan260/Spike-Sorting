import numpy as np
import pytest
import torch

from torchbci.spykingcircus2 import MotionCorrection


def test_depth_interpolation_signed_drift_and_time_bin_boundary():
    # Channel depths straddle the fitted depth range. The last frame falls
    # exactly on the time-bin boundary and uses the second displacement row.
    y = np.array([0., 10., 20., 30., 40.])
    positions = np.column_stack([np.zeros_like(y), y])
    block = MotionCorrection(positions, [[-2., 4.], [3., -6.]], [10., 30.], [0., 1., 2.], 2)
    x = torch.arange(15, dtype=torch.float32).reshape(3, 5)
    source_cov = np.exp(-((y[:, None] - y) / 20.)**2)
    expected = []
    for row, offsets in zip(x.numpy(), [[-2., -2., 1., 4., 4.]] * 2 + [[3., 3., -1.5, -6., -6.]]):
        moved = y + offsets
        cross_cov = np.exp(-((moved[:, None] - y) / 20.)**2)
        weights = np.linalg.solve(source_cov + 1e-6 * np.eye(5), cross_cov.T)
        inside = (moved >= y.min()) & (moved <= y.max())
        weights[:, inside] /= weights[:, inside].sum(0)
        expected.append(row @ weights)
    np.testing.assert_allclose(block(x, 0).numpy(), expected, atol=2e-6)
    torch.testing.assert_close(block(x[2:], 2), block(x, 0)[2:])


def test_single_depth_and_extrapolation_after_last_time_bin():
    block = MotionCorrection([[0, 0], [0, 20]], [[0.], [10.]], [5.], [0., 1., 2.], 10)
    ones = torch.ones(2, 2)
    result = block(ones, 20)
    torch.testing.assert_close(result[:, 0], ones[:, 0])
    assert (result[:, 1] < 1).all()
    assert block(ones[:0], 0).shape == (0, 2)


def test_invalid_motion_grid():
    with pytest.raises(ValueError, match="increasing"):
        MotionCorrection([[0, 0]], [[1., 2.]], [3., 3.], [0., 1.], 10)


def test_outer_edges_shift_evaluation_times_inward():
    geometry = [[0, 0], [0, 20]]
    # For the two half-width outer bins SI evaluates at 0.75s and 2.25s.
    fitted = MotionCorrection(geometry, [[0], [4], [8]], [0], [.5, 1., 2., 2.5], 10,
                              time_centers_s=[.5, 1.5, 2.5])
    expected = MotionCorrection(geometry, [[1], [4], [7]], [0], [.5, 1., 2., 2.5], 10)
    samples = torch.eye(2).repeat(15, 1)
    torch.testing.assert_close(fitted(samples, 0), expected(samples, 0))
