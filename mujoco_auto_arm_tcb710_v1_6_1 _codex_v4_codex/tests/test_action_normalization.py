"""Action bounds and reversible storage are independent of IK gains."""
import numpy as np
import pytest

from autoarm.action_normalization import normalize_action, denormalize_action


def test_minmax_bounds_neutral_and_out_of_range_commands():
    low, high = np.full(7, -1.), np.full(7, 1.)
    command = np.array([-1., 0., 1., -2., 2., .25, -.5])
    encoded = normalize_action(command, low, high)
    np.testing.assert_array_equal(encoded, [0., .5, 1., 0., 1., .625, .25])
    assert encoded.dtype == np.float32
    np.testing.assert_array_equal(denormalize_action(encoded, low, high), [-1., 0., 1., -1., 1., .25, -.5])


def test_minmax_uses_shared_per_dimension_bounds_not_episode_extrema():
    low = np.array([-2., -4., -8., -16., 0., 2., -1.])
    high = np.array([2., 4., 8., 16., 4., 6., 1.])
    # A constant sequence and an isolated action must have the same encoding.
    command = np.array([-1., 0., 4., -8., 1., 5., 1.])
    expected = np.array([.25, .5, .75, .25, .25, .75, 1.], dtype=np.float32)
    np.testing.assert_array_equal(normalize_action(command, low, high), expected)
    encoded = normalize_action(np.tile(command, (3, 1)), low, high)
    np.testing.assert_array_equal(encoded, np.tile(expected, (3, 1)))
    np.testing.assert_array_equal(denormalize_action(encoded, low, high), np.tile(command, (3, 1)))
    assert normalize_action(np.empty((0, 7)), low, high).shape == (0, 7)


@pytest.mark.parametrize('low,high', [([0.] * 7, [0.] * 7),
                                    ([-1.] * 6, [1.] * 6),
                                    ([np.nan] * 7, [1.] * 7)])
def test_invalid_normalization_bounds_are_rejected(low, high):
    with pytest.raises(ValueError, match='bounds'):
        normalize_action(np.zeros(7), low, high)
