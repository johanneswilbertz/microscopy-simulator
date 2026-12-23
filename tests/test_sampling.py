"""Tests of the cubic interpolation / splatting weights."""

import numpy as np
import pytest

from microscope_sim.sampling import cubic_weights, linear_weights


@pytest.mark.parametrize("position", [0.0, 0.25, 0.5, 0.9, 3.3, -1.7])
def test_weights_sum_to_one(position):
    """Sharing a point between planes must not create or destroy light."""
    _, weights = cubic_weights(position)
    assert weights.sum() == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("position", [0.25, 0.5, 2.75, -1.7])
def test_weights_reproduce_linear_functions(position):
    """Preserves centroids: interpolating f(k) = k returns the position itself."""
    first, weights = cubic_weights(position)
    indices = first + np.arange(4)
    assert np.dot(weights, indices) == pytest.approx(position, abs=1e-12)


def test_integer_position_selects_one_plane():
    first, weights = cubic_weights(5.0)
    assert first == 4
    np.testing.assert_allclose(weights, [0.0, 1.0, 0.0, 0.0], atol=1e-12)


def test_cubic_is_more_accurate_than_linear_for_smooth_signals():
    lattice = np.arange(-5, 15)
    signal = np.cos(0.6 * lattice)  # well below the lattice Nyquist frequency
    position = 4.5
    first, weights = cubic_weights(position)
    cubic = np.dot(weights, signal[first + 5:first + 9])
    linear = 0.5 * (signal[4 + 5] + signal[5 + 5])
    truth = np.cos(0.6 * position)
    assert abs(cubic - truth) < abs(linear - truth) / 3


@pytest.mark.parametrize("position", [0.0, 0.25, 2.75, -1.7])
def test_linear_weights_use_two_planes_and_reproduce_linear_functions(position):
    first, weights = linear_weights(position)
    assert weights.size == 2 and weights.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.dot(weights, first + np.arange(2)) == pytest.approx(position, abs=1e-12)
