"""Tests of the camera detector model: shot noise, read noise, saturation, binning."""

import time

import numpy as np
import pytest

from microscope_sim.camera import acquire_frame, is_saturated, mean_electrons, snr
from microscope_sim.presets import SCMOS_CAMERA as CAM

N = 512


def _frame(photons, seed=0, binning=1):
    image = np.full((N, N), float(photons), dtype=np.float32)
    return acquire_frame(image, CAM, np.random.default_rng(seed), binning)


def _electrons(adu):
    return (adu.astype(float) - CAM.offset_adu) * CAM.gain_e_per_adu


def test_output_is_16_bit():
    frame = _frame(100.0)
    assert frame.dtype == np.uint16 and frame.shape == (N, N)


def test_dark_frame_shows_offset_and_read_noise():
    electrons = _electrons(_frame(0.0))
    assert electrons.mean() == pytest.approx(0.0, abs=0.05)
    assert electrons.std() == pytest.approx(np.hypot(CAM.read_noise_e, CAM.gain_e_per_adu / np.sqrt(12)), rel=0.03)


@pytest.mark.parametrize("photons", [50.0, 1000.0, 10_000.0])
def test_shot_noise_variance_equals_mean(photons):
    """Poisson statistics: variance = mean (+ read noise and rounding)."""
    electrons = _electrons(_frame(photons))
    signal_e = photons * CAM.quantum_efficiency
    assert electrons.mean() == pytest.approx(signal_e, rel=0.01)
    expected_var = signal_e + CAM.read_noise_e**2 + CAM.gain_e_per_adu**2 / 12
    assert electrons.var() == pytest.approx(expected_var, rel=0.03)


def test_mean_signal_is_linear_below_saturation():
    means = [_electrons(_frame(p)).mean() for p in (100.0, 200.0, 400.0)]
    assert means[1] / means[0] == pytest.approx(2.0, rel=0.01)
    assert means[2] / means[0] == pytest.approx(4.0, rel=0.01)


def test_saturation_clips_at_full_well_to_max_adu():
    frame = _frame(2 * CAM.full_well_e / CAM.quantum_efficiency)
    assert np.all(frame == CAM.max_adu)
    assert is_saturated(frame, CAM).all()
    assert not is_saturated(_frame(1000.0), CAM).any()


def test_binning_quadruples_signal_and_doubles_snr():
    """Shot-noise-limited: 2x2 binning gives 4x signal, SNR x2, half the pixels per axis."""
    single, binned = _electrons(_frame(25.0)), _electrons(_frame(25.0, binning=2))
    assert binned.shape == (N // 2, N // 2)
    assert binned.mean() == pytest.approx(4 * single.mean(), rel=0.01)
    snr_gain = (binned.mean() / binned.std()) / (single.mean() / single.std())
    assert snr_gain == pytest.approx(2.0, rel=0.05)


def test_binned_pixel_saturates_if_any_pixel_saturates():
    image = np.full((4, 4), 100.0, dtype=np.float32)
    image[0, 0] = 1e6
    frame = acquire_frame(image, CAM, np.random.default_rng(0), binning=2)
    assert frame[0, 0] == CAM.max_adu and frame[1, 1] < CAM.max_adu


def test_snr_formula_regimes():
    assert snr(10_000.0, 1.6) == pytest.approx(100.0, rel=0.001)  # shot-noise limited: sqrt(S)
    assert snr(1.0, 10.0) == pytest.approx(1 / np.sqrt(101))  # read-noise limited


def test_negative_interpolation_ripples_are_ignored():
    assert mean_electrons(np.array([-0.5, 2.0]), CAM).tolist() == [0.0, 2.0 * CAM.quantum_efficiency]


def test_same_seed_same_frame():
    assert np.array_equal(_frame(30.0, seed=7), _frame(30.0, seed=7))
    assert not np.array_equal(_frame(30.0, seed=7), _frame(30.0, seed=8))


def test_frame_fast_enough_for_slider_updates(time_limit_s):
    image = np.random.default_rng(0).uniform(0, 5000, (N, N)).astype(np.float32)
    rng = np.random.default_rng(1)
    acquire_frame(image, CAM, rng)
    start = time.perf_counter()
    for _ in range(5):
        acquire_frame(image, CAM, rng)
    assert (time.perf_counter() - start) / 5 < time_limit_s(0.05)
