"""The point-scanning confocal's detector (point_detector.py) and scan timing (scan.py), C1a.

CONFOCAL_PLAN §4.5: clipping at 0 and at 2^bits - 1, the offset keeps the noise floor above 0, the
saturated fraction is reported; plus the gain noise, the sqrt(N) of averaging and the 13 fps calibration."""

import math

import numpy as np
import pytest

from microscope_sim.camera import is_saturated
from microscope_sim.illumination import ScanField
from microscope_sim.point_detector import (
    AMPLIFIER_NOISE_GREY_LEVELS, GAIN_EXPONENT, acquire_point_frame, adu_per_photoelectron, equivalent_camera,
    offset_adu,
)
from microscope_sim.presets import GAASP_DETECTOR, MULTIALKALI_DETECTOR, PointDetector
from microscope_sim.scan import (
    BIDIRECTIONAL_FRAMES_PER_S, FLYBACK_US, MIN_PIXEL_DWELL_US, TURNAROUND_US, frame_time_ms, frames_per_s,
    lit_time_ms, scan_duty,
)

FLAT = PointDetector("flat", ((400.0, 0.5), (700.0, 0.5)), excess_noise_factor=1.3, dark_counts_per_s=0.0)


def _frame(photons, detector=FLAT, gain_v=700.0, offset_percent=1.0, bits=16, averaging=1, seed=1, size=256):
    rng = np.random.default_rng(seed)
    mean = np.full((size, size), photons, dtype=np.float32)
    return acquire_point_frame(mean, detector, gain_v, offset_percent, bits, 1.0, averaging, rng).astype(float)


def test_the_mean_is_qe_x_photons_x_gain_plus_offset():
    frame = _frame(40.0)
    expected = 0.5 * 40.0 * adu_per_photoelectron(700.0, 16) + offset_adu(1.0, 16)
    assert frame.mean() == pytest.approx(expected, rel=0.01)


def test_the_gain_adds_noise_by_the_excess_noise_factor():
    """Variance = F^2 x photoelectrons (in grey levels^2), not just the Poisson variance."""
    frame = _frame(40.0)
    adu_per_e = adu_per_photoelectron(700.0, 16)
    expected = 1.3**2 * 0.5 * 40.0 * adu_per_e**2 + (AMPLIFIER_NOISE_GREY_LEVELS * 256) ** 2
    assert frame.var() == pytest.approx(expected, rel=0.05)


def test_more_gain_makes_the_image_brighter_not_less_noisy():
    """The misconception "more PMT gain = more signal": the SNR stays; only more photons raise it."""
    def snr(gain_v, photons=20.0):
        frame = _frame(photons, gain_v=gain_v) - offset_adu(1.0, 16)
        return frame.mean() / frame.std()
    assert snr(800.0) == pytest.approx(snr(600.0), rel=0.05)
    assert snr(600.0, photons=80.0) == pytest.approx(2.0 * snr(600.0), rel=0.08)


def test_the_gain_rises_steeply_with_the_voltage():
    assert adu_per_photoelectron(1000.0, 8) / adu_per_photoelectron(500.0, 8) == pytest.approx(2**GAIN_EXPONENT)
    assert adu_per_photoelectron(700.0, 16) == pytest.approx(256 * adu_per_photoelectron(700.0, 8))
    with pytest.raises(ValueError):
        adu_per_photoelectron(1200.0, 8)
    with pytest.raises(ValueError):
        adu_per_photoelectron(700.0, 12)


def test_averaging_keeps_the_mean_and_lowers_the_noise_by_sqrt_n():
    """`mean_photons` holds the photons of all N scans; the frame is their average."""
    one = _frame(40.0)
    four = _frame(4 * 40.0, averaging=4, seed=2)
    assert four.mean() == pytest.approx(one.mean(), rel=0.01)
    assert four.std() == pytest.approx(one.std() / 2.0, rel=0.06)


def test_clipping_at_zero_and_at_the_top_and_the_offset_keeps_the_dark_floor_above_zero():
    dark_no_offset = _frame(0.0, offset_percent=0.0, bits=8)
    dark = _frame(0.0, offset_percent=0.5, bits=8)
    assert dark_no_offset.min() == 0.0 and np.mean(dark_no_offset == 0.0) > 0.9  # the floor is cut at zero
    assert dark.min() > 0.0  # the default offset lifts it
    bright = _frame(5000.0, bits=8)
    assert bright.max() == 255.0
    camera = equivalent_camera(FLAT, 700.0, 1.0, 8)
    assert camera.saturated_from_adu == 255 and np.mean(is_saturated(bright.astype(np.uint16), camera)) > 0.99


def test_dark_counts_add_rare_photoelectrons():
    noisy = PointDetector("dark", ((400.0, 0.5), (700.0, 0.5)), 1.3, dark_counts_per_s=1.0e5)
    frame = _frame(0.0, detector=noisy, gain_v=1000.0, offset_percent=0.0, bits=8, size=512)
    assert 0.05 < np.mean(frame > 3.0) < 0.15  # ~0.1 counts per 1 us pixel, each ~12 grey levels at 1000 V


def test_the_equivalent_camera_describes_the_detector_chain():
    camera = equivalent_camera(GAASP_DETECTOR, 650.0, 0.5, 8, averaging=4)
    assert camera.max_adu == 255 and camera.offset_adu == round(offset_adu(0.5, 8))
    assert camera.gain_e_per_adu == pytest.approx(1.0 / adu_per_photoelectron(650.0, 8))
    assert camera.quantum_efficiency == GAASP_DETECTOR.quantum_efficiency
    assert camera.read_noise_e == pytest.approx(AMPLIFIER_NOISE_GREY_LEVELS * camera.gain_e_per_adu / 2.0)


def test_gaasp_sees_more_green_and_both_fade_in_the_far_red():
    assert GAASP_DETECTOR.qe_at(525.0) > 2.0 * MULTIALKALI_DETECTOR.qe_at(525.0)
    assert GAASP_DETECTOR.qe_at(700.0) < 0.4 * GAASP_DETECTOR.qe_at(525.0)
    assert not GAASP_DETECTOR.verified and not MULTIALKALI_DETECTOR.verified  # placeholders (AUDIT)


def test_512_pixels_at_the_shortest_dwell_scan_13_frames_per_second_both_ways():
    bidirectional_line_us = 512 * MIN_PIXEL_DWELL_US + TURNAROUND_US
    assert 1.0e6 / (512 * bidirectional_line_us) == pytest.approx(BIDIRECTIONAL_FRAMES_PER_S)
    assert frames_per_s(MIN_PIXEL_DWELL_US) == pytest.approx(BIDIRECTIONAL_FRAMES_PER_S / 2.0)  # unidirectional


def test_frame_time_dose_time_and_duty():
    assert frame_time_ms(2.0, 1) == pytest.approx(512 * (512 * 2.0 + FLYBACK_US) / 1000.0)
    assert frame_time_ms(2.0, 4) == pytest.approx(4 * frame_time_ms(2.0, 1))
    assert lit_time_ms(2.0, 4) == pytest.approx(4 * 512 * 512 * 2.0 / 1000.0)
    assert scan_duty(2.0) == pytest.approx(lit_time_ms(2.0) / frame_time_ms(2.0))
    assert scan_duty(32.0) > scan_duty(0.2)  # the flyback matters less at long dwell
    with pytest.raises(ValueError):
        frame_time_ms(0.1)


def test_the_scanned_square_lights_exactly_its_area():
    field = ScanField(33.0)
    edges_um = np.arange(-40.0, 41.0, 4.0)
    weights = field.cell_average(edges_um, edges_um)
    assert weights.sum() * 16.0 == pytest.approx(33.0**2)
    assert weights[10, 10] == 1.0 and weights[0, 0] == 0.0
    assert field.relative_xy(np.array([16.0, 17.0]), np.array([0.0, 0.0])).tolist() == [1.0, 0.0]
    assert field.radius_um == pytest.approx(33.0 / math.sqrt(2.0))
