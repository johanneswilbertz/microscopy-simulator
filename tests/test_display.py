"""Tests of the display mapping and Hi/Lo look-up table."""

import numpy as np

from microscope_sim.display import (
    HI_COLOR_RGB, LO_COLOR_RGB, auto_contrast_limits, full_range_limits, manual_range_steps_adu,
    snap_range_to_steps, to_display_rgb,
)
from microscope_sim.presets import SCMOS_CAMERA as CAM


def test_linear_mapping_black_to_white():
    adu = np.array([[100, 1100, 2100, 5000]], dtype=np.uint16)
    rgb = to_display_rgb(adu, 100, 2100, CAM)
    assert rgb.shape == (1, 4, 3) and rgb.dtype == np.uint8
    assert rgb[0, :, 0].tolist() == [0, 127, 255, 255]


def test_hilo_marks_saturated_red_and_zero_blue():
    adu = np.array([[0, 500, CAM.max_adu]], dtype=np.uint16)
    rgb = to_display_rgb(adu, 0, 1000, CAM, hilo=True)
    assert tuple(rgb[0, 0]) == LO_COLOR_RGB
    assert tuple(rgb[0, 2]) == HI_COLOR_RGB
    assert len(set(rgb[0, 1])) == 1  # unsaturated pixels stay grey
    assert tuple(to_display_rgb(adu, 0, 1000, CAM)[0, 2]) == (255, 255, 255)  # LUT off


def test_display_does_not_change_data():
    adu = np.arange(16, dtype=np.uint16).reshape(4, 4)
    copy = adu.copy()
    to_display_rgb(adu, 2, 10, CAM, hilo=True)
    assert np.array_equal(adu, copy)


def test_contrast_limits():
    assert full_range_limits(CAM) == (0.0, 65535.0)
    adu = np.random.default_rng(0).integers(100, 1100, (64, 64)).astype(np.uint16)
    black, white = auto_contrast_limits(adu)
    assert 100 <= black < 110 and 1090 < white <= 1100
    assert auto_contrast_limits(np.full((8, 8), 100, np.uint16)) == (100.0, 101.0)


def test_manual_slider_is_fine_for_dim_images_and_reaches_full_range():
    steps = manual_range_steps_adu(CAM.max_adu)
    assert steps[0] == 0 and steps[-1] == CAM.max_adu and steps == sorted(set(steps))
    assert len([s for s in steps if s <= 500]) >= 100  # dim images (a few hundred ADU) are tunable
    assert snap_range_to_steps(101.0, 437.0, steps) == (100, 440)
    black, white = snap_range_to_steps(300.0, 300.0, steps)
    assert white > black  # never a zero-width display range
