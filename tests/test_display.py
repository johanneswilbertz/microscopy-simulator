"""Tests of the display mapping and Hi/Lo look-up table."""

import numpy as np

import pytest

from microscope_sim.display import (
    HI_COLOR_RGB, HILO_OFF, HILO_OPTIONS, HILO_RED_BLUE, HILO_SAFE, LO_COLOR_RGB, SAFE_HI_COLOR_RGB,
    SAFE_LO_COLOR_RGB, auto_contrast_limits, hilo_colors, full_range_limits, manual_range_steps_adu,
    scale_bar_label, scale_bar_length_um, snap_range_to_steps, thumbnail_adu, to_display_rgb,
)
from microscope_sim.optics import field_of_view_um
from microscope_sim.presets import IMAGE_SIZE_PX, OBJECTIVES, SCMOS_CAMERA as CAM


def test_linear_mapping_black_to_white():
    adu = np.array([[100, 1100, 2100, 5000]], dtype=np.uint16)
    rgb = to_display_rgb(adu, 100, 2100, CAM)
    assert rgb.shape == (1, 4, 3) and rgb.dtype == np.uint8
    assert rgb[0, :, 0].tolist() == [0, 127, 255, 255]


def test_hilo_marks_saturated_red_and_no_signal_blue():
    """P7: Lo is at or below the camera offset (no light above the camera's zero); 0 ADU never occurs."""
    adu = np.array([[0, 500, CAM.max_adu, CAM.offset_adu, CAM.offset_adu + 1]], dtype=np.uint16)
    rgb = to_display_rgb(adu, 0, 1000, CAM, hilo=True)
    assert tuple(rgb[0, 0]) == tuple(rgb[0, 3]) == LO_COLOR_RGB
    assert tuple(rgb[0, 4]) != LO_COLOR_RGB
    assert tuple(rgb[0, 2]) == HI_COLOR_RGB
    assert len(set(rgb[0, 1])) == 1  # unsaturated pixels stay grey
    assert tuple(to_display_rgb(adu, 0, 1000, CAM)[0, 2]) == (255, 255, 255)  # LUT off


def test_color_blind_safe_hilo_uses_magenta_and_cyan():
    """U10: the safe choice marks the same pixels as red / blue, in magenta (saturated) and cyan (no signal):
    red reads as dark grey to red-weak eyes. The menu's choices, True / False and color pairs all work."""
    adu = np.array([[CAM.offset_adu, 500, CAM.max_adu]], dtype=np.uint16)
    safe = to_display_rgb(adu, 0, 1000, CAM, hilo=HILO_SAFE)
    assert tuple(safe[0, 0]) == SAFE_LO_COLOR_RGB == (0, 255, 255)
    assert tuple(safe[0, 2]) == SAFE_HI_COLOR_RGB == (255, 0, 255)
    assert np.array_equal(to_display_rgb(adu, 0, 1000, CAM, hilo=HILO_RED_BLUE), to_display_rgb(adu, 0, 1000, CAM, hilo=True))
    assert np.array_equal(to_display_rgb(adu, 0, 1000, CAM, hilo=HILO_OFF), to_display_rgb(adu, 0, 1000, CAM))
    assert hilo_colors([list(SAFE_HI_COLOR_RGB), list(SAFE_LO_COLOR_RGB)]) == hilo_colors(HILO_SAFE)
    assert HILO_OPTIONS[0] == HILO_OFF and hilo_colors(HILO_OFF) is None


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
    # A flat image never divides by zero; a fully saturated one shows white, not black.
    assert auto_contrast_limits(np.full((8, 8), 100, np.uint16)) == (99.0, 100.0)
    saturated = np.full((8, 8), CAM.max_adu, np.uint16)
    assert to_display_rgb(saturated, *auto_contrast_limits(saturated), CAM).min() == 255
    assert to_display_rgb(np.zeros((8, 8), np.uint16), *auto_contrast_limits(np.zeros((8, 8))), CAM).max() == 0


def test_manual_slider_is_fine_for_dim_images_and_reaches_full_range():
    steps = manual_range_steps_adu(CAM.max_adu)
    assert steps[0] == 0 and steps[-1] == CAM.max_adu and steps == sorted(set(steps))
    assert len([s for s in steps if s <= 500]) >= 100  # dim images (a few hundred ADU) are tunable
    assert snap_range_to_steps(101.0, 437.0, steps) == (100, 440)
    black, white = snap_range_to_steps(300.0, 300.0, steps)
    assert white > black  # never a zero-width display range


def test_scale_bar_lengths_for_the_objectives():
    fov = {name: field_of_view_um(IMAGE_SIZE_PX, CAM.pixel_size_um, o.magnification) for name, o in OBJECTIVES.items()}
    assert scale_bar_length_um(fov["10x / 0.30 Dry"]) == 50.0
    assert scale_bar_length_um(fov["40x / 0.75 Dry"]) == 20.0
    assert scale_bar_length_um(fov["63x / 1.40 Oil"]) == 10.0


@pytest.mark.parametrize("fov_um", [0.37, 3.0, 8.0, 33.3, 52.8, 83.2, 99.9, 100.0, 332.8, 1234.0])
def test_scale_bar_is_a_nice_number_filling_10_to_25_percent(fov_um):
    length_um = scale_bar_length_um(fov_um)
    mantissa = length_um / 10.0 ** np.floor(np.log10(length_um))
    assert any(np.isclose(mantissa, m) for m in (1, 2, 5))
    assert 0.10 * fov_um <= length_um <= 0.25 * fov_um * (1 + 1e-9)


def test_scale_bar_shrinks_with_magnification():
    """Higher magnification = smaller field = shorter bar (never longer)."""
    lengths = [scale_bar_length_um(field_of_view_um(IMAGE_SIZE_PX, CAM.pixel_size_um, m)) for m in (10, 20, 40, 63, 100)]
    assert lengths == sorted(lengths, reverse=True)


def test_scale_bar_label():
    assert scale_bar_label(50.0) == "50 µm"
    assert scale_bar_label(0.5) == "0.5 µm"


def test_scale_bar_rejects_invalid_input():
    with pytest.raises(ValueError):
        scale_bar_length_um(0.0)


def test_display_clipping_reports_flat_white_or_black_frames():
    """A manual range that most pixels exceed (or fall below) shows one flat color: say so."""
    from microscope_sim.display import display_clipping

    rng = np.random.default_rng(0)
    frame = rng.normal(5800.0, 80.0, (64, 64))  # e.g. DIC at a large bias
    assert display_clipping(frame, 0.0, 2150.0) == "white"
    assert display_clipping(frame, 9000.0, 12000.0) == "black"
    assert display_clipping(frame, 5000.0, 6500.0) is None
    half = np.where(np.arange(64)[None, :] < 32, 100.0, 9000.0) * np.ones((64, 1))
    assert display_clipping(half, 1000.0, 2000.0) is None  # half white, half black: the image still shows


def test_thumbnail_keeps_the_mean_grey_level_of_each_block():
    # The thumbnail uses the image's black and white levels, so shrinking must not change grey levels.
    adu = np.random.default_rng(1).integers(0, CAM.max_adu + 1, (512, 512)).astype(np.uint16)
    small = thumbnail_adu(adu)
    assert small.shape == (256, 256) and small.dtype == np.uint16
    assert small[3, 5] == int(adu[6:8, 10:12].astype(np.int64).sum()) // 4
    assert abs(float(small.mean()) - float(adu.mean())) < 1.0  # only the rounding down of each block
    assert thumbnail_adu(adu[:256, :256]).shape == (256, 256)  # 2x2 binning: unchanged
    assert thumbnail_adu(adu[:128, :128]).shape == (128, 128)  # 4x4 binning: already small
