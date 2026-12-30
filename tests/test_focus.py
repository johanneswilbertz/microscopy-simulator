"""Focus drive: parfocality, working distance / collision and far-defocus blur."""

from dataclasses import replace

import numpy as np
import pytest

from microscope_sim.aberrations import best_focus_scale
from microscope_sim.focus import (
    axial_scale, blur_far_defocus, contact_focus_position_um, focal_plane_um, geometric_blur_sigma_um, lens_gap_um, limit_focus_position,
    split_defocus_um,
)
from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope
from microscope_sim.optics import depth_of_field_um
from microscope_sim.presets import (
    AIR, CAMERA_PIXEL_SIZE_UM, EGFP, FOCUS_RANGE_UM, FOCUS_TRAVEL_UM, OBJECTIVES, OIL,
)

CELLS = "Fixed cells (DAPI, EGFP, mCherry)"
OBJ_10X, OBJ_63X = OBJECTIVES["10x / 0.30 Dry"], OBJECTIVES["63x / 1.40 Oil"]


def test_parfocal_errors_are_small_but_matter_only_at_high_na():
    """Approximately parfocal: errors of a few um, invisible at 10x, visible at 63x."""
    for objective in OBJECTIVES.values():
        assert abs(objective.parfocal_error_um) <= 3.0
    wavelength_nm = EGFP.emission_wavelength_nm
    def dof_um(obj):
        return depth_of_field_um(wavelength_nm, obj.numerical_aperture, obj.immersion.refractive_index,
                                 obj.magnification, CAMERA_PIXEL_SIZE_UM)
    dof_10x, dof_63x = dof_um(OBJ_10X), dof_um(OBJ_63X)
    assert abs(OBJ_10X.parfocal_error_um) < dof_10x / 2
    assert abs(OBJ_63X.parfocal_error_um) > dof_63x


def test_focal_plane_and_gap_at_coverslip_focus():
    """Focus position 0 puts the coverslip (up to the parfocal error) in focus, gap = WD."""
    assert focal_plane_um(OBJ_63X, 0.0) == pytest.approx(OBJ_63X.parfocal_error_um)
    assert lens_gap_um(OBJ_63X, -OBJ_63X.parfocal_error_um) == pytest.approx(140.0)


def test_gap_closes_one_to_one_with_focus():
    assert lens_gap_um(OBJ_63X, 10.0) - lens_gap_um(OBJ_63X, 30.0) == pytest.approx(20.0)


def test_lens_stops_at_the_coverslip():
    reached_um, touching = limit_focus_position(OBJ_63X, 500.0)
    assert touching
    assert lens_gap_um(OBJ_63X, reached_um) == pytest.approx(0.0)
    assert limit_focus_position(OBJ_63X, 50.0) == (50.0, False)
    assert limit_focus_position(OBJ_63X, contact_focus_position_um(OBJ_63X)) == (reached_um, True)


def test_short_working_distance_lenses_can_hit_the_coverslip_long_ones_cannot():
    max_travel_um = FOCUS_TRAVEL_UM[1]
    assert limit_focus_position(OBJ_63X, max_travel_um)[1]
    assert not limit_focus_position(OBJ_10X, max_travel_um)[1]


def test_geometric_blur_grows_linearly_and_with_na():
    """sigma = |dz| NA / sqrt(n^2 - NA^2) / 2."""
    assert geometric_blur_sigma_um(OBJ_63X, 20.0) == pytest.approx(2 * geometric_blur_sigma_um(OBJ_63X, 10.0))
    assert geometric_blur_sigma_um(OBJ_63X, -10.0) == geometric_blur_sigma_um(OBJ_63X, 10.0)
    assert geometric_blur_sigma_um(OBJ_10X, 10.0) == pytest.approx(10.0 * 0.30 / np.sqrt(1 - 0.09) / 2)
    assert geometric_blur_sigma_um(OBJ_63X, 10.0) > 5 * geometric_blur_sigma_um(OBJ_10X, 10.0)


def test_geometric_blur_uses_the_na_the_medium_passes():
    """P5: an oil lens in air passes NA 1.0, so its far-defocus disk is ~2.7x narrower than with 1.40."""
    from microscope_sim.aberrations import effective_numerical_aperture
    from microscope_sim.presets import AIR

    na_in_air = effective_numerical_aperture(OBJ_63X, AIR)
    assert na_in_air == pytest.approx(1.0)
    ratio = geometric_blur_sigma_um(OBJ_63X, 10.0) / geometric_blur_sigma_um(OBJ_63X, 10.0, na_in_air)
    assert ratio == pytest.approx(2.7, abs=0.1)
    assert geometric_blur_sigma_um(OBJ_63X, 10.0, OBJ_63X.numerical_aperture) == geometric_blur_sigma_um(OBJ_63X, 10.0)


def test_far_defocus_blur_conserves_light_and_becomes_uniform():
    image = np.zeros((64, 64), dtype=np.float32)
    image[10, 20] = 100.0
    assert blur_far_defocus(image, 0.0) is image
    blurred = blur_far_defocus(image, 3.0)
    assert blurred.sum() == pytest.approx(100.0, rel=1e-5)
    assert blurred.max() < 2.0
    uniform = blur_far_defocus(image, 1000.0)
    assert np.allclose(uniform, 100.0 / image.size, rtol=1e-3)


def test_split_defocus_inside_and_outside_range():
    low_um, high_um = FOCUS_RANGE_UM
    assert split_defocus_um(1.0) == (1.0, 0.0)
    assert split_defocus_um(high_um + 5.0) == (high_um, pytest.approx(5.0))
    assert split_defocus_um(low_um - 2.0) == (low_um, pytest.approx(-2.0))


@pytest.fixture(scope="module")
def microscope():
    return VirtualMicroscope(seed=0)


def _settings(focus_um, objective="63x / 1.40 Oil"):
    return AcquisitionSettings(CELLS, objective, focus_um, laser_power_mw=1.0, exposure_ms=100)


def test_far_out_of_focus_image_keeps_its_light_but_loses_contrast(microscope):
    """The extra blur beyond the detailed range moves light around but loses none.

    (Compared with the image at the edge of the detailed range: between sharp
    focus and that edge, light from cells near the field border can spread out
    of the camera field, as on a real microscope.)"""
    objective = OBJECTIVES["63x / 1.40 Oil"]
    sharp = microscope.mean_photon_image(_settings(1.5))
    edge_position_um = FOCUS_RANGE_UM[1] / microscope.axial_scale(_settings(0.0)) - objective.parfocal_error_um
    edge = microscope.mean_photon_image(_settings(edge_position_um))
    far = microscope.mean_photon_image(_settings(100.0))
    assert far.sum() == pytest.approx(edge.sum(), rel=1e-3)
    assert far.sum() == pytest.approx(sharp.sum(), rel=0.1)
    assert far.std() / far.mean() < 0.01 < sharp.std() / sharp.mean()


def test_image_is_continuous_at_the_edge_of_the_detailed_range(microscope):
    objective = OBJECTIVES["63x / 1.40 Oil"]
    edge_position_um = FOCUS_RANGE_UM[1] / microscope.axial_scale(_settings(0.0)) - objective.parfocal_error_um
    inside = microscope.mean_photon_image(_settings(edge_position_um - 0.01))
    outside = microscope.mean_photon_image(_settings(edge_position_um + 0.01))
    assert np.abs(outside - inside).max() < 0.02 * inside.max()


def test_driving_into_the_coverslip_is_reported_and_stops(microscope):
    pressed = _settings(800.0)
    assert microscope.lens_touching(pressed)
    assert microscope.lens_gap_um(pressed) == pytest.approx(0.0)
    assert not microscope.lens_touching(_settings(1.5))


def test_parfocal_error_needs_refocusing_at_63x(microscope):
    """The same focus position images a different plane than an error-free lens would."""
    error_um = OBJECTIVES["63x / 1.40 Oil"].parfocal_error_um
    as_set = microscope.mean_photon_image(_settings(1.5))
    refocused = microscope.mean_photon_image(_settings(1.5 - error_um))
    assert not np.allclose(as_set, refocused, rtol=0.05)


def test_collision_warning_text_fills_in():
    from microscope_sim.didactic_help import FOCUS_WARNINGS
    text = FOCUS_WARNINGS["lens_touching"].format(objective="63x / 1.40 Oil", working_distance_mm=0.14)
    assert "63x" in text and "0.14 mm" in text and "{" not in text


def test_focal_plane_moves_by_the_best_focus_scale_per_objective_travel():
    """Focal shift (B22): paraxially n_sample / n_lens (1.33 for a dry lens into water, 0.88 for an oil
    lens); at high NA the steep rays refract more, and the best focus moves 1.46 um (dry 40x / 0.75)
    or 0.74 um (63x / 1.40 oil) per um of travel; an index-matched sample keeps 1:1."""
    assert axial_scale(1.333, 1.0) == pytest.approx(1.333)
    assert axial_scale(1.333, 1.518) == pytest.approx(0.878, abs=1e-3)
    assert best_focus_scale(OBJ_10X, AIR, 1.333) == pytest.approx(1.333, rel=0.02)  # low NA: paraxial
    assert focal_plane_um(OBJ_63X, 10.0, 0.878) == pytest.approx(0.878 * (10.0 + OBJ_63X.parfocal_error_um))
    microscope = VirtualMicroscope(seed=0)
    dry = AcquisitionSettings("Thick bead block, 100 µm gel (DAPI, EGFP, mCherry)", "40x / 0.75 Dry", 10.0, 1.0, 100.0)
    oil = AcquisitionSettings(dry.specimen_name, "63x / 1.40 Oil", 10.0, 1.0, 100.0)
    dry_lens = OBJECTIVES["40x / 0.75 Dry"]
    assert microscope.focal_plane_um(dry) == pytest.approx(  # water sample, air under the lens
        best_focus_scale(dry_lens, AIR, 1.333) * (10.0 + dry_lens.parfocal_error_um), abs=0.01)
    assert microscope.focal_plane_um(oil) == pytest.approx(
        best_focus_scale(OBJ_63X, OIL, 1.333) * (10.0 + OBJ_63X.parfocal_error_um), abs=0.01)
    assert 0.70 < microscope.axial_scale(oil) < 0.78
    # Water instead of oil under the oil lens: the sample is index-matched to the lens medium.
    assert microscope.axial_scale(replace(oil, immersion_name="Water")) == pytest.approx(1.0)


def test_working_distance_limits_objective_travel_not_depth():
    """The lens touches the coverslip after WD of travel; in water an oil lens then focuses
    only ~0.74 x WD deep (63x / 1.40 oil: ~104 um instead of 140 um; best focus, B22)."""
    microscope = VirtualMicroscope(seed=0)
    oil = AcquisitionSettings("Thick bead block, 100 µm gel (DAPI, EGFP, mCherry)", "63x / 1.40 Oil", 500.0, 1.0, 100.0)
    assert microscope.lens_touching(oil) and microscope.lens_gap_um(oil) == pytest.approx(0.0)
    assert microscope.focal_plane_um(oil) == pytest.approx(140.0 * best_focus_scale(OBJ_63X, OIL, 1.333), abs=0.1)
