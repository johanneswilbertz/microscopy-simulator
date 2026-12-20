"""Tests of optical formulas against analytical values and scaling laws."""

import pytest

from microscope_sim import optics
from microscope_sim.presets import CAMERA_PIXEL_SIZE_UM, IMAGE_SIZE_PX, MICROSCOPES, OBJECTIVES

GFP_EMISSION_NM = 520.0
OIL_63X = OBJECTIVES["63x / 1.40 Oil"]


# --- Lateral resolution ----------------------------------------------------

def test_lateral_resolution_known_value():
    # 0.61 * 520 / 1.4 = 226.57 nm
    assert optics.lateral_resolution_nm(GFP_EMISSION_NM, 1.4) == pytest.approx(226.571, rel=1e-4)


def test_lateral_resolution_halves_when_na_doubles():
    d1 = optics.lateral_resolution_nm(500.0, 0.5)
    d2 = optics.lateral_resolution_nm(500.0, 1.0)
    assert d2 == pytest.approx(d1 / 2)


def test_lateral_resolution_scales_linearly_with_wavelength():
    blue = optics.lateral_resolution_nm(450.0, 1.4)
    red = optics.lateral_resolution_nm(675.0, 1.4)
    assert red / blue == pytest.approx(1.5)


# --- Axial resolution ------------------------------------------------------

def test_axial_resolution_known_value():
    # 2 * 520 * 1.518 / 1.4^2 = 805.47 nm
    d_z = optics.axial_resolution_nm(GFP_EMISSION_NM, 1.4, 1.518)
    assert d_z == pytest.approx(805.47, rel=1e-4)


def test_axial_resolution_is_worse_than_lateral():
    for obj in OBJECTIVES.values():
        n = obj.immersion.refractive_index
        na = obj.numerical_aperture
        assert optics.axial_resolution_nm(520, na, n) > optics.lateral_resolution_nm(520, na)


def test_axial_resolution_scales_with_inverse_na_squared():
    d1 = optics.axial_resolution_nm(500.0, 0.5, 1.0)
    d2 = optics.axial_resolution_nm(500.0, 1.0, 1.0)
    assert d2 == pytest.approx(d1 / 4)


# --- Depth of field --------------------------------------------------------

def test_depth_of_field_known_value_63x_oil():
    # 0.52 * 1.518 / 1.96 + 1.518 * 6.5 / (63 * 1.4) = 0.40273 + 0.11187 µm
    dof_um = optics.depth_of_field_um(GFP_EMISSION_NM, 1.4, 1.518, 63.0, 6.5)
    assert dof_um == pytest.approx(0.5146, rel=1e-3)


def test_depth_of_field_known_value_10x_dry():
    # 0.52 / 0.09 + 6.5 / 3.0 = 5.7778 + 2.1667 µm
    dof_um = optics.depth_of_field_um(GFP_EMISSION_NM, 0.3, 1.0, 10.0, 6.5)
    assert dof_um == pytest.approx(7.9444, rel=1e-3)


def test_depth_of_field_shrinks_as_na_increases():
    """On one microscope and in one immersion medium, a higher NA gives a thinner focal layer. (Across
    sets the camera term n e / (M NA) can win: 20x/0.80 has more depth of field than 40x/0.75.)"""
    for model in MICROSCOPES.values():
        lenses = [OBJECTIVES[name] for name in model.objective_names if OBJECTIVES[name].phase_ring is None]
        for medium in {o.immersion for o in lenses}:
            objectives = sorted((o for o in lenses if o.immersion == medium), key=lambda o: o.numerical_aperture)
            dofs_um = [
                optics.depth_of_field_um(GFP_EMISSION_NM, o.numerical_aperture, o.immersion.refractive_index,
                                         o.magnification, CAMERA_PIXEL_SIZE_UM)
                for o in objectives
            ]
            assert dofs_um == sorted(dofs_um, reverse=True), (model.name, medium.name)


# --- Collection angle ------------------------------------------------------

def test_half_angle_is_90_degrees_when_na_equals_n():
    assert optics.collection_half_angle_deg(1.0, 1.0) == pytest.approx(90.0)


def test_half_angle_63x_oil():
    # arcsin(1.4 / 1.518) = 67.26 degrees
    assert optics.collection_half_angle_deg(1.4, 1.518) == pytest.approx(67.26, abs=0.01)


# --- Brightness ------------------------------------------------------------

def test_brightness_scales_with_na_to_the_fourth():
    b1 = optics.relative_fluorescence_brightness(0.5, 40.0)
    b2 = optics.relative_fluorescence_brightness(1.0, 40.0)
    assert b2 / b1 == pytest.approx(16.0)


def test_brightness_falls_with_magnification_squared():
    b1 = optics.relative_fluorescence_brightness(1.0, 20.0)
    b2 = optics.relative_fluorescence_brightness(1.0, 40.0)
    assert b2 / b1 == pytest.approx(0.25)


def test_oil_63x_is_brighter_than_dry_40x():
    dry_40x = OBJECTIVES["40x / 0.75 Dry"]
    b_oil = optics.relative_fluorescence_brightness(OIL_63X.numerical_aperture, OIL_63X.magnification)
    b_dry = optics.relative_fluorescence_brightness(dry_40x.numerical_aperture, dry_40x.magnification)
    assert b_oil > b_dry


# --- Sampling and field of view --------------------------------------------

def test_pixel_size_at_sample():
    # 6.5 µm / 63 = 103.17 nm
    assert optics.pixel_size_at_sample_nm(6.5, 63.0) == pytest.approx(103.175, rel=1e-4)


def test_field_of_view_10x():
    # 512 * 6.5 / 10 = 332.8 µm
    assert optics.field_of_view_um(512, 6.5, 10.0) == pytest.approx(332.8)


def test_field_of_view_shrinks_with_magnification():
    fov_10x = optics.field_of_view_um(IMAGE_SIZE_PX, CAMERA_PIXEL_SIZE_UM, 10.0)
    fov_100x = optics.field_of_view_um(IMAGE_SIZE_PX, CAMERA_PIXEL_SIZE_UM, 100.0)
    assert fov_10x / fov_100x == pytest.approx(10.0)


@pytest.mark.parametrize("objective", OBJECTIVES.values(), ids=lambda o: o.name)
def test_high_na_presets_satisfy_rayleigh_nyquist_sampling(objective):
    """Pixels should be at most half the Rayleigh resolution d / 2.

    This is the common practical rule. The strict limit set by the optical
    cutoff frequency, lambda / (4 NA), is finer still; 63x does not meet it
    (see tests/test_psf.py), which the PSF handles by pixel integration.
    Low-NA objectives are allowed to undersample (common in practice), so
    only objectives with NA >= 1.0 are checked. The 40x / 1.20 W is the one
    deliberate exception (S1): with 6.5 um camera pixels it undersamples
    (162 nm pixels vs 132 nm needed), as on real widefield stands without an
    extra 1.5x tube lens; the engine integrates its pixels on a 2 x 2 finer grid.
    """
    if objective.numerical_aperture < 1.0:
        pytest.skip("low-NA objectives are typically undersampled")
    if objective.magnification < 60:
        pytest.skip("40x / 1.20 W: undersampled by the 6.5 um camera pixels (a lesson, not an error)")
    d_nm = optics.lateral_resolution_nm(GFP_EMISSION_NM, objective.numerical_aperture)
    pixel_nm = optics.pixel_size_at_sample_nm(CAMERA_PIXEL_SIZE_UM, objective.magnification)
    assert pixel_nm <= d_nm / 2


# --- Axial Nyquist sampling ------------------------------------------------

def test_axial_nyquist_step_known_value_63x_oil():
    # 520 / (2 * (1.518 - sqrt(1.518^2 - 1.4^2))) = 520 / (2 * 0.93121) = 279.21 nm
    assert optics.axial_nyquist_step_um(520.0, 1.4, 1.518) == pytest.approx(0.27921, rel=1e-4)


def test_axial_nyquist_step_approaches_paraxial_limit_at_low_na():
    # For small NA: dz -> lambda n / NA^2
    step_um = optics.axial_nyquist_step_um(520.0, 0.05, 1.0)
    assert step_um == pytest.approx(0.520 / 0.05**2, rel=1e-3)


def test_axial_nyquist_step_shrinks_with_na():
    steps = [
        optics.axial_nyquist_step_um(520.0, o.numerical_aperture, o.immersion.refractive_index)
        for o in sorted(OBJECTIVES.values(), key=lambda o: o.numerical_aperture)
    ]
    assert steps == sorted(steps, reverse=True)


def test_lateral_nyquist_pixel():
    """p = lambda / (4 NA): 93 nm for green light at NA 1.40, so 63x on 6.5 um pixels (103 nm) is slightly
    undersampled and zoom 1.5 is enough; 433 nm at NA 0.30."""
    assert optics.lateral_nyquist_pixel_nm(520.0, 1.40) == pytest.approx(92.86, abs=0.01)
    assert optics.lateral_nyquist_pixel_nm(520.0, 1.40) < optics.pixel_size_at_sample_nm(6.5, 63.0)
    assert optics.lateral_nyquist_pixel_nm(520.0, 1.40) > optics.pixel_size_at_sample_nm(6.5, 63.0) / 1.5
    assert optics.lateral_nyquist_pixel_nm(520.0, 0.30) == pytest.approx(433.3, abs=0.1)
    assert optics.lateral_nyquist_pixel_nm(520.0, 1.40) < optics.lateral_resolution_nm(520.0, 1.40) / 2.0
