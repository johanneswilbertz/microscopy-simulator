"""Tests of the photon budget: irradiance, collection efficiency and brightness scaling."""

import math

import pytest

from microscope_sim.photon_budget import (
    absorption_cross_section_cm2, collection_efficiency, fov_area_um2, irradiance_mw_per_um2,
    irradiance_w_per_cm2, object_pixel_area_um2, photons_per_fluorophore,
    photons_per_pixel_uniform_layer,
)
from microscope_sim.presets import EGFP, OBJECTIVES

OBJ_63X = OBJECTIVES["63x / 1.40 Oil"]
OBJ_10X = OBJECTIVES["10x / 0.30 Dry"]
PIXEL_UM, SIZE_PX = 6.5, 512


def _per_fluorophore(objective=OBJ_63X, power_mw=1.0, exposure_ms=100.0):
    return photons_per_fluorophore(EGFP, objective, power_mw, exposure_ms, PIXEL_UM, SIZE_PX)


def _per_pixel(objective, density_per_um2=100.0, power_mw=1.0, exposure_ms=100.0):
    return photons_per_pixel_uniform_layer(
        density_per_um2, EGFP, objective, power_mw, exposure_ms, PIXEL_UM, SIZE_PX
    )


def _eta(objective):
    return collection_efficiency(objective.numerical_aperture, objective.immersion.refractive_index)


# --- Building blocks ------------------------------------------------------

def test_egfp_cross_section_matches_literature():
    """epsilon = 56,000 /M/cm -> sigma ~ 2.1e-16 cm^2."""
    assert absorption_cross_section_cm2(56_000.0) == pytest.approx(2.14e-16, rel=0.01)


def test_collection_efficiency_is_exact_solid_angle_fraction():
    assert collection_efficiency(1.0, 1.0) == pytest.approx(0.5)  # a full hemisphere
    for objective in OBJECTIVES.values():
        theta = math.asin(objective.numerical_aperture / objective.immersion.refractive_index)
        assert _eta(objective) == pytest.approx((1 - math.cos(theta)) / 2, rel=1e-12)
    assert _eta(OBJ_63X) == pytest.approx(0.30672, rel=1e-4)
    assert _eta(OBJ_10X) == pytest.approx(0.023030, rel=1e-4)


def test_small_angle_approximation_fails_only_at_high_na():
    """eta ~ NA^2 / (4 n^2) is fine at NA 0.3 but ~30 % too low at NA 1.4 / oil."""
    approx = lambda o: o.numerical_aperture**2 / (4 * o.immersion.refractive_index**2)
    assert approx(OBJ_10X) / _eta(OBJ_10X) == pytest.approx(1.0, abs=0.03)
    assert approx(OBJ_63X) / _eta(OBJ_63X) == pytest.approx(0.693, abs=0.005)


def test_areas_scale_with_inverse_magnification_squared():
    assert fov_area_um2(10, PIXEL_UM, SIZE_PX) == pytest.approx((512 * 6.5 / 10) ** 2)
    assert object_pixel_area_um2(63, PIXEL_UM) == pytest.approx((6.5 / 63) ** 2)
    assert fov_area_um2(10, PIXEL_UM, SIZE_PX) / fov_area_um2(63, PIXEL_UM, SIZE_PX) == pytest.approx(39.69)


def test_irradiance_units_and_typical_range():
    e63 = irradiance_mw_per_um2(1.0, fov_area_um2(63, PIXEL_UM, SIZE_PX))
    assert irradiance_w_per_cm2(e63) == pytest.approx(1.0e-3 / ((512 * 6.5 / 63) ** 2 * 1e-8))
    assert 10 < irradiance_w_per_cm2(e63) < 100  # typical widefield range in W/cm^2 per mW


def test_photons_linear_in_power_and_exposure():
    base = _per_fluorophore()
    assert _per_fluorophore(power_mw=3.0) == pytest.approx(3 * base)
    assert _per_fluorophore(exposure_ms=25.0) == pytest.approx(base / 4)
    assert _per_fluorophore(power_mw=0.0) == 0.0
    assert 50 < base < 500  # tens to hundreds of photons per GFP per 100 ms


# --- Brightness scaling between objectives (fixed power and exposure) ------

def test_point_source_brightness_ratio_is_m_squared_times_eta_ratio():
    """One fluorophore: concentrated excitation (M^2) x collection (eta)."""
    ratio = _per_fluorophore(OBJ_63X) / _per_fluorophore(OBJ_10X)
    expected = (63 / 10) ** 2 * _eta(OBJ_63X) / _eta(OBJ_10X)
    print(f"\npoint source 63x/1.40 vs 10x/0.30: {ratio:.2f}x (= 39.69 x {_eta(OBJ_63X) / _eta(OBJ_10X):.3f})")
    assert ratio == pytest.approx(expected, rel=1e-12)
    assert ratio == pytest.approx(528.6, rel=1e-3)


def test_uniform_layer_pixel_brightness_ratio_is_eta_ratio_only():
    """Extended sample: M^2 (excitation) and 1/M^2 (pixel area) cancel exactly."""
    ratio = _per_pixel(OBJ_63X) / _per_pixel(OBJ_10X)
    print(f"\nuniform layer per pixel 63x/1.40 vs 10x/0.30: {ratio:.3f}x")
    assert ratio == pytest.approx(_eta(OBJ_63X) / _eta(OBJ_10X), rel=1e-12)
    assert ratio == pytest.approx(13.318, rel=1e-3)


@pytest.mark.parametrize("name", list(OBJECTIVES))
def test_uniform_layer_pixel_signal_independent_of_magnification(name):
    """Same NA and n at a different magnification gives the same photons per pixel."""
    from dataclasses import replace
    objective = OBJECTIVES[name]
    doubled = replace(objective, magnification=2 * objective.magnification)
    assert _per_pixel(doubled) == pytest.approx(_per_pixel(objective), rel=1e-12)
    assert _per_fluorophore(doubled) == pytest.approx(4 * _per_fluorophore(objective), rel=1e-12)
