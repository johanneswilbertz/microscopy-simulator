"""Tests of the photon budget: irradiance, collection efficiency and brightness scaling.

All photon numbers go through `photons_per_molecule`, the one path the app uses (P6).
"""

import math
from dataclasses import replace

import pytest

from microscope_sim.photon_budget import (
    absorption_cross_section_cm2, collected_fraction, collection_efficiency, fov_area_um2,
    irradiance_mw_per_um2, irradiance_w_per_cm2, object_pixel_area_um2, photons_per_molecule,
)
from microscope_sim.presets import AIR, EGFP, LIGHT_PATHS, MOUNTANT, OBJECTIVES, OIL, PBS, WATER

OBJ_63X = OBJECTIVES["63x / 1.40 Oil"]
OBJ_40X = OBJECTIVES["40x / 0.75 Dry"]
OBJ_10X = OBJECTIVES["10x / 0.30 Dry"]
GFP_CUBE = LIGHT_PATHS["GFP (488 / 525-50)"]
PIXEL_UM, SIZE_PX = 6.5, 512


def _per_fluorophore(objective=OBJ_63X, power_mw=1.0, exposure_ms=100.0, lens_medium=None, specimen_medium=WATER):
    """Photons per EGFP molecule through the GFP cube with the 488 nm line."""
    return photons_per_molecule(EGFP, objective, GFP_CUBE, (488.0,), power_mw, exposure_ms, PIXEL_UM, SIZE_PX,
                                lens_medium, specimen_medium)


def _per_pixel(objective, density_per_um2=100.0, specimen_medium=WATER):
    """Photons per camera pixel from a uniform in-focus layer: density x pixel area at the sample x N."""
    pixel_area_um2 = object_pixel_area_um2(objective.magnification, PIXEL_UM)
    return density_per_um2 * pixel_area_um2 * _per_fluorophore(objective, specimen_medium=specimen_medium)


def _eta(objective):
    """Cone measured in the immersion medium (the formula alone; specimen matching the immersion)."""
    return collection_efficiency(objective.numerical_aperture, objective.immersion.refractive_index)


def _eta_water(objective):
    return collected_fraction(objective, None, WATER)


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
    """One fluorophore: concentrated excitation (M^2) x collection (eta, cone in the specimen's water)."""
    ratio = _per_fluorophore(OBJ_63X) / _per_fluorophore(OBJ_10X)
    assert ratio == pytest.approx((63 / 10) ** 2 * _eta_water(OBJ_63X) / _eta_water(OBJ_10X), rel=1e-12)


def test_uniform_layer_pixel_brightness_ratio_is_eta_ratio_only():
    """Extended sample: M^2 (excitation) and 1/M^2 (pixel area) cancel exactly."""
    ratio = _per_pixel(OBJ_63X) / _per_pixel(OBJ_10X)
    assert ratio == pytest.approx(_eta_water(OBJ_63X) / _eta_water(OBJ_10X), rel=1e-12)


@pytest.mark.parametrize("name", list(OBJECTIVES))
def test_uniform_layer_pixel_signal_independent_of_magnification(name):
    """Same NA and n at a different magnification gives the same photons per pixel."""
    objective = OBJECTIVES[name]
    doubled = replace(objective, magnification=2 * objective.magnification)
    assert _per_pixel(doubled) == pytest.approx(_per_pixel(objective), rel=1e-12)
    assert _per_fluorophore(doubled) == pytest.approx(4 * _per_fluorophore(objective), rel=1e-12)


# --- Collection from the specimen's medium (P1a) --------------------------

def test_cone_is_measured_in_the_specimen_medium():
    """sin theta = NA_eff / n_specimen with NA_eff = min(NA, n_lens_medium, n_specimen)."""
    assert collected_fraction(OBJ_40X, None, WATER) == pytest.approx(collection_efficiency(0.75, 1.333))
    assert collected_fraction(OBJ_40X, None, WATER) == pytest.approx(0.0866, abs=2e-4)
    # An oil lens collects the whole half-space from water: no ray leaves water above NA 1.333.
    assert collected_fraction(OBJ_63X, None, WATER) == pytest.approx(0.5)
    # In mountant (n 1.46) the lens's NA 1.40 limits the cone again.
    assert collected_fraction(OBJ_63X, None, MOUNTANT) == pytest.approx(collection_efficiency(1.40, 1.46))
    # The old rule (cone in the immersion medium) holds only when the specimen matches the immersion.
    assert collected_fraction(OBJ_63X, None, OIL) == pytest.approx(_eta(OBJ_63X))


def test_dry_lens_is_much_dimmer_than_oil_for_cells_in_buffer():
    """Per pixel, a uniform layer in PBS: 63x / 1.40 oil vs 40x / 0.75 dry is ~5.8x (it was 1.8x)."""
    ratio = _per_pixel(OBJ_63X, specimen_medium=PBS) / _per_pixel(OBJ_40X, specimen_medium=PBS)
    assert 5.0 < ratio < 6.5
    assert ratio == pytest.approx(collected_fraction(OBJ_63X, None, PBS) / collected_fraction(OBJ_40X, None, PBS))


def test_missing_oil_limits_collection_to_na_1():
    """Air under an oil lens: rays above NA 1.0 are totally reflected; from water eta 0.5 -> 0.169."""
    assert _per_fluorophore(lens_medium=AIR) / _per_fluorophore(lens_medium=OIL) == pytest.approx(
        collection_efficiency(1.0, 1.333) / 0.5, rel=1e-9)
    assert _per_fluorophore(lens_medium=None) == _per_fluorophore(lens_medium=OIL)


def test_microscope_counts_photons_in_each_specimens_medium():
    """Fixed cells sit in PBS, live cells in culture medium, the bead slide in water."""
    from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope
    from microscope_sim.presets import CULTURE_MEDIUM
    microscope = VirtualMicroscope(seed=0)
    expected = {"Fixed cells (DAPI, EGFP, mCherry)": PBS, "Live cells (Hoechst, EGFP, mito-mCherry)": CULTURE_MEDIUM,
                "Multi-color beads (sub-resolution)": WATER}
    for name, medium in expected.items():
        assert microscope.specimen(name).medium == medium
        settings = AcquisitionSettings(name, "40x / 0.75 Dry", 0.0, 1.0, 100.0)
        assert microscope.dye_photons(settings)["EGFP"] == pytest.approx(
            _per_fluorophore(OBJ_40X, specimen_medium=medium), rel=1e-12)
