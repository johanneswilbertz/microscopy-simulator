"""Tests of the immersion-mismatch model: usable NA, spherical aberration, light budget."""

import numpy as np
import pytest

from microscope_sim.aberrations import (
    effective_numerical_aperture, immersion_status, medium_at_lens, mismatch_pupil_phase,
    rms_aberration_waves,
)
from microscope_sim.photon_budget import photons_per_fluorophore
from microscope_sim.presets import AIR, EGFP, OBJECTIVES, OIL, WATER
from microscope_sim.psf import psf_3d, psf_plane_energy_nm2, radial_psf

OIL_63X, DRY_40X, DRY_10X = (OBJECTIVES[n] for n in ("63x / 1.40 Oil", "40x / 0.75 Dry", "10x / 0.30 Dry"))
WAVELENGTH_NM = 507.0


def test_a_drop_only_reaches_short_working_distance_lenses():
    assert medium_at_lens(DRY_40X, OIL) is OIL  # 0.66 mm: dips into the drop
    assert medium_at_lens(DRY_10X, OIL) is AIR  # 16 mm: stays dry
    assert immersion_status(DRY_10X, OIL) == "ok"


@pytest.mark.parametrize("objective, applied, status", [
    (OIL_63X, OIL, "ok"), (OIL_63X, AIR, "missing"), (OIL_63X, WATER, "wrong_liquid"),
    (DRY_40X, AIR, "ok"), (DRY_40X, OIL, "liquid_on_dry_lens"),
])
def test_immersion_status(objective, applied, status):
    assert immersion_status(objective, applied) == status


def test_total_internal_reflection_limits_the_usable_na():
    assert effective_numerical_aperture(OIL_63X, OIL) == 1.40
    assert effective_numerical_aperture(OIL_63X, WATER) == pytest.approx(1.333)
    assert effective_numerical_aperture(OIL_63X, AIR) == 1.0
    assert effective_numerical_aperture(DRY_40X, OIL) == 0.75


def test_matched_medium_changes_nothing():
    assert mismatch_pupil_phase(OIL_63X, OIL, WAVELENGTH_NM) == (None, 0.0)
    z_um = np.array([-0.5, 0.0, 0.7])
    np.testing.assert_array_equal(
        psf_3d(OIL_63X, WAVELENGTH_NM, 103.0, z_um, size_px=32),
        psf_3d(OIL_63X, WAVELENGTH_NM, 103.0, z_um, size_px=32, lens_medium=OIL),
    )


def test_residual_aberration_cannot_be_focused_away():
    """Piston and best defocus are removed: the residual is orthogonal to both."""
    phase, _ = mismatch_pupil_phase(OIL_63X, AIR, WAVELENGTH_NM)
    rho = (np.arange(4096) + 0.5) / 4096
    defocus = np.sqrt(1.518**2 - rho**2)  # NA_eff = 1.0
    w = phase(rho)
    assert abs(np.average(w, weights=rho)) < 1e-6 * np.abs(w).max()
    assert abs(np.average(w * (defocus - np.average(defocus, weights=rho)), weights=rho)) < 1e-6 * np.abs(w).max()


def test_aberration_is_severe_for_mistakes_and_zero_when_correct():
    assert rms_aberration_waves(OIL_63X, OIL, WAVELENGTH_NM) == 0.0
    assert 8 < rms_aberration_waves(OIL_63X, AIR, WAVELENGTH_NM) < 14  # >> 0.07 (diffraction-limited)
    assert 1.5 < rms_aberration_waves(DRY_40X, OIL, WAVELENGTH_NM) < 4


def test_aberration_conserves_light_but_destroys_the_peak():
    """A pure phase error only redistributes light (Parseval): the plane energy
    approaches lambda^2 / (pi NA_eff^2), while the peak (Strehl ratio) collapses.
    Rays close to the critical angle are scattered very far, so the energy
    converges slowly with radius (~96 % within 400 um)."""
    phase, cycles = mismatch_pupil_phase(OIL_63X, AIR, WAVELENGTH_NM)
    r_nm = np.arange(0.0, 400_000.0, 50.0)
    h = radial_psf(r_nm, np.array([0.0]), WAVELENGTH_NM, 1.0, 1.518,
                   pupil_phase_rad=phase, aberration_cycles=cycles)[0]
    enclosed = np.cumsum(2 * np.pi * r_nm * h) * 50.0 / psf_plane_energy_nm2(WAVELENGTH_NM, 1.0)
    assert enclosed[-1] == pytest.approx(1.0, abs=0.06)
    assert np.all(np.diff(enclosed) >= 0)
    assert h.max() < 0.05  # Strehl ratio: < 5 % of the perfect peak


def test_missing_oil_dims_the_image():
    """Rays beyond the critical angle are lost: collection drops from 0.307 to 0.124."""
    def photons(medium):
        return photons_per_fluorophore(EGFP, OIL_63X, 1.0, 100.0, 6.5, 512, lens_medium=medium)
    assert photons(AIR) / photons(OIL) == pytest.approx(0.124 / 0.307, rel=0.01)
    assert photons(None) == photons(OIL)
