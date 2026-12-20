"""Confocal point-scan PSF (C0b): CONFOCAL_PLAN technical check 1 and the section 7 invariants."""

import numpy as np
import pytest

from microscope_sim.confocal import (
    SATURATION_STEPS, airy_unit_nm, confocal_profiles, confocal_rows, pinhole_au_from_um, pinhole_radius_nm,
    pinhole_signal_fraction, ring_overlap_matrix, saturated_signal_fraction, saturation_step,
)
from microscope_sim.presets import OBJECTIVES
from microscope_sim.psf import (
    PixelIntegrator, ProfileRequest, max_grid_radius_nm, psf_plane_energy_nm2, radial_psf, scaled_profile_steps,
)

NA, N = 1.4, 1.518  # 63x oil into oil: no aberration
EXC_NM, DET_NM = 488.0, 520.0
STEP_NM = 10.0
R_NM = np.arange(3001) * STEP_NM  # to 30 um: holds defocused spots up to ~20 um
PINHOLES_AU = (0.2, 0.5, 1.0, 2.0, 5.0)


def _rows(z_um, pinhole_au):
    z_um = np.atleast_1d(np.asarray(z_um, dtype=float))
    exc = radial_psf(R_NM, z_um, EXC_NM, NA, N, samples_per_cycle=8)
    det = radial_psf(R_NM, z_um, DET_NM, NA, N, samples_per_cycle=8)
    return confocal_rows(exc, det, STEP_NM, EXC_NM, DET_NM, NA, pinhole_au)


def _plane_integrals(rows):
    """Integral of each row over the plane, 2 pi r dr (trapezoid)."""
    return np.trapezoid(rows * 2.0 * np.pi * R_NM, R_NM, axis=-1)


def _half_width(z_um, values):
    """Where a curve falling from its maximum at z = 0 crosses half of it (linear interpolation)."""
    half = values[0] / 2.0
    k = int(np.argmax(values < half))
    return z_um[k - 1] + (values[k - 1] - half) / (values[k - 1] - values[k]) * (z_um[k] - z_um[k - 1])


def test_airy_unit_and_pinhole_size():
    assert airy_unit_nm(520.0, 1.4) == pytest.approx(1.22 * 520.0 / 1.4)
    assert pinhole_radius_nm(1.0, 520.0, 1.4) == pytest.approx(0.61 * 520.0 / 1.4)
    assert airy_unit_nm(650.0, 1.4) / airy_unit_nm(520.0, 1.4) == pytest.approx(650.0 / 520.0)  # follows lambda
    assert airy_unit_nm(520.0, 0.7) == pytest.approx(2 * airy_unit_nm(520.0, 1.4))  # and 1 / NA
    # A 50 um disk pinhole behind 100x is ~1.1 AU at NA 1.45 (CONFOCAL_PLAN section 3.3)
    assert pinhole_au_from_um(50.0, 100.0, 520.0, 1.45) == pytest.approx(1.14, abs=0.02)


def test_ring_overlap_integrates_a_flat_profile_to_the_disk_area():
    radius_nm = 230.0
    overlap = ring_overlap_matrix(STEP_NM, 400, radius_nm)
    area = overlap @ np.ones(400)
    for i in (0, 10, 100, 300):  # disk over the center, overlapping it, far out
        assert area[i] == pytest.approx(np.pi * radius_nm**2, rel=0.02)


def test_in_focus_transmission_at_one_airy_unit_is_the_airy_disk_share():
    """A point in focus on the axis: a 1 AU pinhole passes the Airy disk to its first dark ring, 83.8 %."""
    det = radial_psf(R_NM, [0.0], DET_NM, NA, N)
    overlap = ring_overlap_matrix(STEP_NM, R_NM.size, pinhole_radius_nm(1.0, DET_NM, NA))
    transmission = (overlap @ det[0]) / psf_plane_energy_nm2(DET_NM, NA)
    assert transmission[0] == pytest.approx(0.838, abs=0.01)
    assert np.all(transmission <= 1.0 + 1e-3)


def test_open_pinhole_gives_widefield_haze_without_sectioning():
    """Technical check 1: an open pinhole leaves h_exc alone, so each plane holds the same light."""
    z_um = np.array([0.0, 1.0, 2.0, 4.0])
    integrals = _plane_integrals(_rows(z_um, 100.0))  # 23 um across: wider than every spot here
    assert integrals == pytest.approx(integrals[0], rel=0.01)
    assert integrals[0] == pytest.approx(1.0, abs=0.02)


def test_in_focus_signal_rises_with_the_pinhole_and_never_exceeds_widefield():
    z_um = np.array([0.0, 0.5, 1.0, 2.0, 4.0])
    in_focus = []
    for au in PINHOLES_AU:
        integrals = _plane_integrals(_rows(z_um, au))
        assert np.all(integrals <= 1.0 + 1e-3)
        in_focus.append(integrals[0])
    assert np.all(np.diff(in_focus) > 0)


def test_sectioning_widens_as_the_pinhole_opens():
    """Technical check 1: the axial width of the plane-integral curve grows with the pinhole."""
    z_um = np.linspace(0.0, 2.0, 41)
    widths = [_half_width(z_um, _plane_integrals(_rows(z_um, au))) for au in (0.5, 1.0, 2.0)]
    assert widths[0] < widths[1] < widths[2]


def test_far_from_focus_the_plane_integral_falls_as_one_over_z_squared():
    z_um = np.array([5.0, 10.0])  # spot radii ~12 and ~24 um: far wider than the pinhole, inside R_NM
    integrals = _plane_integrals(_rows(z_um, 1.0))
    slope = np.log(integrals[1] / integrals[0]) / np.log(2.0)
    assert slope == pytest.approx(-2.0, abs=0.3)


def test_one_airy_unit_narrows_the_axial_spot():
    """On the axis, h_c at 1 AU is clearly narrower in z than the widefield PSF (about 1/1.4 or less)."""
    z_um = np.linspace(0.0, 2.0, 201)
    widefield = radial_psf(np.array([0.0]), z_um, DET_NM, NA, N)[:, 0]
    confocal = _rows(z_um, 1.0)[:, 0]
    ratio = _half_width(z_um, widefield) / _half_width(z_um, confocal)
    assert 1.2 < ratio < 1.6


def test_tables_and_pixel_integration_keep_the_light():
    """The ScaledProfiles route (shared tables, PixelIntegrator) gives the same in-focus light as the
    direct radial integral."""
    objective = OBJECTIVES["63x / 1.40 Oil"]
    z_um = np.array([0.0, 1.0, 3.0])
    pixel_nm, size_px = 50.0, 256
    requests = [ProfileRequest(EXC_NM, pixel_nm, size_px, tuple(z_um)),
                ProfileRequest(DET_NM, pixel_nm, size_px, tuple(z_um))]
    table = [p for p in scaled_profile_steps(objective, None, requests) if p is not None][0]
    profiles = confocal_profiles(table, table, z_um, EXC_NM, DET_NM, NA, 1.0, max_grid_radius_nm(size_px, pixel_nm, 2))
    integrator = PixelIntegrator(profiles, objective, None, DET_NM, pixel_nm, size_px)
    quadrants = integrator.quadrants(z_um)
    # whole plane from a quadrant: 4x, minus the doubled center row and column
    totals = [4 * q.sum() - 2 * q[0, :].sum() - 2 * q[:, 0].sum() + q[0, 0] for q in quadrants]
    direct = _plane_integrals(_rows(z_um, 1.0))
    assert totals == pytest.approx(direct, rel=0.03)


def _saturated_tables(saturations, z_um=(0.0, 3.0)):
    """In-focus and defocused confocal rows (1 AU) at the given saturation steps, on a common radial grid."""
    objective = OBJECTIVES["63x / 1.40 Oil"]
    z_um = np.array(z_um)
    requests = [ProfileRequest(EXC_NM, 50.0, 256, tuple(z_um)), ProfileRequest(DET_NM, 50.0, 256, tuple(z_um))]
    table = [p for p in scaled_profile_steps(objective, None, requests) if p is not None][0]
    radius_nm = max_grid_radius_nm(256, 50.0, 2)
    results = []
    for s in saturations:
        profiles = confocal_profiles(table, table, z_um, EXC_NM, DET_NM, NA, 1.0, radius_nm, saturation=s)
        rows = profiles.values[profiles.rows(z_um, DET_NM)]
        results.append((np.arange(rows.shape[-1]) * profiles.radial_step * DET_NM, rows))
    return results


def test_the_saturation_steps_and_the_spot_light_left():
    """eta(s) of a two-level dye under an Airy spot: ~1 below s = 0.1, 0.72 at s = 1, 0.33 at s = 10;
    a pinhole collects the flattened core, so its signal saturates a little more."""
    assert saturated_signal_fraction(0.0) == 1.0
    assert saturated_signal_fraction(0.1) == pytest.approx(0.957, abs=0.005)
    assert saturated_signal_fraction(1.0) == pytest.approx(0.72, abs=0.01)
    assert saturated_signal_fraction(10.0) == pytest.approx(0.33, abs=0.01)
    assert pinhole_signal_fraction(1.0, 1.0, DET_NM, EXC_NM) < saturated_signal_fraction(1.0)
    assert pinhole_signal_fraction(1.0, None, DET_NM, EXC_NM) == saturated_signal_fraction(1.0)
    assert saturation_step(0.01) == 0.0 and saturation_step(1.0) == pytest.approx(1.049)
    assert all(b / a == pytest.approx(1.6, rel=0.01) for a, b in zip(SATURATION_STEPS, SATURATION_STEPS[1:]))


def test_saturation_dims_the_focus_more_than_the_haze_and_widens_the_spot():
    """Technical check 5 (C1b): the in-focus light at 1 AU falls to the pinhole fraction, a plane 3 um
    away (lit weakly) hardly saturates, and the flattened core widens the in-focus spot."""
    (r_nm, linear), (_, saturated) = _saturated_tables((0.0, 10.0))
    def plane(rows):
        return np.trapezoid(rows * r_nm, r_nm, axis=-1)
    ratio = plane(saturated) / plane(linear)
    assert ratio[0] == pytest.approx(pinhole_signal_fraction(10.0, 1.0, DET_NM, EXC_NM), rel=0.03)
    assert ratio[1] > 0.9 > 0.5 > ratio[0]
    def half_width_nm(row):
        return r_nm[np.argmax(row < row[0] / 2.0)]
    assert half_width_nm(saturated[0]) > 1.1 * half_width_nm(linear[0])
