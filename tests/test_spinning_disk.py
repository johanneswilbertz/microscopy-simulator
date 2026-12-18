"""C2a: the spinning-disk PSF (spinning_disk.py, the disk branches of confocal.py).

Technical checks 1 and 4 of CONFOCAL_PLAN for the disk: in focus it is a confocal, far from focus its
plane light levels off at the fill factor (pinhole crosstalk), and a denser lattice loses the sectioning.
"""

import numpy as np
import pytest

from microscope_sim.confocal import (
    ConfocalOptics, confocal_row_steps, confocal_rows, diffraction_confocal_transfers, disk_lattice,
    far_confocal_transfer, gaussian_confocal, pinhole_au_from_um, pinhole_radius_nm, ring_overlap_matrix,
)
from microscope_sim.imaging import ImagingSetup, glow_fraction, glow_weights
from microscope_sim.presets import CSU_W1_DISK, CSU_X1_DISK, OBJECTIVES, WATER
from microscope_sim.psf import PIXEL_QUADRATURE_NODES, max_grid_radius_nm, psf_plane_energy_nm2, radial_psf
from microscope_sim.slab_imaging import GEOMETRIC_WAVES, defocus_waves
from microscope_sim.spinning_disk import LatticeSum, fill_factor, lattice_shells, lattice_sum

EXC_NM, DET_NM, NA, N_OIL = 488.0, 520.0, 1.4, 1.518
W1_PITCH = CSU_W1_DISK.pitch_ratio  # CSU-W1 type: 50 um pinholes, 500 um apart (pitch a placeholder)
MAGNIFICATION = 63.0


def _psfs(defocus_um, step_nm=DET_NM / (16 * NA), r_max_nm=40000.0, exc_nm=EXC_NM, det_nm=DET_NM):
    r_nm = np.arange(0.0, r_max_nm, step_nm)
    d = np.asarray(defocus_um, dtype=float)
    return r_nm, radial_psf(r_nm, d, exc_nm, NA, N_OIL), radial_psf(r_nm, d, det_nm, NA, N_OIL)


def _area(r_nm):
    step_nm = r_nm[1] - r_nm[0]
    return np.where(r_nm == 0, np.pi * (step_nm / 2) ** 2, 2 * np.pi * r_nm * step_nm)


def _rows(defocus_um, pinhole_au, ratio, exc_nm=EXC_NM, det_nm=DET_NM):
    """(radii, plane light per defocus, PSF rows) of the disk (`ratio`) or point scan (None) at 63x / 1.40."""
    r_nm, exc, det = _psfs(defocus_um, exc_nm=exc_nm, det_nm=det_nm)
    h = confocal_rows(exc, det, r_nm[1], exc_nm, det_nm, NA, pinhole_au, ratio)
    return r_nm, h @ _area(r_nm), h


def _fwhm_nm(r_nm, row):
    half = row[0] / 2
    i = int(np.argmax(row < half))
    return 2 * np.interp(half, row[i::-1], r_nm[i::-1])


@pytest.fixture(scope="module")
def w1_au():
    return pinhole_au_from_um(50.0, MAGNIFICATION, DET_NM, NA)


def test_the_lattice_and_its_fill_factor():
    assert fill_factor(W1_PITCH) == pytest.approx(np.pi * 25.0**2 / 500.0**2)
    f, counts = lattice_shells(1000.0, 2.0 / 1000.0)
    assert f[0] == pytest.approx(1e-3) and counts[0] == 4  # (+-1, 0), (0, +-1)
    assert f[1] == pytest.approx(np.sqrt(2) * 1e-3) and counts[1] == 4


def test_poisson_summation_matches_the_lattice_summed_in_space(w1_au):
    """S at 3 um of defocus (the spot reaches the neighbours) by Poisson summation against the lattice
    points summed directly, averaged over the lattice's orientation: within 2 %."""
    step_nm = DET_NM / (16 * NA)
    r_nm = np.arange(0.0, 30000.0, step_nm)
    radius_nm = pinhole_radius_nm(w1_au, DET_NM, NA)
    pitch_nm = 2 * radius_nm * W1_PITCH
    exc = radial_psf(r_nm, np.array([3.0]), EXC_NM, NA, N_OIL)
    share = np.asarray((ring_overlap_matrix(step_nm, r_nm.size, radius_nm) @ exc.T).T) / psf_plane_energy_nm2(EXC_NM, NA)
    poisson = lattice_sum(share, r_nm, radius_nm, pitch_nm, 1.02 * 2 * NA / EXC_NM)[0]
    i = np.arange(-6, 7)
    mx, my = (np.stack(np.meshgrid(i, i)).reshape(2, -1) * pitch_nm)
    for q_nm in (0.0, 1000.0, 3000.0):
        direct = np.mean([np.interp(np.hypot(q_nm - (c * mx - s * my), s * mx + c * my), r_nm, share[0], right=0.0).sum()
                          for c, s in zip(np.cos(np.linspace(0, np.pi / 2, 60)), np.sin(np.linspace(0, np.pi / 2, 60)))])
        assert np.interp(q_nm, r_nm, poisson) == pytest.approx(direct, rel=0.02)


def test_in_focus_the_disk_is_a_confocal_and_far_out_it_keeps_the_fill_factor(w1_au):
    """In focus the disk passes the pinhole's share like the point scan (within 1 %); far from focus the
    point scan's light keeps falling as 1 / z^2, the disk's levels off at F (crosstalk): within 3 %."""
    defocus = np.array([0.0, 1.0, 8.0, 16.0])
    _, disk, _ = _rows(defocus, w1_au, W1_PITCH)
    _, point, _ = _rows(defocus, w1_au, None)
    assert disk[0] == pytest.approx(point[0], rel=1e-3)
    assert disk[1] == pytest.approx(point[1], rel=0.05)
    np.testing.assert_allclose(disk[2:], fill_factor(W1_PITCH), rtol=0.03)
    assert point[3] < 0.1 * fill_factor(W1_PITCH)


def test_a_denser_disk_loses_its_sectioning(w1_au):
    """Technical check 4: the far plane light relative to focus grows with the fill factor (a CSU-X1-like
    pitch of 5 diameters keeps 4x more haze than the W1's 10), toward no sectioning as F -> 1."""
    ratios = [W1_PITCH, CSU_X1_DISK.pitch_ratio, 2.0, 1.2]
    far_over_focus = []
    for ratio in ratios:
        _, light, _ = _rows(np.array([0.0, 16.0]), w1_au, ratio)
        far_over_focus.append(light[1] / light[0])
    assert np.all(np.diff(far_over_focus) > 0)
    assert far_over_focus[1] == pytest.approx(far_over_focus[0] * (W1_PITCH / CSU_X1_DISK.pitch_ratio) ** 2, rel=0.1)
    assert far_over_focus[-1] > 0.5


@pytest.mark.parametrize("lens,magnification", [("63x / 1.40 Oil", 63.0), ("40x / 0.75 Dry", 40.0),
                                                ("10x / 0.30 Dry", 10.0)])
def test_the_far_haze_takes_over_from_the_exact_disk(lens, magnification):
    """Technical check 2 for the disk: at the geometric hand-over the far transfer (geometric spots, the same
    lattice sum) matches the exact disk PSF: light within 2 % (measured <= 0.4 %), every frequency within 0.001."""
    setup = ImagingSetup(OBJECTIVES[lens], DET_NM, sample_index=WATER.refractive_index)
    na, n = setup.usable_numerical_aperture, setup.sample_refractive_index
    au = pinhole_au_from_um(50.0, magnification, DET_NM, na)
    setup = ImagingSetup(OBJECTIVES[lens], DET_NM, sample_index=n, confocal=ConfocalOptics(EXC_NM, au, W1_PITCH))
    d_um = GEOMETRIC_WAVES / defocus_waves(setup, 1.0)
    f = np.linspace(0.0, 2 * na / (DET_NM / 1000.0), 40)
    exact = diffraction_confocal_transfers(f, np.array([d_um]), EXC_NM, DET_NM, na, n, au, W1_PITCH)[0]
    far = far_confocal_transfer(f, d_um, na, n, pinhole_radius_nm(au, DET_NM, na) / 1000.0, W1_PITCH)
    assert far[0] == pytest.approx(exact[0], rel=0.02)
    assert np.abs(far - exact).max() < 1e-3


def test_the_quick_preview_follows_the_exact_disk_out_of_focus(w1_au):
    """Gaussian preview (previews only): within 15 % of the exact plane light from 0.5 um out (in focus it is
    high, as the point scan's preview)."""
    defocus = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
    _, exact, _ = _rows(defocus, w1_au, W1_PITCH)
    preview, _ = gaussian_confocal(defocus, EXC_NM, DET_NM, NA, N_OIL, w1_au, W1_PITCH)
    np.testing.assert_allclose(preview, exact, rtol=0.15)


def test_the_disk_passes_its_fill_factor_of_the_scattered_glow():
    """User decision C2a: scattered emission and molecules lit by scattered excitation form the widefield
    glow; a point scan's pinhole rejects it, the disk's pinholes pass F of it."""
    base = ImagingSetup(OBJECTIVES["40x / 1.20 Water"], DET_NM)
    assert glow_fraction(base) == 1.0
    assert glow_fraction(ImagingSetup(OBJECTIVES["40x / 1.20 Water"], DET_NM, confocal=ConfocalOptics(EXC_NM))) == 0.0
    disk = ImagingSetup(OBJECTIVES["40x / 1.20 Water"], DET_NM, confocal=ConfocalOptics(EXC_NM, 2.0, W1_PITCH))
    assert glow_fraction(disk) == pytest.approx(fill_factor(W1_PITCH))


def test_a_disk_has_pinholes():
    with pytest.raises(ValueError):
        ConfocalOptics(EXC_NM, None, W1_PITCH)


# --- Audit of the model (C2a review): exactness, normalization, bounds, conventions, costs ----------------

def test_the_lattice_sum_is_exact_in_focus(w1_au):
    """In focus the neighbours 7.9 um away add ~1e-5 to g; the Poisson sum cancels ~100x down to g there,
    which the midpoint transform got 1.5 % wrong (S(0) 0.927 for g(0) 0.914). Now within 1e-3, and
    independent of how many shells beyond the excitation cutoff are kept (there g^ is 0)."""
    r_nm, exc, _ = _psfs([0.0])
    radius_nm = pinhole_radius_nm(w1_au, DET_NM, NA)
    share = np.asarray((ring_overlap_matrix(r_nm[1], r_nm.size, radius_nm) @ exc.T).T)
    share /= psf_plane_energy_nm2(EXC_NM, NA)
    for margin in (1.02, 1.5):
        s = lattice_sum(share, r_nm, radius_nm, 2 * radius_nm * W1_PITCH, margin * 2 * NA / EXC_NM)
        assert abs(s[0, 0] - share[0, 0]) < 1e-3


@pytest.mark.parametrize("pinhole_au", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("exc_nm,det_nm", [(488.0, 520.0), (561.0, 610.0)])
def test_without_crosstalk_the_disk_has_the_point_scans_plane_light(pinhole_au, exc_nm, det_nm):
    """Normalization: the M = 0 term (h_em / E_em times the excitation's share g inside the pinhole) has the
    point scan's plane light at every defocus, pinhole size and Stokes shift (P is symmetric): within 0.2 %,
    and <= 1."""
    defocus = np.array([0.0, 0.3, 1.0, 3.0])
    r_nm, exc, det = _psfs(defocus, exc_nm=exc_nm, det_nm=det_nm)
    radius_nm = pinhole_radius_nm(pinhole_au, det_nm, NA)
    share = np.asarray((ring_overlap_matrix(r_nm[1], r_nm.size, radius_nm) @ exc.T).T)
    share /= psf_plane_energy_nm2(exc_nm, NA)
    own_pinhole = (det / psf_plane_energy_nm2(det_nm, NA) * share) @ _area(r_nm)
    _, point, _ = _rows(defocus, pinhole_au, None, exc_nm, det_nm)
    np.testing.assert_allclose(own_pinhole, point, rtol=2e-3, atol=1e-5)
    assert np.all(own_pinhole <= 1.0)


def test_the_disk_spot_is_as_wide_as_widefield_at_its_pinhole_size(w1_au):
    """Same plane light, different shape: at 1.75 AU the disk's in-focus spot is the emission spot under the
    flat-topped share g (FWHM within 2 % of widefield), the point scan's is narrower (the excitation spot
    under the pinhole's share of the emission): 191 vs 178 nm."""
    r_nm, _, det = _psfs([0.0])
    _, _, disk = _rows([0.0], w1_au, W1_PITCH)
    _, _, point = _rows([0.0], w1_au, None)
    widefield = _fwhm_nm(r_nm, det[0])
    assert _fwhm_nm(r_nm, disk[0]) == pytest.approx(widefield, rel=0.02)
    assert _fwhm_nm(r_nm, point[0]) < 0.96 * widefield


def test_a_filled_pinhole_source_bounds_the_point_focus(w1_au):
    """Point 1 of the review: a laser filling each pinhole (excitation P_n (x) h_exc) instead of the point focus
    keeps the section's depth (within 5 %) and the haze F, but gives 15-30 % less in-focus light and a 2-10 %
    narrower spot: the point focus is the optimistic bound of the in-focus-to-haze contrast."""
    defocus = np.linspace(0.0, 2.0, 41)
    r_nm, exc, det = _psfs(defocus)
    radius_nm = pinhole_radius_nm(w1_au, DET_NM, NA)
    overlap = ring_overlap_matrix(r_nm[1], r_nm.size, radius_nm)
    lattice = LatticeSum(r_nm, radius_nm, 2 * radius_nm * W1_PITCH, 1.02 * 2 * NA / EXC_NM)
    exc = exc / psf_plane_energy_nm2(EXC_NM, NA)
    det = det / psf_plane_energy_nm2(DET_NM, NA)
    point_share = np.asarray((overlap @ exc.T).T)
    filled_share = np.asarray((overlap @ (point_share / (np.pi * radius_nm**2)).T).T)
    results = []
    for share in (point_share, filled_share):
        h = det * lattice(share)
        light = h @ _area(r_nm)
        excess = (light - light[-1]) / (light[0] - light[-1])
        results.append((light[0], np.interp(0.5, excess[::-1], defocus[::-1]), _fwhm_nm(r_nm, h[0])))
    (point_light, point_depth, point_fwhm), (filled_light, filled_depth, filled_fwhm) = results
    assert filled_depth == pytest.approx(point_depth, rel=0.05)
    assert 0.70 < filled_light / point_light < 0.85
    assert 0.90 < filled_fwhm / point_fwhm < 0.98


def test_glow_weights_at_their_limits():
    """Point 3: the disk's phenomenological glow F (1 - b_exc b_em): none without scattering, F of all the
    light when nothing stays ballistic, growing with depth in between; widefield keeps 1 - b_em, a point
    scan none."""
    from microscope_sim.depth import detected_ballistic_fraction
    disk = ImagingSetup(OBJECTIVES["40x / 1.20 Water"], DET_NM, confocal=ConfocalOptics(EXC_NM, 2.0, W1_PITCH))
    point = ImagingSetup(OBJECTIVES["40x / 1.20 Water"], DET_NM, confocal=ConfocalOptics(EXC_NM, 2.0))
    widefield = ImagingSetup(OBJECTIVES["40x / 1.20 Water"], DET_NM)
    np.testing.assert_allclose(glow_weights(disk, np.array([1.0, 0.0])), [0.0, fill_factor(W1_PITCH)])
    z_um = np.array([0.0, 5.0, 20.0, 80.0, 400.0])
    weights = glow_weights(disk, detected_ballistic_fraction(z_um, 30.0, DET_NM, EXC_NM))
    assert weights[0] == 0.0 and np.all(np.diff(weights) > 0) and weights[-1] <= fill_factor(W1_PITCH)
    assert weights[-1] == pytest.approx(fill_factor(W1_PITCH), rel=1e-3)
    assert np.all(glow_weights(point, detected_ballistic_fraction(z_um, 30.0, DET_NM, EXC_NM)) == 0.0)
    b_em = detected_ballistic_fraction(z_um, 30.0, DET_NM)
    np.testing.assert_allclose(glow_weights(widefield, b_em), 1.0 - b_em)


def test_disk_sizes_are_given_on_the_disk_and_their_ratio_holds_at_the_sample():
    """Point 4: NipkowDisk holds disk-plane sizes; pinhole and pitch scale together into the sample, so the
    pitch ratio (and F) is the same in both planes. The W1 pitch is a placeholder, unlike its pinholes."""
    pinhole_um, pitch_um = CSU_W1_DISK.at_sample_um(63.0)
    assert pitch_um / pinhole_um == pytest.approx(CSU_W1_DISK.pitch_ratio)
    assert (CSU_W1_DISK.pinhole_um, CSU_W1_DISK.pitch_um) == (50.0, 500.0) and not CSU_W1_DISK.pitch_verified
    assert CSU_X1_DISK.pitch_um == 253.0
    assert CSU_W1_DISK.fill_factor == pytest.approx(fill_factor(10.0))
    assert pinhole_au_from_um(CSU_W1_DISK.pinhole_um, 63.0, DET_NM, NA) == pytest.approx(
        pinhole_um * 1000.0 / (1.22 * DET_NM / NA))


def test_the_sliced_rows_are_the_rows(w1_au):
    """Point 5: building the disk rows in steps of 16 planes changes nothing, it only keeps each step short."""
    r_nm, exc, det = _psfs(np.linspace(0.0, 6.0, 40), r_max_nm=20000.0)
    steps = list(confocal_row_steps(exc, det, r_nm[1], EXC_NM, DET_NM, NA, w1_au, W1_PITCH))
    assert sum(step is None for step in steps) >= 3
    np.testing.assert_allclose(steps[-1], confocal_rows(exc, det, r_nm[1], EXC_NM, DET_NM, NA, w1_au, W1_PITCH),
                               rtol=1e-5, atol=1e-12)


@pytest.fixture(scope="module")
def water_40x_rows():
    """Point-scan inputs on the app's 40x / 1.20 W grid (the largest lattice: 2.4 AU, 1155 shells, radii to
    the field's corner ~70 um) for planes 0-8 um from focus."""
    setup = ImagingSetup(OBJECTIVES["40x / 1.20 Water"], DET_NM, sample_index=WATER.refractive_index,
                         camera_pixel_size_um=6.5)
    na, n = setup.usable_numerical_aperture, setup.sample_refractive_index
    step_nm = setup.internal_pixel_size_nm / (4 * PIXEL_QUADRATURE_NODES)
    extent_nm = max_grid_radius_nm(setup.internal_padded_size_px, setup.internal_pixel_size_nm, PIXEL_QUADRATURE_NODES)
    r_nm = np.arange(int(extent_nm / step_nm) + 2) * step_nm
    d = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0])
    au = pinhole_au_from_um(50.0, 40.0, DET_NM, na)
    return r_nm, radial_psf(r_nm, d, EXC_NM, na, n), radial_psf(r_nm, d, DET_NM, na, n), au, na


def test_the_lattice_sum_needs_only_the_spots_and_fits_the_build_margin(water_40x_rows):
    """Point 5: computed only where the spots hold their light (beyond, S = F), the disk PSF is within 1e-3 of
    the plane light and 1e-5 of the peak of the sum over the whole grid, and its two Bessel matrices stay
    below 32 MB (measured 16 MB; 67 MB over the whole grid)."""
    from microscope_sim.spinning_disk import disk_rows, support_radii
    r_nm, exc, det, au, na = water_40x_rows
    share = np.asarray((ring_overlap_matrix(r_nm[1], r_nm.size, pinhole_radius_nm(au, DET_NM, na)) @ exc.T).T)
    share /= psf_plane_energy_nm2(EXC_NM, na)
    energy = psf_plane_energy_nm2(DET_NM, na)
    cut = disk_lattice(r_nm, support_radii(r_nm, exc, det), au, W1_PITCH, EXC_NM, DET_NM, na)
    whole = disk_rows(share, det, disk_lattice(r_nm, r_nm.size, au, W1_PITCH, EXC_NM, DET_NM, na), energy)
    part = disk_rows(share, det, cut, energy)
    np.testing.assert_allclose(part @ _area(r_nm), whole @ _area(r_nm), rtol=1e-3)
    assert np.abs(part - whole).max() < 1e-5 * whole.max()
    assert (cut.forward.nbytes + cut.bessel.nbytes) / 1e6 < 32.0
