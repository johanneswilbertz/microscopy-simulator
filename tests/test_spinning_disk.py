"""C2a: the spinning-disk PSF (spinning_disk.py, the disk branches of confocal.py).

Technical checks 1 and 4 of CONFOCAL_PLAN for the disk: in focus it is a confocal, far from focus its
plane light levels off at the fill factor (pinhole crosstalk), and a denser lattice loses the sectioning.
"""

import numpy as np
import pytest

from microscope_sim.confocal import (
    ConfocalOptics, confocal_rows, diffraction_confocal_transfers, far_confocal_transfer, gaussian_confocal,
    pinhole_au_from_um, pinhole_radius_nm, ring_overlap_matrix,
)
from microscope_sim.imaging import ImagingSetup, glow_fraction
from microscope_sim.presets import OBJECTIVES, WATER
from microscope_sim.psf import psf_plane_energy_nm2, radial_psf
from microscope_sim.slab_imaging import GEOMETRIC_WAVES, defocus_waves
from microscope_sim.spinning_disk import fill_factor, lattice_shells, lattice_sum

EXC_NM, DET_NM, NA, N_OIL = 488.0, 520.0, 1.4, 1.518
W1_PITCH = 10.0  # CSU-W1 type: 50 um pinholes, 500 um apart
MAGNIFICATION = 63.0


def _rows(defocus_um, pinhole_au, ratio, step_nm=DET_NM / (16 * NA), r_max_nm=40000.0):
    """(radii, plane light per defocus) of the disk (`ratio`) or point scan (None) at 63x / 1.40."""
    r_nm = np.arange(0.0, r_max_nm, step_nm)
    exc = radial_psf(r_nm, np.asarray(defocus_um, dtype=float), EXC_NM, NA, N_OIL)
    det = radial_psf(r_nm, np.asarray(defocus_um, dtype=float), DET_NM, NA, N_OIL)
    h = confocal_rows(exc, det, step_nm, EXC_NM, DET_NM, NA, pinhole_au, ratio)
    area = np.where(r_nm == 0, np.pi * (step_nm / 2) ** 2, 2 * np.pi * r_nm * step_nm)
    return r_nm, h @ area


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
    _, disk = _rows(defocus, w1_au, W1_PITCH)
    _, point = _rows(defocus, w1_au, None)
    assert disk[0] == pytest.approx(point[0], rel=0.01)
    assert disk[1] == pytest.approx(point[1], rel=0.05)
    np.testing.assert_allclose(disk[2:], fill_factor(W1_PITCH), rtol=0.03)
    assert point[3] < 0.1 * fill_factor(W1_PITCH)


def test_a_denser_disk_loses_its_sectioning(w1_au):
    """Technical check 4: the far plane light relative to focus grows with the fill factor (a CSU-X1-like
    pitch of 5 diameters keeps 4x more haze than the W1's 10), toward no sectioning as F -> 1."""
    ratios = [W1_PITCH, 5.0, 2.0, 1.2]
    far_over_focus = []
    for ratio in ratios:
        _, light = _rows(np.array([0.0, 16.0]), w1_au, ratio)
        far_over_focus.append(light[1] / light[0])
    assert np.all(np.diff(far_over_focus) > 0)
    assert far_over_focus[1] == pytest.approx(4 * far_over_focus[0], rel=0.1)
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
    _, exact = _rows(defocus, w1_au, W1_PITCH)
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
