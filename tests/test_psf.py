"""Tests of the 3D widefield PSF against analytical results and invariants.

Groups:
  - Airy pattern: the in-focus plane matches the textbook result
  - Normalization: light is conserved exactly and consistently through focus
  - Symmetry: lateral (XY mirror / rotation) and axial (above vs. below focus)
  - Width scaling: with NA and wavelength, laterally and axially
  - Sampling: pupil integral convergence and pixel integration (no aliasing)
"""

import numpy as np
import pytest
from scipy.special import j0, j1

from microscope_sim import optics
from microscope_sim.presets import OBJECTIVES
from microscope_sim.psf import matrix_product, psf_3d, psf_plane_energy_nm2, radial_psf

GFP_EMISSION_NM = 520.0
OIL_63X = OBJECTIVES["63x / 1.40 Oil"]
DRY_40X = OBJECTIVES["40x / 0.75 Dry"]
DRY_10X = OBJECTIVES["10x / 0.30 Dry"]
PIXEL_63X_NM = 6500.0 / 63.0  # 6.5 µm camera pixel at 63x = 103.2 nm


def _airy(r_nm, wavelength_nm, numerical_aperture):
    """Analytical in-focus PSF [2 J1(v) / v]^2 with v = k NA r."""
    v = 2 * np.pi / wavelength_nm * numerical_aperture * np.asarray(r_nm, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(v == 0, 1.0, (2 * j1(v) / v) ** 2)


def _in_focus_profile(na, n, r_nm, wavelength_nm=GFP_EMISSION_NM):
    return radial_psf(r_nm, [0.0], wavelength_nm, na, n)[0]


def _half_width_at_half_max(x, profile):
    """Position where a profile peaking at x[0] first drops to 0.5 (interpolated)."""
    i = np.argmax(profile < 0.5)
    return np.interp(0.5, profile[i::-1], x[i::-1])


def _lateral_fwhm_nm(na, n, wavelength_nm):
    r_nm = np.linspace(0.0, 1.0 * wavelength_nm / na, 4001)
    return 2 * _half_width_at_half_max(r_nm, _in_focus_profile(na, n, r_nm, wavelength_nm))


def _axial_fwhm_nm(na, n, wavelength_nm):
    z_max_um = 2.0 * wavelength_nm * n / na**2 / 1000.0
    z_um = np.linspace(0.0, z_max_um, 4001)
    on_axis = radial_psf([0.0], z_um, wavelength_nm, na, n)[:, 0]
    return 2000 * _half_width_at_half_max(z_um, on_axis)


# --- Airy pattern ---------------------------------------------------------

@pytest.mark.parametrize("objective", OBJECTIVES.values(), ids=lambda o: o.name)
def test_in_focus_psf_matches_airy_pattern(objective):
    na = objective.numerical_aperture
    r_nm = np.linspace(0.0, 3000.0, 600)
    profile = _in_focus_profile(na, objective.immersion.refractive_index, r_nm)
    np.testing.assert_allclose(profile, _airy(r_nm, GFP_EMISSION_NM, na), atol=1e-4)


def test_psf_peak_is_one_at_origin():
    assert _in_focus_profile(1.4, 1.518, [0.0])[0] == pytest.approx(1.0, abs=1e-6)


def test_first_dark_ring_at_rayleigh_distance():
    r_nm = np.linspace(0.0, 400.0, 4001)
    first_min_nm = r_nm[np.argmin(_in_focus_profile(1.4, 1.518, r_nm))]
    expected_nm = optics.lateral_resolution_nm(GFP_EMISSION_NM, 1.4)
    assert first_min_nm == pytest.approx(expected_nm, rel=0.005)


# --- Normalization --------------------------------------------------------

@pytest.mark.parametrize("z_um", [0.0, 1.0, 3.0])
def test_plane_energy_formula_matches_numerical_integral(z_um):
    """Integrating h over the plane gives lambda^2 / (pi NA^2) at every z."""
    r_nm = np.arange(0.0, 100_000.0, 10.0)
    h = radial_psf(r_nm, [z_um], GFP_EMISSION_NM, 1.4, 1.518)[0]
    energy_nm2 = np.trapezoid(h * 2 * np.pi * r_nm, r_nm)
    assert energy_nm2 == pytest.approx(psf_plane_energy_nm2(GFP_EMISSION_NM, 1.4), rel=0.002)


def test_in_focus_plane_sum_matches_encircled_energy():
    """Light on a square grid lies between the Airy encircled energy
    EE(R) = 1 - J0(v)^2 - J1(v)^2 of the inscribed and circumscribed circles."""
    size_px = 64
    total = psf_3d(OIL_63X, GFP_EMISSION_NM, PIXEL_63X_NM, [0.0], size_px=size_px)[0].sum()

    def encircled(radius_nm):
        v = 2 * np.pi / GFP_EMISSION_NM * 1.4 * radius_nm
        return 1 - j0(v) ** 2 - j1(v) ** 2

    r_inscribed_nm = (size_px / 2 - 0.5) * PIXEL_63X_NM
    r_circumscribed_nm = np.sqrt(2) * (size_px / 2 + 0.5) * PIXEL_63X_NM
    assert encircled(r_inscribed_nm) - 1e-4 <= total <= encircled(r_circumscribed_nm) + 1e-4


def test_energy_identical_across_defocus_when_blur_fits():
    z_um = [0.0, -0.5, 0.5, -1.0, 1.0]
    sums = psf_3d(OIL_63X, GFP_EMISSION_NM, PIXEL_63X_NM, z_um, size_px=256).sum(axis=(1, 2))
    np.testing.assert_allclose(sums, sums[0], rtol=0.005)
    assert sums[0] == pytest.approx(1.0, abs=0.01)


def test_no_plane_holds_more_than_all_the_light():
    z_um = np.linspace(-3.0, 3.0, 13)
    psf = psf_3d(OIL_63X, GFP_EMISSION_NM, PIXEL_63X_NM, z_um, size_px=128)
    assert np.all(psf.sum(axis=(1, 2)) <= 1.0 + 1e-3)


def test_light_leaving_the_field_of_view_is_not_renormalized():
    """Far from focus the blur cone outgrows the grid and the plane gets dimmer."""
    psf = psf_3d(DRY_10X, GFP_EMISSION_NM, 650.0, [0.0, 40.0], size_px=32)
    in_focus_sum, defocused_sum = psf.sum(axis=(1, 2))
    assert defocused_sum < 0.9 * in_focus_sum


def test_defocus_lowers_peak():
    peaks = psf_3d(OIL_63X, GFP_EMISSION_NM, PIXEL_63X_NM, [0.0, 0.5, 1.0, 2.0], size_px=128)
    assert np.all(np.diff(peaks.max(axis=(1, 2))) < 0)


# --- Symmetry -------------------------------------------------------------

def test_psf_is_symmetric_above_and_below_focus():
    r_nm = np.linspace(0.0, 2000.0, 200)
    z_um = np.array([0.3, 0.8, 1.5])
    above = radial_psf(r_nm, z_um, GFP_EMISSION_NM, 1.4, 1.518)
    below = radial_psf(r_nm, -z_um, GFP_EMISSION_NM, 1.4, 1.518)
    np.testing.assert_allclose(above, below, atol=1e-10)


def test_on_axis_intensity_is_brightest_at_focus():
    z_um = np.linspace(-2.0, 2.0, 401)
    on_axis = radial_psf([0.0], z_um, GFP_EMISSION_NM, 1.4, 1.518)[:, 0]
    assert np.argmax(on_axis) == 200  # z = 0


@pytest.mark.parametrize("size_px", [31, 32])
def test_psf_3d_is_mirror_and_transpose_symmetric(size_px):
    psf = psf_3d(OIL_63X, GFP_EMISSION_NM, PIXEL_63X_NM, [0.0, 0.7], size_px=size_px)
    c = size_px // 2
    np.testing.assert_array_equal(psf, psf.transpose(0, 2, 1))
    for k in range(1, size_px - c):
        np.testing.assert_array_equal(psf[:, :, c + k], psf[:, :, c - k])


def test_psf_3d_peak_at_center_pixel():
    psf = psf_3d(OIL_63X, GFP_EMISSION_NM, PIXEL_63X_NM, [0.0], size_px=64)[0]
    assert np.unravel_index(np.argmax(psf), psf.shape) == (32, 32)


def test_psf_3d_shape_dtype_and_nonnegative():
    psf = psf_3d(OIL_63X, GFP_EMISSION_NM, PIXEL_63X_NM, [-1.0, 0.0, 1.0], size_px=64)
    assert psf.shape == (3, 64, 64)
    assert psf.dtype == np.float32
    assert np.all(psf >= 0)


# --- Width scaling --------------------------------------------------------

@pytest.mark.parametrize("na, n", [(0.30, 1.0), (0.75, 1.0), (1.40, 1.518), (1.45, 1.518)])
@pytest.mark.parametrize("wavelength_nm", [450.0, 520.0, 670.0])
def test_lateral_fwhm_scales_as_lambda_over_na(na, n, wavelength_nm):
    """Lateral FWHM = 0.5145 lambda / NA for every objective and wavelength."""
    fwhm_nm = _lateral_fwhm_nm(na, n, wavelength_nm)
    assert fwhm_nm * na / wavelength_nm == pytest.approx(0.5145, rel=0.002)


def test_axial_fwhm_scales_linearly_with_wavelength():
    blue_nm = _axial_fwhm_nm(1.4, 1.518, 450.0)
    red_nm = _axial_fwhm_nm(1.4, 1.518, 675.0)
    assert red_nm / blue_nm == pytest.approx(1.5, rel=1e-3)


def test_axial_fwhm_matches_paraxial_formula_at_low_na():
    """Paraxial theory: on-axis intensity is sinc^2, FWHM = 1.772 lambda n / NA^2."""
    fwhm_nm = _axial_fwhm_nm(0.10, 1.0, GFP_EMISSION_NM)
    assert fwhm_nm == pytest.approx(1.772 * GFP_EMISSION_NM / 0.10**2, rel=0.01)


def test_axial_fwhm_shrinks_as_na_increases():
    objectives = sorted(OBJECTIVES.values(), key=lambda o: o.numerical_aperture)
    widths = [
        _axial_fwhm_nm(o.numerical_aperture, o.immersion.refractive_index, GFP_EMISSION_NM)
        for o in objectives
    ]
    assert widths == sorted(widths, reverse=True)


def test_psf_is_longer_along_z_than_wide_in_xy():
    for o in OBJECTIVES.values():
        na, n = o.numerical_aperture, o.immersion.refractive_index
        assert _axial_fwhm_nm(na, n, GFP_EMISSION_NM) > 2 * _lateral_fwhm_nm(na, n, GFP_EMISSION_NM)


def test_low_na_first_axial_zero_near_paraxial_formula():
    z_um = np.linspace(0.0, 20.0, 2001)
    on_axis = radial_psf([0.0], z_um, GFP_EMISSION_NM, 0.30, 1.0)[:, 0]
    first_min_um = z_um[np.argmax(np.diff(on_axis) > 0)]
    expected_um = optics.axial_resolution_nm(GFP_EMISSION_NM, 0.30, 1.0) / 1000.0
    assert first_min_um == pytest.approx(expected_um, rel=0.05)


# --- Sampling and aliasing ------------------------------------------------

def test_pupil_integral_is_converged():
    """Quadrupling the pupil sampling density does not change the PSF."""
    r_nm = np.linspace(0.0, 30_000.0, 500)
    z_um = [0.0, 2.0, 5.0]
    standard = radial_psf(r_nm, z_um, GFP_EMISSION_NM, 1.4, 1.518)
    dense = radial_psf(r_nm, z_um, GFP_EMISSION_NM, 1.4, 1.518, samples_per_cycle=64)
    np.testing.assert_allclose(standard, dense, atol=1e-6)


def test_63x_pixels_are_coarser_than_strict_nyquist():
    """Documents a real limitation: 103 nm pixels exceed lambda / (4 NA) = 93 nm,
    so the in-focus PSF is slightly undersampled. Pixel integration handles it."""
    assert PIXEL_63X_NM > GFP_EMISSION_NM / (4 * 1.4)


def test_pixel_integrated_psf_matches_brute_force_airy():
    """Every pixel, corners included, equals the Airy pattern averaged over the
    pixel area (15 x 15 sub-samples), scaled by pixel area / plane energy.
    The simulator integrates with 2 x 2 Gauss-Legendre nodes per pixel
    (psf.PIXEL_QUADRATURE_NODES): within ~0.5 % of the peak for a sharp in-focus
    point at 63x (3 x 3 nodes: 0.12 %), far below camera noise."""
    size_px, sub = 16, 15
    psf = psf_3d(OIL_63X, GFP_EMISSION_NM, PIXEL_63X_NM, [0.0], size_px=size_px)[0]

    offsets = (np.arange(sub) - (sub - 1) / 2) / sub
    coords_nm = ((np.arange(size_px) - size_px // 2)[:, None] + offsets).ravel() * PIXEL_63X_NM
    airy = _airy(np.hypot(coords_nm[None, :], coords_nm[:, None]), GFP_EMISSION_NM, 1.4)
    pixel_means = airy.reshape(size_px, sub, size_px, sub).mean(axis=(1, 3))
    expected = pixel_means * PIXEL_63X_NM**2 / psf_plane_energy_nm2(GFP_EMISSION_NM, 1.4)

    np.testing.assert_allclose(psf, expected, atol=7e-3 * expected.max())


def test_the_blas_matrix_product_equals_numpy_for_any_memory_layout():
    """`matrix_product` (SciPy BLAS, ~13x faster than NumPy's @ in the browser) gives a @ b in C order,
    also for row slices, transposed views and float32 inputs."""
    rng = np.random.default_rng(0)
    a, b = rng.random((40, 300)), rng.random((300, 70))
    for x, y in [(a, b), (a[5:21], b), (np.asfortranarray(a), b.T.copy().T), (a.astype(np.float32), b)]:
        product = matrix_product(x, y)
        assert product.flags.c_contiguous
        np.testing.assert_allclose(product, np.asarray(x, dtype=float) @ y, rtol=1e-12, atol=1e-12)
