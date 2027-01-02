"""3D widefield point spread function (PSF) from scalar diffraction theory.

The PSF is the 3D image of a single point of light. In a widefield
microscope it has a bright, narrow core at focus (the Airy pattern) and
spreads into an hourglass-shaped cone of blur above and below focus. Every
fluorescent object in the specimen is imaged as a sum of shifted PSFs,
which is why thick widefield samples look hazy.

Model assumptions
-----------------
- **Scalar theory.** Light is treated as a scalar wave; polarization is
  ignored. Above NA ~ 1.0 a vectorial (Richards-Wolf) model predicts a
  slightly wider focal spot (roughly 5-10 % at NA 1.4 for unpolarized
  light) and a weaker axial side-lobe structure. The scalar model therefore
  slightly *overstates* the resolution of oil objectives. This is an
  accepted simplification for teaching; a vectorial model could replace
  `radial_psf` later without changing its interface.
- **Uniform pupil.** No apodization (e.g. the aplanatic sqrt(cos theta)
  factor) and a perfectly circular, evenly filled aperture.
- **Aberrations** from a wrong or missing immersion medium and from
  focusing into a sample of another refractive index (aberrations.py), as
  an extra phase over the pupil. The defocus phase uses the sample's index
  (`sample_index`; None = matched to the lens design).
- **Monochromatic.** The PSF is computed at a single emission wavelength.
  Without dispersion, a PSF scales exactly with wavelength, so one table of
  profiles in wavelength units serves every dye (`ScaledProfiles`).
- **Pixel integration.** Camera pixels collect all light falling on their
  area, modeled by `oversample x oversample` Gauss-Legendre quadrature per
  pixel. This matters at 63x, where 103 nm pixels are slightly coarser than
  the strict Nyquist limit lambda / (4 NA) ~ 93 nm.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import blas
from scipy.special import j0

from microscope_sim.aberrations import is_matched, pupil_phase, usable_numerical_aperture
from microscope_sim.presets import IMAGE_SIZE_PX, ImmersionMedium, Objective

_RADIUS_CHUNK = 512  # radii per Bessel-matrix block at most: limits peak memory and the length of one step
# ... and fewer when the block's work, radii x pupil samples x (planes + 16), would exceed this (~0.1 s native,
# ~0.3 s in the browser; a deep depth step's haze table: 512 x 6700 x 240 took 0.29 s native, 0.9 s browser)
_BLOCK_WORK = 150_000_000
_PLANE_CHUNK = 16  # PSF planes turned into pixel grids at once, limits peak memory
# Beyond the geometric defocus blur plus this many lambda/NA, the PSF is set to
# zero. The Airy tail out there holds < 0.3 % of the light (encircled energy
# outside v = k NA r is ~ 2 / (pi v)), invisible in the image, and skipping it
# makes low-magnification optics (very wide fields) several times faster.
PSF_TAIL_RADII = 40.0
# Pupil samples per oscillation of the diffraction integrand. 8 changes an
# unaberrated PSF by < 0.2 % of its peak compared with 16; a strongly
# aberrated pupil (wrong immersion medium) oscillates irregularly and needs 16.
SAMPLES_PER_CYCLE = 8
SAMPLES_PER_CYCLE_ABERRATED = 16
# Gauss-Legendre nodes per axis for integrating the PSF over a pixel. 2 x 2
# differs from 3 x 3 by <= 0.5 % of the peak (sharp in-focus point at 63x;
# invisible below camera noise) and halves the pixel-integration work.
PIXEL_QUADRATURE_NODES = 2
_REFERENCE_WAVELENGTH_NM = 1000.0  # wavelength at which shared profiles are computed


def _pupil_sample_count(
    max_r_nm: float,
    max_abs_z_um: float,
    wavelength_nm: float,
    numerical_aperture: float,
    refractive_index: float,
    samples_per_cycle: int,
    aberration_cycles: float = 0.0,
) -> int:
    """Number of pupil samples needed to resolve the integrand's oscillations.

    The Bessel term oscillates about NA * r / lambda times across the pupil,
    and the defocus phase about z * (n - sqrt(n^2 - NA^2)) / lambda times.
    Sampling each cycle `samples_per_cycle` times avoids aliasing in the
    numerical integral.
    """
    bessel_cycles = numerical_aperture * max_r_nm / wavelength_nm
    cos_min = np.sqrt(refractive_index**2 - numerical_aperture**2)
    defocus_cycles = max_abs_z_um * 1000.0 * (refractive_index - cos_min) / wavelength_nm
    return int(64 + samples_per_cycle * np.ceil(bessel_cycles + defocus_cycles + aberration_cycles))


def matrix_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a @ b for real 2D arrays, through SciPy's BLAS: in the browser NumPy's own product has no BLAS and
    is ~13x slower (16 x 3000 x 2000: 630 vs 40 ms); natively the same speed. The transposes are the
    Fortran views BLAS reads without a copy: (b^T a^T)^T = a b, returned in C order."""
    return blas.dgemm(1.0, np.asarray(b, dtype=float).T, np.asarray(a, dtype=float).T).T


def radial_psf(
    r_nm: np.ndarray,
    z_um: np.ndarray,
    wavelength_nm: float,
    numerical_aperture: float,
    refractive_index: float,
    samples_per_cycle: int = 16,
    pupil_phase_rad: Callable[[np.ndarray], np.ndarray] | None = None,
    aberration_cycles: float = 0.0,
) -> np.ndarray:
    """Widefield PSF intensity versus radius r and defocus z.

    Scalar Debye diffraction integral:

        h(r, z) = | 2 * integral_0^1  J0(k NA r rho)
                    * exp(i k z sqrt(n^2 - NA^2 rho^2) + i W(rho)) * rho  d rho |^2

    W(rho) is an optional aberration phase (`pupil_phase_rad`, radians;
    `aberration_cycles` = its peak-to-peak range in waves, for sampling).

    with k = 2 pi / lambda (vacuum wavelength) and rho the normalized pupil
    radius. Normalized so that h(0, 0) = 1. At z = 0 it reduces to the Airy
    pattern [2 J1(v) / v]^2 with v = k NA r.

    Returns an array of shape (len(z_um), len(r_nm)).
    """
    r_nm = np.atleast_1d(np.asarray(r_nm, dtype=float))
    intensity = np.empty((np.size(z_um), r_nm.size))
    for start, block in _radial_psf_blocks(
        r_nm, z_um, wavelength_nm, numerical_aperture, refractive_index, samples_per_cycle,
        pupil_phase_rad, aberration_cycles,
    ):
        intensity[:, start:start + block.shape[1]] = block
    return intensity


def _radial_psf_blocks(
    r_nm, z_um, wavelength_nm, numerical_aperture, refractive_index, samples_per_cycle,
    pupil_phase_rad=None, aberration_cycles=0.0,
) -> Iterator[tuple[int, np.ndarray]]:
    """`radial_psf` in blocks of radii: yields (first radius index, intensity (n_z, n_block)).

    Each block is a short piece of work, so long computations can pause in between.
    """
    r_nm = np.atleast_1d(np.asarray(r_nm, dtype=float))
    z_nm = np.atleast_1d(np.asarray(z_um, dtype=float)) * 1000.0
    k_per_nm = 2.0 * np.pi / wavelength_nm

    n_rho = _pupil_sample_count(
        r_nm.max(), np.abs(z_nm).max() / 1000.0, wavelength_nm,
        numerical_aperture, refractive_index, samples_per_cycle, aberration_cycles,
    )
    rho = (np.arange(n_rho) + 0.5) / n_rho  # midpoint rule on (0, 1)
    weights = 2.0 * rho / n_rho
    if pupil_phase_rad is not None:
        weights = weights * np.exp(1j * pupil_phase_rad(rho))
    n_cos_theta = np.sqrt(refractive_index**2 - (numerical_aperture * rho) ** 2)
    # Pupil weights (and any aberration phase) are folded into the defocus
    # factor, so the Bessel matrix stays real: two real matrix products (BLAS,
    # fast also in the browser) instead of one complex product, half the work.
    # C-ordered pupil and Bessel rows go to BLAS without a copy (`matrix_product`).
    pupil = weights[:, None] * np.exp(1j * k_per_nm * np.outer(n_cos_theta, z_nm))  # (n_rho, n_z)
    pupil_real, pupil_imag = np.ascontiguousarray(pupil.real), np.ascontiguousarray(pupil.imag)

    chunk = int(min(_RADIUS_CHUNK, max(16, _BLOCK_WORK // (n_rho * (z_nm.size + 16)))))
    for start in range(0, r_nm.size, chunk):
        r_block = r_nm[start:start + chunk]
        bessel = j0(k_per_nm * numerical_aperture * np.outer(r_block, rho))
        block = matrix_product(bessel, pupil_real) ** 2 + matrix_product(bessel, pupil_imag) ** 2
        yield start, block.T


def psf_plane_energy_nm2(wavelength_nm: float, numerical_aperture: float) -> float:
    """Total light in one PSF plane: E = integral of h(r, z) dA.

        E = lambda^2 / (pi NA^2)      (for h normalized to h(0, 0) = 1)

    Derived from the in-focus Airy pattern, using
    integral_0^inf [2 J1(v)/v]^2 v dv = 2. Defocus multiplies the pupil by a
    pure phase factor, so by Parseval's theorem E is identical for every z:
    defocus spreads light out but neither creates nor destroys it. The same
    holds for an aberration phase W(rho); pass the effective NA when part of
    the aperture is lost.
    """
    return wavelength_nm**2 / (np.pi * numerical_aperture**2)


def _quadrant_subpixel_samples(
    size_px: int, pixel_size_nm: float, oversample: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sub-pixel sample radii and quadrature weights for one grid quadrant.

    Pixel areas are integrated with Gauss-Legendre quadrature
    (`oversample` nodes per axis), which is far more accurate than evenly
    spaced sub-samples on the sharply peaked Airy core. The PSF is
    mirror-symmetric in x and y, so only pixel offsets 0 .. size_px // 2
    from the center are computed.

    Returns radii of shape (n_q, oversample, n_q, oversample), with
    n_q = size_px // 2 + 1, and 1D weights of length `oversample` summing to 1.
    """
    nodes, weights = np.polynomial.legendre.leggauss(oversample)
    sub_offsets, sub_weights = nodes / 2.0, weights / 2.0  # map [-1, 1] -> [-1/2, 1/2]
    n_q = size_px // 2 + 1
    coords_nm = ((np.arange(n_q)[:, None] + sub_offsets[None, :]) * pixel_size_nm).ravel()
    r_nm = np.hypot(coords_nm[None, :], coords_nm[:, None])
    return r_nm.reshape(n_q, oversample, n_q, oversample), sub_weights


def _pixel_integration_matrix(
    r_sub_nm: np.ndarray, sub_weights: np.ndarray, radial_step_nm: float, n_radii: int
) -> sparse.csr_matrix:
    """Sparse matrix M with pixel_means = M @ profile for any radial profile.

    Each quadrant pixel (row) averages its sub-pixel samples with the
    quadrature weights, and each sample interpolates the profile linearly
    between its two neighbouring radii on the uniform grid. This is exactly
    np.interp followed by the quadrature sum, but the geometry is worked out
    once and shared by every defocus plane (a large speed-up).
    """
    n_q, oversample = r_sub_nm.shape[0], r_sub_nm.shape[1]
    position = (r_sub_nm / radial_step_nm).transpose(0, 2, 1, 3).reshape(n_q * n_q, oversample**2)
    lower = np.minimum(position.astype(np.int64), n_radii - 2)
    fraction = position - lower
    weight = np.outer(sub_weights, sub_weights).ravel()[None, :]
    rows = np.repeat(np.arange(n_q * n_q), oversample**2)
    matrix = sparse.coo_matrix(
        (np.concatenate([(weight * (1 - fraction)).ravel(), (weight * fraction).ravel()]),
         (np.concatenate([rows, rows]), np.concatenate([lower.ravel(), lower.ravel() + 1]))),
        shape=(n_q * n_q, n_radii),
    )
    return matrix.tocsr()


def iter_psf_quadrants(
    objective: Objective,
    wavelength_nm: float,
    pixel_size_nm: float,
    z_um: np.ndarray,
    size_px: int = IMAGE_SIZE_PX,
    oversample: int = PIXEL_QUADRATURE_NODES,
    lens_medium: ImmersionMedium | None = None,
) -> Iterator[np.ndarray]:
    """Yield one quadrant per z_um (see `psf_quadrant_steps`)."""
    for step in psf_quadrant_steps(objective, wavelength_nm, pixel_size_nm, z_um, size_px, oversample, lens_medium):
        if step is not None:
            yield step[1]


@dataclass(frozen=True)
class ProfileRequest:
    """One dye's needs from a shared profile computation (`scaled_profile_steps`)."""

    wavelength_nm: float
    pixel_size_nm: float  # pixel of the grid the PSF is integrated on
    size_px: int
    z_um: tuple[float, ...]


@dataclass(frozen=True)
class ScaledProfiles:
    """Radial PSF profiles of one objective and lens medium in units of the wavelength.

    In the scalar model every length enters the diffraction integral only as
    length / wavelength (k r NA, k z n cos theta and the aberration phase
    k * path difference; refractive-index dispersion is neglected), so

        h(r, z; lambda) = H(r / lambda, z / lambda)

    One table H therefore serves every dye: the expensive integral is computed
    once per objective and medium instead of once per emission color.

    The depth aberration scales this way (its length is the travel, counted in
    wavelengths). The aberration of a wrong immersion medium does not: its
    path difference comes from a fixed physical gap (the working distance), so
    its phase in waves grows as 1 / lambda. With a mismatched medium a table
    therefore holds one wavelength only (`scaled_profile_steps`; DESIGN §3.2 A1).
    """

    radial_step: float  # radius step in wavelengths
    z_per_wavelength: np.ndarray  # sorted defocus values, in wavelengths
    values: np.ndarray  # H, shape (len(z_per_wavelength), n_radii), H(0, 0) = 1

    def rows(self, z_um: np.ndarray, wavelength_nm: float) -> np.ndarray:
        """Table rows holding the defocus values z_um of a dye with this wavelength."""
        w = np.atleast_1d(np.asarray(z_um, dtype=float)) * 1000.0 / wavelength_nm
        rows = np.clip(np.searchsorted(self.z_per_wavelength, w - 1e-9), 0, len(self.z_per_wavelength) - 1)
        if not np.allclose(self.z_per_wavelength[rows], w, rtol=0, atol=1e-8):
            raise ValueError("defocus value not in the profile table")
        return rows


def max_grid_radius_nm(size_px: int, pixel_size_nm: float, oversample: int) -> float:
    """Largest sub-pixel sample radius of a quadrant (`_quadrant_subpixel_samples`)."""
    top_offset = np.polynomial.legendre.leggauss(oversample)[0].max() / 2.0
    return float(np.sqrt(2.0) * (size_px // 2 + top_offset) * pixel_size_nm)


def table_wavelength_nm(objective: Objective, lens_medium: ImmersionMedium | None,
                        wavelength_nm: float) -> float | None:
    """The wavelength a profile table of this lens and medium is tied to: None when one table serves
    every wavelength (right medium), else `wavelength_nm` (gap aberration, see `ScaledProfiles`)."""
    return None if is_matched(objective, lens_medium or objective.immersion) else float(wavelength_nm)


def _table_phase(objective, lens_medium, requests, sample_index, depth_travel_waves):
    """Pupil phase of a shared table (`pupil_phase` at the wavelength the table is tied to, its travel
    in those wavelengths); ValueError if the requests need tables of different wavelengths."""
    phase_nm = table_wavelength_nm(objective, lens_medium, requests[0].wavelength_nm) or _REFERENCE_WAVELENGTH_NM
    if any(table_wavelength_nm(objective, lens_medium, r.wavelength_nm) not in (None, phase_nm) for r in requests):
        raise ValueError("with a wrong immersion medium a profile table holds one wavelength only")
    return pupil_phase(objective, lens_medium, phase_nm, sample_index, depth_travel_waves * phase_nm / 1000.0)


def scaled_profile_steps(
    objective: Objective,
    lens_medium: ImmersionMedium | None,
    requests: list[ProfileRequest],
    oversample: int = PIXEL_QUADRATURE_NODES,
    sample_index: float | None = None,
    depth_travel_waves: float = 0.0,
) -> Iterator[ScaledProfiles | None]:
    """Compute the shared profile table for several dyes in short steps.

    Yields None after each block of radii, then the finished `ScaledProfiles`.
    The radius step is fine enough and the table large enough for every
    request; unaberrated profiles stop at the geometric blur plus
    PSF_TAIL_RADII lambda / NA (zero beyond, see PSF_TAIL_RADII).
    `depth_travel_waves`: objective travel into the sample in wavelengths
    (aberrations.depth_pupil_phase); in these units it is the same table for every dye.
    With a wrong immersion medium the gap aberration is computed at the requests' wavelength,
    so they must all have the same one (ValueError otherwise; see `ScaledProfiles`).
    """
    lens_medium = lens_medium or objective.immersion
    n = objective.immersion.refractive_index if sample_index is None else sample_index
    na = usable_numerical_aperture(objective, lens_medium, sample_index)
    phase, aberration_cycles = _table_phase(objective, lens_medium, requests, sample_index, depth_travel_waves)
    # Linear interpolation slightly overshoots near the dark rings; a step of
    # pixel / (4 oversample) keeps the error in total light and peak small.
    step = min(r.pixel_size_nm / (4 * oversample) / r.wavelength_nm for r in requests)
    extent = max(max_grid_radius_nm(r.size_px, r.pixel_size_nm, oversample) / r.wavelength_nm for r in requests)
    n_radii = int(np.ceil(extent / step)) + 2
    n_computed = n_radii
    if phase is None:  # aberrated PSFs spread further: always computed out to the corners
        tan_theta = na / np.sqrt(n**2 - na**2)
        needed = max(
            np.abs(r.z_um).max() * 1000.0 * tan_theta / r.wavelength_nm + PSF_TAIL_RADII / na for r in requests
        )
        n_computed = min(n_radii, int(np.ceil(needed / step)) + 2)
    w = np.unique(np.round(np.concatenate([np.asarray(r.z_um) * 1000.0 / r.wavelength_nm for r in requests]), 9))
    values = np.zeros((w.size, n_radii))
    # At a wavelength of 1000 nm, a length of x wavelengths is x * 1000 nm = x um.
    for start, block in _radial_psf_blocks(
        np.arange(n_computed) * step * _REFERENCE_WAVELENGTH_NM, w, _REFERENCE_WAVELENGTH_NM, na, n,
        SAMPLES_PER_CYCLE if phase is None else SAMPLES_PER_CYCLE_ABERRATED, phase, aberration_cycles,
    ):
        values[:, start:start + block.shape[1]] = block
        yield None
    yield ScaledProfiles(step, w, values)


class PixelIntegrator:
    """Turns a shared profile table into pixel-integrated PSF quadrants of one dye.

    Each quadrant holds the PSF values at pixel offsets 0 .. size_px // 2
    from the center, shape (size_px // 2 + 1,) * 2; the PSF is mirror-symmetric
    in x and y, so this quadrant holds the whole plane. Each pixel value is the
    fraction of the source's light landing on it (see `psf_3d`).
    """

    def __init__(self, profiles: ScaledProfiles, objective: Objective, lens_medium: ImmersionMedium | None,
                 wavelength_nm: float, pixel_size_nm: float, size_px: int,
                 oversample: int = PIXEL_QUADRATURE_NODES, sample_index: float | None = None) -> None:
        na = usable_numerical_aperture(objective, lens_medium or objective.immersion, sample_index)
        r_sub_nm, sub_weights = _quadrant_subpixel_samples(size_px, pixel_size_nm, oversample)
        self._profiles, self._wavelength_nm, self._n_q = profiles, wavelength_nm, r_sub_nm.shape[0]
        self._pixel_area_fraction = pixel_size_nm**2 / psf_plane_energy_nm2(wavelength_nm, na)
        self._matrix = _pixel_integration_matrix(
            r_sub_nm, sub_weights, profiles.radial_step * wavelength_nm, profiles.values.shape[1],
        )

    def quadrants(self, z_um: np.ndarray) -> np.ndarray:
        """Pixel-integrated quadrants for these defocus values, shape (len(z_um), n_q, n_q), float32."""
        chunk = self._profiles.values[self._profiles.rows(z_um, self._wavelength_nm)]
        pixel_means = (self._matrix @ chunk.T).T * self._pixel_area_fraction
        return pixel_means.astype(np.float32).reshape(-1, self._n_q, self._n_q)


def psf_quadrant_steps(
    objective: Objective,
    wavelength_nm: float,
    pixel_size_nm: float,
    z_um: np.ndarray,
    size_px: int = IMAGE_SIZE_PX,
    oversample: int = PIXEL_QUADRATURE_NODES,
    lens_medium: ImmersionMedium | None = None,
) -> Iterator[tuple[int, np.ndarray] | None]:
    """Compute PSF quadrants of one dye in short steps: yields None after each
    piece of work and (plane index, quadrant) for each finished plane, in z order.
    A caller can stop between steps and resume later.

    `lens_medium` is the medium actually between lens and coverslip (None =
    the design medium). A mismatch lowers the usable NA and adds spherical
    aberration (aberrations.py).
    """
    z_um = np.atleast_1d(np.asarray(z_um, dtype=float))
    request = ProfileRequest(wavelength_nm, pixel_size_nm, size_px, tuple(z_um))
    for profiles in scaled_profile_steps(objective, lens_medium, [request], oversample):
        if profiles is None:
            yield None
    integrator = PixelIntegrator(profiles, objective, lens_medium, wavelength_nm, pixel_size_nm, size_px, oversample)
    yield None
    for start in range(0, z_um.size, _PLANE_CHUNK):
        for offset, quadrant in enumerate(integrator.quadrants(z_um[start:start + _PLANE_CHUNK])):
            yield start + offset, quadrant


def iter_psf_planes(
    objective: Objective,
    wavelength_nm: float,
    pixel_size_nm: float,
    z_um: np.ndarray,
    size_px: int = IMAGE_SIZE_PX,
    oversample: int = PIXEL_QUADRATURE_NODES,
    lens_medium: ImmersionMedium | None = None,
) -> Iterator[np.ndarray]:
    """Yield pixel-integrated PSF planes (size_px x size_px, centered), one per z_um."""
    abs_offsets = np.abs(np.arange(size_px) - size_px // 2)
    for quadrant in iter_psf_quadrants(
        objective, wavelength_nm, pixel_size_nm, z_um, size_px, oversample, lens_medium,
    ):
        yield quadrant[np.ix_(abs_offsets, abs_offsets)]


def psf_3d(
    objective: Objective,
    wavelength_nm: float,
    pixel_size_nm: float,
    z_um: np.ndarray,
    size_px: int = IMAGE_SIZE_PX,
    oversample: int = PIXEL_QUADRATURE_NODES,
    lens_medium: ImmersionMedium | None = None,
) -> np.ndarray:
    """Pixel-integrated widefield PSF on a grid of shape (n_z, size_px, size_px).

    The point source sits at pixel (size_px // 2, size_px // 2). Each pixel
    holds the fraction of the source's total light that lands on it:

        P(pixel) = (integral of h over the pixel area) / E

    with E from `psf_plane_energy_nm2`. The same constant E is used for
    every plane, so brightness is physically consistent through focus: each
    plane sums to ~1 while its blur fits inside the grid, and to less than 1
    when light spreads beyond the field of view. Planes are never
    renormalized individually.
    """
    planes = iter_psf_planes(objective, wavelength_nm, pixel_size_nm, z_um, size_px, oversample, lens_medium)
    return np.stack(list(planes))
