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
- **Aberrations** only from a wrong or missing immersion medium
  (aberrations.py), as an extra phase over the pupil; otherwise the
  specimen and immersion medium are index-matched.
- **Monochromatic.** The PSF is computed at a single emission wavelength.
- **Pixel integration.** Camera pixels collect all light falling on their
  area, modeled by `oversample x oversample` Gauss-Legendre quadrature per
  pixel. This matters at 63x, where 103 nm pixels are slightly coarser than
  the strict Nyquist limit lambda / (4 NA) ~ 93 nm.
"""

from collections.abc import Callable, Iterator

import numpy as np
from scipy import sparse
from scipy.special import j0

from microscope_sim.aberrations import effective_numerical_aperture, mismatch_pupil_phase
from microscope_sim.presets import IMAGE_SIZE_PX, ImmersionMedium, Objective

_RADIUS_CHUNK = 512  # radii per Bessel-matrix block: limits peak memory and the length of one step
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
    defocus_phase = np.exp(1j * k_per_nm * np.outer(n_cos_theta, z_nm))  # (n_rho, n_z)

    for start in range(0, r_nm.size, _RADIUS_CHUNK):
        r_block = r_nm[start:start + _RADIUS_CHUNK]
        bessel = j0(k_per_nm * numerical_aperture * np.outer(r_block, rho))
        if np.iscomplexobj(weights):
            block = np.abs((bessel * weights) @ defocus_phase) ** 2
        else:  # real pupil: two real matrix products are half the work of one complex product
            weighted = bessel * weights
            block = (weighted @ defocus_phase.real) ** 2 + (weighted @ defocus_phase.imag) ** 2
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
    oversample: int = 3,
    lens_medium: ImmersionMedium | None = None,
) -> Iterator[np.ndarray]:
    """Yield one quadrant per z_um (see `psf_quadrant_steps`)."""
    for step in psf_quadrant_steps(objective, wavelength_nm, pixel_size_nm, z_um, size_px, oversample, lens_medium):
        if step is not None:
            yield step[1]


def psf_quadrant_steps(
    objective: Objective,
    wavelength_nm: float,
    pixel_size_nm: float,
    z_um: np.ndarray,
    size_px: int = IMAGE_SIZE_PX,
    oversample: int = 3,
    lens_medium: ImmersionMedium | None = None,
) -> Iterator[tuple[int, np.ndarray] | None]:
    """Compute PSF quadrants in short steps: yields None after each piece of
    work and (plane index, quadrant) for each finished plane, in z order.
    A caller can stop between steps and resume later (a long computation then
    never blocks the app for more than a fraction of a second).

    Each quadrant holds the pixel-integrated PSF values at pixel offsets
    0 .. size_px // 2 from the center, shape (size_px // 2 + 1,) * 2.

    The PSF is mirror-symmetric in x and y, so this quadrant holds the whole
    plane (`iter_psf_planes` unfolds it). Planes come one at a time so callers
    can process many defocus values without holding the 3D stack in memory.
    The radial profiles for all planes are computed together, which shares
    the expensive Bessel-function evaluation between planes.

    `lens_medium` is the medium actually between lens and coverslip (None =
    the design medium). A mismatch lowers the usable NA and adds spherical
    aberration (aberrations.py).
    """
    z_um = np.atleast_1d(np.asarray(z_um, dtype=float))
    lens_medium = lens_medium or objective.immersion
    na = effective_numerical_aperture(objective, lens_medium)
    pupil_phase, aberration_cycles = mismatch_pupil_phase(objective, lens_medium, wavelength_nm)
    r_sub_nm, sub_weights = _quadrant_subpixel_samples(size_px, pixel_size_nm, oversample)

    # Linear interpolation slightly overshoots near the dark rings; this step
    # keeps the error in total light and peak below ~0.15 %.
    radial_step_nm = pixel_size_nm / (4 * oversample)
    r_fine_nm = np.arange(0.0, r_sub_nm.max() + 2 * radial_step_nm, radial_step_nm)
    if r_fine_nm[-1] < r_sub_nm.max():
        raise RuntimeError("Radial PSF grid does not reach the grid corners")
    n_computed = r_fine_nm.size
    if pupil_phase is None:  # aberrated PSFs spread further: always computed out to the corners
        n = objective.immersion.refractive_index
        blur_nm = np.abs(z_um).max() * 1000.0 * na / np.sqrt(n**2 - na**2)
        r_needed_nm = blur_nm + PSF_TAIL_RADII * wavelength_nm / na
        n_computed = min(n_computed, int(np.ceil(r_needed_nm / radial_step_nm)) + 2)
    profiles = np.zeros((z_um.size, r_fine_nm.size))
    for start, block in _radial_psf_blocks(
        r_fine_nm[:n_computed], z_um, wavelength_nm, na, objective.immersion.refractive_index,
        SAMPLES_PER_CYCLE if pupil_phase is None else SAMPLES_PER_CYCLE_ABERRATED, pupil_phase, aberration_cycles,
    ):
        profiles[:, start:start + block.shape[1]] = block
        yield None

    pixel_area_fraction = pixel_size_nm**2 / psf_plane_energy_nm2(wavelength_nm, na)
    integrate = _pixel_integration_matrix(r_sub_nm, sub_weights, radial_step_nm, r_fine_nm.size)
    yield None
    n_q = r_sub_nm.shape[0]
    for start in range(0, len(profiles), _PLANE_CHUNK):
        chunk = profiles[start:start + _PLANE_CHUNK]
        pixel_means = (integrate @ chunk.T).T * pixel_area_fraction  # (planes, n_q * n_q)
        for offset, quadrant in enumerate(pixel_means.astype(np.float32).reshape(-1, n_q, n_q)):
            yield start + offset, quadrant


def iter_psf_planes(
    objective: Objective,
    wavelength_nm: float,
    pixel_size_nm: float,
    z_um: np.ndarray,
    size_px: int = IMAGE_SIZE_PX,
    oversample: int = 3,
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
    oversample: int = 3,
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
