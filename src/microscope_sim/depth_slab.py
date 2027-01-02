"""Depth steps of a thick specimen (DESIGN §2.2 B22d): a near window that follows the aberrated focus.

Physical model
--------------
Focusing deep into a sample whose index differs from the medium under the lens (63x oil into
water, a dry 40x into tissue) adds spherical aberration (aberrations.depth_pupil_phase). The PSF
then loses its symmetry about the focal plane: its sharpest part moves away from it (63x / 1.40
oil into water: +1.75, +6.5, +11.5 um after 20, 60, 100 um of travel), and it keeps fine detail
over a long axial stretch (the axial smear), mostly on one side. Depth step 0 is unaberrated, so
its symmetric near slab (slab_imaging.plan_slab) is too short for deeper steps: an aberrated
plane handed to the coarse haze could still have up to 18 % contrast beyond the haze grid's
resolution (DESIGN §2.2 B22d).

So every depth step >= 1 has its own signed near window [lo, hi] (plane minus focus, um):
- the defocus range in which the step's own OTF keeps >= OUT_OF_BAND_CONTRAST beyond the coarse
  grid's Nyquist frequency (the slab plan's criterion), and at least [-W, W]; its edges are the
  first plane offsets below the criterion beyond the outermost ones above it (as W is found).
  Every plane offset of a candidate range is computed in one pass: the caustic (where the rays
  of the aberrated pupil cross the axis, paraxial to marginal focus; it matched the measured
  windows) widened by WINDOW_MARGIN_HALF_WIDTHS W and the ramp on each side, grown by
  WINDOW_GROWTH of its length on a side where the detail still reaches its end.
- near weight 1 inside, a cosine ramp of the plan's ramp width outside (slab_imaging.near_weight).
An image blends the depth steps of its focus (depth.blend), each with its own near and haze
weights, so every plane is still counted exactly once.

Near OTFs are kept radially (1D, frequency nodes a third of a grid bin apart): a window may hold
hundreds of planes. The exact radial Debye PSF with the step's pupil phase (depth and immersion
aberration, psf.radial_psf), or a confocal's point-scan or spinning-disk PSF (confocal.confocal_row_steps), is
Hankel-transformed. On use it is spread over the 2D band with the pixel's sinc and the grid's
aliased copies (`BandExpander`: Poisson summation, what the exact pixel-integrated 2D OTFs of
imaging.OtfBuilder hold). Measured against those (63x / 1.40 oil, 488 / 520 nm): <= 0.005
widefield and <= 0.0063 confocal in focus, <= 0.002 a micrometre from it. The radial PSF is
followed out to where its rays land (geometric blur plus the aberration's transverse ray error),
so it keeps light that the exact 2D OTFs lose beyond the grid's corners (they wrap around the
padded field instead, as the haze does): a widefield plane passes exactly 1.

Haze OTFs per step (signed, both sides of the window, nodes HAZE_NODE_SPACING apart): the same
radial OTFs (exact core plus geometric halo, below), so near and haze agree where they meet (the
unaberrated haze of step 0 was up to 0.25 off the exact OTF on the coarse band, and a confocal's
plane light 10x too low beside the shifted focus).

Exact core, geometric halo: the exact PSF is computed out to the corner of the padded grid (where
the exact 2D OTFs stop too; `core_radius_um`). Beyond it lies the faint halo of the aberration's
steepest rays (63x oil after 60 um: out to ~100 um even in focus): there the PSF is smooth and
follows the ray density I (a ray through pupil radius rho lands at r = |dz tan(theta) - e(rho)|,
e = lambda / (2 pi NA) dW/drho its transverse ray error); for a confocal pi a^2 I_exc I_em. Measured
against the whole PSF computed exactly (63x oil, 20-100 um of travel): <= 0.003, one far plane
0.008 at low frequencies; 4-15x faster.

Memory
------
Plane spectra are drawn band-limited (slab_imaging.SlabImager): a plane at offset m from focus
only up to the frequency beyond which its OTF is below BAND_CONTRAST. The optics hold the whole
window (radial tables: a few MB). Each imager uses as much of it as its share of memory allows
(`trim_window`, SlabImager.set_detail_limit: the microscope splits DEPTH_DETAIL_TOTAL_MB between
the dyes on screen, DEPTH_DETAIL_MIN_PER_DYE_MB to DEPTH_DETAIL_BUDGET_MB each): a window that needs more is shortened from its weaker end, its cut planes
join the haze with their exact aberrated OTF (no fine detail beyond the coarse grid), and
`StepWindow.detail_lost` records the largest contrast beyond the coarse Nyquist frequency given
up. That is an explicit notice (SlabImager.depth_detail_lost, shown by the app), never a silent
loss, and the field of view is never reduced.
"""

import math
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterator

import numpy as np
from scipy.special import j0, j1

from .aberrations import pupil_phase
from .confocal import confocal_row_steps, pinhole_radius_nm
from .imaging import ImagingSetup
from .psf import (
    PIXEL_QUADRATURE_NODES, PSF_TAIL_RADII, SAMPLES_PER_CYCLE, _radial_psf_blocks, matrix_product,
    max_grid_radius_nm, psf_plane_energy_nm2,
)
from .slab_imaging import (
    BAND_CONTRAST, DEPTH_DETAIL_BUDGET_MB, HAZE_FREQUENCY_NODES, HAZE_NODE_SPACING, MAX_HALF_WIDTH_UM,
    OUT_OF_BAND_CONTRAST, SlabPlan, _haze_grid, band_row_index, band_rows, near_weight,
)

WINDOW_MARGIN_HALF_WIDTHS = 2.0  # the candidate range reaches this many W beyond the caustic
WINDOW_GROWTH = 0.5  # a candidate range whose end still has fine detail grows by this share of its length
HALO_BIN_UM = 0.05  # rings of the geometric halo beyond the exact core: this wide near it, at least
HALO_BIN_GROWTH = 0.002  # ... and this share of their radius farther out (the halo is smooth there)
HALO_MAX_F_PER_UM = 2.0  # the halo's transfer is evaluated up to here (beyond: < 0.001 of the light)
HALO_MAX_BINS = 8192  # rings of the halo at most (wider rings for halos wider than ~centimetres)
HALO_BLOCK_VALUES = 2_000_000  # rings x planes, and rings x frequencies, of the halo at a time (16 MB)
RADIAL_PIECE_PLANES = 16  # profiles Hankel-transformed in one piece of work (~0.25 s at 63x)
HANKEL_MATRIX_MAX_MB = 64.0  # one Bessel matrix serves all profiles up to this size (63x: ~10 MB)
FREQUENCY_NODES_PER_BIN = 3  # radial OTF nodes per fine grid frequency bin
RAY_SAMPLES = 2048  # pupil radii of the geometric haze


def _travel_phase(setup: ImagingSetup, wavelength_nm: float):
    """(pupil phase function or None, its peak-to-peak cycles) of this depth step at a wavelength."""
    return pupil_phase(setup.objective, setup.lens_medium or setup.objective.immersion, wavelength_nm,
                       setup.sample_index, setup.depth_travel_um)


def _ray_error_um(setup: ImagingSetup, wavelength_nm: float) -> tuple[np.ndarray, np.ndarray]:
    """(rho, transverse ray error e(rho) = lambda / (2 pi NA) dW/drho in um) on pupil midpoints."""
    rho = (np.arange(RAY_SAMPLES) + 0.5) / RAY_SAMPLES
    phase, _ = _travel_phase(setup, wavelength_nm)
    if phase is None:
        return rho, np.zeros_like(rho)
    slope = np.gradient(phase(rho), rho)
    return rho, slope * (wavelength_nm / 1000.0) / (2.0 * np.pi * setup.usable_numerical_aperture)


def _ring_areas_um2(r_um: np.ndarray) -> np.ndarray:
    """Area of each sample's ring on r_j = j * step: 2 pi r_j step (the center sample: its disk of radius
    step / 2)."""
    step_um = r_um[1] - r_um[0]
    return np.where(r_um == 0.0, np.pi * (step_um / 2.0) ** 2, 2.0 * np.pi * r_um * step_um)


def _hankel_rows(f_per_um: np.ndarray, r_um: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """2D Fourier transforms (n_rows, n_f) of radial profiles on r_j = j * step: each sample weighted by
    its ring's area (`_ring_areas_um2`)."""
    weighted = (rows * _ring_areas_um2(r_um)).T
    block = max(16, int(2e6 // r_um.size))  # frequencies per Bessel matrix: <= 16 MB of temporary memory
    return np.concatenate([matrix_product(j0(2.0 * np.pi * np.multiply.outer(f_per_um[i:i + block], r_um)),
                                          weighted).T
                           for i in range(0, f_per_um.size, block)], axis=1)


def _hankel_matrix_steps(f_per_um: np.ndarray, r_um: np.ndarray) -> Iterator[np.ndarray | None]:
    """The matrix (n_r, n_f) of `_hankel_rows`, ring area x J0(2 pi f r), so that rows @ matrix are the
    transforms: built once for all profiles (the Bessel values cost ~20x the product), in pieces of
    <= 16 MB (yields None after each, then the matrix)."""
    area = _ring_areas_um2(r_um)[:, None]
    matrix = np.empty((r_um.size, f_per_um.size))
    block = max(16, int(2e6 // r_um.size))
    for i in range(0, f_per_um.size, block):
        matrix[:, i:i + block] = j0(2.0 * np.pi * np.multiply.outer(r_um, f_per_um[i:i + block])) * area
        yield None
    yield matrix


def _transfer_pieces(h: np.ndarray, halo: np.ndarray, f_per_um: np.ndarray, r_um: np.ndarray,
                     confocal: bool) -> Iterator[np.ndarray | None]:
    """Radial OTFs (n_defocus, n_f) of the core profiles h plus the halo, normalized by the plane's light,
    in pieces of RADIAL_PIECE_PLANES (yields None after each, then the result). One Bessel matrix serves
    every piece unless it would exceed HANKEL_MATRIX_MAX_MB (then each piece builds its own)."""
    matrix = None
    if r_um.size * f_per_um.size * 8 <= HANKEL_MATRIX_MAX_MB * 1e6:
        for matrix in _hankel_matrix_steps(f_per_um, r_um):
            if matrix is None:
                yield None
    area = _ring_areas_um2(r_um)
    transfers = np.empty((h.shape[0], f_per_um.size))
    for start in range(0, h.shape[0], RADIAL_PIECE_PLANES):
        part = slice(start, start + RADIAL_PIECE_PLANES)
        light = h[part] @ area + halo[part, 0]
        transform = matrix_product(h[part], matrix) if matrix is not None else _hankel_rows(f_per_um, r_um, h[part])
        transfers[part] = transform + halo[part, 1:]
        # widefield: exactly 1 in all; a confocal's light g <= 1 (an open pinhole may overshoot by ~0.1 %)
        transfers[part] /= (np.maximum(light, 1.0) if confocal else light)[:, None]
        yield None
    yield transfers


def _radial_step_nm(setup: ImagingSetup) -> float:
    """Radius step of the radial PSFs: lambda / (8 NA) in widefield (OTFs within 0.001 of a 4x finer
    sampling, 63x oil after 20 um), lambda / (16 NA) for a confocal (its light within 0.1 %, 0.4 % at 8)."""
    divisor = 8.0 if setup.confocal is None else 16.0
    return setup.emission_wavelength_nm / (divisor * setup.usable_numerical_aperture)


def _landing_radius_um(setup: ImagingSetup, defocus_um: np.ndarray) -> float:
    """Largest radius any ray reaches in these planes, |dz tan(theta) - e(rho)| (both wavelengths)."""
    na, n = setup.usable_numerical_aperture, setup.sample_refractive_index
    lams = [setup.emission_wavelength_nm] + ([] if setup.confocal is None else [setup.confocal.excitation_wavelength_nm])
    radius_um = 0.0
    for lam in lams:
        rho, error_um = _ray_error_um(setup, lam)
        tan_theta = na * rho / np.sqrt(n**2 - (na * rho) ** 2)
        radius_um = max(radius_um, float(np.abs(np.multiply.outer(defocus_um, tan_theta) - error_um).max()))
    return radius_um


def core_radius_um(setup: ImagingSetup) -> float:
    """Radius out to which the radial PSF is computed exactly: the corner of the padded grid (the exact 2D
    OTFs stop there too). Beyond it lies only the faint halo of the aberration's steepest rays."""
    return max_grid_radius_nm(setup.internal_padded_size_px, setup.internal_pixel_size_nm,
                              PIXEL_QUADRATURE_NODES) / 1000.0


def _ray_density(setup: ImagingSetup, wavelength_nm: float, defocus_um: np.ndarray,
                 edges_um: np.ndarray) -> np.ndarray:
    """Geometric light per area (1 / um^2, all light = 1) in the rings between `edges_um`, (n_defocus,
    n_rings): rays through pupil radius rho (uniform pupil, weight 2 rho d rho) landing at
    |dz tan(theta) - e(rho)|; rays inside the first edge or beyond the last are not counted."""
    na, n = setup.usable_numerical_aperture, setup.sample_refractive_index
    rho, error_um = _ray_error_um(setup, wavelength_nm)
    r_um = np.abs(np.multiply.outer(defocus_um, na * rho / np.sqrt(n**2 - (na * rho) ** 2)) - error_um)
    ring = np.searchsorted(edges_um, r_um, side="right") - 1
    counted = (ring >= 0) & (ring < edges_um.size - 1)
    light = np.zeros((defocus_um.size, edges_um.size - 1))
    rows = np.broadcast_to(np.arange(defocus_um.size)[:, None], r_um.shape)
    np.add.at(light, (rows[counted], ring[counted]), np.broadcast_to(2.0 * rho / rho.size, r_um.shape)[counted])
    return light / (np.pi * np.diff(edges_um**2))


def _halo_edges_um(core_um: float, reach_um: float) -> np.ndarray:
    """Ring edges of the halo from the core out past `reach_um`: HALO_BIN_UM wide near the core, then
    HALO_BIN_GROWTH of their radius (the halo is smooth far out; 63x oil deep in water: ~1800 rings
    instead of 58 000 fixed ones). At most HALO_MAX_BINS rings (wider rings for wider halos)."""
    growth = HALO_BIN_GROWTH
    while True:
        edges = [core_um]
        while edges[-1] <= reach_um and len(edges) <= HALO_MAX_BINS:
            edges.append(edges[-1] + max(HALO_BIN_UM, growth * edges[-1]))
        if edges[-1] > reach_um:
            return np.array(edges)
        growth *= 2.0


def _ring_mean_j0(edges_um: np.ndarray, f_per_um: np.ndarray) -> np.ndarray:
    """Mean of J0(2 pi f r) over each ring's area, (n_rings, n_f): 2 [r J1(k r)] / (k (r_b^2 - r_a^2)) between
    its edges (exact, so wide rings need no finer sampling of the oscillation); 1 at f = 0."""
    k = 2.0 * np.pi * np.asarray(f_per_um, dtype=float)
    k_safe = np.where(k > 0.0, k, 1.0)
    r_j1 = edges_um[:, None] * j1(np.multiply.outer(edges_um, k_safe))
    mean = 2.0 * np.diff(r_j1, axis=0) / (k_safe * np.diff(edges_um**2)[:, None])
    mean[:, k == 0.0] = 1.0
    return mean


def halo_transfer_steps(setup: ImagingSetup, f_per_um: np.ndarray, defocus_um: np.ndarray,
                        core_um: float) -> Iterator[np.ndarray | None]:
    """Transfer (n_defocus, n_f) of the PSF beyond `core_um` in geometric optics, in pieces (yields None after
    each, then the result; not normalized: at f = 0 it is the light out there). Far from the caustic the PSF
    is smooth and follows the ray density I; a confocal's is pi a^2 I_exc I_em there (as in
    confocal.far_confocal_transfer), an open pinhole's I_exc, a spinning disk's F I_em (its pinhole
    lattice averages the wide excitation to the fill factor F; spinning_disk.py). The density is taken
    constant over rings that widen with radius (`_halo_edges_um`) and J0 averaged exactly over each ring
    (`_ring_mean_j0`); above HALO_MAX_F_PER_UM the smooth halo adds nothing visible (set to 0).

    Against rings 10x finer (63x oil 46 um deep in water): <= 8e-4 of a plane's light, as the 0.05 um
    midpoint bins used before (whose 58 000 bins took 87 % of a deep Z-stack in the browser: ~30x faster).
    Bounded memory: HALO_BLOCK_VALUES rings x planes and rings x frequencies at a time."""
    defocus_um, f_per_um = np.asarray(defocus_um, dtype=float), np.asarray(f_per_um, dtype=float)
    transfers = np.zeros((defocus_um.size, f_per_um.size))
    reach_um = _landing_radius_um(setup, defocus_um)
    if reach_um > core_um:
        edges_um = _halo_edges_um(core_um, reach_um)
        area_um2 = np.pi * np.diff(edges_um**2)
        evaluated = np.flatnonzero(f_per_um <= HALO_MAX_F_PER_UM)
        planes = max(1, HALO_BLOCK_VALUES // area_um2.size)
        block = max(8, HALO_BLOCK_VALUES // area_um2.size)
        for first in range(0, defocus_um.size, planes):
            rows = slice(first, first + planes)
            light = _halo_density(setup, defocus_um[rows], edges_um) * area_um2
            yield None
            for start in range(0, evaluated.size, block):
                part = evaluated[start:start + block]
                transfers[rows, part] = matrix_product(light, _ring_mean_j0(edges_um, f_per_um[part]))
                yield None
    yield transfers


def _halo_density(setup: ImagingSetup, defocus_um: np.ndarray, edges_um: np.ndarray) -> np.ndarray:
    """The halo's light per area in the rings (`halo_transfer_steps`): widefield I_em, a point scan's
    pi a^2 I_exc I_em (open pinhole: I_exc), a spinning disk's F I_em."""
    c, em_nm = setup.confocal, setup.emission_wavelength_nm
    disk = c is not None and c.disk_pitch_ratio is not None
    h = _ray_density(setup, em_nm if c is None or disk else c.excitation_wavelength_nm, defocus_um, edges_um)
    if disk:
        h *= c.fill_factor
    elif c is not None and c.pinhole_au is not None:
        radius_um = pinhole_radius_nm(c.pinhole_au, em_nm, setup.usable_numerical_aperture) / 1000.0
        h *= np.pi * radius_um**2 * _ray_density(setup, em_nm, defocus_um, edges_um)
    return h


def caustic_range_um(setup: ImagingSetup) -> tuple[float, float]:
    """(lowest, highest) defocus where a ray of the aberrated pupil crosses the axis (dz = e / tan(theta)),
    0 included: from the paraxial to the marginal focus."""
    na, n = setup.usable_numerical_aperture, setup.sample_refractive_index
    rho, error_um = _ray_error_um(setup, setup.emission_wavelength_nm)
    crossing = (error_um / (na * rho / np.sqrt(n**2 - (na * rho) ** 2)))[rho > 0.05]
    return min(float(crossing.min()), 0.0), max(float(crossing.max()), 0.0)


def radial_transfer_steps(setup: ImagingSetup, f_per_um: np.ndarray,
                          defocus_um: np.ndarray) -> Iterator[np.ndarray | None]:
    """`radial_transfers` in short pieces: yields None after each, then the result. One Bessel matrix
    serves every defocus value (its cost hardly depends on how many), so callers pass them all at once."""
    defocus_um = np.atleast_1d(np.asarray(defocus_um, dtype=float))
    f_per_um = np.asarray(f_per_um, dtype=float)
    na, n, em_nm = setup.usable_numerical_aperture, setup.sample_refractive_index, setup.emission_wavelength_nm
    lams = [em_nm] if setup.confocal is None else [setup.confocal.excitation_wavelength_nm, em_nm]
    step_nm = _radial_step_nm(setup)
    core_nm = core_radius_um(setup) * 1000.0
    r_max_nm = min(_landing_radius_um(setup, defocus_um) * 1000.0 + PSF_TAIL_RADII * em_nm / na, core_nm)
    r_nm = np.arange(int(r_max_nm / step_nm) + 1) * step_nm
    rows = {}
    for lam in lams:
        rows[lam] = np.empty((defocus_um.size, r_nm.size))
        for start, block in _radial_psf_blocks(r_nm, defocus_um, lam, na, n, SAMPLES_PER_CYCLE,
                                               *_travel_phase(setup, lam)):
            rows[lam][:, start:start + block.shape[1]] = block
            yield None
    if setup.confocal is None:
        h = rows[em_nm] / psf_plane_energy_nm2(em_nm, na) * 1e6  # per um^2
    else:
        c = setup.confocal
        h = None
        for h in confocal_row_steps(rows[c.excitation_wavelength_nm], rows[em_nm], step_nm,
                                    c.excitation_wavelength_nm, em_nm, na, c.pinhole_au, c.disk_pitch_ratio):
            if h is None:
                yield None
        h = h * 1e6
    del rows
    r_um = r_nm / 1000.0
    halo = None
    for halo in halo_transfer_steps(setup, np.concatenate([[0.0], f_per_um]), defocus_um, r_max_nm / 1000.0):
        if halo is None:
            yield None
    yield from _transfer_pieces(h, halo, f_per_um, r_um, setup.confocal is not None)


def radial_transfers(setup: ImagingSetup, f_per_um: np.ndarray, defocus_um: np.ndarray) -> np.ndarray:
    """Radial OTFs (n_defocus, n_f) of the step's exact PSF (all its aberrations) at these defocus values,
    with the plane's light at f = 0: exactly 1 in widefield, g <= 1 for a confocal. The PSF is followed
    out to where its rays land (geometric blur plus transverse ray error, plus PSF_TAIL_RADII)."""
    result = None
    for result in radial_transfer_steps(setup, f_per_um, defocus_um):
        pass
    return result


def _detail_frequencies(setup: ImagingSetup, plan: SlabPlan) -> np.ndarray:
    """Frequencies beyond the coarse grid's Nyquist frequency, up to the fine grid's corner."""
    pixel_um = setup.internal_pixel_size_nm / 1000.0
    return np.linspace(0.5 / (plan.coarse_factor * pixel_um), math.sqrt(2) * 0.5 / pixel_um, 384)


def detail_contrast(setup: ImagingSetup, plan: SlabPlan, transfers: np.ndarray, f_per_um: np.ndarray) -> np.ndarray:
    """Largest contrast (with the fine pixel's sinc) beyond the coarse Nyquist frequency of each radial OTF."""
    pixel_um = setup.internal_pixel_size_nm / 1000.0
    beyond = f_per_um >= 0.5 / (plan.coarse_factor * pixel_um)
    return np.abs(transfers[:, beyond] * np.sinc(f_per_um[beyond] * pixel_um)).max(axis=1)


class BandExpander:
    """Spreads a radial OTF over the stored half band of the fine grid (rows and columns of
    non-negative frequency, see slab_imaging): OTF(fx, fy) = sum over the grid's aliased copies of
    H(|f + k / pixel|) sinc(gx pixel) sinc(gy pixel), linear in H between its frequency nodes.

    Speed (#153, the inner loop of thick-specimen sums): each copy is a box of lookups (weight 0
    outside the copy's reach), so it adds as one block, not point by point; the result is symmetric
    (row <-> column), so about half is computed and the rest mirrored; the two nodes around each
    frequency are read as one 8-byte pair. Same values to ~1e-7 of the peak, ~2x faster natively."""

    MIRROR_BELOW_PX = 128  # blocks smaller than this are computed whole, not split and mirrored

    def __init__(self, top: int, size: int, pixel_um: float) -> None:
        f_bin = 1.0 / (size * pixel_um)
        self.f_step = f_bin / FREQUENCY_NODES_PER_BIN
        self.f_nodes = np.arange(int(math.sqrt(2) * top * FREQUENCY_NODES_PER_BIN) + 3) * self.f_step
        f = np.arange(top) * f_bin
        fy, fx = np.meshgrid(f, f, indexing="ij")
        self._boxes = []  # per copy: (first row, first column, node index, weight below, weight above)
        for ky in (-1, 0, 1):
            for kx in (-1, 0, 1):
                gx, gy = fx + kx / pixel_um, fy + ky / pixel_um
                g = np.hypot(gx, gy)
                inside = g < self.f_nodes[-2] if (kx or ky) else np.ones(g.shape, dtype=bool)
                if inside.any():
                    sinc = np.sinc(gx * pixel_um) * np.sinc(gy * pixel_um)
                    self._boxes.append(self._box(g, np.where(inside, sinc, 0.0), inside))
        self._boxes.sort(key=lambda box: box[2].size, reverse=True)  # the main copy (whole band) first

    def _box(self, f_per_um: np.ndarray, weight: np.ndarray, inside: np.ndarray) -> tuple:
        """Linear-interpolation lookups of one copy over the box around where it reaches."""
        rows, cols = np.nonzero(inside)
        box = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
        position = np.minimum(f_per_um[box] / self.f_step, self.f_nodes.size - 1.001)
        index = position.astype(np.intp)
        above = ((position - index) * weight[box]).astype(np.float32)
        below = (weight[box].astype(np.float32) - above).astype(np.float32)
        return int(rows.min()), int(cols.min()), index, below, above

    def _block(self, out: np.ndarray, pairs: np.ndarray, rows: tuple[int, int], cols: tuple[int, int]) -> None:
        """out[rows, cols] = sum over the copies reaching it (the main copy covers it all and comes first)."""
        for n, (r0, c0, index, below, above) in enumerate(self._boxes):
            ya, yb = max(rows[0], r0), min(rows[1], r0 + index.shape[0])
            xa, xb = max(cols[0], c0), min(cols[1], c0 + index.shape[1])
            if ya < yb and xa < xb:
                part = (slice(ya - r0, yb - r0), slice(xa - c0, xb - c0))
                nodes = pairs[index[part]].view(np.float32)  # (H(node), H(next node)) side by side
                value = nodes[..., 0::2] * below[part]
                value += nodes[..., 1::2] * above[part]
                if n:
                    out[ya:yb, xa:xb] += value
                else:
                    out[ya:yb, xa:xb] = value

    def _fill(self, out: np.ndarray, pairs: np.ndarray, low: int, high: int) -> None:
        """The symmetric square out[low:high, low:high]: top rows whole, the rest mirrored or recursed."""
        if high - low <= self.MIRROR_BELOW_PX:
            self._block(out, pairs, (low, high), (low, high))
            return
        half = (low + high) // 2
        self._block(out, pairs, (low, half), (low, high))
        self._fill(out, pairs, half, high)
        out[half:high, low:half] = out[low:half, half:high].T

    def expand(self, radial: np.ndarray, band: int) -> np.ndarray:
        """Half OTF (band, band), float32, of the radial OTF on `f_nodes`."""
        radial = np.asarray(radial, dtype=np.float32)
        pairs = np.empty((radial.size, 2), dtype=np.float32)
        pairs[:, 0], pairs[:-1, 1], pairs[-1, 1] = radial, radial[1:], radial[-1]
        out = np.empty((band, band), dtype=np.float32)
        self._fill(out, pairs.view(np.float64).ravel(), 0, band)
        return out

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for box in self._boxes for a in box[2:])


@lru_cache(maxsize=8)
def _cached_expander(top: int, size: int, pixel_um: float) -> BandExpander:
    return BandExpander(top, size, pixel_um)


def band_expander(setup: ImagingSetup) -> BandExpander:
    """The expander of this setup's fine grid, shared by every depth step and dye that uses it."""
    return _cached_expander(band_rows(setup), setup.internal_padded_size_px, setup.internal_pixel_size_nm / 1000.0)


def band_bytes(setup: ImagingSetup, band: int) -> int:
    """Bytes of one plane spectrum stored for a band of `band` non-negative frequencies (float16 pairs)."""
    return band_row_index(setup.internal_padded_size_px, band).size * band * 4


def needed_band(transfers: np.ndarray, f_nodes: np.ndarray, setup: ImagingSetup,
                contrast: float | None = None) -> np.ndarray:
    """Band (rows of non-negative frequency) each radial OTF needs: up to its last frequency with
    |OTF| >= `contrast` (default BAND_CONTRAST; beyond that it adds less contrast than the slab hands to
    the haze)."""
    top = band_rows(setup)
    f_bin = 1.0 / (setup.internal_padded_size_px * setup.internal_pixel_size_nm / 1000.0)
    strong = np.abs(transfers) >= (BAND_CONTRAST if contrast is None else contrast)
    last = np.where(strong.any(axis=1), f_nodes.size - 1 - np.argmax(strong[:, ::-1], axis=1), 0)
    return np.minimum(np.ceil(f_nodes[last] / f_bin).astype(int) + 2, top)


class SlabStepOptics:
    """The optics of one depth step (>= 1) of a thick specimen (module notes), computed in short steps
    (`advance`, the interface of slab_imaging.SlabOptics): the window search, the radial near OTFs
    of the window and the signed haze nodes. Shared by the imagers of every stage position."""

    def __init__(self, setup: ImagingSetup, plan: SlabPlan, max_offset: int) -> None:
        self.setup, self.plan, self.max_offset = setup, plan, max_offset
        self.expander = band_expander(setup)
        self.lo_um = self.hi_um = 0.0
        self.first_offset, self.near_radial, self.need_band, self.weights = 0, None, None, None
        self.contrast, self.plane_bytes = None, None  # per near offset: detail beyond coarse Nyquist, bytes
        self._inner_lookup = None
        self._haze_f = np.linspace(0.0, _haze_grid(setup, plan)[0].max(), HAZE_FREQUENCY_NODES)
        self._haze_lookup = None
        self.haze_nodes_um: np.ndarray | None = None
        self.haze_radial: np.ndarray | None = None
        self._done = False
        self._work = self._steps()

    @property
    def done(self) -> bool:
        return self._done

    @property
    def nbytes(self) -> int:
        """Memory held (bytes): the radial tables (the expander, ~3 MB shared by all steps of a grid, is not
        counted)."""
        return sum(a.nbytes for a in (self.near_radial, self.haze_radial) if a is not None)

    def advance(self, time_budget_ms: float = math.inf, wanted=None, only_wanted: bool = False) -> bool:
        """Compute for up to `time_budget_ms` (one piece at least); True when done (`wanted`,
        `only_wanted`: imaging.OtfBuilder's interface, unused: an image needs all of it)."""
        deadline_s = time.perf_counter() + time_budget_ms / 1000.0
        while not self._done:
            self._done = next(self._work)
            if time.perf_counter() >= deadline_s:
                break
        return self._done

    def _steps(self) -> Iterator[bool]:
        """The computation, one piece per item (True after the last)."""
        offsets, table = yield from self._window_planes()
        keep = self.window_weight(offsets * self.setup.z_step_um) > 0
        self.first_offset, self.near_radial = int(offsets[keep][0]), table[keep].astype(np.float32)
        self.weights = self.window_weight(offsets[keep] * self.setup.z_step_um).astype(np.float32)
        self.need_band = needed_band(self.near_radial, self.expander.f_nodes, self.setup)
        self.contrast = detail_contrast(self.setup, self.plan, self.near_radial, self.expander.f_nodes)
        size = self.setup.internal_padded_size_px
        self.plane_bytes = np.array([band_row_index(size, int(b)).size * int(b) * 4 for b in self.need_band])
        yield from self._haze_table()
        yield True

    def _candidate_offsets(self) -> np.ndarray:
        """Plane offsets of the first candidate range: the caustic, WINDOW_MARGIN_HALF_WIDTHS W and the
        ramp on each side (module notes)."""
        dz_um, margin_um = self.setup.z_step_um, WINDOW_MARGIN_HALF_WIDTHS * self.plan.half_width_um + self.plan.ramp_um
        low_um, high_um = caustic_range_um(self.setup)
        low_um, high_um = max(low_um - margin_um, -MAX_HALF_WIDTH_UM), min(high_um + margin_um, MAX_HALF_WIDTH_UM)
        return np.arange(math.floor(low_um / dz_um), math.ceil(high_um / dz_um) + 1)

    def _window_planes(self) -> Iterator[bool]:
        """Find the window (`lo_um`, `hi_um`): radial OTFs of every candidate plane offset, the range grown
        while the detail reaches one of its ends. Returns (offsets, their radial OTFs)."""
        dz_um, w_um, ramp_um = self.setup.z_step_um, self.plan.half_width_um, self.plan.ramp_um
        offsets = self._candidate_offsets()
        table = np.empty((0, self.expander.f_nodes.size))
        done = np.empty(0, dtype=int)
        while True:
            new = np.setdiff1d(offsets, done)
            if new.size:
                result = None
                for result in radial_transfer_steps(self.setup, self.expander.f_nodes, new * dz_um):
                    if result is None:
                        yield False
                done, table = np.concatenate([done, new]), np.concatenate([table, result])
                order = np.argsort(done)
                done, table = done[order], table[order]
            strong = done[detail_contrast(self.setup, self.plan, table, self.expander.f_nodes) >= OUT_OF_BAND_CONTRAST]
            self.lo_um = min(-w_um, (strong.min() - 1) * dz_um) if strong.size else -w_um
            self.hi_um = max(w_um, (strong.max() + 1) * dz_um) if strong.size else w_um
            grow = WINDOW_GROWTH * (done[-1] - done[0])
            low = done[0] - (grow if (self.lo_um - ramp_um) / dz_um < done[0] + 1 else 0)
            high = done[-1] + (grow if (self.hi_um + ramp_um) / dz_um > done[-1] - 1 else 0)
            low, high = max(low, -MAX_HALF_WIDTH_UM / dz_um), min(high, MAX_HALF_WIDTH_UM / dz_um)
            if low >= done[0] and high <= done[-1]:
                return done, table
            offsets = np.arange(math.floor(low), math.ceil(high) + 1)

    def window_weight(self, defocus_um: np.ndarray) -> np.ndarray:
        """Near weight of planes at these defocus values in the whole window (`window_weight`)."""
        return window_weight(defocus_um, self.lo_um, self.hi_um, self.plan)

    def window_memory_mb(self) -> float:
        """Band-limited plane spectra the whole window needs (MB), one plane per offset."""
        return float(self.plane_bytes.sum()) / 1e6

    def trim(self, limit_mb: float = DEPTH_DETAIL_BUDGET_MB, band_contrast: float | None = None) -> "StepWindow":
        """The part of the window an imager with `limit_mb` for its plane spectra draws (`trim_window`)."""
        return trim_window(self, limit_mb, band_contrast)

    def _haze_table(self) -> Iterator[bool]:
        """Radial haze OTFs at signed defocus nodes HAZE_NODE_SPACING apart from each window edge out to
        the largest offset (`radial_transfer_steps`: exact core, geometric halo)."""
        far_um = max(self.max_offset * self.setup.z_step_um, self.hi_um, -self.lo_um) * (1 + HAZE_NODE_SPACING)
        sides = []
        for edge_um, sign in ((-self.lo_um, -1.0), (self.hi_um, 1.0)):
            count = int(math.log(far_um / edge_um) / math.log1p(HAZE_NODE_SPACING)) + 2
            sides.append(sign * edge_um * (1 + HAZE_NODE_SPACING) ** np.arange(count))
        nodes = np.concatenate([sides[0][::-1], sides[1]])
        result = None
        for result in radial_transfer_steps(self.setup, self._haze_f, nodes):
            if result is None:
                yield False
        radial = result
        self.haze_nodes_um, self.haze_radial = nodes, radial.astype(np.float32)
        f_grid, pixel = _haze_grid(self.setup, self.plan)
        position = np.minimum(f_grid / (self._haze_f[1] - self._haze_f[0]), self._haze_f.size - 1.001)
        index = position.astype(np.intp)
        self._haze_lookup = (index, (position - index).astype(np.float32), pixel)
        position = np.minimum(f_grid / self.expander.f_step, self.expander.f_nodes.size - 1.001)
        index = position.astype(np.intp)
        self._inner_lookup = (index, (position - index).astype(np.float32), pixel)

    def near_half_otf(self, offset: int, band: int) -> np.ndarray:
        """Half OTF (band, band) of the near plane at this offset (plane minus focus, z steps)."""
        return self.expander.expand(self.near_radial[offset - self.first_offset], band)

    def haze_otfs(self, offsets: np.ndarray) -> np.ndarray:
        """Coarse-band haze OTFs (n, top, top) of planes at these offsets (plane minus focus, z steps), times
        the fine pixel's sinc: inside the window (planes an imager cut from it, `trim_window`) its exact
        near OTFs, outside linear between the haze nodes."""
        offsets = np.asarray(offsets)
        defocus_um = offsets * self.setup.z_step_um
        nodes = self.haze_nodes_um
        k = np.clip(np.searchsorted(nodes, defocus_um) - 1, 0, nodes.size - 2)
        t = np.clip((defocus_um - nodes[k]) / (nodes[k + 1] - nodes[k]), 0.0, 1.0).astype(np.float32)[:, None]
        index, frac, pixel = self._haze_lookup
        radial = (1 - t) * self.haze_radial[k] + t * self.haze_radial[k + 1]
        otfs = (radial[:, index] * (1 - frac) + radial[:, index + 1] * frac) * pixel
        inside = np.flatnonzero((offsets >= self.first_offset) & (offsets < self.first_offset + self.weights.size))
        if inside.size:
            index, frac, pixel = self._inner_lookup
            rows = self.near_radial[offsets[inside] - self.first_offset]
            otfs[inside] = (rows[:, index] * (1 - frac) + rows[:, index + 1] * frac) * pixel
        return otfs


def window_weight(defocus_um: np.ndarray, lo_um: float, hi_um: float, plan: SlabPlan) -> np.ndarray:
    """Near weight of planes at these defocus values: 1 in [lo, hi], a cosine ramp of the plan's width outside."""
    shifted = SlabPlan(plan.coarse_factor, (hi_um - lo_um) / 2.0, plan.ramp_um)
    return near_weight(np.asarray(defocus_um, dtype=float) - (lo_um + hi_um) / 2.0, shifted)


@dataclass(frozen=True)
class StepWindow:
    """The part of a step's window one imager draws exactly (`trim_window`)."""

    optics: SlabStepOptics
    lo_um: float
    hi_um: float
    first_offset: int
    weights: np.ndarray  # near weight of offsets first_offset ...
    bands: np.ndarray  # band of each of those offsets
    detail_lost: float  # largest contrast beyond the coarse Nyquist frequency given to the haze (0: none)

    def weight(self, defocus_um: np.ndarray) -> np.ndarray:
        return window_weight(defocus_um, self.lo_um, self.hi_um, self.optics.plan)


def trim_window(optics: SlabStepOptics, limit_mb: float, band_contrast: float | None = None) -> StepWindow:
    """The step's window shortened from its weaker end (lower contrast beyond the coarse Nyquist frequency
    at its edge) until its band-limited plane spectra fit in `limit_mb`, never inside [-W, W]. Its planes'
    bands are cut at `band_contrast` (slab_imaging.band_contrast; the memory check keeps the exact bands)."""
    dz_um, w_um, ramp_um = optics.setup.z_step_um, optics.plan.half_width_um, optics.plan.ramp_um
    offsets_um = (optics.first_offset + np.arange(optics.weights.size)) * dz_um
    lo_um, hi_um, lost = optics.lo_um, optics.hi_um, 0.0
    kept = slice(0, offsets_um.size)
    while optics.plane_bytes[kept].sum() > limit_mb * 1e6:
        ends = [(optics.contrast[int(np.argmin(np.abs(offsets_um - edge)))], side)
                for edge, side in ((lo_um, -1), (hi_um, 1)) if side * edge > w_um + dz_um]
        if not ends:
            break
        contrast, side = min(ends)
        lost = max(lost, float(contrast))
        lo_um, hi_um = (lo_um + dz_um, hi_um) if side < 0 else (lo_um, hi_um - dz_um)
        inside = np.flatnonzero((offsets_um > lo_um - ramp_um) & (offsets_um < hi_um + ramp_um))
        kept = slice(int(inside[0]), int(inside[-1]) + 1)
    weights = window_weight(offsets_um[kept], lo_um, hi_um, optics.plan).astype(np.float32)
    bands = optics.need_band if band_contrast in (None, BAND_CONTRAST) else needed_band(
        optics.near_radial, optics.expander.f_nodes, optics.setup, band_contrast)
    return StepWindow(optics, lo_um, hi_um, optics.first_offset + kept.start, weights, bands[kept], lost)

