"""Widefield images of thick specimens: an exact near slab plus a coarse far haze.

Physical model
--------------
The image at focus z_f is the same sum as in imaging.py,

    I(z_f) = sum_j  F_j (*) h(z_j - z_f),

but a plane far from focus is so blurred that only its coarse structure
reaches the image: its OTF has (almost) no contrast left at fine spatial
frequencies. So the sum is split by distance from focus:

- Near slab (|z_j - z_f| up to W + ramp): exact Debye OTFs on the full
  grid, exactly as in imaging.py. Planes are drawn in chunks when the focus
  comes near and dropped again when it leaves (thick specimens have
  hundreds to thousands of planes; only ~30-60 are near at once).
- Far haze: the whole specimen drawn once on a coarse grid (the same padded
  field, `coarse_factor` fine pixels per coarse pixel) at the same plane
  spacing. A coarse grid covering the same field has exactly the lowest
  frequencies of the fine grid, so the haze is added straight into the
  image spectrum before the one inverse Fourier transform.
- Hand-over: each plane has a near weight w (1 within W of focus, falling
  smoothly to 0 over the ramp) and enters the haze with weight 1 - w. Every
  plane is counted exactly once, and the image changes smoothly as the
  focus moves. W is the smallest defocus at which the exact OTF has less
  than OUT_OF_BAND_CONTRAST left beyond the coarse grid's resolution
  (`plan_slab`, measured with the 1D exact model below). The coarse factor
  is chosen to need the least memory.

Haze OTFs (radially symmetric, 1 at zero frequency: no light is lost)
--------------------------------------------------------------------
- Many waves of defocus (>= GEOMETRIC_WAVES): the geometric-optics limit of
  the same uniform pupil. A ray through pupil radius rho lands at
  r = |dz| tan(theta); with u = tan(theta),
      H(f) = integral_0^u_max J0(2 pi f |dz| u) 2 n^2 u / (NA^2 (1 + u^2)^2) du.
  The error falls as ~1 / waves: <= 1.7 % from 16 waves on (0.6 % at NA 1.4;
  a Gaussian or uniform disk is 10-50 % off, so neither is used).
- Fewer waves (low NA, e.g. 10x): diffraction still matters, so the exact
  radial Debye PSF (psf.radial_psf) is Hankel-transformed:
      H(f) = sum_r h(r) J0(2 pi f r) r / sum_r h(r) r.
Both are cheap 1D integrals.

Confocal (C0c; confocal.py): a defocused plane's OTF holds at f = 0 only the light the pinhole
passes, g(dz) < 1 (that shortfall is the optical sectioning). Far out (>= GEOMETRIC_WAVES) the
pinhole passes pi a^2 of the emission spot, so h_c = pi a^2 I^2 and g falls as 1 / dz^2
(`confocal.far_confocal_transfer`, within 2 % of the exact one where it takes over); nearer, the
exact point-scan PSF is Hankel-transformed, several nodes at once. The slab plan searches the
confocal OTF itself, so its near slab is never wider than widefield's (measured: narrower). The
exact and haze plane light agree to <= 0.1 % across the hand-over (DESIGN §3.9 check 2).
An open pinhole keeps the widefield haze (g = 1). Depth losses: confocal.py (A5), no glow.

The haze OTFs are evaluated at defocus nodes spaced
HAZE_NODE_SPACING apart (relative) and interpolated linearly in between.
The far blur can be wider than the field: it wraps around the padded grid,
i.e. the tissue around the field is assumed to look like the tissue in it.

Memory (what is stored, all without visible loss)
-------------------------------------------------
- OTFs are radially symmetric, so only rows of non-negative frequency are
  stored (OTF(-f) = OTF(f)); near OTFs also once for +dz and -dz when they
  are equal (no immersion aberration).
- Fine plane spectra and near OTFs keep only frequencies up to the optical
  cutoff 2 NA / lambda (plus CUTOFF_MARGIN_BINS): beyond it the OTF is zero,
  so the image cannot contain them (saves most at 10x and 100x).
- Plane spectra are stored as float16 pairs, scaled per plane: a relative
  error of <= 5e-4 per frequency, ~0.03 % of the image, far below shot noise.
- Depth steps (B22d) draw their near planes only out to the band their OTFs
  still reach (BAND_CONTRAST): a chunk is redrawn wider only when a step needs
  it, and the chunks beyond the steps' need are evicted (byte budget). Deep
  images are built in pieces (`prefetch`, PREFETCH_PIECE_PLANES planes) so the
  page stays responsive.

Depth steps (B22d; depth_slab.py)
---------------------------------
The step at the coverslip (no depth travel) is the symmetric slab above. A
deeper step's focus is shifted and smeared by the depth aberration (63x oil
into water: the PSF peak lies +6.5 um from the nominal focus after 60 um), so
its near window is signed and asymmetric: it holds the aberrated focus and the
whole caustic (`SlabStepOptics`). Its near and haze OTFs are both the radial
OTFs of the aberrated PSF (exact core, geometric halo), so they agree at the
window edges. When memory is tight a window is shortened at its weaker end,
never inside the focal slab, and the lost contrast is reported to the student
(`depth_detail_lost`); the field of view is never reduced.

Simplifications: the step at the coverslip has no depth aberration, and its
haze ignores the aberration of a wrong immersion medium (far from focus the
blur is set by the ray angles; the aberration only reshapes an already
featureless glow); depth steps include both. Light lost in the
sample: depth.py (ballistic share per plane, the scattered glow in widefield).
"""

import hashlib
import math
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import scipy.fft as sfft
from scipy.special import j0

from .imaging import (
    EXACT_BEAD_LIMIT, ImagingSetup, OtfBuilder, ProfileBuilder, _lattices, _subpixel_alignment_ramp, gaussian_otfs,
    to_camera_pixels,
    glow_weights,
)
from .depth import add_scattered_glow, blend, detected_ballistic_fraction
from .presets import THICK_SPECIMEN_UM
from .confocal import (
    diffraction_confocal_transfers, far_confocal_transfer, pinhole_radius_nm,
)
from .point_sources import SUBPIXEL_STEPS, CameraGrid, PointSourceLayer, add_half_band, focus_terms, grid_points
from .psf import PSF_TAIL_RADII, matrix_product, radial_psf
from .sampling import cubic_weights, linear_weights
from .specimens import PointCloud, Specimen, add_bead_spectra, rasterize

OUT_OF_BAND_CONTRAST = 0.005  # fine-detail contrast a plane may lose when it joins the haze
DEPTH_DETAIL_BUDGET_MB = 200.0  # near plane spectra of a depth step's window at one focus, per dye at most
# (depth_slab; the chunks held run ~25 % above it: prefetched focus positions, whole chunks)
DEPTH_DETAIL_TOTAL_MB = 600.0  # all dyes on screen together (B22d: 3 dyes at 67 MB each lost 0.22 contrast at
# 63x, DAPI cut on its strong side; 3 x 200 MB keeps the browser's predicted peak ~2.3 GB, warning at 3 GB)
DEPTH_DETAIL_MIN_PER_DYE_MB = 60.0  # each dye's share never less (many dyes)
BAND_CONTRAST = 1e-3  # a near plane's spectrum is kept up to where its OTF falls below this (0.005: 63x images 2.8 % off)
# Tissue without beads or point clouds (worm, zebrafish, leaf): a looser cut, so the planes of a deep
# near window need narrower bands and can be drawn on coarser grids (U14; user 2027-01-01: some accuracy
# for speed in thick samples). Deep 63x views within 0.3 % of the peak; at 1e-2 faint beads in the bead
# block lost ~25 % of their peak (visible), so specimens with beads or point clouds keep BAND_CONTRAST.
TISSUE_BAND_CONTRAST = 1e-2
MAX_COARSE_FACTOR = 20
MAX_HALF_WIDTH_UM = 120.0  # B22: a dry 10x into water blurs 1.33x slower per um; 40 um found no split
HALF_WIDTH_SEARCH_STEP = 0.15  # relative step of the search for W
SLAB_RAMP_FRACTION = 0.5  # hand-over ramp width as a fraction of W
MIN_COARSE_SIZE_PX = 16
GEOMETRIC_WAVES = 16.0  # from this many waves of defocus on, the haze OTF is geometric (<= 1.7 % off)
GEOMETRIC_RINGING = 1e-5  # the geometric haze OTF is 0 where only the pupil edge's ringing, below this, is left
HAZE_NODE_SPACING = 0.03  # relative spacing of the defocus nodes of the haze OTF table
HAZE_FREQUENCY_NODES = 256
DIFFRACTION_NODE_BATCH = 16  # haze nodes of the diffraction regime computed together (one step, one integral)
CHUNK_PLANES = 8  # near planes drawn and transformed at once
# A chunk that must be redrawn with a wider band (the focus came closer) is drawn this many times wider
# (up to the full band): drawing it is the slow part, and a stack or focus moving through a deep
# specimen widens every chunk step by step (measured: ~10 redraws per chunk at 63x, 60-80 um deep).
CHUNK_BAND_GROWTH = 2.0
# A near-window chunk whose band reaches at most this fraction of a coarser grid's Nyquist frequency is
# drawn on that grid (q x q fewer pixels), as the haze is (`_coarse_spectra`); only its aliasing differs
# from the fine drawing (<= 0.01 % of the peak in deep 63x tissue views, U14); tissue only, as
# TISSUE_BAND_CONTRAST. At 0.5 a Z-stack and the live view, which may draw a chunk at different bands
# (one coarse, one fine), differed by up to 0.6 % of the peak at 10x; at 0.25 by <= 0.12 %. None: fine.
NEAR_COARSE_BAND_FRACTION: float | None = 0.25
COARSE_BLOCK_PLANES = 32  # coarse haze planes drawn and transformed at once (limits temporary memory)
EXACT_MEMORY_LIMIT_MB = 400.0  # thinner specimens keep the exact imager (imaging.py)
# Thick specimens keep the exact imager only while it is this cheap; above, the cheaper of the
# two (several dyes, e.g. a dye and autofluorescence, may each need an imager in one view).
EXACT_CHEAP_MB = 150.0
PREFETCH_PIECE_PLANES = 64  # near planes added to a prefetched image per step of work
IMAGE_CACHE_SIZE = 16  # focus images kept (1 MB each; recomputing one takes ~0.1 s)
TIMED_IMAGES = 8  # recent focus images and chunk drawings timed for `stack_seconds` (median)
QUICK_HAZE_NODE_SPACING = 0.15  # previews: coarser haze defocus nodes, all geometric
PREFETCH_REACH = IMAGE_CACHE_SIZE // 2 - 2  # focus positions prefetched on each side (they must stay cached)
CUTOFF_MARGIN_BINS = 2  # frequency bins kept beyond the optical cutoff (numerical OTF tails < 2e-4)
HALF_FLOAT_PEAK = 2.0**14  # stored float16 plane spectra are scaled to this largest value


@dataclass(frozen=True)
class SlabPlan:
    """How a thick specimen is split: near weight 1 up to half_width_um, 0 beyond half_width_um + ramp_um."""

    coarse_factor: int  # fine pixels per coarse pixel (per axis)
    half_width_um: float
    ramp_um: float

    @property
    def reach_um(self) -> float:
        return self.half_width_um + self.ramp_um


def _usable_na_and_index(setup: ImagingSetup) -> tuple[float, float]:
    return setup.usable_numerical_aperture, setup.sample_refractive_index


def tan_max(setup: ImagingSetup) -> float:
    """tan of the steepest collected ray, NA / sqrt(n^2 - NA^2)."""
    na, n = _usable_na_and_index(setup)
    return na / math.sqrt(n**2 - na**2)


def _near_chunks(reach: int, n_planes: int | None = None) -> int:
    """Plane chunks kept: the near window (reach planes on each side of focus) of every focus
    position prefetched around the current one, wherever the chunk boundaries fall; never
    more than the specimen's `n_planes` need (a slab nearly as deep as the specimen)."""
    chunks = math.ceil((2 * (reach + PREFETCH_REACH) + 1) / CHUNK_PLANES) + 1
    return chunks if n_planes is None else min(chunks, math.ceil(n_planes / CHUNK_PLANES) + 1)


def band_rows(setup: ImagingSetup) -> int:
    """Rows of non-negative frequency (and rfft columns) kept of the fine spectra: every
    frequency up to the optical cutoff 2 NA / lambda plus a margin (size // 2 + 1 = all)."""
    na, _ = _usable_na_and_index(setup)
    size, pixel_um = setup.internal_padded_size_px, setup.internal_pixel_size_nm / 1000.0
    bins = math.ceil(2 * na / (setup.emission_wavelength_nm / 1000.0) * size * pixel_um) + CUTOFF_MARGIN_BINS
    return min(bins + 1, size // 2 + 1)


def haze_band(setup: ImagingSetup, plan: "SlabPlan") -> int:
    """Non-negative frequency rows (and rfft columns) kept of the coarse haze spectra and OTFs:
    the band up to the optical cutoff (band_rows), within the coarse grid without its Nyquist
    frequency (the true OTF is 0 beyond the cutoff, so nothing visible is lost)."""
    return min(band_rows(setup), setup.internal_padded_size_px // plan.coarse_factor // 2)


def band_row_index(size: int, top: int) -> np.ndarray:
    """Spectrum rows (rfft2 order) of the band: `top` non-negative frequencies, then the negative ones."""
    bottom = top - 1 if top < size // 2 + 1 else size // 2 - 1
    return np.r_[0:top, size - bottom:size]


def _memory_mb(setup: ImagingSetup, n_planes: int, plan: SlabPlan | None) -> float:
    """Memory of one dye's imager (MB).

    Exact (imaging.py): every plane spectrum (complex64) and OTFs (float32) for
    every plane-focus offset (~2 per plane). Slab: near OTFs (float32, half rows,
    band, +dz only: no immersion aberration assumed), near plane chunks and coarse
    spectra (float16 pairs), coarse haze OTFs (half rows) and the image cache.
    """
    size = setup.internal_padded_size_px
    if plan is None:
        return n_planes * size * (size // 2 + 1) * (8 + 2 * 4) / 1e6
    top = haze_band(setup, plan)
    haze_b = n_planes * (2 * top - 1) * top * 4 + 2 * n_planes * top**2 * 4
    near_mb = _near_memory_mb(setup, plan.reach_um, n_planes)
    return near_mb + (haze_b + IMAGE_CACHE_SIZE * setup.image_size_px**2 * 4) / 1e6


def _near_memory_mb(setup: ImagingSetup, reach_um: float, n_planes: int | None = None) -> float:
    """Memory of the near slab (MB): its OTFs and plane chunks (see `_memory_mb`)."""
    reach = math.ceil(reach_um / setup.z_step_um)
    top = band_rows(setup)
    band = band_row_index(setup.internal_padded_size_px, top).size * top
    return ((reach + 1) * top * top * 4 + _near_chunks(reach, n_planes) * CHUNK_PLANES * band * 4) / 1e6


def _coarse_factors(size: int) -> list[int]:
    """Coarse factors q that divide the grid into an even number (>= MIN_COARSE_SIZE_PX) of coarse pixels."""
    return [q for q in range(2, min(size // MIN_COARSE_SIZE_PX, MAX_COARSE_FACTOR) + 1)
            if size % q == 0 and (size // q) % 2 == 0]


def _half_width_search(setup: ImagingSetup, max_um: float):
    """Yields (d, coarse factors q whose W is d) for growing defocus d up to max_um: W is the
    smallest defocus at which the exact OTF keeps less than OUT_OF_BAND_CONTRAST beyond the
    coarse grid's Nyquist frequency 1 / (2 q pixel)."""
    pixel_um = setup.internal_pixel_size_nm / 1000.0
    f = np.linspace(0.0, math.sqrt(2) * 0.5 / pixel_um, 512)
    pending = _coarse_factors(setup.internal_padded_size_px)
    d_um = setup.z_step_um
    while pending and d_um <= max_um:
        contrast = np.abs(_diffraction_transfer(setup, f, d_um) * np.sinc(f * pixel_um))
        beyond = np.maximum.accumulate(contrast[::-1])[::-1]  # max contrast at frequencies >= f
        found = [q for q in pending if beyond[np.searchsorted(f, 0.5 / (q * pixel_um))] < OUT_OF_BAND_CONTRAST]
        pending = [q for q in pending if q not in found]
        yield d_um, found
        d_um *= 1 + HALF_WIDTH_SEARCH_STEP


def slab_half_widths(setup: ImagingSetup, max_um: float) -> dict[int, float]:
    """Smallest W (um, up to max_um) for each coarse factor q (see `_half_width_search`)."""
    return {q: d_um for d_um, found in _half_width_search(setup, max_um) for q in found}


def plan_slab(setup: ImagingSetup, thickness_um: float,
              exact_limit_mb: float = EXACT_MEMORY_LIMIT_MB) -> SlabPlan | None:
    """The memory-saving split for a specimen this thick, or None: use the exact imager.

    The exact imager is kept while it needs at most `exact_limit_mb` (cell
    monolayers, bead slides), or for specimens thicker than THICK_SPECIMEN_UM at
    most EXACT_CHEAP_MB. Otherwise returns the cheapest plan if it needs less
    memory (for thin specimens only slabs that fit well inside the specimen).
    """
    if exact_fits(setup, thickness_um, exact_limit_mb):
        return None
    n_planes = int(math.ceil(thickness_um / setup.z_step_um)) + 5
    best_mb, best = _memory_mb(setup, n_planes, None), None
    # Thick specimens: the near slab may reach across the whole specimen (it still saves memory:
    # its planes are stored band-limited at half precision, see SlabImager).
    deepest_um = thickness_um if thickness_um > THICK_SPECIMEN_UM else thickness_um / (2 * (1 + SLAB_RAMP_FRACTION))
    max_um = min(MAX_HALF_WIDTH_UM, deepest_um)
    for half_width_um, factors in _half_width_search(setup, max_um):
        if _near_memory_mb(setup, (1 + SLAB_RAMP_FRACTION) * half_width_um, n_planes) >= best_mb:
            break  # wider slabs only cost more: the near slab alone exceeds the best plan
        for q in factors:
            plan = SlabPlan(q, half_width_um, SLAB_RAMP_FRACTION * half_width_um)
            mb = _memory_mb(setup, n_planes, plan)
            if mb < best_mb:
                best, best_mb = plan, mb
    return best


def exact_fits(setup: ImagingSetup, thickness_um: float, exact_limit_mb: float = EXACT_MEMORY_LIMIT_MB) -> bool:
    """True if the exact imager for a specimen this thick is kept without comparing plans
    (then `plan_slab` returns None at once, without its search): see `plan_slab`."""
    n_planes = int(math.ceil(thickness_um / setup.z_step_um)) + 5
    limit_mb = min(exact_limit_mb, EXACT_CHEAP_MB) if thickness_um > THICK_SPECIMEN_UM else exact_limit_mb
    return _memory_mb(setup, n_planes, None) <= limit_mb


def plan_key(setup: ImagingSetup, thickness_um: float) -> str:
    """Key of a setup and specimen depth in the plan table: a hash of their full description, so any
    change to the lens, dye, medium, pixel or confocal optics gives a new key (computed live)."""
    return hashlib.sha1(f"{setup!r}|{float(thickness_um)!r}".encode()).hexdigest()[:20]


@lru_cache(maxsize=1)
def plan_table() -> dict[str, list | None]:
    """The precomputed plans (key -> [coarse factor, W, ramp], or None for the exact engine) of
    slab_plans.py, a Python module (written by scripts/make_slab_plans.py) so that it always ships in the
    browser's engine wheel (a data file did not); {} if it is missing."""
    try:
        from .slab_plans import PLANS
    except ImportError:
        return {}
    return PLANS


@lru_cache(maxsize=64)
def cached_plan(setup: ImagingSetup, thickness_um: float) -> SlabPlan | None:
    """`plan_slab` remembered per setup and thickness. Its search is not sliced and takes 0.5-3.6 s
    (spinning disk ~5 s per dye in the browser, U11), so the settings students start from are
    precomputed in the plan table; any other setup is searched here."""
    key = plan_key(setup, thickness_um)
    table = plan_table()
    if key in table:
        entry = table[key]
        return None if entry is None else SlabPlan(int(entry[0]), float(entry[1]), float(entry[2]))
    return plan_slab(setup, thickness_um)


def specimen_thickness_um(specimen: Specimen) -> float:
    """Depth spanned by the specimen's stained parts."""
    low_um, high_um = specimen.z_range_um
    return high_um - low_um


def quick_plan(setup: ImagingSetup, thickness_um: float) -> SlabPlan | None:
    """A cheap split for previews (no search): None while the exact preview imager needs
    little memory; else the largest coarse factor whose pixel, q times the fine one, is
    blurred over ~2 coarse pixels at W (geometric blur radius W tan(theta))."""
    n_planes = int(math.ceil(thickness_um / setup.z_step_um)) + 5
    if _memory_mb(setup, n_planes, None) <= EXACT_MEMORY_LIMIT_MB / 4:
        return None
    pixel_um = setup.internal_pixel_size_nm / 1000.0
    max_um = min(MAX_HALF_WIDTH_UM, thickness_um / (2 * (1 + SLAB_RAMP_FRACTION)))
    plans = [SlabPlan(q, w_um, SLAB_RAMP_FRACTION * w_um) for q in _coarse_factors(setup.internal_padded_size_px)
             if (w_um := 2 * q * pixel_um / tan_max(setup)) <= max_um]
    return min(plans, key=lambda p: _memory_mb(setup, n_planes, p), default=None)


def haze_max_offset(setup: ImagingSetup, specimen: Specimen, focus_range_um: tuple[float, float] | None) -> int:
    """Largest plane-focus offset (in z steps) any image of this specimen and focus range needs."""
    _, planes, focus = _lattices(setup, specimen, focus_range_um)
    return int(planes[-1] - planes[0]) + int(focus[-1] - focus[0])


def near_weight(defocus_um: np.ndarray, plan: SlabPlan) -> np.ndarray:
    """Share of a plane drawn exactly: 1 within W, a cosine ramp to 0 at W + ramp."""
    beyond = np.clip((np.abs(defocus_um) - plan.half_width_um) / plan.ramp_um, 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * beyond))


def defocus_waves(setup: ImagingSetup, defocus_um: float) -> float:
    """Peak defocus phase in waves, |dz| (n - sqrt(n^2 - NA^2)) / lambda."""
    na, n = _usable_na_and_index(setup)
    return abs(defocus_um) * (n - math.sqrt(n**2 - na**2)) / (setup.emission_wavelength_nm / 1000.0)


def _pinhole_radius_um(setup: ImagingSetup) -> float | None:
    """A confocal's pinhole radius at the sample (um); None for widefield or an open pinhole."""
    if setup.confocal is None or setup.confocal.pinhole_au is None:
        return None
    return pinhole_radius_nm(setup.confocal.pinhole_au, setup.emission_wavelength_nm,
                             setup.usable_numerical_aperture) / 1000.0


def _geometric_transfer(setup: ImagingSetup, f_per_um: np.ndarray, defocus_um: float) -> np.ndarray:
    """Geometric-optics OTF of the uniform pupil at this defocus (see module notes); for a confocal
    its far transfer, with the plane's light g(dz) < 1 at f = 0 (confocal.far_confocal_transfer)."""
    na, n = _usable_na_and_index(setup)
    pinhole_um = _pinhole_radius_um(setup)
    if pinhole_um is not None:
        return far_confocal_transfer(f_per_um, defocus_um, na, n, pinhole_um, setup.confocal.disk_pitch_ratio)
    u_max = tan_max(setup)
    x = np.asarray(f_per_um, dtype=float) * abs(defocus_um)
    kept = x <= _ringing_limit(u_max)
    transfer = np.zeros(x.shape)
    if kept.any():
        samples = int(64 + 8 * x[kept].max() * u_max)
        u = (np.arange(samples) + 0.5) * (u_max / samples)
        weight = u / (1 + u**2) ** 2  # energy per du of the uniform pupil (normalized below)
        transfer[kept] = j0(2 * np.pi * np.multiply.outer(x[kept], u)) @ weight / weight.sum()
    return transfer


def _ringing_limit(u_max: float) -> float:
    """f |dz| beyond which the geometric haze OTF is only the ringing of the pupil edge, below
    GEOMETRIC_RINGING: the transfer is G(x) = int_0^U J0(2 pi x u) w(u) du / int_0^U w du with
    w = u / (1 + u^2)^2 and U = tan(theta_max); integrated by parts, its tail for large a = 2 pi x is
    U w(U) J1(a U) / (a U) / norm with |J1(z)| <= sqrt(2 / (pi z)), so the ringing stays below
    U w(U) sqrt(2 / (pi U)) / (norm a^1.5) (a smooth part falls off exponentially). Skipping it saves
    most of the integral at large defocus (its samples grow with f |dz|)."""
    edge = u_max / (1 + u_max**2) ** 2 * math.sqrt(2 / (math.pi * u_max))
    norm = u_max**2 / (2 * (1 + u_max**2))
    return (edge / (norm * GEOMETRIC_RINGING)) ** (2 / 3) / (2 * math.pi)


def _diffraction_transfer(setup: ImagingSetup, f_per_um: np.ndarray, defocus_um: float) -> np.ndarray:
    """OTF from the exact radial Debye PSF (Hankel transform), for few waves of defocus; for a
    confocal from its exact point-scan PSF, with the plane's light g at f = 0."""
    return _diffraction_transfers(setup, f_per_um, np.array([defocus_um]))[0]


def _diffraction_transfers(setup: ImagingSetup, f_per_um: np.ndarray, defocus_um: np.ndarray) -> np.ndarray:
    """`_diffraction_transfer` (n_defocus, n_f) of several defocus values with one integral: the Bessel
    matrices of the Debye PSF and of the Hankel transform serve them all (their cost hardly depends on
    how many). Each PSF is followed out to its own reach, |dz| tan(theta_max) + PSF_TAIL_RADII."""
    na, n = _usable_na_and_index(setup)
    if setup.confocal is not None:
        return diffraction_confocal_transfers(f_per_um, defocus_um, setup.confocal.excitation_wavelength_nm,
                                              setup.emission_wavelength_nm, na, n, setup.confocal.pinhole_au,
                                              setup.confocal.disk_pitch_ratio)
    wavelength_um = setup.emission_wavelength_nm / 1000.0
    step_um = wavelength_um / (8 * na)
    counts = ((np.abs(defocus_um) * tan_max(setup) + PSF_TAIL_RADII * wavelength_um / na) / step_um).astype(int)
    r_um = (np.arange(counts.max()) + 0.5) * step_um
    h = radial_psf(r_um * 1000.0, defocus_um, setup.emission_wavelength_nm, na, n) * r_um
    h[np.arange(r_um.size)[None, :] >= counts[:, None]] = 0.0  # beyond each PSF's reach
    return matrix_product(h, j0(2 * np.pi * np.multiply.outer(f_per_um, r_um)).T) / h.sum(axis=1, keepdims=True)


def haze_transfer(setup: ImagingSetup, f_per_um: np.ndarray, defocus_um: float) -> np.ndarray:
    """Radial OTF of a far-defocused plane at radial frequencies f (1 at f = 0)."""
    if defocus_waves(setup, defocus_um) >= GEOMETRIC_WAVES:
        return _geometric_transfer(setup, f_per_um, defocus_um)
    return _diffraction_transfer(setup, f_per_um, defocus_um)


def _haze_grid(setup: ImagingSetup, plan: SlabPlan) -> tuple[np.ndarray, np.ndarray]:
    """(radial frequency of each coarse-grid OTF value, fine pixel integration there), for the
    rows of non-negative frequency only (OTF(-f) = OTF(f), see `_add_sub_band`)."""
    size, pixel_um = setup.internal_padded_size_px, setup.internal_pixel_size_nm / 1000.0
    non_negative = sfft.rfftfreq(size, pixel_um)[:haze_band(setup, plan)]
    fy, fx = np.meshgrid(non_negative, non_negative, indexing="ij")
    return np.hypot(fx, fy), (np.sinc(fx * pixel_um) * np.sinc(fy * pixel_um)).astype(np.float32)


def _haze_nodes(setup: ImagingSetup, plan: SlabPlan, max_offset: int, spacing: float) -> np.ndarray:
    """Defocus nodes (um), `spacing` apart (relative), covering offsets W / dz .. max_offset."""
    dz_um = setup.z_step_um
    first = int(plan.half_width_um / dz_um)
    low_um, high_um = max(first, 1) * dz_um, max(max_offset, first + 1) * dz_um
    return low_um * (1 + spacing) ** np.arange(int(np.log(high_um / low_um) / np.log1p(spacing)) + 2)


def _assemble_haze_table(setup: ImagingSetup, plan: SlabPlan, max_offset: int, d_nodes: np.ndarray,
                         radial: np.ndarray) -> tuple[int, np.ndarray]:
    """(first offset, OTFs) for plane offsets first..max_offset (|dz| = offset * dz), interpolated
    linearly between the radial OTFs at the defocus nodes (in widefield both neighbours pass 100 %
    of the light, so the result does too; a confocal's g is interpolated between the nodes, 3 %
    apart), spread over the coarse grid, times the fine pixel's sinc
    (the exact OTFs include it)."""
    dz_um = setup.z_step_um
    first = int(plan.half_width_um / dz_um)
    f_grid, pixel = _haze_grid(setup, plan)
    f_nodes = np.linspace(0.0, f_grid.max(), HAZE_FREQUENCY_NODES)
    offsets = np.arange(first, max_offset + 1)
    table = np.empty((offsets.size, *f_grid.shape), dtype=np.float32)
    for i, d_um in enumerate(offsets * dz_um):
        k = int(np.clip(np.searchsorted(d_nodes, d_um) - 1, 0, d_nodes.size - 2))
        t = float(np.clip((d_um - d_nodes[k]) / (d_nodes[k + 1] - d_nodes[k]), 0.0, 1.0))
        table[i] = np.interp(f_grid, f_nodes, (1 - t) * radial[k] + t * radial[k + 1]) * pixel
    return first, table


def haze_otf_table(setup: ImagingSetup, plan: SlabPlan, max_offset: int) -> tuple[int, np.ndarray]:
    """(first offset, haze OTFs) in one go (see SlabOptics for the step-by-step version)."""
    optics = SlabOptics(setup, plan, max_offset)
    optics.advance()
    return optics.haze_first, optics.haze_otfs


class SlabOptics:
    """Everything a SlabImager needs that does not depend on the stage position, computed in
    short steps (`advance`) so the app stays responsive: the exact near OTFs (an
    imaging.OtfBuilder, which may share one diffraction integral between dyes via
    `profiles`), then the haze OTFs, one defocus node per step, then their table.

    `quick` (previews): Gaussian near OTFs (imaging.gaussian_otfs) and only geometric
    haze nodes, QUICK_HAZE_NODE_SPACING apart: ready at once, roughly right.
    """

    def __init__(self, setup: ImagingSetup, plan: SlabPlan, max_offset: int,
                 profiles: ProfileBuilder | None = None, quick: bool = False) -> None:
        self.setup, self.plan, self.max_offset, self.quick = setup, plan, max_offset, quick
        self._top = band_rows(setup)
        self._f_nodes = np.linspace(0.0, _haze_grid(setup, plan)[0].max(), HAZE_FREQUENCY_NODES)
        self._d_nodes = _haze_nodes(setup, plan, max_offset, QUICK_HAZE_NODE_SPACING if quick else HAZE_NODE_SPACING)
        self._radial: list[np.ndarray] = []
        self.near_otfs: np.ndarray | None = None
        self.haze_first, self.haze_otfs = 0, None
        self._builder = None
        defocus_um = SlabImager.near_defocus_um(setup, plan)
        if quick:
            self.near_otfs = SlabImager.compact_otfs(gaussian_otfs(setup, defocus_um), self._top)
            self._radial = [_geometric_transfer(setup, self._f_nodes, d) for d in self._d_nodes]
            self.haze_first, self.haze_otfs = _assemble_haze_table(setup, plan, max_offset, self._d_nodes,
                                                                   np.array(self._radial))
        else:
            self._builder = OtfBuilder(setup, defocus_um, profiles, mirrored=False,  # compact_otfs folds it
                                       half_rows=True)

    @property
    def done(self) -> bool:
        return self.haze_otfs is not None

    @property
    def nbytes(self) -> int:
        """Memory held (bytes), like ndarray.nbytes (the image cache counts shared optics once)."""
        near = self._builder.otfs if self._builder is not None else self.near_otfs
        return sum(a.nbytes for a in (near, self.haze_otfs) if a is not None)

    def advance(self, time_budget_ms: float = math.inf, wanted=None, only_wanted: bool = False) -> bool:
        """Compute for up to `time_budget_ms` (at least one step); True when done.
        (`wanted` and `only_wanted` are accepted for imaging.OtfBuilder's interface:
        every image needs all near OTFs, so there is no partial window.)"""
        deadline_s = time.perf_counter() + time_budget_ms / 1000.0
        if self._builder is not None:
            if not self._builder.advance(time_budget_ms):
                return False
            self.near_otfs = SlabImager.compact_otfs(self._builder.otfs, self._top)
            self._builder = None
        while len(self._radial) < self._d_nodes.size:
            if self._radial and time.perf_counter() >= deadline_s:
                return False
            self._radial.extend(self._next_haze_nodes())
        if self.haze_otfs is None:
            self.haze_first, self.haze_otfs = _assemble_haze_table(
                self.setup, self.plan, self.max_offset, self._d_nodes, np.array(self._radial))
        return True


    def _next_haze_nodes(self) -> list[np.ndarray]:
        """Radial haze OTFs of the next defocus node, or of the next DIFFRACTION_NODE_BATCH nodes still in
        the diffraction regime at once (one shared integral: several times faster than one by one)."""
        s, first = self.setup, len(self._radial)
        batch = []
        while (first + len(batch) < self._d_nodes.size and len(batch) < DIFFRACTION_NODE_BATCH
               and defocus_waves(s, self._d_nodes[first + len(batch)]) < GEOMETRIC_WAVES):
            batch.append(self._d_nodes[first + len(batch)])
        if not batch:
            return [haze_transfer(s, self._f_nodes, self._d_nodes[first])]
        return list(_diffraction_transfers(s, self._f_nodes, np.array(batch)))


def _pack(spectra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """complex64 plane spectra (planes, rows, cols) -> (float16 pairs scaled per plane, scales)."""
    pairs = np.ascontiguousarray(spectra, dtype=np.complex64).view(np.float32)
    scales = (np.maximum(np.abs(pairs).max(axis=(1, 2)), 1e-30) / HALF_FLOAT_PEAK).astype(np.float32)
    return (pairs / scales[:, None, None]).astype(np.float16), scales


def _unpack(packed: np.ndarray, factors: np.ndarray | float) -> np.ndarray:
    """Inverse of `_pack` for one plane (2D) or several (3D), times extra factors (e.g. weights)."""
    values = packed.astype(np.float32)
    values *= np.reshape(np.asarray(factors, dtype=np.float32), (-1, 1, 1) if packed.ndim == 3 else ())
    return values.view(np.complex64)


def _add_sub_band(total: np.ndarray, spectrum: np.ndarray, half_otf: np.ndarray) -> None:
    """total += spectrum x OTF on a band of the total: the spectrum's rows are `band` non-negative
    frequencies, then the negative ones (band_row_index), its columns `band`; the radially symmetric
    OTF (band x band) is stored for the non-negative rows only (row -k uses row k)."""
    band = half_otf.shape[0]
    negative = spectrum.shape[0] - band
    total[:band, :band] += spectrum[:band] * half_otf
    if negative:
        total[total.shape[0] - negative:, :band] += spectrum[band:] * half_otf[negative:0:-1]


def band_contrast(specimen: Specimen) -> float:
    """The OTF contrast down to which a near plane's spectrum is kept: TISSUE_BAND_CONTRAST for tissue,
    BAND_CONTRAST if the specimen holds beads or point clouds (sharp points show a looser cut)."""
    return BAND_CONTRAST if specimen.beads or specimen.clouds else TISSUE_BAND_CONTRAST


def focus_weights(specimen: Specimen):
    """How a thick specimen's frame is interpolated between its focus images (each sums hundreds of
    planes): linearly for tissue (2 images per frame instead of 4: focusing and Z-stacks ~30 % faster,
    images within 0.04 % of cubic, zebrafish / worm 63x), cubically if it holds point sources, beads or
    point clouds (one near focus changes steeply: linear would dim its peak by up to ~3 %, DESIGN §4)."""
    return cubic_weights if specimen.beads or specimen.clouds else linear_weights


class SlabImager:
    """Widefield images of a thick specimen (same use as imaging.WidefieldImager)."""

    computed_s = 0.0  # all SlabImagers' time computing focus images (VirtualMicroscope.acquire leaves it out)

    def __init__(self, setup: ImagingSetup, specimen: Specimen, plan: SlabPlan,
                 focus_range_um: tuple[float, float] | None = None,
                 stage_xy_um: tuple[float, float] = (0.0, 0.0), optics: "SlabOptics | None" = None) -> None:
        """`optics`: finished SlabOptics for this setup, plan and `haze_max_offset` (shared
        between stage positions); computed here if not given."""
        self.setup, self.plan, self.stage_xy_um = setup, plan, stage_xy_um
        self.focus_range_um, self._plane_lattice, self._focus_lattice = _lattices(setup, specimen, focus_range_um)
        half_um = setup.internal_padded_size_px // 2 * setup.internal_pixel_size_nm / 1000.0
        self._specimen = specimen.translated(-stage_xy_um[0], -stage_xy_um[1], keep_beads_within_um=half_um + 1.0)
        self._healthy, self._changes = self._specimen, None  # set_changes: the specimen without its changes
        self._exact_beads = self._beads_on_grid(half_um)
        self._focus_weights = focus_weights(specimen)
        self._near_reach = int(math.ceil(plan.reach_um / setup.z_step_um))
        size = setup.internal_padded_size_px
        self._top = band_rows(setup)
        self._band_rows = band_row_index(size, self._top)
        if optics is None:
            optics = SlabOptics(setup, plan, haze_max_offset(setup, specimen, focus_range_um))
            optics.advance()
        self.otfs = optics  # shared with other stage positions (the image cache counts it once)
        self.near_otfs = optics.near_otfs
        self._near_w = near_weight(np.arange(-self._near_reach, self._near_reach + 1) * setup.z_step_um, plan)
        self._chunks: OrderedDict[int, tuple] = OrderedDict()  # chunk -> (band, packed spectra, scales)
        self._center: int | None = None  # focus lattice position the kept chunks serve (last image or prefetch)
        self._band_contrast = band_contrast(specimen)
        self._need0 = self._step0_bands()
        self._ballistic = detected_ballistic_fraction(
            self.z_planes_um, specimen.scattering_length_um, setup.emission_wavelength_nm,
            setup.confocal and setup.confocal.excitation_wavelength_nm).astype(np.float32)
        self._glow: np.ndarray | None = None  # scattered light in the haze band, the same at every focus
        self._haze_spectra = self._coarse_spectra()
        self._haze_first, self._haze_otfs = optics.haze_first, optics.haze_otfs
        self._image_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._stack_images: dict[float, np.ndarray] = {}  # focus um -> image, a Z-stack's (keep_stack_images)
        self._work_s = 0.0  # sums time since the last finished focus image (chunk drawing not counted)
        self._image_s: deque[float] = deque(maxlen=TIMED_IMAGES)  # sums time of recent focus images
        self._draw_s: deque[float] = deque(maxlen=TIMED_IMAGES)  # time of recent chunk drawings
        self._drawn_s = 0.0  # time of all chunk drawings (subtracted from the sums time)
        self._partial: tuple[int, np.ndarray, int] | None = None  # (k, near sum so far, planes added): prefetch
        self._depth: tuple[np.ndarray, float] | None = None  # (step travel waves, focal plane um per wave)
        self._steps: dict = {}  # depth step -> its depth_slab.StepWindow (the part of its window drawn here)
        self.detail_limit_mb = DEPTH_DETAIL_BUDGET_MB  # plane spectra a step's window may need (set_detail_limit)
        self.step_provider = None  # step -> (its finished SlabStepOptics,), computed now (an image at a new focus)
        self._points: PointSourceLayer | None = None  # moving point sources (points_image), made on first use

    def set_depth(self, steps_waves: np.ndarray, um_per_wave: float) -> None:
        """Depth steps (depth.py): the two steps around each focus are blended, each with its own near
        window, near OTFs and haze (depth_slab.py, DESIGN §2.2 B22d); step 0 is this imager's own optics."""
        depth = (np.asarray(steps_waves, dtype=float), float(um_per_wave))
        if self._depth is None or not (np.array_equal(depth[0], self._depth[0]) and depth[1] == self._depth[1]):
            self._depth, self._steps = depth, {}
            self._image_cache.clear()
            self._stack_images.clear()
            self._partial = None
            self._forget_point_stamps()

    def _forget_point_stamps(self, step: int | None = None) -> None:
        """A depth step's optics (all if None) changed: its point sources' PSF pieces are out of date."""
        if self._points is not None:
            self._points.forget(step)

    def attach_step(self, step: int, optics) -> None:
        """The finished optics (depth_slab.SlabStepOptics) of depth step `step` (>= 1); this imager draws
        the part of its window that fits `detail_limit_mb`."""
        self._steps[step] = self.step_window(optics)
        self._forget_point_stamps(step)

    def step_window(self, optics, limit_mb: float | None = None):
        """The part of a depth step's window (depth_slab.SlabStepOptics) this imager draws: trimmed to its
        detail limit, bands cut at its specimen's `band_contrast` (live frames and Z-stacks alike)."""
        return optics.trim(self.detail_limit_mb if limit_mb is None else limit_mb, self._band_contrast)

    def set_detail_limit(self, limit_mb: float) -> None:
        """Memory the plane spectra of one depth step's window may take here (the microscope's share per dye
        of DEPTH_DETAIL_BUDGET_MB); attached steps are trimmed again."""
        if limit_mb != self.detail_limit_mb:
            self.detail_limit_mb = limit_mb
            self._steps = {step: self.step_window(w.optics, limit_mb) for step, w in self._steps.items()}
            self._image_cache.clear()
            self._stack_images.clear()
            self._partial = None
            self._forget_point_stamps()

    @property
    def depth_detail_lost(self) -> float:
        """Largest fine-detail contrast (beyond the coarse grid's resolution) of planes that attached depth
        steps gave to the haze to stay within `detail_limit_mb` (0: none; depth_slab notes). The app shows
        it when it exceeds OUT_OF_BAND_CONTRAST."""
        return max((w.detail_lost for w in self._steps.values()), default=0.0)

    def keep_steps(self, steps: set[int]) -> None:
        """Forget the near OTFs of all other depth steps."""
        for step in [s for s in self._steps if s not in steps]:
            del self._steps[step]
            self._forget_point_stamps(step)

    def has_step(self, step: int) -> bool:
        return step in self._steps

    def steps_at(self, z_focus_um: float) -> set[int]:
        """Depth steps an image at this focus needs (its lattice neighbours, see `image_at`)."""
        first, weights = self._focus_weights(z_focus_um / self.setup.z_step_um)
        return {step for k in range(first, first + len(weights)) for step, _ in self._pairs(k)}

    def _pairs(self, k: int) -> list[tuple[int, float]]:
        if self._depth is None:
            return [(0, 1.0)]
        steps_waves, um_per_wave = self._depth
        return blend(steps_waves, max(k * self.setup.z_step_um, 0.0) / um_per_wave)

    def _has_steps(self, k: int) -> bool:
        return all(step == 0 or step in self._steps for step, _ in self._pairs(k))

    def _step_window(self, step: int) -> tuple[int, np.ndarray, np.ndarray]:
        """(first plane offset, near weights, bands) of one depth step's near window."""
        if step == 0:
            return -self._near_reach, self._near_w, self._need0
        window = self._steps[step]
        return window.first_offset, window.weights, window.bands

    def _offset_bands(self, pairs: list[tuple[int, float]]) -> tuple[int, np.ndarray]:
        """(first offset, band of every near plane offset from there; 0 = not near) for these depth steps."""
        windows = [self._step_window(step) for step, _ in pairs]
        first = min(w[0] for w in windows)
        bands = np.zeros(max(w[0] + w[1].size for w in windows) - first, dtype=int)
        for start, weights, need in windows:
            part = slice(start - first, start - first + weights.size)
            bands[part] = np.maximum(bands[part], np.where(weights > 0, need, 0))
        return first, bands

    def _blended_near_otf(self, pairs: list[tuple[int, float]], m: int, band: int) -> np.ndarray:
        """Near OTF (half band, band x band) for plane offset m: sum over the depth steps in `pairs` of
        step weight x the step's near weight x its OTF (the radial ones summed first, then spread over the
        band once: the spreading is linear)."""
        total, radial, expander = None, None, None
        for step, weight in pairs:
            start, weights, _ = self._step_window(step)
            w = weight * weights[m - start] if 0 <= m - start < weights.size else 0.0
            if w > 0 and step == 0:
                total = w * self._near_otf(m)[:band, :band]
            elif w > 0:
                optics = self._steps[step].optics
                row = w * optics.near_radial[m - optics.first_offset]
                radial, expander = (row if radial is None else radial + row), optics.expander
        if radial is not None:
            spread = expander.expand(radial, band)
            total = spread if total is None else total + spread
        return total.astype(np.float32, copy=False)

    def _step0_bands(self) -> np.ndarray:
        """Band each near plane of step 0 needs (offsets -reach..reach): up to the last frequency where
        its OTF reaches `band_contrast` (plus 2 bins)."""
        bands = np.empty(2 * self._near_reach + 1, dtype=int)
        for i, m in enumerate(range(-self._near_reach, self._near_reach + 1)):
            strong = np.flatnonzero(np.abs(self._near_otf(m)[0]) >= self._band_contrast)
            bands[i] = min(int(strong[-1]) + 3 if strong.size else 1, self._top)
        return bands

    @staticmethod
    def compact_otfs(otfs: np.ndarray, top: int) -> np.ndarray:
        """Near OTFs (offsets -M..M, full rfft2 grid) -> the stored part: non-negative rows of
        the band, and offsets 0..M only if -dz and +dz are equal (no immersion aberration)."""
        if np.array_equal(otfs, otfs[::-1]):
            otfs = otfs[otfs.shape[0] // 2:]
        return np.ascontiguousarray(otfs[:, :top, :top])

    def _near_otf(self, m: int) -> np.ndarray:
        """Stored near OTF for plane offset m (-reach..reach)."""
        if self.near_otfs.shape[0] == self._near_reach + 1:
            return self.near_otfs[abs(m)]
        return self.near_otfs[m + self._near_reach]

    @staticmethod
    def near_defocus_um(setup: ImagingSetup, plan: SlabPlan) -> np.ndarray:
        """Defocus of every exact OTF the near slab needs (plane minus focus)."""
        reach = int(math.ceil(plan.reach_um / setup.z_step_um))
        return np.arange(-reach, reach + 1) * setup.z_step_um

    @property
    def z_planes_um(self) -> np.ndarray:
        return self._plane_lattice * self.setup.z_step_um

    @property
    def own_memory_mb(self) -> float:
        """Memory of the specimen data and cached images (the optics excluded: they may be shared)."""
        arrays = [*self._haze_spectra, *(a for chunk in self._chunks.values() for a in chunk[1:]),
                  *self._image_cache.values(), *self._stack_images.values()]
        return sum(a.nbytes for a in arrays) / 1e6

    @property
    def memory_mb(self) -> float:
        return self.own_memory_mb + self.otfs.nbytes / 1e6

    cache_memory_mb = memory_mb

    def points_image(self, positions_um: np.ndarray, amounts: np.ndarray, z_focus_um: float) -> np.ndarray:
        """Image (camera pixels) of point sources with this imager's optics, as
        imaging.WidefieldImager.points_image: each plane offset's PSF is its near OTF x near weight plus
        its haze OTF x (1 - near weight), summed over the depth steps (thin living specimens: no
        scattering). Call `image_at` at this focus first."""
        s = self.setup
        if self._points is None:
            camera = CameraGrid(s.subpixels_per_axis, s.padding_px, s.image_size_px, s.line_scan,
                                steps=SUBPIXEL_STEPS if s.exact_beads else 1)  # quick previews: nearest pixel
            self._points = PointSourceLayer(s.internal_padded_size_px, camera)
        points = grid_points(s, self._plane_lattice, self.stage_xy_um, positions_um, amounts)
        focus = focus_terms(z_focus_um / s.z_step_um, self._focus_weights)
        key = tuple((k, v, tuple(self._pairs(k))) for k, v in focus)
        return self._points.draw(points, lambda p: [(v * w, self._points.stamps(
            (step, id(self._steps.get(step)), p - k), lambda step=step, m=p - k: self._point_otf(step, m)))
            for k, v in focus for step, w in self._pairs(k)], key)

    def _point_otf(self, step: int, m: int) -> np.ndarray:
        """OTF (whole rfft2 grid) of a plane m z steps from focus in one depth step: near + haze parts."""
        size = self.setup.internal_padded_size_px
        full = np.zeros((size, size // 2 + 1), dtype=np.complex64)
        start, weights, _ = self._step_window(step)
        if 0 <= m - start < weights.size and weights[m - start] > 0:
            add_half_band(full, self._blended_near_otf([(step, 1.0)], m, self._top))
        defocus_um = np.array([m * self.setup.z_step_um])
        near = near_weight(defocus_um, self.plan) if step == 0 else self._steps[step].weight(defocus_um)
        if near[0] < 1.0:
            add_half_band(full, (1.0 - float(near[0])) * self._step_haze_otfs(step, np.array([m]))[0])
        return full

    def set_changes(self, changes) -> None:
        """Material added on top of the specimen (a signed PointCloud in specimen coordinates, or None),
        e.g. the stress signs of living cells under a water lens (imaging.WidefieldImager.set_changes).

        Replaces the previous changes. The image is linear in the specimen, so only the difference (point
        clouds, quick to draw) is added to the plane spectra drawn so far (near chunks, coarse haze and its
        glow); chunks drawn later draw the changed specimen. The optics stay.
        """
        if changes is self._changes:
            return
        parts = [c for c in (changes,) if c is not None]
        if self._changes is not None:
            old = self._changes
            parts.append(PointCloud(old.positions_um, -old.fluorophores, old.label))
        delta = self._moved(Specimen("changes", clouds=tuple(parts)))
        self._changes = changes
        self._specimen = self._healthy if changes is None else replace(
            self._healthy, clouds=self._healthy.clouds + self._moved(Specimen("changes", clouds=(changes,))).clouds)
        if not any(len(c.fluorophores) for c in delta.clouds):
            return
        for index, (band, packed, scales) in list(self._chunks.items()):
            total = _unpack(packed, scales) + self._chunk_spectra(delta, index, band, exact_beads=False)
            self._chunks[index] = (band, *_pack(total))
        haze, extra = self._haze_spectra, self._coarse_spectra(delta)
        self._haze_spectra = _pack(_unpack(*haze) + _unpack(*extra))
        self._image_cache.clear()
        self._stack_images.clear()
        self._partial = None

    def _moved(self, specimen: Specimen) -> Specimen:
        """A specimen (specimen coordinates) as this imager holds it: relative to its stage position."""
        half_um = self.setup.internal_padded_size_px // 2 * self.setup.internal_pixel_size_nm / 1000.0
        return specimen.translated(-self.stage_xy_um[0], -self.stage_xy_um[1], keep_beads_within_um=half_um + 1.0)

    def _beads_on_grid(self, half_um: float) -> list:
        """Beads placed exactly in Fourier space (few beads), as in imaging.py; [] if drawn on the grid."""
        beads = [b for b in self._specimen.beads if max(abs(b.position_um[0]), abs(b.position_um[1])) < half_um]
        return beads if self.setup.exact_beads and len(beads) <= EXACT_BEAD_LIMIT else []

    def _coarse_spectra(self, specimen: Specimen | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Coarse-grid spectra of every plane (the haze source), in the fine grid's frequency rows.

        A coarse pixel centered on every q-th fine pixel would cover a window shifted by
        (q - 1) / 2 fine pixels; so the specimen is drawn shifted by that much (the
        coarse pixels then cover exactly the fine grid's area) and shifted back in
        Fourier space (shift theorem, exact). Drawn COARSE_BLOCK_PLANES planes at a time and
        transformed in single precision, which keeps the temporary arrays small (a deep
        specimen has ~60 planes at 10x). `specimen`: another specimen than this imager's (set_changes);
        its scattered light is added to the glow.
        """
        s, q = self.setup, self.plan.coarse_factor
        coarse, pixel_um, dz_um = s.internal_padded_size_px // q, s.internal_pixel_size_nm / 1000.0, s.z_step_um
        shift_um = (q - 1) / 2 * pixel_um
        shifted = (self._specimen if specimen is None else specimen).translated(-shift_um, -shift_um)
        fy, fx = sfft.fftfreq(coarse, q * pixel_um), sfft.rfftfreq(coarse, q * pixel_um)
        phase = np.outer(np.exp(-2j * np.pi * fy * shift_um), np.exp(-2j * np.pi * fx * shift_um))
        top = haze_band(s, self.plan)  # keep the band only (Nyquist row and column dropped: ambiguous)
        rows = band_row_index(coarse, top)
        f2 = fy[rows, None] ** 2 + fx[None, :top] ** 2
        packed, scales = [], []
        for start in range(0, len(self.z_planes_um), COARSE_BLOCK_PLANES):
            planes_um = self.z_planes_um[start:start + COARSE_BLOCK_PLANES]
            part = shifted.within_z(planes_um[0] - 2 * dz_um, planes_um[-1] + 2 * dz_um)
            spectra = sfft.rfft2(rasterize(part, s.internal_pixel_size_nm * q, coarse, planes_um))
            band = spectra[:, rows, :top] * phase[rows, :top].astype(np.complex64)
            ballistic = self._ballistic[start:start + COARSE_BLOCK_PLANES]
            weights = glow_weights(s, ballistic)  # scattered light: the glow (depth.py); a point scan rejects it
            if np.any(weights > 0.0):
                if self._glow is None:
                    self._glow = np.zeros(band.shape[1:], dtype=np.complex64)
                add_scattered_glow(self._glow, band, weights, planes_um, f2)
            band *= ballistic[:, None, None]
            pairs, factors = _pack(band)
            packed.append(pairs)
            scales.append(factors)
        return np.concatenate(packed), np.concatenate(scales)

    def _chunk(self, index: int, band: int) -> tuple[int, np.ndarray, np.ndarray]:
        """(band, packed spectra, scales) of planes index*CHUNK_PLANES ... (+CHUNK_PLANES): fine spectra of
        at least `band` non-negative frequencies, drawn on first use (again if a wider band is needed)."""
        if index in self._chunks and self._chunks[index][0] >= band:
            self._chunks.move_to_end(index)
            return self._chunks[index]
        if index in self._chunks:  # widened: leave room for the next few focus steps
            band = min(self._top, max(band, int(math.ceil(self._chunks[index][0] * CHUNK_BAND_GROWTH))))
        start_s = time.perf_counter()
        self._chunks[index] = (band, *_pack(self._chunk_spectra(self._specimen, index, band, bool(self._exact_beads))))
        self._draw_s.append(time.perf_counter() - start_s)
        self._drawn_s += self._draw_s[-1]
        self._chunks.move_to_end(index)
        self._evict_chunks(keep=index)
        return self._chunks[index]

    def _chunk_spectra(self, specimen: Specimen, index: int, band: int, exact_beads: bool) -> np.ndarray:
        """Band-limited fine spectra (complex) of a chunk's planes of `specimen`, times the ballistic
        fraction (the glow is in the haze); with `exact_beads` this imager's beads are placed exactly."""
        s, dz_um = self.setup, self.setup.z_step_um
        planes_um = self.z_planes_um[index * CHUNK_PLANES:(index + 1) * CHUNK_PLANES]
        ballistic = self._ballistic[index * CHUNK_PLANES:(index + 1) * CHUNK_PLANES]
        q = self._near_coarse_factor(band)
        if q > 1:
            spectra = self._coarse_chunk(specimen, planes_um, band, q)
            if exact_beads:
                self._add_exact_beads(spectra, index * CHUNK_PLANES, q)
            return spectra * ballistic[:, None, None]
        part = specimen.within_z(planes_um[0] - 2 * dz_um, planes_um[-1] + 2 * dz_um)
        volume = rasterize(part, s.internal_pixel_size_nm, s.internal_padded_size_px, planes_um,
                           include_beads=not self._exact_beads)
        spectra = sfft.rfft2(volume)
        if exact_beads:
            self._add_exact_beads(spectra, index * CHUNK_PLANES)
        rows = band_row_index(s.internal_padded_size_px, band)
        return spectra[:, rows, :band] * ballistic[:, None, None]

    def _near_coarse_factor(self, band: int) -> int:
        """The coarsest grid factor q whose Nyquist frequency keeps `band` within NEAR_COARSE_BAND_FRACTION
        of it (1: draw on the fine grid). Tissue only: drawn coarsely, beads and point clouds alias (a deep
        bead-block view was up to 2.8 % of the peak off)."""
        if NEAR_COARSE_BAND_FRACTION is None or self._band_contrast == BAND_CONTRAST:
            return 1
        size = self.setup.internal_padded_size_px
        fits = [q for q in _coarse_factors(size) if band <= NEAR_COARSE_BAND_FRACTION * (size // q) // 2]
        return max(fits, default=1)

    def _coarse_chunk(self, specimen: Specimen, planes_um: np.ndarray, band: int, q: int) -> np.ndarray:
        """Band spectra of these planes drawn on the grid q times coarser (in the fine grid's band rows):
        shifted by (q - 1) / 2 fine pixels and shifted back in Fourier space, as `_coarse_spectra`."""
        s, dz_um = self.setup, self.setup.z_step_um
        coarse, pixel_um = s.internal_padded_size_px // q, s.internal_pixel_size_nm / 1000.0
        shift_um = (q - 1) / 2 * pixel_um
        part = specimen.within_z(planes_um[0] - 2 * dz_um, planes_um[-1] + 2 * dz_um).translated(-shift_um, -shift_um)
        rows = band_row_index(coarse, band)
        fy, fx = sfft.fftfreq(coarse, q * pixel_um)[rows], sfft.rfftfreq(coarse, q * pixel_um)[:band]
        phase = np.outer(np.exp(-2j * np.pi * fy * shift_um), np.exp(-2j * np.pi * fx * shift_um)).astype(np.complex64)
        volume = rasterize(part, s.internal_pixel_size_nm * q, coarse, planes_um, include_beads=not self._exact_beads)
        return sfft.rfft2(volume)[:, rows, :band] * phase

    def _chunks_for(self, k: int) -> dict[int, int]:
        """Plane chunks (and the band each needs) of the image at focus lattice position k."""
        first, bands = self._offset_bands(self._pairs(k))
        planes = k + first + np.arange(bands.size) - int(self._plane_lattice[0])
        use = (bands > 0) & (planes >= 0) & (planes < self._plane_lattice.size)
        needed: dict[int, int] = {}
        for chunk, band in zip(planes[use] // CHUNK_PLANES, bands[use]):
            needed[int(chunk)] = max(needed.get(int(chunk), 0), int(band))
        return needed

    def _required_chunks(self) -> dict[int, int]:
        """Chunks (and bands) of every focus position within PREFETCH_REACH of the current one."""
        required: dict[int, int] = {}
        if self._center is None:
            return required
        for k in range(self._center - PREFETCH_REACH, self._center + PREFETCH_REACH + 1):
            if self._has_steps(k):
                for chunk, band in self._chunks_for(k).items():
                    required[chunk] = max(required.get(chunk, 0), band)
        return required

    def _evict_chunks(self, keep: int) -> None:
        """Drop least recently used chunks that no focus near the current one needs, while the chunks
        hold more than those near focus positions need (plus one chunk of the full band)."""
        required = self._required_chunks()
        size = self.setup.internal_padded_size_px
        budget = sum(band_row_index(size, b).size * b * 4 * CHUNK_PLANES for b in required.values())
        budget += self._band_rows.size * self._top * 4 * CHUNK_PLANES
        total = sum(chunk[1].nbytes for chunk in self._chunks.values())
        for index in [i for i in self._chunks if i not in required and i != keep]:
            if total <= budget:
                break
            total -= self._chunks.pop(index)[1].nbytes

    def _add_exact_beads(self, spectra: np.ndarray, first_plane: int, q: int = 1) -> None:
        """Beads at exact sub-pixel positions, shared between planes with cubic weights. `q`: the spectra are
        a band of a grid q times coarser (`_coarse_chunk`)."""
        weights = np.zeros((len(self._exact_beads), spectra.shape[0]))
        for i, bead in enumerate(self._exact_beads):
            first, w = cubic_weights(bead.position_um[2] / self.setup.z_step_um - self._plane_lattice[0])
            for plane, value in zip(range(first, first + len(w)), w):
                if 0 <= plane - first_plane < spectra.shape[0]:
                    weights[i, plane - first_plane] = value
        if q == 1:
            add_bead_spectra(spectra, self._exact_beads, weights, self.setup.internal_pixel_size_nm)
            return
        coarse = self.setup.internal_padded_size_px // q
        full = np.zeros((spectra.shape[0], coarse, coarse // 2 + 1), dtype=np.complex64)
        add_bead_spectra(full, self._exact_beads, weights, self.setup.internal_pixel_size_nm * q)
        spectra += full[:, band_row_index(coarse, spectra.shape[2]), :spectra.shape[2]]

    def _plane_spectrum(self, plane: int, band: int) -> np.ndarray:
        """Fine spectrum of one plane for `band` non-negative frequencies (rows `band_row_index`, columns up
        to `band`)."""
        stored, packed, scales = self._chunk(plane // CHUNK_PLANES, band)
        values = packed[plane % CHUNK_PLANES]
        if band < stored:
            negative = band_row_index(self.setup.internal_padded_size_px, band).size - band
            values = np.concatenate([values[:band, :2 * band], values[values.shape[0] - negative:, :2 * band]])
        return _unpack(values, scales[plane % CHUNK_PLANES])

    def _near_part(self, k: int, max_planes: int | None = None) -> np.ndarray | None:
        """Sum over the near planes of plane spectrum x weight x exact OTF, for focus lattice
        position k (band only: rows `_band_rows`, columns up to `_top`). With `max_planes`, only that
        many more planes are added (a deep window has hundreds): None until the sum is complete."""
        if self._partial is None or self._partial[0] != k:
            self._partial = (k, np.zeros((self._band_rows.size, self._top), dtype=np.complex64), 0)
        _, spectrum, done = self._partial
        first_plane = int(self._plane_lattice[0])
        pairs = self._pairs(k)
        first, bands = self._offset_bands(pairs)
        planes = k + first + np.arange(bands.size) - first_plane
        todo = np.flatnonzero((bands > 0) & (planes >= 0) & (planes < self._plane_lattice.size))[done:]
        for i in todo[:max_planes]:
            band = int(bands[i])
            _add_sub_band(spectrum, self._plane_spectrum(int(planes[i]), band),
                          self._blended_near_otf(pairs, first + int(i), band))
        if max_planes is not None and todo.size > max_planes:
            self._partial = (k, spectrum, done + max_planes)
            return None
        self._partial = None
        return spectrum

    def _haze_part(self, k: int) -> np.ndarray:
        """Coarse sum over all planes of plane spectrum x (1 - near weight) x haze OTF, for focus lattice
        position k."""
        return self.haze_mix([(k, 1.0)])

    def haze_mix(self, focus: list[tuple[int, float]], steps: dict | None = None) -> np.ndarray:
        """The haze part of a blend of focus lattice positions [(k, weight)]: the sum over all planes of
        plane spectrum x (1 - near weight) x haze OTF, each position's depth steps blended as `_pairs`
        (in blocks of planes, so only a block is unpacked at a time). `steps`: the depth-step windows to
        use (default: those attached)."""
        steps = self._steps if steps is None else steps
        terms = []  # (plane offsets, step, weight per plane)
        for k, focus_weight in focus:
            offsets = self._plane_lattice - k
            defocus_um = offsets * self.setup.z_step_um
            for step, weight in self._pairs(k):
                near = near_weight(defocus_um, self.plan) if step == 0 else steps[step].weight(defocus_um)
                terms.append((offsets, step, focus_weight * weight * (1.0 - near)))
        use = np.flatnonzero(sum(w for _, _, w in terms) > 0)
        packed, scales = self._haze_spectra
        top = (packed.shape[1] + 1) // 2  # band rows: 0..top-1, then -(top-1)..-1 (see haze_band)
        total = np.zeros((2 * top - 1, top), dtype=np.complex64)
        for start in range(0, use.size, 64):
            block = use[start:start + 64]
            spectra = _unpack(packed[block], scales[block])
            otfs = sum(self._step_haze_otfs(step, offsets[block], steps) * w[block, None, None].astype(np.float32)
                       for offsets, step, w in terms)
            total[:top] += np.einsum("jab,jab->ab", spectra[:, :top], otfs[:, :top])
            total[top:] += np.einsum("jab,jab->ab", spectra[:, top:], otfs[:, top - 1:0:-1])
        return total

    def _step_haze_otfs(self, step: int, offsets: np.ndarray, steps: dict | None = None) -> np.ndarray:
        """Coarse haze OTFs of one depth step for these plane offsets (step 0: by |offset|, from its table)."""
        if step == 0:
            return self._haze_otfs[np.maximum(np.abs(offsets) - self._haze_first, 0)]
        return (self._steps if steps is None else steps)[step].optics.haze_otfs(offsets)

    def _image_at_lattice(self, k: int, max_planes: int | None = None) -> np.ndarray | None:
        """Image with focus exactly on lattice position k (memoized, least recently used dropped). With
        `max_planes` (prefetch): at most that many near planes are added now; None until the image is done."""
        if k in self._image_cache:
            self._image_cache.move_to_end(k)
            return self._image_cache[k]
        start_s, drawn_s = time.perf_counter(), self._drawn_s
        image = self._compute_at_lattice(k, max_planes)
        elapsed_s = time.perf_counter() - start_s
        SlabImager.computed_s += elapsed_s
        self._work_s += elapsed_s - (self._drawn_s - drawn_s)
        if image is not None:
            self._image_s.append(self._work_s)
            self._work_s = 0.0
        return image

    def stack_seconds(self, focus_um: list[float], sums_per_image: float) -> float | None:
        """Rough time to sum these focus images in one pass (stack_sums.py), from this imager's recent work
        (measured where the simulator runs: in the browser, the browser's speed): per image `sums_per_image`
        x the median sums time of a recent focus image, plus each chunk the stack spans drawn once (the
        window at the last focus plus the stack's range) x the median drawing time. None before any image
        was computed here."""
        if not self._image_s or self._center is None or not self._has_steps(self._center):
            return None
        span = int(round((max(focus_um) - min(focus_um)) / self.setup.z_step_um))
        chunks = len(self._chunks_for(self._center)) + span / CHUNK_PLANES
        draw_s = float(np.median(self._draw_s)) if self._draw_s else 0.0
        return len(focus_um) * sums_per_image * float(np.median(self._image_s)) + chunks * draw_s

    def _compute_at_lattice(self, k: int, max_planes: int | None) -> np.ndarray | None:
        """The work of `_image_at_lattice` for an image not in the cache."""
        self._center = k
        for step, _ in self._pairs(k):
            if step and step not in self._steps and self.step_provider is not None:
                self.attach_step(step, *self.step_provider(step))
        if not self._has_steps(k):
            raise RuntimeError(f"depth-step optics for focus lattice position {k} are not attached yet")
        near = self._near_part(k, max_planes)
        if near is None:
            return None
        self._image_cache[k] = self.finished_image(near, self._haze_part(k))
        while len(self._image_cache) > IMAGE_CACHE_SIZE:
            self._image_cache.popitem(last=False)
        return self._image_cache[k]

    def keep_stack_images(self, images: dict[float, np.ndarray]) -> None:
        """Images of a Z-stack's focus positions, summed in one pass (stack_sums.StackSums): `image_at`
        returns them until `drop_stack_images`, or until the specimen, depth steps or detail limit change."""
        self._stack_images.update(images)

    def drop_stack_images(self) -> None:
        self._stack_images.clear()

    def has_stack_image(self, z_focus_um: float) -> bool:
        return z_focus_um in self._stack_images

    def finished_image(self, near: np.ndarray, haze: np.ndarray) -> np.ndarray:
        """Camera image (float32) of a focus from its near sum (band rows `_band_rows`, columns up to `_top`)
        and haze sum (`haze_band`): both placed in one spectrum with the scattered glow (the same at every
        focus, so it needs focus weights summing to 1), the sub-pixel ramp, then one inverse FFT."""
        s = self.setup
        size = s.internal_padded_size_px
        spectrum = np.zeros((size, size // 2 + 1), dtype=np.complex64)
        spectrum[self._band_rows, :self._top] = near
        top = haze_band(s, self.plan)
        spectrum[band_row_index(size, top), :top] += haze if self._glow is None else haze + self._glow
        if s.subpixels_per_axis > 1:
            spectrum *= _subpixel_alignment_ramp(size, s.subpixels_per_axis)
        padded = sfft.irfft2(spectrum, s=(size, size))
        sub, n, start = s.subpixels_per_axis, s.image_size_px, s.padding_px * s.subpixels_per_axis
        crop = padded[start:start + n * sub, start:start + n * sub]
        return to_camera_pixels(crop, n, sub, s.line_scan).astype(np.float32)

    def ready_at(self, z_focus_um: float) -> bool:
        """True if the image at this focus needs no new computation."""
        if z_focus_um in self._stack_images:
            return True
        first, weights = self._focus_weights(z_focus_um / self.setup.z_step_um)
        return all(first + i in self._image_cache for i in range(len(weights)))

    def prefetch(self, near_um: float, max_planes: int = 1) -> int:
        """Short steps of work toward the focus images within PREFETCH_REACH positions of
        `near_um`, nearest first: each step draws one missing plane chunk or adds up to
        PREFETCH_PIECE_PLANES near planes of one image (~0.1-0.2 s; a deep depth step's window has
        hundreds). Returns the steps done (0 = nothing left near this focus)."""
        center = near_um / self.setup.z_step_um
        self._center = int(round(center))
        lattice = [int(k) for k in self._focus_lattice
                   if abs(k - center) <= PREFETCH_REACH and self._has_steps(int(k))]
        missing = sorted((k for k in lattice if k not in self._image_cache), key=lambda k: abs(k - center))
        steps = 0
        while missing and steps < max_planes:
            chunk = self._missing_chunk(missing[0])
            if chunk is None:
                if self._image_at_lattice(missing[0], PREFETCH_PIECE_PLANES) is not None:
                    missing.pop(0)
                self._center = int(round(center))
            else:
                self._chunk(*chunk)
            steps += 1
        return steps

    def _missing_chunk(self, k: int) -> tuple[int, int] | None:
        """(chunk, band) the image at focus lattice position k needs that is not drawn yet (or too narrow)."""
        return next(((c, b) for c, b in sorted(self._chunks_for(k).items())
                     if c not in self._chunks or self._chunks[c][0] < b), None)

    def image_at(self, z_focus_um: float) -> np.ndarray:
        """Widefield image (image_size_px x image_size_px) with focus at z_focus_um
        (interpolated between the nearest lattice positions, `focus_weights`)."""
        low_um, high_um = self.focus_range_um
        if not low_um - 1e-9 <= z_focus_um <= high_um + 1e-9:
            raise ValueError(f"Focus {z_focus_um} µm outside range {low_um:.2f}..{high_um:.2f} µm")
        if z_focus_um in self._stack_images:
            return self._stack_images[z_focus_um]
        position = z_focus_um / self.setup.z_step_um
        if abs(position - round(position)) < 1e-6:
            return self._image_at_lattice(int(round(position)))
        first, weights = self._focus_weights(position)
        image = sum(w * self._image_at_lattice(first + i) for i, w in enumerate(weights))
        return np.asarray(image, dtype=np.float32)
