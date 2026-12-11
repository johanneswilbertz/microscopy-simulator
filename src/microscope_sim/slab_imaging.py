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
Both are cheap 1D integrals. They are evaluated at defocus nodes spaced
HAZE_NODE_SPACING apart (relative) and interpolated linearly in between.
The far blur can be wider than the field: it wraps around the padded grid,
i.e. the tissue around the field is assumed to look like the tissue in it.

Simplifications: the haze ignores the aberration of a wrong immersion
medium (it uses only the usable NA); depth effects inside tissue
(scattering, aberration growing with depth) are not modeled here.
"""

import math
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft
from scipy.special import j0

from .aberrations import effective_numerical_aperture
from .imaging import (
    EXACT_BEAD_LIMIT, ImagingSetup, OtfBuilder, _lattices, _subpixel_alignment_ramp,
)
from .psf import PSF_TAIL_RADII, radial_psf
from .sampling import cubic_weights
from .specimens import Specimen, add_bead_spectra, rasterize

OUT_OF_BAND_CONTRAST = 0.005  # fine-detail contrast a plane may lose when it joins the haze
MAX_COARSE_FACTOR = 20
MAX_HALF_WIDTH_UM = 40.0
HALF_WIDTH_SEARCH_STEP = 0.15  # relative step of the search for W
SLAB_RAMP_FRACTION = 0.5  # hand-over ramp width as a fraction of W
MIN_COARSE_SIZE_PX = 16
GEOMETRIC_WAVES = 16.0  # from this many waves of defocus on, the haze OTF is geometric (<= 1.7 % off)
HAZE_NODE_SPACING = 0.03  # relative spacing of the defocus nodes of the haze OTF table
HAZE_FREQUENCY_NODES = 256
CHUNK_PLANES = 8  # near planes drawn and transformed at once
EXACT_MEMORY_LIMIT_MB = 400.0  # thinner specimens keep the exact imager (imaging.py)
IMAGE_CACHE_SIZE = 48  # focus images kept (thick specimens have hundreds of focus positions)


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
    medium = setup.lens_medium or setup.objective.immersion
    return effective_numerical_aperture(setup.objective, medium), setup.objective.immersion.refractive_index


def tan_max(setup: ImagingSetup) -> float:
    """tan of the steepest collected ray, NA / sqrt(n^2 - NA^2)."""
    na, n = _usable_na_and_index(setup)
    return na / math.sqrt(n**2 - na**2)


def _near_chunks(near_planes: int) -> int:
    """Plane chunks kept: enough to cover the near window wherever it starts."""
    return math.ceil(near_planes / CHUNK_PLANES) + 1


def _memory_mb(setup: ImagingSetup, n_planes: int, plan: SlabPlan | None) -> float:
    """Memory of one dye's imager (MB): plane spectra (complex64) and OTFs (float32).

    Exact: every plane, and OTFs for every plane-focus offset (~2 per plane).
    Slab: the near OTFs, the near plane chunks, and coarse spectra and OTFs.
    """
    size = setup.internal_padded_size_px
    plane = size * (size // 2 + 1)
    if plan is None:
        return n_planes * plane * (8 + 2 * 4) / 1e6
    near = 2 * math.ceil(plan.reach_um / setup.z_step_um) + 1
    coarse = size // plan.coarse_factor
    coarse_plane = coarse * (coarse // 2 + 1)
    fine_mb = (near * 4 + _near_chunks(near) * CHUNK_PLANES * 8) * plane / 1e6
    return fine_mb + n_planes * coarse_plane * (8 + 2 * 4) / 1e6


def _coarse_factors(size: int) -> list[int]:
    """Coarse factors q that divide the grid into an even number (>= MIN_COARSE_SIZE_PX) of coarse pixels."""
    return [q for q in range(2, min(size // MIN_COARSE_SIZE_PX, MAX_COARSE_FACTOR) + 1)
            if size % q == 0 and (size // q) % 2 == 0]


def slab_half_widths(setup: ImagingSetup, max_um: float) -> dict[int, float]:
    """Smallest W (um, up to max_um) for each coarse factor q at which the exact OTF keeps less
    than OUT_OF_BAND_CONTRAST beyond the coarse grid's Nyquist frequency 1 / (2 q pixel)."""
    pixel_um = setup.internal_pixel_size_nm / 1000.0
    f = np.linspace(0.0, math.sqrt(2) * 0.5 / pixel_um, 512)
    pending, found = _coarse_factors(setup.internal_padded_size_px), {}
    d_um = setup.z_step_um
    while pending and d_um <= max_um:
        contrast = np.abs(_diffraction_transfer(setup, f, d_um) * np.sinc(f * pixel_um))
        beyond = np.maximum.accumulate(contrast[::-1])[::-1]  # max contrast at frequencies >= f
        for q in list(pending):
            if beyond[np.searchsorted(f, 0.5 / (q * pixel_um))] < OUT_OF_BAND_CONTRAST:
                found[q] = d_um
                pending.remove(q)
        d_um *= 1 + HALF_WIDTH_SEARCH_STEP
    return found


def plan_slab(setup: ImagingSetup, thickness_um: float,
              exact_limit_mb: float = EXACT_MEMORY_LIMIT_MB) -> SlabPlan | None:
    """The memory-saving split for a specimen this thick, or None: use the exact imager.

    The exact imager is kept while it needs at most `exact_limit_mb` (cell
    monolayers, bead slides). Otherwise, of the coarse factors whose slab fits
    well inside the specimen, returns the cheapest if it needs less memory.
    """
    n_planes = int(math.ceil(thickness_um / setup.z_step_um)) + 5
    best_mb = _memory_mb(setup, n_planes, None)
    best = None
    if best_mb <= exact_limit_mb:
        return None
    max_um = min(MAX_HALF_WIDTH_UM, thickness_um / (2 * (1 + SLAB_RAMP_FRACTION)))
    for q, half_width_um in slab_half_widths(setup, max_um).items():
        plan = SlabPlan(q, half_width_um, SLAB_RAMP_FRACTION * half_width_um)
        mb = _memory_mb(setup, n_planes, plan)
        if mb < best_mb:
            best, best_mb = plan, mb
    return best


def near_weight(defocus_um: np.ndarray, plan: SlabPlan) -> np.ndarray:
    """Share of a plane drawn exactly: 1 within W, a cosine ramp to 0 at W + ramp."""
    beyond = np.clip((np.abs(defocus_um) - plan.half_width_um) / plan.ramp_um, 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * beyond))


def defocus_waves(setup: ImagingSetup, defocus_um: float) -> float:
    """Peak defocus phase in waves, |dz| (n - sqrt(n^2 - NA^2)) / lambda."""
    na, n = _usable_na_and_index(setup)
    return abs(defocus_um) * (n - math.sqrt(n**2 - na**2)) / (setup.emission_wavelength_nm / 1000.0)


def _geometric_transfer(setup: ImagingSetup, f_per_um: np.ndarray, defocus_um: float) -> np.ndarray:
    """Geometric-optics OTF of the uniform pupil at this defocus (see module notes)."""
    na, n = _usable_na_and_index(setup)
    u_max = tan_max(setup)
    samples = int(64 + 8 * f_per_um.max() * abs(defocus_um) * u_max)
    u = (np.arange(samples) + 0.5) * (u_max / samples)
    weight = u / (1 + u**2) ** 2  # energy per du of the uniform pupil (normalized below)
    return j0(2 * np.pi * np.multiply.outer(f_per_um, abs(defocus_um) * u)) @ weight / weight.sum()


def _diffraction_transfer(setup: ImagingSetup, f_per_um: np.ndarray, defocus_um: float) -> np.ndarray:
    """OTF from the exact radial Debye PSF (Hankel transform), for few waves of defocus."""
    na, n = _usable_na_and_index(setup)
    wavelength_um = setup.emission_wavelength_nm / 1000.0
    step_um = wavelength_um / (8 * na)
    r_max_um = abs(defocus_um) * tan_max(setup) + PSF_TAIL_RADII * wavelength_um / na
    r_um = (np.arange(int(r_max_um / step_um)) + 0.5) * step_um
    h = radial_psf(r_um * 1000.0, np.array([defocus_um]), setup.emission_wavelength_nm, na, n)[0] * r_um
    return j0(2 * np.pi * np.multiply.outer(f_per_um, r_um)) @ h / h.sum()


def haze_transfer(setup: ImagingSetup, f_per_um: np.ndarray, defocus_um: float) -> np.ndarray:
    """Radial OTF of a far-defocused plane at radial frequencies f (1 at f = 0)."""
    if defocus_waves(setup, defocus_um) >= GEOMETRIC_WAVES:
        return _geometric_transfer(setup, f_per_um, defocus_um)
    return _diffraction_transfer(setup, f_per_um, defocus_um)


def haze_otf_table(setup: ImagingSetup, plan: SlabPlan, max_offset: int) -> tuple[int, np.ndarray]:
    """(first offset, OTFs): coarse-grid haze OTFs for plane offsets first..max_offset (|dz| = offset * dz).

    Computed at defocus nodes HAZE_NODE_SPACING apart and interpolated linearly
    (both neighbours pass 100 % of the light, so the result does too); then
    spread over the coarse frequency grid and multiplied by the fine pixel's
    integration (sinc), as the exact OTFs include it.
    """
    dz_um = setup.z_step_um
    first = int(plan.half_width_um / dz_um)
    size, pixel_um = setup.internal_padded_size_px, setup.internal_pixel_size_nm / 1000.0
    coarse = size // plan.coarse_factor
    fy, fx = np.meshgrid(sfft.fftfreq(size, pixel_um)[_coarse_rows(size, coarse)],
                         sfft.rfftfreq(size, pixel_um)[:coarse // 2 + 1], indexing="ij")
    f_grid = np.hypot(fx, fy)
    f_nodes = np.linspace(0.0, f_grid.max(), HAZE_FREQUENCY_NODES)
    low_um, high_um = max(first, 1) * dz_um, max(max_offset, first + 1) * dz_um
    d_nodes = low_um * (1 + HAZE_NODE_SPACING) ** np.arange(int(np.log(high_um / low_um) / np.log1p(HAZE_NODE_SPACING)) + 2)
    radial = np.array([haze_transfer(setup, f_nodes, d) for d in d_nodes])
    pixel = (np.sinc(fx * pixel_um) * np.sinc(fy * pixel_um)).astype(np.float32)
    offsets = np.arange(first, max_offset + 1)
    table = np.empty((offsets.size, *f_grid.shape), dtype=np.float32)
    for i, d_um in enumerate(offsets * dz_um):
        k = int(np.clip(np.searchsorted(d_nodes, d_um) - 1, 0, d_nodes.size - 2))
        t = float(np.clip((d_um - d_nodes[k]) / (d_nodes[k + 1] - d_nodes[k]), 0.0, 1.0))
        table[i] = np.interp(f_grid, f_nodes, (1 - t) * radial[k] + t * radial[k + 1]) * pixel
    return first, table


def _coarse_rows(size: int, coarse: int) -> np.ndarray:
    """Rows of the fine rfft2 spectrum holding the coarse grid's frequencies (rfft2 row order)."""
    return np.r_[0:coarse // 2, size - coarse // 2:size]


class SlabImager:
    """Widefield images of a thick specimen (same use as imaging.WidefieldImager)."""

    def __init__(self, setup: ImagingSetup, specimen: Specimen, plan: SlabPlan,
                 focus_range_um: tuple[float, float] | None = None,
                 stage_xy_um: tuple[float, float] = (0.0, 0.0), near_otfs: np.ndarray | None = None) -> None:
        """`near_otfs` (offsets -M..M, see `near_defocus_um`) may be shared between stage positions."""
        self.setup, self.plan, self.stage_xy_um = setup, plan, stage_xy_um
        self.focus_range_um, self._plane_lattice, self._focus_lattice = _lattices(setup, specimen, focus_range_um)
        half_um = setup.internal_padded_size_px // 2 * setup.internal_pixel_size_nm / 1000.0
        self._specimen = specimen.translated(-stage_xy_um[0], -stage_xy_um[1], keep_beads_within_um=half_um + 1.0)
        self._exact_beads = self._beads_on_grid(half_um)
        self._near_reach = int(math.ceil(plan.reach_um / setup.z_step_um))
        if near_otfs is None:
            builder = OtfBuilder(setup, self.near_defocus_um(setup, plan))
            builder.advance()
            near_otfs = builder.otfs
        self.near_otfs = near_otfs
        self._near_w = near_weight(np.arange(-self._near_reach, self._near_reach + 1) * setup.z_step_um, plan)
        self._chunks: OrderedDict[int, np.ndarray] = OrderedDict()
        self._max_chunks = _near_chunks(2 * self._near_reach + 1)
        self._haze_spectra = self._coarse_spectra()
        span = int(self._plane_lattice[-1] - self._plane_lattice[0]) + int(self._focus_lattice[-1] - self._focus_lattice[0])
        self._haze_first, self._haze_otfs = haze_otf_table(setup, plan, span + 1)
        self._image_cache: OrderedDict[int, np.ndarray] = OrderedDict()

    @staticmethod
    def near_defocus_um(setup: ImagingSetup, plan: SlabPlan) -> np.ndarray:
        """Defocus of every exact OTF the near slab needs (plane minus focus)."""
        reach = int(math.ceil(plan.reach_um / setup.z_step_um))
        return np.arange(-reach, reach + 1) * setup.z_step_um

    @property
    def z_planes_um(self) -> np.ndarray:
        return self._plane_lattice * self.setup.z_step_um

    @property
    def memory_mb(self) -> float:
        arrays = [self.near_otfs, self._haze_spectra, self._haze_otfs, *self._chunks.values(),
                  *self._image_cache.values()]
        return sum(a.nbytes for a in arrays) / 1e6

    def _beads_on_grid(self, half_um: float) -> list:
        """Beads placed exactly in Fourier space (few beads), as in imaging.py; [] if drawn on the grid."""
        beads = [b for b in self._specimen.beads if max(abs(b.position_um[0]), abs(b.position_um[1])) < half_um]
        return beads if len(beads) <= EXACT_BEAD_LIMIT else []

    def _coarse_spectra(self) -> np.ndarray:
        """Coarse-grid spectra of every plane (the haze source), in the fine grid's frequency rows.

        A coarse pixel centered on every q-th fine pixel would cover a window shifted by
        (q - 1) / 2 fine pixels; so the specimen is drawn shifted by that much (the
        coarse pixels then cover exactly the fine grid's area) and shifted back in
        Fourier space (shift theorem, exact).
        """
        s, q = self.setup, self.plan.coarse_factor
        size, coarse, pixel_um = s.internal_padded_size_px, s.internal_padded_size_px // q, s.internal_pixel_size_nm / 1000.0
        shift_um = (q - 1) / 2 * pixel_um
        volume = rasterize(self._specimen.translated(-shift_um, -shift_um), s.internal_pixel_size_nm * q, coarse,
                           self.z_planes_um)
        fy, fx = sfft.fftfreq(coarse, q * pixel_um), sfft.rfftfreq(coarse, q * pixel_um)
        spectra = sfft.rfft2(volume) * np.outer(np.exp(-2j * np.pi * fy * shift_um), np.exp(-2j * np.pi * fx * shift_um))
        spectra = spectra.astype(np.complex64)  # rows already in the order of _coarse_rows
        spectra[:, coarse // 2, :] = 0.0  # coarse Nyquist row and column: ambiguous, and dark at this blur
        spectra[:, :, coarse // 2] = 0.0
        return spectra

    def _chunk(self, index: int) -> np.ndarray:
        """Fine spectra of planes index*CHUNK_PLANES ... (+CHUNK_PLANES), drawn on first use."""
        if index in self._chunks:
            self._chunks.move_to_end(index)
            return self._chunks[index]
        s, dz_um = self.setup, self.setup.z_step_um
        planes_um = self.z_planes_um[index * CHUNK_PLANES:(index + 1) * CHUNK_PLANES]
        part = self._specimen.within_z(planes_um[0] - 2 * dz_um, planes_um[-1] + 2 * dz_um)
        volume = rasterize(part, s.internal_pixel_size_nm, s.internal_padded_size_px, planes_um,
                           include_beads=not self._exact_beads)
        spectra = sfft.rfft2(volume)
        if self._exact_beads:
            self._add_exact_beads(spectra, index * CHUNK_PLANES)
        self._chunks[index] = spectra
        while len(self._chunks) > self._max_chunks:
            self._chunks.popitem(last=False)
        return spectra

    def _add_exact_beads(self, spectra: np.ndarray, first_plane: int) -> None:
        """Beads at exact sub-pixel positions, shared between planes with cubic weights."""
        weights = np.zeros((len(self._exact_beads), spectra.shape[0]))
        for i, bead in enumerate(self._exact_beads):
            first, w = cubic_weights(bead.position_um[2] / self.setup.z_step_um - self._plane_lattice[0])
            for plane, value in zip(range(first, first + len(w)), w):
                if 0 <= plane - first_plane < spectra.shape[0]:
                    weights[i, plane - first_plane] = value
        add_bead_spectra(spectra, self._exact_beads, weights, self.setup.internal_pixel_size_nm)

    def _plane_spectrum(self, plane: int) -> np.ndarray:
        return self._chunk(plane // CHUNK_PLANES)[plane % CHUNK_PLANES]

    def _near_part(self, k: int) -> np.ndarray:
        """Sum over the near planes of plane spectrum x weight x exact OTF, for focus lattice position k."""
        size = self.setup.internal_padded_size_px
        spectrum = np.zeros((size, size // 2 + 1), dtype=np.complex64)
        first_plane = int(self._plane_lattice[0])
        for m in range(-self._near_reach, self._near_reach + 1):
            plane = k + m - first_plane
            if 0 <= plane < self._plane_lattice.size:
                otf = self.near_otfs[m + self._near_reach]
                spectrum += np.float32(self._near_w[m + self._near_reach]) * self._plane_spectrum(plane) * otf
        return spectrum

    def _haze_part(self, k: int) -> np.ndarray:
        """Coarse sum over all planes of plane spectrum x (1 - near weight) x haze OTF."""
        offsets = self._plane_lattice - k
        weights = 1.0 - near_weight(offsets * self.setup.z_step_um, self.plan)
        use = np.flatnonzero(weights > 0)
        otfs = self._haze_otfs[np.abs(offsets[use]) - self._haze_first]
        return np.einsum("j,jab,jab->ab", weights[use].astype(np.float32), self._haze_spectra[use], otfs)

    def _image_at_lattice(self, k: int) -> np.ndarray:
        """Image with focus exactly on lattice position k (memoized, least recently used dropped)."""
        if k in self._image_cache:
            self._image_cache.move_to_end(k)
            return self._image_cache[k]
        s = self.setup
        size, coarse = s.internal_padded_size_px, s.internal_padded_size_px // self.plan.coarse_factor
        spectrum = self._near_part(k)
        spectrum[_coarse_rows(size, coarse), :coarse // 2 + 1] += self._haze_part(k)
        if s.subpixels_per_axis > 1:
            spectrum *= _subpixel_alignment_ramp(size, s.subpixels_per_axis)
        padded = sfft.irfft2(spectrum, s=(size, size))
        sub, n, start = s.subpixels_per_axis, s.image_size_px, s.padding_px * s.subpixels_per_axis
        crop = padded[start:start + n * sub, start:start + n * sub]
        self._image_cache[k] = crop.reshape(n, sub, n, sub).sum(axis=(1, 3)).astype(np.float32)
        while len(self._image_cache) > IMAGE_CACHE_SIZE:
            self._image_cache.popitem(last=False)
        return self._image_cache[k]

    def ready_at(self, z_focus_um: float) -> bool:
        """True if the image at this focus needs no new computation."""
        first, weights = cubic_weights(z_focus_um / self.setup.z_step_um)
        return all(first + i in self._image_cache for i in range(len(weights)))

    def prefetch(self, near_um: float, max_planes: int = 1) -> int:
        """Compute up to `max_planes` uncached focus positions within the near slab of
        `near_um`, nearest first. Returns how many were computed."""
        center = near_um / self.setup.z_step_um
        lattice = [int(k) for k in self._focus_lattice if abs(k - center) <= self._near_reach]
        missing = sorted((k for k in lattice if k not in self._image_cache), key=lambda k: abs(k - center))
        for k in missing[:max_planes]:
            self._image_at_lattice(k)
        return min(len(missing), max_planes)

    def image_at(self, z_focus_um: float) -> np.ndarray:
        """Widefield image (image_size_px x image_size_px) with focus at z_focus_um
        (cubic interpolation between the 4 nearest lattice positions, as in imaging.py)."""
        low_um, high_um = self.focus_range_um
        if not low_um - 1e-9 <= z_focus_um <= high_um + 1e-9:
            raise ValueError(f"Focus {z_focus_um} µm outside range {low_um:.2f}..{high_um:.2f} µm")
        position = z_focus_um / self.setup.z_step_um
        if abs(position - round(position)) < 1e-6:
            return self._image_at_lattice(int(round(position)))
        first, weights = cubic_weights(position)
        image = sum(w * self._image_at_lattice(first + i) for i, w in enumerate(weights))
        return np.asarray(image, dtype=np.float32)
