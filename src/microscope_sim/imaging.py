"""Widefield image formation: from a 3D specimen to a focal-plane image.

Physical model
--------------
A widefield camera image at focus position z_f collects light from *every*
plane of the specimen, each blurred by the PSF for its distance from focus:

    I(x, y; z_f) = sum_j  F_j(x, y)  (*)  h(x, y; z_j - z_f)

F_j is the number of fluorophores per voxel in specimen plane j, h is the
pixel-integrated PSF (Phase 2) and (*) is 2D convolution. This is why a
widefield image of a thick sample contains out-of-focus haze: nothing
rejects the light from planes above and below focus.

Units: image pixels hold *fluorophore-equivalents*. The light of one
fluorophore, summed over the whole image plane, equals 1. Phase 4 converts
this into photons (photon_budget.py) and camera counts (camera.py).
Images are kept strictly linear (two sources add up exactly), so tiny
negative ripples from interpolation (< 0.5 % of the maximum) are not
clipped here; the camera model clips once, when photons are counted.

Computation and caching
-----------------------
Each convolution becomes a multiplication in Fourier space by the optical
transfer function (OTF = Fourier transform of a PSF plane). The work is
split by how often each input changes:

- New specimen or objective (slow, once): rasterize the specimen, Fourier
  transform every plane, and compute the OTF for every needed defocus.
- New focus position (fast): multiply-and-add the cached arrays for that
  focus, then one inverse Fourier transform. Results are memoized, so
  returning to a focus position seen before costs nothing.

Sampling
--------
- Z: planes are spaced dz = axial Nyquist step / `axial_oversampling`
  (see `optics.axial_nyquist_step_um`). Material between planes and focus
  positions between planes both use cubic (Catmull-Rom) weights over the 4
  nearest planes, which conserve light exactly.
- XY: where camera pixels are much coarser than the strict Nyquist limit
  lambda / (4 NA) (e.g. 10x), the image is computed on a finer internal grid
  of `subpixels_per_axis` sub-pixels per camera pixel and then summed into
  camera pixels, exactly as a real pixel collects light over its area.
  Slight undersampling (up to `MAX_UNDERSAMPLING`) is accepted to keep
  high-magnification objectives fast; it costs < 0.5 % of the peak.
- XY: beads are placed at their exact sub-pixel position in Fourier space
  (shift theorem); extended compartments are integrated per pixel.
- Padding: the specimen is rendered on a grid padded by `padding_px` camera
  pixels on every side, so blur from just outside the field of view enters
  the image. The convolution is circular on this padded grid: light leaving
  one edge re-enters at the opposite edge of the padded region.
- OTFs are real-valued: the PSF is mirror-symmetric in x and y (also with
  the rotationally symmetric spherical aberration of an immersion
  mismatch), so its Fourier transform has no imaginary part. Storing only the
  real part halves memory.
"""

import math
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft  # keeps float32 in single precision (numpy.fft promotes to double)

from microscope_sim import optics
from microscope_sim.presets import CAMERA_PIXEL_SIZE_UM, IMAGE_SIZE_PX, ImmersionMedium, Objective
from microscope_sim.psf import iter_psf_planes
from microscope_sim.sampling import cubic_weights
from microscope_sim.specimens import Specimen, add_bead_spectra, rasterize

_CUBIC_MARGIN = 2  # extra lattice planes on each side for 4-point cubic weights
# The camera pixel may exceed strict Nyquist (lambda / 4 NA) by this factor
# before sub-pixels are used. 1.3 keeps DAPI at 63x (103 nm pixels vs 82 nm
# Nyquist) on the camera grid (4x less work): only the top ~20 % of spatial
# frequencies alias, where the OTF passes < 5 % contrast - invisible, and a
# real camera with these pixels aliases them the same way.
MAX_UNDERSAMPLING = 1.3
EXACT_BEAD_LIMIT = 300  # up to this many beads on the grid are placed exactly


@dataclass(frozen=True)
class ImagingSetup:
    """Optical and sampling settings that determine the image grid."""

    objective: Objective
    emission_wavelength_nm: float
    camera_pixel_size_um: float = CAMERA_PIXEL_SIZE_UM
    image_size_px: int = IMAGE_SIZE_PX
    padding_px: int = 64
    axial_oversampling: float = 2.0
    lens_medium: ImmersionMedium | None = None  # medium under the lens; None = design medium

    @property
    def pixel_size_nm(self) -> float:
        """Camera pixel size projected onto the specimen."""
        return optics.pixel_size_at_sample_nm(self.camera_pixel_size_um, self.objective.magnification)

    @property
    def subpixels_per_axis(self) -> int:
        """Internal sub-pixels per camera pixel along x and y.

        Chosen so the internal pixel is at most MAX_UNDERSAMPLING times the
        strict Nyquist pixel lambda / (4 NA).
        """
        nyquist_nm = self.emission_wavelength_nm / (4 * self.objective.numerical_aperture)
        return max(1, math.ceil(self.pixel_size_nm / (MAX_UNDERSAMPLING * nyquist_nm)))

    @property
    def internal_pixel_size_nm(self) -> float:
        return self.pixel_size_nm / self.subpixels_per_axis

    @property
    def internal_padded_size_px(self) -> int:
        return (self.image_size_px + 2 * self.padding_px) * self.subpixels_per_axis

    @property
    def z_step_um(self) -> float:
        nyquist_um = optics.axial_nyquist_step_um(
            self.emission_wavelength_nm, self.objective.numerical_aperture,
            self.objective.immersion.refractive_index,
        )
        return nyquist_um / self.axial_oversampling


def _lattice(low_um: float, high_um: float, step_um: float, margin: int = 0) -> np.ndarray:
    """Integer multiples of step_um covering [low_um, high_um], plus `margin` extra on each side."""
    first = int(np.floor(low_um / step_um + 1e-9)) - margin
    last = int(np.ceil(high_um / step_um - 1e-9)) + margin
    return np.arange(first, last + 1)


def _subpixel_alignment_ramp(size_px: int, subpixels: int) -> np.ndarray:
    """Fourier phase ramp shifting content by (subpixels - 1) / 2 internal pixels
    in x and y, so each block of sub-pixels is centered on its camera pixel."""
    shift_px = (subpixels - 1) / 2.0
    ramp_y = np.exp(-2j * np.pi * np.fft.fftfreq(size_px) * shift_px)
    ramp_x = np.exp(-2j * np.pi * np.fft.rfftfreq(size_px) * shift_px)
    return np.outer(ramp_y, ramp_x).astype(np.complex64)


class WidefieldImager:
    """Forms widefield focal-plane images of one specimen with one setup."""

    def __init__(
        self,
        setup: ImagingSetup,
        specimen: Specimen,
        focus_range_um: tuple[float, float] | None = None,
        stage_xy_um: tuple[float, float] = (0.0, 0.0),
        otfs: np.ndarray | None = None,
    ) -> None:
        """`stage_xy_um` is the specimen point imaged at the field center
        (moving the stage). `otfs` may be shared from an imager with the same
        setup, specimen and focus range: they do not depend on the stage."""
        self.setup = setup
        self.stage_xy_um = stage_xy_um
        dz_um = setup.z_step_um
        z_low_um, z_high_um = specimen.z_range_um
        if focus_range_um is None:
            margin_um = max(2.0, 4 * dz_um)
            focus_range_um = (z_low_um - margin_um, z_high_um + margin_um)
        self.focus_range_um = (float(focus_range_um[0]), float(focus_range_um[1]))
        self._plane_lattice = _lattice(z_low_um, z_high_um, dz_um, _CUBIC_MARGIN)
        self._focus_lattice = _lattice(*self.focus_range_um, dz_um, _CUBIC_MARGIN)

        in_view = specimen.translated(-stage_xy_um[0], -stage_xy_um[1]) if any(stage_xy_um) else specimen
        self._specimen_spectra = self._compute_specimen_spectra(in_view)
        self._min_offset = self._plane_lattice[0] - self._focus_lattice[-1]
        max_offset = self._plane_lattice[-1] - self._focus_lattice[0]
        if otfs is None:
            otfs = self._compute_otfs(np.arange(self._min_offset, max_offset + 1) * dz_um)
        self.otfs = otfs
        self._image_cache: dict[int, np.ndarray] = {}

    @property
    def z_planes_um(self) -> np.ndarray:
        """Centers of the specimen planes."""
        return self._plane_lattice * self.setup.z_step_um

    @property
    def cache_memory_mb(self) -> float:
        """Memory held by the cached specimen spectra, OTFs and images."""
        return self.own_memory_mb + self.otfs.nbytes / 1e6

    @property
    def own_memory_mb(self) -> float:
        """Memory of the specimen spectra and cached images (OTFs excluded, they may be shared)."""
        image_bytes = sum(image.nbytes for image in self._image_cache.values())
        return (self._specimen_spectra.nbytes + image_bytes) / 1e6

    @property
    def fully_prefetched(self) -> bool:
        """True once every focus position in range has been computed."""
        return all(int(k) in self._image_cache for k in self._focus_lattice)

    def prefetch(self, near_um: float, max_planes: int = 1) -> int:
        """Compute up to `max_planes` focus positions not yet cached, nearest
        to `near_um` first. Returns how many were computed (0 = all done).

        Meant to be called repeatedly while the student is not moving the
        focus, so that later focus changes are instant. Each call is short
        (one plane is ~30-75 ms), so the UI stays responsive.
        """
        center = near_um / self.setup.z_step_um
        missing = [int(k) for k in self._focus_lattice if int(k) not in self._image_cache]
        missing.sort(key=lambda k: abs(k - center))
        for k in missing[:max_planes]:
            self._image_at_lattice(k)
        return min(len(missing), max_planes)

    def _beads_on_grid(self, specimen: Specimen) -> list:
        half_um = self.setup.internal_padded_size_px // 2 * self.setup.internal_pixel_size_nm / 1000
        return [b for b in specimen.beads if max(abs(b.position_um[0]), abs(b.position_um[1])) < half_um]

    def _compute_specimen_spectra(self, specimen: Specimen) -> np.ndarray:
        """Fourier spectra of all specimen planes on the internal grid,
        aligned to the camera pixel grid.

        Sparse beads (e.g. a bead slide) are placed exactly in Fourier space,
        so they image exactly as the PSF. Dense bead populations (many cells)
        are rasterized directly, which is much faster; the slight extra blur
        of each vesicle is not visible in a crowded field.
        """
        s = self.setup
        size, pixel_nm = s.internal_padded_size_px, s.internal_pixel_size_nm
        beads = self._beads_on_grid(specimen)
        exact = len(beads) <= EXACT_BEAD_LIMIT
        volume = rasterize(specimen, pixel_nm, size, self.z_planes_um, include_beads=not exact)
        spectra = sfft.rfft2(volume)  # float32 in -> complex64 out
        if exact and beads:
            plane_weights = np.zeros((len(beads), spectra.shape[0]))
            for i, bead in enumerate(beads):
                first, weights = cubic_weights(bead.position_um[2] / s.z_step_um - self._plane_lattice[0])
                plane_weights[i, first:first + len(weights)] = weights
            add_bead_spectra(spectra, beads, plane_weights, pixel_nm)
        if s.subpixels_per_axis > 1:
            spectra *= _subpixel_alignment_ramp(size, s.subpixels_per_axis)
        return spectra

    def _compute_otfs(self, defocus_um: np.ndarray) -> np.ndarray:
        """Real-valued OTFs, shape (n_defocus, P, P // 2 + 1), for each defocus."""
        s = self.setup
        size = s.internal_padded_size_px
        otfs = np.empty((defocus_um.size, size, size // 2 + 1), dtype=np.float32)
        planes = iter_psf_planes(
            s.objective, s.emission_wavelength_nm, s.internal_pixel_size_nm, defocus_um, size_px=size,
            lens_medium=s.lens_medium,
        )
        for i, psf_plane in enumerate(planes):
            centered = np.fft.ifftshift(psf_plane)  # PSF center -> index (0, 0)
            otfs[i] = sfft.rfft2(centered).real
        return otfs

    def _to_camera_pixels(self, padded_internal: np.ndarray) -> np.ndarray:
        """Crop away the padding and sum each block of sub-pixels into one camera pixel."""
        s = self.setup
        sub, n = s.subpixels_per_axis, s.image_size_px
        start = s.padding_px * sub
        crop = padded_internal[start:start + n * sub, start:start + n * sub]
        return crop.reshape(n, sub, n, sub).sum(axis=(1, 3))

    def _image_at_lattice(self, k: int) -> np.ndarray:
        """Image with focus exactly on lattice position k (memoized)."""
        if k not in self._image_cache:
            start = self._plane_lattice[0] - k - self._min_offset
            otfs = self.otfs[start:start + self._plane_lattice.size]  # defocus z_j - z_f
            spectrum = np.einsum("jab,jab->ab", self._specimen_spectra, otfs)
            padded = sfft.irfft2(spectrum, s=(self.setup.internal_padded_size_px,) * 2)
            self._image_cache[k] = self._to_camera_pixels(padded).astype(np.float32)
        return self._image_cache[k]

    def image_at(self, z_focus_um: float) -> np.ndarray:
        """Widefield image (image_size_px x image_size_px) with focus at z_focus_um.

        Between lattice positions the image is interpolated with cubic
        weights over the 4 nearest lattice images.
        """
        low_um, high_um = self.focus_range_um
        if not low_um - 1e-9 <= z_focus_um <= high_um + 1e-9:
            raise ValueError(f"Focus {z_focus_um} µm outside range {low_um:.2f}..{high_um:.2f} µm")
        position = z_focus_um / self.setup.z_step_um
        if abs(position - round(position)) < 1e-6:
            return self._image_at_lattice(int(round(position)))
        first, weights = cubic_weights(position)
        image = sum(w * self._image_at_lattice(first + i) for i, w in enumerate(weights))
        return np.asarray(image, dtype=np.float32)


class ImagerCache:
    """Keeps imagers for recently used objectives, specimens and stage
    positions, so that switching back is instant instead of repeating setup.
    Imagers that differ only in stage position share one set of OTFs, so a
    new stage position only re-renders the specimen (the slow OTFs are reused).

    The least recently used imager is dropped when the total memory exceeds
    `memory_budget_mb`; the `keep_recent` most recently used imagers (all
    those needed for the current frame, e.g. one per dye) are always kept.
    """

    def __init__(self, memory_budget_mb: float = 800.0) -> None:
        self.memory_budget_mb = memory_budget_mb
        self._imagers: OrderedDict[tuple, WidefieldImager] = OrderedDict()

    def get(
        self,
        setup: ImagingSetup,
        specimen: Specimen,
        focus_range_um: tuple[float, float] | None = None,
        stage_xy_um: tuple[float, float] = (0.0, 0.0),
        keep_recent: int = 1,
    ) -> WidefieldImager:
        """Return the cached imager for these settings, creating it if needed."""
        key = (setup, specimen, focus_range_um, stage_xy_um)
        if key in self._imagers:
            self._imagers.move_to_end(key)
        else:
            donor = next((im for k, im in self._imagers.items() if k[:3] == key[:3]), None)
            otfs = donor.otfs if donor is not None else None
            self._imagers[key] = WidefieldImager(setup, specimen, focus_range_um, stage_xy_um, otfs)
        self.enforce_budget(keep_recent)
        return self._imagers[key]

    def setups(self) -> list[ImagingSetup]:
        """Setups of all cached imagers."""
        return [key[0] for key in self._imagers]

    def has(self, setup, specimen, focus_range_um=None, stage_xy_um=(0.0, 0.0)) -> bool:
        """True if an imager for exactly these settings is cached (no setup needed)."""
        return (setup, specimen, focus_range_um, stage_xy_um) in self._imagers

    def has_otfs(self, setup, specimen, focus_range_um=None) -> bool:
        """True if the OTFs for this setup are cached (a new stage position is then fast)."""
        return any(key[:3] == (setup, specimen, focus_range_um) for key in self._imagers)

    @property
    def memory_mb(self) -> float:
        """Total memory, counting shared OTF arrays once."""
        imagers = self._imagers.values()
        unique_otfs = {id(im.otfs): im.otfs.nbytes for im in imagers}
        return (sum(im.own_memory_mb * 1e6 for im in imagers) + sum(unique_otfs.values())) / 1e6

    def enforce_budget(self, keep_recent: int = 1) -> None:
        """Drop least recently used imagers until within the memory budget."""
        while len(self._imagers) > max(1, keep_recent) and self.memory_mb > self.memory_budget_mb:
            self._imagers.popitem(last=False)

    def __len__(self) -> int:
        return len(self._imagers)
