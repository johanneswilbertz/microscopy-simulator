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
  transform every plane, and compute the OTF for every needed defocus. The
  OTFs for the current focus are computed first (OtfBuilder), and the dyes
  of one objective share one diffraction integral (ProfileBuilder).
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
- OTFs are stored once per defocus distance |dz| when the PSF is the same
  above and below focus (no immersion mismatch: the defocus phase only flips
  sign, the intensity does not change). This nearly halves OTF memory and
  computing time; with a mismatch every signed defocus is stored.
"""

import math
import time
from dataclasses import dataclass, replace

import numpy as np
import scipy.fft as sfft  # keeps float32 in single precision (numpy.fft promotes to double)

from microscope_sim import optics
from microscope_sim.aberrations import (
    effective_numerical_aperture, has_depth_aberration, is_matched, usable_numerical_aperture,
)
from microscope_sim.confocal import ConfocalOptics, confocal_profile_steps, gaussian_confocal
from microscope_sim.depth import add_scattered_glow, blend, detected_ballistic_fraction
from microscope_sim.point_sources import (
    SUBPIXEL_STEPS, CameraGrid, PointSourceLayer, focus_terms, full_otf_row, grid_points,
)
from microscope_sim.presets import CAMERA_PIXEL_SIZE_UM, IMAGE_SIZE_PX, ImmersionMedium, Objective
from microscope_sim.psf import (
    PIXEL_QUADRATURE_NODES, PixelIntegrator, ProfileRequest, ScaledProfiles, max_grid_radius_nm,
    scaled_profile_steps, table_wavelength_nm,
)
from microscope_sim.sampling import cubic_weights, linear_weights
from microscope_sim.specimens import PointCloud, Specimen, add_bead_spectra, rasterize

_CUBIC_MARGIN = 2  # extra lattice planes on each side for 4-point cubic weights
# The camera pixel may exceed strict Nyquist (lambda / 4 NA) by this factor
# before sub-pixels are used. 1.3 keeps DAPI at 63x (103 nm pixels vs 82 nm
# Nyquist) on the camera grid (4x less work): only the top ~20 % of spatial
# frequencies alias, where the OTF passes < 5 % contrast - invisible, and a
# real camera with these pixels aliases them the same way.
MAX_UNDERSAMPLING = 1.3
EXACT_BEAD_LIMIT = 300  # up to this many beads on the grid are placed exactly
_OTF_CHUNK = 8  # OTF planes computed per step (one step is ~0.1 s in the browser)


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
    allow_subpixels: bool = True  # False for quick previews: always compute on the camera grid
    exact_beads: bool = True  # False for quick previews: beads drawn on the pixel grid (see below)
    sample_index: float | None = None  # refractive index of the sample; None = matched to the lens design
    depth_travel_waves: float = 0.0  # objective travel into the sample, in emission wavelengths (depth step)
    confocal: ConfocalOptics | None = None  # point-scanning confocal (laser, pinhole); None = widefield

    @property
    def sample_refractive_index(self) -> float:
        """Index of the sample the light comes from (the lens design's immersion if not given)."""
        return self.objective.immersion.refractive_index if self.sample_index is None else self.sample_index

    @property
    def usable_numerical_aperture(self) -> float:
        """NA of the fluorescence PSF (aberrations.usable_numerical_aperture)."""
        return usable_numerical_aperture(self.objective, self.lens_medium or self.objective.immersion,
                                         self.sample_index)

    @property
    def sampling_numerical_aperture(self) -> float:
        """NA the image grid is sampled for: the design NA, or less if the medium under the lens cuts it
        (a water lens in air: 1.20 -> 1.0; no light beyond crosses the gap, so a finer grid would only
        cost memory and time). The sample's own limit (an oil lens into water) is not used here."""
        return effective_numerical_aperture(self.objective, self.lens_medium or self.objective.immersion)

    @property
    def depth_travel_um(self) -> float:
        return self.depth_travel_waves * self.emission_wavelength_nm / 1000.0

    @property
    def line_scan(self) -> bool:
        """True for a point-scanning confocal: its pixels integrate along the scan line only
        (`to_camera_pixels`)."""
        return self.confocal is not None and self.confocal.disk_pitch_ratio is None

    @property
    def pixel_size_nm(self) -> float:
        """Camera pixel size projected onto the specimen."""
        return optics.pixel_size_at_sample_nm(self.camera_pixel_size_um, self.objective.magnification)

    @property
    def subpixels_per_axis(self) -> int:
        """Internal sub-pixels per camera pixel along x and y.

        Chosen so the internal pixel is at most MAX_UNDERSAMPLING times the
        strict Nyquist pixel lambda / (4 NA), with the NA the medium under the lens lets through
        (`sampling_numerical_aperture`).
        """
        if not self.allow_subpixels:
            return 1
        nyquist_nm = self.emission_wavelength_nm / (4 * self.sampling_numerical_aperture)
        return max(1, math.ceil(self.pixel_size_nm / (MAX_UNDERSAMPLING * nyquist_nm)))

    @property
    def internal_pixel_size_nm(self) -> float:
        return self.pixel_size_nm / self.subpixels_per_axis

    @property
    def internal_padded_size_px(self) -> int:
        return (self.image_size_px + 2 * self.padding_px) * self.subpixels_per_axis

    @property
    def z_step_um(self) -> float:
        """Axial Nyquist step / axial_oversampling, with `sampling_numerical_aperture`."""
        nyquist_um = optics.axial_nyquist_step_um(
            self.emission_wavelength_nm, self.sampling_numerical_aperture,
            self.objective.immersion.refractive_index,
        )
        return nyquist_um / self.axial_oversampling


def _lattice(low_um: float, high_um: float, step_um: float, margin: int = 0) -> np.ndarray:
    """Integer multiples of step_um covering [low_um, high_um], plus `margin` extra on each side."""
    first = int(np.floor(low_um / step_um + 1e-9)) - margin
    last = int(np.ceil(high_um / step_um - 1e-9)) + margin
    return np.arange(first, last + 1)


def _lattices(setup: ImagingSetup, specimen: Specimen, focus_range_um: tuple[float, float] | None):
    """(focus range, specimen-plane lattice, focus lattice) in units of the z step."""
    dz_um = setup.z_step_um
    z_low_um, z_high_um = specimen.z_range_um
    if focus_range_um is None:
        margin_um = max(2.0, 4 * dz_um)
        focus_range_um = (z_low_um - margin_um, z_high_um + margin_um)
    focus_range_um = (float(focus_range_um[0]), float(focus_range_um[1]))
    return (focus_range_um, _lattice(z_low_um, z_high_um, dz_um, _CUBIC_MARGIN),
            _lattice(*focus_range_um, dz_um, _CUBIC_MARGIN))


def otf_defocus_um(
    setup: ImagingSetup, specimen: Specimen, focus_range_um: tuple[float, float] | None = None
) -> np.ndarray:
    """Every defocus (specimen plane minus focus) an imager of this specimen needs an OTF for."""
    _, planes, focus = _lattices(setup, specimen, focus_range_um)
    return np.arange(planes[0] - focus[-1], planes[-1] - focus[0] + 1) * setup.z_step_um


def psf_mirror_symmetric(setup: ImagingSetup) -> bool:
    """True if every PSF plane at defocus -dz equals the one at +dz: in the scalar
    model the defocus phase k dz n cos(theta) only changes sign, which leaves the
    intensity unchanged unless an aberration is added (wrong immersion medium, or depth)."""
    lens_medium = setup.lens_medium or setup.objective.immersion
    return is_matched(setup.objective, lens_medium) and not has_depth_aberration(
        lens_medium, setup.sample_refractive_index, setup.depth_travel_um)


def otf_table_defocus_um(setup: ImagingSetup, defocus_um: np.ndarray) -> np.ndarray:
    """Defocus values stored in an OTF table for these needed defocus values (a
    lattice of z steps): each distance |dz| once if the PSF is mirror-symmetric
    in z (`psf_mirror_symmetric`), else every value."""
    defocus_um = np.asarray(defocus_um, dtype=float)
    if not psf_mirror_symmetric(setup):
        return defocus_um
    steps = np.rint(np.abs(defocus_um) / setup.z_step_um).astype(np.intp)
    return np.arange(steps.max() + 1) * setup.z_step_um


def otf_window(
    setup: ImagingSetup, specimen: Specimen, focus_range_um: tuple[float, float] | None, z_focus_um: float
) -> tuple[int, int]:
    """(start, stop) indices into `otf_defocus_um` of the OTFs an image at this focus needs.

    The image at focus lattice position k uses one OTF per specimen plane;
    between lattice positions, cubic weights combine the 4 nearest ones.
    """
    _, planes, focus = _lattices(setup, specimen, focus_range_um)
    min_offset = planes[0] - focus[-1]
    first, weights = cubic_weights(z_focus_um / setup.z_step_um)
    k_low, k_high = first, first + len(weights) - 1
    return int(planes[0] - k_high - min_offset), int(planes[-1] - k_low - min_offset + 1)


class ProfileBuilder:
    """The diffraction integral of one objective and lens medium, computed once
    for several dyes (psf.ScaledProfiles), in short steps (`advance`).

    A table is keyed by (wavelength it is tied to, travel in its own wavelengths):
    - with the right immersion medium one table serves every wavelength; with a wrong one each
      wavelength needs its own (psf.table_wavelength_nm; DESIGN §3.2 A1);
    - a confocal dye also needs its laser's PSF (`ImagingSetup.confocal`), asked for on the same
      grid so the excitation spot reaches the grid's corners (DESIGN §3.2 A3). At a depth step the laser
      has travelled the same distance, which is more of its (shorter) wavelengths: its own table
      (DESIGN §3.2 A2; read from the emission's table, the confocal peak would be 7 % off at 60 um and
      the section's light 16 % at 100 um for 63x oil into water)."""

    def __init__(self, jobs: list[tuple[ImagingSetup, np.ndarray]]) -> None:
        """`jobs`: (setup, defocus_um) of every dye sharing the table (same objective, media and depth step)."""
        first = jobs[0][0]

        def shared(s):
            return s.objective, s.lens_medium, s.sample_index, s.depth_travel_waves

        if any(shared(s) != shared(first) for s, _ in jobs):
            raise ValueError("shared profiles need one objective, lens medium, sample and depth step")
        self._objective, self._lens_medium = first.objective, first.lens_medium
        groups: dict[tuple, list[ProfileRequest]] = {}
        for s, dz in jobs:
            for wavelength_nm in _profile_wavelengths(s):
                key = self._key(wavelength_nm, _travel_waves(s, wavelength_nm))
                groups.setdefault(key, []).append(ProfileRequest(
                    wavelength_nm, s.internal_pixel_size_nm, s.internal_padded_size_px,
                    tuple(np.asarray(dz, dtype=float))))
        self._tables: dict[tuple, ScaledProfiles] = {}
        self._pending = [(key, scaled_profile_steps(first.objective, first.lens_medium, requests,
                                                    sample_index=first.sample_index, depth_travel_waves=key[1]))
                         for key, requests in groups.items()]

    def _key(self, wavelength_nm: float, travel_waves: float) -> tuple:
        return table_wavelength_nm(self._objective, self._lens_medium, wavelength_nm), round(travel_waves, 6)

    @property
    def done(self) -> bool:
        return not self._pending

    @property
    def nbytes(self) -> int:
        """Memory of the finished tables."""
        return sum(t.values.nbytes for t in self._tables.values())

    def table(self, setup: ImagingSetup, wavelength_nm: float) -> ScaledProfiles:
        """The finished table holding this wavelength of this setup (its emission or its laser)."""
        return self._tables[self._key(wavelength_nm, _travel_waves(setup, wavelength_nm))]

    def advance(self, time_budget_ms: float = math.inf) -> bool:
        """Work for up to `time_budget_ms` (one step at least). Returns True when done."""
        deadline_s = time.perf_counter() + time_budget_ms / 1000.0
        while self._pending:
            key, steps = self._pending[0]
            result = next(steps)
            if result is not None:
                self._tables[key] = result
                self._pending.pop(0)
            if time.perf_counter() >= deadline_s:
                break
        return self.done


def glow_fraction(setup: ImagingSetup) -> float:
    """Share of the scattered glow (depth.py) the detector sees: all of it in widefield, none behind a
    point scan's pinhole (DESIGN §3.2 A5), the fill factor F on a spinning disk (`glow_weights`)."""
    if setup.confocal is None:
        return 1.0
    return setup.confocal.fill_factor or 0.0


def glow_weights(setup: ImagingSetup, ballistic: np.ndarray) -> np.ndarray:
    """Weight of each plane's light in the scattered glow, given the light that stays sharp (`ballistic`:
    depth.detected_ballistic_fraction, b_em in widefield, b_exc b_em for a confocal's focused laser):
    widefield 1 - b_em, a point scan 0, a spinning disk F (1 - b_exc b_em).

    The disk's is a phenomenological rule (user decision C2a), not radiative transfer: all light that is
    not doubly ballistic (scattered emission, and molecules lit by scattered excitation, which on average
    still receive the field's mean irradiance) is treated as diffuse and spread like the widefield glow
    (Gaussian of sigma = depth), and the pinholes pass their area share F of it. It ignores that the
    scattered excitation spreads its own way and that a diffuse source near focus is not uniform on the
    disk. Limits: no scattering (b = 1) gives no glow; fully scattered (b -> 0) gives F of all the
    plane's light; shallow planes give F (1 - b_exc b_em), up to ~2x F times widefield's (1 - b_em)."""
    ballistic = np.asarray(ballistic, dtype=float)
    return glow_fraction(setup) * (1.0 - ballistic)


def _profile_wavelengths(setup: ImagingSetup) -> tuple[float, ...]:
    """Wavelengths whose PSF a setup needs: the emission, plus the laser of a confocal."""
    if setup.confocal is None:
        return (setup.emission_wavelength_nm,)
    return setup.emission_wavelength_nm, setup.confocal.excitation_wavelength_nm


def _travel_waves(setup: ImagingSetup, wavelength_nm: float) -> float:
    """The setup's objective travel into the sample, counted in wavelengths of `wavelength_nm`
    (`depth_travel_waves` counts emission wavelengths)."""
    return setup.depth_travel_waves * setup.emission_wavelength_nm / wavelength_nm


class OtfBuilder:
    """Computes the OTFs of one setup in short steps, so a long computation can
    run in the background while the app stays usable (`advance`).

    Planes are computed in order of need: those for the current focus first
    (`advance(wanted=...)`), so an exact image is possible long before all
    OTFs are done. `ready[i]` tells which planes are finished.

    The OTF is the Fourier transform of the PSF. Because each PSF plane is
    mirror-symmetric in x and y, its transform equals the 2D cosine
    transform (DCT-I) of one quadrant, which is ~4x less work than an FFT
    of the full plane and gives the same numbers (rfft2 layout: rows
    P/2+1 .. P-1 mirror rows P/2-1 .. 1).

    With `mirrored`, `otfs` holds one plane per distance |dz|
    (`otf_table_defocus_um`); `ready` still has one entry per needed defocus.
    """

    def __init__(
        self, setup: ImagingSetup, defocus_um: np.ndarray, profiles: ProfileBuilder | None = None,
        mirrored: bool | None = None, half_rows: bool = False,
    ) -> None:
        """`profiles` may be shared with the other dyes of the same objective (default: own table).
        `mirrored`: store each |dz| once (needs a z-symmetric PSF); default: whenever the PSF
        is symmetric (`psf_mirror_symmetric`), the layout WidefieldImager expects.
        `half_rows`: store only the rows of non-negative frequency (P/2 + 1; the OTF is radially
        symmetric, OTF(-fy) = OTF(fy)): half the memory (depth steps)."""
        size = setup.internal_padded_size_px
        if size % 2:
            raise ValueError("the internal grid size must be even")
        self.setup, self.defocus_um = setup, np.asarray(defocus_um, dtype=float)
        mirrored = psf_mirror_symmetric(setup) if mirrored is None else mirrored
        if mirrored and not psf_mirror_symmetric(setup):
            raise ValueError("a mirrored OTF table needs a PSF that is symmetric in z")
        self.table_defocus_um = otf_table_defocus_um(setup, self.defocus_um) if mirrored else self.defocus_um
        # table plane holding each needed defocus
        self._table_index = (np.rint(np.abs(self.defocus_um) / setup.z_step_um).astype(np.intp) if mirrored
                             else np.arange(self.defocus_um.size))
        self.half_rows = half_rows
        rows = size // 2 + 1 if half_rows else size
        self.otfs = np.empty((self.table_defocus_um.size, rows, size // 2 + 1), dtype=np.float32)
        self.ready = np.zeros(self.defocus_um.size, dtype=bool)
        self.profiles = profiles or ProfileBuilder([(setup, self.table_defocus_um)])
        self._integrator = None
        self._confocal_steps = None  # the point-scan table being built (confocal setups)

    @property
    def done(self) -> bool:
        return bool(self.ready.all())

    def window_ready(self, window: tuple[int, int]) -> bool:
        return bool(self.ready[window[0]:window[1]].all())

    def _next_planes(self, window: tuple[int, int] | None) -> np.ndarray:
        """Table planes to compute next: those of missing defocus values, nearest to `window` first."""
        missing = np.flatnonzero(~self.ready)
        if window is not None:
            low, high = window
            distance = np.maximum(low - missing, 0) + np.maximum(missing - (high - 1), 0)
            missing = missing[np.argsort(distance, kind="stable")]
        planes = self._table_index[missing]
        _, first = np.unique(planes, return_index=True)  # each table plane once, in order of need
        return planes[np.sort(first)][:_OTF_CHUNK]

    def advance(
        self, time_budget_ms: float = math.inf, wanted: tuple[int, int] | None = None, only_wanted: bool = False,
    ) -> bool:
        """Work for up to `time_budget_ms` (one step at least), planes in `wanted`
        (start, stop) first; with `only_wanted`, stop once those are done.
        Returns True when all OTFs are done."""
        deadline_s = time.perf_counter() + time_budget_ms / 1000.0
        while not self.done and not (only_wanted and wanted is not None and self.window_ready(wanted)):
            if not self.profiles.done:
                self.profiles.advance((deadline_s - time.perf_counter()) * 1000.0)
            elif self._integrator is None:
                table = self._psf_table()
                if table is not None:
                    s = self.setup
                    self._integrator = PixelIntegrator(
                        table, s.objective, s.lens_medium, s.emission_wavelength_nm,
                        s.internal_pixel_size_nm, s.internal_padded_size_px, sample_index=s.sample_index,
                    )
            else:
                self._compute(self._next_planes(wanted))
            if time.perf_counter() >= deadline_s:
                break
        return self.done

    def _psf_table(self) -> ScaledProfiles | None:
        """The PSF table of this dye: the widefield profiles, or for a confocal its point-scan table,
        built in short steps from them (None until finished)."""
        s = self.setup
        if s.confocal is None:
            return self.profiles.table(s, s.emission_wavelength_nm)
        if self._confocal_steps is None:
            exc_nm = s.confocal.excitation_wavelength_nm
            self._confocal_steps = confocal_profile_steps(
                self.profiles.table(s, exc_nm), self.profiles.table(s, s.emission_wavelength_nm), self.table_defocus_um,
                exc_nm, s.emission_wavelength_nm, s.usable_numerical_aperture, s.confocal.pinhole_au,
                max_grid_radius_nm(s.internal_padded_size_px, s.internal_pixel_size_nm, PIXEL_QUADRATURE_NODES),
                s.confocal.disk_pitch_ratio, s.confocal.saturation)
        return next(self._confocal_steps)

    def _compute(self, planes: np.ndarray) -> None:
        """Compute these table planes; mark every needed defocus they hold as ready."""
        half = self.setup.internal_padded_size_px // 2
        rows = np.s_[:] if self.half_rows else np.r_[0:half + 1, half - 1:0:-1]
        for plane, quadrant in zip(planes, self._integrator.quadrants(self.table_defocus_um[planes])):
            self.otfs[plane] = sfft.dctn(quadrant, type=1)[rows]
            self.ready[self._table_index == plane] = True


def spectra_key(setup: ImagingSetup, specimen: Specimen, focus_range_um, stage_xy_um) -> tuple:
    """What an imager's specimen spectra depend on: not a point scan's pinhole (they are shared between
    its pinhole steps), and in a clear specimen not the confocal at all (the scattering weights are the
    only difference, `_lose_scattered_light`). A spinning disk keeps its optics: its glow weight is its
    fill factor, and its fixed pinhole has no steps to share between."""
    if setup.confocal is not None and (specimen.scattering_length_um is None
                                       or setup.confocal.disk_pitch_ratio is None):
        setup = replace(setup, confocal=None if specimen.scattering_length_um is None
                        else replace(setup.confocal, pinhole_au=None))
    return setup, specimen, focus_range_um, stage_xy_um


def preview_setup(setup: ImagingSetup) -> ImagingSetup:
    """A 4x cheaper setup for quick previews: half the pixels per axis (twice the
    pixel size), fewer depth planes and no sub-pixels.

    Beads are drawn on the pixel grid, not placed exactly in Fourier space: exact
    placement needs an OTF that has faded out at the grid's Nyquist frequency.
    The preview's coarse pixels and Gaussian PSF break that (at 63x the OTF is
    still ~0.5 there), and the cut-off spectrum rings into dotted crosses along
    x and y through every in-focus bead."""
    return replace(
        setup, camera_pixel_size_um=2 * setup.camera_pixel_size_um, image_size_px=setup.image_size_px // 2,
        padding_px=setup.padding_px // 2, axial_oversampling=1.0, allow_subpixels=False, exact_beads=False,
    )


def gaussian_otfs(setup: ImagingSetup, defocus_um: np.ndarray, sampled: bool = False) -> np.ndarray:
    """Approximate OTFs for quick previews (Gaussian PSF model, no diffraction integral).

    Each plane's PSF is a Gaussian whose variance is the in-focus core,
    sigma_0 = 0.21 lambda / NA (best Gaussian fit to the Airy disk), plus the
    geometric defocus blur, sigma_g = |dz| NA / sqrt(n^2 - NA^2) / 2. Light is
    conserved (OTF = 1 at zero frequency); rings and the exact haze shape are
    missing, which is fine for the second or so a preview is shown. A confocal
    setup's planes hold the light its pinhole passes, g(z), with the narrower
    confocal spot (confocal.gaussian_confocal states how close that is).

    With `sampled`, the Gaussian is sampled at the pixel centers (normalized to
    sum 1) and its discrete transform is used: a kernel that is positive
    everywhere, so it cannot ring. The plain transform is cut off at the grid's
    Nyquist frequency, where a Gaussian narrower than ~1 pixel (coarse preview
    pixels) is still large: that cut gives dark fringes and crosses around
    bright points.
    """
    na, n = setup.usable_numerical_aperture, setup.sample_refractive_index
    pixel_um = setup.internal_pixel_size_nm / 1000.0
    size = setup.internal_padded_size_px
    defocus_um = np.asarray(defocus_um, dtype=float)
    if setup.confocal is None:
        light = np.ones(defocus_um.size)
        variances = ((0.21 * setup.emission_wavelength_nm / 1000.0 / na) ** 2
                     + (np.abs(defocus_um) * na / math.sqrt(n**2 - na**2) / 2.0) ** 2)
    else:  # confocal: plane light g(z) and the narrower spot (confocal.gaussian_confocal, its accuracy)
        light, variances = gaussian_confocal(defocus_um, setup.confocal.excitation_wavelength_nm,
                                             setup.emission_wavelength_nm, na, n, setup.confocal.pinhole_au,
                                             setup.confocal.disk_pitch_ratio)
    otfs = np.empty((defocus_um.size, size, size // 2 + 1), dtype=np.float32)
    for i, variance in enumerate(variances):
        line = _sampled_gaussian_transfer(size, pixel_um, variance) if sampled else (
            np.exp(-2 * np.pi**2 * variance * sfft.fftfreq(size, d=pixel_um) ** 2))
        otfs[i] = light[i] * np.outer(line, line[:size // 2 + 1])
    return otfs


def _sampled_gaussian_transfer(size_px: int, pixel_um: float, variance_um2: float) -> np.ndarray:
    """Discrete transform (fft layout, real) of a 1D Gaussian sampled at the pixel centers of a
    periodic grid and normalized to sum 1: the aliased, never-negative counterpart of
    exp(-2 pi^2 variance f^2)."""
    x_um = pixel_um * ((np.arange(size_px) + size_px // 2) % size_px - size_px // 2)
    kernel = np.exp(-0.5 * x_um**2 / variance_um2)
    return sfft.fft(kernel / kernel.sum()).real


def to_camera_pixels(crop: np.ndarray, n: int, sub: int, line_scan: bool = False) -> np.ndarray:
    """Sum each block of sub x sub sub-pixels (centered on its pixel) into one of n x n pixels: a camera
    pixel collects the light of its whole area. A point scanner (C1b, `line_scan`) integrates while the
    spot sweeps one pixel along the line (x) but records each line at one height (y): it sums its pixel's
    sub-pixels along x on the central row (the mean of the two central rows when sub is even), times sub
    so that an even field gives the same value. With sub = 1 (fine pixels) both are the same."""
    blocks = crop.reshape(n, sub, n, sub)
    if not line_scan or sub == 1:
        return blocks.sum(axis=(1, 3))
    central = blocks[:, (sub - 1) // 2: sub // 2 + 1]
    return central.mean(axis=1).sum(axis=-1) * sub


def _subpixel_alignment_ramp(size_px: int, subpixels: int) -> np.ndarray:
    """Fourier phase ramp shifting content by (subpixels - 1) / 2 internal pixels
    in x and y, so each block of sub-pixels is centered on its camera pixel."""
    shift_px = (subpixels - 1) / 2.0
    ramp_y = np.exp(-2j * np.pi * np.fft.fftfreq(size_px) * shift_px)
    ramp_x = np.exp(-2j * np.pi * np.fft.rfftfreq(size_px) * shift_px)
    return np.outer(ramp_y, ramp_x).astype(np.complex64)


def _times_otfs(spectra: np.ndarray, otfs: np.ndarray) -> np.ndarray:
    """Sum over planes of spectrum x OTF. `otfs` holds every row of the rfft2 grid, or only the rows of
    non-negative frequency (OtfBuilder half_rows): rows -1 .. -(P/2 - 1) then read rows 1 .. P/2 - 1."""
    if otfs.shape[1] == spectra.shape[1]:
        return np.einsum("jab,jab->ab", spectra, otfs)
    half = otfs.shape[1] - 1
    total = np.empty(spectra.shape[1:], dtype=np.complex64)
    total[:half + 1] = np.einsum("jab,jab->ab", spectra[:, :half + 1], otfs)
    total[half + 1:] = np.einsum("jab,jab->ab", spectra[:, half + 1:], otfs[:, half - 1:0:-1])
    return total


class WidefieldImager:
    """Forms widefield focal-plane images of one specimen with one setup."""

    def __init__(
        self,
        setup: ImagingSetup,
        specimen: Specimen,
        focus_range_um: tuple[float, float] | None = None,
        stage_xy_um: tuple[float, float] = (0.0, 0.0),
        otfs: np.ndarray | None = None,
        otf_ready: np.ndarray | None = None,
        spectra_donor: "WidefieldImager | None" = None,
    ) -> None:
        """`stage_xy_um` is the specimen point imaged at the field center
        (moving the stage). `otfs` may be shared from an imager with the same
        setup, specimen and focus range: they do not depend on the stage.
        `otf_ready` (shared with an OtfBuilder still at work) marks the finished
        planes; focus positions whose OTFs are missing cannot be imaged yet.
        The OTF table holds `otf_table_defocus_um` (each |dz| once if the PSF
        is mirror-symmetric in z). `spectra_donor`: an imager with the same
        `spectra_key`, whose specimen spectra are shared instead of computed
        again (e.g. the other pinhole steps of a confocal)."""
        self.setup = setup
        self.stage_xy_um = stage_xy_um
        self.focus_range_um, self._plane_lattice, self._focus_lattice = _lattices(setup, specimen, focus_range_um)

        # Only beads on the internal grid (plus a margin) can reach the image.
        self._grid_half_um = setup.internal_padded_size_px // 2 * setup.internal_pixel_size_nm / 1000.0
        in_view = specimen.translated(-stage_xy_um[0], -stage_xy_um[1], keep_beads_within_um=self._grid_half_um + 1.0)
        self._take_spectra(in_view, spectra_donor)
        self._min_offset = self._plane_lattice[0] - self._focus_lattice[-1]
        defocus_um = np.arange(self._min_offset, self._plane_lattice[-1] - self._focus_lattice[0] + 1) * setup.z_step_um
        self._mirrored = psf_mirror_symmetric(setup)
        if otfs is None:
            builder = OtfBuilder(setup, defocus_um)
            builder.advance()
            otfs = builder.otfs
        if otfs.shape[0] != otf_table_defocus_um(setup, defocus_um).size:
            raise ValueError("OTF table does not match this setup (see otf_table_defocus_um)")
        self.otfs = otfs
        self._otf_ready = otf_ready
        self._image_cache: dict[int, np.ndarray] = {}
        self._depth: tuple[np.ndarray, float] | None = None  # (step travel waves, focal plane um per wave)
        self._steps: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}  # step -> (OTFs, ready, min offset)
        # step -> (OTFs, ready, focal planes) computed now: for an image at a focus whose steps are missing
        self.step_provider = None
        self._points: PointSourceLayer | None = None  # moving point sources (points_image), made on first use

    def _take_spectra(self, in_view: Specimen, donor: "WidefieldImager | None") -> None:
        """Compute the specimen spectra (and glow), or share the donor's with its changes so far."""
        self._glow: np.ndarray | None = None  # scattered light, the same at every focus (depth.py)
        self._changes: PointCloud | None = None
        self._shares_spectra = donor is not None  # then copy before changing them (set_changes)
        if donor is None:
            self._specimen_spectra = self._compute_specimen_spectra(in_view)
            return
        donor._shares_spectra = True
        self._specimen_spectra, self._glow, self._changes = donor._specimen_spectra, donor._glow, donor._changes

    def set_depth(self, steps_waves: np.ndarray, um_per_wave: float) -> None:
        """Depth steps (depth.py): each focus image blends the optics of the two steps around it. Step 0
        is this imager's own optics (no depth); the others are attached as they are built (`attach_step`)."""
        depth = (np.asarray(steps_waves, dtype=float), float(um_per_wave))
        if self._depth is None or not (np.array_equal(depth[0], self._depth[0]) and depth[1] == self._depth[1]):
            self._depth, self._steps = depth, {}
            self._image_cache.clear()
            self._forget_point_stamps()

    def attach_step(self, step: int, otfs: np.ndarray, ready: np.ndarray, focus_range_um: tuple[float, float]) -> None:
        """OTFs of depth step `step` (>= 1, every signed defocus, non-negative rows only: OtfBuilder
        half_rows) for the focal planes `focus_range_um`; `ready` marks the finished ones (shared with
        the builder still at work)."""
        focus = _lattice(*focus_range_um, self.setup.z_step_um, _CUBIC_MARGIN)
        if step in self._steps and self._steps[step][0] is not otfs:
            self._forget_point_stamps(step)
        self._steps[step] = (otfs, ready, int(self._plane_lattice[0] - focus[-1]))

    def keep_steps(self, steps: set[int]) -> None:
        """Forget the attached optics of all other depth steps (frees their memory once built elsewhere)."""
        for step in [s for s in self._steps if s not in steps]:
            del self._steps[step]
            self._forget_point_stamps(step)

    def steps_at(self, z_focus_um: float) -> set[int]:
        """Depth steps an image at this focus needs (its 4 cubic lattice neighbours, see `image_at`)."""
        first, weights = cubic_weights(z_focus_um / self.setup.z_step_um)
        return {step for k in range(first, first + len(weights)) for step, _ in self._pairs(k)}

    def _pairs(self, k: int) -> list[tuple[int, float]]:
        """(depth step, weight) blended for the image at focus lattice position k."""
        if self._depth is None:
            return [(0, 1.0)]
        steps_waves, um_per_wave = self._depth
        return blend(steps_waves, max(k * self.setup.z_step_um, 0.0) / um_per_wave)

    def _table(self, step: int) -> tuple[np.ndarray, np.ndarray | None, int, bool]:
        """(OTFs, ready mask or None, min offset, mirrored) of one depth step."""
        if step == 0:
            return self.otfs, self._otf_ready, self._min_offset, self._mirrored
        otfs, ready, min_offset = self._steps[step]
        return otfs, ready, min_offset, False

    def set_changes(self, changes: PointCloud | None) -> None:
        """Material added on top of the specimen (specimen coordinates; amounts may be
        negative to remove material), e.g. stress signs of living cells.

        Replaces the previous changes. The image is linear in the specimen,
        so only the difference is rendered and added to the specimen spectra;
        the cached focus images are dropped.
        """
        if changes is self._changes:
            return
        parts = [c for c in (changes,) if c is not None]
        if self._changes is not None:
            old = self._changes
            parts.append(PointCloud(old.positions_um, -old.fluorophores, old.label))
        delta = Specimen("changes", clouds=tuple(parts)).translated(
            -self.stage_xy_um[0], -self.stage_xy_um[1], keep_beads_within_um=self._grid_half_um + 1.0)
        if any(len(c.fluorophores) for c in delta.clouds):
            if self._shares_spectra:  # copy on write: the other imagers keep theirs
                self._shares_spectra = False
                self._specimen_spectra = self._specimen_spectra.copy()
                self._glow = None if self._glow is None else self._glow.copy()
            self._specimen_spectra += self._compute_specimen_spectra(delta)
            self._image_cache.clear()
        self._changes = changes

    def _forget_point_stamps(self, step: int | None = None) -> None:
        """A depth step's OTF table (all if None) changed: its point sources' PSF pieces are out of date."""
        if self._points is not None:
            self._points.forget(step)

    def points_image(self, positions_um: np.ndarray, amounts: np.ndarray, z_focus_um: float) -> np.ndarray:
        """Image (camera pixels) of point sources at `positions_um` ((n, 3), specimen coordinates) with
        `amounts` molecules each, focused at z_focus_um, with this imager's optics (point_sources.py):
        e.g. moving mRNAs added to the cached image of the static specimen. Call `image_at` at this
        focus first (it attaches the depth steps the focus needs)."""
        s = self.setup
        if self._points is None:
            camera = CameraGrid(s.subpixels_per_axis, s.padding_px, s.image_size_px, s.line_scan,
                                steps=SUBPIXEL_STEPS if s.exact_beads else 1)  # quick previews: nearest pixel
            self._points = PointSourceLayer(s.internal_padded_size_px, camera)
        points = grid_points(s, self._plane_lattice, self.stage_xy_um, positions_um, amounts)
        # quick previews (coarse planes): linear focus weights, as the cubic ones' small negative lobes
        # would cut a dark pixel into a blurred spot from a sharp one two planes away
        focus = focus_terms(z_focus_um / s.z_step_um, cubic_weights if s.exact_beads else linear_weights)
        key = tuple((k, v, tuple(self._pairs(k))) for k, v in focus)
        return self._points.draw(points, lambda p: self._point_terms(p, focus), key)

    def _point_terms(self, plane: int, focus: list[tuple[int, float]]) -> list:
        """(weight, PSF pieces) whose sum images a molecule in `plane` at this focus: the OTF rows of
        the focus lattice positions around it and of the depth steps each blends (as `image_at`)."""
        terms = []
        for k, v in focus:
            for step, w in self._pairs(k):
                otfs, _, min_offset, mirrored = self._table(step)
                row = abs(plane - k) if mirrored else plane - k - min_offset
                size = self.setup.internal_padded_size_px
                make = lambda otfs=otfs, row=row: full_otf_row(otfs, row, size)  # noqa: E731
                terms.append((v * w, self._points.stamps((step, id(otfs), row), make)))
        return terms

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
        return self.image_memory_mb + self.spectra_memory()[1] / 1e6

    @property
    def image_memory_mb(self) -> float:
        """Memory of the cached focus images (and the point sources' PSF pieces)."""
        points = 0 if self._points is None else self._points.nbytes
        return (sum(image.nbytes for image in self._image_cache.values()) + points) / 1e6

    def spectra_memory(self) -> tuple[int, int]:
        """(identity, bytes) of the specimen spectra (and glow), which imagers may share."""
        glow = 0 if self._glow is None else self._glow.nbytes
        return id(self._specimen_spectra), self._specimen_spectra.nbytes + glow

    @property
    def fully_prefetched(self) -> bool:
        """True once every focus position in range has been computed."""
        return all(int(k) in self._image_cache for k in self._focus_lattice)

    def _otf_start(self, k: int) -> int:
        """Index of the first OTF used by the image at focus lattice position k."""
        return int(self._plane_lattice[0] - k - self._min_offset)

    def _can_compute(self, k: int) -> bool:
        """True if every OTF the image at lattice position k needs is finished (every depth step it blends)."""
        n = self._plane_lattice.size
        for step, _ in self._pairs(k):
            if step != 0 and step not in self._steps:
                return False
            _, ready, min_offset, _ = self._table(step)
            start = int(self._plane_lattice[0] - k - min_offset)
            if ready is not None and (start < 0 or start + n > ready.size or not ready[start:start + n].all()):
                return False
        return True

    def can_image_at(self, z_focus_um: float) -> bool:
        """True if the image at this focus can be formed now (its OTFs are finished)."""
        first, weights = cubic_weights(z_focus_um / self.setup.z_step_um)
        return all(first + i in self._image_cache or self._can_compute(first + i) for i in range(len(weights)))

    def prefetch(self, near_um: float, max_planes: int = 1) -> int:
        """Compute up to `max_planes` focus positions not yet cached, nearest
        to `near_um` first. Returns how many were computed (0 = nothing left
        that can be computed now: all done, or waiting for OTFs).

        Meant to be called repeatedly while the student is not moving the
        focus, so that later focus changes are instant. Each call is short
        (one plane is ~30-75 ms), so the UI stays responsive.
        """
        center = near_um / self.setup.z_step_um
        missing = [int(k) for k in self._focus_lattice if int(k) not in self._image_cache and self._can_compute(int(k))]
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
        exact = s.exact_beads and len(beads) <= EXACT_BEAD_LIMIT
        volume = rasterize(specimen, pixel_nm, size, self.z_planes_um, include_beads=not exact,
                           linear_z_beads=not s.exact_beads)
        spectra = sfft.rfft2(volume)  # float32 in -> complex64 out
        if exact and beads:
            plane_weights = np.zeros((len(beads), spectra.shape[0]))
            for i, bead in enumerate(beads):
                first, weights = cubic_weights(bead.position_um[2] / s.z_step_um - self._plane_lattice[0])
                plane_weights[i, first:first + len(weights)] = weights
            add_bead_spectra(spectra, beads, plane_weights, pixel_nm)
        if s.subpixels_per_axis > 1:
            spectra *= _subpixel_alignment_ramp(size, s.subpixels_per_axis)
        self._lose_scattered_light(spectra, specimen.scattering_length_um)
        return spectra

    def _lose_scattered_light(self, spectra: np.ndarray, scattering_length_um: float | None) -> None:
        """Keep only the ballistic light in the plane spectra; add the scattered rest to the glow (depth.py).
        A confocal also loses the scattered part of its focused excitation, and its pinhole rejects
        the glow (confocal.py, DESIGN §3.2 A5); a spinning disk's pinholes pass its fill factor of it
        (`glow_weights`)."""
        s = self.setup
        ballistic = detected_ballistic_fraction(self.z_planes_um, scattering_length_um, s.emission_wavelength_nm,
                                                s.confocal and s.confocal.excitation_wavelength_nm)
        if np.all(ballistic == 1.0):
            return
        if glow_fraction(s) == 0.0:  # a point scan's pinhole rejects the glow
            spectra *= ballistic.astype(np.float32)[:, None, None]
            return
        pixel_um, size = s.internal_pixel_size_nm / 1000.0, s.internal_padded_size_px
        f2 = sfft.fftfreq(size, pixel_um)[:, None] ** 2 + sfft.rfftfreq(size, pixel_um)[None, :] ** 2
        if self._glow is None:
            self._glow = np.zeros(spectra.shape[1:], dtype=np.complex64)
        add_scattered_glow(self._glow, spectra, glow_weights(s, ballistic), self.z_planes_um, f2)
        spectra *= ballistic.astype(np.float32)[:, None, None]

    def _to_camera_pixels(self, padded_internal: np.ndarray) -> np.ndarray:
        """Crop away the padding and sum each block of sub-pixels into one camera pixel (`to_camera_pixels`)."""
        s = self.setup
        sub, n = s.subpixels_per_axis, s.image_size_px
        start = s.padding_px * sub
        crop = padded_internal[start:start + n * sub, start:start + n * sub]
        return to_camera_pixels(crop, n, sub, s.line_scan)

    def _image_at_lattice(self, k: int) -> np.ndarray:
        """Image with focus exactly on lattice position k (memoized)."""
        if k not in self._image_cache:
            for step, _ in self._pairs(k):
                if step and step not in self._steps and self.step_provider is not None:
                    self.attach_step(step, *self.step_provider(step))
            if not self._can_compute(k):
                raise RuntimeError(f"OTFs for focus lattice position {k} are not computed yet")
            padded = sfft.irfft2(self._spectrum_at_lattice(k), s=(self.setup.internal_padded_size_px,) * 2)
            self._image_cache[k] = self._to_camera_pixels(padded).astype(np.float32)
        return self._image_cache[k]

    def _spectrum_at_lattice(self, k: int) -> np.ndarray:
        """Image spectrum at focus lattice position k: sum over specimen planes j of
        spectrum_j x OTF(z_j - z_f), with the OTFs of the depth steps around k blended linearly."""
        total = None
        for step, weight in self._pairs(k):
            otfs, _, min_offset, mirrored = self._table(step)
            part = self._spectrum_with(otfs, min_offset, mirrored, k)
            if weight != 1.0:
                part *= np.complex64(weight)
            total = part if total is None else total + part
        return total if self._glow is None else total + self._glow

    def _spectrum_with(self, otfs: np.ndarray, min_offset: int, mirrored: bool, k: int) -> np.ndarray:
        """Sum over specimen planes of spectrum x OTF from one table. A mirrored table holds OTF(|dz|):
        the planes below the focus read it backwards (a view, no copy)."""
        n = self._plane_lattice.size
        if not mirrored:
            start = int(self._plane_lattice[0] - k - min_offset)
            return _times_otfs(self._specimen_spectra, otfs[start:start + n])
        first = int(self._plane_lattice[0]) - k  # defocus of plane 0, in z steps
        below = min(max(-first, 0), n)  # planes below the focus (negative defocus)
        spectrum = np.zeros(self._specimen_spectra.shape[1:], dtype=np.complex64)
        if below:
            spectrum += _times_otfs(self._specimen_spectra[:below],
                                    otfs[-first:-first - below:-1])  # |dz| = -first .. -first-below+1
        if below < n:
            spectrum += _times_otfs(self._specimen_spectra[below:], otfs[first + below:first + n])
        return spectrum

    def ready_at(self, z_focus_um: float) -> bool:
        """True if the image at this focus needs no new computation."""
        first, weights = cubic_weights(z_focus_um / self.setup.z_step_um)
        return all(first + i in self._image_cache for i in range(len(weights)))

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
