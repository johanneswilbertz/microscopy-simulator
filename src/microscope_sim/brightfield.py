"""Brightfield transmitted light: lamp, condenser aperture, and the image of cells and beads.

Physical model
--------------
1. Lamp and condenser (Koehler illumination). The condenser aperture
   diaphragm sets the illumination NA, NA_c. The sample is lit evenly from
   a cone of directions; the objective accepts only those within its own
   NA, so the clear background is

       photons / pixel = L x lamp % x (min(NA_c, NA_o) / NA_c,max)^2 x (p / M)^2 x T x t_exposure

   (L: LAMP_PHOTONS_PER_UM2_PER_MS; p / M: camera pixel at the sample).
   Closing the aperture dims the image; at higher magnification each pixel
   sees a smaller patch of sample, so the image gets darker (turn the lamp up).
   Transmitted green light is treated as harmless: no bleaching, no dose.
2. Cells: weak-object transfer functions (weak_object.py), slab by slab,
   for the current condenser NA and focus. The slabs' Fourier transforms
   are computed once per specimen, objective and stage position
   (CellLayers); a focus or condenser change only multiplies and adds.
3. Beads (polystyrene, silica spheres): far too strong for the weak-object
   model (4-9 rad). Their image is computed exactly once per bead type
   (sphere_profile): the light is followed through the sphere in thin
   slices (multislice), and the field leaving it is imaged with every
   illumination direction of the condenser (Abbe). The result is stamped
   at each bead's position. Beads never overlap; light scattered by one
   bead onto its neighbours is ignored.
4. Camera pixels integrate the light over their area (sinc factor in
   Fourier space). The relative image (1 = clear background) times the
   background photons is the mean photon image for the camera model.

Light direction: this is an inverted microscope; transmitted light travels
down (towards -z), so cells look bright with the focus slightly below them.
"""

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np
import scipy.fft as sfft

from .phase_object import optical_layers
from .presets import (
    CONDENSER_MAX_NA, LAMP_PHOTONS_PER_UM2_PER_MS, OPTICS_TRANSMISSION, STRUCTURE_REFRACTIVE_INDEX,
    TRANSMITTED_LAYER_STEP_UM,
)
from .specimens import Specimen
from .weak_object import (
    RADIAL_SAMPLES, TransmittedOptics, defocused_pupil, direct_light_na2, pupil_factor, radial_transfer,
)

LIGHT_DIRECTION = -1  # inverted microscope: light comes down from the condenser
SPHERE_MATERIALS = ("polystyrene", "silica")  # imaged exactly (strong phase objects)
SPHERE_SLICE_UM = 0.1  # multislice step through a sphere
SPHERE_GRID_UM = 0.08  # sampling of the exact sphere image
SPHERE_RINGS = 16  # rings of illumination directions in the exact sphere image
SPHERE_MAX_SPREAD = 2.5  # tan of the steepest ray followed beyond the sphere (steeper light is faint)
MAX_LAYER_STEP_UM = 0.75  # thickest slab (low NA): cells are only a few um thick
FINE_TABLE = 4  # radial tables are refined 4x, then looked up by the nearest entry
PADDING_PX = 32  # extra pixels on each side against wrap-around at the field edge
DEFOCUS_STEP_UM = 0.05  # transfer functions and sphere images are computed for defocus in these steps


def quantized_defocus_um(focus_um: float, z_um: float) -> float:
    """Defocus along the light from height z to the focal plane, rounded to DEFOCUS_STEP_UM (cache reuse)."""
    return round(round(LIGHT_DIRECTION * (focus_um - z_um) / DEFOCUS_STEP_UM) * DEFOCUS_STEP_UM, 4)


def background_photons_per_pixel(
    lamp_percent: float, optics: TransmittedOptics, magnification: float, exposure_ms: float, camera_pixel_um: float,
) -> float:
    """Clear-background photons per camera pixel (module docstring, step 1).

    The accepted fraction is the lit condenser area that the objective passes,
    weighted by the pupil (weak_object.direct_light_na2), relative to the
    fully open condenser: (min(NA_c, NA_o) / NA_c,max)^2 for an open aperture;
    a phase annulus lights a thin ring whose light the phase ring dims to a^2.
    """
    accepted = direct_light_na2(optics) / (math.pi * CONDENSER_MAX_NA**2)
    pixel_area_um2 = (camera_pixel_um / magnification) ** 2
    return (LAMP_PHOTONS_PER_UM2_PER_MS * lamp_percent / 100.0 * accepted * pixel_area_um2
            * OPTICS_TRANSMISSION * exposure_ms)


def layer_step_um(objective_na: float, medium_index: float, wavelength_nm: float) -> float:
    """Slab thickness: ~1/5 of the axial resolution n lambda / NA^2, in multiples of
    TRANSMITTED_LAYER_STEP_UM, at most MAX_LAYER_STEP_UM so a cell spans several slabs
    (0.125 um at 63x-100x, 0.25 um at 40x, 0.75 um at 10x)."""
    axial_um = medium_index * wavelength_nm / 1000.0 / objective_na**2
    step_um = TRANSMITTED_LAYER_STEP_UM * max(1, round(axial_um / 5 / TRANSMITTED_LAYER_STEP_UM))
    return min(step_um, MAX_LAYER_STEP_UM)


def split_matter(matter: Specimen | None) -> tuple[Specimen | None, tuple]:
    """(the weak part for the transfer functions, the spheres imaged exactly)."""
    if matter is None:
        return None, ()
    spheres = tuple(e for e in matter.ellipsoids if e.label in SPHERE_MATERIALS)
    weak = replace(matter, ellipsoids=tuple(e for e in matter.ellipsoids if e.label not in SPHERE_MATERIALS))
    return weak, spheres


def pixel_integration(shape: tuple[int, int]) -> np.ndarray:
    """sinc(fx) sinc(fy) (cycles per pixel) on the rfft2 grid: a camera pixel averages the light over its area."""
    fy, fx = sfft.fftfreq(shape[0]), sfft.rfftfreq(shape[1])
    return (np.sinc(fy)[:, None] * np.sinc(fx)[None, :]).astype(np.float32)


class CellLayers:
    """The weak part of a specimen on a padded camera grid, Fourier transformed slab by slab.

    Built once per specimen (already moved to the stage position) and camera
    pixel size. `contrast(optics, focus)` adds the slabs' contributions with the
    transfer functions for their defocus: radial tables (weak_object.radial_transfer,
    cached per optics and defocus) are spread over the 2D frequencies below the
    cut-off by a precomputed index, so a focus or condenser change costs a few
    array operations.

    Within a slab the defocus varies by the slab thickness. Treating it as
    one defocus turns every height contour of a cell into a faint ring, so
    each slab also keeps the first moment of its phase about its center
    (from its two half slabs) and adds the first-order change of the transfer
    function across it: H(d - L dz) ~ H(d) - L dz H'(d) (L: LIGHT_DIRECTION).
    """

    def __init__(self, matter: Specimen | None, pixel_um: float, size_px: int, padding_px: int = PADDING_PX,
                 step_um: float = TRANSMITTED_LAYER_STEP_UM):
        """`matter`: the weak transparent structures (split_matter), already moved to the stage position;
        `step_um`: slab thickness (layer_step_um)."""
        self.pixel_um, self.size_px, self.padding_px = pixel_um, size_px, padding_px
        n = size_px + 2 * padding_px
        self.shape = (n, n)
        # (center height um, rfft2 of the phase at 550 nm, rfft2 of its first moment about the center, rad um)
        self.slabs: list[tuple[float, np.ndarray, np.ndarray]] = []
        if matter is not None and matter.labels:
            low_um, high_um = matter.z_range_um
            halves_um = np.arange(low_um - 1.25 * step_um, high_um + 2 * step_um, step_um / 2)
            halves_um = halves_um[:2 * (len(halves_um) // 2)]
            holder = Specimen(f"{matter.name} (holder)", medium=matter.medium, transparent=matter)
            phase = optical_layers(holder, 1000.0 * pixel_um, n, halves_um).phase_rad()
            for k in range(0, len(halves_um), 2):
                lower, upper = phase[k], phase[k + 1]
                if lower.any() or upper.any():
                    moment = (upper - lower) * np.float32(step_um / 4)  # halves centered at -/+ step / 4
                    self.slabs.append((float(halves_um[k] + halves_um[k + 1]) / 2,
                                       sfft.rfft2((lower + upper).astype(np.float32)),
                                       sfft.rfft2(moment.astype(np.float32))))
        f_cycles_um = np.hypot(sfft.fftfreq(n, d=pixel_um)[:, None], sfft.rfftfreq(n, d=pixel_um)[None, :])
        self._f_um = f_cycles_um.astype(np.float32).ravel()
        self._sinc = pixel_integration(self.shape)
        self._lookup: dict[TransmittedOptics, tuple] = {}

    def _passband(self, optics: TransmittedOptics) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        """(flat positions below the cut-off, their index into a fine radial table, the slab spectra there).

        Beyond (NA_o + NA_c) / lambda nothing is transferred, so only these
        frequencies are summed. Kept for one condenser setting at a time.
        """
        if optics not in self._lookup:
            position = self._f_um / optics.cutoff_per_um * (RADIAL_SAMPLES * FINE_TABLE - 1)
            inside = np.flatnonzero(position <= RADIAL_SAMPLES * FINE_TABLE - 1)
            index = np.rint(position[inside]).astype(np.int32)
            spectra = [(phase.ravel()[inside], moment.ravel()[inside]) for _, phase, moment in self.slabs]
            self._lookup = {optics: (inside, index, spectra)}
        return self._lookup[optics]

    def contrast(self, optics: TransmittedOptics, focus_um: float) -> np.ndarray:
        """Relative intensity minus 1 on the camera field (size_px x size_px)."""
        if not self.slabs:
            return np.zeros((self.size_px, self.size_px), dtype=np.float32)
        inside, index, spectra = self._passband(optics)
        coarse = np.linspace(0.0, 1.0, RADIAL_SAMPLES)
        fine = np.linspace(0.0, 1.0, RADIAL_SAMPLES * FINE_TABLE)
        passband = np.zeros(inside.size, dtype=spectra[0][0].dtype)

        def table(defocus_um):
            return radial_transfer(optics, round(defocus_um, 4))[0]
        for (z_um, _, _), (phase, moment) in zip(self.slabs, spectra):
            d_um = quantized_defocus_um(focus_um, z_um)
            slope = (table(d_um + DEFOCUS_STEP_UM) - table(d_um - DEFOCUS_STEP_UM)) / (2 * DEFOCUS_STEP_UM)
            passband += np.interp(fine, coarse, table(d_um)).astype(np.float32)[index] * phase
            passband -= np.interp(fine, coarse, LIGHT_DIRECTION * slope).astype(np.float32)[index] * moment
        total = np.zeros(self.shape[0] * (self.shape[1] // 2 + 1), dtype=passband.dtype)
        total[inside] = passband
        total = total.reshape(self.shape[0], -1)
        image = sfft.irfft2(total * self._sinc, s=self.shape)
        p = self.padding_px
        return image[p:p + self.size_px, p:p + self.size_px].astype(np.float32)


def _sphere_exit_field(radius_um: float, delta_n: float, wavelength_nm: float, n_medium: float,
                       grid_um: float, size: int) -> np.ndarray:
    """Field leaving a sphere lit from above (normal incidence), at its lowest point. Multislice:
    a thin phase screen per slab (its chord length x delta n), angular-spectrum propagation in between."""
    k0_um = 2 * math.pi / (wavelength_nm / 1000.0)
    x = (np.arange(size) - size // 2) * grid_um
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    half_chord_um = np.sqrt(np.clip(radius_um**2 - r2, 0.0, None))
    f = np.fft.fftfreq(size, d=grid_um)
    k_um = n_medium / (wavelength_nm / 1000.0)
    kz = np.sqrt((k_um**2 - f[None, :] ** 2 - f[:, None] ** 2).astype(complex)) - k_um
    n_slices = max(1, math.ceil(2 * radius_um / SPHERE_SLICE_UM))
    dz_um = 2 * radius_um / n_slices
    step = np.exp(2j * math.pi * dz_um * kz)
    field = np.ones((size, size), dtype=complex)
    for j in range(n_slices):  # from the top (z = +R) down to the bottom (z = -R)
        top_um, bottom_um = radius_um - j * dz_um, radius_um - (j + 1) * dz_um
        length_um = np.clip(np.minimum(half_chord_um, top_um) - np.maximum(-half_chord_um, bottom_um), 0.0, None)
        field = np.fft.ifft2(np.fft.fft2(field * np.exp(1j * k0_um * delta_n * length_um)) * step)
    return field


@lru_cache(maxsize=16)
def _cached_exit_field(radius_um, delta_n, wavelength_nm, n_medium) -> np.ndarray:
    """Exit field minus the unscattered 1, on a fixed grid of 2 R + 16 um (cached, read-only)."""
    size = int(64 * math.ceil((2 * radius_um + 16.0) / SPHERE_GRID_UM / 64))
    scattered = _sphere_exit_field(radius_um, delta_n, wavelength_nm, n_medium, SPHERE_GRID_UM, size) - 1.0
    scattered.flags.writeable = False
    return scattered


@lru_cache(maxsize=32)
def _exit_spectrum(radius_um, delta_n, wavelength_nm, n_medium, size) -> np.ndarray:
    """FFT of the exit field on a size x size patch: the scattered part padded or cropped, plus 1."""
    scattered = _cached_exit_field(radius_um, delta_n, wavelength_nm, n_medium)
    field = np.ones((size, size), dtype=complex)
    n = min(size, scattered.shape[0])
    a, b = (size - n) // 2, (scattered.shape[0] - n) // 2
    field[a:a + n, a:a + n] += scattered[b:b + n, b:b + n]
    spectrum = sfft.fft2(field.astype(np.complex64))
    spectrum.flags.writeable = False
    return spectrum


def _ring_sources(optics: TransmittedOptics) -> list[tuple[float, float]]:
    """(radius per um, weight) of rings of illumination directions filling the condenser disk (or annulus)."""
    radius = optics.condenser_na / (optics.wavelength_nm / 1000.0)
    if radius == 0.0:
        return [(0.0, 1.0)]
    if optics.condenser_inner_na >= optics.condenser_na:  # an annulus fully blocked by the diaphragm
        return [(0.0, 0.0)]
    edges = np.linspace(optics.condenser_inner_na / (optics.wavelength_nm / 1000.0), radius, SPHERE_RINGS + 1)
    return [(0.5 * (a + b), math.pi * (b * b - a * a)) for a, b in zip(edges[:-1], edges[1:])]


def _patch_size(radius_um: float, defocus_um: float, optics: TransmittedOptics) -> int:
    """Grid points across the sphere patch: the sphere plus the spread of its light at this defocus."""
    na, n = optics.objective_na, optics.medium_index
    spread = min(na / math.sqrt(max(n * n - na * na, 1e-9)), SPHERE_MAX_SPREAD)
    width_um = min(2 * (radius_um + abs(defocus_um) * spread) + 6.0, 48.0)
    return int(64 * math.ceil(width_um / SPHERE_GRID_UM / 64))


@lru_cache(maxsize=4)
def _ring_pupils(optics: TransmittedOptics, size: int) -> list[tuple[float, float, np.ndarray, np.ndarray]]:
    """Per ring of _ring_sources: (radius, weight, pupil_factor, kz - k) on the patch frequency grid, shifted
    by the ring's illumination direction (defocus-free part of defocused_pupil; 32 bit, cached)."""
    f = sfft.fftfreq(size, d=SPHERE_GRID_UM)
    k_um = optics.medium_index / (optics.wavelength_nm / 1000.0)
    rings = []
    for ring_radius, weight in _ring_sources(optics):
        f2 = (f[None, :] + ring_radius) ** 2 + f[:, None] ** 2
        inside = pupil_factor(f2, optics).astype(np.complex64)
        kz = (np.sqrt(np.clip(k_um**2 - f2, 0.0, None)) - k_um).astype(np.float32)
        rings.append((ring_radius, weight, inside, kz))
    return rings


@lru_cache(maxsize=256)
def sphere_profile(
    radius_um: float, material: str, optics: TransmittedOptics, defocus_um: float, camera_pixel_um: float,
) -> tuple[np.ndarray, np.ndarray]:
    """(r_um, contrast): exact image (brightfield or phase contrast) of one sphere minus the background,
    relative to the background, versus distance.

    defocus_um: from the sphere's lowest point to the focal plane, along the
    light. Abbe sum over rings of illumination directions; by symmetry one
    direction per ring suffices, followed by a rotational average. The
    image is averaged over a camera pixel before the average.
    """
    size = _patch_size(radius_um, defocus_um, optics)
    delta_n = STRUCTURE_REFRACTIVE_INDEX[material] - optics.medium_index
    spectrum = _exit_spectrum(radius_um, delta_n, optics.wavelength_nm, optics.medium_index, size)
    image, background = np.zeros((size, size), dtype=np.float32), 0.0
    for ring_radius, weight, inside, kz in _ring_pupils(optics, size):
        pupil = inside * np.exp((2j * math.pi * defocus_um) * kz)
        image += np.float32(weight) * np.abs(sfft.ifft2(spectrum * pupil)) ** 2
        background += weight * abs(complex(defocused_pupil(ring_radius, 0.0, optics, defocus_um))) ** 2
    if background == 0.0:
        return np.array([0.0, 1.0]), np.zeros(2)
    box = np.sinc(sfft.fftfreq(size, d=SPHERE_GRID_UM) * camera_pixel_um).astype(np.float32)
    contrast = sfft.irfft2(sfft.rfft2(image / np.float32(background) - 1.0) * box[:, None] * box[None, :size // 2 + 1],
                           s=(size, size))
    return _rotational_average(contrast)


def _rotational_average(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean over rings one grid step wide around the patch center (where the sphere is): (r_um, mean)."""
    size = image.shape[0]
    x = np.arange(size) - size // 2
    r_bins = np.rint(np.hypot(x[None, :], x[:, None])).astype(np.intp)
    sums, counts = np.bincount(r_bins.ravel(), image.ravel()), np.bincount(r_bins.ravel())
    n = size // 2
    return np.arange(n) * SPHERE_GRID_UM, (sums[:n] / np.maximum(counts[:n], 1)).astype(np.float32)


def stamp_spheres(
    shape: tuple[int, int], pixel_um: float, spheres, optics: TransmittedOptics, focus_um: float,
) -> np.ndarray:
    """Sum of the spheres' exact contrast profiles at their positions (field center = (0, 0))."""
    out = np.zeros(shape, dtype=np.float32)
    center = shape[0] // 2
    for sphere in spheres:
        x_um, y_um, z_um = sphere.center_um
        radius_um = sphere.semi_axes_um[0]
        defocus_um = quantized_defocus_um(focus_um, z_um - radius_um)  # from the sphere's lowest point
        r_um, contrast = sphere_profile(radius_um, sphere.label, optics, defocus_um, pixel_um)
        reach_px = int(math.ceil(r_um[-1] / pixel_um))
        col, row = x_um / pixel_um + center, y_um / pixel_um + center
        rows = np.arange(max(0, int(row) - reach_px), min(shape[0], int(row) + reach_px + 2))
        cols = np.arange(max(0, int(col) - reach_px), min(shape[1], int(col) + reach_px + 2))
        if rows.size and cols.size:
            distance_um = np.hypot(rows[:, None] - row, cols[None, :] - col) * pixel_um
            out[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] += np.interp(distance_um, r_um, contrast, right=0.0)
    return out


def relative_image(cells: CellLayers, spheres, optics: TransmittedOptics, focus_um: float) -> np.ndarray:
    """Brightfield image relative to the clear background (1 = no specimen; never negative)."""
    shape = (cells.size_px, cells.size_px)
    contrast = cells.contrast(optics, focus_um) + stamp_spheres(shape, cells.pixel_um, spheres, optics, focus_um)
    return np.clip(1.0 + contrast, 0.0, None).astype(np.float32)
