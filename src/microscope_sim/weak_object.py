"""Transmitted-light image formation for weak (faint, thin-layered) objects: transfer functions.

Physical model (partially coherent Koehler illumination, Hopkins / Streibl)
--------------------------------------------------------------------------
The condenser fills a disk of illumination angles up to NA_c. Each point of
it is a plane wave hitting the specimen from one direction; these waves are
mutually incoherent, so their images add in intensity (Abbe). The objective
passes spatial frequencies up to NA_o / lambda (pupil P).

A slab with phase phi(x, y) and amplitude loss alpha(x, y) transmits
t = exp(i phi - alpha) ~ 1 + i phi - alpha when both are small ("weak
object"). Keeping only terms linear in phi and alpha, the image becomes

    I(f) = delta(f) + H_phase(f) Phi(f) + H_abs(f) A(f)        (relative to the clear background)

    C(f)       = sum_s S(f_s) P(f_s + f) P*(f_s) / sum_s S(f_s) |P(f_s)|^2
    H_phase(f) = i (C(f) - C*(-f)) = -2 Im C(f)      (C is even for round pupils and sources)
    H_abs(f)   = -(C(f) + C*(-f)) = -2 Re C(f)

C is the weak-object transfer function: the overlap of the pupil with
itself, shifted by f, averaged over the condenser disk. Consequences:
- Cut-off: C vanishes beyond (NA_o + NA_c) / lambda. Opening the condenser
  extends the resolution limit.
- In focus the pupil is real, so Im C = 0: a pure phase object is invisible
  in focus in brightfield, at any condenser setting (to first order).
- Defocus d makes the pupil complex, P = exp(i 2 pi d (sqrt(n^2/lambda^2 -
  f^2) - n/lambda)), so phase becomes visible; the contrast reverses through
  focus (H_phase(-d) = -H_phase(d)). d is the distance from the slab to the
  focal plane ALONG THE LIGHT: positive when the focal plane lies downstream
  of the slab, where a positive phase bump (a converging lens) appears
  bright (transport-of-intensity equation). With light travelling towards
  +z, d = focus - slab height; in an inverted microscope the transmitted
  light comes down from the condenser (`light_direction = -1`), so a cell
  looks bright with the focus BELOW it.
- A thick specimen is a stack of slabs, each with its own defocus; their
  contributions add (first Born approximation: no multiple scattering).

Phase contrast (Zernike) uses the same formulas with a different source and
pupil: the condenser annulus lights the specimen from a ring of directions
(NA_c,inner .. NA_c), and the objective's phase ring multiplies the pupil by
a e^(i theta) where the annulus is imaged (a: ring amplitude, theta: quarter
wave). In focus, C then has an imaginary part, so phase objects are visible.
Light scattered by low spatial frequencies (large, smooth objects) still
falls on the ring and is treated like the direct light: large objects lose
contrast towards their middle ("shade-off") and are ringed by a bright halo.
If the annulus misses the ring (wrong annulus for the objective), the
effect is lost; if it lies outside the objective's NA, no direct light
enters at all (darkfield; second order in phase, not modelled here: the
weak-object image is then empty).

Limits: strictly valid for phase < ~0.5 rad per structure. A cell nucleus
reaches ~1-2 rad, so contrast there is approximate; `exact_thin_layer_image`
(slow, for tests) sums the full Abbe images to check the linear model.

Units: spatial frequencies in cycles per um; wavelength in vacuum; n is the
index of the medium the light travels in between slab and focus.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy.fft as sfft

RADIAL_SAMPLES = 256  # samples of C(|f|) between 0 and the cut-off
RADIAL_CACHE = 4096  # radial transfer tables kept (4 kB each)


@dataclass(frozen=True)
class TransmittedOptics:
    """Illumination and imaging geometry of transmitted light."""

    objective_na: float  # usable NA of the objective (presets NA, limited by the media: NA_eff)
    condenser_na: float  # illumination NA set by the condenser aperture diaphragm (0 = a point source)
    wavelength_nm: float
    medium_index: float  # refractive index between the slabs and the focal plane
    condenser_inner_na: float = 0.0  # > 0: an annulus (phase contrast) lights NA_c,inner .. NA_c
    ring_na: tuple[float, float] = (0.0, 0.0)  # objective phase ring zone (inner, outer NA); (0, 0) = none
    ring_amplitude: float = 1.0  # amplitude transmission of the phase ring
    ring_phase_rad: float = 0.0  # phase shift of the light passing the ring

    @property
    def pupil_radius_per_um(self) -> float:
        return self.objective_na / (self.wavelength_nm / 1000.0)

    @property
    def cutoff_per_um(self) -> float:
        """Highest spatial frequency in the image: (NA_o + NA_c) / lambda."""
        return (self.objective_na + self.condenser_na) / (self.wavelength_nm / 1000.0)


def pupil_factor(f2_per_um2, optics: TransmittedOptics) -> np.ndarray:
    """Focus-free objective pupil at |f|^2: 0 outside NA / lambda, a e^(i theta) on the phase ring, else 1."""
    f2 = np.asarray(f2_per_um2, dtype=float)
    to_na2 = (optics.wavelength_nm / 1000.0) ** 2
    ring = (f2 * to_na2 >= optics.ring_na[0] ** 2) & (f2 * to_na2 <= optics.ring_na[1] ** 2)
    factor = np.where(ring, optics.ring_amplitude * np.exp(1j * optics.ring_phase_rad), 1.0 + 0j)
    return np.where(f2 <= optics.pupil_radius_per_um**2, factor, 0.0)


def defocused_pupil(fx_per_um, fy_per_um, optics: TransmittedOptics, defocus_um: float) -> np.ndarray:
    """Objective pupil with defocus: pupil_factor(f) * exp(i 2 pi d (sqrt(n^2/lambda^2 - f^2) - n/lambda))."""
    f2 = np.asarray(fx_per_um) ** 2 + np.asarray(fy_per_um) ** 2
    k_um = optics.medium_index / (optics.wavelength_nm / 1000.0)
    kz = np.sqrt(np.clip(k_um**2 - f2, 0.0, None)) - k_um
    return pupil_factor(f2, optics) * np.exp(2j * math.pi * defocus_um * kz)


def condenser_source(optics: TransmittedOptics, n_radial: int = 24, n_angular: int = 48):
    """(fx, fy, weight) of illumination directions: the condenser disk (or annulus), midpoint rule in polar cells.

    Weights are the cell areas (a uniformly filled aperture). NA_c = 0: one on-axis plane wave.
    """
    radius = optics.condenser_na / (optics.wavelength_nm / 1000.0)
    if radius == 0.0:
        return np.zeros(1), np.zeros(1), np.ones(1)
    if optics.condenser_inner_na >= optics.condenser_na:  # an annulus fully blocked by the diaphragm
        return np.zeros(1), np.zeros(1), np.zeros(1)
    edges = np.linspace(optics.condenser_inner_na / (optics.wavelength_nm / 1000.0), radius, n_radial + 1)
    r = 0.5 * (edges[1:] + edges[:-1])
    theta = (np.arange(n_angular) + 0.5) * 2 * math.pi / n_angular
    area = 0.5 * (edges[1:] ** 2 - edges[:-1] ** 2) * 2 * math.pi / n_angular
    rr, tt = np.meshgrid(r, theta, indexing="ij")
    return (rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel(), np.repeat(area, n_angular)


def cross_coefficient(f_per_um: np.ndarray, optics: TransmittedOptics, defocus_um: float) -> np.ndarray:
    """C(|f|) along a radius (complex): the condenser-averaged overlap of the pupil with its shifted copy."""
    sx, sy, weight = condenser_source(optics)
    p_source = defocused_pupil(sx, sy, optics, defocus_um)
    background = np.sum(weight * np.abs(p_source) ** 2)
    if background == 0.0:  # no illumination reaches the objective (all of it outside the pupil)
        return np.zeros(np.shape(f_per_um), dtype=complex)
    shifted = defocused_pupil(sx[None, :] + np.asarray(f_per_um)[:, None], sy[None, :], optics, defocus_um)
    return (shifted * (weight * np.conj(p_source))[None, :]).sum(axis=1) / background


def direct_light_na2(optics: TransmittedOptics) -> float:
    """sum_s S |P(s)|^2 in NA^2 units: the illuminated area (pi NA_c^2 for an open condenser
    inside the objective NA) weighted by how much of it the objective passes (ring: a^2; outside: 0)."""
    sx, sy, weight = condenser_source(optics)
    transmitted = np.abs(pupil_factor(sx**2 + sy**2, optics)) ** 2
    return float(np.sum(weight * transmitted)) * (optics.wavelength_nm / 1000.0) ** 2


@lru_cache(maxsize=16)
def _radial_pairs(optics: TransmittedOptics) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(radial sample, kz difference, complex weight) of every (source point, shifted pupil point) pair inside
    the pupil.

    The defocus-free part of cross_coefficient along the radial samples:
    C(f) = sum over pairs of weight x exp(i 2 pi d (kz(s + f) - kz(s))), with
    weight = S(s) P0(s + f) P0*(s) / background (P0: pupil_factor). Source
    and pupil are mirror-symmetric about the frequency axis, so only source
    points with s_y > 0 are kept, with doubled weight.
    """
    f_per_um = np.linspace(0.0, optics.cutoff_per_um, RADIAL_SAMPLES)
    sx, sy, weight = condenser_source(optics)
    radius2, k_um = optics.pupil_radius_per_um**2, optics.medium_index / (optics.wavelength_nm / 1000.0)
    p_source = pupil_factor(sx**2 + sy**2, optics)
    background = float(np.sum(weight * np.abs(p_source) ** 2))
    if background == 0.0:
        return np.zeros(0, dtype=np.intp), np.zeros(0), np.zeros(0, dtype=complex)
    half = (p_source != 0) & (sy >= 0.0)
    sx, sy, p_source = sx[half], sy[half], p_source[half]
    weight = np.where(sy > 0.0, 2.0, 1.0) * weight[half] / background
    shifted2 = (sx[None, :] + f_per_um[:, None]) ** 2 + sy[None, :] ** 2
    rows, cols = np.nonzero(shifted2 <= radius2)
    f2 = shifted2[rows, cols]
    kz = np.sqrt(np.clip(k_um**2 - f2, 0.0, None)) - np.sqrt(k_um**2 - sx[cols] ** 2 - sy[cols] ** 2)
    return rows, kz, weight[cols] * pupil_factor(f2, optics) * np.conj(p_source[cols])


@lru_cache(maxsize=RADIAL_CACHE)
def radial_transfer(optics: TransmittedOptics, defocus_um: float) -> tuple[np.ndarray, np.ndarray]:
    """(H_phase, H_abs) along one radius, RADIAL_SAMPLES points from 0 to the cut-off (cached, read-only).

    Same as cross_coefficient on these samples, with the pupil geometry precomputed (_radial_pairs).
    """
    rows, dkz, weight = _radial_pairs(optics)
    angle = 2.0 * math.pi * defocus_um * dkz
    cos, sin = np.cos(angle), np.sin(angle)
    c = (np.bincount(rows, weight.real * cos - weight.imag * sin, minlength=RADIAL_SAMPLES)
         + 1j * np.bincount(rows, weight.real * sin + weight.imag * cos, minlength=RADIAL_SAMPLES))
    h_phase, h_abs = (-2.0 * c.imag).astype(np.float32), (-2.0 * c.real).astype(np.float32)
    for array in (h_phase, h_abs):
        array.flags.writeable = False
    return h_phase, h_abs


@lru_cache(maxsize=64)
def transfer_functions(
    optics: TransmittedOptics, defocus_um: float, pixel_um: float, shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """(H_phase, H_abs) on the rfft2 grid of an image of `shape` with `pixel_um` pixels (cached, read-only).

    C is computed along one radius and spread over the 2D grid by |f| (round
    pupil and condenser), which keeps a condenser or focus change cheap.
    """
    f_radial = np.linspace(0.0, optics.cutoff_per_um, RADIAL_SAMPLES)
    radial_phase, radial_abs = radial_transfer(optics, defocus_um)
    fy, fx = sfft.fftfreq(shape[0], d=pixel_um), sfft.rfftfreq(shape[1], d=pixel_um)
    f = np.hypot(fy[:, None], fx[None, :])
    h_phase = np.interp(f, f_radial, radial_phase, right=0.0).astype(np.float32)
    h_abs = np.interp(f, f_radial, radial_abs, right=0.0).astype(np.float32)
    for array in (h_phase, h_abs):
        array.flags.writeable = False
    return h_phase, h_abs


def weak_object_image(
    phase_rad: np.ndarray, amplitude_loss: np.ndarray, z_planes_um, focus_um: float,
    optics: TransmittedOptics, pixel_um: float, light_direction: int = 1,
) -> np.ndarray:
    """Intensity relative to the clear background (1 = no specimen) of a stack of slabs (n_z, y, x).

    Each slab is imaged with the transfer functions for its defocus
    d = light_direction x (focus - slab height) and the contributions add
    (module docstring). Simple and exact; brightfield.py has a faster
    version for the app.
    """
    shape = phase_rad.shape[1:]
    total = np.zeros((shape[0], shape[1] // 2 + 1), dtype=np.complex64)
    for j, z_um in enumerate(np.asarray(z_planes_um, dtype=float)):
        if not (phase_rad[j].any() or amplitude_loss[j].any()):
            continue
        h_phase, h_abs = transfer_functions(optics, round(light_direction * (focus_um - z_um), 6), pixel_um, shape)
        total += h_phase * sfft.rfft2(phase_rad[j]) + h_abs * sfft.rfft2(amplitude_loss[j])
    return 1.0 + sfft.irfft2(total, s=shape)


def exact_thin_layer_image(
    phase_rad: np.ndarray, amplitude_loss: np.ndarray, defocus_um: float, optics: TransmittedOptics,
    pixel_um: float,
) -> np.ndarray:
    """Reference: the full (non-linear) Abbe image of one slab, relative to the clear background. Slow.

    Sums |field|^2 over the same condenser points as the weak-object model;
    tilted illumination is handled by shifting the pupil (the image intensity
    does not depend on the tilt's phase ramp).
    """
    spectrum = np.fft.fft2(np.exp(1j * phase_rad - amplitude_loss))
    fy, fx = np.fft.fftfreq(phase_rad.shape[0], d=pixel_um), np.fft.fftfreq(phase_rad.shape[1], d=pixel_um)
    image, background = np.zeros(phase_rad.shape), 0.0
    for sx, sy, weight in zip(*condenser_source(optics)):
        pupil = defocused_pupil(fx[None, :] + sx, fy[:, None] + sy, optics, defocus_um)
        image += weight * np.abs(np.fft.ifft2(spectrum * pupil)) ** 2
        background += weight * abs(complex(defocused_pupil(sx, sy, optics, defocus_um))) ** 2
    return image / background
