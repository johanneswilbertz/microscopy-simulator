"""Confocal point spread function of a point-scanning microscope (DESIGN §3.2).

For incoherent fluorescence a confocal image is still linear and shift-invariant in 3D, so it is
the same plane-by-plane sum as the widefield image (imaging.py); only the PSF changes. This module
builds that PSF from the widefield Debye profiles (psf.py): no new diffraction integral is needed,
and the result is an ordinary `psf.ScaledProfiles` table that `psf.PixelIntegrator` and the OTF
code take unchanged.

Model
-----
- **Point scan.** The laser focuses to the excitation spot h_exc (at the laser wavelength); the
  light a molecule emits is imaged onto a pinhole, which passes the fraction T of its detection spot
  h_em (at the detected wavelength):

      h_c(r, z) = h_exc(r, z) / E_exc  *  T(r, z),      T = [h_em (x) P](r, z) / E_em,

  with P the pinhole disk projected into the sample and E the light in one PSF plane
  (psf.psf_plane_energy_nm2). h_exc / E_exc integrates to 1 over a plane: averaged over the scan,
  the molecule receives the mean irradiance of the field, as in widefield. T lies between 0 and 1,
  so a plane of h_c holds at most the light of a widefield plane.
- **Optical sectioning comes out by itself.** In focus the plane integral of h_c is about the
  pinhole's share of the Airy pattern (0.84 at 1 AU); defocused, the detection spot spreads beyond
  the pinhole, T falls, and the plane integral falls (about as 1/z^2 far from focus). An open
  pinhole (T -> 1) leaves h_exc alone: no sectioning and no gain in resolution. (It is not
  h_exc * h_em: that is the limit of a closed pinhole, which passes no light.)
- **Airy units.** 1 AU = 1.22 lambda_det / NA, the diameter of the Airy disk to its first dark ring,
  at the sample. The same pinhole is a different number of AU with every lens and color.
- **Measured behaviour** (63x / 1.40 oil, 488 -> 520 nm; converged to < 0.2 % in radial step and
  sub-samples): in-focus light 0.68 at 1 AU; axial on-axis width 1/1.29 of widefield at 1 AU,
  1/1.44 for a closed pinhole (1/1.39 without the Stokes shift). The often quoted ~1.4 is the
  closed-pinhole limit. Lateral width (FWHM) 191 nm widefield, 176 nm at 1 AU, 134 nm at 0.2 AU:
  on the 63x camera grid (103 nm pixels) the lateral gain hardly shows, as on a real camera-based
  confocal; a scanner shows it only zoomed in (C1b).

Simplifications (each checked to be invisible or stated where it acts)
---------------------------------------------------------------------
- As psf.py: scalar, uniform pupil (also a uniformly filled excitation pupil), one wavelength each
  for excitation and detection, no axial colour error of the lens.
- **Dye saturation (C1b, point scan only).** A molecule excited at the rate k emits in proportion to
  its excited fraction k tau / (1 + k tau) (a two-level dye; triplet states are not modelled). With
  s = k tau at the peak of the ideal in-focus spot (microscope.peak_excited_fraction), each point of
  the spot excites as h / (1 + s h) instead of h (h = 1 at the peak): the bright core flattens, the
  wings do not, so the effective spot widens (resolution is lost) and the signal grows sub-linearly
  with power. In focus the spot's light falls to eta(s) of the linear value (`saturated_signal_fraction`:
  0.96 at s = 0.1, 0.72 at s = 1, 0.33 at s = 10); planes out of focus, lit more weakly, saturate less.
  The tables are built at fixed steps s_q (SATURATION_STEPS, cacheable like the pinhole steps); the
  microscope scales a dye's signal by eta(s) / eta(s_q), so the brightness follows the laser power
  smoothly between steps. Deep in the sample the aberrated spot's lower peak saturates less (its table
  keeps the ideal spot's peak as h = 1). Widefield and the spinning disk spread the light: no saturation.
- Linear excitation otherwise (DESIGN §3.9 check 5).
- **Depth (DESIGN §3.2 A2):** the excitation spot is computed for the laser's own travel into the sample
  (imaging.ProfileBuilder): at a depth step the laser has travelled the same distance as the
  emission, which is more of its shorter wavelengths, so its spot is more aberrated. Reading it from
  the emission's table instead would put the confocal peak 7 % off at 60 um and the section's light
  16 % at 100 um (63x oil into water). The confocal PSF is then blended between depth steps like the
  widefield one (depth.py, ~8 % in a peak between steps). A wrong immersion medium is exact too: each
  wavelength has its own table (psf.table_wavelength_nm).
- **Scattering (DESIGN §3.2 A5, imaging.py):** a confocal's excitation is a focused beam, so its ballistic
  part decays as exp(-z / l_exc) on top of the emission's exp(-z / l_em). The scattered emission (the
  widefield glow, Gaussian of sigma = depth) is dropped: a 1 AU pinhole passes ~1e-4 of it.
  Scattered excitation that lights molecules out of focus is not modelled (the pinhole rejects most
  of their light as well).
- **Spinning disk (C2a, spinning_disk.py):** `ConfocalOptics.disk_pitch_ratio` makes the same
  setup a Nipkow disk with a camera: h_sd = h_em / E_em * S, S the lattice-periodized share of the
  excitation inside a pinhole (the crosstalk through neighbouring pinholes; far from focus the fill
  factor F times the widefield haze). Its glow is F times the widefield one.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import sparse

from scipy.special import j0, j1

from microscope_sim.psf import PSF_TAIL_RADII, ScaledProfiles, psf_plane_energy_nm2, radial_psf
from microscope_sim.spinning_disk import SHELL_FREQUENCY_MARGIN, LatticeSum, disk_rows, fill_factor, support_radii

AIRY_UNIT_FACTOR = 1.22  # 1 AU = 1.22 lambda / NA (Airy disk diameter to the first dark ring)
_OVERLAP_ROWS_PER_STEP = 1024  # rows of the overlap matrix built per step (~50 ms natively)
_PLANES_PER_STEP = 64  # planes multiplied by the overlap matrix per step
_DISK_PLANES_PER_STEP = 16  # a spinning disk's lattice sum per step (~0.15 s at 40x / 1.20 W, 1155 shells)
LATTICE_RADII_BUCKET = 64  # a disk lattice's radii, rounded up: depth steps with nearly the same support share it


# Saturation steps s_q of the confocal tables (geometric, x1.6: eta changes ~10 % per step); below
# LINEAR_SATURATION the tables stay linear (eta > 0.97, the brightness is still corrected exactly).
SATURATION_STEPS: tuple[float, ...] = tuple(round(0.1 * 1.6**i, 3) for i in range(16))  # 0.1 .. ~115
LINEAR_SATURATION = 0.07
_AIRY_V = np.linspace(1e-6, 200.0, 20001)  # optical radius v = 2 pi NA r / lambda
_AIRY = (2.0 * j1(_AIRY_V) / _AIRY_V) ** 2


@lru_cache(maxsize=256)
def _saturated_fraction(s: float) -> float:
    tail = 2.0 * (j0(_AIRY_V[-1]) ** 2 + j1(_AIRY_V[-1]) ** 2)  # light beyond v = 200 (linear there)
    return float((np.trapezoid(_AIRY * _AIRY_V / (1.0 + s * _AIRY), _AIRY_V) + tail) / 2.0)


def saturated_signal_fraction(peak_excited_fraction: float) -> float:
    """eta(s): the light an in-focus Airy excitation spot excites, relative to linear excitation, at peak
    k tau = s: the integral of h / (1 + s h) over the plane / that of h (the Airy energy, 2 in v units)."""
    s = float(peak_excited_fraction)
    return 1.0 if s <= 0.0 else _saturated_fraction(float(f"{s:.4g}"))


_SPOT_STEP = 0.01  # radial step of the in-focus spots, in units of lambda_det / NA
_SPOT_RADII = 600  # out to 6 lambda_det / NA: the pinhole's transmission T is negligible beyond


@lru_cache(maxsize=64)
def _in_focus_spots(pinhole_au: float, wavelength_ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """(h_exc, h_exc x T x r) of the in-focus Airy spots on radii in lambda_det / NA: the excitation
    (`wavelength_ratio` = lambda_det / lambda_exc) and the pinhole's transmission T of the detection spot."""
    r = np.arange(_SPOT_RADII) * _SPOT_STEP
    v = 2.0 * np.pi * np.maximum(r, 1e-9)
    h_det, h_exc = (2.0 * j1(v) / v) ** 2, (2.0 * j1(v * wavelength_ratio) / (v * wavelength_ratio)) ** 2
    overlap = ring_overlap_matrix(_SPOT_STEP, _SPOT_RADII, pinhole_au * AIRY_UNIT_FACTOR / 2.0)
    return h_exc, h_exc * np.asarray(overlap @ h_det) * r


def pinhole_signal_fraction(peak_excited_fraction: float, pinhole_au: float | None,
                            detection_wavelength_nm: float, excitation_wavelength_nm: float) -> float:
    """The in-focus confocal signal at peak k tau = s relative to linear excitation, through this pinhole:
    the integral of h_exc / (1 + s h_exc) x T over the plane / that of h_exc x T. A pinhole collects mostly
    the flattened core, so its signal saturates more than the spot's light (`saturated_signal_fraction`,
    the open pinhole): at 1 AU 0.67 instead of 0.72 at s = 1."""
    s = float(peak_excited_fraction)
    if s <= 0.0:
        return 1.0
    if pinhole_au is None:
        return saturated_signal_fraction(s)
    h_exc, weights = _in_focus_spots(round(pinhole_au, 4), round(detection_wavelength_nm / excitation_wavelength_nm, 4))
    return float(np.sum(weights / (1.0 + s * h_exc)) / np.sum(weights))


def saturation_step(peak_excited_fraction: float) -> float:
    """The table step s_q for this peak k tau: 0 (linear) below LINEAR_SATURATION, else the nearest step
    in log s."""
    if peak_excited_fraction < LINEAR_SATURATION:
        return 0.0
    steps = np.array(SATURATION_STEPS)
    return float(steps[np.argmin(np.abs(np.log(steps / peak_excited_fraction)))])


@dataclass(frozen=True)
class ConfocalOptics:
    """What makes an imaging.ImagingSetup a confocal (None there = widefield): a point scan, or with
    `disk_pitch_ratio` a spinning disk with a camera (spinning_disk.py). `saturation`: the point scan's
    dye saturation step s_q (0 = linear; `saturation_step`)."""

    excitation_wavelength_nm: float
    pinhole_au: float | None = 1.0  # pinhole diameter in Airy units; None = wide open (no sectioning)
    disk_pitch_ratio: float | None = None  # spinning disk: pinhole pitch in pinhole diameters (None: point scan)
    saturation: float = 0.0

    def __post_init__(self) -> None:
        if self.disk_pitch_ratio is not None and self.pinhole_au is None:
            raise ValueError("a spinning disk has pinholes (pinhole_au None is a point scan's open pinhole)")
        if self.saturation and self.disk_pitch_ratio is not None:
            raise ValueError("a spinning disk's spread light does not saturate the dye")

    @property
    def fill_factor(self) -> float | None:
        """The disk's share of pinhole area (None: point scan)."""
        return None if self.disk_pitch_ratio is None else fill_factor(self.disk_pitch_ratio)


def disk_lattice(r_nm: np.ndarray, n_support: int, pinhole_au: float, disk_pitch_ratio: float,
                 excitation_wavelength_nm: float, detection_wavelength_nm: float,
                 numerical_aperture: float) -> LatticeSum:
    """The pinhole lattice sum of a spinning disk on the first `n_support` radii of `r_nm` (support_radii;
    rounded up to LATTICE_RADII_BUCKET radii), shells up to the laser spot's cutoff. The last one is
    kept (`_cached_lattice`): the depth steps of a dye share it (63x, 2 steps: 1.1 -> 0.5 s)."""
    n_radii = min(r_nm.size, -(-n_support // LATTICE_RADII_BUCKET) * LATTICE_RADII_BUCKET)
    radius_nm = pinhole_radius_nm(pinhole_au, detection_wavelength_nm, numerical_aperture)
    return _cached_lattice(float(r_nm[1] - r_nm[0]), n_radii, radius_nm, 2.0 * radius_nm * disk_pitch_ratio,
                           SHELL_FREQUENCY_MARGIN * 2.0 * numerical_aperture / excitation_wavelength_nm)


@lru_cache(maxsize=1)
def _cached_lattice(radial_step_nm: float, n_radii: int, radius_nm: float, pitch_nm: float,
                    f_max_per_nm: float) -> LatticeSum:
    """One LatticeSum (<= ~16 MB, 40x / 1.20 W) kept between calls; it is never changed after it is built."""
    return LatticeSum(np.arange(n_radii) * radial_step_nm, radius_nm, pitch_nm, f_max_per_nm)


def airy_unit_nm(detection_wavelength_nm: float, numerical_aperture: float) -> float:
    """One Airy unit at the sample: the Airy disk's diameter, 1.22 lambda_det / NA (nm)."""
    return AIRY_UNIT_FACTOR * detection_wavelength_nm / numerical_aperture


def pinhole_radius_nm(pinhole_au: float, detection_wavelength_nm: float, numerical_aperture: float) -> float:
    """Radius of a pinhole of `pinhole_au` Airy units, projected into the sample (nm)."""
    return 0.5 * pinhole_au * airy_unit_nm(detection_wavelength_nm, numerical_aperture)


def pinhole_au_from_um(pinhole_um: float, total_magnification: float, detection_wavelength_nm: float,
                       numerical_aperture: float) -> float:
    """Size in Airy units of a physical pinhole (diameter in um) behind `total_magnification`."""
    return pinhole_um * 1000.0 / total_magnification / airy_unit_nm(detection_wavelength_nm, numerical_aperture)


def _arc_inside_disk(r_nm: float, rp_nm: np.ndarray, radius_nm: float) -> np.ndarray:
    """Angle (rad) of the circle of radius r' (around the spot's center) that lies inside a disk of
    `radius_nm` centered r away: 2 arccos((r'^2 + r^2 - a^2) / (2 r r')), between 0 and 2 pi."""
    rp_nm = np.asarray(rp_nm, dtype=float)
    if r_nm == 0.0:
        return np.where(rp_nm < radius_nm, 2.0 * np.pi, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cosine = (rp_nm**2 + r_nm**2 - radius_nm**2) / (2.0 * r_nm * rp_nm)
    angle = 2.0 * np.arccos(np.clip(np.nan_to_num(cosine, nan=1.0, posinf=1.0, neginf=-1.0), -1.0, 1.0))
    return np.where(rp_nm == 0.0, np.where(r_nm < radius_nm, 2.0 * np.pi, 0.0), angle)


def ring_overlap_matrix(radial_step_nm: float, n_radii: int, radius_nm: float,
                        subsamples: int = 8) -> sparse.csr_matrix:
    """Sparse matrix K with (K @ h)[i] = the integral of a radial profile h over a disk of
    `radius_nm` whose center is r_i = i * radial_step_nm from the profile's center.

    h is sampled at the same radii r'_j = j * radial_step_nm, each sample standing for its radial bin
    (r'_j +- step / 2). Within a bin, the arc of each circle inside the disk times r' dr' is averaged
    over `subsamples` radii, so a bin that the disk's edge cuts counts with the part inside (a plain
    trapezoid sum misses ~4 % of a 1 AU disk at 10 nm steps). Only radii within `radius_nm` of r_i
    reach the disk, so K is a band, the same for every defocus plane: one sparse product per block
    of planes. Stored in float32: 2-5 MB at 1 AU on the app's grids, ~20 MB at 5 AU with the 10x
    and 40x lenses, so it is built when needed and not kept (`ring_overlap_steps`).
    """
    *_, matrix = ring_overlap_steps(radial_step_nm, n_radii, radius_nm, subsamples)
    return matrix


def ring_overlap_steps(radial_step_nm: float, n_radii: int, radius_nm: float,
                       subsamples: int = 8) -> Iterator[sparse.csr_matrix | None]:
    """`ring_overlap_matrix` in short steps: yields None after each block of rows, then the matrix."""
    rp_nm = np.arange(n_radii) * radial_step_nm
    offsets = ((np.arange(subsamples) + 0.5) / subsamples - 0.5) * radial_step_nm  # within one bin
    band = int(np.ceil(radius_nm / radial_step_nm)) + 2
    rows, cols, values = [], [], []
    for start in range(0, n_radii, _OVERLAP_ROWS_PER_STEP):
        for i in range(start, min(n_radii, start + _OVERLAP_ROWS_PER_STEP)):
            first = 0 if rp_nm[i] < radius_nm + radial_step_nm else max(0, i - band)
            j = np.arange(first, min(n_radii, i + band + 1))
            sub = rp_nm[j, None] + offsets[None, :]
            inside_bin = (sub >= 0.0) & (sub <= rp_nm[-1])  # bin 0 and the last bin are half bins
            sub = np.where(inside_bin, sub, 0.0)
            arc = _arc_inside_disk(float(rp_nm[i]), sub.ravel(), radius_nm).reshape(sub.shape)
            weight = (arc * sub * inside_bin).mean(axis=1) * radial_step_nm
            keep = weight > 0.0
            rows.append(np.full(int(keep.sum()), i, dtype=np.intp))
            cols.append(j[keep].astype(np.intp))
            values.append(weight[keep].astype(np.float32))
        yield None
    yield sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                            shape=(n_radii, n_radii), dtype=np.float32)


def pinhole_transmission(detection_rows: np.ndarray, overlap: sparse.csr_matrix, energy_nm2: float) -> np.ndarray:
    """T(r, z): the fraction of each plane's detection spot (rows of h_em with h(0, 0) = 1) that passes
    a pinhole centered r away, shape (n_z, n_r). `energy_nm2`: light in one plane (psf_plane_energy_nm2)."""
    return np.asarray((overlap @ np.atleast_2d(np.asarray(detection_rows, dtype=float)).T).T) / energy_nm2


def confocal_rows(excitation_rows: np.ndarray, detection_rows: np.ndarray, radial_step_nm: float,
                  excitation_wavelength_nm: float, detection_wavelength_nm: float, numerical_aperture: float,
                  pinhole_au: float | None, disk_pitch_ratio: float | None = None) -> np.ndarray:
    """Point-scan confocal PSF h_c(r, z) = h_exc / E_exc * T on the radii j * radial_step_nm, (n_z, n_r);
    with `disk_pitch_ratio` the spinning disk's h_sd = h_em / E_em * S (spinning_disk.py).

    `excitation_rows` / `detection_rows`: widefield profiles (h(0, 0) = 1) at the laser and the
    detected wavelength, on the same radii and planes. h_c is per nm^2: its plane integral is the
    fraction of a widefield plane's light that the confocal detects (<= 1). `pinhole_au` None: open (T = 1).
    """
    excitation = np.atleast_2d(excitation_rows) / psf_plane_energy_nm2(excitation_wavelength_nm, numerical_aperture)
    if pinhole_au is None:
        return excitation
    n_radii = np.shape(detection_rows)[-1]
    radius_nm = pinhole_radius_nm(pinhole_au, detection_wavelength_nm, numerical_aperture)
    overlap = ring_overlap_matrix(radial_step_nm, n_radii, radius_nm)
    detection_energy = psf_plane_energy_nm2(detection_wavelength_nm, numerical_aperture)
    if disk_pitch_ratio is not None:
        r_nm = np.arange(n_radii) * radial_step_nm
        lattice = disk_lattice(r_nm, support_radii(r_nm, excitation, detection_rows), pinhole_au, disk_pitch_ratio,
                               excitation_wavelength_nm, detection_wavelength_nm, numerical_aperture)
        share = np.asarray((overlap @ excitation.T).T)  # g: the excitation's share inside a pinhole
        return disk_rows(share, detection_rows, lattice, detection_energy)
    return excitation * pinhole_transmission(detection_rows, overlap, detection_energy)


def confocal_row_steps(excitation_rows: np.ndarray, detection_rows: np.ndarray, radial_step_nm: float,
                       excitation_wavelength_nm: float, detection_wavelength_nm: float, numerical_aperture: float,
                       pinhole_au: float | None, disk_pitch_ratio: float | None = None) -> Iterator[np.ndarray | None]:
    """`confocal_rows` in short steps (a spinning disk's lattice sum in blocks of planes): yields None after
    each, then the rows. One overlap matrix and one lattice serve every block."""
    n_rows = np.shape(excitation_rows)[0]
    if pinhole_au is None or disk_pitch_ratio is None:
        yield confocal_rows(excitation_rows, detection_rows, radial_step_nm, excitation_wavelength_nm,
                            detection_wavelength_nm, numerical_aperture, pinhole_au)
        return
    n_radii = np.shape(detection_rows)[-1]
    overlap = ring_overlap_matrix(radial_step_nm, n_radii,
                                  pinhole_radius_nm(pinhole_au, detection_wavelength_nm, numerical_aperture))
    r_nm = np.arange(n_radii) * radial_step_nm
    lattice = disk_lattice(r_nm, support_radii(r_nm, excitation_rows, detection_rows), pinhole_au, disk_pitch_ratio,
                           excitation_wavelength_nm, detection_wavelength_nm, numerical_aperture)
    exc_energy = psf_plane_energy_nm2(excitation_wavelength_nm, numerical_aperture)
    det_energy = psf_plane_energy_nm2(detection_wavelength_nm, numerical_aperture)
    rows = np.empty((n_rows, n_radii))
    yield None
    for start in range(0, n_rows, _DISK_PLANES_PER_STEP):
        block = slice(start, start + _DISK_PLANES_PER_STEP)
        share = np.asarray((overlap @ (np.asarray(excitation_rows[block]) / exc_energy).T).T)
        rows[block] = disk_rows(share, detection_rows[block], lattice, det_energy)
        yield None
    yield rows


def confocal_profiles(excitation: ScaledProfiles, detection: ScaledProfiles, z_um: np.ndarray,
                      excitation_wavelength_nm: float, detection_wavelength_nm: float, numerical_aperture: float,
                      pinhole_au: float | None, max_radius_nm: float,
                      disk_pitch_ratio: float | None = None, saturation: float = 0.0) -> ScaledProfiles:
    """`confocal_profile_steps` at once."""
    *_, profiles = confocal_profile_steps(excitation, detection, z_um, excitation_wavelength_nm,
                                          detection_wavelength_nm, numerical_aperture, pinhole_au, max_radius_nm,
                                          disk_pitch_ratio, saturation)
    return profiles


def confocal_profile_steps(excitation: ScaledProfiles, detection: ScaledProfiles, z_um: np.ndarray,
                           excitation_wavelength_nm: float, detection_wavelength_nm: float,
                           numerical_aperture: float, pinhole_au: float | None,
                           max_radius_nm: float,
                           disk_pitch_ratio: float | None = None,
                           saturation: float = 0.0) -> Iterator[ScaledProfiles | None]:
    """The point-scan PSF (or with `disk_pitch_ratio` the spinning disk's) of one dye as a
    `ScaledProfiles` table in units of its detected wavelength, so
    `psf.PixelIntegrator(..., wavelength_nm=detection_wavelength_nm, ...)` integrates it over the
    pixels unchanged. Yields None after each short step, then the table.

    `excitation` / `detection`: widefield tables holding the defocus values z_um at the laser and the
    detected wavelength (the same table when both hold them). `numerical_aperture`: the usable NA
    (ImagingSetup.usable_numerical_aperture, lower with a wrong immersion medium; DESIGN §3.2 A4).
    `pinhole_au` None: wide open (T = 1). `saturation`: the dye's step s_q (module docstring): the
    excitation h becomes h / (1 + s_q h). The integrator divides by the widefield plane energy E_det,
    so the values are h_c * E_det: each pixel then holds the integral of h_c over its area.

    `max_radius_nm`: the largest radius the pixels reach. The excitation table must reach it
    (ValueError otherwise: ask the profile table for the laser wavelength on the same grid; DESIGN §3.2 A3);
    beyond it, outside every pixel, the table is zero.
    """
    z_um = np.unique(np.asarray(z_um, dtype=float))
    radial_step_nm = detection.radial_step * detection_wavelength_nm
    n_radii = detection.values.shape[1]
    r_nm = np.arange(n_radii) * radial_step_nm
    exc_grid_nm = np.arange(excitation.values.shape[1]) * excitation.radial_step * excitation_wavelength_nm
    if exc_grid_nm[-1] < max_radius_nm or r_nm[-1] < max_radius_nm:
        raise ValueError("the profile tables do not reach the pixels' largest radius")
    excitation_rows = np.stack([np.interp(r_nm, exc_grid_nm, row, right=0.0)
                                for row in excitation.values[excitation.rows(z_um, excitation_wavelength_nm)]])
    if saturation:
        excitation_rows /= 1.0 + saturation * excitation_rows
    excitation_rows /= psf_plane_energy_nm2(excitation_wavelength_nm, numerical_aperture)
    if pinhole_au is not None:
        detection_rows = detection.values[detection.rows(z_um, detection_wavelength_nm)]
        for overlap in ring_overlap_steps(radial_step_nm, n_radii,
                                          pinhole_radius_nm(pinhole_au, detection_wavelength_nm, numerical_aperture)):
            yield None
        energy = psf_plane_energy_nm2(detection_wavelength_nm, numerical_aperture)
        lattice = None if disk_pitch_ratio is None else disk_lattice(
            r_nm, support_radii(r_nm, excitation_rows, detection_rows), pinhole_au, disk_pitch_ratio,
            excitation_wavelength_nm, detection_wavelength_nm, numerical_aperture)
        yield None
        per_step = _PLANES_PER_STEP if lattice is None else _DISK_PLANES_PER_STEP
        for start in range(0, z_um.size, per_step):
            block = np.s_[start:start + per_step]
            if lattice is None:
                excitation_rows[block] *= pinhole_transmission(detection_rows[block], overlap, energy)
            else:  # the excitation's share inside a pinhole, periodized by the lattice, times h_em / E_em
                share = np.asarray((overlap @ excitation_rows[block].T).T)
                excitation_rows[block] = disk_rows(share, detection_rows[block], lattice, energy)
            yield None
    energy = psf_plane_energy_nm2(detection_wavelength_nm, numerical_aperture)
    yield ScaledProfiles(detection.radial_step, z_um * 1000.0 / detection_wavelength_nm, excitation_rows * energy)


# --- Quick preview (no diffraction integral) -------------------------------------------------------

GAUSSIAN_CORE_SIGMA = 0.21  # in-focus core of a PSF as a Gaussian: sigma = 0.21 lambda / NA (Airy fit)


@lru_cache(maxsize=32)
def geometric_sigma_per_um(numerical_aperture: float, refractive_index: float) -> float:
    """Gaussian sigma per um of defocus with the same integral of I^2 as the geometric defocus spot
    of a uniform pupil (rays at r = z tan theta, sin theta = NA rho / n). That integral sets how much
    of a defocused spot a pinhole passes; at high NA the spot is brighter in its middle than a
    uniform disk (0.74 z at NA 1.40 oil instead of the disk's 1.19 z), at low NA both agree."""
    rho = (np.arange(20000) + 0.5) / 20000
    sine = numerical_aperture * rho / refractive_index
    tangent = sine / np.sqrt(1.0 - sine**2)
    intensity_z2 = rho / (np.pi * tangent * np.gradient(tangent, rho))  # I z^2 for unit light
    return float(np.sqrt(1.0 / (4.0 * np.pi * np.mean(intensity_z2 * 2.0 * rho))))


def gaussian_confocal(z_um: np.ndarray, excitation_wavelength_nm: float, detection_wavelength_nm: float,
                      numerical_aperture: float, refractive_index: float,
                      pinhole_au: float | None,
                      disk_pitch_ratio: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Quick-preview model of the point-scan PSF: (light per plane, lateral variance in um^2) at each z.

    Excitation and detection spots are Gaussians (core GAUSSIAN_CORE_SIGMA lambda / NA plus the
    geometric defocus spread); the pinhole, a disk of radius a, passes
    g = 1 - exp(-a^2 / (2 (s_exc^2 + s_det^2))) of the light, and the spot is the product of the
    excitation and the pinhole-widened detection Gaussian (a disk's variance per axis: a^2 / 4).
    Against the exact engine (63x / 1.40, 0.5-5 AU) the plane light is within 7 % beyond 1 um of
    focus and within 3 % beyond 2 um; in focus it is up to 30 % too high (no Airy rings) and at
    0.25-0.5 um up to 37 % too low. Good for the second a preview is shown; never used for a
    finished image.
    """
    z_um = np.abs(np.asarray(z_um, dtype=float))
    spread_um2 = (geometric_sigma_per_um(numerical_aperture, refractive_index) * z_um) ** 2
    exc_um2 = (GAUSSIAN_CORE_SIGMA * excitation_wavelength_nm / 1000.0 / numerical_aperture) ** 2 + spread_um2
    det_um2 = (GAUSSIAN_CORE_SIGMA * detection_wavelength_nm / 1000.0 / numerical_aperture) ** 2 + spread_um2
    if pinhole_au is None:
        return np.ones_like(z_um), exc_um2
    a_um = pinhole_radius_nm(pinhole_au, detection_wavelength_nm, numerical_aperture) / 1000.0
    light = 1.0 - np.exp(-a_um**2 / (2.0 * (exc_um2 + det_um2)))
    variance = 1.0 / (1.0 / exc_um2 + 1.0 / (det_um2 + a_um**2 / 4.0))
    if disk_pitch_ratio is None:
        return light, variance
    # spinning disk: crosstalk adds F of the widefield spot once the excitation spot reaches the
    # neighbouring pinholes (fitted to the exact disk at 63x / 1.40: within 10 % of its plane light)
    pitch_um = 2.0 * a_um * disk_pitch_ratio
    crosstalk = fill_factor(disk_pitch_ratio) * (1.0 - np.exp(-4.0 * exc_um2 / pitch_um**2))
    total = light + crosstalk
    return total, (light * variance + crosstalk * det_um2) / total


# --- Far from focus: the haze of thick specimens (C0c, slab_imaging.py) -----------------------------

FAR_KERNEL_MAX_X = 64.0  # f * |dz| beyond which the far-haze kernel is 0 (it is < 1e-4 of its peak there)
FAR_KERNEL_NODES = 4096
SMALL_PINHOLE = 0.1  # pinhole radius / spot radius below which the pinhole passes pi a^2 I (to ~1 %)


def _geometric_spot(u: np.ndarray, numerical_aperture: float, refractive_index: float) -> np.ndarray:
    """Geometric defocus spot of a uniform pupil at unit defocus: light per area (1 / um^2 at
    |dz| = 1 um) at u = r / |dz| = tan(theta); the same shape at every wavelength. The energy per du is
    proportional to u / (1 + u^2)^2 (slab_imaging's geometric haze), so the light per area is
    proportional to 1 / (1 + u^2)^2, out to u_max = NA / sqrt(n^2 - NA^2)."""
    u_max = numerical_aperture / np.sqrt(refractive_index**2 - numerical_aperture**2)
    energy = 0.5 * (1.0 - 1.0 / (1.0 + u_max**2))  # integral of u / (1 + u^2)^2 from 0 to u_max
    return np.where(u <= u_max, 1.0 / (1.0 + u**2) ** 2 / (2.0 * np.pi * energy), 0.0)


@lru_cache(maxsize=16)
def _far_kernel(numerical_aperture: float, refractive_index: float) -> tuple[np.ndarray, np.ndarray]:
    """(x, Phi(x)): Phi(x) = integral of I1(u)^2 J0(2 pi x u) 2 pi u du for the unit-defocus spot I1,
    so that the far transfer is pi a^2 / dz^2 Phi(f |dz|) (`far_confocal_transfer`)."""
    u_max = numerical_aperture / np.sqrt(refractive_index**2 - numerical_aperture**2)
    n_u = int(64 + 8 * FAR_KERNEL_MAX_X * u_max)
    u = (np.arange(n_u) + 0.5) * (u_max / n_u)
    weight = _geometric_spot(u, numerical_aperture, refractive_index) ** 2 * 2.0 * np.pi * u * (u_max / n_u)
    x = np.linspace(0.0, FAR_KERNEL_MAX_X, FAR_KERNEL_NODES)
    return x, np.concatenate([j0(2.0 * np.pi * np.multiply.outer(x[i:i + 512], u)) @ weight
                              for i in range(0, x.size, 512)])


def far_confocal_transfer(f_per_um: np.ndarray, defocus_um: float, numerical_aperture: float,
                          refractive_index: float, pinhole_radius_um: float | None,
                          disk_pitch_ratio: float | None = None) -> np.ndarray:
    """Transfer function of a far-defocused plane in a point-scan confocal (geometric optics), with
    the plane's light g(dz) at f = 0 (not 1 as in widefield: that shortfall is the sectioning).

    The excitation and the emission spot have the same geometric shape I, much wider than the pinhole:
    the pinhole passes pi a^2 I_em(r) of the light from r, so h_c = pi a^2 I^2 and
    g = pi a^2 integral I^2 dA, falling as 1 / dz^2. Open pinhole: h_c = I_exc (g = 1). A pinhole
    wider than SMALL_PINHOLE of the spot (only > ~5 AU at 10x near the geometric limit) is
    integrated exactly on a radial grid instead. A spinning disk (`disk_pitch_ratio`): `far_disk_transfer`.
    """
    f_per_um = np.asarray(f_per_um, dtype=float)
    d_um = abs(defocus_um)
    if disk_pitch_ratio is not None:
        return far_disk_transfer(f_per_um, d_um, numerical_aperture, refractive_index, pinhole_radius_um,
                                 disk_pitch_ratio)
    u_max = numerical_aperture / np.sqrt(refractive_index**2 - numerical_aperture**2)
    spot_um = d_um * u_max
    if pinhole_radius_um is not None and pinhole_radius_um < SMALL_PINHOLE * spot_um:
        x, phi = _far_kernel(numerical_aperture, refractive_index)
        return np.pi * pinhole_radius_um**2 / d_um**2 * np.interp(f_per_um * d_um, x, phi, right=0.0)
    n_r = int(64 + 8 * f_per_um.max() * spot_um)
    step_um = spot_um / n_r
    r_um = np.arange(n_r + 1) * step_um
    spot = _geometric_spot(r_um / d_um, numerical_aperture, refractive_index) / d_um**2
    if pinhole_radius_um is not None:
        spot = spot * (ring_overlap_matrix(step_um, r_um.size, pinhole_radius_um) @ spot)
    return _hankel(f_per_um, r_um, spot)


FAR_DISK_SHELL_X = 16.0  # lattice shells kept up to f |dz| u_max = this (the geometric spot's OTF is ~0 there)


def far_disk_transfer(f_per_um: np.ndarray, defocus_um: float, numerical_aperture: float, refractive_index: float,
                      pinhole_radius_um: float, disk_pitch_ratio: float) -> np.ndarray:
    """Transfer of a far-defocused plane on a spinning disk (geometric spots I for excitation and emission):
    h_sd = I_em S, with S the lattice-periodized share of I_exc inside a pinhole (spinning_disk.py), so its
    light at f = 0 tends to the fill factor F once the spot covers many pinholes. A pinhole narrower than
    SMALL_PINHOLE of the spot holds the share pi a^2 I_exc (as in `far_confocal_transfer`; error of order
    (a / spot)^2): no overlap matrix, whose rows are the slow part (bead block 63x: 12 of 20 s)."""
    f_per_um = np.asarray(f_per_um, dtype=float)
    d_um = abs(defocus_um)
    u_max = numerical_aperture / np.sqrt(refractive_index**2 - numerical_aperture**2)
    spot_um = d_um * u_max
    pitch_um = 2.0 * pinhole_radius_um * disk_pitch_ratio
    f_max = FAR_DISK_SHELL_X / spot_um
    step_um = min(spot_um / (64 + 8 * f_per_um.max() * spot_um), 1.0 / (8.0 * max(f_max, 1.0 / pitch_um)),
                  pinhole_radius_um / 2.0)
    r_um = np.arange(int((spot_um + 2.0 * pinhole_radius_um) / step_um) + 2) * step_um
    spot = _geometric_spot(r_um / d_um, numerical_aperture, refractive_index) / d_um**2
    if pinhole_radius_um < SMALL_PINHOLE * spot_um:
        share = np.pi * pinhole_radius_um**2 * spot
    else:
        share = ring_overlap_matrix(step_um, r_um.size, pinhole_radius_um) @ spot
    lattice = LatticeSum(r_um, pinhole_radius_um, pitch_um, f_max)
    return _hankel(f_per_um, r_um, spot * lattice(share)[0])


def _hankel(f_per_um: np.ndarray, r_um: np.ndarray, profile: np.ndarray) -> np.ndarray:
    """2D Fourier transform of a radial profile on r_j = j * step: sum of profile J0(2 pi f r) times the
    area of each sample's ring, 2 pi r_j step (the center sample: its disk of radius step / 2)."""
    step_um = r_um[1] - r_um[0]
    weight = profile * np.where(r_um == 0.0, np.pi * (step_um / 2.0) ** 2, 2.0 * np.pi * r_um * step_um)
    return np.concatenate([j0(2.0 * np.pi * np.multiply.outer(f_per_um[i:i + 256], r_um)) @ weight
                           for i in range(0, f_per_um.size, 256)])


def diffraction_confocal_transfer(f_per_um: np.ndarray, defocus_um: float, excitation_wavelength_nm: float,
                                  detection_wavelength_nm: float, numerical_aperture: float,
                                  refractive_index: float, pinhole_au: float | None,
                                  disk_pitch_ratio: float | None = None) -> np.ndarray:
    """Transfer function of a plane `defocus_um` from focus, with its light g at f = 0, from the exact
    radial Debye PSFs (few waves of defocus, where geometric optics is not yet good)."""
    return diffraction_confocal_transfers(f_per_um, np.array([defocus_um]), excitation_wavelength_nm,
                                          detection_wavelength_nm, numerical_aperture, refractive_index,
                                          pinhole_au, disk_pitch_ratio)[0]


def diffraction_confocal_transfers(f_per_um: np.ndarray, defocus_um: np.ndarray, excitation_wavelength_nm: float,
                                   detection_wavelength_nm: float, numerical_aperture: float,
                                   refractive_index: float, pinhole_au: float | None,
                                   disk_pitch_ratio: float | None = None) -> np.ndarray:
    """`diffraction_confocal_transfer` for several defocus values at once, shape (n_defocus, n_f): one
    radial grid (wide enough for the largest), one diffraction integral and one pinhole overlap matrix."""
    defocus_um = np.atleast_1d(np.asarray(defocus_um, dtype=float))
    f_per_um = np.asarray(f_per_um, dtype=float)
    tan_max = numerical_aperture / np.sqrt(refractive_index**2 - numerical_aperture**2)
    step_nm = detection_wavelength_nm / (16.0 * numerical_aperture)  # light within 0.2 % (1 % in focus)
    r_max_nm = (np.abs(defocus_um).max() * 1000.0 * tan_max
                + PSF_TAIL_RADII * detection_wavelength_nm / numerical_aperture)
    r_nm = np.arange(int(r_max_nm / step_nm) + 1) * step_nm
    rows = confocal_rows(radial_psf(r_nm, defocus_um, excitation_wavelength_nm, numerical_aperture, refractive_index),
                         radial_psf(r_nm, defocus_um, detection_wavelength_nm, numerical_aperture, refractive_index),
                         step_nm, excitation_wavelength_nm, detection_wavelength_nm, numerical_aperture,
                         pinhole_au, disk_pitch_ratio) * 1e6  # per nm^2 -> per um^2
    r_um = r_nm / 1000.0
    transfers = np.stack([_hankel(f_per_um, r_um, row) for row in rows])
    light = np.array([_hankel(np.zeros(1), r_um, row)[0] for row in rows])
    return transfers / np.maximum(light, 1.0)[:, None]  # an open pinhole's sum may overshoot 1 by ~0.1 %: g <= 1
