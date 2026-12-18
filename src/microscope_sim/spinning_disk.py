"""Point spread function of a spinning-disk (Nipkow) confocal with a camera (CONFOCAL_PLAN C2a).

Scope: a semi-quantitative, didactic model (scalar Debye spots, as psf.py), built to show students the
disk's sectioning, its crosstalk haze in thick samples and why its fixed pinhole suits some lenses
better than others. It is not a vectorial (polarization) model, not a Monte Carlo model of scattering,
and not a model of one instrument's optics.

Model
-----
A disk of pinholes (diameter 2a at the sample, on a lattice of pitch p) sits in an image plane.
Microlenses focus the laser into each pinhole, taken here as a point source at the pinhole's centre
of the excitation spot h_exc; the emission is imaged back onto the disk, and the light that passes the
pinholes is imaged onto the camera. The disk turns during the exposure, so every lattice offset is
averaged. For a molecule at the origin and a camera pixel at q (both in sample coordinates):

    h_sd(q, d) = h_em(q, d) / E_em  *  S(q, d),     S = sum over lattice vectors M of g(q - M),

    g = [P (x) h_exc / E_exc]:  the fraction of the excitation spot inside a pinhole centered at q.

- The term M = 0 alone is the point-scan confocal with excitation and detection swapped. Its plane
  light equals the point scan's exactly, at every defocus, wavelength pair and pinhole size (P is
  symmetric, so the integral of h_em (P (x) h_exc) is the integral of h_exc (P (x) h_em)): 0.822 in focus
  for both at 63x / 1.40 and 1.75 AU, 488 -> 520 nm. The lateral shape differs: the disk's spot is the
  emission spot weighted by the flat-topped share g (FWHM 191 nm, as widefield), the point scan's the
  excitation spot weighted by the pinhole's share of the emission (178 nm).
- The terms M != 0 are **pinhole crosstalk**: a defocused excitation spot reaches neighbouring
  pinholes, and light from out of focus passes them. S is the lattice-periodized g, so its mean over
  the plane is the fill factor F = pi a^2 / p^2, and far from focus h_sd -> F h_em: a uniform haze of
  F times the widefield one (sectioning weakens in thick, dense samples).
- Normalization as confocal.py: averaged over the exposure every molecule receives the field's mean
  irradiance (the microlenses' and disk's transmission are photon-budget factors, C2a part 2), and the
  camera gets h_em times the pinholes' share: every plane's light is <= 1 and tends to F far out.

Point focus versus a filled pinhole (measured, 50 um pinhole; the real microlens spot lies between):
taking the laser to fill each pinhole uniformly instead (excitation P_n (x) h_exc) leaves the depth of
the section the same within 3 % (63x: 0.38 um either way, 100x: 0.25 / 0.26 um) and the far haze F
the same, but gives 21-26 % less in-focus light and a 3-8 % narrower spot (63x: 183 instead of
191 nm). So the point focus is the upper bound of the in-focus-to-haze contrast (up to 1.35x at
100x / 1.45, 1.26x at 63x) and the lower bound of lateral sharpness; neither difference is visible on
the camera's ~100 nm pixels as an edge, the brightness one is part of the photon budget.

Numerics
--------
S by Poisson summation (exact for the band-limited Debye spots): with G the reciprocal lattice,

    S(q) = F [1 + sum_{G != 0} P^(|G|) OTF_exc(|G|, d) J0(2 pi |G| q)],   P^(f) = 2 J1(2 pi f a) / (2 pi f a),

averaged over the lattice's orientation (J0 instead of exp(i G q)). OTF_exc is zero beyond
2 NA / lambda_exc, so the sum is finite (600-1200 shells on the app's grids). In focus the sum cancels
~100x down to g, so the forward transform integrates g piecewise linear exactly against each Bessel
function (`_hankel_weights`; the midpoint rule put S 1.5 % high there). Checked against the lattice
summed in real space: <= 0.3 %. Costs on the app's grids (512 px): the sum is computed only where the
spots hold their light (`support_radii`; beyond, S is its mean F: <= 5e-4 of a plane's light), two float32
Bessel matrices of <= ~16 MB built in <= 0.3 s; tables in steps of 16 planes (~0.15 s each,
confocal.py); against the point scan +0.1-0.3 s and +2-12 MB transient per dye on every lens (measured,
thin specimen), inside the browser's build margin (B15). A lattice needing over MAX_LATTICE_INDEX
reciprocal indices per axis (e.g. a pitch over ~70 um at the sample with 63x / 1.40) is refused
rather than built. The thick-specimen haze takes over from the exact disk PSF in geometric optics within
0.4 % (confocal.far_disk_transfer), and the quick preview (confocal.gaussian_confocal) is within 15 %
of the exact plane light from 0.5 um out (previews only, never a finished image).

Stated assumptions and conventions
----------------------------------
- A square lattice of pitch p averaged over orientation (the CSU disk is a constant-pitch spiral,
  locally about a lattice). No field edge: the lattice is infinite. Every pinhole gets the same power.
- Sizes: `NipkowDisk` holds the disk-plane values (um on the disk); at the sample both pinhole and
  pitch are divided by the magnification to the disk, so `disk_pitch_ratio` (pitch / pinhole diameter)
  is the same in both planes. CSU-W1: 50 um pinholes (datasheet), 500 um pitch: a placeholder (not in
  the datasheet), distinct from the CSU-X1's 253 um (literature; presets.CSU_X1_DISK).
- Scattered light: imaging.glow_weights, F (1 - b_exc b_em) of the widefield glow, a phenomenological
  rule (user decision C2a), not radiative transfer.
- Not modelled here: the disk's rotation against short exposures (stripes, C2b), the bypass path.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import j0, j1

SHELL_FREQUENCY_MARGIN = 1.02  # reciprocal shells kept up to this times the excitation cutoff 2 NA / lambda
HANKEL_GAUSS_POINTS = 4  # Gauss points per radial interval in the forward transform
SUPPORT_OUTSIDE = 1e-2  # light a plane may have beyond the radii where the lattice sum is computed
# (error: that light times |S - F|, ~0.05 out there: measured <= 5e-4 of the plane light, 3e-6 of the peak)
MAX_LATTICE_INDEX = 400  # reciprocal lattice indices per axis allowed (CSU-W1 on the app's lenses: 60-75)
SHELLS_PER_BLOCK = 256  # shells of the forward weights built at once (float64 work: 256 x n_r)


@dataclass(frozen=True)
class NipkowDisk:
    """A pinhole disk, in its own plane (um on the disk). The disk sits in an image plane of the sample, so
    pinholes and pitch both appear at the sample divided by the magnification M from the sample to the
    disk (the objective's, with a 1x side port; a camera relay behind the disk does not change it). Their
    ratio `pitch_ratio` (ConfocalOptics.disk_pitch_ratio) is therefore the same on the disk and at the
    sample, and so is the fill factor. `pitch_verified` False marks a placeholder figure."""

    name: str
    pinhole_um: float  # pinhole diameter on the disk
    pitch_um: float  # distance between neighbouring pinholes on the disk
    pitch_verified: bool = False

    @property
    def pitch_ratio(self) -> float:
        return self.pitch_um / self.pinhole_um

    @property
    def fill_factor(self) -> float:
        return fill_factor(self.pitch_ratio)

    def at_sample_um(self, magnification: float) -> tuple[float, float]:
        """(pinhole diameter, pitch) projected into the sample, um."""
        return self.pinhole_um / magnification, self.pitch_um / magnification


def fill_factor(pitch_ratio: float) -> float:
    """Share of the disk's area that is pinholes, pi a^2 / p^2, for a pitch of `pitch_ratio` pinhole
    diameters (CSU-W1: 500 / 50 um = 10, F = 0.8 %)."""
    return math.pi / (4.0 * pitch_ratio**2)


@lru_cache(maxsize=16)
def lattice_shells(pitch_nm: float, f_max_per_nm: float) -> tuple[np.ndarray, np.ndarray]:
    """(|G| per nm, number of lattice vectors) of the square lattice's reciprocal shells with
    0 < |G| <= f_max: G = (i, j) / pitch."""
    n_max = int(f_max_per_nm * pitch_nm) + 1
    if n_max > MAX_LATTICE_INDEX:
        raise ValueError(f"pitch {pitch_nm:.0f} nm needs {n_max} reciprocal shells per axis: too sparse a lattice "
                         f"for the Poisson sum (more than {MAX_LATTICE_INDEX}; real disks: 60-75)")
    i = np.arange(-n_max, n_max + 1)
    squares = (i[:, None] ** 2 + i[None, :] ** 2).ravel()
    squares = squares[(squares > 0) & (squares <= (f_max_per_nm * pitch_nm) ** 2)]
    values, counts = np.unique(squares, return_counts=True)
    return np.sqrt(values) / pitch_nm, counts.astype(float)


def _hankel_weights(f_per_nm: np.ndarray, r_nm: np.ndarray) -> np.ndarray:
    """W (n_f, n_r) with W @ g = the 2D Fourier transform at f of the radial profile g linear between its
    samples (zero beyond the last): each interval's J0(2 pi f r) 2 pi r integrated exactly enough by Gauss
    points (Filon-like). The midpoint rule, ~7 samples per Bessel period at the excitation cutoff, was ~3 %
    off there; the Poisson sum cancels ~100x in focus, so that put S 1.5 % high (now <= 0.1 %)."""
    step_nm = r_nm[1] - r_nm[0]
    weights = np.zeros((f_per_nm.size, r_nm.size), dtype=np.float32)
    nodes, gauss_weights = np.polynomial.legendre.leggauss(HANKEL_GAUSS_POINTS)
    for start in range(0, f_per_nm.size, SHELLS_PER_BLOCK):  # float64 work in blocks, float32 result
        shells = slice(start, start + SHELLS_PER_BLOCK)
        block = np.zeros((f_per_nm[shells].size, r_nm.size))
        for t, w in zip((nodes + 1.0) / 2.0, gauss_weights / 2.0):
            r = r_nm[:-1] + t * step_nm
            kernel = j0(2.0 * np.pi * np.multiply.outer(f_per_nm[shells], r)) * (2.0 * np.pi * r * step_nm * w)
            block[:, :-1] += (1.0 - t) * kernel
            block[:, 1:] += t * kernel
        weights[shells] = block
    return weights


class LatticeSum:
    """S(q, d) from g on the radii `r_nm` (module notes), for a pinhole of `pinhole_radius_nm` on a lattice of
    `pitch_nm`, with the reciprocal shells up to `f_max_per_nm` (the excitation's cutoff). The two Bessel
    matrices of the shells (forward transform, back sum) are computed once and serve every block of planes
    (float32, 9-26 MB on the app's grids, freed with the table)."""

    def __init__(self, r_nm: np.ndarray, pinhole_radius_nm: float, pitch_nm: float, f_max_per_nm: float) -> None:
        self.r_nm = np.asarray(r_nm, dtype=float)
        self.area_nm2 = math.pi * pinhole_radius_nm**2
        self.fill = self.area_nm2 / pitch_nm**2
        f, self.counts = lattice_shells(float(pitch_nm), float(f_max_per_nm))
        self.bessel = j0(2.0 * np.pi * np.multiply.outer(f, self.r_nm)).astype(np.float32)  # back: S at each r
        self.forward = _hankel_weights(f, self.r_nm)  # g^ at each shell

    def __call__(self, pinhole_rows: np.ndarray) -> np.ndarray:
        """S, shape (n_z, n_r), from g (`pinhole_rows`: the excitation's fraction inside a pinhole centered at
        each radius, one row per plane). The mean F comes from the geometry, not from the rows, so a spot
        cut by the end of the radial grid still averages to F."""
        rows = np.atleast_2d(np.asarray(pinhole_rows, dtype=float))
        transforms = rows @ self.forward.T / self.area_nm2  # P^ OTF_exc per shell
        return self.fill * (1.0 + (transforms * self.counts) @ self.bessel)


def lattice_sum(pinhole_rows: np.ndarray, r_nm: np.ndarray, pinhole_radius_nm: float, pitch_nm: float,
                f_max_per_nm: float) -> np.ndarray:
    """`LatticeSum` for one set of rows."""
    return LatticeSum(r_nm, pinhole_radius_nm, pitch_nm, f_max_per_nm)(pinhole_rows)


def disk_rows(excitation_pinhole_rows: np.ndarray, detection_rows: np.ndarray, lattice: "LatticeSum",
              detection_energy_nm2: float) -> np.ndarray:
    """Spinning-disk PSF h_sd = h_em / E_em * S per nm^2 (module notes), from g (the excitation's share
    inside a pinhole, `excitation_pinhole_rows`) and the widefield detection rows (h(0, 0) = 1). S is
    computed on the lattice's radii (`support_radii`); beyond them it is its mean F."""
    detection = np.atleast_2d(detection_rows) / detection_energy_nm2
    n = lattice.r_nm.size
    s = np.full(detection.shape, lattice.fill)
    s[:, :n] = lattice(np.atleast_2d(excitation_pinhole_rows)[:, :n])
    return detection * s


def support_radii(r_nm: np.ndarray, *row_sets: np.ndarray, outside: float = SUPPORT_OUTSIDE) -> int:
    """Number of radii (from the centre) beyond which every plane of every row set holds less than `outside`
    of its light. The lattice sum is computed only there; further out S is set to its mean F, an error of
    that light times |S - F| (small out there: <= 5e-4 of the plane light at 1e-2, 40x / 1.20 W and 63x).
    The radial grids reach the field's corner (~70 um at 40x), the spots' light mostly far less, so this
    halves to quarters the two Bessel matrices (40x / 1.20 W: 67 -> 16 MB)."""
    step_nm = r_nm[1] - r_nm[0]
    ring = np.where(r_nm == 0.0, np.pi * (step_nm / 2.0) ** 2, 2.0 * np.pi * r_nm * step_nm)
    last = 1
    for rows in row_sets:
        light = np.cumsum(np.abs(np.atleast_2d(rows)) * ring, axis=1)
        total = np.maximum(light[:, -1:], 1e-300)
        inside = light >= (1.0 - outside) * total
        last = max(last, int(np.argmax(inside, axis=1).max()) + 2)
    return min(last, r_nm.size)


def pinhole_transform(f_per_nm: np.ndarray, pinhole_radius_nm: float) -> np.ndarray:
    """P^(f) / P^(0) of a uniform disk of this radius: 2 J1(x) / x, x = 2 pi f a."""
    x = 2.0 * np.pi * np.asarray(f_per_nm, dtype=float) * pinhole_radius_nm
    return np.where(x == 0.0, 1.0, 2.0 * j1(x) / np.where(x == 0.0, 1.0, x))
