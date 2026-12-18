"""Point spread function of a spinning-disk (Nipkow) confocal with a camera (CONFOCAL_PLAN C2a).

Model
-----
A disk of pinholes (diameter 2a at the sample, on a lattice of pitch p) sits in an image plane.
Microlenses focus the laser into each pinhole, so each pinhole is a point source of the excitation
spot h_exc; the emission is imaged back onto the disk, and the light that passes the pinholes is
imaged onto the camera. The disk turns during the exposure, so every lattice offset is averaged.
For a molecule at the origin and a camera pixel at q (both in sample coordinates), the image is

    h_sd(q, d) = h_em(q, d) / E_em  *  S(q, d),     S = sum over lattice vectors M of g(q - M),

    g = [P (x) h_exc / E_exc]:  the fraction of the excitation spot inside a pinhole centered at q.

- The term M = 0 alone is the point-scan confocal with excitation and detection swapped (confocal.py:
  h_exc / E_exc * T_em); in focus both are the same to the Stokes shift.
- The terms M != 0 are **pinhole crosstalk**: a defocused excitation spot reaches neighbouring
  pinholes, and light from out of focus passes them. S is the lattice-periodized g, so its mean over
  the plane is the fill factor F = pi a^2 / p^2 and far from focus h_sd -> F h_em: a uniform haze of F
  times the widefield one (sectioning weakens in thick, dense samples; F = 0.8 % on a CSU-W1).
- Normalization as confocal.py: averaged over the exposure every molecule receives the mean
  irradiance of the field (the microlenses' share of the laser is a photon-budget factor), so the
  in-focus plane holds the pinholes' share of the excitation spot (~0.85 at 1-2 AU).

S by Poisson summation (exact for the band-limited Debye spots): with G the reciprocal lattice,

    S(q) = F [1 + sum_{G != 0} P^(|G|) OTF_exc(|G|, d) J0(2 pi |G| q)],   P^(f) = 2 J1(2 pi f a) / (2 pi f a),

averaged over the lattice's orientation (J0 instead of exp(i G q)). OTF_exc is zero beyond
2 NA / lambda_exc, so the sum is finite: a few hundred to ~2000 shells, one Bessel matrix for all
planes. Far from focus OTF_exc(|G|) vanishes for all G != 0 and S = F.

Stated assumptions (invisible at a student's camera resolution, or stated where they act)
-------------------------------------------------------------------------------------------
- A square lattice of pitch p averaged over orientation (the CSU disk is a constant-pitch spiral,
  locally about a lattice). No field edge: the lattice is infinite.
- The microlens focuses to the pinhole's centre (a point source; its own spot is ~1 um, 2 % of a 50 um
  pinhole), and every pinhole gets the same power.
- Scattered light (`depth`, imaging.py): the scattered emission and the molecules lit by scattered
  excitation form the widefield glow; the pinholes pass the fill factor of it (user decision C2a).
"""

import math
from functools import lru_cache

import numpy as np
from scipy.special import j0, j1

SHELL_FREQUENCY_MARGIN = 1.02  # reciprocal shells kept up to this times the excitation cutoff 2 NA / lambda
_SHELL_ROWS_PER_PRODUCT = 512  # shells per Bessel block (memory: block x n_radii float64)


def fill_factor(pitch_ratio: float) -> float:
    """Share of the disk's area that is pinholes, pi a^2 / p^2, for a pitch of `pitch_ratio` pinhole
    diameters (CSU-W1: 500 / 50 um = 10, F = 0.8 %)."""
    return math.pi / (4.0 * pitch_ratio**2)


@lru_cache(maxsize=16)
def lattice_shells(pitch_nm: float, f_max_per_nm: float) -> tuple[np.ndarray, np.ndarray]:
    """(|G| per nm, number of lattice vectors) of the square lattice's reciprocal shells with
    0 < |G| <= f_max: G = (i, j) / pitch."""
    n_max = int(f_max_per_nm * pitch_nm) + 1
    i = np.arange(-n_max, n_max + 1)
    squares = (i[:, None] ** 2 + i[None, :] ** 2).ravel()
    squares = squares[(squares > 0) & (squares <= (f_max_per_nm * pitch_nm) ** 2)]
    values, counts = np.unique(squares, return_counts=True)
    return np.sqrt(values) / pitch_nm, counts.astype(float)


def _ring_areas_nm2(r_nm: np.ndarray) -> np.ndarray:
    """Area each radial sample stands for (the centre sample: its disk of radius step / 2)."""
    step_nm = r_nm[1] - r_nm[0]
    return np.where(r_nm == 0.0, np.pi * (step_nm / 2.0) ** 2, 2.0 * np.pi * r_nm * step_nm)


class LatticeSum:
    """S(q, d) from g on the radii `r_nm` (module notes), for a pinhole of `pinhole_radius_nm` on a lattice of
    `pitch_nm`, with the reciprocal shells up to `f_max_per_nm` (the excitation's cutoff). The Bessel
    matrix of the shells is computed once and serves every block of planes (float32, ~4-20 MB)."""

    def __init__(self, r_nm: np.ndarray, pinhole_radius_nm: float, pitch_nm: float, f_max_per_nm: float) -> None:
        self.r_nm = np.asarray(r_nm, dtype=float)
        self.area_nm2 = math.pi * pinhole_radius_nm**2
        self.fill = self.area_nm2 / pitch_nm**2
        f, self.counts = lattice_shells(float(pitch_nm), float(f_max_per_nm))
        self.bessel = np.concatenate([j0(2.0 * np.pi * np.multiply.outer(f[i:i + _SHELL_ROWS_PER_PRODUCT], self.r_nm))
                                      .astype(np.float32) for i in range(0, f.size, _SHELL_ROWS_PER_PRODUCT)]
                                     or [np.zeros((0, self.r_nm.size), np.float32)])
        self._ring_nm2 = _ring_areas_nm2(self.r_nm)

    def __call__(self, pinhole_rows: np.ndarray) -> np.ndarray:
        """S, shape (n_z, n_r), from g (`pinhole_rows`: the excitation's fraction inside a pinhole centered at
        each radius, one row per plane). The mean F comes from the geometry, not from the rows, so a spot
        cut by the end of the radial grid still averages to F."""
        rows = np.atleast_2d(np.asarray(pinhole_rows, dtype=float))
        transforms = (rows * self._ring_nm2) @ self.bessel.T / self.area_nm2  # P^ OTF_exc per shell
        return self.fill * (1.0 + (transforms * self.counts) @ self.bessel)


def lattice_sum(pinhole_rows: np.ndarray, r_nm: np.ndarray, pinhole_radius_nm: float, pitch_nm: float,
                f_max_per_nm: float) -> np.ndarray:
    """`LatticeSum` for one set of rows."""
    return LatticeSum(r_nm, pinhole_radius_nm, pitch_nm, f_max_per_nm)(pinhole_rows)


def disk_rows(excitation_pinhole_rows: np.ndarray, detection_rows: np.ndarray, lattice: "LatticeSum",
              detection_energy_nm2: float) -> np.ndarray:
    """Spinning-disk PSF h_sd = h_em / E_em * S per nm^2 (module notes), from g (the excitation's share
    inside a pinhole, `excitation_pinhole_rows`) and the widefield detection rows (h(0, 0) = 1)."""
    return np.atleast_2d(detection_rows) / detection_energy_nm2 * lattice(excitation_pinhole_rows)


def pinhole_transform(f_per_nm: np.ndarray, pinhole_radius_nm: float) -> np.ndarray:
    """P^(f) / P^(0) of a uniform disk of this radius: 2 J1(x) / x, x = 2 pi f a."""
    x = 2.0 * np.pi * np.asarray(f_per_nm, dtype=float) * pinhole_radius_nm
    return np.where(x == 0.0, 1.0, 2.0 * j1(x) / np.where(x == 0.0, 1.0, x))
