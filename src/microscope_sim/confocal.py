"""Confocal point spread function of a point-scanning microscope (CONFOCAL_PLAN C0b).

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
- Same simplifications as psf.py (scalar, uniform pupil, one wavelength each for excitation and
  detection), plus linear excitation (no fluorophore saturation; CONFOCAL_PLAN technical check 5).
- Not yet here: the spinning disk's crosstalk through neighbouring pinholes (next C0b step).
"""

import numpy as np
from scipy import sparse

from microscope_sim.psf import ScaledProfiles, psf_plane_energy_nm2

AIRY_UNIT_FACTOR = 1.22  # 1 AU = 1.22 lambda / NA (Airy disk diameter to the first dark ring)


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
    of planes.
    """
    rp_nm = np.arange(n_radii) * radial_step_nm
    offsets = ((np.arange(subsamples) + 0.5) / subsamples - 0.5) * radial_step_nm  # within one bin
    band = int(np.ceil(radius_nm / radial_step_nm)) + 2
    rows, cols, values = [], [], []
    for i in range(n_radii):
        first = 0 if rp_nm[i] < radius_nm + radial_step_nm else max(0, i - band)
        j = np.arange(first, min(n_radii, i + band + 1))
        sub = rp_nm[j, None] + offsets[None, :]
        inside_bin = (sub >= 0.0) & (sub <= rp_nm[-1])  # bin 0 and the last bin are half bins
        sub = np.where(inside_bin, sub, 0.0)
        arc = _arc_inside_disk(float(rp_nm[i]), sub.ravel(), radius_nm).reshape(sub.shape)
        weight = (arc * sub * inside_bin).mean(axis=1) * radial_step_nm
        keep = weight > 0.0
        rows.append(np.full(int(keep.sum()), i))
        cols.append(j[keep])
        values.append(weight[keep])
    return sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(n_radii, n_radii))


def pinhole_transmission(detection_rows: np.ndarray, overlap: sparse.csr_matrix, energy_nm2: float) -> np.ndarray:
    """T(r, z): the fraction of each plane's detection spot (rows of h_em with h(0, 0) = 1) that passes
    a pinhole centered r away, shape (n_z, n_r). `energy_nm2`: light in one plane (psf_plane_energy_nm2)."""
    return np.asarray((overlap @ np.atleast_2d(np.asarray(detection_rows, dtype=float)).T).T) / energy_nm2


def confocal_rows(excitation_rows: np.ndarray, detection_rows: np.ndarray, radial_step_nm: float,
                  excitation_wavelength_nm: float, detection_wavelength_nm: float, numerical_aperture: float,
                  pinhole_au: float) -> np.ndarray:
    """Point-scan confocal PSF h_c(r, z) = h_exc / E_exc * T on the radii j * radial_step_nm, (n_z, n_r).

    `excitation_rows` / `detection_rows`: widefield profiles (h(0, 0) = 1) at the laser and the
    detected wavelength, on the same radii and planes. h_c is per nm^2: its plane integral is the
    fraction of a widefield plane's light that the confocal detects (<= 1).
    """
    n_radii = np.shape(detection_rows)[-1]
    radius_nm = pinhole_radius_nm(pinhole_au, detection_wavelength_nm, numerical_aperture)
    overlap = ring_overlap_matrix(radial_step_nm, n_radii, radius_nm)
    transmission = pinhole_transmission(detection_rows, overlap,
                                        psf_plane_energy_nm2(detection_wavelength_nm, numerical_aperture))
    return np.atleast_2d(excitation_rows) / psf_plane_energy_nm2(excitation_wavelength_nm, numerical_aperture) \
        * transmission


def confocal_profiles(excitation: ScaledProfiles, detection: ScaledProfiles, z_um: np.ndarray,
                      excitation_wavelength_nm: float, detection_wavelength_nm: float, numerical_aperture: float,
                      pinhole_au: float) -> ScaledProfiles:
    """The point-scan PSF of one dye as a `ScaledProfiles` table in units of its detected wavelength,
    so `psf.PixelIntegrator(..., wavelength_nm=detection_wavelength_nm, ...)` integrates it over the
    pixels unchanged.

    `excitation` / `detection`: widefield tables holding the defocus values z_um at the laser and the
    detected wavelength (the same table when both hold them). The integrator divides by the widefield
    plane energy E_det, so the values are h_c * E_det: each pixel then holds the integral of h_c over
    its area.
    """
    z_um = np.unique(np.asarray(z_um, dtype=float))
    radial_step_nm = detection.radial_step * detection_wavelength_nm
    n_radii = detection.values.shape[1]
    r_nm = np.arange(n_radii) * radial_step_nm
    detection_rows = detection.values[detection.rows(z_um, detection_wavelength_nm)]
    exc_grid_nm = np.arange(excitation.values.shape[1]) * excitation.radial_step * excitation_wavelength_nm
    excitation_rows = np.stack([np.interp(r_nm, exc_grid_nm, row, right=0.0)
                                for row in excitation.values[excitation.rows(z_um, excitation_wavelength_nm)]])
    rows = confocal_rows(excitation_rows, detection_rows, radial_step_nm, excitation_wavelength_nm,
                         detection_wavelength_nm, numerical_aperture, pinhole_au)
    energy = psf_plane_energy_nm2(detection_wavelength_nm, numerical_aperture)
    return ScaledProfiles(detection.radial_step, z_um * 1000.0 / detection_wavelength_nm, rows * energy)
