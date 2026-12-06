"""Immersion-medium mismatch: what happens when the wrong medium (or none) sits under the lens.

Physical model
--------------
An objective is designed for one medium (air, water or oil) filling the gap
of thickness t (~ the working distance) between its front lens and the
coverslip. Each ray is labeled by its pupil coordinate s = n sin(theta),
which stays constant across flat interfaces (Snell's law), with s <= NA.

1. Which medium touches the lens? A drop of water or oil only bridges gaps
   up to ~1 mm (`MAX_IMMERSION_BRIDGE_MM`). A 10x lens (16 mm working
   distance) stays in air whatever is on the coverslip; a 40x dry lens
   (0.66 mm) dips into the drop - a classic way to get oil on a dry lens.
2. Light lost by total internal reflection. Rays with s > n_medium cannot
   leave the coverslip into a lower-index gap. The usable aperture becomes
   NA_eff = min(NA, n_medium): an oil objective in air works at NA <= 1.0,
   collecting less light and resolving less.
3. Spherical aberration. Each ray's optical path through the gap changes by
   OPD(s) = t * (sqrt(n_actual^2 - s^2) - sqrt(n_design^2 - s^2)).
   Part of this is a plain focus shift (the student refocuses; the true shift
   of ~100 um exceeds the simulated focus range, so it is removed), and a
   constant (irrelevant). The remainder - the least-squares residual after
   removing piston and the best-fitting defocus - is spherical aberration
   that no focusing can remove: ~10 waves rms for a 63x/1.40 oil lens in
   air, ~2.6 waves for a 40x dry lens in oil (diffraction-limited < 0.07).

Rays close to the critical angle carry a very steep aberration and land
far from the focus (~20 % of the light beyond 60 um for 63x in air). Light
beyond the simulated grid is lost, which slightly adds to the dimming.

Ignored (not visible at this level): Fresnel reflection losses near the
critical angle, coverslip thickness errors, and the change of aberration
with depth inside the specimen.
"""

from collections.abc import Callable

import numpy as np

from .presets import AIR, MAX_IMMERSION_BRIDGE_MM, ImmersionMedium, Objective

_FIT_SAMPLES = 4096  # pupil samples for the best-focus fit


def medium_at_lens(objective: Objective, applied: ImmersionMedium) -> ImmersionMedium:
    """The medium actually filling the gap: a drop cannot bridge long working distances."""
    if objective.working_distance_mm > MAX_IMMERSION_BRIDGE_MM:
        return AIR
    return applied


def is_matched(objective: Objective, lens_medium: ImmersionMedium) -> bool:
    """True if the lens works in the medium it was designed for."""
    return lens_medium.refractive_index == objective.immersion.refractive_index


def immersion_status(objective: Objective, applied: ImmersionMedium) -> str:
    """Classify the situation for the student: 'ok', 'missing' (immersion lens in
    air), 'wrong_liquid' (e.g. water under an oil lens) or 'liquid_on_dry_lens'."""
    lens_medium = medium_at_lens(objective, applied)
    if is_matched(objective, lens_medium):
        return "ok"
    if objective.immersion.refractive_index == AIR.refractive_index:
        return "liquid_on_dry_lens"
    return "missing" if lens_medium.refractive_index == AIR.refractive_index else "wrong_liquid"


def effective_numerical_aperture(objective: Objective, lens_medium: ImmersionMedium) -> float:
    """Usable NA = min(NA, n_medium): steeper rays are totally internally reflected."""
    return min(objective.numerical_aperture, lens_medium.refractive_index)


def _gap_opd_um(s: np.ndarray, objective: Objective, lens_medium: ImmersionMedium) -> np.ndarray:
    """Optical path change through the gap: t (sqrt(n_act^2 - s^2) - sqrt(n_des^2 - s^2))."""
    gap_um = objective.working_distance_mm * 1000.0
    n_actual, n_design = lens_medium.refractive_index, objective.immersion.refractive_index
    return gap_um * (np.sqrt(np.clip(n_actual**2 - s**2, 0, None)) - np.sqrt(n_design**2 - s**2))


def mismatch_pupil_phase(
    objective: Objective, lens_medium: ImmersionMedium, wavelength_nm: float
) -> tuple[Callable[[np.ndarray], np.ndarray] | None, float]:
    """Residual aberration phase (radians) versus normalized pupil radius rho.

    Returns (phase_function, peak_to_peak_cycles), or (None, 0) if matched.
    rho is normalized to the effective NA, as in `psf.radial_psf`. Piston and
    the best-fitting defocus k z sqrt(n^2 - s^2) (pupil-area weighted least
    squares) are removed.
    """
    if is_matched(objective, lens_medium):
        return None, 0.0
    na_eff = effective_numerical_aperture(objective, lens_medium)
    n_sample = objective.immersion.refractive_index
    k_per_um = 2.0 * np.pi / (wavelength_nm / 1000.0)

    def basis(rho):  # piston and defocus (radians per um of focus)
        return np.stack([np.ones_like(rho), k_per_um * np.sqrt(n_sample**2 - (na_eff * rho) ** 2)], axis=1)

    rho_fit = (np.arange(_FIT_SAMPLES) + 0.5) / _FIT_SAMPLES
    sqrt_w = np.sqrt(rho_fit)  # uniform pupil: area weight ~ rho drho
    target = k_per_um * _gap_opd_um(na_eff * rho_fit, objective, lens_medium)
    coefs, *_ = np.linalg.lstsq(basis(rho_fit) * sqrt_w[:, None], target * sqrt_w, rcond=None)

    def phase_rad(rho: np.ndarray) -> np.ndarray:
        rho = np.asarray(rho, dtype=float)
        return k_per_um * _gap_opd_um(na_eff * rho, objective, lens_medium) - basis(rho) @ coefs

    cycles = float(np.ptp(phase_rad(rho_fit)) / (2 * np.pi))
    return phase_rad, cycles


def rms_aberration_waves(objective: Objective, lens_medium: ImmersionMedium, wavelength_nm: float) -> float:
    """Root-mean-square wavefront error in waves (0 = perfect; < 0.07 = diffraction-limited)."""
    phase_rad, _ = mismatch_pupil_phase(objective, lens_medium, wavelength_nm)
    if phase_rad is None:
        return 0.0
    rho = (np.arange(_FIT_SAMPLES) + 0.5) / _FIT_SAMPLES
    return float(np.sqrt(np.average(phase_rad(rho) ** 2, weights=rho)) / (2 * np.pi))
