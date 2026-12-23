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

4. Depth in a sample of another index (Gibson & Lanni 1991; Hell et al.
   1993). Moving the objective by t shortens the gap (index n_l, the medium
   under the lens) by t and moves the focus to a depth z in the sample
   (index n_s). Each ray s gains the path z sqrt(n_s^2 - s^2) - t sqrt(n_l^2 - s^2).
   The best-fitting z (least squares over the pupil) is the real focal plane,
   z = scale x t (`best_focus_scale`): 0.71 for an oil lens into water, not the
   paraxial n_s / n_l = 0.88, because the steep rays refract more. The rest,
   after removing piston and that defocus, is spherical aberration growing in
   proportion to t (`depth_pupil_phase`): for a 63x / 1.40 oil lens in water the
   peak brightness falls to ~0.5 at 5 um and ~0.35 at 10 um of travel. When
   n_l = n_s (a water lens in water) there is none: the classic reason to use
   a water lens for deep aqueous samples.
5. Steepest rays in the sample. Light leaving a sample of index n_s at an
   angle theta has s = n_s sin(theta) < n_s: an oil lens imaging into water
   uses NA <= n_s, however large its own NA. Rays close to grazing barely
   pass the coverslip (Fresnel), so the PSF uses s <= MAX_SAMPLE_SINE n_s
   (`usable_numerical_aperture`).

Ignored (not visible at this level): Fresnel reflection losses near the
critical angle (except the cut at MAX_SAMPLE_SINE), coverslip thickness
errors, and the change of the gap aberration (item 3) while the objective
travels (t is much smaller than the working distance). Deep in water an oil
lens spreads part of the light beyond the simulated field (< 0.2 % at 10 um
of travel, ~11 % at 100 um); it is lost, next to a ~90 % fall of the peak.
"""

from collections.abc import Callable
from functools import lru_cache

import numpy as np

from .presets import AIR, MAX_IMMERSION_BRIDGE_MM, ImmersionMedium, Objective

_FIT_SAMPLES = 4096  # pupil samples for the best-focus fit
MAX_SAMPLE_SINE = 0.98  # steepest ray used inside the sample: sin(theta) <= 0.98 (78.5 deg from the axis)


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


def usable_numerical_aperture(
    objective: Objective, lens_medium: ImmersionMedium, sample_index: float | None = None
) -> float:
    """NA of the fluorescence PSF: min(NA, n_lens, MAX_SAMPLE_SINE n_sample) (items 2 and 5).
    `sample_index` None: the sample matches the lens design (its immersion index)."""
    n_sample = objective.immersion.refractive_index if sample_index is None else sample_index
    return min(effective_numerical_aperture(objective, lens_medium), MAX_SAMPLE_SINE * n_sample)


def _sample_index(objective: Objective, sample_index: float | None) -> float:
    return objective.immersion.refractive_index if sample_index is None else sample_index


def _focus_fit(na_eff: float, n_sample: float, k_per_um: float, target: Callable[[np.ndarray], np.ndarray]):
    """Least-squares piston and defocus k z sqrt(n_s^2 - s^2) of a pupil phase target(rho), area-weighted.

    Returns (residual phase function of rho, coefficients (piston, z_um))."""
    def basis(rho):  # piston and defocus (radians per um of focus)
        return np.stack([np.ones_like(rho), k_per_um * np.sqrt(n_sample**2 - (na_eff * rho) ** 2)], axis=1)

    rho_fit = (np.arange(_FIT_SAMPLES) + 0.5) / _FIT_SAMPLES
    sqrt_w = np.sqrt(rho_fit)  # uniform pupil: area weight ~ rho drho
    coefs, *_ = np.linalg.lstsq(basis(rho_fit) * sqrt_w[:, None], target(rho_fit) * sqrt_w, rcond=None)

    def phase_rad(rho: np.ndarray) -> np.ndarray:
        rho = np.asarray(rho, dtype=float)
        return target(rho) - basis(rho) @ coefs

    return phase_rad, coefs


def _cycles(phase_rad: Callable[[np.ndarray], np.ndarray]) -> float:
    """Peak-to-peak range of a pupil phase, in waves."""
    return float(np.ptp(phase_rad((np.arange(_FIT_SAMPLES) + 0.5) / _FIT_SAMPLES)) / (2 * np.pi))


def has_depth_aberration(lens_medium: ImmersionMedium, n_sample: float, travel_um: float) -> bool:
    """True if focusing `travel_um` into the sample aberrates: the gap and sample indices differ."""
    return travel_um != 0.0 and lens_medium.refractive_index != n_sample


def _depth_path_per_um(lens_medium: ImmersionMedium, na_eff: float):
    """Path change per um of objective travel, -sqrt(n_l^2 - s^2), as a function of rho (item 4)."""
    n_lens = lens_medium.refractive_index
    return lambda rho: -np.sqrt(n_lens**2 - (na_eff * np.asarray(rho, dtype=float)) ** 2)


@lru_cache(maxsize=64)  # a least-squares fit, asked for thousands of times while focusing at depth
def best_focus_scale(objective: Objective, lens_medium: ImmersionMedium, sample_index: float | None = None) -> float:
    """Focal-plane depth per um of objective travel, z / t, from the least-squares best focus (item 4).

    1 when n_lens = n_sample; tends to the paraxial n_s / n_l at low NA; 0.74 for 63x / 1.40 oil into water.
    Independent of the wavelength and of t."""
    n_sample = _sample_index(objective, sample_index)
    if lens_medium.refractive_index == n_sample:
        return 1.0
    na_eff = usable_numerical_aperture(objective, lens_medium, sample_index)
    path = _depth_path_per_um(lens_medium, na_eff)
    _, coefs = _focus_fit(na_eff, n_sample, 1.0, path)
    return float(-coefs[1])


def depth_pupil_phase(
    objective: Objective, lens_medium: ImmersionMedium, sample_index: float | None, travel_um: float,
    wavelength_nm: float,
) -> tuple[Callable[[np.ndarray], np.ndarray] | None, float]:
    """Spherical aberration (radians, versus rho normalized to the usable NA) of focusing after
    `travel_um` of objective travel into the sample (item 4): k t (-sqrt(n_l^2 - s^2)) minus piston and
    best-fitting defocus. Returns (phase_function, peak_to_peak_cycles), or (None, 0) if there is none."""
    n_sample = _sample_index(objective, sample_index)
    if not has_depth_aberration(lens_medium, n_sample, travel_um):
        return None, 0.0
    na_eff = usable_numerical_aperture(objective, lens_medium, sample_index)
    k_per_um = 2.0 * np.pi / (wavelength_nm / 1000.0)
    path = _depth_path_per_um(lens_medium, na_eff)
    phase_rad, _ = _focus_fit(na_eff, n_sample, k_per_um, lambda rho: k_per_um * travel_um * path(rho))
    return phase_rad, _cycles(phase_rad)


def _gap_opd_um(s: np.ndarray, objective: Objective, lens_medium: ImmersionMedium) -> np.ndarray:
    """Optical path change through the gap: t (sqrt(n_act^2 - s^2) - sqrt(n_des^2 - s^2))."""
    gap_um = objective.working_distance_mm * 1000.0
    n_actual, n_design = lens_medium.refractive_index, objective.immersion.refractive_index
    return gap_um * (np.sqrt(np.clip(n_actual**2 - s**2, 0, None)) - np.sqrt(n_design**2 - s**2))


def mismatch_pupil_phase(
    objective: Objective, lens_medium: ImmersionMedium, wavelength_nm: float, sample_index: float | None = None,
) -> tuple[Callable[[np.ndarray], np.ndarray] | None, float]:
    """Residual aberration phase (radians) of the gap medium versus normalized pupil radius rho.

    Returns (phase_function, peak_to_peak_cycles), or (None, 0) if matched.
    rho is normalized to the usable NA, as in `psf.radial_psf`. Piston and
    the best-fitting defocus k z sqrt(n_s^2 - s^2) in the sample (pupil-area
    weighted least squares) are removed.
    """
    if is_matched(objective, lens_medium):
        return None, 0.0
    na_eff = usable_numerical_aperture(objective, lens_medium, sample_index)
    k_per_um = 2.0 * np.pi / (wavelength_nm / 1000.0)
    phase_rad, _ = _focus_fit(na_eff, _sample_index(objective, sample_index), k_per_um,
                              lambda rho: k_per_um * _gap_opd_um(na_eff * rho, objective, lens_medium))
    return phase_rad, _cycles(phase_rad)


def pupil_phase(
    objective: Objective, lens_medium: ImmersionMedium, wavelength_nm: float, sample_index: float | None = None,
    travel_um: float = 0.0,
) -> tuple[Callable[[np.ndarray], np.ndarray] | None, float]:
    """All aberrations of the fluorescence PSF: the gap medium (item 3) plus the depth (item 4).
    Returns (phase_function, peak_to_peak_cycles), or (None, 0) if there is none."""
    parts = [p for p, _ in (mismatch_pupil_phase(objective, lens_medium, wavelength_nm, sample_index),
                            depth_pupil_phase(objective, lens_medium, sample_index, travel_um, wavelength_nm))
             if p is not None]
    if not parts:
        return None, 0.0
    if len(parts) == 1:
        return parts[0], _cycles(parts[0])

    def total(rho: np.ndarray) -> np.ndarray:
        return parts[0](rho) + parts[1](rho)

    return total, _cycles(total)


def rms_aberration_waves(objective: Objective, lens_medium: ImmersionMedium, wavelength_nm: float) -> float:
    """Root-mean-square wavefront error in waves (0 = perfect; < 0.07 = diffraction-limited)."""
    phase_rad, _ = mismatch_pupil_phase(objective, lens_medium, wavelength_nm)
    if phase_rad is None:
        return 0.0
    rho = (np.arange(_FIT_SAMPLES) + 0.5) / _FIT_SAMPLES
    return float(np.sqrt(np.average(phase_rad(rho) ** 2, weights=rho)) / (2 * np.pi))
