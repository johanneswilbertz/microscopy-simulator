"""Widefield laser illumination: a round Gaussian beam that overfills the camera field.

Physical model
--------------
A laser beam has a Gaussian irradiance profile across its width,

    I(r) = I_0 * exp(-2 r^2 / w^2),   w = 1/e^2 beam radius at the sample,

and in widefield it is spread so that it overfills the camera field
(w = BEAM_RADIUS_PER_FIELD_WIDTH x field width, presets.py). Two real
consequences follow:

- Uneven illumination: the image center is brighter than its corners
  (a flat, evenly stained sample does not look flat).
- Bleaching is strongest in the middle of the beam and fades out softly,
  so a bleached area is round, and light also bleaches the sample around
  the field, before the student has looked at it.

Normalization: the laser power and irradiance quoted elsewhere
(photon_budget.py) are the mean over the camera field, so the profile here
is scaled to a mean of 1 over the field. The beam's tails outside the field
carry extra light on top of that.
"""

import math

import numpy as np
from scipy.special import erf

from .presets import BEAM_RADIUS_PER_FIELD_WIDTH


def beam_radius_um(field_width_um: float) -> float:
    """1/e^2 radius of the illumination beam at the sample."""
    return BEAM_RADIUS_PER_FIELD_WIDTH * field_width_um


def _profile_integral_1d(low_um: np.ndarray, high_um: np.ndarray, radius_um: float) -> np.ndarray:
    """Integral of exp(-2 x^2 / w^2) from low to high: w sqrt(pi/2) / 2 * [erf(sqrt2 x / w)]."""
    scale = math.sqrt(2.0) / radius_um
    return radius_um * math.sqrt(math.pi / 2.0) / 2.0 * (erf(scale * high_um) - erf(scale * low_um))


def field_mean(field_width_um: float, radius_um: float) -> float:
    """Mean of the Gaussian profile (peak = 1) over a square camera field centered on the beam."""
    half_um = field_width_um / 2.0
    mean_1d = _profile_integral_1d(np.array(-half_um), np.array(half_um), radius_um) / field_width_um
    return float(mean_1d) ** 2


def irradiance_profile(size_px: int, pixel_um: float, radius_um: float) -> np.ndarray:
    """Relative irradiance at each camera pixel (mean over the field = 1).

    Separable: I(x, y) = g(x) g(y); the beam is centered between pixels
    N/2 - 1 and N/2 (the center of the field).
    """
    offsets_um = (np.arange(size_px) - size_px / 2 + 0.5) * pixel_um
    g = np.exp(-2.0 * offsets_um**2 / radius_um**2)
    return (np.outer(g, g) / field_mean(size_px * pixel_um, radius_um)).astype(np.float32)


def cell_averaged_profile_1d(edges_um: np.ndarray, center_um: float, radius_um: float) -> np.ndarray:
    """exp(-2 (x - c)^2 / w^2) averaged over each grid cell [edges[i], edges[i+1]]."""
    integral = _profile_integral_1d(edges_um[:-1] - center_um, edges_um[1:] - center_um, radius_um)
    return integral / np.diff(edges_um)
