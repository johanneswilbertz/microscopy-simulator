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

LED light (PROJECT.md H2, `FlatField`): Koehler illumination images the open field
diaphragm onto the sample, an even disc of diameter field number / M, much
larger than the camera field (it bleaches far beyond what the camera shows).
Vignetting dims it gently toward the edge, I = 1 / (1 + a r^2), with a set so
that the camera field's corners get 1 - f; it stays above zero out to the
diaphragm's edge (at 63x ~ 0.3 there). Its mean over the camera field is
computed numerically.
"""

import math
from dataclasses import dataclass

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


@dataclass(frozen=True)
class FlatField:
    """Even LED field: a disc of `radius_um`, dimmed by `corner_falloff` at the corners of a
    square camera field `field_width_um` wide (peak 1 at the center)."""

    field_width_um: float
    radius_um: float
    corner_falloff: float

    def relative_xy(self, dx_um: np.ndarray, dy_um: np.ndarray) -> np.ndarray:
        """Irradiance relative to the center at offsets (dx, dy) from it."""
        return self.relative(np.asarray(dx_um) ** 2 + np.asarray(dy_um) ** 2)

    def cell_average(self, x_edges_um: np.ndarray, y_edges_um: np.ndarray) -> np.ndarray:
        """Relative irradiance over a grid of cells (rows y, columns x; edges as offsets from the center):
        taken at the cell centers (the disc is >= 100 um wide, so 4 um cells blur only its edge)."""
        xs_um, ys_um = (x_edges_um[1:] + x_edges_um[:-1]) / 2, (y_edges_um[1:] + y_edges_um[:-1]) / 2
        return self.relative_xy(xs_um[None, :], ys_um[:, None])

    def relative(self, r2_um2: np.ndarray) -> np.ndarray:
        """Irradiance relative to the center at squared distances r^2 from it: 1 / (1 + a r^2)
        inside the disc (1 - corner_falloff at the camera corners), 0 outside."""
        r2_um2 = np.asarray(r2_um2)
        corner2_um2 = self.field_width_um**2 / 2.0
        a_per_um2 = self.corner_falloff / ((1.0 - self.corner_falloff) * corner2_um2)
        return np.where(r2_um2 <= self.radius_um**2, 1.0 / (1.0 + a_per_um2 * r2_um2), 0.0)

    @property
    def peak_per_mean(self) -> float:
        """Center irradiance / mean over the camera field (midpoint rule, 128 x 128 points)."""
        return float(1.0 / self._relative_on_grid(128, self.field_width_um / 128).mean())

    def _relative_on_grid(self, size_px: int, pixel_um: float) -> np.ndarray:
        offsets_um = (np.arange(size_px) - size_px / 2 + 0.5) * pixel_um
        return self.relative(offsets_um[:, None] ** 2 + offsets_um[None, :] ** 2)

    def pixel_profile(self, size_px: int, pixel_um: float) -> np.ndarray:
        """Relative irradiance at each camera pixel, mean 1 over the field (like `irradiance_profile`)."""
        return (self._relative_on_grid(size_px, pixel_um) * self.peak_per_mean).astype(np.float32)


@dataclass(frozen=True)
class ScanField:
    """The square a point-scanning confocal scans (C1a): every point inside gets the same light per
    frame, nothing outside (the beam is blanked during the flyback). The interface of FlatField;
    `radius_um` is the half diagonal (the farthest reach of its light)."""

    field_width_um: float
    peak_per_mean: float = 1.0

    @property
    def radius_um(self) -> float:
        return self.field_width_um / np.sqrt(2.0)

    def relative_xy(self, dx_um: np.ndarray, dy_um: np.ndarray) -> np.ndarray:
        half_um = self.field_width_um / 2.0
        return ((np.abs(dx_um) <= half_um) & (np.abs(dy_um) <= half_um)).astype(float)

    def cell_average(self, x_edges_um: np.ndarray, y_edges_um: np.ndarray) -> np.ndarray:
        """The share of each cell inside the square (exact: the overlaps along x and y multiply), so a
        square smaller than a few cells (100x: 33 um on 4 um cells) still gets its full dose."""
        def overlap(edges_um):
            half_um = self.field_width_um / 2.0
            covered_um = np.clip(np.minimum(edges_um[1:], half_um) - np.maximum(edges_um[:-1], -half_um), 0.0, None)
            return covered_um / np.diff(edges_um)
        return np.outer(overlap(y_edges_um), overlap(x_edges_um))

    def pixel_profile(self, size_px: int, pixel_um: float) -> np.ndarray:
        """Every scanned pixel gets the mean light (1)."""
        return np.ones((size_px, size_px), dtype=np.float32)


def cell_averaged_profile_1d(edges_um: np.ndarray, center_um: float, radius_um: float) -> np.ndarray:
    """exp(-2 (x - c)^2 / w^2) averaged over each grid cell [edges[i], edges[i+1]]."""
    integral = _profile_integral_1d(edges_um[:-1] - center_um, edges_um[1:] - center_um, radius_um)
    return integral / np.diff(edges_um)
