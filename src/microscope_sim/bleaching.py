"""Photobleaching: fluorophores destroyed by the excitation light itself.

Physical model
--------------
Every absorbed photon gives a molecule a small chance Phi_b (the bleaching
quantum yield) of being destroyed for good. Under an excitation rate k_exc
(absorbed photons per second, photon_budget.py) the surviving fraction is

    S(t) = exp(-Phi_b * k_exc * t) = exp(-B),   B = bleaching depth

so bleaching follows the *light dose*: twice the laser power bleaches twice
as fast, and the same power on a smaller field (higher magnification)
bleaches faster (irradiance ~ M^2). Phi_b comes from the published
photostability t_1/2 (Shaner et al. 2005): the time for a population
emitting 1,000 photons/s per molecule to drop to 500 photons/s, so
Phi_b * (1000 / QY) * t_1/2 = ln 2.

Where it bleaches
-----------------
The laser beam is round and Gaussian and overfills the camera field
(illumination.py), and widefield light passes through the full depth of
the sample. So B is a 2D map over stage coordinates, the same for every
focal plane, and each illuminated stage position adds a round, soft-edged
spot: strongest in the middle, reaching beyond the camera field. Moving the
stage after bleaching reveals a dark disk where the beam was. Each dye has
its own map, since each absorbs differently.

Assumptions and limits
----------------------
- Bleaching is linear in irradiance (single-photon). Above ~100 W/cm^2
  (focused lasers) real fluorescent proteins bleach in non-linear ways not
  modelled here.
- No blinking, dark-state recovery, or DAPI photoconversion to green
  emitting products.
- The image is multiplied by S after optical blurring. The bleached spot is
  smooth (tens of um wide), so out-of-focus haze, which comes from a few um
  around each point, is only very slightly mis-weighted.
"""

import math

import numpy as np
from scipy import ndimage

from .illumination import FlatField, cell_averaged_profile_1d
from .presets import Fluorophore

BLEACH_GRID_UM = 4.0  # map sampling: the smallest beam (100x) has w ~ 47 um, so < 0.5 % interpolation error
BEAM_REACH = 2.5  # beam radii out to which bleaching is recorded (beyond: < 4e-6 of the peak)
REFERENCE_EMISSION_RATE_PER_S = 1000.0  # Shaner et al. 2005 normalization


def bleach_quantum_yield(fluorophore: Fluorophore) -> float:
    """Phi_b = ln 2 * QY / (1000 photons/s * t_1/2): destroyed molecules per absorbed photon."""
    return math.log(2.0) * fluorophore.quantum_yield / (
        REFERENCE_EMISSION_RATE_PER_S * fluorophore.photostability_half_life_s
    )


class BleachMap:
    """Bleaching depth B(x, y) of one dye over the stage range (surviving fraction exp(-B)).

    Grid cell (i, j) covers y in [origin + i * step, origin + (i + 1) * step]
    and the same for x with j; coordinates are specimen positions in um.
    """

    def __init__(self, half_extent_um: float, step_um: float = BLEACH_GRID_UM) -> None:
        n_cells = int(math.ceil(2 * half_extent_um / step_um))
        self.step_um = step_um
        self.origin_um = -n_cells * step_um / 2
        self.depth = np.zeros((n_cells, n_cells), dtype=np.float32)
        self._edges_um = self.origin_um + np.arange(n_cells + 1) * step_um

    def _cells_within(self, center_um: float, reach_um: float) -> slice:
        """Grid cells (along one axis) that overlap [center - reach, center + reach]."""
        first = int(np.floor((center_um - reach_um - self.origin_um) / self.step_um))
        last = int(np.ceil((center_um + reach_um - self.origin_um) / self.step_um))
        return slice(max(first, 0), min(max(last, 0), self.depth.shape[0]))

    def add_beam(self, center_um: tuple[float, float], radius_um: float, peak_depth: float) -> None:
        """Add a Gaussian bleaching spot: depth peak * exp(-2 r^2 / w^2), averaged over each cell."""
        cx_um, cy_um = center_um
        rows = self._cells_within(cy_um, BEAM_REACH * radius_um)
        cols = self._cells_within(cx_um, BEAM_REACH * radius_um)
        if rows.stop <= rows.start or cols.stop <= cols.start:
            return
        gy = cell_averaged_profile_1d(self._edges_um[rows.start:rows.stop + 1], cy_um, radius_um)
        gx = cell_averaged_profile_1d(self._edges_um[cols.start:cols.stop + 1], cx_um, radius_um)
        self.depth[rows, cols] += np.outer((peak_depth * gy).astype(np.float32), gx.astype(np.float32))

    def add_flat_field(self, center_um: tuple[float, float], field: FlatField, peak_depth: float) -> None:
        """Add an even LED field: depth peak x field.relative(r^2) at each cell center (its disc
        is >= 100 um wide, so the 4 um cells blur only its edge)."""
        cx_um, cy_um = center_um
        rows, cols = self._cells_within(cy_um, field.radius_um), self._cells_within(cx_um, field.radius_um)
        if rows.stop <= rows.start or cols.stop <= cols.start:
            return
        ys_um = self.origin_um + (np.arange(rows.start, rows.stop) + 0.5) * self.step_um - cy_um
        xs_um = self.origin_um + (np.arange(cols.start, cols.stop) + 0.5) * self.step_um - cx_um
        r2_um2 = ys_um[:, None] ** 2 + xs_um[None, :] ** 2
        self.depth[rows, cols] += (peak_depth * field.relative(r2_um2)).astype(np.float32)

    def _cell_index(self, position_um: np.ndarray) -> np.ndarray:
        """Fractional grid index of positions, measured between cell centers."""
        return (position_um - self.origin_um) / self.step_um - 0.5

    def values_at(self, points_um: np.ndarray) -> np.ndarray:
        """Map value (bilinear) at (n, 2) specimen points (x, y) in um."""
        rows = self._cell_index(points_um[:, 1])
        cols = self._cell_index(points_um[:, 0])
        return ndimage.map_coordinates(self.depth, (rows, cols), order=1, mode="nearest")

    def survival(self, center_um: tuple[float, float], pixel_um: float, size_px: int) -> np.ndarray | None:
        """Surviving fraction exp(-B) at the centers of an image's pixels (rows = y),
        or None if nothing in this field was bleached (the common, fast case).

        Pixel j of the image is centered at center + (j - size_px // 2) * pixel_um.
        """
        offsets_um = (np.arange(size_px) - size_px // 2) * pixel_um
        rows = self._cell_index(center_um[1] + offsets_um)
        cols = self._cell_index(center_um[0] + offsets_um)
        r0, r1 = max(int(rows[0]) - 1, 0), min(int(rows[-1]) + 2, self.depth.shape[0])
        c0, c1 = max(int(cols[0]) - 1, 0), min(int(cols[-1]) + 2, self.depth.shape[1])
        if r1 <= r0 or c1 <= c0 or not self.depth[r0:r1, c0:c1].any():
            return None
        grid_rows, grid_cols = np.meshgrid(rows, cols, indexing="ij")
        depth = ndimage.map_coordinates(self.depth, (grid_rows, grid_cols), order=1, mode="nearest")
        return np.exp(-depth).astype(np.float32)
