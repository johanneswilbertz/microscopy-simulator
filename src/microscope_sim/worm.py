"""A live adult *C. elegans* hermaphrodite mounted for imaging: a thick tissue specimen.

Mounting
--------
A young adult (~1 mm long, ~60 um wide) paralysed with levamisole (an
acetylcholine-receptor agonist: the body-wall muscles contract and the worm
stays still without fixation) on a 2 % agarose pad under a coverslip, lying on
its left side and gently curved. On the inverted stand the worm rests on the
coverslip, so it spans z = 0 to its diameter: thick enough for the depth engine
(slab_imaging.py), and its out-of-focus light fills the image with haze.

Body coordinates
----------------
Arc length s along the centerline (0 = nose), the in-plane offset d from the
centerline (positive = dorsal) and the height h above the body axis (h > 0:
the worm's right side, facing away from the glass). The body is a tube of
radius r(s) whose axis lies at z = r(s), touching the glass along its length.

Anatomy (WormAtlas; numbers approximate)
----------------------------------------
- Head (s < 150 um): the pharynx with its metacorpus and terminal bulb,
  surrounded by the nerve ring and head ganglia.
- Intestine (s 150-870 um): 20 cells around a narrow lumen, shifted towards the
  ventral side (the gonad fills the dorsal side). Gut granules fill its cells.
- Tail (s > 870 um): tail ganglia and a thin, whip-like tip.
- Body-wall muscle: 95 cells in four quadrants (dorsal and ventral, left and
  right) just under the cuticle and hypodermis, each quadrant two cells wide.
  Between the quadrants run the lateral lines (seam cells) and the dorsal and
  ventral cords.

Labels
------
- myo-3p::GFP: cytosolic GFP in the body-wall muscle cells (cell-to-cell
  brightness varies, as in multicopy transgenic lines).
- Histone-mCherry from a ubiquitous somatic promoter: all 959 somatic nuclei
  (NUCLEI_PER_TISSUE). Multicopy transgenes are silenced in the germline, so
  the gonad stays dark apart from its somatic nuclei.
- Gut granule autofluorescence (presets.GUT_AUTOFLUORESCENCE, broad: seen in
  several channels) and a dim diffuse autofluorescence of the intestinal
  cytoplasm, which shows the lumen as a dark line.

Drawing: muscle and the diffuse gut are WormLayers (the exact stained Z
intervals through each pixel, computed in body coordinates); nuclei and
granules are SphereSets. All 959 nuclei and ~8,000 granules are drawn
vectorized, and only those near the planes being drawn (Specimen.within_z).

Simplifications: circular cross-section (no flattening under the coverslip);
no germline, embryos, cuticle autofluorescence, sarcomere striation or
pharyngeal muscle; nuclei are spheres; muscle cells are rectangular patches
on the body wall (real ones are spindle-shaped).
"""

from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np
from scipy.spatial import cKDTree

from .presets import GUT_AUTOFLUORESCENCE, WATER
from .specimens import SphereSet, Specimen

NAME = "C. elegans, live adult"
AUTOFLUORESCENCE = GUT_AUTOFLUORESCENCE.name

LENGTH_UM = 1000.0
STEP_UM = 0.5  # centerline sampling
MAP_BLOCK = 8  # body maps first test every MAP_BLOCK-th pixel (see WormBody._near_body)
TOTAL_TURN_DEG = 120.0  # gentle C: the heading turns this much from nose to tail
# Body radius along the worm, (s, r) in um: blunt nose, widest mid-body, whip-like tail.
RADIUS_PROFILE_UM = ((0, 3), (20, 9), (60, 17), (140, 25), (250, 30), (780, 30), (870, 20), (920, 10),
                     (980, 2.5), (1000, 0.8))
# Pharynx radius: procorpus, metacorpus (anterior bulb), isthmus, terminal bulb.
PHARYNX_PROFILE_UM = ((5, 3), (20, 6), (50, 6), (58, 11), (72, 11), (80, 5), (110, 5), (118, 13), (135, 13),
                      (145, 4))
INTESTINE_RANGE_UM = (150.0, 870.0)
INTESTINE_RADIUS_FRACTION = 0.5  # of the body radius
INTESTINE_VENTRAL_SHIFT_FRACTION = 0.25  # its center lies this far (x body radius) ventral of the axis
INTESTINE_TAPER_UM = 25.0
LUMEN_RADIUS_UM = (1.5, 3.5)  # narrow, varying along the gut
GRANULE_FREE_APICAL_UM = 1.5  # brush border and terminal web next to the lumen hold no granules
CUTICLE_UM = 1.0  # cuticle + hypodermis above the muscle
MUSCLE_THICKNESS_UM = 2.5
MUSCLE_RANGE_UM = (12.0, 930.0)
MUSCLE_CELLS_PER_QUADRANT = (24, 24, 24, 23)  # dorsal-right, dorsal-left, ventral-right, ventral-left: 95
# Angles from the dorsal (or ventral) midline: medial row 8-43 deg, lateral row 43-78 deg.
MUSCLE_ANGLES_DEG = (8.0, 43.0, 78.0)
MUSCLE_GFP_PER_UM3 = 2000.0  # ~3 uM: strong muscle promoter, multicopy array
MUSCLE_GFP_LOG_SIGMA = 0.3
HISTONE_MCHERRY_PER_UM3 = 3000.0
INTESTINE_NUCLEUS_FACTOR = 1.6  # polyploid intestinal nuclei carry more histone
GRANULE_COUNT = 8000  # hundreds per intestinal cell
GRANULE_RADIUS_UM = (0.5, 1.5)
GRANULE_PER_UM3 = 20_000.0  # emitter equivalents (presets.GUT_AUTOFLUORESCENCE)
GRANULE_LOG_SIGMA = 0.4
GUT_DIFFUSE_PER_UM3 = 1500.0

# The 959 somatic nuclei of the adult hermaphrodite, by tissue (WormAtlas; grouped).
NUCLEI_PER_TISSUE = {
    "head neurons (nerve ring, ganglia)": 180,
    "ventral nerve cord": 82,
    "tail neurons": 40,
    "pharynx (non-neuronal)": 60,
    "body-wall muscle": 95,
    "hypodermis (hyp7)": 133,
    "seam cells": 32,
    "head and tail hypodermis": 20,
    "intestine": 34,
    "vulva, gonad, uterus, glia and other": 283,
}
NUCLEUS_RADIUS_UM = {  # 2-4 um nuclei; intestinal nuclei are large (polyploid)
    "head neurons (nerve ring, ganglia)": 1.0, "ventral nerve cord": 1.0, "tail neurons": 1.0,
    "pharynx (non-neuronal)": 1.3, "body-wall muscle": 1.6, "hypodermis (hyp7)": 1.7, "seam cells": 1.5,
    "head and tail hypodermis": 1.4, "intestine": 3.3, "vulva, gonad, uterus, glia and other": 1.3,
}


@dataclass(frozen=True, eq=False)
class WormBody:
    """Centerline and radius profiles of the worm (sampled every STEP_UM along s)."""

    centerline_um: np.ndarray  # (n, 2)
    tangent: np.ndarray  # (n, 2) unit vectors, nose to tail
    normal: np.ndarray  # (n, 2) unit vectors towards dorsal
    radius_um: np.ndarray
    pharynx_radius_um: np.ndarray
    intestine_radius_um: np.ndarray
    intestine_shift_um: np.ndarray  # ventral offset of the intestine's center
    lumen_radius_um: np.ndarray
    _maps: dict = field(default_factory=dict, compare=False, repr=False)

    MAP_CACHE_SIZE = 4

    @cached_property
    def _tree(self) -> cKDTree:
        return cKDTree(self.centerline_um)

    def index(self, s_um) -> np.ndarray:
        return np.clip(np.rint(np.asarray(s_um) / STEP_UM).astype(np.intp), 0, len(self.radius_um) - 1)

    def xyz(self, s_um, d_um, h_um) -> np.ndarray:
        """Stage positions (n, 3) of body coordinates (s, d, h)."""
        i = self.index(s_um)
        along_um = np.asarray(s_um) - i * STEP_UM
        xy_um = self.centerline_um[i] + self.normal[i] * np.asarray(d_um)[:, None] + self.tangent[i] * along_um[:, None]
        return np.column_stack((xy_um, self.radius_um[i] + h_um))

    def coordinates(self, x_um: np.ndarray, y_um: np.ndarray) -> tuple[slice, slice, np.ndarray, np.ndarray]:
        """Body coordinates of the pixel centers of a grid (1D X and Y, increasing).

        Returns the rows and columns of the box around the worm and, over that box,
        the nearest centerline index (-1 outside the body) and the offset d (um).
        Remembered for the last few grids (each stage position and pixel size).
        """
        key = (float(x_um[0]), float(y_um[0]), float(x_um[-1]), len(x_um), len(y_um))
        if key not in self._maps:
            self._maps[key] = self._map(x_um, y_um)
            while len(self._maps) > self.MAP_CACHE_SIZE:
                self._maps.pop(next(iter(self._maps)))
        return self._maps[key]

    def _map(self, x_um, y_um):
        reach_um = float(self.radius_um.max()) + STEP_UM
        low_um, high_um = self.centerline_um.min(axis=0) - reach_um, self.centerline_um.max(axis=0) + reach_um
        cols = slice(*np.searchsorted(x_um, (low_um[0], high_um[0])))
        rows = slice(*np.searchsorted(y_um, (low_um[1], high_um[1])))
        gx, gy = np.meshgrid(x_um[cols], y_um[rows])
        points = np.column_stack((gx.ravel(), gy.ravel()))
        n = len(self.radius_um)
        nearest = np.full(len(points), n)
        near = self._near_body(gx, gy, reach_um).ravel()
        if near.any():
            nearest[near] = self._tree.query(points[near], distance_upper_bound=reach_um)[1]
        found = nearest < n
        i = np.where(found, nearest, 0)
        offset = points - self.centerline_um[i]
        along_um = np.einsum("ij,ij->i", offset, self.tangent[i])
        d_um = np.einsum("ij,ij->i", offset, self.normal[i])
        past_end = ((i == 0) & (along_um < -STEP_UM / 2)) | ((i == n - 1) & (along_um > STEP_UM / 2))
        inside = found & ~past_end & (np.abs(d_um) < self.radius_um[i])
        return rows, cols, np.where(inside, i, -1).reshape(gx.shape), d_um.reshape(gx.shape)


    def _near_body(self, gx: np.ndarray, gy: np.ndarray, reach_um: float) -> np.ndarray:
        """Pixels that may lie within reach of the centerline: tested on every MAP_BLOCK-th
        pixel with the reach widened by a block's diagonal (exact, but ~5x fewer queries)."""
        if gx.size == 0 or gx.shape[1] < 2:
            return np.ones(gx.shape, dtype=bool)
        block_um = MAP_BLOCK * float(gx[0, 1] - gx[0, 0]) * np.sqrt(2.0)
        corners = np.column_stack((gx[::MAP_BLOCK, ::MAP_BLOCK].ravel(), gy[::MAP_BLOCK, ::MAP_BLOCK].ravel()))
        dist = self._tree.query(corners, distance_upper_bound=reach_um + block_um)[0]
        hit = np.isfinite(dist).reshape(gx[::MAP_BLOCK, ::MAP_BLOCK].shape)
        return np.repeat(np.repeat(hit, MAP_BLOCK, axis=0), MAP_BLOCK, axis=1)[:gx.shape[0], :gx.shape[1]]


@dataclass(frozen=True, eq=False)
class MuscleCells:
    """Body-wall muscle cells: per quadrant and row, cell edges along s and GFP brightness."""

    edges_um: tuple[tuple[np.ndarray, np.ndarray], ...]  # [quadrant][row]: (n_cells + 1,)
    density_per_um3: tuple[tuple[np.ndarray, np.ndarray], ...]  # [quadrant][row]: (n_cells,)

    def density(self, quadrant: np.ndarray, row: int, s_um: np.ndarray) -> np.ndarray:
        """GFP density of the cell at (quadrant, row, s); 0 beyond the muscle."""
        out = np.zeros(np.shape(s_um))
        for q in range(len(self.edges_um)):
            here = quadrant == q
            edges, values = self.edges_um[q][row], self.density_per_um3[q][row]
            k = np.searchsorted(edges, s_um[here]) - 1
            out[here] = np.where((k >= 0) & (k < len(values)), values[np.clip(k, 0, len(values) - 1)], 0.0)
        return out

    def centers(self) -> list[tuple[int, int, float]]:
        """(quadrant, row, s) of every cell's middle."""
        return [(q, row, float(m)) for q, rows in enumerate(self.edges_um) for row, e in enumerate(rows)
                for m in (e[:-1] + e[1:]) / 2]


@dataclass(frozen=True, eq=False)
class WormLayer:
    """A continuous stained tissue of the worm (specimens.TissueLayer): 'muscle' or 'gut'."""

    body: WormBody
    kind: str
    label: str
    density_per_um3: float
    muscle: MuscleCells | None = None
    offset_um: tuple[float, float] = (0.0, 0.0)

    @property
    def z_extent_um(self) -> tuple[float, float]:
        return 0.0, 2.0 * float(self.body.radius_um.max())

    def translated(self, dx_um: float, dy_um: float, keep_within_um: float | None = None) -> "WormLayer":
        return replace(self, offset_um=(self.offset_um[0] + dx_um, self.offset_um[1] + dy_um))

    def columns(self, x_um: np.ndarray, y_um: np.ndarray) -> tuple[slice, slice, list]:
        rows, cols, index, d_um = self.body.coordinates(x_um - self.offset_um[0], y_um - self.offset_um[1])
        intervals = _muscle_intervals if self.kind == "muscle" else _gut_intervals
        return rows, cols, intervals(self, index, d_um)


def _muscle_intervals(layer: WormLayer, index: np.ndarray, d_um: np.ndarray) -> list:
    """Four quadrants of the muscle shell [r - cuticle - thickness, r - cuticle], two cell rows
    each, limited to angles MUSCLE_ANGLES_DEG from the dorsal/ventral midline: per pixel at
    offset d, a shell of radius rho at angle a from the midline lies at |h| = sqrt(rho^2 - d^2),
    with tan(a) = |h| / |d|, so each row is one Z interval above and one below the axis."""
    body, inside = layer.body, index >= 0
    i = np.where(inside, index, 0)
    r_um, a_um = body.radius_um[i], np.abs(d_um)
    outer_um = r_um - CUTICLE_UM
    shell_low_um = np.sqrt(np.clip((outer_um - MUSCLE_THICKNESS_UM) ** 2 - a_um**2, 0.0, None))
    shell_high_um = np.sqrt(np.clip(outer_um**2 - a_um**2, 0.0, None))
    intervals = []
    for row, (low_deg, high_deg) in enumerate(zip(MUSCLE_ANGLES_DEG[:-1], MUSCLE_ANGLES_DEG[1:])):
        low_um = np.maximum(shell_low_um, a_um * np.tan(np.radians(low_deg)))
        high_um = np.where(inside, np.minimum(shell_high_um, a_um * np.tan(np.radians(high_deg))), 0.0)
        for side in (1, -1):  # right (above the axis), left (below)
            quadrant = np.where(d_um > 0, 0, 2) + (side < 0)
            density = layer.muscle.density(quadrant, row, i * STEP_UM) * (high_um > low_um)
            z_low_um, z_high_um = (r_um + low_um, r_um + high_um) if side > 0 else (r_um - high_um, r_um - low_um)
            intervals.append((z_low_um, z_high_um, density))
    return intervals


def _gut_intervals(layer: WormLayer, index: np.ndarray, d_um: np.ndarray) -> list:
    """The intestine (a tube shifted ventrally) minus its lumen: two Z intervals per pixel."""
    body, inside = layer.body, index >= 0
    i = np.where(inside, index, 0)
    a_um = np.abs(d_um + body.intestine_shift_um[i])  # distance from the intestine's center plane
    half_um = np.sqrt(np.clip(body.intestine_radius_um[i] ** 2 - a_um**2, 0.0, None))
    lumen_um = np.sqrt(np.clip(body.lumen_radius_um[i] ** 2 - a_um**2, 0.0, None))
    density = np.where(inside & (half_um > lumen_um), layer.density_per_um3, 0.0)
    axis_um = body.radius_um[i]
    return [(axis_um + lumen_um, axis_um + half_um, density), (axis_um - half_um, axis_um - lumen_um, density)]


# --- Building the worm ------------------------------------------------------

def _smooth_noise(rng: np.random.Generator, s_um: np.ndarray, wavelengths_um=(40.0, 90.0, 150.0)) -> np.ndarray:
    """Smooth random profile in [-1, 1] along the worm (sum of sinusoids)."""
    total = sum(np.sin(2 * np.pi * s_um / w + rng.uniform(0, 2 * np.pi)) for w in wavelengths_um)
    return total / len(wavelengths_um)


def _centerline(rng: np.random.Generator, s_um: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A gently curved centerline (curvature varies smoothly), head to tail along X, with the
    middle of the worm at the slide center (where the stage starts)."""
    turn_rad = np.radians(TOTAL_TURN_DEG) * rng.uniform(0.85, 1.15)
    curvature = 1.0 + 0.5 * np.sin(2 * np.pi * s_um / LENGTH_UM + rng.uniform(0, 2 * np.pi))
    heading = np.concatenate(([0.0], np.cumsum((curvature[1:] + curvature[:-1]) / 2))) * STEP_UM
    heading *= turn_rad / heading[-1]
    tangent = np.column_stack((np.cos(heading), np.sin(heading)))
    points = np.concatenate(([[0.0, 0.0]], np.cumsum((tangent[1:] + tangent[:-1]) / 2 * STEP_UM, axis=0)))
    chord = points[-1] - points[0]
    angle = -np.arctan2(chord[1], chord[0]) + (np.pi if rng.uniform() < 0.5 else 0.0)  # head left or right
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points, tangent = points @ rotation.T, tangent @ rotation.T
    points -= points[len(points) // 2]
    return points, tangent


def worm_body(rng: np.random.Generator) -> WormBody:
    """The worm's shape: centerline, body, pharynx, intestine and lumen profiles."""
    s_um = np.arange(0.0, LENGTH_UM + STEP_UM / 2, STEP_UM)
    points, tangent = _centerline(rng, s_um)
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))  # right of the heading: outside of the curve
    radius_um = np.interp(s_um, *zip(*RADIUS_PROFILE_UM))
    pharynx_um = np.interp(s_um, *zip(*PHARYNX_PROFILE_UM), left=0.0, right=0.0)
    start_um, stop_um = INTESTINE_RANGE_UM
    taper = np.clip(np.minimum(s_um - start_um, stop_um - s_um) / INTESTINE_TAPER_UM, 0.0, 1.0)
    intestine_um = INTESTINE_RADIUS_FRACTION * radius_um * np.sqrt(taper)
    low_um, high_um = LUMEN_RADIUS_UM
    lumen_um = (low_um + (high_um - low_um) * (0.5 + 0.5 * _smooth_noise(rng, s_um))) * (taper > 0)
    return WormBody(points, tangent, normal, radius_um, pharynx_um, intestine_um,
                    INTESTINE_VENTRAL_SHIFT_FRACTION * radius_um, np.minimum(lumen_um, 0.5 * intestine_um))


def _muscle_cells(rng: np.random.Generator) -> MuscleCells:
    """95 cells: per quadrant two rows, staggered by half a cell, edges jittered by 15 %."""
    start_um, stop_um = MUSCLE_RANGE_UM
    edges, densities = [], []
    for count in MUSCLE_CELLS_PER_QUADRANT:
        rows_e, rows_d = [], []
        for row, n in enumerate((count - count // 2, count // 2)):
            length_um = (stop_um - start_um) / (n + 0.5 * row)
            inner = start_um + length_um * (np.arange(1, n) + 0.5 * row + rng.uniform(-0.15, 0.15, n - 1))
            rows_e.append(np.concatenate(([start_um], inner, [stop_um])))
            rows_d.append(MUSCLE_GFP_PER_UM3 * rng.lognormal(0.0, MUSCLE_GFP_LOG_SIGMA, n))
        edges.append(tuple(rows_e))
        densities.append(tuple(rows_d))
    return MuscleCells(tuple(edges), tuple(densities))


def _polar(rng, n, low, high):
    """n radii spread uniformly over the area of an annulus [low, high], and random angles."""
    high = np.maximum(high, low)  # e.g. where the pharyngeal bulb nearly fills the head
    return np.sqrt(rng.uniform(np.square(low), np.square(high), size=n)), rng.uniform(0, 2 * np.pi, n)


def _tissue_nuclei(rng, body: WormBody, tissue: str, n: int) -> np.ndarray:
    """Body coordinates (s, d, h) of the nuclei of one tissue (see NUCLEI_PER_TISSUE)."""
    r = lambda s: body.radius_um[body.index(s)]  # noqa: E731
    if tissue.startswith("head neurons"):
        s = np.clip(rng.normal(100.0, 22.0, n), 45.0, 150.0)
        rho, psi = _polar(rng, n, body.pharynx_radius_um[body.index(s)] + 1.5, r(s) - 4.5)
    elif tissue == "ventral nerve cord":
        s = rng.uniform(150.0, 860.0, n)
        rho, psi = r(s) - 2.5, np.pi + rng.normal(0.0, 0.05, n)
    elif tissue == "tail neurons":
        s = rng.uniform(870.0, 925.0, n)
        rho, psi = _polar(rng, n, 0.0, 0.6 * r(s))
    elif tissue.startswith("pharynx"):
        s = rng.uniform(8.0, 140.0, n)
        rho, psi = _polar(rng, n, 0.0, np.maximum(body.pharynx_radius_um[body.index(s)] - 1.2, 0.0))
    elif tissue == "hypodermis (hyp7)":
        s, lateral = rng.uniform(60.0, 900.0, n), rng.uniform(size=n) < 2 / 3
        psi = np.where(lateral, rng.choice((-1.0, 1.0), n) * np.pi / 2 + rng.normal(0, 0.12, n),
                       rng.choice((0.0, np.pi), n) + rng.normal(0, 0.04, n))
        rho = r(s) - 1.6
    elif tissue == "seam cells":
        s = np.tile(np.linspace(90.0, 870.0, n // 2), 2)
        rho, psi = r(s) - 2.0, np.repeat((np.pi / 2, -np.pi / 2), n // 2)
    elif tissue == "head and tail hypodermis":
        s = np.where(np.arange(n) < 12, rng.uniform(5.0, 50.0, n), rng.uniform(900.0, 960.0, n))
        rho, psi = 0.8 * r(s), rng.uniform(0, 2 * np.pi, n)
    else:
        return _gonad_region_nuclei(rng, body, n)
    return np.column_stack((s, rho * np.cos(psi), rho * np.sin(psi)))


def _gonad_region_nuclei(rng, body: WormBody, n: int) -> np.ndarray:
    """Vulva and its muscles (38, ventral mid-body), two spermathecae (48), and the somatic gonad,
    uterus, glia and other cells (the rest, mostly dorsal of the gut)."""
    s = np.concatenate((rng.uniform(490.0, 510.0, 38), rng.normal(330.0, 12.0, 24), rng.normal(670.0, 12.0, 24),
                        rng.uniform(180.0, 820.0, n - 86)))
    psi = np.concatenate((np.pi + rng.normal(0, 0.3, 38), rng.uniform(-1.0, 1.0, 48), rng.uniform(-1.2, 1.2, n - 86)))
    r_um = body.radius_um[body.index(s)]
    rho = r_um * np.concatenate((rng.uniform(0.55, 0.85, 38), rng.uniform(0.3, 0.8, 48), rng.uniform(0.35, 0.85, n - 86)))
    return np.column_stack((s, rho * np.cos(psi), rho * np.sin(psi)))


def _muscle_and_gut_nuclei(rng, body: WormBody, muscle: MuscleCells) -> dict[str, np.ndarray]:
    """One nucleus in the middle of each muscle cell; intestinal nuclei in 9 rings (int1-int9)."""
    q, row, s = (np.array(v) for v in zip(*muscle.centers()))
    angle = np.radians(np.where(row == 0, 25.5, 60.5))  # middle of the medial / lateral row
    angle = np.where(q < 2, angle, np.pi - angle) * np.where(q % 2 == 0, 1.0, -1.0)  # ventral; left side
    rho = body.radius_um[body.index(s)] - CUTICLE_UM - MUSCLE_THICKNESS_UM / 2
    muscle_nuclei = np.column_stack((s, rho * np.cos(angle), rho * np.sin(angle)))
    per_ring = (4, 4, 4, 4, 4, 4, 4, 3, 3)
    s = np.repeat(np.linspace(175.0, 845.0, 9), per_ring) + rng.uniform(-12.0, 12.0, sum(per_ring))
    i = body.index(s)
    side = np.where(np.arange(len(s)) % 2 == 0, 1.0, -1.0)
    rho = 0.55 * body.intestine_radius_um[i]
    gut = np.column_stack((s, rng.uniform(-0.2, 0.2, len(s)) * rho - body.intestine_shift_um[i], side * rho))
    return {"body-wall muscle": muscle_nuclei, "intestine": gut}


def worm_nuclei(rng, body: WormBody, muscle: MuscleCells) -> tuple[SphereSet, np.ndarray]:
    """All 959 somatic nuclei (histone-mCherry) and the intestinal nuclei's (center, radius) rows."""
    fixed = _muscle_and_gut_nuclei(rng, body, muscle)
    centers, radii, densities = [], [], []
    for tissue, count in NUCLEI_PER_TISSUE.items():
        sdh = fixed[tissue] if tissue in fixed else _tissue_nuclei(rng, body, tissue, count)
        radii.append(NUCLEUS_RADIUS_UM[tissue] * rng.uniform(0.9, 1.1, count))
        xyz = body.xyz(*sdh.T)
        xyz[:, 2] = np.maximum(xyz[:, 2], radii[-1] + 0.2)  # no nucleus pokes through the cuticle into the glass
        centers.append(xyz)
        factor = INTESTINE_NUCLEUS_FACTOR if tissue == "intestine" else 1.0
        densities.append(np.full(count, HISTONE_MCHERRY_PER_UM3 * factor))
    gut = list(NUCLEI_PER_TISSUE).index("intestine")
    nuclei = SphereSet(np.concatenate(centers), np.concatenate(radii), np.concatenate(densities), "mCherry")
    return nuclei, np.column_stack((centers[gut], radii[gut]))


def gut_granules(rng, body: WormBody, gut_nuclei: np.ndarray, count: int = GRANULE_COUNT) -> SphereSet:
    """Autofluorescent granules filling the intestinal cells: spread by volume, outside the lumen
    and the intestinal nuclei; radii log-uniform in GRANULE_RADIUS_UM."""
    weights = body.intestine_radius_um**2
    n = 3 * count
    s = rng.choice(len(weights), n, p=weights / weights.sum()) * STEP_UM + rng.uniform(-0.25, 0.25, n)
    i = body.index(s)
    radius = np.exp(rng.uniform(*np.log(GRANULE_RADIUS_UM), n))
    low_um = body.lumen_radius_um[i] + GRANULE_FREE_APICAL_UM + radius
    high_um = body.intestine_radius_um[i] - radius
    rho, psi = _polar(rng, n, low_um, np.maximum(high_um, low_um))
    xyz = body.xyz(s, rho * np.cos(psi) - body.intestine_shift_um[i], rho * np.sin(psi))
    gap_um = np.linalg.norm(xyz[:, None, :] - gut_nuclei[None, :, :3], axis=2) - gut_nuclei[None, :, 3]
    keep = np.flatnonzero((high_um > low_um) & np.all(gap_um > radius[:, None], axis=1))[:count]
    densities = GRANULE_PER_UM3 * rng.lognormal(0.0, GRANULE_LOG_SIGMA, len(keep))
    return SphereSet(xyz[keep], radius[keep], densities, AUTOFLUORESCENCE)


def c_elegans(seed: int = 1) -> Specimen:
    """A live adult hermaphrodite: muscle GFP, nuclear mCherry and gut autofluorescence."""
    rng = np.random.default_rng(seed)
    body = worm_body(rng)
    muscle = _muscle_cells(rng)
    nuclei, gut_nuclei = worm_nuclei(rng, body, muscle)
    layers = (WormLayer(body, "muscle", "EGFP", MUSCLE_GFP_PER_UM3, muscle),
              WormLayer(body, "gut", AUTOFLUORESCENCE, GUT_DIFFUSE_PER_UM3))
    return Specimen(NAME, spheres=(nuclei, gut_granules(rng, body, gut_nuclei)), layers=layers, medium=WATER)
