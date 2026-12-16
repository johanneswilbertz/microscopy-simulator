"""A live adult *C. elegans* hermaphrodite mounted for imaging: a thick tissue specimen.

Mounting
--------
A young adult (~1 mm long, ~60 um thick when free) paralysed with levamisole (an
acetylcholine-receptor agonist: the body-wall muscles contract and the worm
stays still without fixation) on a 2 % agarose pad under a coverslip, lying on
its left side and gently curved. On the inverted stand the worm rests on the
coverslip. The coverslip on the soft pad presses it gently, so its cross-section
is an oval (FLATTENING: height / width 0.7, the area unchanged): ~72 um wide in
the image and ~50 um high, from z = 0 up. The flattened underside curves less,
so a wider band of the muscle next to the glass lies in one focal plane. Still
thick enough for the depth engine (slab_imaging.py), and its out-of-focus light
fills the image with haze.

Body coordinates
----------------
Arc length s along the centerline (0 = nose), the in-plane offset d from the
centerline (positive = dorsal) and the height h above the body axis (h > 0:
the worm's right side, facing away from the glass), all measured in the round
body: a tube of radius r(s). The flattened worm is that tube stretched by
WIDTH_SCALE in d and squashed by HEIGHT_SCALE in h (their product is 1, so
volumes and dye totals keep): a point (s, d, h) lies at offset WIDTH_SCALE x d
from the centerline and at z = HEIGHT_SCALE x (r + h), touching the glass along
its length. Muscle stripes are laid out along the real (oval) surface (arc_um).
Nuclei and granules keep their round shape; only their positions follow.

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
  brightness varies, as in multicopy transgenic lines). Each quadrant's two
  staggered rows of rhomboid cells (ends running obliquely across the row) show
  dim junctions between cells, a dark void where each cell's nucleus excludes
  the GFP, and the myofilament lattice as fine stripes: obliquely striated
  muscle, A- and I-band rows ~1.2-1.5 um apart running nearly along the body
  axis (~6 deg off it), wavering slightly. Quadrant edges waver along the body.
- Histone-mCherry from a ubiquitous somatic promoter: all 959 somatic nuclei
  (NUCLEI_PER_TISSUE). Multicopy transgenes are silenced in the germline, so
  the gonad stays dark apart from its somatic nuclei. Each nucleus has a pale
  base, chromatin clumps (more at the nuclear periphery, as heterochromatin at
  the lamina) and a dark nucleolus; neuronal nuclei are small and dense, the 34
  polyploid intestinal nuclei large, elongated along the body, with a
  prominent nucleolus.
- Gut granule autofluorescence (presets.GUT_AUTOFLUORESCENCE, broad: seen in
  several channels): ~14,000 granules 1-2.5 um across, of varied brightness,
  some with a brighter core, packed in the intestinal cells but not in the
  granule-free zone along the lumen; and a dim diffuse autofluorescence of the
  intestinal cytoplasm, which shows the lumen as a dark line.

Drawing: muscle and the diffuse gut are WormLayers (the exact stained Z
intervals through each pixel, computed in body coordinates); nuclei, chromatin
clumps, nucleoli and granules are SphereSets (intestinal nuclei: Ellipsoids),
drawn vectorized, and only those near the planes being drawn (Specimen.within_z).
A nucleolus is a sphere of negative density that cancels the nuclear base
there (drawing is linear), so each nucleus holds exactly its histone. Muscle
stripes finer than the drawing grid lose their contrast as a pixel's average
would (no moire at low magnification; the optics then decide what is seen).

Simplifications: the flattening is a plain oval (no flat contact patch), and
the muscle and hypodermis get as thin at the top and bottom as the squash makes
them; no germline, embryos, cuticle autofluorescence, dense bodies or pharyngeal
muscle; small nuclei are spheres; the stripes are one shell-wide pattern per
pixel (their depth within the 2.5 um muscle is not resolved).
"""

from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np
from scipy.spatial import cKDTree

from .presets import GUT_AUTOFLUORESCENCE, SCATTERING_LENGTH_520NM_UM, WATER
from .specimens import Ellipsoid, SphereSet, Specimen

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
FLATTENING = 0.7  # height / width of the cross-section, pressed by the coverslip (1 = round)
WIDTH_SCALE, HEIGHT_SCALE = FLATTENING**-0.5, FLATTENING**0.5  # in the image (d) and in z; area unchanged
CUTICLE_UM = 1.0  # cuticle + hypodermis above the muscle
MUSCLE_THICKNESS_UM = 2.5
MUSCLE_RANGE_UM = (12.0, 930.0)
MUSCLE_CELLS_PER_QUADRANT = (24, 24, 24, 23)  # dorsal-right, dorsal-left, ventral-right, ventral-left: 95
# Angles from the dorsal (or ventral) midline: medial row 8-43 deg, lateral row 43-78 deg.
MUSCLE_ANGLES_DEG = (8.0, 43.0, 78.0)
MUSCLE_GFP_PER_UM3 = 2000.0  # ~3 uM: strong muscle promoter, multicopy array
MUSCLE_GFP_LOG_SIGMA = 0.3
MUSCLE_EDGE_WOBBLE_DEG = (1.5, 0.8, 1.5)  # quadrant edges and the row junction waver this much along s
MUSCLE_EDGE_WAVELENGTHS_UM = (23.0, 47.0, 97.0)
MUSCLE_END_SLANT_UM = 14.0  # a cell's end crosses its row obliquely, shifting this far along s
MUSCLE_JUNCTION_UM = 0.5  # 1/e half-width of the dim gap between neighbouring cells
MUSCLE_JUNCTION_DEPTH = 0.6
MUSCLE_NUCLEUS_ANGLES_DEG = (25.5, 60.5)  # nucleus of a medial / lateral row cell (middle of the row)
MUSCLE_NUCLEUS_VOID_UM = (2.4, 1.9)  # semi-axes along s and around the body of the GFP-free nucleus region
MUSCLE_NUCLEUS_VOID_DEPTH = 0.85
STRIATION_PERIOD_UM = (1.2, 1.5)  # per cell
STRIATION_DEPTH = 0.35  # stripe contrast (+/- of the mean)
STRIATION_OBLIQUE_DEG = 6.0
MUSCLE_TEXTURE = 0.12  # smooth brightness variation within a cell
HISTONE_MCHERRY_PER_UM3 = 3000.0
NUCLEUS_DENSITY_FACTOR = {  # neuronal chromatin is compact; polyploid intestinal nuclei carry more histone
    "head neurons (nerve ring, ganglia)": 1.3, "ventral nerve cord": 1.3, "tail neurons": 1.3, "intestine": 1.6,
}
CHROMATIN_BASE_FRACTION = 0.65  # of a nucleus's mean density spread evenly; the rest in clumps
CLUMPS_PER_UM2 = 12.0  # chromatin clumps per nucleus: this x (mean radius)^2, at least 4
CLUMP_RADIUS_UM = (0.15, 0.28)  # x (mean nuclear radius / um)^0.6
PERIPHERAL_CLUMP_FRACTION = 0.6  # heterochromatin at the nuclear lamina
NUCLEOLUS_FRACTION = {"intestine": 0.3, "head neurons (nerve ring, ganglia)": 0.18, "ventral nerve cord": 0.18,
                      "tail neurons": 0.18}  # of the smallest semi-axis; others NUCLEOLUS_DEFAULT_FRACTION
NUCLEOLUS_DEFAULT_FRACTION = 0.22
INTESTINE_NUCLEUS_AXES = (1.3, 0.88, 0.88)  # x radius: elongated along the body, same volume
GRANULE_COUNT = 14_000  # hundreds per intestinal cell, ~10 % of its volume
GRANULE_RADIUS_UM = (0.5, 1.25)
GRANULE_PER_UM3 = 20_000.0  # emitter equivalents (presets.GUT_AUTOFLUORESCENCE)
GRANULE_LOG_SIGMA = 0.5
GRANULE_CORE_SHARE = 0.4  # of granules wider than GRANULE_CORE_MIN_UM get a brighter core
GRANULE_CORE_MIN_UM = 0.7
GRANULE_CORE_RADIUS = 0.45  # x the granule's radius
GRANULE_CORE_BOOST = 0.8  # extra density of the core, x the granule's density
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
        """Stage positions (n, 3) of body coordinates (s, d, h), in the flattened worm."""
        i = self.index(s_um)
        along_um = np.asarray(s_um) - i * STEP_UM
        offset_um = WIDTH_SCALE * np.asarray(d_um)[:, None]
        xy_um = self.centerline_um[i] + self.normal[i] * offset_um + self.tangent[i] * along_um[:, None]
        return np.column_stack((xy_um, self.z_um(i, h_um)))

    def z_um(self, i, h_um):
        """Stage height of body height h at centerline index i (the axis at HEIGHT_SCALE x r)."""
        return HEIGHT_SCALE * (self.radius_um[i] + h_um)

    def coordinates(self, x_um: np.ndarray, y_um: np.ndarray) -> tuple[slice, slice, np.ndarray, np.ndarray]:
        """Body coordinates of the pixel centers of a grid (1D X and Y, increasing).

        Returns the rows and columns of the box around the worm and, over that box,
        the nearest centerline index (-1 outside the body) and the offset d (um, in
        the round body: the offset in the image / WIDTH_SCALE).
        Remembered for the last few grids (each stage position and pixel size).
        """
        key = (float(x_um[0]), float(y_um[0]), float(x_um[-1]), len(x_um), len(y_um))
        if key not in self._maps:
            self._maps[key] = self._map(x_um, y_um)
            while len(self._maps) > self.MAP_CACHE_SIZE:
                self._maps.pop(next(iter(self._maps)))
        return self._maps[key]

    def _map(self, x_um, y_um):
        reach_um = WIDTH_SCALE * float(self.radius_um.max()) + STEP_UM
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
        d_um = np.einsum("ij,ij->i", offset, self.normal[i]) / WIDTH_SCALE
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
    """Body-wall muscle cells: per quadrant and row, cell edges along s (at the row's middle),
    GFP brightness and stripe period; per quadrant the angles of its edges along the body."""

    edges_um: tuple[tuple[np.ndarray, np.ndarray], ...]  # [quadrant][row]: (n_cells + 1,)
    density_per_um3: tuple[tuple[np.ndarray, np.ndarray], ...]  # [quadrant][row]: (n_cells,)
    period_um: tuple[tuple[np.ndarray, np.ndarray], ...]  # [quadrant][row]: (n_cells,)
    angle_bounds_rad: np.ndarray  # (4, n_s, 3): medial edge, row junction, lateral edge from the midline
    phases: np.ndarray  # (4, 4): random phases of each quadrant's stripe wobble and texture

    QUADRANT_SHIFT_UM = 10_000.0  # quadrants side by side on one axis, for one search per row

    @cached_property
    def _rows(self) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]:
        """Per row: the four quadrants' edges on one axis (quadrant q shifted by q x QUADRANT_SHIFT_UM),
        and per edge the density and stripe period of the cell starting there (0 after the last)."""
        rows = []
        for row in (0, 1):
            quadrants = range(len(self.edges_um))
            rows.append((np.concatenate([self.edges_um[q][row] + q * self.QUADRANT_SHIFT_UM for q in quadrants]),
                         np.concatenate([np.append(self.density_per_um3[q][row], 0.0) for q in quadrants]),
                         np.concatenate([np.append(self.period_um[q][row], 1.0) for q in quadrants])))
        return tuple(rows)

    def cells(self, quadrant, row: int, s_um, u, row_width_um):
        """Per point (u: 0-1 across the row from its medial side): the cell's GFP density (0
        beyond the muscle) and stripe period, the offset along s from the cell's middle, and the
        distance to its nearer end (the ends cross the row obliquely, MUSCLE_END_SLANT_UM)."""
        edges, density, period = self._rows[row]
        s_um = s_um - MUSCLE_END_SLANT_UM * (u - 0.5) * (1.0 if row == 0 else -1.0)
        g_um = s_um + quadrant * self.QUADRANT_SHIFT_UM
        k = np.searchsorted(edges, g_um) - 1
        before = k < 0
        k = np.clip(k, 0, len(edges) - 2)
        low_um, high_um = edges[k], edges[k + 1]
        end_um = np.minimum(g_um - low_um, high_um - g_um) * row_width_um / np.hypot(row_width_um, MUSCLE_END_SLANT_UM)
        return np.where(before, 0.0, density[k]), period[k], g_um - (low_um + high_um) / 2, end_um

    def density(self, quadrant, row: int, s_um, angle_rad, rho_um, u, row_width_um):
        """GFP density at a point of the shell (the cell's brightness, dimmed at its junctions and
        its nucleus, with a smooth texture) and the cell's stripe period. Distances around the
        body are measured along the oval surface (arc_um)."""
        density, period, ds_um, end_um = self.cells(quadrant, row, s_um, u, row_width_um)
        side_um = np.minimum(u, 1.0 - u) * row_width_um
        gap = np.maximum(np.exp(-(end_um / MUSCLE_JUNCTION_UM) ** 2), np.exp(-(side_um / MUSCLE_JUNCTION_UM) ** 2))
        dc_um = arc_um(rho_um, angle_rad) - arc_um(rho_um, np.radians(MUSCLE_NUCLEUS_ANGLES_DEG[row]))
        semi_s_um, semi_c_um = MUSCLE_NUCLEUS_VOID_UM
        void = np.exp(-(((ds_um / semi_s_um) ** 2 + (dc_um / semi_c_um) ** 2) ** 2))
        p = self.phases[quadrant]
        bend = 1.7 * np.sin(2 * np.pi * arc_um(rho_um, angle_rad) / 13.0 + p[..., 3])  # wavy, not a checkerboard
        texture = 1.0 + MUSCLE_TEXTURE * np.sin(2 * np.pi * s_um / 23.0 + p[..., 2] + bend)
        return density * (1.0 - MUSCLE_JUNCTION_DEPTH * gap) * (1.0 - MUSCLE_NUCLEUS_VOID_DEPTH * void) * texture, period

    def striation_phase(self, quadrant, s_um, c_um, period_um) -> np.ndarray:
        """Phase (rad) of the stripes at (s, c = distance around the body): bands along the body,
        slightly oblique (STRIATION_OBLIQUE_DEG, mirrored between left and right quadrants), wavering."""
        p = self.phases[quadrant]
        oblique = np.tan(np.radians(STRIATION_OBLIQUE_DEG)) * np.where(quadrant % 2 == 0, 1.0, -1.0)
        wobble = 1.5 * np.sin(2 * np.pi * s_um / 27.0 + p[..., 0])
        wobble += 0.8 * np.sin(2 * np.pi * (c_um / 9.0 + s_um / 61.0) + p[..., 1])
        return 2 * np.pi * (c_um + oblique * s_um) / period_um + wobble

    def striation_contrast(self, quadrant, s_um, c_um) -> np.ndarray:
        """Stripe contrast varying smoothly within cells (between 0.6 and 1 x STRIATION_DEPTH)."""
        p = self.phases[quadrant]
        return STRIATION_DEPTH * (0.8 + 0.2 * np.sin(2 * np.pi * (s_um / 7.3 + c_um / 4.1) + p[..., 0] - p[..., 3]))

    def shell_density(self, quadrant, row: int, s_um, a_um, h_um, bounds_rad, rho_um, pixel_um: float):
        """GFP density of a row's cells seen through pixels at |d| = a whose column meets the row's
        middle at height h (1D arrays of the pixels that show this row), stripes included.

        Seen from below, the shell is foreshortened across the body: around it, a step of angle
        da spans rho x g(a) x da on the oval surface (arc_um) but WIDTH_SCALE x h x da in the
        image, so stripes of period p repeat every p x WIDTH_SCALE x h / (rho g) there (along the
        body, every p / tan(STRIATION_OBLIQUE_DEG)); their contrast is what a pixel keeps.
        a, h and rho are in the round body."""
        low_rad, high_rad = bounds_rad[:, row], bounds_rad[:, row + 1]
        angle_rad = np.arctan2(h_um, a_um)
        u = np.clip((angle_rad - low_rad) / (high_rad - low_rad), 0.0, 1.0)
        width_um = arc_um(rho_um, high_rad) - arc_um(rho_um, low_rad)
        density, period_um = self.density(quadrant, row, s_um, angle_rad, rho_um, u, width_um)
        c_um = arc_um(rho_um, angle_rad)
        phase = self.striation_phase(quadrant, s_um, c_um, period_um)
        across = rho_um * _stretch(angle_rad) / (WIDTH_SCALE * np.maximum(h_um, 1e-3)) / period_um
        cycles_per_px = pixel_um * np.hypot(across, np.tan(np.radians(STRIATION_OBLIQUE_DEG)) / period_um)
        contrast = self.striation_contrast(quadrant, s_um, c_um) * pixel_average(cycles_per_px)
        return density * (1.0 + contrast * np.cos(phase))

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
        return 0.0, 2.0 * HEIGHT_SCALE * float(self.body.radius_um.max())

    def translated(self, dx_um: float, dy_um: float, keep_within_um: float | None = None) -> "WormLayer":
        return replace(self, offset_um=(self.offset_um[0] + dx_um, self.offset_um[1] + dy_um))

    def columns(self, x_um: np.ndarray, y_um: np.ndarray) -> tuple[slice, slice, list]:
        rows, cols, index, d_um = self.body.coordinates(x_um - self.offset_um[0], y_um - self.offset_um[1])
        if self.kind == "gut":
            return rows, cols, _gut_intervals(self, index, d_um)
        pixel_um = float(x_um[1] - x_um[0]) if len(x_um) > 1 else 1.0
        return rows, cols, _muscle_intervals(self, index, d_um, pixel_um / WIDTH_SCALE)


def _muscle_intervals(layer: WormLayer, index: np.ndarray, d_um: np.ndarray, pixel_um: float) -> list:
    """Four quadrants of the muscle shell [r - cuticle - thickness, r - cuticle], two cell rows
    each, between the wavering angles MuscleCells.angle_bounds_rad from the dorsal/ventral
    midline: per pixel at offset d, a shell of radius rho at angle a from the midline lies at
    |h| = sqrt(rho^2 - d^2), with tan(a) = |h| / |d|, so each row is one Z interval above and
    one below the axis. Computed only for pixels inside the body, its density
    (MuscleCells.shell_density) only where the row shows. d, pixel size and the intervals
    are in the round body; z = HEIGHT_SCALE x (r + h) flattens them (densities keep: the
    squash keeps volumes)."""
    body, muscle = layer.body, layer.muscle
    inside = np.flatnonzero(index.reshape(-1) >= 0)
    i, d_um = index.reshape(-1)[inside], d_um.reshape(-1)[inside]
    r_um, a_um = body.radius_um[i], np.abs(d_um)
    outer_um = r_um - CUTICLE_UM
    shell_low_um = np.sqrt(np.clip((outer_um - MUSCLE_THICKNESS_UM) ** 2 - a_um**2, 0.0, None))
    shell_high_um = np.sqrt(np.clip(outer_um**2 - a_um**2, 0.0, None))
    intervals = []
    for side in (1, -1):  # right (above the axis), left (below)
        quadrant = np.where(d_um > 0, 0, 2) + (side < 0)
        bounds_rad = muscle.angle_bounds_rad[quadrant, i]
        for row in (0, 1):
            low_um = np.maximum(shell_low_um, a_um * np.tan(bounds_rad[:, row]))
            high_um = np.minimum(shell_high_um, a_um * np.tan(bounds_rad[:, row + 1]))
            shown = np.flatnonzero(high_um > low_um)
            density = np.zeros(len(i))
            density[shown] = muscle.shell_density(
                quadrant[shown], row, i[shown] * STEP_UM, a_um[shown], (low_um[shown] + high_um[shown]) / 2,
                bounds_rad[shown], outer_um[shown] - MUSCLE_THICKNESS_UM / 2, pixel_um)
            h_low_um, h_high_um = (low_um, high_um) if side > 0 else (-high_um, -low_um)
            z_low_um, z_high_um = HEIGHT_SCALE * (r_um + h_low_um), HEIGHT_SCALE * (r_um + h_high_um)
            intervals.append(tuple(_on_grid(v * (high_um > low_um), inside, index.shape)
                                   for v in (z_low_um, z_high_um, density)))
    return intervals


def _on_grid(values: np.ndarray, flat_index: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Values of some pixels (flat indices) on the full grid, 0 elsewhere."""
    grid = np.zeros(shape)
    grid.reshape(-1)[flat_index] = values
    return grid


def pixel_average(cycles_per_px: np.ndarray) -> np.ndarray:
    """Contrast left of a stripe pattern of f cycles per pixel averaged over each pixel of the
    grid: sinc(f) (a pixel-wide box average), faded out between f = 0.3 and 0.45: near f = 0.5,
    the finest pattern the grid can hold, stripes would alias into moire."""
    return np.sinc(cycles_per_px) * np.clip((0.45 - cycles_per_px) / 0.15, 0.0, 1.0)


def _stretch(angle_rad):
    """Length of a step around the oval per step around the round body, at angle a from the
    d axis: the point (rho cos a, rho sin a) lies at (WIDTH_SCALE rho cos a, HEIGHT_SCALE rho sin a)."""
    return np.hypot(WIDTH_SCALE * np.sin(angle_rad), HEIGHT_SCALE * np.cos(angle_rad))


_ARC_ANGLES_RAD = np.linspace(0.0, np.pi / 2, 1025)
_ARC_TABLE = np.concatenate(([0.0], np.cumsum((_stretch(_ARC_ANGLES_RAD[1:]) + _stretch(_ARC_ANGLES_RAD[:-1]))
                                              / 2 * np.diff(_ARC_ANGLES_RAD))))


def arc_um(rho_um, angle_rad):
    """Distance along the oval surface of the shell of (round-body) radius rho, from the d axis
    (the dorsal/ventral midline) to angle a, for |a| <= pi / 2 (an integral of _stretch, tabulated)."""
    return rho_um * np.sign(angle_rad) * np.interp(np.abs(angle_rad), _ARC_ANGLES_RAD, _ARC_TABLE)


def _gut_intervals(layer: WormLayer, index: np.ndarray, d_um: np.ndarray) -> list:
    """The intestine (a tube shifted ventrally) minus its lumen: two Z intervals per pixel."""
    body, inside = layer.body, index >= 0
    i = np.where(inside, index, 0)
    a_um = np.abs(d_um + body.intestine_shift_um[i])  # distance from the intestine's center plane
    half_um = np.sqrt(np.clip(body.intestine_radius_um[i] ** 2 - a_um**2, 0.0, None))
    lumen_um = np.sqrt(np.clip(body.lumen_radius_um[i] ** 2 - a_um**2, 0.0, None))
    density = np.where(inside & (half_um > lumen_um), layer.density_per_um3, 0.0)
    z = lambda h_um: body.z_um(i, h_um)  # noqa: E731
    return [(z(lumen_um), z(half_um), density), (z(-half_um), z(-lumen_um), density)]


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
    """95 cells: per quadrant two rows, staggered by half a cell, edges jittered by 15 %; each
    cell's brightness and stripe period; quadrant edges wavering along the body."""
    start_um, stop_um = MUSCLE_RANGE_UM
    edges, densities, periods = [], [], []
    for count in MUSCLE_CELLS_PER_QUADRANT:
        rows_e, rows_d, rows_p = [], [], []
        for row, n in enumerate((count - count // 2, count // 2)):
            length_um = (stop_um - start_um) / (n + 0.5 * row)
            inner = start_um + length_um * (np.arange(1, n) + 0.5 * row + rng.uniform(-0.15, 0.15, n - 1))
            rows_e.append(np.concatenate(([start_um], inner, [stop_um])))
            rows_d.append(MUSCLE_GFP_PER_UM3 * rng.lognormal(0.0, MUSCLE_GFP_LOG_SIGMA, n))
            rows_p.append(rng.uniform(*STRIATION_PERIOD_UM, n))
        edges.append(tuple(rows_e))
        densities.append(tuple(rows_d))
        periods.append(tuple(rows_p))
    s_um = np.arange(0.0, LENGTH_UM + STEP_UM / 2, STEP_UM)
    bounds = np.stack([np.stack([np.radians(base + wobble * _smooth_noise(rng, s_um, MUSCLE_EDGE_WAVELENGTHS_UM))
                                 for base, wobble in zip(MUSCLE_ANGLES_DEG, MUSCLE_EDGE_WOBBLE_DEG)], axis=-1)
                       for _ in MUSCLE_CELLS_PER_QUADRANT])
    return MuscleCells(tuple(edges), tuple(densities), tuple(periods), bounds,
                       rng.uniform(0.0, 2 * np.pi, (len(MUSCLE_CELLS_PER_QUADRANT), 4)))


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
    angle = np.radians(np.where(row == 0, *MUSCLE_NUCLEUS_ANGLES_DEG))  # middle of the medial / lateral row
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


@dataclass(frozen=True)
class Nuclei:
    """All somatic nuclei as plain arrays: centers, semi-axes (along their own x, y, z), rotation
    about Z, mean histone density, nucleolus size (x smallest semi-axis) and tissue index."""

    centers_um: np.ndarray  # (n, 3)
    axes_um: np.ndarray  # (n, 3)
    angle_rad: np.ndarray  # (n,)
    density_per_um3: np.ndarray  # (n,)
    nucleolus_fraction: np.ndarray  # (n,)
    intestinal: np.ndarray  # (n,) bool

    @property
    def volumes_um3(self) -> np.ndarray:
        return 4.0 / 3.0 * np.pi * np.prod(self.axes_um, axis=1)


def worm_nuclei(rng, body: WormBody, muscle: MuscleCells) -> Nuclei:
    """All 959 somatic nuclei (histone-mCherry): spheres, except the elongated intestinal ones."""
    fixed = _muscle_and_gut_nuclei(rng, body, muscle)
    parts = []
    for tissue, count in NUCLEI_PER_TISSUE.items():
        sdh = fixed[tissue] if tissue in fixed else _tissue_nuclei(rng, body, tissue, count)
        radius = NUCLEUS_RADIUS_UM[tissue] * rng.uniform(0.9, 1.1, count)
        gut = tissue == "intestine"
        axes = radius[:, None] * (INTESTINE_NUCLEUS_AXES if gut else (1.0, 1.0, 1.0))
        xyz = body.xyz(*_fit_inside(body, sdh, axes.max(axis=1)).T)
        xyz[:, 2] = np.maximum(xyz[:, 2], axes[:, 2] + 0.2)  # no nucleus pokes through the cuticle into the glass
        tangent = body.tangent[body.index(sdh[:, 0])]
        parts.append((xyz, axes, np.arctan2(tangent[:, 1], tangent[:, 0]),
                      np.full(count, HISTONE_MCHERRY_PER_UM3 * NUCLEUS_DENSITY_FACTOR.get(tissue, 1.0)),
                      np.full(count, NUCLEOLUS_FRACTION.get(tissue, NUCLEOLUS_DEFAULT_FRACTION)), np.full(count, gut)))
    return Nuclei(*(np.concatenate(column) for column in zip(*parts)))


def _fit_inside(body: WormBody, sdh: np.ndarray, reach_um: np.ndarray) -> np.ndarray:
    """Body coordinates moved inwards where needed, so that a nucleus of this reach stays under
    the surface of the flattened worm: the squash shrinks distances by at most HEIGHT_SCALE,
    so a clearance of reach / HEIGHT_SCALE in the round body is enough (0.5 um may reach into
    the cuticle)."""
    s, d, h = sdh.T
    rho = np.hypot(d, h)
    limit = body.radius_um[body.index(s)] + 0.5 - reach_um / HEIGHT_SCALE
    scale = np.where(rho > limit, np.maximum(limit, 0.0) / np.maximum(rho, 1e-9), 1.0)
    return np.column_stack((s, d * scale, h * scale))


def _rotate_xy(offsets_um: np.ndarray, angle_rad: np.ndarray) -> np.ndarray:
    """Offsets (n, 3) in an object's frame turned by angle_rad about Z into stage axes."""
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
    x_um, y_um = offsets_um[:, 0], offsets_um[:, 1]
    return np.column_stack((cos_a * x_um - sin_a * y_um, sin_a * x_um + cos_a * y_um, offsets_um[:, 2]))


def _unit_vectors(rng, n: int) -> np.ndarray:
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _nucleoli(rng, nuclei: Nuclei) -> tuple[np.ndarray, np.ndarray]:
    """One nucleolus per nucleus, slightly off center: its offset in the nucleus's frame and radius."""
    radius_um = nuclei.nucleolus_fraction * nuclei.axes_um.min(axis=1)
    offset_um = _unit_vectors(rng, len(radius_um)) * rng.uniform(0.0, 0.25, (len(radius_um), 1)) * nuclei.axes_um
    return offset_um, radius_um


def _clumps(rng, nuclei: Nuclei) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chromatin clumps (owner nucleus, offset in its frame, radius): CLUMPS_PER_UM2 x r^2 per
    nucleus, PERIPHERAL_CLUMP_FRACTION of them near the envelope, the rest inside."""
    r_mean_um = np.cbrt(np.prod(nuclei.axes_um, axis=1))
    counts = np.maximum(4, np.rint(CLUMPS_PER_UM2 * r_mean_um**2)).astype(np.intp)
    owner = np.repeat(np.arange(len(counts)), counts)
    radius_um = rng.uniform(*CLUMP_RADIUS_UM, owner.size) * r_mean_um[owner] ** 0.6
    peripheral = rng.uniform(size=owner.size) < PERIPHERAL_CLUMP_FRACTION
    reach = np.where(peripheral, rng.uniform(0.78, 0.92, owner.size), 0.65 * np.cbrt(rng.uniform(size=owner.size)))
    reach = np.minimum(reach, 1.0 - radius_um / nuclei.axes_um[owner].min(axis=1))
    return owner, _unit_vectors(rng, owner.size) * reach[:, None] * nuclei.axes_um[owner], radius_um


def nuclear_chromatin(rng, nuclei: Nuclei) -> tuple[np.ndarray, SphereSet, SphereSet]:
    """Each nucleus's texture, holding exactly its histone (density x volume): an even base
    (CHROMATIN_BASE_FRACTION of the density, returned per nucleus), clumps outside the
    nucleolus carrying the rest, and the nucleolus as a sphere of minus the base density."""
    nucleolus_um, nucleolus_r_um = _nucleoli(rng, nuclei)
    owner, offset_um, radius_um = _clumps(rng, nuclei)
    clear = np.linalg.norm(offset_um - nucleolus_um[owner], axis=1) > radius_um + nucleolus_r_um[owner]
    owner, offset_um, radius_um = owner[clear], offset_um[clear], radius_um[clear]
    n = len(nuclei.density_per_um3)
    clump_um3 = np.bincount(owner, 4.0 / 3.0 * np.pi * radius_um**3, minlength=n)
    nucleolus_um3 = 4.0 / 3.0 * np.pi * nucleolus_r_um**3
    base = np.where(clump_um3 > 0, CHROMATIN_BASE_FRACTION, 1.0) * nuclei.density_per_um3
    base *= np.where(clump_um3 > 0, 1.0, nuclei.volumes_um3 / (nuclei.volumes_um3 - nucleolus_um3))
    rest = nuclei.density_per_um3 * nuclei.volumes_um3 - base * (nuclei.volumes_um3 - nucleolus_um3)
    clump_density = rest / np.where(clump_um3 > 0, clump_um3, 1.0)
    clumps = SphereSet(nuclei.centers_um[owner] + _rotate_xy(offset_um, nuclei.angle_rad[owner]), radius_um,
                       clump_density[owner], "mCherry")
    nucleoli = SphereSet(nuclei.centers_um + _rotate_xy(nucleolus_um, nuclei.angle_rad), nucleolus_r_um, -base,
                         "mCherry")
    return base, clumps, nucleoli


def _outside_nuclei(xyz_um: np.ndarray, radius_um: np.ndarray, gut_nuclei: np.ndarray) -> np.ndarray:
    """Spheres clear of every intestinal nucleus (rows: center, largest semi-axis), one nucleus
    at a time (no n x 34 x 3 temporary)."""
    clear = np.ones(len(radius_um), dtype=bool)
    for x_um, y_um, z_um, reach_um in gut_nuclei:
        clear &= np.linalg.norm(xyz_um - (x_um, y_um, z_um), axis=1) > reach_um + radius_um
    return clear


def gut_granules(rng, body: WormBody, gut_nuclei: np.ndarray, count: int = GRANULE_COUNT) -> SphereSet:
    """Autofluorescent granules filling the intestinal cells: spread by volume, outside the lumen's
    granule-free zone and the intestinal nuclei; radii log-uniform in GRANULE_RADIUS_UM, brightness
    log-normal; GRANULE_CORE_SHARE of the larger ones with a brighter core (extra spheres at the end)."""
    weights = body.intestine_radius_um**2
    n = 2 * count
    s = rng.choice(len(weights), n, p=weights / weights.sum()) * STEP_UM + rng.uniform(-0.25, 0.25, n)
    i = body.index(s)
    radius = np.exp(rng.uniform(*np.log(GRANULE_RADIUS_UM), n))
    clear = radius / HEIGHT_SCALE  # in the round body: the squash shrinks distances by up to HEIGHT_SCALE
    low_um = body.lumen_radius_um[i] + GRANULE_FREE_APICAL_UM + clear
    high_um = body.intestine_radius_um[i] - clear
    rho, psi = _polar(rng, n, low_um, np.maximum(high_um, low_um))
    xyz = body.xyz(s, rho * np.cos(psi) - body.intestine_shift_um[i], rho * np.sin(psi))
    keep = np.flatnonzero((high_um > low_um) & _outside_nuclei(xyz, radius, gut_nuclei))[:count]
    xyz, radius = xyz[keep], radius[keep]
    density = GRANULE_PER_UM3 * rng.lognormal(0.0, GRANULE_LOG_SIGMA, len(keep))
    cored = np.flatnonzero((radius > GRANULE_CORE_MIN_UM) & (rng.uniform(size=len(keep)) < GRANULE_CORE_SHARE))
    core_xyz = xyz[cored] + _unit_vectors(rng, len(cored)) * rng.uniform(0.0, 0.25, (len(cored), 1)) * radius[cored, None]
    return SphereSet(np.concatenate((xyz, core_xyz)), np.concatenate((radius, GRANULE_CORE_RADIUS * radius[cored])),
                     np.concatenate((density, GRANULE_CORE_BOOST * density[cored])), AUTOFLUORESCENCE)


def _nuclear_objects(rng, nuclei: Nuclei) -> tuple[tuple[SphereSet, ...], tuple[Ellipsoid, ...]]:
    """Nuclear bases (round ones as one SphereSet, intestinal ones as Ellipsoids), chromatin clumps
    and nucleoli."""
    base, clumps, nucleoli = nuclear_chromatin(rng, nuclei)
    round_ = ~nuclei.intestinal
    spheres = SphereSet(nuclei.centers_um[round_], nuclei.axes_um[round_, 0], base[round_], "mCherry")
    ellipsoids = tuple(
        Ellipsoid(tuple(map(float, c)), tuple(map(float, a)), float(rho), float(np.degrees(angle)), label="mCherry")
        for c, a, rho, angle in zip(nuclei.centers_um[~round_], nuclei.axes_um[~round_], base[~round_],
                                    nuclei.angle_rad[~round_])
    )
    return (spheres, clumps, nucleoli), ellipsoids


def c_elegans(seed: int = 1) -> Specimen:
    """A live adult hermaphrodite: muscle GFP, nuclear mCherry and gut autofluorescence."""
    rng = np.random.default_rng(seed)
    body = worm_body(rng)
    muscle = _muscle_cells(rng)
    nuclei = worm_nuclei(rng, body, muscle)
    nuclear_spheres, nuclear_ellipsoids = _nuclear_objects(rng, nuclei)
    gut = nuclei.intestinal
    gut_nuclei = np.column_stack((nuclei.centers_um[gut], nuclei.axes_um[gut].max(axis=1)))
    layers = (WormLayer(body, "muscle", "EGFP", MUSCLE_GFP_PER_UM3, muscle),
              WormLayer(body, "gut", AUTOFLUORESCENCE, GUT_DIFFUSE_PER_UM3))
    return Specimen(NAME, ellipsoids=nuclear_ellipsoids, spheres=(*nuclear_spheres, gut_granules(rng, body, gut_nuclei)),
                    layers=layers, medium=WATER, scattering_length_um=SCATTERING_LENGTH_520NM_UM["C. elegans"])
