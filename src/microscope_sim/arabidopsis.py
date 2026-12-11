"""A living *Arabidopsis thaliana* cotyledon (seed leaf) mounted in water: a thick plant tissue.

Mounting
--------
A cotyledon cut from a 7-day-old seedling, laid in water under a coverslip with
its upper (adaxial) side on the glass. It is ~108 um thick and far wider than
any field, so tissue fills the image at every magnification. The 63x oil
objective (working distance 0.14 mm) can focus through all of it, but real
leaves scatter light at their air spaces (not simulated), so deep layers look
sharper here than they would on a real microscope.

Layers (from the coverslip up; approximate values for a young cotyledon)
-----------------------------------------------------------------------
- Adaxial epidermis (0-12 um): jigsaw-shaped pavement cells (~55 um across)
  and stomata, each a pair of kidney-shaped guard cells around a pore.
- Palisade mesophyll (13-50 um): one layer of upright cylindrical cells.
- Spongy mesophyll (52-96 um): two layers of rounded cells with air spaces.
- Abaxial epidermis (97-108 um): pavement cells and stomata again.

Labels
------
- 35S::GFP-LTI6b: GFP in every plasma membrane. Seen from above, the membranes
  of neighbouring epidermal cells draw the jigsaw outline; the flat membranes
  above and below each cell add an even glow.
- UBQ10::H2B-mCherry: every nucleus (large ones in pavement cells, small ones in
  guard cells and mesophyll).
- Chlorophyll (presets.CHLOROPHYLL): lens-shaped chloroplasts, 4-6 um across,
  lining the walls of the mesophyll cells (the vacuole fills the cell's middle),
  and a few small ones in the guard cells. Pavement cells are drawn without
  chloroplasts (Arabidopsis pavement cells hold only a few tiny ones).
- Blue autofluorescence of the upper epidermis (presets.WALL_AUTOFLUORESCENCE):
  sinapate esters and wall-bound phenolics, brightest in the outer wall and
  cuticle, the anticlinal walls and the guard cell walls.

Drawing: epidermis and mesophyll are layers of exact Z intervals per pixel, from
maps of which cell each pixel belongs to (kept in tiles fixed to the leaf, see MapTiles);
nuclei are spheres and chloroplasts oblate spheroids (specimens.LensSet). The
jigsaw shape comes from a Voronoi pattern of cell centers in a gently warped
plane; each wall then gets its own sine-wave lobes (wavelength and phase set by
the pair of cells it separates, fading out near the three-cell junctions).

Simplifications: no scattering or refraction at air spaces; no veins,
trichomes, hydathodes or pavement-cell chloroplasts; mesophyll cells are ideal
cylinders and spheres; the abaxial epidermis has no autofluorescence; the
chlorophyll excitation spectrum is one broad band (real: two).
"""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.spatial import cKDTree

from .presets import CHLOROPHYLL, WALL_AUTOFLUORESCENCE, WATER
from .specimens import LensSet, SphereSet, Specimen

NAME = "Arabidopsis cotyledon, live"
WALL_LABEL = WALL_AUTOFLUORESCENCE.name
CHLOROPHYLL_LABEL = CHLOROPHYLL.name

LEAF_HALF_UM = 440.0  # tissue fills +/- this in X and Y (the stage reaches 200 um; a 10x grid ~210 um more)
ADAXIAL_Z_UM = (0.0, 12.0)
PALISADE_Z_UM = (13.0, 50.0)
SPONGY_CENTERS_Z_UM = (63.0, 85.0)
ABAXIAL_Z_UM = (97.0, 108.0)
# Cell patterns: hexagonal lattices (spacing, random shift of each cell) thinned and resized at random.
PAVEMENT_SPACING_UM = (55.0, 19.0)
STOMA_SPACING_UM = (90.0, 25.0)
STOMA_FRACTION = 0.8
PALISADE_SPACING_UM = (19.0, 1.5)
PALISADE_RADIUS_UM = (8.5, 0.6)  # mean, sd
SPONGY_SPACING_UM = (25.0, 3.5)
SPONGY_RADIUS_UM = (10.0, 1.2)
SPONGY_FRACTION = 0.85  # missing cells leave the larger air spaces
# Gentle warp of the plane (sinusoids: wavelength, amplitude; slopes ~0.3, no folds) bends the walls ...
WARP_WAVES_UM = ((40.0, 2.0), (25.0, 1.2))
# ... and each wall gets its own lobes: a sine along it (wavelength, amplitude), fading out
# within LOBE_TAPER_UM of a junction of three cells. Neighbouring lobes interlock (jigsaw).
LOBE_WAVELENGTH_UM = (18.0, 26.0)
LOBE_AMPLITUDE_UM = 5.0
LOBE_TAPER_UM = 12.0
# Stomata: guard cell pair (half-length, half-width) and the pore's.
STOMA_SEMI_AXES_UM = (10.0, 7.5)
PORE_SEMI_AXES_UM = (5.0, 0.9)
MAP_STEP_UM = 0.15  # cell maps are computed at least this finely (finer only at low magnification)
MAP_TILE = 128  # cell maps are kept in square tiles of this many map pixels, fixed to the leaf
MAP_CACHE_MB = 24.0  # tiles kept per cell layer (~1.5 views at 10x): a stage move reuses what it still sees
# Membranes and walls.
MEMBRANE_HALF_UM = 0.35  # two plasma membranes and the wall between them, seen as one band
SHEET_UM = 0.6  # the flat membranes above and below a cell (one membrane each, but blurred to one band)
MEMBRANE_GFP_PER_UM3 = 1200.0
OUTER_WALL_UM = 1.0  # outer periclinal wall and cuticle against the coverslip
WALL_HALF_UM = 0.25
WALL_PER_UM3 = 4000.0
GUARD_WALL_FACTOR = 2.0  # thick, strongly autofluorescent guard cell walls
# Nuclei (H2B-mCherry) and chloroplasts.
HISTONE_MCHERRY_PER_UM3 = 3000.0
NUCLEUS_RADIUS_UM = {"pavement": 3.5, "guard": 1.6, "palisade": 2.4, "spongy": 2.4}
CHLOROPLASTS_PER_CELL = {"palisade": 36, "spongy": 24, "guard": 6}
CHLOROPLAST_RADIUS_UM = (2.0, 2.9)  # equatorial radius: 4-6 um across
GUARD_CHLOROPLAST_RADIUS_UM = 1.2
CHLOROPLAST_THICKNESS = 0.45  # half-thickness / radius: lens-shaped
CHLOROPHYLL_PER_UM3 = 40_000.0


def _hex_lattice(rng, spacing_um: float, jitter_um: float, keep: float = 1.0) -> np.ndarray:
    """(n, 2) cell centers on a jittered hexagonal lattice covering the leaf (plus a margin)."""
    reach_um = LEAF_HALF_UM + 2 * spacing_um
    rows = np.arange(-reach_um, reach_um, spacing_um * np.sqrt(3) / 2)
    points = [np.column_stack((np.arange(-reach_um, reach_um, spacing_um) + (i % 2) * spacing_um / 2,
                               np.full(int(np.ceil(2 * reach_um / spacing_um)), y)))
              for i, y in enumerate(rows)]
    points = np.concatenate(points) + rng.uniform(-jitter_um, jitter_um, (sum(len(p) for p in points), 2))
    return points[rng.uniform(size=len(points)) < keep]


def _coarse_axes(x_um: np.ndarray, y_um: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    """Map step (in pixels) and the coordinates the map is computed at."""
    step = max(1, int(MAP_STEP_UM / max(float(x_um[1] - x_um[0]), 1e-9))) if len(x_um) > 1 else 1
    return step, x_um[::step], y_um[::step]


def _upsample(values: np.ndarray, step: int, shape: tuple[int, int]) -> np.ndarray:
    return np.repeat(np.repeat(values, step, axis=0), step, axis=1)[:shape[0], :shape[1]] if step > 1 else values


@dataclass(eq=False)
class MapTiles:
    """Per-pixel cell maps, computed in MAP_TILE x MAP_TILE tiles on the lattice of the grid's
    pixel centers (pixels sit at k x pixel size, and the stage moves in whole pixels), and
    kept (least recently used dropped beyond MAP_CACHE_MB). A stage move computes only the
    tiles that come into view. `compute(xs, ys)` returns 2D maps (rows y, columns x)."""

    compute: Callable
    _tiles: OrderedDict = field(default_factory=OrderedDict)
    _nbytes: int = 0

    def maps(self, x_um: np.ndarray, y_um: np.ndarray) -> tuple[np.ndarray, ...]:
        step, xs, ys = _coarse_axes(x_um, y_um)
        shape = (len(y_um), len(x_um))
        if len(xs) < 2:
            return tuple(_upsample(m, step, shape) for m in self.compute(xs, ys))
        h_um = float(xs[1] - xs[0])  # square pixels: the same spacing in y
        ix, iy = round(xs[0] / h_um), round(ys[0] / h_um)
        lattice = (round(h_um, 9), round(xs[0] - ix * h_um, 6), round(ys[0] - iy * h_um, 6))
        out = None
        for ty in range(iy // MAP_TILE, (iy + len(ys) - 1) // MAP_TILE + 1):
            r0, r1 = max(ty * MAP_TILE, iy), min((ty + 1) * MAP_TILE, iy + len(ys))
            for tx in range(ix // MAP_TILE, (ix + len(xs) - 1) // MAP_TILE + 1):
                c0, c1 = max(tx * MAP_TILE, ix), min((tx + 1) * MAP_TILE, ix + len(xs))
                tile = self._tile(lattice, tx, ty)
                out = out or [np.empty((len(ys), len(xs)), m.dtype) for m in tile]
                for o, m in zip(out, tile):
                    o[r0 - iy:r1 - iy, c0 - ix:c1 - ix] = m[r0 - ty * MAP_TILE:r1 - ty * MAP_TILE,
                                                            c0 - tx * MAP_TILE:c1 - tx * MAP_TILE]
        return tuple(_upsample(o, step, shape) for o in out)

    def _tile(self, lattice: tuple, tx: int, ty: int) -> tuple[np.ndarray, ...]:
        key = (lattice, tx, ty)
        if key in self._tiles:
            self._tiles.move_to_end(key)
            return self._tiles[key]
        h_um, x0_um, y0_um = lattice
        k = np.arange(MAP_TILE)
        tile = self.compute(x0_um + h_um * (tx * MAP_TILE + k), y0_um + h_um * (ty * MAP_TILE + k))
        self._tiles[key] = tile
        self._nbytes += sum(m.nbytes for m in tile)
        while self._nbytes > MAP_CACHE_MB * 1e6 and len(self._tiles) > 1:
            self._nbytes -= sum(m.nbytes for m in self._tiles.popitem(last=False)[1])
        return tile


@dataclass(frozen=True, eq=False)
class Epidermis:
    """One epidermis: jigsaw pavement cells (a warped Voronoi pattern) and stomata."""

    seeds_um: np.ndarray  # (n, 2) cell centers in warped coordinates
    waves: np.ndarray  # (m, 5): wave vector (2), phase, amplitude in X, amplitude in Y
    stomata_um: np.ndarray  # (s, 3): x, y, angle (rad) of each stoma
    z_um: tuple[float, float]

    @cached_property
    def _tree(self) -> cKDTree:
        return cKDTree(self.seeds_um)

    @cached_property
    def _tiles(self) -> MapTiles:
        return MapTiles(self._compute_maps)

    def warp(self, x_um, y_um) -> tuple[np.ndarray, np.ndarray]:
        """The plane seen through smooth random waves: straight Voronoi walls become wavy."""
        wx, wy = np.asarray(x_um, dtype=float).copy(), np.asarray(y_um, dtype=float).copy()
        for kx, ky, phase, ax, ay in self.waves:
            arg = np.sin(kx * x_um + ky * y_um + phase)
            wx += ax * arg
            wy += ay * arg
        return wx, wy

    def maps(self, x_um: np.ndarray, y_um: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per pixel (rows y, columns x): distance to the nearest wall (um) and what is there
        (0 pavement cell, 1 guard cell, 2 stomatal pore). Kept in tiles (MapTiles)."""
        return self._tiles.maps(x_um, y_um)

    def _compute_maps(self, xs, ys) -> tuple[np.ndarray, np.ndarray]:
        gx, gy = np.meshgrid(xs, ys)
        wx, wy = self.warp(gx, gy)
        points = np.column_stack((wx.ravel(), wy.ravel()))
        dist, index = self._tree.query(points, k=3)
        wall = _lobed_wall_distance(self.seeds_um, points, dist, index).reshape(gx.shape)
        code = np.zeros(gx.shape, dtype=np.int8)
        reach_um = STOMA_SEMI_AXES_UM[0] + 2.0
        sx, sy = self.stomata_um[:, 0], self.stomata_um[:, 1]
        near = (sx > xs[0] - reach_um) & (sx < xs[-1] + reach_um) & (sy > ys[0] - reach_um) & (sy < ys[-1] + reach_um)
        for x_um, y_um, angle in self.stomata_um[near]:
            _add_stoma(wall, code, gx, gy, x_um, y_um, angle, xs, ys)
        return wall, code


def _lobed_wall_distance(seeds_um, points, dist, index) -> np.ndarray:
    """Distance of each point to the wall between its two nearest cells. The wall is their
    bisector moved sideways by a sine along it, L(t) = A sin(2 pi t / wavelength + phase),
    with wavelength and phase fixed for each pair of cells; A fades to 0 near the third
    cell. Distances to the sine are divided by sqrt(1 + L'^2) (the wall's slope)."""
    low, high = np.minimum(index[:, 0], index[:, 1]), np.maximum(index[:, 0], index[:, 1])
    s_low, s_high = seeds_um[low], seeds_um[high]
    gap_um = np.linalg.norm(s_high - s_low, axis=1)
    toward = (s_high - s_low) / gap_um[:, None]  # unit vector across the wall
    middle = (s_low + s_high) / 2
    u_um = np.einsum("ij,ij->i", points - middle, toward)  # signed distance from the bisector
    t_um = (points - middle)[:, 0] * -toward[:, 1] + (points - middle)[:, 1] * toward[:, 0]  # along it
    pair = np.sin(low * 12.9898 + high * 78.233) * 43758.5453
    pair -= np.floor(pair)  # a fixed pseudo-random number per pair of cells
    wavelength_um = LOBE_WAVELENGTH_UM[0] + (LOBE_WAVELENGTH_UM[1] - LOBE_WAVELENGTH_UM[0]) * pair
    taper = np.clip((dist[:, 2] - dist[:, 1]) / LOBE_TAPER_UM, 0.0, 1.0)
    phase = 2 * np.pi * (t_um / wavelength_um + pair * 7.0)
    lobe_um = LOBE_AMPLITUDE_UM * taper * np.sin(phase)
    slope = LOBE_AMPLITUDE_UM * taper * 2 * np.pi / wavelength_um * np.cos(phase)
    return (np.abs(u_um - lobe_um) / np.sqrt(1.0 + slope**2)).astype(np.float32)


def _add_stoma(wall, code, gx, gy, sx, sy, angle, xs, ys) -> None:
    """Paint one stoma into the maps: guard cells (code 1) over the pavement walls, the pore
    (code 2), and walls along the pair's outline, the pore's rim and between the two cells."""
    a_um, b_um = STOMA_SEMI_AXES_UM
    pa_um, pb_um = PORE_SEMI_AXES_UM
    reach_um = a_um + 2.0
    c0, c1 = np.searchsorted(xs, (sx - reach_um, sx + reach_um))
    r0, r1 = np.searchsorted(ys, (sy - reach_um, sy + reach_um))
    if c1 <= c0 or r1 <= r0:
        return
    box = (slice(r0, r1), slice(c0, c1))
    dx, dy = gx[box] - sx, gy[box] - sy
    u, v = np.cos(angle) * dx + np.sin(angle) * dy, -np.sin(angle) * dx + np.cos(angle) * dy
    outline = np.hypot(u / a_um, v / b_um)
    pore = np.hypot(u / pa_um, v / pb_um)
    edge_um = np.abs(outline - 1.0) * b_um  # approximate distance to the outline
    rim_um = np.abs(pore - 1.0) * pb_um
    middle_um = np.where(np.abs(u) > pa_um, np.abs(v), np.inf)  # the wall between the guard cells
    inside = outline < 1.0
    wall[box] = np.where(inside, np.minimum(np.minimum(edge_um, rim_um), middle_um), np.minimum(wall[box], edge_um))
    code[box] = np.where(pore < 1.0, 2, np.where(inside, 1, code[box]))


@dataclass(frozen=True, eq=False)
class MesophyllCells:
    """One layer of mesophyll cells that do not overlap in XY: upright cylinders (palisade,
    z_um = bottom and top) or spheres (spongy, z_um = center, center)."""

    centers_um: np.ndarray  # (n, 2)
    radii_um: np.ndarray
    z_um: np.ndarray  # (n, 2)
    cylinder: bool

    @cached_property
    def _tree(self) -> cKDTree:
        return cKDTree(self.centers_um)

    @cached_property
    def _tiles(self) -> MapTiles:
        return MapTiles(self._compute_maps)

    def maps(self, x_um: np.ndarray, y_um: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per pixel: the distance from the nearest cell's axis (um) and that cell. Kept in tiles."""
        return self._tiles.maps(x_um, y_um)

    def _compute_maps(self, xs, ys) -> tuple[np.ndarray, np.ndarray]:
        gx, gy = np.meshgrid(xs, ys)
        reach_um = float(self.radii_um.max())
        dist, index = self._tree.query(np.column_stack((gx.ravel(), gy.ravel())), distance_upper_bound=reach_um)
        far = index >= len(self.radii_um)
        return (np.where(far, np.inf, dist).astype(np.float32).reshape(gx.shape),
                np.where(far, 0, index).astype(np.int16).reshape(gx.shape))  # < 32768 cells per layer


@dataclass(frozen=True, eq=False)
class LeafLayer:
    """A stained tissue of the leaf (specimens.TissueLayer): membranes ('membrane') or wall
    autofluorescence ('wall') of an epidermis, or the membranes of a mesophyll layer."""

    cells: Epidermis | MesophyllCells
    kind: str
    label: str
    density_per_um3: float
    offset_um: tuple[float, float] = (0.0, 0.0)

    @property
    def z_extent_um(self) -> tuple[float, float]:
        if isinstance(self.cells, Epidermis):
            return self.cells.z_um
        z_um, r_um = self.cells.z_um, self.cells.radii_um
        if self.cells.cylinder:
            return float(z_um[:, 0].min()), float(z_um[:, 1].max())
        return float((z_um[:, 0] - r_um).min()), float((z_um[:, 1] + r_um).max())

    def translated(self, dx_um: float, dy_um: float, keep_within_um: float | None = None) -> "LeafLayer":
        return LeafLayer(self.cells, self.kind, self.label, self.density_per_um3,
                         (self.offset_um[0] + dx_um, self.offset_um[1] + dy_um))

    def columns(self, x_um: np.ndarray, y_um: np.ndarray) -> tuple[slice, slice, list]:
        x_um, y_um = x_um - self.offset_um[0], y_um - self.offset_um[1]
        cols = slice(*np.searchsorted(x_um, (-LEAF_HALF_UM, LEAF_HALF_UM)))
        rows = slice(*np.searchsorted(y_um, (-LEAF_HALF_UM, LEAF_HALF_UM)))
        if cols.stop <= cols.start or rows.stop <= rows.start:
            return rows, cols, []
        x_um, y_um = x_um[cols], y_um[rows]
        if isinstance(self.cells, MesophyllCells):
            return rows, cols, _mesophyll_intervals(self, *self.cells.maps(x_um, y_um))
        wall_um, code = self.cells.maps(x_um, y_um)
        intervals = _membrane_intervals if self.kind == "membrane" else _wall_intervals
        return rows, cols, intervals(self, wall_um, code)


def _membrane_intervals(layer: LeafLayer, wall_um: np.ndarray, code: np.ndarray) -> list:
    """Epidermal membranes: upright bands along every wall (full cell height) and the flat
    membranes at the top and bottom of every cell (none over the pore)."""
    z_low, z_high = layer.cells.z_um
    rho = layer.density_per_um3
    upright = np.where(wall_um < MEMBRANE_HALF_UM, rho, 0.0)
    flat = np.where((code != 2) & (wall_um >= MEMBRANE_HALF_UM), rho, 0.0)
    low, high = np.full(wall_um.shape, z_low), np.full(wall_um.shape, z_high)
    return [(low, high, upright), (low, low + SHEET_UM, flat), (high - SHEET_UM, high, flat)]


def _wall_intervals(layer: LeafLayer, wall_um: np.ndarray, code: np.ndarray) -> list:
    """Blue epidermal autofluorescence: the outer wall and cuticle (on the glass) and the
    upright walls, twice as bright around and between the guard cells."""
    z_low, z_high = layer.cells.z_um
    rho = layer.density_per_um3 * np.where(code > 0, GUARD_WALL_FACTOR, 1.0)
    low, high = np.full(wall_um.shape, z_low), np.full(wall_um.shape, z_high)
    return [(low, low + OUTER_WALL_UM, np.where(code != 2, rho, 0.0)),
            (low + OUTER_WALL_UM, high, np.where(wall_um < WALL_HALF_UM, rho, 0.0))]


def _mesophyll_intervals(layer: LeafLayer, dist_um: np.ndarray, index: np.ndarray) -> list:
    """Membranes of a mesophyll layer: for cylinders the side wall (full height) and both
    ends; for spheres the shell, as two caps per pixel."""
    cells, rho = layer.cells, layer.density_per_um3
    r_um, z_um = cells.radii_um[index], cells.z_um[index]
    inner_um = r_um - 2.0 * MEMBRANE_HALF_UM
    if cells.cylinder:
        low, high = z_um[..., 0], z_um[..., 1]
        side = np.where((dist_um < r_um) & (dist_um >= inner_um), rho, 0.0)
        ends = np.where(dist_um < inner_um, rho, 0.0)
        return [(low, high, side), (low, low + SHEET_UM, ends), (high - SHEET_UM, high, ends)]
    outer_half = np.sqrt(np.clip(r_um**2 - dist_um**2, 0.0, None))
    inner_half = np.sqrt(np.clip(inner_um**2 - dist_um**2, 0.0, None))
    density = np.where(outer_half > 0, rho, 0.0)
    zc = z_um[..., 0]
    return [(zc + inner_half, zc + outer_half, density), (zc - outer_half, zc - inner_half, density)]


# --- Building the leaf ------------------------------------------------------

def epidermis(rng: np.random.Generator, z_um: tuple[float, float]) -> Epidermis:
    """Pavement cell centers, a gentle random warp (random directions) and stomata."""
    seeds = _hex_lattice(rng, *PAVEMENT_SPACING_UM)
    waves = []
    for wavelength_um, amplitude_um in WARP_WAVES_UM:
        for _ in range(2):  # two directions per scale
            angle = rng.uniform(0, 2 * np.pi)
            k = 2 * np.pi / wavelength_um * np.array([np.cos(angle), np.sin(angle)])
            ax, ay = amplitude_um * rng.normal(size=2) / np.sqrt(2)
            waves.append((k[0], k[1], rng.uniform(0, 2 * np.pi), ax, ay))
    stomata = _hex_lattice(rng, *STOMA_SPACING_UM, keep=STOMA_FRACTION)
    _, nearest = cKDTree(seeds).query(stomata, k=3)
    stomata = seeds[nearest].mean(axis=1)  # where three pavement cells meet (no warp: close enough)
    stomata = stomata[np.all(np.abs(stomata) < LEAF_HALF_UM, axis=1)]
    angles = rng.uniform(0, np.pi, len(stomata))
    return Epidermis(seeds, np.array(waves), np.column_stack((stomata, angles)), z_um)


def mesophyll(rng) -> tuple[MesophyllCells, ...]:
    """The palisade layer (upright cylinders) and two spongy layers (spheres with air spaces)."""
    centers = _hex_lattice(rng, *PALISADE_SPACING_UM)
    radii = np.clip(rng.normal(*PALISADE_RADIUS_UM, len(centers)), 6.0, PALISADE_SPACING_UM[0] / 2 - 1.0)
    z_um = np.column_stack((PALISADE_Z_UM[0] + rng.uniform(0, 1.5, len(centers)),
                            PALISADE_Z_UM[1] - rng.uniform(0, 3.0, len(centers))))
    layers = [MesophyllCells(centers, radii, z_um, cylinder=True)]
    for z_center_um in SPONGY_CENTERS_Z_UM:
        centers = _hex_lattice(rng, *SPONGY_SPACING_UM, keep=SPONGY_FRACTION)
        max_um = (SPONGY_SPACING_UM[0] - 2 * SPONGY_SPACING_UM[1]) / 2 - 0.5  # neighbours never overlap
        radii = np.clip(rng.normal(*SPONGY_RADIUS_UM, len(centers)), 6.0, max_um)
        zc = z_center_um + rng.uniform(-2.0, 2.0, len(centers))
        layers.append(MesophyllCells(centers, radii, np.column_stack((zc, zc)), cylinder=False))
    return tuple(layers)


def _unit(rng, n: int) -> np.ndarray:
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _mesophyll_contents(rng, cells: MesophyllCells) -> tuple[np.ndarray, ...]:
    """Chloroplasts lining the cell wall (flat side against it) and one nucleus per cell, also
    at the wall (the vacuole fills the middle): (chloroplast centers, normals, radii; nuclei)."""
    kind = "palisade" if cells.cylinder else "spongy"
    n, count = len(cells.radii_um), CHLOROPLASTS_PER_CELL[kind]
    cell = np.repeat(np.arange(n), count)
    radius = rng.uniform(*CHLOROPLAST_RADIUS_UM, len(cell))
    depth = cells.radii_um[cell] - 2 * MEMBRANE_HALF_UM - CHLOROPLAST_THICKNESS * radius - 0.2  # from the axis
    nucleus_depth = (cells.radii_um - NUCLEUS_RADIUS_UM[kind] - 1.0)[:, None]
    if cells.cylinder:  # on the side wall, at any height
        phi = rng.uniform(0, 2 * np.pi, len(cell))
        normals = np.column_stack((np.cos(phi), np.sin(phi), np.zeros_like(phi)))
        z = rng.uniform(cells.z_um[cell, 0] + radius + 0.5, cells.z_um[cell, 1] - radius - 0.5)
        centers = np.column_stack((cells.centers_um[cell] + normals[:, :2] * depth[:, None], z))
        phi = rng.uniform(0, 2 * np.pi, n)
        nuclei = np.column_stack((cells.centers_um + nucleus_depth * np.column_stack((np.cos(phi), np.sin(phi))),
                                  cells.z_um.mean(axis=1)))
    else:  # anywhere on the sphere
        normals = _unit(rng, len(cell))
        middle = np.column_stack((cells.centers_um, cells.z_um[:, 0]))
        centers = middle[cell] + normals * depth[:, None]
        nuclei = middle + _unit(rng, n) * nucleus_depth
    return centers, normals, radius, nuclei, np.full(n, NUCLEUS_RADIUS_UM[kind])


def _epidermis_contents(rng, cells: Epidermis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nuclei of pavement cells (not under stomata) and guard cells, and guard cell chloroplasts:
    (nuclei centers, nuclei radii, chloroplast centers)."""
    z_mid = sum(cells.z_um) / 2
    seeds = cells.seeds_um - np.column_stack(cells.warp(*cells.seeds_um.T)) + cells.seeds_um  # ~unwarped
    seeds = seeds[np.all(np.abs(seeds) < LEAF_HALF_UM, axis=1)]
    near = cKDTree(cells.stomata_um[:, :2]).query(seeds)[0] < STOMA_SEMI_AXES_UM[0] + 4.0
    pavement = seeds[~near]
    sx, sy, angle = cells.stomata_um.T
    b_um, pb_um = STOMA_SEMI_AXES_UM[1], PORE_SEMI_AXES_UM[1]
    guard_v = (b_um + pb_um) / 2
    guard = np.concatenate([np.column_stack((sx - side * guard_v * np.sin(angle), sy + side * guard_v * np.cos(angle)))
                            for side in (1, -1)])
    nuclei = np.column_stack((np.concatenate((pavement, guard)), np.full(len(pavement) + len(guard), z_mid)))
    radii = np.concatenate((np.full(len(pavement), NUCLEUS_RADIUS_UM["pavement"]),
                            np.full(len(guard), NUCLEUS_RADIUS_UM["guard"])))
    count = CHLOROPLASTS_PER_CELL["guard"]
    along = rng.uniform(-0.7, 0.7, (len(guard), count)) * STOMA_SEMI_AXES_UM[0]
    owner_angle = np.tile(angle, 2)
    plastids = np.stack((guard[:, 0, None] + along * np.cos(owner_angle)[:, None],
                         guard[:, 1, None] + along * np.sin(owner_angle)[:, None]), axis=-1).reshape(-1, 2)
    z = z_mid + rng.uniform(-2.0, 2.0, len(plastids))
    return nuclei, radii, np.column_stack((plastids, z))


def leaf_contents(rng, epidermes, mesophyll_layers) -> tuple[SphereSet, LensSet]:
    """All nuclei (H2B-mCherry) and all chloroplasts, within the leaf."""
    plastids, normals, radii, nuclei, nucleus_r = [], [], [], [], []
    for cells in mesophyll_layers:
        for out, values in zip((plastids, normals, radii, nuclei, nucleus_r), _mesophyll_contents(rng, cells)):
            out.append(values)
    for cells in epidermes:
        centers, nuc_r, guard_plastids = _epidermis_contents(rng, cells)
        nuclei.append(centers)
        nucleus_r.append(nuc_r)
        plastids.append(guard_plastids)
        normals.append(_unit(rng, len(guard_plastids)))
        radii.append(np.full(len(guard_plastids), GUARD_CHLOROPLAST_RADIUS_UM))
    plastids, nuclei = np.concatenate(plastids), np.concatenate(nuclei)
    inside = np.all(np.abs(plastids[:, :2]) < LEAF_HALF_UM, axis=1)
    radii = np.concatenate(radii)[inside].astype(np.float32)
    lenses = LensSet(plastids[inside].astype(np.float32), radii, np.full(len(radii), CHLOROPHYLL_PER_UM3, np.float32),
                     CHLOROPHYLL_LABEL, np.concatenate(normals)[inside].astype(np.float32), CHLOROPLAST_THICKNESS)
    keep = np.all(np.abs(nuclei[:, :2]) < LEAF_HALF_UM, axis=1)
    spheres = SphereSet(nuclei[keep], np.concatenate(nucleus_r)[keep], np.full(int(keep.sum()), HISTONE_MCHERRY_PER_UM3),
                        "mCherry")
    return spheres, lenses


def arabidopsis_cotyledon(seed: int = 1) -> Specimen:
    """A living cotyledon: GFP membranes, H2B-mCherry nuclei, chlorophyll and blue wall autofluorescence."""
    rng = np.random.default_rng(seed)
    adaxial, abaxial = epidermis(rng, ADAXIAL_Z_UM), epidermis(rng, ABAXIAL_Z_UM)
    inner = mesophyll(rng)
    nuclei, chloroplasts = leaf_contents(rng, (adaxial, abaxial), inner)
    layers = (LeafLayer(adaxial, "membrane", "EGFP", MEMBRANE_GFP_PER_UM3),
              LeafLayer(abaxial, "membrane", "EGFP", MEMBRANE_GFP_PER_UM3),
              LeafLayer(adaxial, "wall", WALL_LABEL, WALL_PER_UM3),
              *(LeafLayer(cells, "membrane", "EGFP", MEMBRANE_GFP_PER_UM3) for cells in inner))
    return Specimen(NAME, spheres=(nuclei, chloroplasts), layers=layers, medium=WATER)
