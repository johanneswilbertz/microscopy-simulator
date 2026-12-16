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
  and stomata: two kidney-shaped guard cells (~20 x 6 um each) bent around a
  lens-shaped pore and joined at both poles by a septum; size, aperture and the
  two cells' widths vary from stoma to stoma.
- Palisade mesophyll (13-50 um): one layer of upright cylindrical cells.
- Spongy mesophyll (52-96 um): two layers of rounded cells with air spaces.
- Abaxial epidermis (97-108 um): pavement cells and stomata again.

Labels
------
- 35S::GFP-LTI6b: GFP in every plasma membrane. Seen from above, the membranes
  of neighbouring epidermal cells draw the jigsaw outline (two membranes and
  the wall between them: one bright band); the flat membranes above and below
  each cell add a glow. The central vacuole fills each cell, so inside the
  outline there is no label at all. Brightness varies a little from wall to wall
  (and along each wall) and from cell to cell (MEMBRANE_TONE).
- UBQ10::H2B-mCherry: every nucleus. Each holds a pale base of chromatin, bright
  chromocenters (heterochromatin, mostly at the nuclear periphery), fainter
  euchromatin speckles and a dark nucleolus; the histone per nucleus is fixed
  (the nucleolus is a sphere of negative density that cancels the base there).
  Pavement cell nuclei are large (endoreduplicated) and flattened, pressed
  against the cell's inner wall beside the vacuole; guard cell and mesophyll
  nuclei are smaller and round, the mesophyll ones at the cell wall.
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
plane; each wall then gets its own lobes, a sine wave plus its second harmonic
(rounded lobes, narrower necks), with wavelength, phase, depth and brightness
set by the pair of cells it separates, fading out near the three-cell junctions.
Guard cells are kidney shapes: in a stoma's frame (u along the pore, w out from
it) a cell is ((w - w_c(u)) / h)^2 + (u / a)^4 < 1 around a centerline w_c(u)
that bends from the pore's edge at the middle in towards the axis at the poles,
where the two cells' blunt ends overlap the axis: a septum joins them there.

Simplifications: no scattering or refraction at air spaces; no veins,
trichomes, hydathodes or pavement-cell chloroplasts; mesophyll cells are ideal
cylinders and spheres; guard cells have no wall thickenings of their own (only
brighter wall autofluorescence) and no subsidiary-cell pattern beyond sitting
where three pavement cells meet; chromatin texture is spheres of a few sizes; the abaxial epidermis has no autofluorescence; the
chlorophyll excitation spectrum is one broad band (real: two).
"""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.spatial import cKDTree

from .presets import CHLOROPHYLL, SCATTERING_LENGTH_520NM_UM, WALL_AUTOFLUORESCENCE, WATER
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
LOBE_AMPLITUDE_UM = 6.0
LOBE_DEPTH_SPREAD = (0.7, 1.25)  # each wall's lobes are this much deeper or shallower
LOBE_HARMONIC = 0.3  # second harmonic: rounded lobes with narrower necks
LOBE_TAPER_UM = 12.0
# Stomata: two kidney-shaped guard cells (see the module notes).
GUARD_HALF_LENGTH_UM = 10.5  # a: half the pair's length
GUARD_HALF_WIDTH_UM = 3.2  # h: half a guard cell's width at its middle
GUARD_TIP_UM = 1.4  # w_c at the poles: the cells' blunt ends meet in a septum, a small notch outside
PORE_HALF_WIDTH_UM = (0.6, 1.6)  # aperture: half the pore's width at its middle (open, in water)
STOMA_SCALE = (0.85, 1.15)
GUARD_ASYMMETRY = 0.06  # the two guard cells' widths differ by up to this fraction
MAP_STEP_UM = 0.15  # cell maps are computed at least this finely (finer only at low magnification)
MAP_TILE = 128  # cell maps are kept in square tiles of this many map pixels, fixed to the leaf
MAP_CACHE_MB = 24.0  # tiles kept per cell layer (~1.5 views at 10x): a stage move reuses what it still sees
# Membranes and walls.
MEMBRANE_HALF_UM = 0.35  # two plasma membranes and the wall between them, seen as one band
SHEET_UM = 0.6  # the flat membranes above and below a cell (one membrane each, but blurred to one band)
MEMBRANE_GFP_PER_UM3 = 1200.0
MEMBRANE_TONE = 0.25  # membrane brightness varies by +/- this from wall to wall and cell to cell (mean 1)
OUTER_WALL_UM = 1.0  # outer periclinal wall and cuticle against the coverslip
WALL_HALF_UM = 0.25
WALL_PER_UM3 = 4000.0
GUARD_WALL_FACTOR = 2.0  # thick, strongly autofluorescent guard cell walls
# Nuclei (H2B-mCherry) and chloroplasts.
HISTONE_MCHERRY_PER_UM3 = 3000.0
NUCLEUS_RADIUS_UM = {"pavement": 3.8, "guard": 1.6, "palisade": 2.4, "spongy": 2.4}
NUCLEUS_SIZE_SPREAD = (0.85, 1.15)
PAVEMENT_NUCLEUS_THICKNESS = 0.55  # half-thickness / radius: flattened against the inner wall
NUCLEOLUS_FRACTION = {"pavement": 0.3, "guard": 0.22, "palisade": 0.3, "spongy": 0.3}  # x radius
CHROMATIN_BASE_FRACTION = 0.65  # of the histone, spread evenly; the rest in chromocenters and speckles
CHROMOCENTER_SHARE = 0.12  # of the histone, in the chromocenters
CHROMOCENTERS = (6, 10)  # per nucleus (Arabidopsis: up to 10, one per centromere)
CHROMOCENTER_RADIUS = 0.13  # x nucleus radius
SPECKLES_PER_UM3 = 0.15  # euchromatin granularity
SPECKLE_RADIUS = 0.08  # x nucleus radius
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
    stomata_um: np.ndarray  # (s, 6): x, y, angle (rad), scale, aperture (um) and asymmetry of each stoma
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

    def maps(self, x_um: np.ndarray, y_um: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per pixel (rows y, columns x): distance to the nearest wall (um), what is there
        (0 pavement cell, 1 guard cell, 2 stomatal pore) and the membrane's tone (0-255: the
        wall's near a wall, else the cell's). Kept in tiles (MapTiles)."""
        return self._tiles.maps(x_um, y_um)

    def _compute_maps(self, xs, ys) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        gx, gy = np.meshgrid(xs, ys)
        wx, wy = self.warp(gx, gy)
        points = np.column_stack((wx.ravel(), wy.ravel()))
        dist, index = self._tree.query(points, k=3)
        wall, wall_tone = _lobed_wall_distance(self.seeds_um, points, dist, index)
        wall = wall.reshape(gx.shape)
        tone = np.where(wall.ravel() < MEMBRANE_HALF_UM, wall_tone, _hash(index[:, 0] * 1.618))
        tone = np.round(255 * tone).astype(np.uint8).reshape(gx.shape)
        code = np.zeros(gx.shape, dtype=np.int8)
        reach_um = GUARD_HALF_LENGTH_UM * STOMA_SCALE[1] + 2.0
        sx, sy = self.stomata_um[:, 0], self.stomata_um[:, 1]
        near = (sx > xs[0] - reach_um) & (sx < xs[-1] + reach_um) & (sy > ys[0] - reach_um) & (sy < ys[-1] + reach_um)
        for stoma in self.stomata_um[near]:
            _add_stoma(wall, code, gx, gy, stoma, xs, ys)
        return wall, code, tone


def _hash(values) -> np.ndarray:
    """A fixed pseudo-random number 0-1 for each value (cell or pair index)."""
    h = np.sin(np.asarray(values, dtype=float) * 12.9898 + 4.1414) * 43758.5453
    return h - np.floor(h)


def _lobed_wall_distance(seeds_um, points, dist, index) -> tuple[np.ndarray, np.ndarray]:
    """Distance of each point to the wall between its two nearest cells, and that wall's tone
    (0-1). The wall is their bisector moved sideways along it by
    L(t) = A [sin(phi) + LOBE_HARMONIC sin(2 phi + psi)], phi = 2 pi t / wavelength + phase,
    with wavelength, phase, psi, depth A and tone fixed for each pair of cells; A fades to 0
    near the third cell. Distances to L are divided by sqrt(1 + L'^2) (the wall's slope)."""
    low, high = np.minimum(index[:, 0], index[:, 1]), np.maximum(index[:, 0], index[:, 1])
    s_low, s_high = seeds_um[low], seeds_um[high]
    gap_um = np.linalg.norm(s_high - s_low, axis=1)
    toward = (s_high - s_low) / gap_um[:, None]  # unit vector across the wall
    middle = (s_low + s_high) / 2
    u_um = np.einsum("ij,ij->i", points - middle, toward)  # signed distance from the bisector
    t_um = (points - middle)[:, 0] * -toward[:, 1] + (points - middle)[:, 1] * toward[:, 0]  # along it
    pair = _hash(low + high * 6.2832)  # a fixed pseudo-random number per pair of cells
    wavelength_um = LOBE_WAVELENGTH_UM[0] + (LOBE_WAVELENGTH_UM[1] - LOBE_WAVELENGTH_UM[0]) * pair
    depth = LOBE_DEPTH_SPREAD[0] + (LOBE_DEPTH_SPREAD[1] - LOBE_DEPTH_SPREAD[0]) * _hash(pair * 91.7)
    amplitude_um = LOBE_AMPLITUDE_UM * depth * np.clip((dist[:, 2] - dist[:, 1]) / LOBE_TAPER_UM, 0.0, 1.0)
    phase = 2 * np.pi * (t_um / wavelength_um + pair * 7.0)
    psi = 2 * np.pi * _hash(pair * 37.1)
    lobe_um = amplitude_um * (np.sin(phase) + LOBE_HARMONIC * np.sin(2 * phase + psi))
    slope = amplitude_um * 2 * np.pi / wavelength_um * (np.cos(phase) + 2 * LOBE_HARMONIC * np.cos(2 * phase + psi))
    tone = np.clip(_hash(pair * 13.3) + 0.15 * np.sin(2 * np.pi * t_um / 9.0 + 20.0 * pair), 0.0, 1.0)
    return (np.abs(u_um - lobe_um) / np.sqrt(1.0 + slope**2)).astype(np.float32), tone


def guard_shape(scale: float, aperture_um: float, asymmetry: float) -> tuple[float, np.ndarray, np.ndarray]:
    """A stoma's half-length a, and per guard cell (the +w and -w side) its half-width h and
    its centerline's distance from the pore's axis at the middle, c0 = aperture + h."""
    a_um = GUARD_HALF_LENGTH_UM * scale
    h_um = GUARD_HALF_WIDTH_UM * scale * np.array([1.0 + asymmetry, 1.0 - asymmetry])
    return a_um, h_um, aperture_um + h_um


def _kidney(u_um, w_um, a_um, h_um, c0_um):
    """One guard cell in its stoma's frame: F = ((w - w_c(u)) / h)^2 + (u / a)^4 (< 1 inside: a
    bean with blunt ends), its centerline w_c(u) = c0 - (c0 - GUARD_TIP_UM) (u / a)^2, and the
    distance to its outline, |sqrt(F) - 1| / |grad sqrt(F)| (exact on the outline, close near it)."""
    bend_um = c0_um - GUARD_TIP_UM
    center_um = c0_um - bend_um * (u_um / a_um) ** 2
    q = (w_um - center_um) / h_um
    f = q**2 + (u_um / a_um) ** 4
    df_du = 2 * q / h_um * 2 * bend_um * u_um / a_um**2 + 4 * u_um**3 / a_um**4
    df_dw = 2 * q / h_um
    root = np.sqrt(f)
    return f, center_um, np.abs(root - 1.0) * 2 * root / np.maximum(np.hypot(df_du, df_dw), 1e-6)


def _add_stoma(wall, code, gx, gy, stoma, xs, ys) -> None:
    """Paint one stoma into the maps: two kidney-shaped guard cells (code 1) over the pavement
    walls, the pore between them (code 2), and walls along each cell's outline (the pore's
    rim included) and the septum where the cells meet at the poles."""
    sx, sy, angle, scale, aperture_um, asymmetry = stoma
    a_um, h_um, c0_um = guard_shape(scale, aperture_um, asymmetry)
    reach_um = a_um + 2.0
    c0, c1 = np.searchsorted(xs, (sx - reach_um, sx + reach_um))
    r0, r1 = np.searchsorted(ys, (sy - reach_um, sy + reach_um))
    if c1 <= c0 or r1 <= r0:
        return
    box = (slice(r0, r1), slice(c0, c1))
    dx, dy = gx[box] - sx, gy[box] - sy
    u, v = np.cos(angle) * dx + np.sin(angle) * dy, -np.sin(angle) * dx + np.cos(angle) * dy
    side = (v < 0).astype(np.intp)  # 0: the +w cell, 1: the -w cell
    f, center_um, edge_um = _kidney(u, np.abs(v), a_um, h_um[side], c0_um[side])
    f_axis, _, _ = _kidney(u, 0.0, a_um, h_um[side], c0_um[side])
    inside = f < 1.0
    pore = ~inside & (np.abs(u) < a_um) & (np.abs(v) < center_um)  # between the two cells
    septum_um = np.where(f_axis < 1.0, np.abs(v), np.inf)  # where both cells reach the axis
    wall[box] = np.where(inside, np.minimum(edge_um, septum_um), np.where(pore, edge_um, np.minimum(wall[box], edge_um)))
    code[box] = np.where(pore, 2, np.where(inside, 1, code[box]))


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
        wall_um, code, tone = self.cells.maps(x_um, y_um)
        if self.kind == "membrane":
            return rows, cols, _membrane_intervals(self, wall_um, code, tone)
        return rows, cols, _wall_intervals(self, wall_um, code)


def _membrane_intervals(layer: LeafLayer, wall_um: np.ndarray, code: np.ndarray, tone: np.ndarray) -> list:
    """Epidermal membranes: upright bands along every wall (full cell height) and the flat
    membranes at the top and bottom of every cell (none over the pore), each a little
    brighter or dimmer (its tone; mean 1)."""
    z_low, z_high = layer.cells.z_um
    rho = layer.density_per_um3 * (1.0 + MEMBRANE_TONE * (tone * (2.0 / 255.0) - 1.0))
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
    n = len(stomata)
    shape = (rng.uniform(0, np.pi, n), rng.uniform(*STOMA_SCALE, n), rng.uniform(*PORE_HALF_WIDTH_UM, n),
             rng.uniform(-GUARD_ASYMMETRY, GUARD_ASYMMETRY, n))
    return Epidermis(seeds, np.array(waves), np.column_stack((stomata, *shape)), z_um)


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
    nucleus_r = NUCLEUS_RADIUS_UM[kind] * rng.uniform(*NUCLEUS_SIZE_SPREAD, n)
    nucleus_depth = (cells.radii_um - nucleus_r - 1.0)[:, None]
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
    return centers, normals, radius, nuclei, nucleus_r


def _pavement_nuclei(rng, cells: Epidermis) -> tuple[np.ndarray, np.ndarray]:
    """One flattened nucleus per pavement cell (none where a stoma sits): near the cell's middle,
    pressed against its inner wall (towards the mesophyll), the vacuole filling the rest."""
    seeds = cells.seeds_um - np.column_stack(cells.warp(*cells.seeds_um.T)) + cells.seeds_um  # ~unwarped
    seeds = seeds[np.all(np.abs(seeds) < LEAF_HALF_UM, axis=1)]
    near = cKDTree(cells.stomata_um[:, :2]).query(seeds)[0] < GUARD_HALF_LENGTH_UM * STOMA_SCALE[1] + 4.0
    seeds = seeds[~near]
    n = len(seeds)
    radius = NUCLEUS_RADIUS_UM["pavement"] * rng.uniform(*NUCLEUS_SIZE_SPREAD, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    xy = seeds + rng.uniform(0.0, 6.0, (n, 1)) * np.column_stack((np.cos(phi), np.sin(phi)))
    half_um = PAVEMENT_NUCLEUS_THICKNESS * radius + 0.6
    upper = cells.z_um[0] < PALISADE_Z_UM[0]  # the upper epidermis: its inner wall is its top
    z = cells.z_um[1] - half_um if upper else cells.z_um[0] + half_um
    return np.column_stack((xy, z)), radius


def _guard_contents(rng, cells: Epidermis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Guard cell nuclei (in each cell's middle) and chloroplasts (along each cell's curved
    centerline): (nuclei centers, nuclei radii, chloroplast centers)."""
    z_mid = sum(cells.z_um) / 2
    sx, sy, angle, scale, aperture_um, asymmetry = cells.stomata_um.T
    along_axis, out_axis = np.column_stack((np.cos(angle), np.sin(angle))), np.column_stack((-np.sin(angle), np.cos(angle)))
    nuclei, plastids = [], []
    count = CHLOROPLASTS_PER_CELL["guard"]
    for side in (1.0, -1.0):
        a_um = GUARD_HALF_LENGTH_UM * scale
        h_um = GUARD_HALF_WIDTH_UM * scale * (1.0 + side * asymmetry)
        c0_um = aperture_um + h_um
        nuclei.append(np.column_stack((sx, sy)) + side * c0_um[:, None] * out_axis)
        u = rng.uniform(-0.6, 0.6, (len(sx), count)) * a_um[:, None]
        x = u / a_um[:, None]
        w = c0_um[:, None] - (c0_um[:, None] - GUARD_TIP_UM) * x**2
        w += rng.uniform(-0.35, 0.35, u.shape) * h_um[:, None] * np.sqrt(1.0 - x**4)
        xy = np.column_stack((sx, sy))[:, None, :] + u[..., None] * along_axis[:, None, :] \
            + side * w[..., None] * out_axis[:, None, :]
        plastids.append(xy.reshape(-1, 2))
    nuclei, plastids = np.concatenate(nuclei), np.concatenate(plastids)
    radius = NUCLEUS_RADIUS_UM["guard"] * rng.uniform(*NUCLEUS_SIZE_SPREAD, len(nuclei))
    z = z_mid + rng.uniform(-2.0, 2.0, len(plastids))
    return np.column_stack((nuclei, np.full(len(nuclei), z_mid))), radius, np.column_stack((plastids, z))


def _offsets_inside(rng, axes_um: np.ndarray, radius_um: np.ndarray, reach: np.ndarray) -> np.ndarray:
    """Offsets of spheres (radius) from their nucleus's center (semi-axes), at fractions `reach`
    of the semi-axes in random directions, kept inside the nucleus."""
    reach = np.minimum(reach, 1.0 - radius_um / axes_um.min(axis=1))
    return _unit(rng, len(radius_um)) * np.maximum(reach, 0.0)[:, None] * axes_um


def chromatin(rng, centers_um, radius_um, thickness, nucleolus_fraction) -> tuple[np.ndarray, SphereSet, SphereSet]:
    """Nuclear texture: per nucleus a base density (CHROMATIN_BASE_FRACTION of the histone),
    chromocenters (CHROMOCENTER_SHARE, mostly at the periphery) and euchromatin speckles (the
    rest) as SphereSets, and a nucleolus (a sphere of -base: no chromatin there). The nucleus
    (semi-axes r, r, thickness x r) holds exactly HISTONE_MCHERRY_PER_UM3 x its volume."""
    n = len(radius_um)
    axes = radius_um[:, None] * np.column_stack((np.ones(n), np.ones(n), thickness))
    volume = 4.0 / 3.0 * np.pi * np.prod(axes, axis=1)
    base = np.full(n, CHROMATIN_BASE_FRACTION * HISTONE_MCHERRY_PER_UM3)
    nucleolus_um = nucleolus_fraction * radius_um
    nucleolus_at = _unit(rng, n) * rng.uniform(0.0, 0.2, (n, 1)) * axes
    parts = []
    for owner, size, reach in (
            (np.repeat(np.arange(n), rng.integers(CHROMOCENTERS[0], CHROMOCENTERS[1] + 1, n).astype(np.intp)),
             CHROMOCENTER_RADIUS, lambda m: rng.uniform(0.55, 0.85, m)),
            (np.repeat(np.arange(n), rng.poisson(SPECKLES_PER_UM3 * volume).astype(np.intp)),
             SPECKLE_RADIUS, lambda m: 0.9 * np.cbrt(rng.uniform(size=m)))):
        r_um = size * radius_um[owner] * rng.uniform(0.8, 1.2, len(owner))
        offset = _offsets_inside(rng, axes[owner], r_um, reach(len(owner)))
        clear = np.linalg.norm(offset - nucleolus_at[owner], axis=1) > r_um + nucleolus_um[owner]
        parts.append((owner[clear], offset[clear], r_um[clear]))
    histone = HISTONE_MCHERRY_PER_UM3 * volume
    clumps_total = histone - base * (volume - 4.0 / 3.0 * np.pi * nucleolus_um**3)
    held = [np.bincount(owner, 4.0 / 3.0 * np.pi * r_um**3, minlength=n) for owner, _, r_um in parts]
    share = np.where(held[1] > 0, np.minimum(CHROMOCENTER_SHARE * histone, clumps_total), clumps_total)
    densities = (share / np.maximum(held[0], 1e-12), (clumps_total - share) / np.maximum(held[1], 1e-12))
    clumps = SphereSet(np.concatenate([centers_um[o] + off for o, off, _ in parts]),
                       np.concatenate([r for _, _, r in parts]),
                       np.concatenate([d[o] for (o, _, _), d in zip(parts, densities)]), "mCherry")
    return base, clumps, SphereSet(centers_um + nucleolus_at, nucleolus_um, -base, "mCherry")


def leaf_contents(rng, epidermes, mesophyll_layers) -> tuple[tuple, LensSet]:
    """All nuclei (H2B-mCherry: round ones, flattened pavement ones, chromatin clumps and
    nucleoli) and all chloroplasts, within the leaf."""
    plastids, normals, radii = [], [], []
    nuclei, nucleus_r, thickness, nucleolus = [], [], [], []

    def add_nuclei(centers, r_um, kind):
        nuclei.append(centers)
        nucleus_r.append(r_um)
        thickness.append(np.full(len(r_um), PAVEMENT_NUCLEUS_THICKNESS if kind == "pavement" else 1.0))
        nucleolus.append(np.full(len(r_um), NUCLEOLUS_FRACTION[kind]))
    for cells in mesophyll_layers:
        p, nrm, r, centers, r_um = _mesophyll_contents(rng, cells)
        plastids.append(p), normals.append(nrm), radii.append(r)
        add_nuclei(centers, r_um, "palisade" if cells.cylinder else "spongy")
    for cells in epidermes:
        add_nuclei(*_pavement_nuclei(rng, cells), "pavement")
        centers, r_um, guard_plastids = _guard_contents(rng, cells)
        add_nuclei(centers, r_um, "guard")
        plastids.append(guard_plastids), normals.append(_unit(rng, len(guard_plastids)))
        radii.append(np.full(len(guard_plastids), GUARD_CHLOROPLAST_RADIUS_UM))
    plastids = np.concatenate(plastids)
    inside = np.all(np.abs(plastids[:, :2]) < LEAF_HALF_UM, axis=1)
    radii = np.concatenate(radii)[inside].astype(np.float32)
    lenses = LensSet(plastids[inside].astype(np.float32), radii, np.full(len(radii), CHLOROPHYLL_PER_UM3, np.float32),
                     CHLOROPHYLL_LABEL, np.concatenate(normals)[inside].astype(np.float32), CHLOROPLAST_THICKNESS)
    nuclei, nucleus_r, thickness, nucleolus = (np.concatenate(v) for v in (nuclei, nucleus_r, thickness, nucleolus))
    keep = np.all(np.abs(nuclei[:, :2]) < LEAF_HALF_UM, axis=1)
    nuclei, nucleus_r, thickness, nucleolus = nuclei[keep], nucleus_r[keep], thickness[keep], nucleolus[keep]
    base, clumps, nucleoli = chromatin(rng, nuclei, nucleus_r, thickness, nucleolus)
    flat = thickness < 1.0
    round_ = SphereSet(nuclei[~flat], nucleus_r[~flat], base[~flat], "mCherry")
    pavement = LensSet(nuclei[flat], nucleus_r[flat], base[flat], "mCherry",
                       np.tile([0.0, 0.0, 1.0], (int(flat.sum()), 1)), PAVEMENT_NUCLEUS_THICKNESS)
    return (round_, pavement, clumps, nucleoli), lenses


def arabidopsis_cotyledon(seed: int = 1) -> Specimen:
    """A living cotyledon: GFP membranes, H2B-mCherry nuclei, chlorophyll and blue wall autofluorescence."""
    rng = np.random.default_rng(seed)
    adaxial, abaxial = epidermis(rng, ADAXIAL_Z_UM), epidermis(rng, ABAXIAL_Z_UM)
    inner = mesophyll(rng)
    nuclear_sets, chloroplasts = leaf_contents(rng, (adaxial, abaxial), inner)
    layers = (LeafLayer(adaxial, "membrane", "EGFP", MEMBRANE_GFP_PER_UM3),
              LeafLayer(abaxial, "membrane", "EGFP", MEMBRANE_GFP_PER_UM3),
              LeafLayer(adaxial, "wall", WALL_LABEL, WALL_PER_UM3),
              *(LeafLayer(cells, "membrane", "EGFP", MEMBRANE_GFP_PER_UM3) for cells in inner))
    return Specimen(NAME, spheres=(*nuclear_sets, chloroplasts), layers=layers, medium=WATER,
                    scattering_length_um=SCATTERING_LENGTH_520NM_UM["Arabidopsis cotyledon"])
