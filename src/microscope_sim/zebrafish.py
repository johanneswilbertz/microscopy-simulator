"""A live zebrafish embryo at 48 hours post fertilization: a thick tissue specimen.

Mounting
--------
A 48 hpf embryo (dechorionated, PTU-treated so no pigment hides the tissue,
anaesthetised with tricaine) embedded on its side in 1 % low-melt agarose in
E3 medium (refractive index ~1.33, like water) on a coverslip. Lying on its
left side, its widest parts, the yolk and the head with its eyes (~160 um
from left to right), rest on the glass, so the embryo spans z = 0 to ~160 um
and its midplane lies at Z_MID_UM. At 10x one field (~330 um) shows a tenth
of the ~3 mm long embryo (the stage travels +/- STAGE_LIMIT_UM); the 63x oil
objective cannot focus deeper than its 0.14 mm working distance.

Body coordinates
----------------
The embryo lies along X, head to the left. s = distance from the snout along
the body axis (the notochord), d = height above that axis in the image plane
(dorsal up), and Z above the midplane for the left-right direction. The axis
is straight in the trunk and bends gently down towards the snout and the tail
tip. Each cross-section of the body is an ellipse (half-height, half-width).

Anatomy (48 hpf; ZFIN anatomy and staging, Kimmel et al. 1995; approximate)
--------------------------------------------------------------------------
- Head (s < 420 um): brain and two eyes (~150 um across, lens ~45 um).
- Yolk ball (beneath the head and anterior trunk) and the yolk extension, a
  thin rod under the anterior trunk; together ~0.6 mm long.
- Trunk and tail: the notochord (a rod of large vacuolated cells) along the
  axis, the neural tube above it and ~33 chevron-shaped somites ('<' with
  the tip forward) on both sides, separated by thin myosepta.
- Vessels (Isogai et al. 2001): the dorsal aorta (DA) just below the
  notochord and the posterior cardinal vein (PCV) below it, joined in the
  tail by the caudal vein plexus; an intersegmental vessel (ISV) along every
  somite boundary on each side, rising to the paired dorsal longitudinal
  anastomotic vessels (DLAV); head vessels near the midline; the heart tube
  in front of the yolk.

Labels
------
- fli1a:EGFP: cytosolic EGFP in all endothelial cells (vessels, heart lining).
  A vessel is a thin endothelial wall (VESSEL_WALL_UM) around a dark lumen, so
  it shows as two bright edges in focus; the wall is a mosaic of endothelial
  cells (~30 um long along the vessel, ~12 um around), each with its own
  brightness, dim junctions, and a brighter bulge where its nucleus thickens it.
- mylpfa:mCherry: fast-muscle mCherry in the somites (the outer monolayer of
  slow muscle and the skin stay dark), showing the chevrons and myosepta. Each
  somite is filled with fast fibres (multinucleate muscle cells ~7 um wide)
  running along the body from myoseptum to myoseptum, in four layers on each
  side: dim lines between fibres, fibre-to-fibre brightness, a gentle texture,
  and dark elongated nuclei along each fibre.
- Autofluorescence (presets.YOLK_AUTOFLUORESCENCE, broad): very bright yolk,
  plus a dim autofluorescence of all tissue that shows the eyes (lens darker),
  and the notochord as a darker rod.

Drawing: body, eyes and muscle are EmbryoLayers (exact Z intervals per pixel,
computed from the body profiles); the yolk is two ellipsoids; the vessels are
~150 hollow tubes (VesselLayer: exact Z intervals of the wall, only where a
vessel is). Fibre and endothelial patterns are analytic (random values looked
up per cell, no stored cells) and scaled to average 1, so every dye total is
the same as without them; detail finer than the drawing grid fades out (as a
pixel's average would), so coarse haze grids show no moire.

Simplifications: each muscle layer is one fibre deep (the fibres are prisms
through its depth, a quarter of the muscle's thickness); fibres run straight
along the body (no helical angle) and their sarcomere striation is not drawn;
the endothelial wall has one thickness and its nuclei only brighten it; the heart is
still and no blood flows; vessels far from the midline (the common cardinal
vein over the yolk, the lateral head vessels and those of the eye) are left
out, which keeps the 10x green view within the browser's memory budget; no
fins, otic vesicle, pigment or ventricles; one tissue autofluorescence level.
"""

from dataclasses import dataclass, replace

import numpy as np

from .presets import SCATTERING_LENGTH_520NM_UM, WATER, YOLK_AUTOFLUORESCENCE
from .specimens import Ellipsoid, Specimen, TubeLayer

NAME = "Zebrafish embryo, 48 hpf"
AUTOFLUORESCENCE = YOLK_AUTOFLUORESCENCE.name

LENGTH_UM = 3000.0  # ~3.1 mm at 48 hpf (ZFIN staging)
CENTER_S_UM = 1350.0  # body position at the slide center (where the stage starts): mid-trunk, yolk extension end
Z_MID_UM = 80.0  # midplane height: the widest parts (yolk, eyes) touch the coverslip
# Body profiles along s (um): half-height (dorsal-ventral) and half-width (left-right).
HALF_HEIGHT_PROFILE_UM = ((0, 30), (50, 75), (150, 100), (300, 100), (430, 82), (600, 75), (1200, 66), (1800, 52),
                         (2400, 36), (2800, 18), (3000, 3))
HALF_WIDTH_PROFILE_UM = ((0, 25), (60, 60), (170, 72), (320, 66), (430, 48), (600, 42), (1200, 35), (1800, 29),
                        (2400, 22), (2800, 12), (3000, 2))
HEAD_DROP_UM = 40.0  # the axis bends down by this much towards the snout ...
TAIL_DROP_UM = 35.0  # ... and towards the tail tip (typical values; varies with the seed)
NOTOCHORD_PROFILE_UM = ((380, 0), (430, 15), (1200, 16), (2200, 10), (2800, 4), (2960, 0))
NOTOCHORD_FACTOR = 0.35  # the vacuolated notochord holds little autofluorescent material
TISSUE_PER_UM3 = 150.0  # dim autofluorescence of all tissue (emitter equivalents)
YOLK_PER_UM3 = 3000.0  # bright yolk autofluorescence
# Yolk ball and extension: (s, d) of the center and (AP, DV, LR) semi-axes, um.
YOLK_BALL_UM = ((540.0, -150.0), (200.0, 125.0, 80.0))
YOLK_EXTENSION_UM = ((960.0, -88.0), (330.0, 28.0, 28.0))
# Eyes: (s, d) of the center, Z offset of the center, semi-axes (AP, DV, LR); lens radius and Z offset.
EYE_UM = ((185.0, -10.0), 40.0, (78.0, 70.0, 38.0))
LENS_UM = (22.0, 48.0)
EYE_EXTRA_FACTOR = 0.4  # the retina's dense cell layers: a little brighter than the brain
LENS_FACTOR = 0.3  # the lens is clear: darker than the head around it
# Somites (fast muscle, mCherry).
SOMITE_COUNT = 33
SOMITE_START_UM = 450.0
SOMITE_LENGTH_UM = (85.0, 55.0)  # first and last somite (lengths shrink towards the tail)
CHEVRON_SLOPE = 0.7  # boundary s = s0 + slope x |d|: arms ~35 deg from vertical, tip pointing forward
MYOSEPTUM_UM = 3.0  # dark gaps between somites and along the horizontal myoseptum
MEDIAL_GAP_UM = 2.0  # muscle starts this far beside the notochord / neural tube
SUPERFICIAL_UM = 4.0  # skin and the slow-muscle monolayer (unlabeled) cover the fast muscle
MUSCLE_MCHERRY_PER_UM3 = 600.0
MUSCLE_LOG_SIGMA = 0.15  # somite-to-somite brightness variation
FIBER_LAYERS = 4  # fibre layers on each side, from the notochord out to the skin
FIBER_WIDTH_UM = 7.0  # fast fibres at 48 hpf: ~5-10 um across
FIBER_WOBBLE_UM = 0.6  # fibre boundaries waver along the body
FIBER_BOUNDARY_UM = 0.7  # dim line between fibres (membranes, ECM): Gaussian half-width ...
FIBER_BOUNDARY_DEPTH = 0.75  # ... and depth
FIBER_LOG_SIGMA = 0.28  # fibre-to-fibre brightness
FIBER_TEXTURE = 0.07  # gentle variation along each fibre
FIBER_NUCLEI = 3  # nuclei per fibre (fast fibres are multinucleate), spread along it
FIBER_NUCLEUS_UM = (4.5, 1.5)  # semi-axes along / across the fibre: elongated ~9 x 3 um
FIBER_NUCLEUS_DEPTH = 0.6  # a nucleus excludes the cytosolic mCherry (over part of the layer's depth)
# Vessels (fli1a:EGFP).
ENDOTHELIUM_EGFP_PER_UM3 = 3000.0  # cytosolic EGFP in the endothelial wall
VESSEL_WALL_UM = 1.0  # flat endothelial cells line the lumen
ENDOTHELIAL_CELL_UM = (30.0, 12.0)  # cell length along the vessel and width around it
ENDOTHELIAL_LOG_SIGMA = 0.2  # cell-to-cell brightness
ENDOTHELIAL_JUNCTION_UM = 0.5  # dim junction lines: Gaussian half-width ...
ENDOTHELIAL_JUNCTION_DEPTH = 0.2  # ... and depth
ENDOTHELIAL_NUCLEUS_UM = (5.0, 2.5)  # semi-axes along / around the vessel
ENDOTHELIAL_NUCLEUS_BOOST = 1.5  # the nucleus thickens the cell: brighter there
RANDOM_TABLE_SIZE = 4093  # per-cell random values, looked up by cell index (prime: few repeats)
ISV_SLOPE = 0.35  # ISVs run medially, where the somite boundary is steeper than at the surface
TAIL_VESSELS_UM = (2400.0, 2780.0)  # caudal artery, vein and plexus: thinner, they end before the tail tip


@dataclass(frozen=True, eq=False)
class CellTables:
    """Random values of muscle fibres and endothelial cells, looked up by a cell's indices
    (_cell_index): no cell is stored, yet each keeps its values wherever it is drawn."""

    fiber_brightness: np.ndarray  # log-normal, mean 1
    endothelial_brightness: np.ndarray  # log-normal, mean 1
    a: np.ndarray  # uniform 0-1 (lattice offsets, stagger)
    b: np.ndarray  # uniform 0-1 (endothelial nucleus positions)
    nucleus_along: np.ndarray  # (FIBER_NUCLEI x table size): a fibre nucleus's place in its slot (0.3-0.7) ...
    nucleus_across: np.ndarray  # ... and across the fibre (0.25 or 0.75: near one edge)


def cell_tables(rng: np.random.Generator) -> CellTables:
    """Per-cell random values; the fibre tables in single precision (the pattern is computed in it)."""
    n = RANDOM_TABLE_SIZE
    fiber = rng.lognormal(-FIBER_LOG_SIGMA**2 / 2, FIBER_LOG_SIGMA, n)
    endothelial = rng.lognormal(-ENDOTHELIAL_LOG_SIGMA**2 / 2, ENDOTHELIAL_LOG_SIGMA, n)
    a, b, place, side = rng.uniform(size=(4, n))
    slot = np.arange(FIBER_NUCLEI)[:, None]
    along = 0.3 + 0.4 * np.mod(place + 0.618 * slot, 1.0)  # each slot's nucleus somewhere in its middle
    across = np.where(np.mod(side + 0.5 * slot, 1.0) < 0.5, 0.25, 0.75)
    single = (lambda v: np.ascontiguousarray(v, dtype=np.float32).reshape(-1))  # noqa: E731
    return CellTables(single(fiber), endothelial, single(a), b, single(along), single(across))


def _cell_index(*indices) -> np.ndarray:
    """Table row of a cell from its integer indices (somite, layer, fibre, ...; a fixed mix of
    them). The indices stay small, so this is exact in the browser's 32-bit integers too."""
    mixed = np.zeros(np.shape(indices[-1]), dtype=np.intp)
    for index, prime in zip(indices, (1, 131, 9973, 523)):
        mixed = mixed + np.asarray(index).astype(np.intp) * prime
    return np.mod(mixed, RANDOM_TABLE_SIZE)


@dataclass(frozen=True, eq=False)
class EmbryoBody:
    """Body profiles of the embryo: axis height and cross-section, all functions of s.
    Compared by identity (it holds arrays), like worm.WormBody."""

    head_drop_um: float
    tail_drop_um: float
    somite_edges_um: np.ndarray  # (SOMITE_COUNT + 1,) somite boundaries on the axis
    somite_brightness: np.ndarray  # (SOMITE_COUNT,) relative mCherry level
    cells: "CellTables"  # per-fibre / per-cell random values

    def axis_d_um(self, s_um) -> np.ndarray:
        """Height of the body axis in the image (um): straight trunk, head and tail bent down."""
        s_um = np.asarray(s_um, dtype=float)
        head = np.clip((430.0 - s_um) / 430.0, 0.0, None) ** 2
        tail = np.clip((s_um - 1500.0) / (LENGTH_UM - 1500.0), 0.0, None) ** 2
        return -self.head_drop_um * head - self.tail_drop_um * tail

    @staticmethod
    def profile(table, s_um) -> np.ndarray:
        return np.interp(s_um, *zip(*table), left=0.0, right=0.0)

    def stage_xy_um(self, s_um, d_um) -> tuple[np.ndarray, np.ndarray]:
        """Stage X, Y of body coordinates (before any stage movement). Image rows run down
        along Y, so dorsal (d > 0) is -Y: head left, dorsal up, as embryos are usually shown."""
        return np.asarray(s_um) - CENTER_S_UM, -(np.asarray(d_um) + self.axis_d_um(s_um))


@dataclass(frozen=True, eq=False)
class EmbryoLayer:
    """A continuous tissue of the embryo (specimens.TissueLayer): 'body', 'notochord', 'eye' or 'muscle'."""

    body: EmbryoBody
    kind: str
    label: str
    density_per_um3: float
    side: int = 1  # eyes: +1 the upper (right) eye, -1 the lower (left) one
    offset_um: tuple[float, float] = (0.0, 0.0)

    @property
    def z_extent_um(self) -> tuple[float, float]:
        if self.kind == "eye":
            (_, _), z_off_um, (_, _, c_um) = EYE_UM
            center_um = Z_MID_UM + self.side * z_off_um
            return center_um - c_um, center_um + c_um
        if self.kind == "muscle":  # the body only narrows behind the first somite
            half_um = float(EmbryoBody.profile(HALF_WIDTH_PROFILE_UM, SOMITE_START_UM)) - SUPERFICIAL_UM
            return Z_MID_UM - half_um, Z_MID_UM + half_um
        if self.kind == "notochord":
            half_um = max(r for _, r in NOTOCHORD_PROFILE_UM)
            return Z_MID_UM - half_um, Z_MID_UM + half_um
        half_um = max(w for _, w in HALF_WIDTH_PROFILE_UM)
        return Z_MID_UM - half_um, Z_MID_UM + half_um

    def translated(self, dx_um: float, dy_um: float, keep_within_um: float | None = None) -> "EmbryoLayer":
        return replace(self, offset_um=(self.offset_um[0] + dx_um, self.offset_um[1] + dy_um))

    def columns(self, x_um: np.ndarray, y_um: np.ndarray) -> tuple[slice, slice, list]:
        s_range_um, d_range_um = _layer_box_um(self)
        s_all_um = x_um - self.offset_um[0] + CENTER_S_UM
        cols = slice(*np.searchsorted(s_all_um, s_range_um))
        s_um = s_all_um[cols]
        if self.kind in ("body", "muscle") and s_um.size:  # only as high as the body is here
            half_um = float(EmbryoBody.profile(HALF_HEIGHT_PROFILE_UM, s_um).max()) + 1.0
            d_range_um = (max(d_range_um[0], -half_um), min(d_range_um[1], half_um))
        axis_um = self.body.axis_d_um(s_um) if s_um.size else np.zeros(0)
        y_rel_um = y_um - self.offset_um[1]  # = -(axis + d), see EmbryoBody.stage_xy_um
        low_um = -(axis_um.max() if s_um.size else 0.0) - d_range_um[1]
        high_um = -(axis_um.min() if s_um.size else 0.0) - d_range_um[0]
        rows = slice(*np.searchsorted(y_rel_um, (low_um, high_um)))
        d_um = -y_rel_um[rows, None] - axis_um[None, :]
        s_um = np.broadcast_to(s_um, d_um.shape)
        if self.kind == "muscle":
            if not d_um.size:  # no muscle in these rows or columns (e.g. a window beside the body)
                return rows, cols, []
            pixel_um = float(x_um[1] - x_um[0]) if len(x_um) > 1 else 1.0
            return rows, cols, _muscle_intervals(self, s_um, d_um, pixel_um)
        intervals = {"body": _body_intervals, "notochord": _notochord_intervals, "eye": _eye_intervals}[self.kind]
        return rows, cols, intervals(self, s_um, d_um)


def _layer_box_um(layer: EmbryoLayer) -> tuple[tuple[float, float], tuple[float, float]]:
    """(s range, d range around the axis) the layer can occupy."""
    if layer.kind == "eye":
        (s_um, d_um), _, (a_um, b_um, _) = EYE_UM
        return (s_um - a_um, s_um + a_um), (d_um - b_um, d_um + b_um)
    half_um = max(h for _, h in HALF_HEIGHT_PROFILE_UM)
    if layer.kind == "muscle":
        return (SOMITE_START_UM, float(layer.body.somite_edges_um[-1])), (-half_um, half_um)
    if layer.kind == "notochord":
        radius_um = max(r for _, r in NOTOCHORD_PROFILE_UM)
        return (NOTOCHORD_PROFILE_UM[0][0], NOTOCHORD_PROFILE_UM[-1][0]), (-radius_um, radius_um)
    return (0.0, LENGTH_UM), (-half_um, half_um)


def _half_length_um(radius_um, d_um) -> np.ndarray:
    """Half the chord of a circle (or an ellipse scaled to one) at offset d from its center."""
    return np.sqrt(np.clip(np.square(radius_um) - np.square(d_um), 0.0, None))


def _body_intervals(layer: EmbryoLayer, s_um: np.ndarray, d_um: np.ndarray) -> list:
    """The body's elliptical cross-section: one Z interval per pixel."""
    half_height_um = EmbryoBody.profile(HALF_HEIGHT_PROFILE_UM, s_um)
    half_width_um = EmbryoBody.profile(HALF_WIDTH_PROFILE_UM, s_um)
    scaled_um = _half_length_um(1.0, d_um / np.where(half_height_um > 0, half_height_um, 1.0))
    half_um = np.where(half_height_um > 0, half_width_um * scaled_um, 0.0)
    return [(Z_MID_UM - half_um, Z_MID_UM + half_um, np.where(half_um > 0, layer.density_per_um3, 0.0))]


def _notochord_intervals(layer: EmbryoLayer, s_um: np.ndarray, d_um: np.ndarray) -> list:
    """The notochord, a rod on the axis that holds less autofluorescent material than the
    tissue around it: drawn as a negative correction to the body's level (over its own
    narrow box, so the body needs only one interval per pixel)."""
    half_um = _half_length_um(EmbryoBody.profile(NOTOCHORD_PROFILE_UM, s_um), d_um)
    density = np.where(half_um > 0, -(1.0 - NOTOCHORD_FACTOR) * layer.density_per_um3, 0.0)
    return [(Z_MID_UM - half_um, Z_MID_UM + half_um, density)]


def _eye_intervals(layer: EmbryoLayer, s_um: np.ndarray, d_um: np.ndarray) -> list:
    """Extra autofluorescence of one eye's retina (an ellipsoid), less where its lens is: the
    lens (a sphere on the eye's outer side) ends up darker than the head around it."""
    (s0_um, d0_um), z_off_um, (a_um, b_um, c_um) = EYE_UM
    lens_um, lens_off_um = LENS_UM
    ds_um, dd_um = s_um - s0_um, d_um - d0_um
    eye_um = c_um * _half_length_um(1.0, np.hypot(ds_um / a_um, dd_um / b_um))
    lens_half_um = _half_length_um(lens_um, np.hypot(ds_um, dd_um))
    eye_z_um, lens_z_um = Z_MID_UM + layer.side * z_off_um, Z_MID_UM + layer.side * lens_off_um
    rho = layer.density_per_um3
    retina = np.where(eye_um > 0, EYE_EXTRA_FACTOR * rho, 0.0)
    lens = np.where(lens_half_um > 0, -(1.0 - LENS_FACTOR) * rho, 0.0)  # removes the head's own level there
    return [(eye_z_um - eye_um, eye_z_um + eye_um, retina),
            (lens_z_um - lens_half_um, lens_z_um + lens_half_um, lens - retina * (lens_half_um > 0))]


def _muscle_intervals(layer: EmbryoLayer, s_um: np.ndarray, d_um: np.ndarray, pixel_um: float) -> list:
    """Fast muscle on both sides of the notochord and neural tube, under the skin and slow
    muscle: per somite (a chevron), with dark myosepta between somites and along the axis; on
    each side FIBER_LAYERS layers of fibres (one Z interval each, see _fibers), whose pattern
    is computed on request (specimens.TissueLayer): only for the pixels inside the muscle
    whose layer meets the planes being drawn."""
    body, s_col = layer.body, s_um[0]  # s is the same down each column
    half_height_um = EmbryoBody.profile(HALF_HEIGHT_PROFILE_UM, s_col)
    half_width_um = EmbryoBody.profile(HALF_WIDTH_PROFILE_UM, s_col)
    scaled_um = _half_length_um(1.0, d_um / np.where(half_height_um > 0, half_height_um, 1.0))
    outer_um = np.where(half_height_um > 0, half_width_um * scaled_um, 0.0) - SUPERFICIAL_UM
    inner_um = np.broadcast_to(EmbryoBody.profile(NOTOCHORD_PROFILE_UM, s_col) + MEDIAL_GAP_UM, d_um.shape)
    u_um = s_um - CHEVRON_SLOPE * np.abs(d_um)  # position along the axis of this point's chevron
    edges_um = body.somite_edges_um
    k = np.clip(np.searchsorted(edges_um, u_um) - 1, 0, len(edges_um) - 2)
    gap_um = np.minimum(u_um - edges_um[k], edges_um[k + 1] - u_um) / np.hypot(1.0, CHEVRON_SLOPE)
    inside = (u_um > edges_um[0]) & (u_um < edges_um[-1]) & (gap_um > MYOSEPTUM_UM / 2)
    inside &= (np.abs(d_um) > MYOSEPTUM_UM / 2) & (outer_um > inner_um)
    flat = np.flatnonzero(inside)
    k1, u1, s1, d1 = (v.reshape(-1)[flat] for v in (k, u_um, np.broadcast_to(s_um, d_um.shape), d_um))
    density = layer.density_per_um3 * body.somite_brightness[k1]
    frame = _fiber_frame(body, k1, u1, s1, d1, pixel_um)
    step_um = np.where(inside, outer_um - inner_um, 0.0) / FIBER_LAYERS
    intervals = []
    for side in (1, -1):
        for band in range(FIBER_LAYERS):
            low_um, high_um = inner_um + band * step_um, inner_um + (band + 1) * step_um
            z_low_um, z_high_um = (Z_MID_UM + low_um, Z_MID_UM + high_um) if side > 0 else \
                (Z_MID_UM - high_um, Z_MID_UM - low_um)
            pattern = _FiberDensity(body, side * FIBER_LAYERS + band, flat, d_um.shape, density,
                                    (k1, u1, s1, d1), frame, pixel_um)
            intervals.append((z_low_um, z_high_um, pattern))
    return intervals


@dataclass(frozen=True, eq=False)
class _FiberDensity:
    """One fibre layer's mCherry density, computed when drawn (see specimens.TissueLayer):
    the somites' density x _fibers, for the muscle pixels (flat indices) that meet the planes."""

    body: EmbryoBody
    band: int
    flat: np.ndarray
    shape: tuple
    density: np.ndarray  # per muscle pixel
    points: tuple  # k, u, s, d per muscle pixel
    frame: tuple  # _fiber_frame per muscle pixel
    pixel_um: float

    def __call__(self, meets: np.ndarray) -> np.ndarray:
        use = np.flatnonzero(meets.reshape(-1)[self.flat])
        k, u_um, s_um, d_um = (v[use] for v in self.points)
        frame = tuple(v[use] if isinstance(v, np.ndarray) else v for v in self.frame)
        values = np.zeros(self.shape)
        values.reshape(-1)[self.flat[use]] = self.density[use] * _fibers(
            self.body, k, self.band, u_um, s_um, d_um, self.pixel_um, frame)
        return values


def _fade(pixel_um: float, size_um: float) -> float:
    """Contrast a pixel keeps of a feature of this size: full up to the feature's size, none
    from twice it (a pixel's average; no moire on coarse grids)."""
    return float(np.clip(2.0 - pixel_um / size_um, 0.0, 1.0))


def _fiber_frame(body: EmbryoBody, k, u_um, s_um, d_um, pixel_um: float) -> tuple:
    """What all fibre layers share at these points (1D arrays; single precision, enough for
    a pattern of um-sized cells): integer somite and nucleus-slot indices, the position in
    the slot (in nucleus semi-axes) and its scale, the offset across the body and the
    boundaries' wobble (in fibre widths), and 1 / the pattern's mean (it then averages 1)."""
    edges_um = body.somite_edges_um
    length_um = edges_um[k + 1] - edges_um[k]
    slot = (u_um - edges_um[k]) / length_um * FIBER_NUCLEI
    m = np.floor(slot)
    a_um, b_um = FIBER_NUCLEUS_UM
    scale = length_um / (FIBER_NUCLEI * a_um)
    line_depth = FIBER_BOUNDARY_DEPTH * _fade(pixel_um, 2 * FIBER_BOUNDARY_UM)
    void_depth = FIBER_NUCLEUS_DEPTH * _fade(pixel_um, 2 * b_um)
    mean = (1.0 - line_depth * np.sqrt(np.pi) * FIBER_BOUNDARY_UM / FIBER_WIDTH_UM) * \
        (1.0 - void_depth * np.pi * a_um * b_um * FIBER_NUCLEI / (length_um * FIBER_WIDTH_UM))
    wobble = FIBER_WOBBLE_UM / FIBER_WIDTH_UM
    single = (lambda v: np.asarray(v, dtype=np.float32))  # noqa: E731
    return (np.asarray(k, dtype=np.intp), m.astype(np.intp) * RANDOM_TABLE_SIZE, single((slot - m) * scale),
            single(scale), single(np.asarray(d_um) / FIBER_WIDTH_UM), single(wobble * np.sin(s_um / 15.0)),
            single(wobble * np.cos(s_um / 15.0)), single(1.0 / mean), line_depth, void_depth)


def _fibers(body: EmbryoBody, k, band: int, u_um, s_um, d_um, pixel_um: float, frame=None) -> np.ndarray:
    """Relative mCherry of the fibres of one layer (mean 1) at points (1D arrays): fibres
    FIBER_WIDTH_UM wide along s (lattice offset per somite and layer, boundaries wavering), each
    with its own brightness, dim lines between them and FIBER_NUCLEI dark nuclei spread along each."""
    cells = body.cells
    if frame is None:
        frame = _fiber_frame(body, k, u_um, s_um, d_um, pixel_um)
    k, slot_row, along, scale, across, wobble_sin, wobble_cos, inv_mean, line_depth, void_depth = frame
    layer = k + 131 * band  # _cell_index(k, band), the mix spelled out (this runs for every pixel)
    across = across + wobble_sin * np.float32(np.cos(2.4 * band)) + wobble_cos * np.float32(np.sin(2.4 * band))
    across += cells.a[np.mod(layer, RANDOM_TABLE_SIZE)]
    j = np.floor(across)
    x = across - j  # 0-1 across the fibre
    cell = np.mod(layer + 9973 * j.astype(np.intp), RANDOM_TABLE_SIZE)
    line = np.exp(-np.square(np.minimum(x, 1.0 - x) * np.float32(FIBER_WIDTH_UM / FIBER_BOUNDARY_UM)))
    nucleus = slot_row + cell
    ds = along - cells.nucleus_along[nucleus] * scale
    dx = (x - cells.nucleus_across[nucleus]) * np.float32(FIBER_WIDTH_UM / FIBER_NUCLEUS_UM[1])
    void = np.exp(-(np.square(ds) + np.square(dx)))
    return (cells.fiber_brightness[cell] * inv_mean * (1.0 - np.float32(line_depth) * line)
            * (1.0 - np.float32(void_depth) * void))


# --- Building the embryo ----------------------------------------------------

def embryo_body(rng: np.random.Generator) -> EmbryoBody:
    """Axis bends and somites (lengths shrinking towards the tail, boundaries jittered by 5 %)."""
    lengths_um = np.linspace(*SOMITE_LENGTH_UM, SOMITE_COUNT) * rng.uniform(0.95, 1.05, SOMITE_COUNT)
    edges_um = SOMITE_START_UM + np.concatenate(([0.0], np.cumsum(lengths_um)))
    return EmbryoBody(HEAD_DROP_UM * rng.uniform(0.7, 1.3), TAIL_DROP_UM * rng.uniform(0.7, 1.3), edges_um,
                      rng.lognormal(0.0, MUSCLE_LOG_SIGMA, SOMITE_COUNT), cell_tables(rng))


def _yolk(body: EmbryoBody) -> tuple[Ellipsoid, ...]:
    """The yolk ball and the yolk extension: uniformly bright autofluorescence."""
    out = []
    for (s_um, d_um), semi_axes_um in (YOLK_BALL_UM, YOLK_EXTENSION_UM):
        x_um, y_um = body.stage_xy_um(s_um, d_um)
        out.append(Ellipsoid((float(x_um), float(y_um), Z_MID_UM), semi_axes_um, YOLK_PER_UM3,
                             label=AUTOFLUORESCENCE))
    return tuple(out)


def _line(s_um, d_um, z_um=0.0) -> np.ndarray:
    """A polyline from arrays (or scalars) of s, d and z offset."""
    s_um = np.asarray(s_um, dtype=float)
    return np.column_stack((s_um, np.broadcast_to(d_um, s_um.shape), np.broadcast_to(z_um, s_um.shape)))


def _artery_d_um(s_um) -> np.ndarray:
    """Height of the dorsal aorta (trunk) and caudal artery (tail): just below the notochord."""
    noto_um = EmbryoBody.profile(NOTOCHORD_PROFILE_UM, s_um)
    return np.where(s_um <= TAIL_VESSELS_UM[0], -np.maximum(noto_um, 5.0) - 8.0, -np.maximum(noto_um, 3.0) - 6.0)


def _vein_d_um(s_um) -> np.ndarray:
    """Height of the posterior cardinal vein (trunk; closer where the trunk is low) and caudal vein
    (tail, closing in towards the tip)."""
    start_um, stop_um = TAIL_VESSELS_UM
    closing = np.clip((stop_um - s_um) / (stop_um - start_um), 0.0, 1.0)
    trunk_um = np.minimum(22.0, 0.45 * EmbryoBody.profile(HALF_HEIGHT_PROFILE_UM, s_um))
    return _artery_d_um(s_um) - np.where(s_um <= start_um, trunk_um, 5.0 + 13.0 * closing)


def _trunk_vessels(rng, body: EmbryoBody) -> list[tuple[np.ndarray, float]]:
    """DA and PCV, caudal artery and vein with the plexus between them, DLAVs and an ISV on
    each side of every somite boundary: (polyline in s, d, z offset; radius)."""
    trunk_um, tail_um = np.arange(470.0, TAIL_VESSELS_UM[0] + 1.0, 25.0), np.linspace(*TAIL_VESSELS_UM, 20)
    vessels = [(_line(trunk_um, _artery_d_um(trunk_um)), 6.0), (_line(tail_um, _artery_d_um(tail_um)), 4.0),
               (_line(trunk_um[1:], _vein_d_um(trunk_um[1:])), 7.0), (_line(tail_um, _vein_d_um(tail_um)), 4.5)]
    s_um = np.concatenate((trunk_um[2:], tail_um[1:]))
    top_d = EmbryoBody.profile(HALF_HEIGHT_PROFILE_UM, s_um) - 9.0
    for side in (1, -1):  # DLAVs: paired, on top of the neural tube
        vessels.append((_line(s_um, top_d + 2.0 * np.sin(s_um / 37.0 + rng.uniform(0, 2 * np.pi)), side * 6.0), 3.0))
    for s_b in body.somite_edges_um[1:-1]:
        vessels += _isv_pair(rng, s_b, np.interp(s_b, s_um, top_d))
    for s_c in rng.uniform(TAIL_VESSELS_UM[0] + 40.0, TAIL_VESSELS_UM[1] - 20.0, 9):  # caudal vein plexus links
        d_um = np.linspace(_artery_d_um(s_c), _vein_d_um(s_c), 4)
        vessels.append((_line(s_c + rng.normal(0, 4.0, 4), d_um, rng.normal(0, 2.0)), 2.5))
    return vessels


def _isv_pair(rng, s_b: float, top_d_um: float) -> list[tuple[np.ndarray, float]]:
    """The left and right ISV at one somite boundary: up from the aorta beside the notochord and
    neural tube, then (where the dorsal body narrows) in to the DLAV on its own side."""
    medial_um = np.interp(s_b, *zip(*NOTOCHORD_PROFILE_UM)) + 2.0
    half_h_um, half_w_um = (EmbryoBody.profile(table, s_b) for table in (HALF_HEIGHT_PROFILE_UM, HALF_WIDTH_PROFILE_UM))
    turn_d_um = min(top_d_um - 3.0, half_h_um * np.sqrt(max(0.8 - (medial_um / half_w_um) ** 2, 0.0)))
    d_um = np.linspace(_artery_d_um(s_b), turn_d_um, 6)
    s_um = s_b + ISV_SLOPE * np.abs(d_um) + rng.normal(0, 1.5, 6)
    pair = []
    for side in (1, -1):
        pair.append((_line(s_um, d_um, side * medial_um), 2.5))
        pair.append((_line((s_um[-1], s_um[-1] + ISV_SLOPE * (top_d_um - turn_d_um)), (turn_d_um, top_d_um),
                           side * 6.0), 2.5))
    return pair


def _head_vessels(rng) -> list[tuple[np.ndarray, float]]:
    """Head vessels near the midline (basilar artery, primordial hindbrain channels, lateral
    dorsal aortae, mid-cerebral veins) and the heart tube in front of the yolk."""
    vessels = [(_line((230.0, 330.0, 430.0), (-25.0, -22.0, -18.0)), 3.5)]
    for side in (1, -1):
        vessels.append((_line((200.0, 300.0, 400.0, 460.0), (5.0, -2.0, 0.0, -10.0), side * 25.0), 4.0))
        vessels.append((_line((210.0, 320.0, 450.0, 480.0), (-45.0, -40.0, -30.0, -24.0), side * 12.0), 4.0))
        arc = np.linspace(0.2, np.pi - 0.2, 9)
        vessels.append((_line(170.0 + 70.0 * np.cos(arc), -20.0 + 75.0 * np.sin(arc), side * 28.0), 3.0))
    heart = np.linspace(0.0, 1.0, 12)
    s_um = 230.0 + 130.0 * heart + 18.0 * np.sin(2 * np.pi * heart)
    vessels.append((_line(s_um, -195.0 + 70.0 * heart + 15.0 * np.sin(np.pi * heart)), 16.0))
    return vessels


def vessels(rng, body: EmbryoBody) -> "VesselLayer":
    """All vessels (fli1a:EGFP) as hollow tubes at their own depths (VesselLayer)."""
    paths, depths, radii = [], [], []
    for path, radius_um in _trunk_vessels(rng, body) + _head_vessels(rng):
        paths.append(np.column_stack(body.stage_xy_um(path[:, 0], path[:, 1])))
        depths.append(Z_MID_UM + path[0, 2])
        radii.append(radius_um)
    return VesselLayer(tuple(paths), np.array(depths), np.array(radii), ENDOTHELIUM_EGFP_PER_UM3, "EGFP",
                       cells=body.cells)


@dataclass(frozen=True, eq=False)
class VesselLayer(TubeLayer):
    """Vessels as hollow tubes (specimens.TubeLayer): an endothelial wall VESSEL_WALL_UM thick
    around a dark lumen, tiled with endothelial cells (_endothelium). Through a pixel at
    distance rho from the axis, the wall spans z +/- [sqrt(r_in^2 - rho^2), sqrt(r^2 - rho^2)]:
    two Z intervals, the near and the far wall (one where rho >= r_in, seen edge-on)."""

    cells: CellTables | None = None

    @property
    def total_fluorophores(self) -> float:
        """Density x wall area x length, summed over the tubes (without the rounded ends);
        the endothelial pattern averages 1."""
        lengths_um = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in self.paths_um])
        wall_um2 = np.pi * (self.radii_um**2 - np.square(np.maximum(self.radii_um - VESSEL_WALL_UM, 0.0)))
        return float(np.sum(self.density_per_um3 * wall_um2 * lengths_um))

    def column_boxes(self, x_um: np.ndarray, y_um: np.ndarray):
        x_um, y_um = x_um - self.offset_um[0], y_um - self.offset_um[1]
        pixel_um = float(x_um[1] - x_um[0]) if len(x_um) > 1 else 1.0
        for tube, (path_um, z_um, r_um) in enumerate(zip(self.paths_um, self.z_um, self.radii_um)):
            found = _tube_frame(path_um, float(r_um), x_um, y_um)
            if found is not None:
                yield _wall_intervals(self, tube, float(z_um), float(r_um), found, pixel_um)


def _wall_intervals(layer: VesselLayer, tube: int, z_um: float, r_um: float, found, pixel_um: float):
    """The near and far wall of one tube over its box; the endothelial pattern only where the wall is."""
    rows, cols, dist_um, along_um, side = found
    r_in_um = max(r_um - VESSEL_WALL_UM, 0.0)
    out_um = np.sqrt(np.clip(r_um**2 - dist_um**2, 0.0, None))
    in_um = np.sqrt(np.clip(r_in_um**2 - dist_um**2, 0.0, None))
    mid_um, signed_um = (in_um + out_um) / 2, side * dist_um
    intervals = []
    for sign in (1.0, -1.0):  # far (upper) and near (lower) wall, drawn on request (specimens.TissueLayer)
        def density(meets, sign=sign):
            wall = np.flatnonzero(meets & (out_um > in_um))
            cells = _endothelium(layer.cells, tube, along_um.reshape(-1)[wall],
                                 np.arctan2(sign * mid_um.reshape(-1)[wall], signed_um.reshape(-1)[wall]),
                                 (r_um + r_in_um) / 2, pixel_um)
            values = np.zeros(dist_um.shape)
            values.reshape(-1)[wall] = layer.density_per_um3 * cells
            return values
        low_um, high_um = (z_um + in_um, z_um + out_um) if sign > 0 else (z_um - out_um, z_um - in_um)
        intervals.append((low_um, high_um, density))
    return rows, cols, intervals


def _tube_frame(path_um: np.ndarray, r_um: float, x_um: np.ndarray, y_um: np.ndarray):
    """Like specimens._tube_columns, but per pixel also where along the polyline its nearest
    point lies (um from the start) and on which side (+1 left of the direction of travel, -1
    right): the polyline's box (rows, columns), distance, position along it and side, or None."""
    (c0, c1), (r0, r1) = (np.searchsorted(v, (path_um[:, i].min() - r_um, path_um[:, i].max() + r_um))
                          for i, v in enumerate((x_um, y_um)))
    if c1 <= c0 or r1 <= r0:
        return None
    xs, ys = x_um[c0:c1], y_um[r0:r1]
    shape = (r1 - r0, c1 - c0)
    dist_um, along_um, side = np.full(shape, np.inf), np.zeros(shape), np.ones(shape)
    start_um = 0.0
    for a, b in zip(path_um[:-1], path_um[1:]):
        ab = b - a
        length_um = float(np.hypot(*ab))
        sc0, sc1 = np.searchsorted(xs, (min(a[0], b[0]) - r_um, max(a[0], b[0]) + r_um))
        sr0, sr1 = np.searchsorted(ys, (min(a[1], b[1]) - r_um, max(a[1], b[1]) + r_um))
        if sc1 > sc0 and sr1 > sr0:
            px, py = xs[None, sc0:sc1] - a[0], ys[sr0:sr1, None] - a[1]
            t = np.clip((px * ab[0] + py * ab[1]) / max(length_um**2, 1e-12), 0.0, 1.0)
            d = np.hypot(px - t * ab[0], py - t * ab[1])
            box = (slice(sr0, sr1), slice(sc0, sc1))
            closer = d < dist_um[box]
            dist_um[box] = np.where(closer, d, dist_um[box])
            along_um[box] = np.where(closer, start_um + t * length_um, along_um[box])
            side[box] = np.where(closer, np.where(ab[0] * py - ab[1] * px >= 0, 1.0, -1.0), side[box])
        start_um += length_um
    return slice(r0, r1), slice(c0, c1), dist_um, along_um, side


def _endothelium(cells: CellTables, tube: int, along_um, angle_rad, radius_um: float, pixel_um: float) -> np.ndarray:
    """Relative EGFP of the endothelial wall (mean 1) at positions along the vessel and angles
    around it (1D arrays): cells ENDOTHELIAL_CELL_UM (rows around the vessel staggered along it),
    each with its own brightness, dim junctions, and a brighter oval where its nucleus thickens it."""
    length_um, width_um = ENDOTHELIAL_CELL_UM
    around_um = 2 * np.pi * radius_um
    n_around = max(1, int(round(around_um / width_um)))
    width_um = around_um / n_around
    c = np.mod(angle_rad, 2 * np.pi) * (n_around / (2 * np.pi))
    column = np.floor(c)
    v = along_um / length_um + cells.a[_cell_index(tube, column)]
    row = np.floor(v)
    cell = _cell_index(tube, column, row)
    x, y = c - column, v - row  # 0-1 around and along the cell
    sigma_um = ENDOTHELIAL_JUNCTION_UM
    line_depth = ENDOTHELIAL_JUNCTION_DEPTH * _fade(pixel_um, 2 * sigma_um)
    edge_um = np.minimum(np.minimum(x, 1 - x) * width_um, np.minimum(y, 1 - y) * length_um)
    line = np.exp(-np.square(edge_um / sigma_um))
    a_um, b_um = ENDOTHELIAL_NUCLEUS_UM[0], min(ENDOTHELIAL_NUCLEUS_UM[1], width_um / 2)
    boost = ENDOTHELIAL_NUCLEUS_BOOST * _fade(pixel_um, 2 * b_um)
    bulge = np.exp(-(np.square((y - 0.3 - 0.4 * cells.b[cell]) * (length_um / a_um))
                     + np.square((x - 0.5) * (width_um / b_um))))
    line_share = np.sqrt(np.pi) * sigma_um * (1.0 / width_um + 1.0 / length_um)  # mean of the junction lines
    mean = (1.0 - line_depth * line_share) * (1.0 + boost * np.pi * a_um * b_um / (length_um * width_um))
    return cells.endothelial_brightness[cell] * (1.0 - line_depth * line) * (1.0 + boost * bulge) / mean


def zebrafish_embryo(seed: int = 1) -> Specimen:
    """A live 48 hpf embryo: EGFP vessels, mCherry fast muscle and yolk autofluorescence."""
    rng = np.random.default_rng(seed)
    body = embryo_body(rng)
    layers = (EmbryoLayer(body, "body", AUTOFLUORESCENCE, TISSUE_PER_UM3),
              EmbryoLayer(body, "notochord", AUTOFLUORESCENCE, TISSUE_PER_UM3),
              EmbryoLayer(body, "eye", AUTOFLUORESCENCE, TISSUE_PER_UM3, side=1),
              EmbryoLayer(body, "eye", AUTOFLUORESCENCE, TISSUE_PER_UM3, side=-1),
              EmbryoLayer(body, "muscle", "mCherry", MUSCLE_MCHERRY_PER_UM3))
    return Specimen(NAME, ellipsoids=_yolk(body), layers=(*layers, vessels(rng, body)), medium=WATER,
                    scattering_length_um=SCATTERING_LENGTH_520NM_UM["zebrafish embryo"])
