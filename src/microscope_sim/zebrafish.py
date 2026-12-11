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
- mylpfa:mCherry: fast-muscle mCherry in the somites (the outer monolayer of
  slow muscle and the skin stay dark), showing the chevrons and myosepta.
- Autofluorescence (presets.YOLK_AUTOFLUORESCENCE, broad): very bright yolk,
  plus a dim autofluorescence of all tissue that shows the eyes (lens darker),
  and the notochord as a darker rod.

Drawing: body, eyes and muscle are EmbryoLayers (exact Z intervals per pixel,
computed from the body profiles); the yolk is two ellipsoids; the vessels are
~150 tubes (specimens.TubeLayer: exact Z intervals, only where a vessel is).

Simplifications: vessels are solid tubes (no separate lumen); the heart is
still and no blood flows; vessels far from the midline (the common cardinal
vein over the yolk, the lateral head vessels and those of the eye) are left
out, which keeps the 10x green view within the browser's memory budget; no
fins, otic vesicle, pigment or ventricles; one tissue autofluorescence level.
"""

from dataclasses import dataclass, replace

import numpy as np

from .presets import WATER, YOLK_AUTOFLUORESCENCE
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
# Vessels (fli1a:EGFP).
VESSEL_EGFP_PER_UM3 = 1500.0  # endothelial EGFP averaged over the vessel's cross-section
ISV_SLOPE = 0.35  # ISVs run medially, where the somite boundary is steeper than at the surface
TAIL_VESSELS_UM = (2400.0, 2780.0)  # caudal artery, vein and plexus: thinner, they end before the tail tip


@dataclass(frozen=True, eq=False)
class EmbryoBody:
    """Body profiles of the embryo: axis height and cross-section, all functions of s.
    Compared by identity (it holds arrays), like worm.WormBody."""

    head_drop_um: float
    tail_drop_um: float
    somite_edges_um: np.ndarray  # (SOMITE_COUNT + 1,) somite boundaries on the axis
    somite_brightness: np.ndarray  # (SOMITE_COUNT,) relative mCherry level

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
        axis_um = self.body.axis_d_um(s_um) if s_um.size else np.zeros(0)
        y_rel_um = y_um - self.offset_um[1]  # = -(axis + d), see EmbryoBody.stage_xy_um
        low_um = -(axis_um.max() if s_um.size else 0.0) - d_range_um[1]
        high_um = -(axis_um.min() if s_um.size else 0.0) - d_range_um[0]
        rows = slice(*np.searchsorted(y_rel_um, (low_um, high_um)))
        d_um = -y_rel_um[rows, None] - axis_um[None, :]
        intervals = {"body": _body_intervals, "notochord": _notochord_intervals, "eye": _eye_intervals,
                     "muscle": _muscle_intervals}[self.kind]
        return rows, cols, intervals(self, np.broadcast_to(s_um, d_um.shape), d_um)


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


def _muscle_intervals(layer: EmbryoLayer, s_um: np.ndarray, d_um: np.ndarray) -> list:
    """Fast muscle on both sides of the notochord and neural tube, under the skin and slow
    muscle: per somite (a chevron), with dark myosepta between somites and along the axis."""
    body = layer.body
    half_height_um = EmbryoBody.profile(HALF_HEIGHT_PROFILE_UM, s_um)
    half_width_um = EmbryoBody.profile(HALF_WIDTH_PROFILE_UM, s_um)
    scaled_um = _half_length_um(1.0, d_um / np.where(half_height_um > 0, half_height_um, 1.0))
    outer_um = np.where(half_height_um > 0, half_width_um * scaled_um, 0.0) - SUPERFICIAL_UM
    inner_um = EmbryoBody.profile(NOTOCHORD_PROFILE_UM, s_um) + MEDIAL_GAP_UM
    u_um = s_um - CHEVRON_SLOPE * np.abs(d_um)  # position along the axis of this point's chevron
    edges_um = body.somite_edges_um
    k = np.clip(np.searchsorted(edges_um, u_um) - 1, 0, len(edges_um) - 2)
    gap_um = np.minimum(u_um - edges_um[k], edges_um[k + 1] - u_um) / np.hypot(1.0, CHEVRON_SLOPE)
    inside = (u_um > edges_um[0]) & (u_um < edges_um[-1]) & (gap_um > MYOSEPTUM_UM / 2)
    inside &= (np.abs(d_um) > MYOSEPTUM_UM / 2) & (outer_um > inner_um)
    density = np.where(inside, layer.density_per_um3 * body.somite_brightness[k], 0.0)
    return [(Z_MID_UM + inner_um, Z_MID_UM + outer_um, density), (Z_MID_UM - outer_um, Z_MID_UM - inner_um, density)]


# --- Building the embryo ----------------------------------------------------

def embryo_body(rng: np.random.Generator) -> EmbryoBody:
    """Axis bends and somites (lengths shrinking towards the tail, boundaries jittered by 5 %)."""
    lengths_um = np.linspace(*SOMITE_LENGTH_UM, SOMITE_COUNT) * rng.uniform(0.95, 1.05, SOMITE_COUNT)
    edges_um = SOMITE_START_UM + np.concatenate(([0.0], np.cumsum(lengths_um)))
    return EmbryoBody(HEAD_DROP_UM * rng.uniform(0.7, 1.3), TAIL_DROP_UM * rng.uniform(0.7, 1.3), edges_um,
                      rng.lognormal(0.0, MUSCLE_LOG_SIGMA, SOMITE_COUNT))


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


def vessels(rng, body: EmbryoBody) -> TubeLayer:
    """All vessels (fli1a:EGFP) as tubes at their own depths (specimens.TubeLayer)."""
    paths, depths, radii = [], [], []
    for path, radius_um in _trunk_vessels(rng, body) + _head_vessels(rng):
        paths.append(np.column_stack(body.stage_xy_um(path[:, 0], path[:, 1])))
        depths.append(Z_MID_UM + path[0, 2])
        radii.append(radius_um)
    return TubeLayer(tuple(paths), np.array(depths), np.array(radii), VESSEL_EGFP_PER_UM3, "EGFP")


def zebrafish_embryo(seed: int = 1) -> Specimen:
    """A live 48 hpf embryo: EGFP vessels, mCherry fast muscle and yolk autofluorescence."""
    rng = np.random.default_rng(seed)
    body = embryo_body(rng)
    layers = (EmbryoLayer(body, "body", AUTOFLUORESCENCE, TISSUE_PER_UM3),
              EmbryoLayer(body, "notochord", AUTOFLUORESCENCE, TISSUE_PER_UM3),
              EmbryoLayer(body, "eye", AUTOFLUORESCENCE, TISSUE_PER_UM3, side=1),
              EmbryoLayer(body, "eye", AUTOFLUORESCENCE, TISSUE_PER_UM3, side=-1),
              EmbryoLayer(body, "muscle", "mCherry", MUSCLE_MCHERRY_PER_UM3))
    return Specimen(NAME, ellipsoids=_yolk(body), layers=(*layers, vessels(rng, body)), medium=WATER)
