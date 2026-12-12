"""Phototoxicity: living cells harmed by the light used to image them.

Physical model
--------------
Excitation light is absorbed not only by the fluorophores but also by
molecules in the cell (flavins, porphyrins, and DNA-bound dyes such as
Hoechst) that pass the energy to oxygen, making reactive oxygen species.
The harm grows with the *light dose* (J/cm^2 = irradiance x time) and
depends strongly on wavelength: per joule, 405 nm is ~40x as harmful as
488 nm, and 561 / 640 nm are 30-100x gentler (presets.py). Doses are
combined as one "488 nm equivalent" dose:

    D = sum over laser lines [ w(lambda) x irradiance(lambda) x time ]

with w x1.5 at 405 nm for Hoechst-stained cells (photosensitization).

Like bleaching, the dose follows the round Gaussian beam (illumination.py),
which reaches beyond the camera field: neighbouring cells get light too.
Each cell's dose is read at its center.

Visible stress follows in order of dose: mitochondria fragment above
~60 J/cm^2, the plasma membrane blebs above ~600 J/cm^2. A sign does not
appear at once: from the moment its threshold dose is reached, it develops
over PHOTOTOXIC_ONSET_S (~1 min), also in the dark. Damage is permanent.

What the student sees
---------------------
- Mitochondrial fragmentation (fission): each tubule falls apart into short
  rods (0.5-1.5 um) and swollen round puncta with gaps between them. The
  fragments drift apart a little (0.1-0.4 um), turn slightly and vary in
  brightness; the cell's total mCherry stays the same.
- Blebbing: 4-8 bulges of plasma membrane, each 2-4 overlapping rounded
  lobes reaching 2-4 um beyond the cell outline, filled with cytosol
  (EGFP), as when the cortex detaches from the membrane. They are flat
  domes about as thick as the thin cell edge, and cytosol is only added
  where the cell is not already, so a bleb is as bright as the cytoplasm
  next to it and joins the cell without a seam.
The changes are rendered through the same optics as the rest of the cell
(same PSF and focus), as they are added to the specimen before imaging.
Both grow in DAMAGE_STEPS steps; the changes are added on top of the
healthy specimen as a small signed point cloud (stress_changes), so the
slow parts of the image (cell bodies, optics) are not recomputed.

Assumptions and limits
----------------------
- Damage depends on total dose only (no repair, no dependence on how fast
  it was delivered). Real cells repair some damage at low dose rates, so
  slow imaging is somewhat safer than this model predicts.
- Thresholds are typical values; real cells vary from cell to cell.
"""

import numpy as np

from .bleaching import BleachMap
from .blobs import Blob
from .presets import (
    BLEBBING_DOSE_J_PER_CM2, HOECHST_405_SENSITIZATION, HOECHST_SENSITIZATION_BELOW_NM, MITO_FRAGMENTATION_DOSE_J_PER_CM2,
    PHOTOTOXIC_ONSET_S, PHOTOTOXIC_WEIGHT_PER_LINE,
)

from .specimens import LivingCell, PointCloud

# Stress signs in order of dose; columns of PhototoxicityTracker.progress().
SIGNS = ("mito_fragmentation", "blebbing")
THRESHOLDS_J_PER_CM2 = np.array([MITO_FRAGMENTATION_DOSE_J_PER_CM2, BLEBBING_DOSE_J_PER_CM2])


def phototoxic_weight(wavelength_nm, hoechst_stained: bool):
    """Harm per J/cm^2 at this wavelength (a number or an array), relative to 488 nm: the measured
    line weights (presets.PHOTOTOXIC_WEIGHT_PER_LINE), interpolated log-linearly in between and
    constant beyond; x1.5 below 430 nm in Hoechst-stained cells (photosensitization)."""
    anchors_nm = np.array(sorted(PHOTOTOXIC_WEIGHT_PER_LINE))
    log_weights = np.log([PHOTOTOXIC_WEIGHT_PER_LINE[nm] for nm in anchors_nm])
    weight = np.exp(np.interp(wavelength_nm, anchors_nm, log_weights))
    if hoechst_stained:
        weight = np.where(np.asarray(wavelength_nm) < HOECHST_SENSITIZATION_BELOW_NM,
                          weight * HOECHST_405_SENSITIZATION, weight)
    return float(weight) if np.ndim(weight) == 0 else weight


def crossing_times_s(dose_before, dose_after, thresholds, start_s, seconds):
    """Time each dose crossed each threshold during [start, start + seconds] (NaN: not crossed).

    The dose rises linearly in the interval, so the crossing is interpolated.
    Returns an (n_cells, n_thresholds) array.
    """
    before, after = dose_before[:, None], dose_after[:, None]
    crossed = (before < thresholds) & (after >= thresholds)
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = np.clip((thresholds - before) / (after - before), 0.0, 1.0)
    return np.where(crossed, start_s + fraction * seconds, np.nan)


class PhototoxicityTracker:
    """Light dose and stress of every living cell in one specimen.

    `dose_map` holds the 488 nm equivalent dose (J/cm^2) over the stage;
    `clock_s` is the sample's own time (light and dark), advanced by advance().
    """

    def __init__(self, cell_centers_um: np.ndarray, half_extent_um: float) -> None:
        self.cell_centers_um = np.asarray(cell_centers_um, dtype=float).reshape(-1, 2)
        self.dose_map = BleachMap(half_extent_um)
        self.clock_s = 0.0
        self.threshold_time_s = np.full((len(self.cell_centers_um), len(SIGNS)), np.nan)

    def cell_doses_j_per_cm2(self) -> np.ndarray:
        """488 nm equivalent dose each cell has received (at its center)."""
        return self.dose_map.values_at(self.cell_centers_um).astype(float)

    def advance(self, seconds: float, dose_before: np.ndarray | None = None) -> None:
        """Let `seconds` pass. If light was added in that time, pass the doses from before it,
        so that threshold crossings are timed within the interval."""
        if dose_before is not None:
            times_s = crossing_times_s(dose_before, self.cell_doses_j_per_cm2(), THRESHOLDS_J_PER_CM2,
                                       self.clock_s, seconds)
            new = np.isnan(self.threshold_time_s) & ~np.isnan(times_s)
            self.threshold_time_s[new] = times_s[new]
        self.clock_s += seconds

    def progress(self) -> np.ndarray:
        """(n_cells, len(SIGNS)): how far each sign has developed, 0 (none) to 1 (full)."""
        elapsed_s = self.clock_s - self.threshold_time_s
        return np.nan_to_num(np.clip(elapsed_s / PHOTOTOXIC_ONSET_S, 0.0, 1.0), nan=0.0)


# --- Visible stress signs ----------------------------------------------------

DAMAGE_STEPS = 4  # signs grow in quarter steps: each step re-renders a little of the image
STRESS_REFRESH_S = 3.0  # at most one image update per 3 s of sample time

FRAGMENT_POINTS = (8, 19)  # piece length before fission, in points 0.1 um apart: 0.8-1.8 um
PUNCTA_FRACTION = 0.4  # share of pieces that round up into swollen puncta
PUNCTA_KEEP, ROD_KEEP = 0.15, (0.6, 0.85)  # fraction of its length a piece keeps
SWELLING_UM = {True: 0.12, False: 0.04}  # spread of a punctum / rod around its axis
FRAGMENT_SHIFT_UM = (0.1, 0.4)
FRAGMENT_TURN_DEG = 25.0
FRAGMENT_BRIGHTNESS_LOG_SIGMA = 0.35

BLEB_COUNT = (4, 9)  # blebs per cell (upper bound excluded)
BLEB_REACH_UM = (2.0, 4.0)  # how far a bleb bulges beyond the cell outline
# Dome height relative to the cell's own thickness 1.5 um inside the outline
# (cells thin out toward the edge, to ~0.4 um): a bleb continues the edge's brightness.
BLEB_HEIGHT_PER_EDGE = 1.3
BLEB_ROOT_INSIDE_UM = 1.5  # blebs grow from here: the cell fades out over its last ~1.5 um
BLEB_HEIGHT_RANGE_UM = (0.3, 1.2)
BLEB_GRID_UM = 0.1  # spacing of the bleb's columns (one point each, at mid-height): finer than any pixel


def _pieces(rng, positions_um: np.ndarray) -> np.ndarray:
    """Piece index of every point: tubules (consecutive points ~0.1 um apart) cut at random."""
    n = len(positions_um)
    starts = np.zeros(n, dtype=bool)
    starts[0] = True
    starts[1:] = np.linalg.norm(np.diff(positions_um, axis=0), axis=1) > 0.15  # next tubule
    cuts = np.cumsum(rng.integers(*FRAGMENT_POINTS, size=n // FRAGMENT_POINTS[0] + 1))
    starts[cuts[cuts < n]] = True
    return np.cumsum(starts) - 1


def fragmented(positions_um: np.ndarray, amounts: np.ndarray, progress: float, seed: int):
    """(positions, amounts) of mitochondrial points after fission (`progress` 0-1).

    Each piece shrinks toward its center (rods keep 60-85 % of their length,
    puncta 15 %), swells (points spread around it), turns, drifts and gets a
    brightness factor; all changes scale with progress. Amounts are
    rescaled so the total is conserved.
    """
    if len(positions_um) == 0 or progress <= 0.0:
        return positions_um, amounts
    rng = np.random.default_rng(seed)
    piece = _pieces(rng, positions_um)
    n_pieces = piece[-1] + 1
    counts = np.bincount(piece)
    centers_um = np.column_stack([np.bincount(piece, positions_um[:, i]) / counts for i in range(3)])
    punctum = rng.random(n_pieces) < PUNCTA_FRACTION
    keep = np.where(punctum, PUNCTA_KEEP, rng.uniform(*ROD_KEEP, n_pieces))
    turn = np.radians(rng.normal(0.0, FRAGMENT_TURN_DEG, n_pieces)) * progress
    drift_angle = rng.uniform(0, 2 * np.pi, n_pieces)
    drift_um = rng.uniform(*FRAGMENT_SHIFT_UM, n_pieces) * progress
    brightness = 1.0 + (rng.lognormal(0.0, FRAGMENT_BRIGHTNESS_LOG_SIGMA, n_pieces) - 1.0) * progress
    swell_um = np.where(punctum, SWELLING_UM[True], SWELLING_UM[False])[piece] * progress

    rel = (positions_um - centers_um[piece]) * (1.0 - (1.0 - keep[piece]) * progress)[:, None]
    c, s = np.cos(turn[piece]), np.sin(turn[piece])
    rel[:, 0], rel[:, 1] = c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]
    drift = np.column_stack((np.cos(drift_angle) * drift_um, np.sin(drift_angle) * drift_um, np.zeros(n_pieces)))
    moved_um = centers_um[piece] + rel + drift[piece] + rng.normal(0.0, 1.0, rel.shape) * swell_um[:, None]
    moved_um[:, 2] = np.maximum(moved_um[:, 2], 0.05)  # stay above the glass
    new_amounts = amounts * brightness[piece]
    return moved_um, new_amounts * (amounts.sum() / new_amounts.sum())


def _bleb_lobes(rng, root_xy_um, outward, tangent, reach_um):
    """(centers (k, 2), radii (k,)) of 2-4 overlapping lobes of one bleb.

    The main lobe reaches `reach_um` outward from its root inside the cell
    edge and covers the root (radius > reach / 2), so the bleb grows out of
    the cell; smaller side lobes make the outline irregular.
    """
    main_um = reach_um * rng.uniform(0.6, 0.8)
    centers = [root_xy_um + outward * (reach_um - main_um)]
    radii = [main_um]
    for _ in range(int(rng.integers(1, 4))):
        radius_um = main_um * rng.uniform(0.5, 0.8)
        side = rng.choice([-1.0, 1.0]) * main_um * rng.uniform(0.6, 1.0)
        centers.append(centers[0] + tangent * side - outward * radius_um * rng.uniform(0.0, 0.5))
        radii.append(radius_um)
    return np.array(centers), np.array(radii)


def _dome_columns(rng, body: Blob, centers_um, radii_um, height_um):
    """(positions, thickness) of the columns of flat domes (height * sqrt(1 - (d / r)^2)
    over each lobe, union of lobes) on a BLEB_GRID_UM grid, jittered within each cell.

    Only the part above the cell's own cytoplasm counts (no double counting).
    Each column is one point at mid-height: the domes are thinner than the
    depth of field, so how material is spread within a column is not seen.
    """
    low, high = (centers_um - radii_um[:, None]).min(axis=0), (centers_um + radii_um[:, None]).max(axis=0)
    xs, ys = (np.arange(lo, hi, BLEB_GRID_UM) + BLEB_GRID_UM / 2 for lo, hi in zip(low, high))
    x, y = (a.ravel() + rng.uniform(-BLEB_GRID_UM / 2, BLEB_GRID_UM / 2, a.size) for a in np.meshgrid(xs, ys))
    d2 = ((x[:, None] - centers_um[:, 0]) ** 2 + (y[:, None] - centers_um[:, 1]) ** 2) / radii_um**2
    top_um = height_um * np.sqrt(np.clip(1.0 - d2, 0.0, None)).max(axis=1)
    dx, dy = x - body.center_um[0], y - body.center_um[1]
    _, cell_top_um = body.column_um(dx, dy, body.normalized_radius(dx, dy))
    thickness_um = top_um - np.maximum(cell_top_um, 0.0)
    keep = thickness_um > 0.0
    z_um = (top_um + np.maximum(cell_top_um, 0.0))[keep] / 2
    return np.column_stack((x[keep], y[keep], z_um)), thickness_um[keep]


def bleb_points(body: Blob, progress: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(positions, EGFP molecules) of the blebs of one cell (`progress` 0-1).

    Blebs are spread around the cell (even spacing with jitter); each grows
    from the outline with progress and is filled with the cell's cytosol.
    """
    rng = np.random.default_rng(seed)
    count = int(rng.integers(*BLEB_COUNT))
    angles = rng.uniform(0, 2 * np.pi) + 2 * np.pi * (np.arange(count) + rng.uniform(-0.3, 0.3, count)) / count
    reach_um = rng.uniform(*BLEB_REACH_UM, count) * progress
    root_um = 1.0 / body.normalized_radius(np.cos(angles), np.sin(angles)) - BLEB_ROOT_INSIDE_UM  # rho ~ distance
    inner_dx, inner_dy = root_um * np.cos(angles), root_um * np.sin(angles)
    bottom_um, top_um = body.column_um(inner_dx, inner_dy, body.normalized_radius(inner_dx, inner_dy))
    height_um = np.clip(BLEB_HEIGHT_PER_EDGE * (top_um - bottom_um), *BLEB_HEIGHT_RANGE_UM) * np.sqrt(progress)
    parts = []
    for angle, reach, height, root in zip(angles, reach_um, height_um, root_um):
        outward, tangent = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
        centers_um, radii_um = _bleb_lobes(rng, np.array(body.center_um) + root * outward, outward, tangent,
                                           reach + BLEB_ROOT_INSIDE_UM * progress)
        if reach >= BLEB_GRID_UM:
            parts.append(_dome_columns(rng, body, centers_um, radii_um, height))
    if not parts:
        return np.zeros((0, 3)), np.zeros(0)
    positions = np.concatenate([p for p, _ in parts])
    return positions, body.density_per_um3 * BLEB_GRID_UM**2 * np.concatenate([t for _, t in parts])


def stress_changes(cells: tuple[LivingCell, ...], mitochondria: PointCloud, levels: np.ndarray,
                   body_label: str = "EGFP") -> dict[str, PointCloud]:
    """What the stress signs add to the healthy specimen, per dye: {label: signed point cloud}.

    `levels`: (n_cells, len(SIGNS)) progress of each sign. Fission moves
    mitochondrial points: the cloud removes them (negative amounts) where they
    were and adds them where they are now. Blebs only add cytosol.
    """
    moved, bleb = [], []
    for index, (cell, (fragmentation, blebbing)) in enumerate(zip(cells, levels)):
        if fragmentation > 0:
            start, stop = cell.mito_points
            old_um, amounts = mitochondria.positions_um[start:stop], mitochondria.fluorophores[start:stop]
            moved += [(old_um, -amounts), fragmented(old_um, amounts, fragmentation, seed=index)]
        if blebbing > 0:
            bleb.append(bleb_points(cell.body, blebbing, seed=index))
    changes = {}
    for label, parts in ((mitochondria.label, moved), (body_label, bleb)):
        if parts:
            changes[label] = PointCloud(np.concatenate([p for p, _ in parts]),
                                        np.concatenate([a for _, a in parts]), label)
    return changes
