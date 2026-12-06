"""Procedural U2OS-like cell cultures with biologically grounded cell-to-cell variation.

Each interphase cell has an irregular, flat body (cytosolic mCherry, a thin
lamella rising over the nucleus), a textured DAPI nucleus with nucleoli and
EGFP-labeled vesicles clustered around the nucleus. Mitotic cells are
rounded up with condensed chromosomes. Geometry uses blobs.Blob.

Population variation (values from typical U2OS cultures):
- Spread area: log-normal, median 1,250 um^2, ~30 % spread
  (1,280 +/- 380 um^2 on glass, bioRxiv 10.1101/2025.09.22.677759);
  aspect ratio 1-3, irregular edges with 0-3 lamellipodia.
- Cell cycle: 50 % G1, 30 % S, 15 % G2, 5 % mitosis. DNA content rises from
  2N to 4N, so nuclear DAPI signal doubles; nuclear area grows ~1.6x and
  thickness ~1.2x (cultured-cell nuclear volume ~280 um^3, BioNumbers 100442).
- Nuclei: 1-4 nucleoli (DAPI-poor), grainy chromatin (+/- 20 %), a few
  brighter heterochromatin foci, slightly brighter rim.
- mCherry (transient transfection): ~30 % of cells do not express; the
  others vary log-normally over ~10-fold. The construct is mostly
  cytoplasmic: inside the nucleus the concentration is only 15-35 % of the
  cytoplasmic one (as for an mCherry fusion with a nuclear export signal or
  a large cytoplasmic partner). In mitosis the nuclear envelope has broken
  down, so the whole rounded cell is evenly filled.
- Vesicles: number proportional to cell area, concentrated near the nucleus
  (endosomes/lysosomes), brightness varies +/- 40 %.
- Mitotic cells: rounded (diameter 16-20 um) with a bright metaphase plate
  seen edge-on (spindle parallel to the glass), or two anaphase plates.
  Simplification: their height is capped at 6.5 um (real: 12-18 um). Every
  extra um of specimen height adds depth planes to every focus image (time
  and memory), and light from higher up would only add haze.
"""

from dataclasses import replace

import numpy as np

from .blobs import Blob
from .specimens import Bead, Ellipsoid, Specimen

PHASE_PROBABILITIES = {"G1": 0.50, "S": 0.30, "G2": 0.15, "M": 0.05}
SPREAD_AREA_MEDIAN_UM2 = 1250.0
SPREAD_AREA_LOG_SIGMA = 0.3
NUCLEUS_AREA_G1_UM2 = 120.0
NUCLEUS_THICKNESS_G1_UM = 2.8
NUCLEUS_BASE_UM = 0.4  # nucleus bottom above the glass (cytoplasm and membrane below)
DAPI_PER_2N = 3.4e6  # DAPI molecules bound to a G1 (2N) nucleus (~15,000 per um^3)
MCHERRY_MEDIAN_PER_UM3 = 1000.0  # ~1.7 uM in expressing cells
MCHERRY_LOG_SIGMA = 0.8  # ~10-fold range between dim and bright expressers
MCHERRY_NON_EXPRESSING = 0.3  # transient transfection: ~30 % of cells stay dark
VESICLE_FLUOROPHORES = 3000.0  # EGFP molecules per vesicle (median)
MITOTIC_HEIGHT_UM = 6.5


NUCLEAR_MCHERRY_RANGE = (0.15, 0.35)  # nuclear / cytoplasmic mCherry concentration
CHROMATIN_TEXTURE = ((0.25, 0.12), (0.6, 0.12), (1.5, 0.08))  # (grain width um, std): DAPI graininess
CYTOPLASM_TEXTURE = ((0.4, 0.08), (1.2, 0.10), (4.0, 0.08))  # organelles exclude the cytosolic dye
MITOTIC_TEXTURE = ((0.6, 0.05), (2.0, 0.05))


def _texture_seed(rng) -> int:
    return int(rng.integers(2**31))


def _harmonics(rng, stds):
    """Outline wobble: (k, amplitude, phase) for k = 2, 3, ... with the given std each."""
    return tuple((k, float(rng.normal(0, s)), float(rng.uniform(0, 2 * np.pi))) for k, s in enumerate(stds, 2))


def _ellipse_axes(area_um2, aspect):
    """Semi-axes (a, b) of an ellipse with this area and a/b ratio."""
    return float(np.sqrt(area_um2 * aspect / np.pi)), float(np.sqrt(area_um2 / (aspect * np.pi)))


def _rotate(dx, dy, angle_deg):
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    return float(c * dx - s * dy), float(s * dx + c * dy)


def _nucleus(rng, center, ploidy, cell_angle_deg):
    """Textured DAPI nucleus; total DAPI proportional to DNA content (2N-4N)."""
    growth = ploidy / 2.0
    area_um2 = NUCLEUS_AREA_G1_UM2 * growth**0.7 * float(rng.lognormal(0, 0.15))
    a, b = _ellipse_axes(area_um2, rng.uniform(1.1, 1.6))
    height_um = NUCLEUS_THICKNESS_G1_UM * growth**0.3
    volume_um3 = 2.0 / 3.0 * np.pi * a * b * height_um  # lens-shaped
    angle = cell_angle_deg + rng.normal(0, 20)
    nucleoli = []
    for _ in range(rng.choice([1, 2, 3, 4], p=[0.2, 0.35, 0.3, 0.15])):
        dx, dy = _rotate(*(rng.uniform(-0.55, 0.55, 2) * (a, b)), angle)
        nucleoli.append((dx, dy, float(rng.uniform(0.6, 1.3)), float(rng.uniform(0.15, 0.35))))
    foci = [(*_rotate(*(rng.uniform(-0.7, 0.7, 2) * (a, b)), angle), float(rng.uniform(0.3, 0.5)),
             float(rng.uniform(1.4, 1.9))) for _ in range(rng.integers(0, 7))]
    return Blob(
        center, (a, b), angle, NUCLEUS_BASE_UM, height_um, DAPI_PER_2N * growth / volume_um3, "DAPI",
        harmonics=_harmonics(rng, (0.03, 0.025, 0.015)), texture=CHROMATIN_TEXTURE, texture_seed=_texture_seed(rng),
        spots=tuple(nucleoli + foci), rim_boost=0.3,
    ), nucleoli


def _mcherry_density(rng):
    """Transient transfection: some cells dark, the rest log-normally distributed."""
    if rng.random() < MCHERRY_NON_EXPRESSING:
        return 0.0
    return MCHERRY_MEDIAN_PER_UM3 * float(rng.lognormal(0, MCHERRY_LOG_SIGMA))


def _interphase_cell(rng, center, phase):
    """(body, nucleus): flat irregular body whose dome peaks over the nucleus."""
    ploidy = {"G1": 2.0, "S": float(rng.uniform(2.0, 4.0)), "G2": 4.0}[phase]
    area_um2 = SPREAD_AREA_MEDIAN_UM2 * float(rng.lognormal(0, SPREAD_AREA_LOG_SIGMA))
    a, b = _ellipse_axes(area_um2, float(np.clip(rng.lognormal(0.45, 0.25), 1.0, 3.0)))
    angle = float(rng.uniform(0, 180))
    lobes = tuple((float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(0.1, 0.4)), float(rng.uniform(0.2, 0.6)))
                  for _ in range(rng.choice(5, p=[0.1, 0.3, 0.3, 0.2, 0.1])))
    offset = _rotate(rng.uniform(-0.25, 0.25) * a, rng.uniform(-0.15, 0.15) * b, angle)
    nucleus, _ = _nucleus(rng, (center[0] + offset[0], center[1] + offset[1]), ploidy, angle)
    body = Blob(
        center, (a, b), angle, 0.0, NUCLEUS_BASE_UM + nucleus.height_um + float(rng.uniform(0.6, 1.2)),
        _mcherry_density(rng), "mCherry", profile="cell",
        harmonics=_harmonics(rng, (0.09, 0.08, 0.06, 0.05, 0.04, 0.03, 0.025, 0.02, 0.015)), lobes=lobes,
        texture=CYTOPLASM_TEXTURE, texture_seed=_texture_seed(rng),
        excluded=nucleus.translated(-center[0], -center[1]),  # relative to the cell center
        excluded_factor=float(rng.uniform(*NUCLEAR_MCHERRY_RANGE)),
        peak_offset_um=offset, peak_width_um=0.9 * float(np.sqrt(np.prod(nucleus.semi_axes_um))),
        lamella_um=float(rng.uniform(0.7, 1.2)),
    )
    return body, nucleus


def _mitotic_cell(rng, center):
    """(body, chromosome plates): rounded cell, metaphase plate or two anaphase plates."""
    radius_um = float(rng.uniform(8.0, 10.0))
    body = Blob(
        center, (radius_um, radius_um * float(rng.uniform(0.92, 1.0))), float(rng.uniform(0, 180)), 0.0,
        MITOTIC_HEIGHT_UM, _mcherry_density(rng), "mCherry",
        harmonics=_harmonics(rng, (0.02, 0.015)), texture=MITOTIC_TEXTURE, texture_seed=_texture_seed(rng),
    )
    spindle_deg = float(rng.uniform(0, 180))
    semi_um = (0.7, float(rng.uniform(4.0, 5.5)), 2.2)  # thin along the spindle, seen edge-on
    separations = [0.0] if rng.random() < 0.7 else [-float(rng.uniform(3, 5)), None]
    if separations[-1] is None:
        separations[-1] = -separations[0]
    per_plate = 2 * DAPI_PER_2N / len(separations)  # 4N, condensed
    density = per_plate / (4.0 / 3.0 * np.pi * np.prod(semi_um))
    plates = [Ellipsoid((center[0] + dx, center[1] + dy, MITOTIC_HEIGHT_UM / 2), semi_um, density, spindle_deg,
                        label="DAPI") for dx, dy in (_rotate(s, 0.0, spindle_deg) for s in separations)]
    return body, plates


def _vesicles(rng, body, nucleus, mean_count):
    """EGFP vesicles inside the body, outside the nucleus, denser close to the nucleus."""
    count = int(rng.poisson(mean_count))
    cx, cy = body.center_um
    xs, ys = [], []
    for _ in range(20):  # batches of random candidates until enough are accepted
        if sum(x.size for x in xs) >= count:
            break
        dx, dy = rng.uniform(-body.max_radius_um, body.max_radius_um, (2, 20 * count + 20))
        keep = body.normalized_radius(dx, dy) < 0.95
        if nucleus is not None:
            rho_n = nucleus.normalized_radius(cx + dx - nucleus.center_um[0], cy + dy - nucleus.center_um[1])
            spacing_um = (rho_n - 1.0) * float(np.sqrt(np.prod(nucleus.semi_axes_um)))
            keep &= (rho_n >= 1.05) & (rng.random(dx.size) < np.exp(-spacing_um / 6.0))
        xs.append(dx[keep])
        ys.append(dy[keep])
    dx, dy = np.concatenate(xs)[:count], np.concatenate(ys)[:count]
    _, top_um = body.column_um(dx, dy, body.normalized_radius(dx, dy))
    z_um = rng.uniform(0.15, np.maximum(0.2, top_um - 0.1))
    amounts = VESICLE_FLUOROPHORES * rng.lognormal(0, 0.4, dx.size)
    return [Bead((float(cx + x), float(cy + y), float(z)), float(a), "EGFP")
            for x, y, z, a in zip(dx, dy, z_um, amounts)]


def _make_cell(rng, phase):
    """(body, nucleus or None, extra ellipsoids) of one cell centered at the origin."""
    if phase == "M":
        body, plates = _mitotic_cell(rng, (0.0, 0.0))
        return body, None, plates
    body, nucleus = _interphase_cell(rng, (0.0, 0.0), phase)
    return body, nucleus, []


def _find_place(rng, occupied, mask, attempts=150, max_overlap=0.03):
    """Random grid position (row, col) where the mask overlaps occupied pixels by <= max_overlap, or None."""
    n, r = occupied.shape[0], mask.shape[0] // 2
    for _ in range(attempts):
        row, col = (int(v) for v in rng.integers(0, n, 2))
        r0, c0 = max(0, row - r), max(0, col - r)
        r1, c1 = min(n, row + r + 1), min(n, col + r + 1)
        part = mask[r0 - row + r:r1 - row + r, c0 - col + r:c1 - col + r]
        if part.any() and occupied[r0:r1, c0:c1][part].mean() <= max_overlap:
            occupied[r0:r1, c0:c1] |= part
            return row, col
    return None


def cell_culture(
    seed: int, field_um: float = 450.0, confluency: float = 0.5, vesicles_per_cell: int = 40
) -> Specimen:
    """U2OS-like culture covering about `confluency` of a square region `field_um`
    wide, centered on the stage (larger than the 10x field of view, so every
    objective sees a populated field). Cells touch but do not overlap (< 3 %).

    Each cell is created first (phase, shape) and then placed, so small
    mitotic cells are not favored when the dish fills up.
    """
    rng = np.random.default_rng(seed)
    step_um = 1.0
    grid_um = np.arange(-field_um / 2, field_um / 2 + step_um / 2, step_um)
    occupied = np.zeros((grid_um.size, grid_um.size), dtype=bool)
    blobs, ellipsoids, beads, failures = [], [], [], 0
    phases, weights = list(PHASE_PROBABILITIES), list(PHASE_PROBABILITIES.values())
    while occupied.mean() < confluency and failures < 30:
        phase = str(rng.choice(phases, p=weights))
        body, nucleus, plates = _make_cell(rng, phase)
        r = int(np.ceil(body.max_radius_um / step_um))
        offsets_um = np.arange(-r, r + 1) * step_um
        dx, dy = np.meshgrid(offsets_um, offsets_um)
        place = _find_place(rng, occupied, body.normalized_radius(dx, dy) < 1.0)
        if place is None:
            failures += 1
            continue
        x_um, y_um = float(grid_um[place[1]]), float(grid_um[place[0]])
        body = body.translated(x_um, y_um)
        nucleus = nucleus.translated(x_um, y_um) if nucleus is not None else None
        area_fraction = np.prod(body.semi_axes_um) * np.pi / SPREAD_AREA_MEDIAN_UM2
        beads += _vesicles(rng, body, nucleus, vesicles_per_cell * (0.6 if nucleus is None else area_fraction))
        blobs += [b for b in (body, nucleus) if b is not None and b.density_per_um3 > 0]
        ellipsoids += [replace(e, center_um=(e.center_um[0] + x_um, e.center_um[1] + y_um, e.center_um[2]))
                       for e in plates]
    return Specimen(name="Cell culture", beads=tuple(beads), ellipsoids=tuple(ellipsoids), blobs=tuple(blobs))


def cultured_cell(seed: int, n_vesicles: int = 40) -> Specimen:
    """A single interphase (G1) U2OS-like cell centered on the stage."""
    rng = np.random.default_rng(seed)
    body, nucleus = _interphase_cell(rng, (0.0, 0.0), "G1")
    if body.density_per_um3 == 0:  # always show a single demo cell
        body = replace(body, density_per_um3=MCHERRY_MEDIAN_PER_UM3)
    beads = _vesicles(rng, body, nucleus, n_vesicles)
    return Specimen(name="Cultured cell", beads=tuple(beads), blobs=(body, nucleus))
