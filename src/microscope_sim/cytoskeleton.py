"""Fixed U2OS-like cells stained for the cytoskeleton: DAPI, phalloidin and anti-tubulin.

A classic three-color immunofluorescence sample. Same cells as cells.py
(interphase only), with:

- DAPI: the textured nucleus of cells.py.
- Microtubules (anti-alpha-tubulin + Alexa 647 secondary): 150-250 per cell,
  growing from a centrosome beside the nucleus (starting points spread over
  ~1 um, the pericentriolar material). They curve gently
  (persistence length ~30 um at this scale), pass over the nucleus (between
  its top and the cell's top membrane), turn to run along the cell edge for
  1-4 um and stop there.
  ~400 dyes per um (13 protofilaments x 125 tubulin dimers/um, partly
  labeled by antibodies with ~3-6 dyes each); +/- 20 % between cells.
- Actin (phalloidin-Alexa 488): 10-40 straight ventral stress fibres per cell
  near the glass (z 0.2-0.4 um), roughly along the cell's long axis and
  ending short of the edge (focal adhesions). A bundle of 10-30 filaments
  (370 actin subunits/um each, phalloidin on part of them) gives
  ~2,000-5,500 dyes per um. 0-4 thinner perinuclear "cap" fibres arch over
  the nucleus. A diffuse cortex (actin under the whole membrane) fills the
  cell, brighter at the edge (lamellipodia) and nearly absent from the nucleus.

Real filaments are ~25 nm (microtubules) and ~7 nm (single actin filaments)
thick: far below the resolution of any light microscope. Each looks as wide
as the PSF (~0.2-0.3 um at high NA), so they are stored as lines
(specimens.Filaments), not as volumes.
"""

from dataclasses import replace

import numpy as np

from .cells import (
    DAPI_PER_2N, PHASE_PROBABILITIES, SPREAD_AREA_MEDIAN_UM2, _cell_matter, _interphase_cell, _placed_cells,
)
from .presets import PBS
from .specimens import Filaments, Specimen

TUBULIN_LABEL, ACTIN_LABEL = "Alexa 647", "Alexa 488"
MT_PER_CELL_RANGE = (150, 250)
MT_STEP_UM = 0.5  # vertex spacing along a microtubule
MT_PERSISTENCE_UM = 30.0  # turn std per step: sqrt(step / persistence)
MT_EDGE_RHO, MT_STOP_RHO = 0.9, 0.97  # turn along the edge here; never go beyond
MT_EDGE_RUN_UM = (1.0, 4.0)
MT_CENTROSOME_SPREAD_UM = 0.4  # microtubules nucleate all over the ~1 um pericentriolar material
MT_CENTROSOME_HEIGHT = 0.5  # centrosome: halfway up the cytoplasm
MT_HEIGHT_BLEND_UM = 3.0  # each microtubule settles at its own height over this distance
MT_DYES_PER_UM = 400.0
CELL_DYE_LOG_SIGMA = 0.2  # staining varies a little from cell to cell
STRESS_FIBRES_PER_CELL = (10, 40)
STRESS_FIBRE_END_RHO = 0.85
STRESS_FIBRE_DYES_PER_UM = (2000.0, 5500.0)
CAP_FIBRES_MAX = 4
CAP_FIBRE_DYES_PER_UM = 1000.0
CORTICAL_ACTIN_PER_UM3 = 2000.0
CORTEX_RIM_BOOST = 4.0  # lamellipodia: dense actin meshwork at the cell edge
CORTEX_TEXTURE = ((0.3, 0.15), (1.0, 0.10))
NUCLEAR_ACTIN_FACTOR = 0.1


def _cortex_density(rng):
    return CORTICAL_ACTIN_PER_UM3 * float(rng.lognormal(0, CELL_DYE_LOG_SIGMA))


CYTOSKELETON_LABELS = {"body": (ACTIN_LABEL, _cortex_density, (NUCLEAR_ACTIN_FACTOR, NUCLEAR_ACTIN_FACTOR)),
                       "nucleus": ("DAPI", DAPI_PER_2N)}


class _Outlines:
    """Normalized radius (blobs.Blob.normalized_radius) of many blobs at once.

    Each outline's radius is tabulated over 720 angles, so one lookup serves
    points of all cells in a single array operation.
    """

    def __init__(self, blobs, n_angles: int = 720):
        self.center = np.array([b.center_um for b in blobs], dtype=float).reshape(-1, 2)
        self.axes = np.array([b.semi_axes_um for b in blobs], dtype=float).reshape(-1, 2)
        angle = np.radians([b.angle_deg for b in blobs])
        self.cos, self.sin = np.cos(angle), np.sin(angle)
        phi = 2 * np.pi * np.arange(n_angles) / n_angles
        self.edge = np.array([1.0 / b.normalized_radius(  # unit ellipse radius -> 1 / edge
            a * np.cos(phi) * c - bb * np.sin(phi) * s, a * np.cos(phi) * s + bb * np.sin(phi) * c)
            for b, (a, bb), c, s in zip(blobs, self.axes, self.cos, self.sin)]).reshape(len(blobs), n_angles)

    def rho(self, i, x_um, y_um):
        """Normalized radius of points (x, y) (stage um) relative to outline i (an index array)."""
        dx, dy = x_um - self.center[i, 0], y_um - self.center[i, 1]
        u = (self.cos[i] * dx + self.sin[i] * dy) / self.axes[i, 0]
        v = (-self.sin[i] * dx + self.cos[i] * dy) / self.axes[i, 1]
        position = np.arctan2(v, u) % (2 * np.pi) * self.edge.shape[1] / (2 * np.pi)
        k = np.floor(position).astype(np.intp)
        t = position - k
        edge = (1 - t) * self.edge[i, k % self.edge.shape[1]] + t * self.edge[i, (k + 1) % self.edge.shape[1]]
        return np.hypot(u, v) / edge

    def gradient(self, i, x_um, y_um, step_um: float = 0.2):
        """Unit vectors (gx, gy) along which rho increases (outward), by finite differences."""
        rho = self.rho(i, x_um, y_um)
        gx, gy = self.rho(i, x_um + step_um, y_um) - rho, self.rho(i, x_um, y_um + step_um) - rho
        norm = np.maximum(np.hypot(gx, gy), 1e-12)
        return gx / norm, gy / norm


def _tangent_heading(gx, gy, heading, push):
    """Heading along an outline (perpendicular to its gradient g), on the side closest to the
    current heading, tilted by `push` along g (positive: outward)."""
    tx, ty = -gy, gx
    flip = np.where(tx * np.cos(heading) + ty * np.sin(heading) < 0, -1.0, 1.0)
    return np.arctan2(flip * ty + push * gy, flip * tx + push * gx)


def _centrosomes(rng, bodies, nuclei):
    """(x, y) of each cell's centrosome: beside the nucleus, toward the cell interior."""
    xy = np.empty((len(bodies), 2))
    for i, (body, nucleus) in enumerate(zip(bodies, nuclei)):
        angle = rng.uniform(0, 2 * np.pi)
        ux, uy = np.cos(angle), np.sin(angle)
        distance_um = 1.25 / float(nucleus.normalized_radius(ux, uy))  # rho_n = 1.25 in that direction
        xy[i] = nucleus.center_um[0] + distance_um * ux, nucleus.center_um[1] + distance_um * uy
    return xy


class _Growth:
    """State of all growing microtubules of all cells (one array entry per microtubule)."""

    def __init__(self, rng, cell, start_xy, max_length_um):
        self.rng, self.cell = rng, cell
        self.x, self.y = start_xy[:, 0].copy(), start_xy[:, 1].copy()
        self.heading = rng.uniform(0, 2 * np.pi, cell.size)
        self.length_um, self.max_length_um = np.zeros(cell.size), max_length_um
        self.edge_left_um = np.full(cell.size, np.inf)  # set when the microtubule reaches the edge
        self.active = np.ones(cell.size, dtype=bool)


def _grow_step(g: _Growth, bodies: _Outlines) -> np.ndarray:
    """Advance every active microtubule by MT_STEP_UM; return the indices that moved."""
    a = np.flatnonzero(g.active)
    c, x, y = g.cell[a], g.x[a], g.y[a]
    heading = g.heading[a] + g.rng.normal(0.0, np.sqrt(MT_STEP_UM / MT_PERSISTENCE_UM), a.size)
    on_edge = np.isfinite(g.edge_left_um[a])
    if on_edge.any():  # follow the outline, pulled back toward rho = MT_EDGE_RHO
        gx, gy = bodies.gradient(c[on_edge], x[on_edge], y[on_edge])
        push = -4.0 * (bodies.rho(c[on_edge], x[on_edge], y[on_edge]) - MT_EDGE_RHO)
        heading[on_edge] = _tangent_heading(gx, gy, heading[on_edge], push)
    nx, ny = x + MT_STEP_UM * np.cos(heading), y + MT_STEP_UM * np.sin(heading)
    rho = bodies.rho(c, nx, ny)
    reaches_edge = (rho >= MT_EDGE_RHO) & ~on_edge
    g.edge_left_um[a[reaches_edge]] = g.rng.uniform(*MT_EDGE_RUN_UM, reaches_edge.sum())
    moved = rho < MT_STOP_RHO
    g.active[a[~moved]] = False
    a = a[moved]
    g.x[a], g.y[a], g.heading[a] = nx[moved], ny[moved], heading[moved]
    g.length_um[a] += MT_STEP_UM
    g.edge_left_um[a] -= np.where(np.isfinite(g.edge_left_um[a]), MT_STEP_UM, 0.0)
    g.active[a[(g.length_um[a] >= g.max_length_um[a]) | (g.edge_left_um[a] <= 0)]] = False
    return a


def _microtubule_paths(rng, bodies, nuclei):
    """(microtubule index, cell index, x, y) of every vertex, ordered along each microtubule."""
    areas_um2 = np.array([np.pi * np.prod(b.semi_axes_um) for b in bodies])
    counts = np.clip(np.rint(200 * areas_um2 / SPREAD_AREA_MEDIAN_UM2), *MT_PER_CELL_RANGE).astype(np.intp)
    cell = np.repeat(np.arange(len(bodies)), counts)
    reach_um = np.array([max(b.semi_axes_um) for b in bodies])[cell]
    start_xy = _centrosomes(rng, bodies, nuclei)[cell] + rng.normal(0, MT_CENTROSOME_SPREAD_UM, (cell.size, 2))
    growth = _Growth(rng, cell, start_xy, reach_um * rng.uniform(0.4, 1.6, cell.size))
    body_outlines = _Outlines(bodies)
    ids, xs, ys = [np.arange(cell.size)], [start_xy[:, 0]], [start_xy[:, 1]]
    while growth.active.any():
        moved = _grow_step(growth, body_outlines)
        ids.append(moved)
        xs.append(growth.x[moved])
        ys.append(growth.y[moved])
    ids = np.concatenate(ids)
    order = np.argsort(ids, kind="stable")  # steps were appended in order
    return ids[order], cell[ids[order]], np.concatenate(xs)[order], np.concatenate(ys)[order]


def _microtubules(rng, bodies, nuclei) -> Filaments:
    """All cells' microtubules. Each runs at a fraction of the local cytoplasm height (from the
    glass, or from just above the nucleus, up to the top membrane): MT_CENTROSOME_HEIGHT at
    the centrosome, settling smoothly to its own random fraction within a few um."""
    mt, cell, x, y = _microtubule_paths(rng, bodies, nuclei)
    counts = np.bincount(mt, minlength=mt.max(initial=-1) + 1)
    keep_mt = counts >= 2  # a microtubule that never grew is dropped
    keep = keep_mt[mt]
    mt, cell, x, y, counts = mt[keep], cell[keep], x[keep], y[keep], counts[keep_mt]
    first = np.concatenate(([0], np.cumsum(counts)))
    along_um = MT_STEP_UM * (np.arange(mt.size) - np.repeat(first[:-1], counts))
    blend = 1.0 - np.exp(-along_um / MT_HEIGHT_BLEND_UM)
    fraction = MT_CENTROSOME_HEIGHT + blend * (rng.uniform(0.3, 0.7, keep_mt.size)[mt] - MT_CENTROSOME_HEIGHT)
    z = np.empty_like(x)
    for i, (body, nucleus) in enumerate(zip(bodies, nuclei)):
        here = cell == i
        dx, dy = x[here] - body.center_um[0], y[here] - body.center_um[1]
        bottom_um, top_um = body.column_um(dx, dy, body.normalized_radius(dx, dy))
        nx, ny = x[here] - nucleus.center_um[0], y[here] - nucleus.center_um[1]
        rho_n = nucleus.normalized_radius(nx, ny)
        bottom_um = np.where(rho_n < 1, nucleus.column_um(nx, ny, rho_n)[1] + 0.1, bottom_um)
        z[here] = np.maximum(bottom_um + fraction[here] * (top_um - bottom_um), 0.1)
    cell_dyes = MT_DYES_PER_UM * rng.lognormal(0, CELL_DYE_LOG_SIGMA, len(bodies))
    return Filaments(np.column_stack((x, y, z)).astype(np.float32), first,
                     cell_dyes[cell[first[:-1]]].astype(np.float32), TUBULIN_LABEL)


def _straight_runs(blob, start_xy, angle, max_rho, step_um=0.5):
    """(t_from, t_to): extent (um, along `angle` from start_xy) of straight lines that stay
    where the blob's rho < max_rho, sampled every step_um (the run around the start point)."""
    m = int(np.ceil(2 * blob.max_radius_um / step_um))
    t_um = step_um * np.arange(-m, m + 1)
    px = start_xy[:, :1] + t_um * np.cos(angle)[:, None] - blob.center_um[0]
    py = start_xy[:, 1:] + t_um * np.sin(angle)[:, None] - blob.center_um[1]
    outside = blob.normalized_radius(px, py) >= max_rho
    last_before = np.where(outside[:, :m], np.arange(m), -1).max(axis=1)
    first_after = np.where(outside[:, m:], np.arange(m, t_um.size), t_um.size).min(axis=1)
    return t_um[last_before + 1], t_um[first_after - 1]


def _to_stage(blob, local_um):
    """Rotate (n, 2) offsets from the blob's own frame to the stage and add its center."""
    c, s = np.cos(np.radians(blob.angle_deg)), np.sin(np.radians(blob.angle_deg))
    return np.column_stack((c * local_um[:, 0] - s * local_um[:, 1], s * local_um[:, 0] + c * local_um[:, 1]))         + blob.center_um


def _stress_fibres(rng, body, nucleus):
    """(vertices, dyes per um) of one cell's straight ventral stress fibres and arched cap fibres."""
    n = int(np.clip(rng.poisson(25 * np.pi * np.prod(body.semi_axes_um) / SPREAD_AREA_MEDIAN_UM2),
                    *STRESS_FIBRES_PER_CELL))
    angle = np.radians(body.angle_deg + rng.uniform(-20, 20, n))
    start = _to_stage(body, rng.uniform(-0.6, 0.6, (n, 2)) * body.semi_axes_um)
    t_from, t_to = _straight_runs(body, start, angle, STRESS_FIBRE_END_RHO)
    lines = []
    for s, ang, t0, t1, z in zip(start, angle, t_from, t_to, rng.uniform(0.2, 0.4, n)):
        if t1 - t0 >= 3.0:  # a fibre needs room; short ones are dropped
            ends = s + np.outer((t0, t1), (np.cos(ang), np.sin(ang)))
            lines.append((np.column_stack((ends, (z, z))), float(rng.uniform(*STRESS_FIBRE_DYES_PER_UM))))
    return lines + _cap_fibres(rng, nucleus)


def _cap_fibres(rng, nucleus, step_um=0.5):
    """Perinuclear actin cap: fibres arching over the top of the nucleus along its long axis."""
    n = int(rng.integers(0, CAP_FIBRES_MAX + 1))
    angle = np.radians(nucleus.angle_deg + rng.uniform(-15, 15, n))
    offset = rng.uniform(-0.4, 0.4, n) * min(nucleus.semi_axes_um)
    start = np.column_stack((-np.sin(angle) * offset, np.cos(angle) * offset)) + nucleus.center_um
    t_from, t_to = _straight_runs(nucleus, start, angle, 0.9)
    lines = []
    for s, ang, t0, t1 in zip(start, angle, t_from, t_to):
        t_um = np.arange(t0, t1 + step_um / 2, step_um)
        if t_um.size < 4:
            continue
        x, y = s[0] + t_um * np.cos(ang), s[1] + t_um * np.sin(ang)
        dx, dy = x - nucleus.center_um[0], y - nucleus.center_um[1]
        _, top_um = nucleus.column_um(dx, dy, nucleus.normalized_radius(dx, dy))
        lines.append((np.column_stack((x, y, top_um + 0.15)), CAP_FIBRE_DYES_PER_UM))
    return lines


def _actin_filaments(rng, bodies, nuclei) -> Filaments:
    """Stress and cap fibres of all cells as one Filaments object."""
    lines = []
    for body, nucleus in zip(bodies, nuclei):
        brightness = float(rng.lognormal(0, CELL_DYE_LOG_SIGMA))
        lines += [(v, d * brightness) for v, d in _stress_fibres(rng, body, nucleus)]
    counts = [len(v) for v, _ in lines]
    return Filaments(np.concatenate([v for v, _ in lines]).astype(np.float32).reshape(-1, 3),
                     np.concatenate(([0], np.cumsum(counts))).astype(np.intp),
                     np.array([d for _, d in lines], dtype=np.float32), ACTIN_LABEL)


def cytoskeleton_culture(seed: int, field_um: float = 450.0, confluency: float = 0.5) -> Specimen:
    """Fixed U2OS-like culture: DAPI nuclei, phalloidin-Alexa 488 actin, anti-tubulin-Alexa 647.

    Interphase cells only (cells.py shapes and placement), mounted in PBS.
    The cortex is the cell body itself, stained with Alexa 488.
    """
    rng = np.random.default_rng(seed)
    phases = [p for p in PHASE_PROBABILITIES if p != "M"]
    weights = np.array([PHASE_PROBABILITIES[p] for p in phases])

    def make_cell(rng):
        body, nucleus = _interphase_cell(rng, (0.0, 0.0), str(rng.choice(phases, p=weights / weights.sum())),
                                         CYTOSKELETON_LABELS)
        return replace(body, rim_boost=CORTEX_RIM_BOOST, texture=CORTEX_TEXTURE), nucleus, []

    bodies, nuclei = [], []
    for body, nucleus, _, _, _ in _placed_cells(rng, field_um, confluency, make_cell):
        bodies.append(body)
        nuclei.append(nucleus)
    matter_blobs, matter_ellipsoids = [], []
    for body, nucleus in zip(bodies, nuclei):
        cell_blobs, cell_ellipsoids = _cell_matter(body, nucleus, [])
        matter_blobs += cell_blobs
        matter_ellipsoids += cell_ellipsoids
    matter = Specimen("Fixed cells, cytoskeleton (matter)", ellipsoids=tuple(matter_ellipsoids),
                      blobs=tuple(matter_blobs), medium=PBS)
    filaments = (_microtubules(rng, bodies, nuclei), _actin_filaments(rng, bodies, nuclei))
    return Specimen(name="Fixed cells, cytoskeleton", blobs=tuple(b for pair in zip(bodies, nuclei) for b in pair),
                    medium=PBS, transparent=matter, filaments=filaments)
