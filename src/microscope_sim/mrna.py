"""Live cells with single mRNAs: a 24xMS2 reporter seen through MCP-GFP (N1, DESIGN §5.1).

A U2OS-like culture stably expressing a reporter mRNA with 24 MS2 stem-loops and the MS2 coat protein
fused to GFP with a nuclear localisation signal (MCP-NLS-GFP). Each stem-loop binds one MCP dimer, so
an mRNA carries Binomial(2 x 24, occupancy) ~ 34 GFPs: a faint, diffraction-limited spot. Free MCP-GFP
fills the nucleus (and a tenth as much the cytoplasm): the background the spots must beat.

Biology (typical values, to verify; DESIGN §5.1):
- Transcription: one or two sites per nucleus, each switching on and off (telegraph model, k_on,
  k_off); while on, polymerases start at INITIATION_RATE_PER_S x the cell's expression. A nascent RNA
  stays at its site for ~RESIDENCE_S (transcribing the loops and the rest, 3' processing): a bright
  spot of several RNAs during a burst. Then it is released into the nucleus.
- Nucleus: released mRNAs diffuse (D_NUCLEUS) until they reach the nuclear envelope, where a step
  into the cytoplasm is accepted with EXPORT_PROBABILITY (export through a pore), else refused.
- Cytoplasm: mRNAs diffuse (D_CYTOPLASM), bind and leave immobile structures (translation at the
  ER: IMMOBILE_FRACTION of the time, IMMOBILE_TIME_S each), and decay (LIFETIME_S).
- Motion: a 3D random walk in steps of WALK_STEP_S, x, y, z each ~ N(0, 2 D dt); a step that would
  leave the mRNA's compartment (the cell body without the nucleus, or the nucleus) is refused: the
  mRNA stays (reflecting walls, the mean square displacement grows as 6 D t far from walls).

Time is the sample's clock (the phototoxicity tracker's), so mRNAs move in real time whether the
shutter is open or closed. Only cells near the view are simulated (each with its own random
generator, so looking elsewhere does not change a cell's story); coarse pixels get longer steps
(`walk_step_s`). A frame of exposure T averages each spot over a short walk back through T (motion
blur). After a pause a cell catches up (see CATCH_UP_WALK_S). Bleaching removes single GFPs
(Binomial), so a spot dims in steps.
"""

from dataclasses import dataclass, replace
import math

import numpy as np

from .blobs import Blob
from .cells import PHASE_PROBABILITIES, _cell_matter, _interphase_cell, _placed_cells
from .presets import CULTURE_MEDIUM
from .specimens import LivingCell, PointCloud, Specimen

MRNA_LABEL = "EGFP"  # MCP-GFP: the EGFP spectrum
MS2_LOOPS = 24
MCP_PER_LOOP = 2  # one MCP dimer per stem-loop
MCP_OCCUPANCY = 0.7  # -> 33.6 GFPs per mRNA on average
D_CYTOPLASM_UM2_PER_S = 0.1
D_NUCLEUS_UM2_PER_S = 0.02
D_IMMOBILE_UM2_PER_S = 0.001  # bound mRNAs jiggle in place
IMMOBILE_FRACTION = 0.2
IMMOBILE_TIME_S = 30.0
BURST_ON_RATE_PER_S = 1.0 / 300.0
BURST_OFF_RATE_PER_S = 1.0 / 60.0
INITIATION_RATE_PER_S = 0.2  # while a site is on, for expression 1
RESIDENCE_S = 60.0  # nascent RNA at its site (+-25 %)
SITE_SPREAD_UM = 0.1  # nascent RNAs around their site (s.d.)
EXPORT_PROBABILITY = 0.05  # per step that would cross the nuclear envelope
LIFETIME_S = 3600.0  # mean cytoplasmic lifetime
NUCLEAR_DWELL_S = 450.0  # mean time in the nucleus (only to seed the start)
EXPRESSION_LOG_SIGMA = 0.5  # cell-to-cell spread of the reporter's transcription
TWO_SITES_FRACTION = 0.4  # cells with two transcription sites (two reporter copies, or G2)
MCP_NUCLEUS_PER_UM3 = 30.0  # free MCP-NLS-GFP in the nucleus (~50 nM)
MCP_LOG_SIGMA = 0.4
MCP_CYTOPLASM_FRACTION = 0.1  # the NLS keeps most MCP in the nucleus
CONFLUENCY = 0.4
WALK_STEP_S = 0.1  # cytoplasm: 0.14 um per axis; a refused step still moves sideways (thin lamella)
FINE_WINDOW_S = 5.0  # catching up after a pause: the last 5 s in walk steps,
CATCH_UP_WALK_S = 20.0  # the 20 s before in coarse steps,
COARSE_STEP_S = 1.0
# and anything earlier in one jump (`CellMrnas._jump`): decay, new mRNAs and nuclear turnover over
# that time, positions of the mRNAs that remain unchanged (the 20 s walk then moves them on)

# kinds of mRNA slots
FREE, NASCENT, NUCLEAR, CYTOPLASM, BOUND = 0, 1, 2, 3, 4
_DIFFUSION = np.array([0.0, 0.0, D_NUCLEUS_UM2_PER_S, D_CYTOPLASM_UM2_PER_S, D_IMMOBILE_UM2_PER_S])


@dataclass(frozen=True)
class MrnaCell:
    """One cell's compartments, transcription sites ((x, y, z) um) and expression level."""

    body: Blob
    nucleus: Blob
    sites_um: tuple[tuple[float, float, float], ...]
    expression: float


@dataclass(frozen=True)
class MrnaCells:
    """The cells that make the reporter mRNA, and the seed of their mRNAs' story."""

    cells: tuple[MrnaCell, ...]
    seed: int


def mean_gfp_per_mrna() -> float:
    return MS2_LOOPS * MCP_PER_LOOP * MCP_OCCUPANCY


def burst_on_fraction() -> float:
    """Share of the time a site is transcribing (telegraph model)."""
    return BURST_ON_RATE_PER_S / (BURST_ON_RATE_PER_S + BURST_OFF_RATE_PER_S)


# --- the culture --------------------------------------------------------------


def _mcp_cell(rng) -> tuple[Blob, Blob]:
    """(body, nucleus) of an interphase cell with free MCP-GFP: nuclear, a tenth in the cytoplasm."""
    phases = [p for p in PHASE_PROBABILITIES if p != "M"]
    weights = np.array([PHASE_PROBABILITIES[p] for p in phases])
    nuclear_per_um3 = MCP_NUCLEUS_PER_UM3 * float(rng.lognormal(0, MCP_LOG_SIGMA))
    labels = {"body": (MRNA_LABEL, lambda _: MCP_CYTOPLASM_FRACTION * nuclear_per_um3, (0.0, 0.0)),
              "nucleus": (MRNA_LABEL, 1.0)}
    body, nucleus = _interphase_cell(rng, (0.0, 0.0), str(rng.choice(phases, p=weights / weights.sum())), labels)
    nucleoli = tuple(s for s in nucleus.spots if s[3] < 1.0)  # MCP-NLS is dimmer in nucleoli; no chromatin foci
    nucleus = replace(nucleus, density_per_um3=nuclear_per_um3, spots=nucleoli, rim_boost=0.0,
                      texture=((0.6, 0.06), (1.5, 0.05)))
    return body, nucleus


def _sites(rng, nucleus: Blob) -> tuple[tuple[float, float, float], ...]:
    """One or two transcription sites inside the nucleus, away from its edge."""
    sites = []
    while len(sites) < (2 if rng.random() < TWO_SITES_FRACTION else 1):
        dx, dy = rng.uniform(-0.7, 0.7, 2) * max(nucleus.semi_axes_um)
        rho = float(nucleus.normalized_radius(np.array(dx), np.array(dy)))
        if rho < 0.7:
            low, high = nucleus.column_um(np.array(dx), np.array(dy), np.array(rho))
            z_um = float(low + (high - low) * rng.uniform(0.35, 0.65))
            sites.append((nucleus.center_um[0] + float(dx), nucleus.center_um[1] + float(dy), z_um))
    return tuple(sites)


def mrna_cell_culture(seed: int, field_um: float = 450.0, confluency: float = CONFLUENCY) -> Specimen:
    """Living U2OS-like culture with single MS2-tagged reporter mRNAs (MCP-GFP); see module docstring.
    The mRNAs themselves move, so they are not part of the static specimen: `Specimen.mrna` holds
    the cells, and `MrnaSimulation` their mRNAs."""
    rng = np.random.default_rng(seed)
    blobs, living, cells, matter_blobs, matter_ellipsoids = [], [], [], [], []

    def make_cell(rng):
        body, nucleus = _mcp_cell(rng)
        return body, nucleus, []

    for body, nucleus, _, _, _ in _placed_cells(rng, field_um, confluency, make_cell):
        blobs += [body, nucleus]
        cell_blobs, cell_ellipsoids = _cell_matter(body, nucleus, [])
        matter_blobs += cell_blobs
        matter_ellipsoids += cell_ellipsoids
        living.append(LivingCell(body))
        cells.append(MrnaCell(body, nucleus, _sites(rng, nucleus), float(rng.lognormal(0, EXPRESSION_LOG_SIGMA))))
    matter = Specimen("Live cells with mRNAs (matter)", ellipsoids=tuple(matter_ellipsoids),
                      blobs=tuple(matter_blobs), medium=CULTURE_MEDIUM)
    no_mitochondria = PointCloud(np.zeros((0, 3)), np.zeros(0), MRNA_LABEL)  # phototoxicity's first cloud
    return Specimen(name="Live cells with mRNAs", blobs=tuple(blobs), clouds=(no_mitochondria,),
                    living_cells=tuple(living), medium=CULTURE_MEDIUM, transparent=matter,
                    mrna=MrnaCells(tuple(cells), seed))


# --- one cell's compartments ---------------------------------------------------------


def _signed_root(x: np.ndarray) -> np.ndarray:
    """sign(x) sqrt(|x|): continuous through 0, so a field interpolated across an edge changes sign there."""
    return np.sign(x) * np.sqrt(np.abs(x))


def _body_top(body: Blob, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Height of the cell's upper surface (Blob.column_um), negative outside its outline."""
    rho = body.normalized_radius(dx, dy)
    d2 = (dx - body.peak_offset_um[0]) ** 2 + (dy - body.peak_offset_um[1]) ** 2
    rise_um = (body.height_um - body.lamella_um) * np.exp(-0.5 * d2 / body.peak_width_um**2)
    taper = _signed_root(np.clip((1.0 - rho) / 0.3, None, 1.0))
    return body.z_base_um + (body.lamella_um + rise_um) * taper


def _nucleus_half(nucleus: Blob, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Half thickness of the lens-shaped nucleus (Blob.column_um), negative outside its outline."""
    rho = nucleus.normalized_radius(dx, dy)
    return 0.5 * nucleus.height_um * _signed_root(1.0 - rho**2)


GRID_UM = 0.25  # sampling of the cell's shape; outlines are found where a field changes sign


class CellShape:
    """Where a point lies in one cell: NUCLEAR, CYTOPLASM (the body without the nucleus) or FREE.
    The cell's upper surface and the nucleus's half thickness are kept on one GRID_UM grid over the
    cell and looked up together (bilinearly): every walk step asks this of all the cell's mRNAs."""

    def __init__(self, cell: MrnaCell) -> None:
        body, nucleus = cell.body, cell.nucleus
        radius_um = body.max_radius_um + 2 * GRID_UM
        offsets_um = np.arange(-radius_um, radius_um + GRID_UM / 2, GRID_UM)
        dx, dy = np.meshgrid(offsets_um, offsets_um)
        top = _body_top(body, dx, dy)
        half = _nucleus_half(nucleus, dx + body.center_um[0] - nucleus.center_um[0],
                             dy + body.center_um[1] - nucleus.center_um[1])
        self._n = offsets_um.size
        self._values = np.stack([top.ravel(), half.ravel()], axis=1)  # (n * n, 2)
        self._origin_um = np.array([body.center_um[0] + offsets_um[0], body.center_um[1] + offsets_um[0]])
        self._middle_um = nucleus.z_base_um + nucleus.height_um / 2

    def _fields(self, xy_um: np.ndarray) -> np.ndarray:
        """(top, half thickness) at each point, bilinear; -1 (outside) beyond the grid."""
        n = self._n
        g = (xy_um - self._origin_um) / GRID_UM
        inside = np.all((g >= 0) & (g < n - 1), axis=1)
        i = np.clip(np.floor(g), 0, n - 2).astype(np.intp)
        t = g - i
        base = i[:, 1] * n + i[:, 0]
        v = self._values
        tx, ty = t[:, :1], t[:, 1:]
        value = (1 - ty) * ((1 - tx) * v[base] + tx * v[base + 1]) + ty * ((1 - tx) * v[base + n] + tx * v[base + n + 1])
        value[~inside] = -1.0
        return value

    def compartment(self, positions_um: np.ndarray) -> np.ndarray:
        fields, z_um = self._fields(positions_um[:, :2]), positions_um[:, 2]
        in_nucleus = np.abs(z_um - self._middle_um) < fields[:, 1]
        in_body = (z_um > 0.0) & (z_um < fields[:, 0])
        return np.where(in_nucleus, NUCLEAR, np.where(in_body, CYTOPLASM, FREE)).astype(np.int8)


# --- one cell's mRNAs over time -----------------------------------------------------------

BLUR_SPACING_UM = 0.08  # motion-blur samples: at most this far apart (rms) along the path
MAX_BLUR_SAMPLES = 12


def blur_samples(exposure_s: float, diffusion_um2_per_s: float = D_CYTOPLASM_UM2_PER_S,
                 spacing_um: float = BLUR_SPACING_UM) -> int:
    """Positions averaged in a frame: enough that the mRNA moves <= spacing_um between them (rms 3D
    displacement sqrt(6 D T) over the exposure). Coarse pixels may pass a wider spacing (half a pixel:
    motion within a pixel is invisible)."""
    travel_um = math.sqrt(6.0 * diffusion_um2_per_s * max(exposure_s, 0.0))
    return int(np.clip(math.ceil(travel_um / max(spacing_um, BLUR_SPACING_UM)), 1, MAX_BLUR_SAMPLES))


def walk_step_s(pixel_um: float) -> float:
    """Walk step for a view with this pixel at the sample: WALK_STEP_S, or longer for coarse pixels
    (a cytoplasmic step of <= half a pixel rms per axis; motion within a pixel is invisible)."""
    return float(np.clip((0.5 * pixel_um) ** 2 / (2.0 * D_CYTOPLASM_UM2_PER_S), WALK_STEP_S, COARSE_STEP_S))


class CellMrnas:
    """One cell's mRNAs: slots of positions, kind (FREE, NASCENT, NUCLEAR, CYTOPLASM, BOUND), GFPs and
    release / birth times, and its transcription sites. Each cell has its own random generator, so a
    cell's story does not depend on which other cells were looked at."""

    def __init__(self, cell: MrnaCell, seed: int, index: int, clock_s: float = 0.0) -> None:
        self.shape = CellShape(cell)
        self._cell = cell
        self._rng = np.random.default_rng((seed, index))
        self.clock_s = clock_s
        self._site_um = np.array(cell.sites_um, dtype=float).reshape(-1, 3)
        self._site_on = self._rng.random(len(self._site_um)) < burst_on_fraction()
        self._rate_per_s = INITIATION_RATE_PER_S * cell.expression
        self.positions_um = np.zeros((0, 3))
        self.kind = np.zeros(0, dtype=np.int8)
        self.gfp = np.zeros(0, dtype=np.int64)
        self.release_s, self.born_s = np.zeros(0), np.zeros(0)
        self._seed_steady_state()

    def _add(self, kind: int, positions_um: np.ndarray, release_s=0.0, born_s=-np.inf) -> None:
        """New mRNAs (each with its own GFPs) in free slots (more slots if needed)."""
        n = len(positions_um)
        free = np.flatnonzero(self.kind == FREE)
        if free.size < n:
            extra = max(n - free.size, self.kind.size // 2, 16)
            self.positions_um = np.concatenate([self.positions_um, np.zeros((extra, 3))])
            self.kind = np.concatenate([self.kind, np.zeros(extra, dtype=np.int8)])
            self.gfp = np.concatenate([self.gfp, np.zeros(extra, dtype=np.int64)])
            self.release_s = np.concatenate([self.release_s, np.zeros(extra)])
            self.born_s = np.concatenate([self.born_s, np.zeros(extra)])
            free = np.flatnonzero(self.kind == FREE)
        slots = free[:n]
        self.positions_um[slots], self.kind[slots] = positions_um, kind
        self.gfp[slots] = self._rng.binomial(MS2_LOOPS * MCP_PER_LOOP, MCP_OCCUPANCY, n)
        self.release_s[slots], self.born_s[slots] = release_s, born_s

    def _uniform_in(self, compartment: int, n: int) -> np.ndarray:
        """n positions spread evenly through one compartment (rejection sampling)."""
        body = self._cell.body
        radius_um, found, count = body.max_radius_um, [], 0
        while count < n:
            xyz = self._rng.uniform((-radius_um, -radius_um, 0.0), (radius_um, radius_um, body.height_um),
                                    (4 * n + 16, 3))
            xyz[:, :2] += body.center_um
            found.append(xyz[self.shape.compartment(xyz) == compartment])
            count += len(found[-1])
        return np.concatenate(found)[:n]

    def _seed_steady_state(self) -> None:
        """Start as if the cell had been making the reporter for hours: mRNAs in the cytoplasm
        (production x lifetime, IMMOBILE_FRACTION bound), in the nucleus (x dwell), and nascent RNAs
        at sites that are on."""
        made_per_s = burst_on_fraction() * self._rate_per_s
        for kind, mean in ((CYTOPLASM, made_per_s * LIFETIME_S), (NUCLEAR, made_per_s * NUCLEAR_DWELL_S)):
            n = int(self._rng.poisson(mean))
            if n:
                self._add(kind, self._uniform_in(kind, n))
        bound = (self.kind == CYTOPLASM) & (self._rng.random(self.kind.size) < IMMOBILE_FRACTION)
        self.kind[bound] = BOUND
        for site in np.flatnonzero(self._site_on):
            n = int(self._rng.poisson(self._rate_per_s * RESIDENCE_S))
            self._nascent(site, n, self.clock_s + self._rng.uniform(0.0, RESIDENCE_S, n))

    def _nascent(self, site: int, n: int, release_s) -> None:
        if n:
            spread_um = self._rng.normal(0.0, SITE_SPREAD_UM, (n, 3))
            self._add(NASCENT, self._site_um[site] + spread_um, release_s=release_s, born_s=self.clock_s)

    # time

    def _react(self, dt_s: float) -> None:
        """Sites switch and start RNAs; nascent RNAs are released; cytoplasmic mRNAs bind, unbind, decay."""
        p_switch = np.where(self._site_on, -np.expm1(-BURST_OFF_RATE_PER_S * dt_s), -np.expm1(-BURST_ON_RATE_PER_S * dt_s))
        self._site_on ^= self._rng.random(self._site_on.size) < p_switch
        self.kind[(self.kind == NASCENT) & (self.release_s <= self.clock_s)] = NUCLEAR
        u = self._rng.random(self.kind.size)
        p_decay = -math.expm1(-dt_s / LIFETIME_S)
        p_bind = -math.expm1(-dt_s * IMMOBILE_FRACTION / ((1.0 - IMMOBILE_FRACTION) * IMMOBILE_TIME_S))
        p_unbind = -math.expm1(-dt_s / IMMOBILE_TIME_S)
        cytoplasm, bound = self.kind == CYTOPLASM, self.kind == BOUND
        decay = (cytoplasm | bound) & (u < p_decay)
        self.kind[cytoplasm & (u >= p_decay) & (u < p_decay + p_bind)] = BOUND
        self.kind[bound & (u >= p_decay) & (u < p_decay + p_unbind)] = CYTOPLASM
        self.kind[decay], self.gfp[decay] = FREE, 0
        for site in np.flatnonzero(self._site_on):
            n = int(self._rng.poisson(self._rate_per_s * dt_s))
            self._nascent(site, n, self.clock_s + RESIDENCE_S * self._rng.uniform(0.75, 1.25, n))

    def _stepped(self, positions_um: np.ndarray, kind: np.ndarray, dt_s, export: bool = False):
        """(new positions, exported) after one random-walk step of duration dt_s (scalar or per mRNA).
        A step out of the mRNA's compartment is refused, but its sideways part is still taken if that
        stays inside (in the thin lamella most z steps would leave the cell). With `export`, nuclear
        mRNAs stepping into the cytoplasm are exported with EXPORT_PROBABILITY per WALK_STEP_S."""
        sigma_um = np.sqrt(2.0 * _DIFFUSION[kind] * dt_s)
        proposal = positions_um + self._rng.normal(size=positions_um.shape) * sigma_um[:, None]
        target, nuclear = self.shape.compartment(proposal), kind == NUCLEAR
        accept = np.where(nuclear, target == NUCLEAR, target == CYTOPLASM)
        exported = np.zeros(kind.size, dtype=bool)
        if export:
            p_export = 1.0 - (1.0 - EXPORT_PROBABILITY) ** (np.asarray(dt_s) / WALK_STEP_S)
            exported = nuclear & (target == CYTOPLASM) & (self._rng.random(kind.size) < p_export)
        accept |= exported
        new = positions_um.copy()
        new[accept] = proposal[accept]
        retry = np.flatnonzero(~accept)
        if not retry.size:
            return new, exported
        sideways = np.column_stack([proposal[retry, :2], positions_um[retry, 2]])
        target = self.shape.compartment(sideways)
        ok = np.where(nuclear[retry], target == NUCLEAR, target == CYTOPLASM)
        new[retry[ok]] = sideways[ok]
        return new, exported

    def _step(self, dt_s: float) -> None:
        self._react(dt_s)
        moving = np.flatnonzero(self.kind >= NUCLEAR)
        new, exported = self._stepped(self.positions_um[moving], self.kind[moving], dt_s, export=True)
        self.positions_um[moving] = new
        self.kind[moving[exported]] = CYTOPLASM
        self.clock_s += dt_s

    def _jump(self, dt_s: float) -> None:
        """Skip dt_s at once: each cytoplasmic mRNA decays with 1 - exp(-dt / lifetime) and the ones
        made meanwhile are spread through the cytoplasm; the nuclear pool turns over with the dwell
        time; the sites start afresh. (Bleached mRNAs are thus replaced by bright ones over ~an hour.)"""
        made_per_s = burst_on_fraction() * self._rate_per_s
        cytoplasm = (self.kind == CYTOPLASM) | (self.kind == BOUND)
        gone = (cytoplasm & (self._rng.random(self.kind.size) < -math.expm1(-dt_s / LIFETIME_S))) | (self.kind == NASCENT)
        turnover = -math.expm1(-dt_s / NUCLEAR_DWELL_S)
        exported = (self.kind == NUCLEAR) & (self._rng.random(self.kind.size) < turnover)
        self.kind[gone | exported], self.gfp[gone | exported] = FREE, 0
        self.clock_s += dt_s
        new_cytoplasm = int(self._rng.poisson(made_per_s * LIFETIME_S * -math.expm1(-dt_s / LIFETIME_S)))
        for kind, n in ((CYTOPLASM, new_cytoplasm), (NUCLEAR, int(self._rng.poisson(made_per_s * NUCLEAR_DWELL_S * turnover)))):
            if n:
                self._add(kind, self._uniform_in(kind, n), born_s=self.clock_s)
        self._site_on = self._rng.random(self._site_on.size) < burst_on_fraction()
        for site in np.flatnonzero(self._site_on):
            n = int(self._rng.poisson(self._rate_per_s * RESIDENCE_S))
            self._nascent(site, n, self.clock_s + self._rng.uniform(0.0, RESIDENCE_S, n))

    def advance_to(self, t_s: float, step_s: float = WALK_STEP_S) -> None:
        """Walk on to the sample time t_s in steps of step_s; after a pause, the earlier part as
        CATCH_UP_WALK_S says (coarse steps, then one jump for anything before)."""
        fine_from_s = t_s - FINE_WINDOW_S
        if fine_from_s > self.clock_s:
            if fine_from_s - CATCH_UP_WALK_S > self.clock_s:
                self._jump(fine_from_s - CATCH_UP_WALK_S - self.clock_s)
            for _ in range(int((fine_from_s - self.clock_s) / COARSE_STEP_S + 1e-9)):
                self._step(COARSE_STEP_S)
        for _ in range(int((t_s - self.clock_s) / step_s + 1e-9)):
            self._step(step_s)

    # what a frame sees

    def frame_points(self, exposure_s: float, line_time=None, keep_um=None,
                     spacing_um: float = BLUR_SPACING_UM) -> tuple[np.ndarray, np.ndarray]:
        """(positions (m, 3), GFPs (m,)) a frame ending now sees. The motion during the exposure is a
        short walk back from where each mRNA is now: blur_samples(exposure) positions T / k apart (the
        last T / 2k before now), each with a k-th of the GFPs (none before the mRNA was born; the
        path's statistics are those of the forward walk). `line_time(positions)`: a point scan records
        each mRNA once, when its line is scanned, the walk back reaching that time. `keep_um` (x0, x1,
        y0, y1): only mRNAs now inside it; `spacing_um`: see blur_samples."""
        alive = self.gfp > 0
        if keep_um is not None:
            x, y = self.positions_um[:, 0], self.positions_um[:, 1]
            alive &= (x >= keep_um[0]) & (x <= keep_um[1]) & (y >= keep_um[2]) & (y <= keep_um[3])
        slots = np.flatnonzero(alive)
        if line_time is not None:
            here_um, kind = self.positions_um[slots], self.kind[slots]
            back_s = np.clip(self.clock_s - np.asarray(line_time(here_um), dtype=float), 0.0, None)
            positions_um, _ = self._stepped(here_um, kind, back_s)
            return positions_um, self.gfp[slots] * (self.clock_s - back_s >= self.born_s[slots])
        positions, amounts = [], []
        for kind in (NASCENT, NUCLEAR, CYTOPLASM, BOUND):  # each with as many samples as its motion needs
            group = slots[self.kind[slots] == kind]
            here_um, kinds = self.positions_um[group], self.kind[group]
            k = blur_samples(exposure_s, _DIFFUSION[kind], spacing_um)
            for j in range(k):
                if kind != NASCENT:
                    here_um, _ = self._stepped(here_um, kinds, exposure_s / k * (0.5 if j == 0 else 1.0))
                positions.append(here_um)
                amounts.append(self.gfp[group] / k * (self.clock_s - exposure_s * (j + 0.5) / k >= self.born_s[group]))
        return np.concatenate(positions), np.concatenate(amounts)

    def bleach(self, dose) -> None:
        """Each GFP survives with exp(-dose(positions)) (dose: bleaching depth at each mRNA)."""
        alive = np.flatnonzero(self.gfp > 0)
        if alive.size:
            survive = np.exp(-np.asarray(dose(self.positions_um[alive]), dtype=float))
            self.gfp[alive] -= self._rng.binomial(self.gfp[alive], np.clip(1.0 - survive, 0.0, 1.0))

    def counts(self) -> dict[str, int]:
        """mRNAs of each kind (for readouts and tests)."""
        names = {NASCENT: "nascent", NUCLEAR: "nucleus", CYTOPLASM: "cytoplasm", BOUND: "bound"}
        return {name: int(np.sum(self.kind == kind)) for kind, name in names.items()}


class MrnaSimulation:
    """The mRNAs of a culture: only cells near the view are simulated (`CellMrnas`, made when first
    seen, in their steady state at that time; afterwards they catch up when seen again)."""

    def __init__(self, culture: MrnaCells) -> None:
        self._culture = culture
        self.cells: dict[int, CellMrnas] = {}
        self._bounds_um = np.array([(c.body.center_um[0] - c.body.max_radius_um, c.body.center_um[0] + c.body.max_radius_um,
                                     c.body.center_um[1] - c.body.max_radius_um, c.body.center_um[1] + c.body.max_radius_um)
                                    for c in culture.cells]).reshape(-1, 4)

    def cells_in(self, box_um: tuple[float, float, float, float], t_s: float, step_s: float = WALK_STEP_S) -> list[CellMrnas]:
        """The cells reaching into box_um (x0, x1, y0, y1), brought to sample time t_s."""
        b = self._bounds_um
        near = np.flatnonzero((b[:, 1] >= box_um[0]) & (b[:, 0] <= box_um[1]) & (b[:, 3] >= box_um[2]) & (b[:, 2] <= box_um[3]))
        cells = []
        for index in near:
            if index not in self.cells:
                self.cells[index] = CellMrnas(self._culture.cells[index], self._culture.seed, int(index), clock_s=t_s)
            self.cells[index].advance_to(t_s, step_s)
            cells.append(self.cells[index])
        return cells

    def frame_points(self, end_s: float, exposure_s: float, box_um, step_s: float = WALK_STEP_S,
                     line_time=None, keep_um=None, spacing_um: float = BLUR_SPACING_UM) -> tuple[np.ndarray, np.ndarray]:
        """(positions, GFPs) of the mRNAs of the cells near box_um in a frame ending at sample time
        end_s (CellMrnas.frame_points, with keep_um and spacing_um)."""
        parts = [cell.frame_points(exposure_s, line_time, keep_um, spacing_um)
                 for cell in self.cells_in(box_um, end_s, step_s)]
        if not parts:
            return np.zeros((0, 3)), np.zeros(0)
        return np.concatenate([p for p, _ in parts]), np.concatenate([a for _, a in parts])

    def bleach(self, dose, box_um, t_s: float, step_s: float = WALK_STEP_S) -> None:
        """Bleach the mRNAs of the cells near box_um (lit) at sample time t_s (CellMrnas.bleach)."""
        for cell in self.cells_in(box_um, t_s, step_s):
            cell.bleach(dose)
