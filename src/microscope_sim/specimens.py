"""Procedural 3D fluorescent specimens and their rasterization onto a voxel grid.

Specimens are described by geometric primitives in physical units (µm), so
they can be drawn onto whatever grid the current objective needs. Amounts
are counted in fluorophores, and rasterization conserves them: the voxel
values always add up to the specimen's true fluorophore content.

Grid convention: arrays are indexed (z, y, x). Lateral pixel i is centered
at x = (i - size_px // 2) * pixel size, so x = y = 0 lies on the center
pixel. Z plane j is centered at z_planes_um[j] and collects the material in
its slab z_j +/- dz / 2.
"""

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from microscope_sim.sampling import cubic_weights


@dataclass(frozen=True)
class Bead:
    """A sub-resolution fluorescent point source (e.g. a 100 nm bead or vesicle)."""

    position_um: tuple[float, float, float]  # (x, y, z)
    fluorophores: float
    label: str = "EGFP"  # dye name (presets.FLUOROPHORES)


@dataclass(frozen=True)
class Ellipsoid:
    """A uniformly labeled ellipsoidal compartment (e.g. a nucleus or cell body).

    The semi-axes are given in the ellipsoid's own frame, which is rotated by
    `angle_deg` (counter-clockwise, about the Z axis) relative to the stage.
    With `upper_half_only`, only the part above the center is kept: a dome
    with a flat base, like an adherent cell spread on a coverslip.
    """

    center_um: tuple[float, float, float]  # (x, y, z)
    semi_axes_um: tuple[float, float, float]  # (a, b, c) along its own axes
    fluorophores_per_um3: float
    angle_deg: float = 0.0
    upper_half_only: bool = False
    label: str = "EGFP"  # dye name (presets.FLUOROPHORES)

    @property
    def volume_um3(self) -> float:
        a_x, a_y, a_z = self.semi_axes_um
        full_um3 = 4.0 / 3.0 * np.pi * a_x * a_y * a_z
        return full_um3 / 2 if self.upper_half_only else full_um3

    @property
    def total_fluorophores(self) -> float:
        return self.fluorophores_per_um3 * self.volume_um3

    @property
    def z_extent_um(self) -> tuple[float, float]:
        """Lowest and highest Z reached by the (possibly halved) ellipsoid."""
        cz, c = self.center_um[2], self.semi_axes_um[2]
        return (cz if self.upper_half_only else cz - c), cz + c

    @property
    def half_extent_xy_um(self) -> tuple[float, float]:
        """Half-width of the axis-aligned bounding box in x and y."""
        a, b, _ = self.semi_axes_um
        cos_t, sin_t = np.cos(np.radians(self.angle_deg)), np.sin(np.radians(self.angle_deg))
        return float(np.hypot(a * cos_t, b * sin_t)), float(np.hypot(a * sin_t, b * cos_t))

    def to_stage(self, x_local_um, y_local_um):
        """Rotate offsets from the ellipsoid frame into stage coordinates."""
        cos_t, sin_t = np.cos(np.radians(self.angle_deg)), np.sin(np.radians(self.angle_deg))
        cx, cy, _ = self.center_um
        return cx + cos_t * x_local_um - sin_t * y_local_um, cy + sin_t * x_local_um + cos_t * y_local_um


@dataclass(frozen=True)
class Specimen:
    """A fluorescent specimen built from beads and ellipsoids."""

    name: str
    beads: tuple[Bead, ...] = ()
    ellipsoids: tuple[Ellipsoid, ...] = ()

    @cached_property
    def _hash(self) -> int:
        return hash((self.name, self.beads, self.ellipsoids))

    def __hash__(self) -> int:
        """Hash computed once: specimens with thousands of beads are cache keys."""
        return self._hash

    @property
    def labels(self) -> tuple[str, ...]:
        """Dyes present in the specimen, in a fixed order."""
        return tuple(sorted({b.label for b in self.beads} | {e.label for e in self.ellipsoids}))

    def only(self, label: str) -> "Specimen":
        """The part of the specimen stained with one dye (each dye is imaged with its own PSF)."""
        return Specimen(
            f"{self.name} [{label}]",
            tuple(b for b in self.beads if b.label == label),
            tuple(e for e in self.ellipsoids if e.label == label),
        )

    @property
    def z_range_um(self) -> tuple[float, float]:
        """Lowest and highest Z reached by any part of the specimen."""
        lows = [b.position_um[2] for b in self.beads]
        highs = list(lows)
        for e in self.ellipsoids:
            low_um, high_um = e.z_extent_um
            lows.append(low_um)
            highs.append(high_um)
        return min(lows), max(highs)

    def translated(self, dx_um: float, dy_um: float) -> "Specimen":
        """The same specimen moved by (dx, dy) in the sample plane (a stage movement)."""
        def shift(p):
            return (p[0] + dx_um, p[1] + dy_um, p[2])
        return Specimen(
            self.name,
            tuple(replace(b, position_um=shift(b.position_um)) for b in self.beads),
            tuple(replace(e, center_um=shift(e.center_um)) for e in self.ellipsoids),
        )


# --- Specimen generators ---------------------------------------------------

def bead_slide(
    n_beads: int, field_um: float, seed: int, z_um: float = 0.0, fluorophores: float = 2000.0,
    labels: tuple[str, ...] = ("EGFP",),
) -> Specimen:
    """Sub-resolution beads scattered on one plane: the standard PSF test sample.

    With several labels, every bead carries all dyes (like multi-color
    calibration beads), so all channels show the same points.
    """
    rng = np.random.default_rng(seed)
    xy_um = rng.uniform(-field_um / 2, field_um / 2, size=(n_beads, 2))
    beads = tuple(Bead((float(x), float(y), z_um), fluorophores, label) for x, y in xy_um for label in labels)
    return Specimen(name="Fluorescent bead slide", beads=beads)


# Typical U2OS geometry on glass, from published values:
# - spread area 1,070 +/- 410 um^2 (40 kPa gel) and 1,280 +/- 380 um^2 (glass)
#   (bioRxiv 10.1101/2025.09.22.677759)
# - suspended diameter 16-17 um, i.e. ~2,400 um^3 (BioNumbers 108908);
#   ~4,000 um^3 is a rougher spherical estimate (BioNumbers 108088)
# - nuclear projected area ~150 um^2 (U2OS YAP/TAZ reference value) and
#   cultured-cell nuclear volume 283 um^3, range 66-500 (BioNumbers 100442)
# Model: dome 48 x 32 um, 3.75 um high -> ~1,200 um^2, ~3,000 um^3;
# nucleus 16 x 12 x 3 um -> ~150 um^2, ~300 um^3.
U2OS_SEMI_AXES_UM = (24.0, 16.0, 3.75)  # dome: 48 x 32 um footprint, 3.75 um peak height
NUCLEUS_FRACTION = (0.33, 0.375, 0.4)  # nucleus semi-axes relative to the cell

# Stains: DAPI on DNA (nucleus), cytosolic mCherry, EGFP on vesicles.
# Amounts give similar camera signals at matched settings in each channel.
NUCLEUS_PER_UM3 = 15_000.0  # DAPI molecules per um^3 (DNA binds DAPI densely)
CYTOPLASM_PER_UM3 = 1_000.0  # mCherry molecules per um^3 (~1.7 uM, typical expression)
VESICLE_FLUOROPHORES = 3000.0  # EGFP molecules per vesicle


def _make_cell(
    rng: np.random.Generator,
    center_xy_um: tuple[float, float],
    semi_axes_um: tuple[float, float, float],
    angle_deg: float,
    n_vesicles: int,
) -> tuple[list[Ellipsoid], list[Bead]]:
    """One adherent cell spread on the coverslip (z = 0).

    The cell body is a dome with a flat base (cytosolic mCherry). The
    flattened nucleus (DAPI) sits slightly off-center just above the glass,
    and EGFP-labeled vesicles are scattered through the cytoplasm.
    """
    a, b, h = semi_axes_um
    body = Ellipsoid((*center_xy_um, 0.0), semi_axes_um, CYTOPLASM_PER_UM3, angle_deg, True, "mCherry")
    nucleus_semi = tuple(f * s for f, s in zip(NUCLEUS_FRACTION, semi_axes_um))
    nucleus_x, nucleus_y = body.to_stage(*(rng.uniform(-0.1, 0.1, size=2) * (a, b)))
    nucleus_z = 0.1 * h + nucleus_semi[2]  # bottom just above the coverslip
    nucleus = Ellipsoid((float(nucleus_x), float(nucleus_y), nucleus_z), nucleus_semi, NUCLEUS_PER_UM3, angle_deg,
                        label="DAPI")
    vesicles = []
    while len(vesicles) < n_vesicles:
        x_local, y_local = rng.uniform(-1, 1, size=2) * (a, b)
        x, y = body.to_stage(x_local, y_local)
        point = (float(x), float(y), float(rng.uniform(0.0, h)))
        if _inside(body, point) and not _inside(nucleus, point):
            vesicles.append(Bead(point, fluorophores=VESICLE_FLUOROPHORES, label="EGFP"))
    return [body, nucleus], vesicles


def cultured_cell(seed: int, n_vesicles: int = 40) -> Specimen:
    """A single U2OS-sized adherent cell centered on the stage."""
    rng = np.random.default_rng(seed)
    ellipsoids, vesicles = _make_cell(rng, (0.0, 0.0), U2OS_SEMI_AXES_UM, 0.0, n_vesicles)
    return Specimen(name="Cultured cell", beads=tuple(vesicles), ellipsoids=tuple(ellipsoids))


def cell_culture(
    seed: int, field_um: float = 450.0, confluency: float = 0.5, vesicles_per_cell: int = 40
) -> Specimen:
    """U2OS-like adherent cells of varied size, shape and orientation covering
    about `confluency` of a square coverslip region `field_um` wide, centered
    on the stage. The default region is larger than the 10x field of view, so
    every objective sees a fully populated field. Cells may overlap slightly.

    Each cell's footprint axes vary by 0.7-1.3x (spread area varies by about
    +/- 35 %, as measured for U2OS) and its height between 3 and 4.5 µm.
    """
    rng = np.random.default_rng(seed)
    target_area_um2 = confluency * field_um**2
    covered_um2, centers, radii = 0.0, [], []
    ellipsoids, vesicles = [], []
    a0, b0, _ = U2OS_SEMI_AXES_UM
    for _ in range(100_000):
        if covered_um2 >= target_area_um2:
            break
        semi_axes = (a0 * rng.uniform(0.7, 1.3), b0 * rng.uniform(0.7, 1.3), rng.uniform(3.0, 4.5))
        radius = float(np.sqrt(semi_axes[0] * semi_axes[1]))
        center = rng.uniform(-field_um / 2, field_um / 2, size=2)
        if centers and np.min(np.hypot(*(np.array(centers) - center).T) - 0.8 * (np.array(radii) + radius)) < 0:
            continue  # would overlap a neighbor too much
        cell_ellipsoids, cell_vesicles = _make_cell(
            rng, (float(center[0]), float(center[1])), semi_axes, rng.uniform(0, 180), vesicles_per_cell
        )
        ellipsoids += cell_ellipsoids
        vesicles += cell_vesicles
        centers.append(center)
        radii.append(radius)
        covered_um2 += np.pi * semi_axes[0] * semi_axes[1]
    return Specimen(name="Cell culture", beads=tuple(vesicles), ellipsoids=tuple(ellipsoids))


def _inside(ellipsoid: Ellipsoid, point_um: tuple[float, float, float]) -> bool:
    """Whether a stage-coordinate point lies inside the (rotated) ellipsoid."""
    dx, dy, dz = np.subtract(point_um, ellipsoid.center_um)
    cos_t, sin_t = np.cos(np.radians(ellipsoid.angle_deg)), np.sin(np.radians(ellipsoid.angle_deg))
    if ellipsoid.upper_half_only and dz < 0:
        return False
    local = (cos_t * dx + sin_t * dy, -sin_t * dx + cos_t * dy, dz)
    return float(np.sum((np.array(local) / ellipsoid.semi_axes_um) ** 2)) <= 1.0


# --- Rasterization ---------------------------------------------------------

@dataclass(frozen=True)
class _Grid:
    pixel_um: float
    size_px: int
    z0_um: float
    dz_um: float
    n_z: int

    def continuous_index(self, x_um, y_um, z_um):
        """Fractional (z, y, x) voxel indices of physical positions."""
        center = self.size_px // 2
        return ((np.asarray(z_um) - self.z0_um) / self.dz_um,
                np.asarray(y_um) / self.pixel_um + center,
                np.asarray(x_um) / self.pixel_um + center)


def rasterize(
    specimen: Specimen,
    pixel_size_nm: float,
    size_px: int,
    z_planes_um: np.ndarray,
    include_beads: bool = True,
) -> np.ndarray:
    """Fluorophores per voxel on a grid of shape (n_z, size_px, size_px).

    `z_planes_um` must be equally spaced. Compartments are integrated
    exactly along Z into each plane's slab; beads are shared between planes
    with cubic weights (see `sampling.cubic_weights`). Material beyond the
    grid is dropped; everything inside is conserved exactly (beads) or to
    within a few percent (compartment outlines at pixel resolution).
    Objects entirely outside the grid are skipped without any work.

    Beads are placed laterally by bilinear weights. This is fast, but makes
    an isolated bead's peak up to ~10 % dimmer and wider than in reality,
    so the imager places beads exactly in Fourier space when there are few
    of them (see `bead_spectrum`) and uses this path for dense specimens.
    """
    z_planes_um = np.asarray(z_planes_um, dtype=float)
    dz_um = float(z_planes_um[1] - z_planes_um[0]) if z_planes_um.size > 1 else 1.0
    grid = _Grid(pixel_size_nm / 1000.0, size_px, float(z_planes_um[0]), dz_um, z_planes_um.size)
    volume = np.zeros((grid.n_z, size_px, size_px), dtype=np.float64)
    for ellipsoid in specimen.ellipsoids:
        if _overlaps_grid(ellipsoid, grid):
            _deposit_ellipsoid(volume, ellipsoid, grid)
    if include_beads:
        for bead in specimen.beads:
            _deposit_bead(volume, bead, grid)
    return volume.astype(np.float32)


def _overlaps_grid(ellipsoid: Ellipsoid, grid: _Grid) -> bool:
    """Cheap bounding-box test: could any part of the ellipsoid land on the grid?"""
    half_grid_um = (grid.size_px // 2 + 1) * grid.pixel_um
    half_x_um, half_y_um = ellipsoid.half_extent_xy_um
    cx, cy, _ = ellipsoid.center_um
    return abs(cx) - half_x_um < half_grid_um and abs(cy) - half_y_um < half_grid_um


def _deposit_bead(volume: np.ndarray, bead: Bead, grid: _Grid) -> None:
    """Bilinear in XY, cubic in Z; total amount and centroid are preserved."""
    iz, iy, ix = grid.continuous_index(*bead.position_um)
    y0, x0 = int(np.floor(iy)), int(np.floor(ix))
    fy, fx = iy - y0, ix - x0
    first, z_weights = cubic_weights(float(iz))
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            if not (0 <= y0 + dy < grid.size_px and 0 <= x0 + dx < grid.size_px):
                continue
            for dz, wz in enumerate(z_weights):
                if 0 <= first + dz < grid.n_z:
                    volume[first + dz, y0 + dy, x0 + dx] += bead.fluorophores * wy * wx * wz


def _deposit_ellipsoid(volume: np.ndarray, ellipsoid: Ellipsoid, grid: _Grid) -> None:
    """Integrate the ellipsoid along Z through the center of each pixel.

    For a pixel centered at (x, y), the ellipsoid occupies an exact Z
    interval [z_low, z_high]. Each plane j receives density x pixel area x
    the length of that interval inside its slab [z_j - dz/2, z_j + dz/2],
    so the Z integral is exact. The outline is sampled at pixel centers,
    which shifts edges by at most half a pixel (invisible after optical
    blur) and avoids moire stripes from mismatched sampling grids.
    """
    a, b, c = ellipsoid.semi_axes_um
    cx, cy, cz = ellipsoid.center_um
    half_x_um, half_y_um = ellipsoid.half_extent_xy_um
    center = grid.size_px // 2
    x_px = np.arange(max(0, int(np.floor((cx - half_x_um) / grid.pixel_um)) + center),
                     min(grid.size_px, int(np.ceil((cx + half_x_um) / grid.pixel_um)) + center + 1))
    y_px = np.arange(max(0, int(np.floor((cy - half_y_um) / grid.pixel_um)) + center),
                     min(grid.size_px, int(np.ceil((cy + half_y_um) / grid.pixel_um)) + center + 1))
    if x_px.size == 0 or y_px.size == 0:
        return
    dx, dy = np.meshgrid((x_px - center) * grid.pixel_um - cx, (y_px - center) * grid.pixel_um - cy)
    cos_t, sin_t = np.cos(np.radians(ellipsoid.angle_deg)), np.sin(np.radians(ellipsoid.angle_deg))
    r2 = ((cos_t * dx + sin_t * dy) / a) ** 2 + ((-sin_t * dx + cos_t * dy) / b) ** 2
    half_length_um = c * np.sqrt(np.clip(1.0 - r2, 0.0, None))
    z_low_um = np.full_like(half_length_um, cz) if ellipsoid.upper_half_only else cz - half_length_um
    z_high_um = cz + half_length_um

    amount_per_um = ellipsoid.fluorophores_per_um3 * grid.pixel_um**2
    target = volume[:, y_px[0]:y_px[-1] + 1, x_px[0]:x_px[-1] + 1]
    inside = half_length_um > 0  # pixels the ellipsoid covers at all
    if not inside.any():
        return
    j_first = max(0, int(np.floor((z_low_um[inside].min() - grid.z0_um) / grid.dz_um + 0.5)))
    j_last = min(grid.n_z - 1, int(np.floor((z_high_um[inside].max() - grid.z0_um) / grid.dz_um + 0.5)))
    for j in range(j_first, j_last + 1):  # only the slabs the ellipsoid reaches
        slab_low_um = grid.z0_um + (j - 0.5) * grid.dz_um
        overlap_um = np.minimum(z_high_um, slab_low_um + grid.dz_um) - np.maximum(z_low_um, slab_low_um)
        target[j] += amount_per_um * np.clip(overlap_um, 0.0, None)


def bead_spectrum(
    bead: Bead, pixel_size_nm: float, size_px: int
) -> np.ndarray:
    """2D Fourier spectrum (rfft2 layout) of a bead at its exact sub-pixel XY position.

    Shift theorem: a point source at fractional pixel position (y, x) has
    the spectrum A * exp(-2 pi i (k_y y + k_x x)). Unlike bilinear
    splatting this adds no blur, so the imaged bead matches the true PSF.
    Returns zeros for beads outside the grid (they would otherwise wrap
    around to the opposite edge).
    """
    pixel_um = pixel_size_nm / 1000.0
    center = size_px // 2
    y_px = bead.position_um[1] / pixel_um + center
    x_px = bead.position_um[0] / pixel_um + center
    if not (0 <= y_px <= size_px - 1 and 0 <= x_px <= size_px - 1):
        return np.zeros((size_px, size_px // 2 + 1), dtype=np.complex64)
    ramp_y = np.exp(-2j * np.pi * np.fft.fftfreq(size_px) * y_px)
    ramp_x = np.exp(-2j * np.pi * np.fft.rfftfreq(size_px) * x_px)
    return (bead.fluorophores * np.outer(ramp_y, ramp_x)).astype(np.complex64)


def add_bead_spectra(
    spectra: np.ndarray, beads: list[Bead], plane_weights: np.ndarray, pixel_size_nm: float
) -> None:
    """Add many beads to plane spectra at once (same model as `bead_spectrum`).

    spectra[j] += sum_b w_bj A_b ramp_y,b (outer) ramp_x,b, evaluated as one
    matrix product per plane: (ramp_y^T * w_j) @ ramp_x. `plane_weights` has
    shape (n_beads, n_planes). Beads outside the grid contribute nothing.
    """
    size_px = spectra.shape[1]
    pixel_um, center = pixel_size_nm / 1000.0, size_px // 2
    positions = np.array([b.position_um[:2] for b in beads]).reshape(-1, 2) / pixel_um + center
    inside = np.all((positions >= 0) & (positions <= size_px - 1), axis=1)
    amplitudes = np.array([b.fluorophores for b in beads]) * inside
    ramp_y = np.exp(-2j * np.pi * np.outer(positions[:, 1], np.fft.fftfreq(size_px))).astype(np.complex64)
    ramp_x = np.exp(-2j * np.pi * np.outer(positions[:, 0], np.fft.rfftfreq(size_px))).astype(np.complex64)
    for j in np.flatnonzero(np.any(plane_weights != 0, axis=0)):
        on_plane = np.flatnonzero(plane_weights[:, j])  # each bead reaches only ~4 planes
        weights = (plane_weights[on_plane, j] * amplitudes[on_plane]).astype(np.complex64)
        spectra[j] += (ramp_y[on_plane].T * weights) @ ramp_x[on_plane]
