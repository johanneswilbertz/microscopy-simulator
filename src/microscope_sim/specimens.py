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

from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Protocol

import numpy as np

from microscope_sim.blobs import Blob
from microscope_sim.presets import SCATTERING_LENGTH_520NM_UM, WATER, ImmersionMedium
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


@dataclass(frozen=True, eq=False)
class PointCloud:
    """Many sub-resolution point sources of one dye, stored as arrays.

    Same optics as Beads (each point is a point source), but kept as NumPy
    arrays so that tens of thousands of points (e.g. a mitochondrial network
    drawn as dense chains of points) are moved and drawn in a few array
    operations. Compared by identity (arrays have no single truth value).
    """

    positions_um: np.ndarray  # (n, 3): x, y, z of each point
    fluorophores: np.ndarray  # (n,): molecules at each point
    label: str

    def translated(self, dx_um: float, dy_um: float, keep_within_um: float | None = None) -> "PointCloud":
        """Moved by (dx, dy); optionally only the points within keep_within_um of the origin (X and Y)."""
        moved_um = self.positions_um + (dx_um, dy_um, 0.0)
        if keep_within_um is not None:
            near = np.all(np.abs(moved_um[:, :2]) <= keep_within_um, axis=1)
            return PointCloud(moved_um[near], self.fluorophores[near], self.label)
        return PointCloud(moved_um, self.fluorophores, self.label)

    @property
    def z_extent_um(self) -> tuple[float, float]:
        z_um = self.positions_um[:, 2]
        return (float(z_um.min()), float(z_um.max())) if z_um.size else (0.0, 0.0)

    def within_z(self, low_um: float, high_um: float) -> "PointCloud":
        """Only the points at depths low_um <= z <= high_um."""
        keep = (self.positions_um[:, 2] >= low_um) & (self.positions_um[:, 2] <= high_um)
        return PointCloud(self.positions_um[keep], self.fluorophores[keep], self.label)


@dataclass(frozen=True, eq=False)
class Filaments:
    """Many thin labeled fibres of one dye (microtubules, actin bundles) as polylines.

    Filament i runs through vertices_um[starts[i]:starts[i + 1]] (at least two
    vertices each) and carries `fluorophores_per_um[i]` along its length. The
    fibres are only ~25 nm thick, far below any optical resolution, so they
    are drawn as lines: rasterize() spreads each segment over points spaced
    finer than the grid pixel (see _deposit_filaments). Stored as float32 to
    save memory; compared by identity, like PointCloud.
    """

    vertices_um: np.ndarray  # (n, 3) float32: x, y, z of each vertex
    starts: np.ndarray  # (m + 1,) int: first vertex of each filament, then n
    fluorophores_per_um: np.ndarray  # (m,) float32: dye molecules per um of fibre
    label: str

    def segments(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(start points, end points, fluorophores per um) of every straight segment, float64."""
        counts = np.diff(self.starts)
        last = self.starts[1:] - 1  # a filament's last vertex starts no segment
        first_of_pair = np.delete(np.arange(max(len(self.vertices_um) - 1, 0)), last[:-1])
        vertices = self.vertices_um.astype(np.float64)
        per_um = np.repeat(self.fluorophores_per_um.astype(np.float64), counts - 1)
        return vertices[first_of_pair], vertices[first_of_pair + 1], per_um

    @property
    def total_fluorophores(self) -> float:
        """Sum over segments of length x fluorophores per um."""
        a, b, per_um = self.segments()
        return float(np.sum(np.linalg.norm(b - a, axis=1) * per_um))

    @property
    def z_extent_um(self) -> tuple[float, float]:
        z_um = self.vertices_um[:, 2]
        return (float(z_um.min()), float(z_um.max())) if z_um.size else (0.0, 0.0)

    def translated(self, dx_um: float, dy_um: float, keep_within_um: float | None = None) -> "Filaments":
        """Moved by (dx, dy); optionally only filaments that reach within keep_within_um of the origin (X and Y)."""
        moved_um = self.vertices_um + np.array((dx_um, dy_um, 0.0), dtype=np.float32)
        if keep_within_um is None or not len(self.fluorophores_per_um):
            return Filaments(moved_um, self.starts, self.fluorophores_per_um, self.label)
        first = self.starts[:-1]
        low_um = np.minimum.reduceat(moved_um[:, :2], first, axis=0)
        high_um = np.maximum.reduceat(moved_um[:, :2], first, axis=0)
        keep = np.all((low_um <= keep_within_um) & (high_um >= -keep_within_um), axis=1)  # bounding boxes
        return self._subset(keep, moved_um)

    def within_z(self, low_um: float, high_um: float) -> "Filaments":
        """Only the (whole) filaments that reach depths between low_um and high_um."""
        if not len(self.fluorophores_per_um):
            return self
        z_um = self.vertices_um[:, 2]
        first = self.starts[:-1]
        keep = (np.maximum.reduceat(z_um, first) >= low_um) & (np.minimum.reduceat(z_um, first) <= high_um)
        return self._subset(keep, self.vertices_um)

    def _subset(self, keep: np.ndarray, vertices_um: np.ndarray) -> "Filaments":
        """The filaments selected by the boolean `keep`, with these vertex positions."""
        counts = np.diff(self.starts)
        return Filaments(vertices_um[np.repeat(keep, counts)], np.concatenate(([0], np.cumsum(counts[keep]))),
                         self.fluorophores_per_um[keep], self.label)


@dataclass(frozen=True, eq=False)
class SphereSet:
    """Many small, uniformly stained spheres of one dye (granules, nuclei), stored as arrays.

    Optically the same as Ellipsoids with equal semi-axes (each column through
    a pixel center is integrated exactly along Z), but thousands are drawn in a
    few array operations. Compared by identity, like PointCloud.
    """

    centers_um: np.ndarray  # (n, 3): x, y, z
    radii_um: np.ndarray  # (n,)
    fluorophores_per_um3: np.ndarray  # (n,)
    label: str

    @property
    def volumes_um3(self) -> np.ndarray:
        return 4.0 / 3.0 * np.pi * self.radii_um**3

    @property
    def half_depths_um(self) -> np.ndarray:
        """How far each object reaches above and below its center."""
        return self.radii_um

    @property
    def total_fluorophores(self) -> float:
        return float(np.sum(self.volumes_um3 * self.fluorophores_per_um3))

    @property
    def z_extent_um(self) -> tuple[float, float]:
        if not len(self.radii_um):
            return 0.0, 0.0
        z_um, half_um = self.centers_um[:, 2], self.half_depths_um
        return float(np.min(z_um - half_um)), float(np.max(z_um + half_um))

    def chords(self, index: np.ndarray, dx_um: np.ndarray, dy_um: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(Z offset of the middle, half-length) of the column through object `index` at lateral
        offset (dx, dy) from its center (half-length 0 outside)."""
        r_um = self.radii_um[index]
        return np.zeros_like(dx_um), r_um * np.sqrt(np.clip(1.0 - (dx_um**2 + dy_um**2) / r_um**2, 0.0, None))

    def _subset(self, keep: np.ndarray, centers_um: np.ndarray) -> "SphereSet":
        return replace(self, centers_um=centers_um[keep], radii_um=self.radii_um[keep],
                       fluorophores_per_um3=self.fluorophores_per_um3[keep])

    def translated(self, dx_um: float, dy_um: float, keep_within_um: float | None = None) -> "SphereSet":
        """Moved by (dx, dy); optionally only spheres reaching within keep_within_um of the origin (X and Y)."""
        moved_um = self.centers_um + (dx_um, dy_um, 0.0)
        if keep_within_um is None:
            return replace(self, centers_um=moved_um)
        return self._subset(np.all(np.abs(moved_um[:, :2]) - self.radii_um[:, None] <= keep_within_um, axis=1),
                            moved_um)

    def within_z(self, low_um: float, high_um: float) -> "SphereSet":
        """Only the spheres reaching depths between low_um and high_um."""
        z_um, half_um = self.centers_um[:, 2], self.half_depths_um
        return self._subset((z_um + half_um >= low_um) & (z_um - half_um <= high_um), self.centers_um)


@dataclass(frozen=True, eq=False)
class LensSet(SphereSet):
    """Many lens-shaped bodies (chloroplasts): oblate spheroids of equatorial radius radii_um
    and half-thickness thickness_ratio x radius along each one's unit axis `normals`.

    For a pixel at lateral offset u from the center, the points of the column z inside the
    spheroid satisfy |p|^2 / a^2 + (p.n)^2 (1/c^2 - 1/a^2) <= 1 with p = (u, z): a quadratic
    in z, so its exact Z interval follows from the roots.
    """

    normals: np.ndarray  # (n, 3) unit vectors: the short axis of each lens
    thickness_ratio: float  # c / a

    @property
    def volumes_um3(self) -> np.ndarray:
        return 4.0 / 3.0 * np.pi * self.radii_um**3 * self.thickness_ratio

    @property
    def half_depths_um(self) -> np.ndarray:
        nz2 = self.normals[:, 2] ** 2
        return self.radii_um * np.sqrt((1.0 - nz2) + self.thickness_ratio**2 * nz2)

    def chords(self, index, dx_um, dy_um):
        a2, n = self.radii_um[index] ** 2, self.normals[index]
        k = (1.0 / self.thickness_ratio**2 - 1.0) / a2
        m = dx_um * n[:, 0] + dy_um * n[:, 1]
        qa, qb = 1.0 / a2 + k * n[:, 2] ** 2, 2.0 * k * m * n[:, 2]
        qc = (dx_um**2 + dy_um**2) / a2 + k * m**2 - 1.0
        return -qb / (2.0 * qa), np.sqrt(np.clip(qb**2 - 4.0 * qa * qc, 0.0, None)) / (2.0 * qa)

    def _subset(self, keep: np.ndarray, centers_um: np.ndarray) -> "LensSet":
        return replace(super()._subset(keep, centers_um), normals=self.normals[keep])


class TissueLayer(Protocol):
    """A continuous stained tissue described per pixel column (e.g. worm.WormLayer).

    `columns(x_um, y_um)` gets the pixel-center coordinates of a grid (1D, along
    X and Y) and returns the rows and columns it covers plus, for each covered
    pixel, a few stained intervals along Z: [(z_low, z_high, density per um^3)],
    each a 2D array over the covered box (empty intervals have z_high <= z_low).
    Tissues made of many separate parts (TubeLayer) give `column_boxes` instead:
    the same per part, each over its own small box (rows, columns, [one interval]).
    A density that is costly to compute (a fine cell pattern) may be given as a
    function instead: density(meets) gets a boolean array over the box, the pixels
    whose interval meets the planes being drawn, and returns the density array,
    which then only has to be right there (rasterize draws a few planes at a time).
    """

    label: str

    @property
    def z_extent_um(self) -> tuple[float, float]: ...

    def translated(self, dx_um: float, dy_um: float, keep_within_um: float | None = None) -> "TissueLayer": ...

    def columns(self, x_um: np.ndarray, y_um: np.ndarray) -> tuple[slice, slice, list]: ...


@dataclass(frozen=True, eq=False)
class TubeLayer:
    """Uniformly stained tubes lying flat, each at one depth (blood vessels): a sparse TissueLayer.

    Tube i follows the polyline paths_um[i] (x, y vertices) at depth z_um[i]
    with radius radii_um[i]. Through a pixel at distance rho from the polyline
    the tube spans z +/- sqrt(r^2 - rho^2): exact for a horizontal cylinder,
    with rounded ends and bends (rho is the distance to the nearest point of
    the polyline, so joints are never counted twice).
    """

    paths_um: tuple[np.ndarray, ...]
    z_um: np.ndarray
    radii_um: np.ndarray
    density_per_um3: float
    label: str
    offset_um: tuple[float, float] = (0.0, 0.0)

    @property
    def total_fluorophores(self) -> float:
        """Density x pi r^2 x length, summed over the tubes (without the rounded ends)."""
        lengths_um = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in self.paths_um])
        return float(np.sum(self.density_per_um3 * np.pi * self.radii_um**2 * lengths_um))

    @property
    def z_extent_um(self) -> tuple[float, float]:
        return float(np.min(self.z_um - self.radii_um)), float(np.max(self.z_um + self.radii_um))

    def translated(self, dx_um: float, dy_um: float, keep_within_um: float | None = None) -> "TubeLayer":
        return replace(self, offset_um=(self.offset_um[0] + dx_um, self.offset_um[1] + dy_um))

    def column_boxes(self, x_um: np.ndarray, y_um: np.ndarray):
        """Per tube on the grid: its box (rows, columns) and [(z_low, z_high, density)] over it."""
        x_um, y_um = x_um - self.offset_um[0], y_um - self.offset_um[1]
        for path_um, z_um, r_um in zip(self.paths_um, self.z_um, self.radii_um):
            found = _tube_columns(path_um, float(r_um), x_um, y_um)
            if found is not None:
                rows, cols, half_um = found
                yield rows, cols, [(z_um - half_um, z_um + half_um, np.where(half_um > 0, self.density_per_um3, 0.0))]


def _tube_columns(path_um: np.ndarray, r_um: float, x_um: np.ndarray, y_um: np.ndarray):
    """The polyline's bounding box on the grid (rows, columns) and the tube's half-length over
    it (0 farther than r from the polyline), or None. Each segment updates its own part."""
    (c0, c1), (r0, r1) = (np.searchsorted(v, (path_um[:, i].min() - r_um, path_um[:, i].max() + r_um))
                          for i, v in enumerate((x_um, y_um)))
    if c1 <= c0 or r1 <= r0:
        return None
    xs, ys = x_um[c0:c1], y_um[r0:r1]
    dist_um = np.full((r1 - r0, c1 - c0), np.inf)
    for a, b in zip(path_um[:-1], path_um[1:]):
        sc0, sc1 = np.searchsorted(xs, (min(a[0], b[0]) - r_um, max(a[0], b[0]) + r_um))
        sr0, sr1 = np.searchsorted(ys, (min(a[1], b[1]) - r_um, max(a[1], b[1]) + r_um))
        if sc1 <= sc0 or sr1 <= sr0:
            continue
        px, py = xs[None, sc0:sc1] - a[0], ys[sr0:sr1, None] - a[1]
        ab = b - a
        t = np.clip((px * ab[0] + py * ab[1]) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        box = dist_um[sr0:sr1, sc0:sc1]
        np.minimum(box, np.hypot(px - t * ab[0], py - t * ab[1]), out=box)
    return slice(r0, r1), slice(c0, c1), np.sqrt(np.clip(r_um**2 - dist_um**2, 0.0, None))



@dataclass(frozen=True)
class LivingCell:
    """One living cell that can react to light (phototoxicity.py).

    `body`: its outline and cytosol; `mito_points`: (start, stop) of its
    mitochondria in the specimen's first point cloud.
    """

    body: Blob
    mito_points: tuple[int, int] = (0, 0)

    @property
    def center_um(self) -> tuple[float, float]:
        return self.body.center_um


@dataclass(frozen=True)
class Specimen:
    """A fluorescent specimen built from beads, ellipsoids, irregular blobs (blobs.py),
    point clouds and filaments."""

    name: str
    beads: tuple[Bead, ...] = ()
    ellipsoids: tuple[Ellipsoid, ...] = ()
    blobs: tuple[Blob, ...] = ()
    clouds: tuple[PointCloud, ...] = ()
    # Living cells react to light (phototoxicity.py); empty for fixed samples and beads.
    living_cells: tuple[LivingCell, ...] = ()
    # What the specimen sits in (presets.SPECIMEN_MEDIA): limits the collected light.
    medium: ImmersionMedium = WATER
    # The specimen's matter for transmitted light (phase_object.py): the same
    # geometry as unit-density volumes, labeled by structure (cytoplasm, nucleus,
    # ...; presets.STRUCTURE_REFRACTIVE_INDEX). Rasterized, each voxel holds the
    # structure's volume in um^3. Includes unstained cells. None: nothing to see.
    transparent: "Specimen | None" = None
    # Thin labeled fibres (microtubules, actin), drawn as lines.
    filaments: tuple[Filaments, ...] = ()
    # Many small spheres (granules, nuclei) and continuous tissues (worm muscle, gut).
    spheres: tuple[SphereSet, ...] = ()
    layers: tuple[TissueLayer, ...] = ()
    # Scattering length of the emitted light at 520 nm (presets.SCATTERING_LENGTH_520NM_UM); None: clear.
    scattering_length_um: float | None = None
    # Cells whose single mRNAs move (mrna.MrnaCells); the moving mRNAs are not part of the static
    # specimen: the microscope draws them on top (mrna.MrnaSimulation, point_sources.py). Kept only here,
    # not by `only`, `within_z` or `translated` (they build the static specimen that is imaged).
    mrna: "object | None" = None

    @cached_property
    def _hash(self) -> int:
        return hash((self.name, self.beads, self.ellipsoids, self.blobs, self.clouds, self.living_cells,
                     self.medium, self.transparent, self.filaments, self.spheres, self.layers,
                     self.scattering_length_um, self.mrna))

    def __hash__(self) -> int:
        """Hash computed once: specimens with thousands of beads are cache keys."""
        return self._hash

    @cached_property
    def labels(self) -> tuple[str, ...]:
        """Dyes present in the specimen, in a fixed order (computed once: a specimen never changes,
        and walking thousands of objects on every call slowed each frame by ~10 ms)."""
        objects = (*self.beads, *self.ellipsoids, *self.blobs, *self.clouds, *self.filaments, *self.spheres,
                   *self.layers)
        return tuple(sorted({o.label for o in objects}))

    def only(self, label: str) -> "Specimen":
        """The part of the specimen stained with one dye (each dye is imaged with its own PSF)."""
        return Specimen(
            f"{self.name} [{label}]",
            tuple(b for b in self.beads if b.label == label),
            tuple(e for e in self.ellipsoids if e.label == label),
            tuple(b for b in self.blobs if b.label == label),
            tuple(c for c in self.clouds if c.label == label),
            medium=self.medium,
            filaments=tuple(f for f in self.filaments if f.label == label),
            spheres=tuple(s for s in self.spheres if s.label == label),
            layers=tuple(t for t in self.layers if t.label == label),
            scattering_length_um=self.scattering_length_um,
        )

    @property
    def z_range_um(self) -> tuple[float, float]:
        """Lowest and highest Z reached by any part of the specimen."""
        lows = [b.position_um[2] for b in self.beads]
        highs = list(lows)
        for e in (*self.ellipsoids, *self.blobs, *(c for c in self.clouds if len(c.fluorophores)),
                  *(f for f in self.filaments if len(f.fluorophores_per_um)),
                  *(s for s in self.spheres if len(s.radii_um)), *self.layers):
            low_um, high_um = e.z_extent_um
            lows.append(low_um)
            highs.append(high_um)
        return min(lows), max(highs)

    def within_z(self, low_um: float, high_um: float) -> "Specimen":
        """The stained objects that reach depths between low_um and high_um.

        Cheap culling before drawing a few planes of a thick specimen: objects
        entirely above or below are left out (the drawing itself still keeps
        only the material inside its planes). Matter and living cells are dropped.
        """
        def reaches(extent_um):
            return extent_um[1] >= low_um and extent_um[0] <= high_um
        return Specimen(
            self.name,
            tuple(b for b in self.beads if low_um <= b.position_um[2] <= high_um),
            tuple(e for e in self.ellipsoids if reaches(e.z_extent_um)),
            tuple(b for b in self.blobs if reaches(b.z_extent_um)),
            tuple(c.within_z(low_um, high_um) for c in self.clouds),
            medium=self.medium,
            filaments=tuple(f.within_z(low_um, high_um) for f in self.filaments),
            spheres=tuple(s.within_z(low_um, high_um) for s in self.spheres),
            layers=tuple(t for t in self.layers if reaches(t.z_extent_um)),
            scattering_length_um=self.scattering_length_um,
        )

    @cached_property
    def _bead_xy_um(self) -> np.ndarray:
        """(n_beads, 2) array of bead X, Y positions, for fast selection."""
        return np.array([b.position_um[:2] for b in self.beads], dtype=float).reshape(-1, 2)

    def translated(self, dx_um: float, dy_um: float, keep_beads_within_um: float | None = None) -> "Specimen":
        """The same specimen moved by (dx, dy) in the sample plane (a stage movement).

        With `keep_beads_within_um`, only beads that land within that distance
        of the origin (in X and Y) are kept: a field of view needs only its own
        beads, and moving thousands of others costs time.
        """
        def shift(p):
            return (p[0] + dx_um, p[1] + dy_um, p[2])
        beads = self.beads
        if keep_beads_within_um is not None and beads:
            moved_um = self._bead_xy_um + (dx_um, dy_um)
            near = np.flatnonzero(np.all(np.abs(moved_um) <= keep_beads_within_um, axis=1))
            beads = tuple(beads[i] for i in near)
        return Specimen(
            self.name,
            tuple(replace(b, position_um=shift(b.position_um)) for b in beads),
            tuple(replace(e, center_um=shift(e.center_um)) for e in self.ellipsoids),
            tuple(b.translated(dx_um, dy_um) for b in self.blobs),
            tuple(c.translated(dx_um, dy_um, keep_beads_within_um) for c in self.clouds),
            tuple(replace(c, body=c.body.translated(dx_um, dy_um)) for c in self.living_cells),
            self.medium,
            None if self.transparent is None else self.transparent.translated(dx_um, dy_um, keep_beads_within_um),
            tuple(f.translated(dx_um, dy_um, keep_beads_within_um) for f in self.filaments),
            tuple(s.translated(dx_um, dy_um, keep_beads_within_um) for s in self.spheres),
            tuple(t.translated(dx_um, dy_um, keep_beads_within_um) for t in self.layers),
            self.scattering_length_um,
        )


# --- Specimen generators ---------------------------------------------------

def bead_slide(
    n_beads: int, field_um: float, seed: int, z_um: float = 0.0, fluorophores: float = 2000.0,
    labels: tuple[str, ...] = ("EGFP",), diameter_um: float = 0.1,
) -> Specimen:
    """Sub-resolution beads scattered on one plane: the standard PSF test sample.

    With several labels, every bead carries all dyes (like multi-color
    calibration beads), so all channels show the same points. For transmitted
    light each bead is a polystyrene sphere of `diameter_um` in water.
    """
    rng = np.random.default_rng(seed)
    xy_um = rng.uniform(-field_um / 2, field_um / 2, size=(n_beads, 2))
    beads = tuple(Bead((float(x), float(y), z_um), fluorophores, label) for x, y in xy_um for label in labels)
    volume_um3 = np.pi / 6.0 * diameter_um**3
    matter = Specimen("Bead slide (matter)", tuple(Bead((float(x), float(y), z_um), volume_um3, "polystyrene")
                                                   for x, y in xy_um), medium=WATER)
    return Specimen(name="Fluorescent bead slide", beads=beads, medium=WATER, transparent=matter)



def bead_block(
    seed: int, thickness_um: float, field_um: float, beads_per_um3: float = 1 / 400,
    labels: tuple[str, ...] = ("DAPI", "EGFP", "mCherry"), fluorophores: float = 2000.0,
) -> Specimen:
    """Sub-resolution beads of one color each, spread at random through a gel block that
    rests on the coverslip (agarose: refractive index ~ water).

    The standard sample for seeing widefield haze: every bead out of focus still sends all
    its light to the camera, spread over a blur that grows with its distance from focus,
    so a thick block adds a background from every depth. `beads_per_um3` is per color;
    the block should be wider than the stage travel plus the largest field. Beads are
    stored as point clouds (hundreds of thousands of them).
    """
    rng = np.random.default_rng(seed)
    clouds = []
    for label in labels:
        n = int(rng.poisson(beads_per_um3 * field_um**2 * thickness_um))
        positions_um = np.column_stack((rng.uniform(-field_um / 2, field_um / 2, (n, 2)),
                                        rng.uniform(0.0, thickness_um, n)))
        clouds.append(PointCloud(positions_um, np.full(n, fluorophores), label))
    return Specimen(name="Thick bead block", clouds=tuple(clouds), medium=WATER,
                    scattering_length_um=SCATTERING_LENGTH_520NM_UM["agarose gel"])


def microsphere_slide(
    seed: int, medium: ImmersionMedium = WATER, n_per_material: int = 250, field_um: float = 450.0,
    diameter_um: float = 3.0, materials: tuple[str, ...] = ("polystyrene", "silica"),
) -> Specimen:
    """Unstained microspheres of several materials resting on the coverslip, mixed in one field.

    A transmitted-light test sample: no fluorescence. The spheres' contrast
    is their index difference to the medium: in water both materials are
    visible; in a glycerol mountant (n ~1.46) silica nearly vanishes while
    polystyrene (1.59) stays visible. Spheres do not overlap (rejection sampling).
    """
    rng = np.random.default_rng(seed)
    radius_um = diameter_um / 2
    n_total = n_per_material * len(materials)
    centers_um, placed = np.empty((n_total, 2)), 0
    while placed < n_total:
        candidate = rng.uniform(-field_um / 2, field_um / 2, size=2)
        gaps_um = np.hypot(*(centers_um[:placed] - candidate).T)
        if not placed or gaps_um.min() >= diameter_um:
            centers_um[placed] = candidate
            placed += 1
    spheres = tuple(
        Ellipsoid((float(x), float(y), radius_um), (radius_um,) * 3, 1.0, label=materials[i % len(materials)])
        for i, (x, y) in enumerate(centers_um)
    )
    name = f"Microspheres {diameter_um:g} um ({' + '.join(materials)}) in {medium.name.lower()}"
    return Specimen(name, medium=medium, transparent=Specimen(f"{name} (matter)", ellipsoids=spheres, medium=medium))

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
    linear_z_beads: bool = False,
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

    `linear_z_beads` (quick previews, coarse planes): beads shared linearly
    between the two nearest planes. Cubic weights are partly negative; on
    planes far apart a bead in focus on such a plane shows as a dark pixel.
    """
    z_planes_um = np.asarray(z_planes_um, dtype=float)
    dz_um = float(z_planes_um[1] - z_planes_um[0]) if z_planes_um.size > 1 else 1.0
    grid = _Grid(pixel_size_nm / 1000.0, size_px, float(z_planes_um[0]), dz_um, z_planes_um.size)
    # Drawn in single precision (rounding ~1e-7, invisible) and returned without a copy: in double precision
    # a 40-plane 1280-pixel grid briefly needed 500 MB plus its 250 MB single-precision copy, and late in a
    # long browser session that 500 MB request failed ("Unable to allocate 500 MiB"; DESIGN §4, Phase 1).
    volume = np.zeros((grid.n_z, size_px, size_px), dtype=np.float32)
    for ellipsoid in specimen.ellipsoids:
        if _overlaps_grid(ellipsoid, grid):
            _deposit_ellipsoid(volume, ellipsoid, grid)
    for blob in specimen.blobs:
        _deposit_blob(volume, blob, grid)
    if include_beads:
        for bead in specimen.beads:
            _deposit_bead(volume, bead, grid, linear_z_beads)
    for cloud in specimen.clouds:  # always drawn on the grid: far too many points for exact placement
        _deposit_points(volume, cloud.positions_um, cloud.fluorophores, grid)
    for filaments in specimen.filaments:
        _deposit_filaments(volume, filaments, grid)
    for spheres in specimen.spheres:
        _deposit_spheres(volume, spheres, grid)
    for layer in specimen.layers:
        _deposit_layer(volume, layer, grid)
    return volume


def peak_column_density_per_um2(
    specimen: Specimen, half_extent_um: float, z_range_um: tuple[float, float], tile_um: float = 2.0,
) -> float:
    """Peak fluorophores per um^2 seen from above: the specimen summed along Z over
    `z_range_um` and over tile_um x tile_um tiles, the densest tile within
    +/- half_extent_um of the slide center.

    Coarse on purpose (a few tiles per cell, three thick slabs): it tells how
    bright a dye can look in the best spot of the slide, cheaply, without
    imaging it (see VirtualMicroscope.visible_dyes).
    """
    low_um, high_um = z_range_um
    planes_um = low_um + (np.arange(3) + 0.5) * (high_um - low_um) / 3
    size_px = 2 * int(np.ceil(half_extent_um / tile_um))
    column = rasterize(specimen, tile_um * 1000.0, size_px, planes_um).sum(axis=0)
    return float(column.max()) / tile_um**2


def _overlaps_grid(ellipsoid: Ellipsoid, grid: _Grid) -> bool:
    """Cheap bounding-box test: could any part of the ellipsoid land on the grid?"""
    half_grid_um = (grid.size_px // 2 + 1) * grid.pixel_um
    half_x_um, half_y_um = ellipsoid.half_extent_xy_um
    cx, cy, _ = ellipsoid.center_um
    return abs(cx) - half_x_um < half_grid_um and abs(cy) - half_y_um < half_grid_um


def _deposit_bead(volume: np.ndarray, bead: Bead, grid: _Grid, linear_z: bool = False) -> None:
    """Bilinear in XY, cubic (or with `linear_z` linear) in Z; total amount and centroid are preserved."""
    iz, iy, ix = grid.continuous_index(*bead.position_um)
    y0, x0 = int(np.floor(iy)), int(np.floor(ix))
    fy, fx = iy - y0, ix - x0
    if linear_z:
        first = int(np.floor(iz))
        z_weights = (1.0 - (iz - first), iz - first)
    else:
        first, z_weights = cubic_weights(float(iz))
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            if not (0 <= y0 + dy < grid.size_px and 0 <= x0 + dx < grid.size_px):
                continue
            for dz, wz in enumerate(z_weights):
                if 0 <= first + dz < grid.n_z:
                    volume[first + dz, y0 + dy, x0 + dx] += bead.fluorophores * wy * wx * wz


def _deposit_points(volume: np.ndarray, positions_um: np.ndarray, amounts: np.ndarray, grid: _Grid) -> None:
    """Many points at once: nearest pixel in XY, shared linearly between the two nearest Z planes.

    Coarser than _deposit_bead (bilinear XY, cubic Z), and 8x less work: a
    point moves by at most half a grid pixel, far below the optical blur, so
    lines made of points (mitochondria) look the same. Total amount and the
    Z centroid are preserved exactly.
    """
    if not len(amounts):
        return
    iz, iy, ix = grid.continuous_index(positions_um[:, 0], positions_um[:, 1], positions_um[:, 2])
    rows, cols = np.rint(iy).astype(np.intp), np.rint(ix).astype(np.intp)
    k = np.floor(iz).astype(np.intp)
    t = iz - k
    inside = (rows >= 0) & (rows < grid.size_px) & (cols >= 0) & (cols < grid.size_px)
    pixel = rows * grid.size_px + cols
    indices, weights = [], []
    for plane, weight in ((k, 1.0 - t), (k + 1, t)):
        ok = inside & (plane >= 0) & (plane < grid.n_z)
        indices.append(plane[ok] * grid.size_px * grid.size_px + pixel[ok])
        weights.append((amounts * weight)[ok])
    indices = np.concatenate(indices)
    if indices.size:  # add only over the span of voxels hit (cheap for small batches)
        low = int(indices.min())
        volume.reshape(-1)[low:int(indices.max()) + 1] += np.bincount(indices - low, np.concatenate(weights))


FILAMENT_POINTS_PER_PIXEL = 2  # points per grid pixel along a filament
FILAMENT_BATCH_POINTS = 400_000  # points drawn at once (limits temporary memory)


def _deposit_filaments(volume: np.ndarray, filaments: Filaments, grid: _Grid) -> None:
    """Draw filaments as lines of points, at least FILAMENT_POINTS_PER_PIXEL per grid pixel.

    A segment of length L is cut into n = ceil(L / spacing) equal pieces; each
    piece's L / n x fluorophores per um sits at the piece's center. Pieces
    never share an end, so vertices are not counted twice and the total is
    exact for any pixel size. The spacing follows the grid pixel
    (magnification-aware): fine enough that the line looks continuous, but
    no finer than needed. Segments wholly off the grid are skipped.
    """
    a, b, per_um = filaments.segments()
    half_um = (grid.size_px // 2 + 1) * grid.pixel_um
    near = np.ones(len(per_um), dtype=bool)
    for axis in (0, 1):
        near &= (np.minimum(a[:, axis], b[:, axis]) < half_um) & (np.maximum(a[:, axis], b[:, axis]) > -half_um)
    a, step_um, per_um = a[near], (b - a)[near], per_um[near]
    length_um = np.linalg.norm(step_um, axis=1)
    n = np.maximum(1, np.ceil(length_um * FILAMENT_POINTS_PER_PIXEL / grid.pixel_um)).astype(np.intp)
    first_point = np.cumsum(n) - n  # index of each segment's first point
    amount = length_um * per_um / n  # per point
    first = 0
    while first < len(n):  # whole segments per batch
        last = max(first + 1, int(np.searchsorted(first_point, first_point[first] + FILAMENT_BATCH_POINTS)))
        segment = np.repeat(np.arange(first, last), n[first:last])
        piece = np.arange(segment.size) + first_point[first] - first_point[segment]
        fraction = (piece + 0.5) / n[segment]
        _deposit_points(volume, a[segment] + fraction[:, None] * step_um[segment], amount[segment], grid)
        first = last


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

    amount_per_um = np.full_like(half_length_um, ellipsoid.fluorophores_per_um3 * grid.pixel_um**2)
    _deposit_columns(volume[:, y_px[0]:y_px[-1] + 1, x_px[0]:x_px[-1] + 1], z_low_um, z_high_um, amount_per_um, grid)


def _deposit_columns(target, z_low_um, z_high_um, amount_per_um, grid: _Grid) -> None:
    """Add material spread uniformly along each pixel's column [z_low, z_high].

    Each plane j receives amount per um x the length of the column inside its
    slab [z_j - dz/2, z_j + dz/2], so the Z integral is exact.
    """
    inside = z_high_um > z_low_um  # pixels the object covers at all
    if not inside.any():
        return
    j_first = max(0, int(np.floor((z_low_um[inside].min() - grid.z0_um) / grid.dz_um + 0.5)))
    j_last = min(grid.n_z - 1, int(np.floor((z_high_um[inside].max() - grid.z0_um) / grid.dz_um + 0.5)))
    top_um = np.where(inside, z_high_um, -np.inf)
    row_top_um, col_top_um = top_um.max(axis=1), top_um.max(axis=0)
    for j in range(j_first, j_last + 1):  # only the slabs the object reaches
        slab_low_um = grid.z0_um + (j - 0.5) * grid.dz_um
        rows, cols = np.flatnonzero(row_top_um > slab_low_um), np.flatnonzero(col_top_um > slab_low_um)
        if rows.size == 0 or cols.size == 0:
            break  # no column reaches this slab, so none reaches higher ones either
        box = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))  # tall part only
        overlap_um = np.minimum(z_high_um[box], slab_low_um + grid.dz_um)
        overlap_um -= np.maximum(z_low_um[box], slab_low_um)
        np.clip(overlap_um, 0.0, None, out=overlap_um)
        overlap_um *= amount_per_um[box]
        target[j][box] += overlap_um


SPHERE_BATCH_PAIRS = 400_000  # (sphere, pixel) pairs drawn at once (limits temporary memory)


def _deposit_spheres(volume: np.ndarray, spheres: SphereSet, grid: _Grid) -> None:
    """Draw many spheres (or lenses): the exact Z extent of each through each pixel center it covers.

    Each object's sampled volume is rescaled to its true volume, so its total
    is exact at any pixel size; an object smaller than a pixel (no pixel center
    inside) becomes one column through its center at its nearest pixel. Objects
    wholly off the grid are skipped; parts beyond the edge are dropped.
    """
    center, half_um = grid.size_px // 2, (grid.size_px // 2 + 1) * grid.pixel_um
    near = np.all(np.abs(spheres.centers_um[:, :2]) - spheres.radii_um[:, None] < half_um, axis=1)
    spheres = spheres._subset(near, spheres.centers_um)
    c_um, r_um = spheres.centers_um, spheres.radii_um
    first = np.floor((c_um[:, :2] - r_um[:, None]) / grid.pixel_um).astype(np.intp) + center  # (x, y)
    width = np.ceil((c_um[:, :2] + r_um[:, None]) / grid.pixel_um).astype(np.intp) + center - first + 1
    pairs = width[:, 0] * width[:, 1]
    start = 0
    while start < len(r_um):  # whole objects per batch
        stop = max(start + 1, int(np.searchsorted(np.cumsum(pairs[start:]), SPHERE_BATCH_PAIRS)) + start)
        _deposit_sphere_batch(volume, spheres, np.arange(start, stop), first[start:stop], width[start:stop], grid)
        start = stop


def _deposit_sphere_batch(volume, spheres: SphereSet, index, first, width, grid: _Grid) -> None:
    """One batch of `_deposit_spheres`: every (object, pixel) pair of the objects' bounding boxes."""
    center, n = grid.size_px // 2, len(index)
    c_um = spheres.centers_um[index]
    counts = width[:, 0] * width[:, 1]
    obj = np.repeat(np.arange(n), counts)
    k = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    col, row = first[obj, 0] + k % width[obj, 0], first[obj, 1] + k // width[obj, 0]
    dx_um, dy_um = (col - center) * grid.pixel_um - c_um[obj, 0], (row - center) * grid.pixel_um - c_um[obj, 1]
    offset_um, half_um = spheres.chords(index[obj], dx_um, dy_um)
    total = spheres.volumes_um3[index] * spheres.fluorophores_per_um3[index]  # fluorophores per object
    sampled_um3 = np.bincount(obj, 2.0 * half_um * grid.pixel_um**2, minlength=n)
    per_um = np.where(sampled_um3 > 0, total / np.where(sampled_um3 > 0, sampled_um3, 1.0), 0.0)
    amount_per_um = per_um[obj] * grid.pixel_um**2
    missed = np.flatnonzero(sampled_um3 == 0)  # smaller than a pixel: one column at the nearest pixel
    depth_um = spheres.half_depths_um[index[missed]]
    col = np.concatenate((col, np.rint(c_um[missed, 0] / grid.pixel_um).astype(np.intp) + center))
    row = np.concatenate((row, np.rint(c_um[missed, 1] / grid.pixel_um).astype(np.intp) + center))
    z_um = np.concatenate((c_um[obj, 2] + offset_um, c_um[missed, 2]))
    half_um = np.concatenate((half_um, depth_um))
    amount_per_um = np.concatenate((amount_per_um, total[missed] / (2.0 * depth_um)))
    ok = (half_um > 0) & (col >= 0) & (col < grid.size_px) & (row >= 0) & (row < grid.size_px)
    _deposit_column_list(volume, (row * grid.size_px + col)[ok], (z_um - half_um)[ok], (z_um + half_um)[ok],
                         amount_per_um[ok], grid)


def _deposit_column_list(volume, pixel, z_low_um, z_high_um, amount_per_um, grid: _Grid) -> None:
    """Like _deposit_columns, for a list of (flat pixel index, column) pairs: each plane j
    receives amount per um x the length of the column inside its slab (exact Z integral)."""
    j_low = np.maximum(np.floor((z_low_um - grid.z0_um) / grid.dz_um + 0.5).astype(np.intp), 0)
    j_high = np.minimum(np.floor((z_high_um - grid.z0_um) / grid.dz_um + 0.5).astype(np.intp), grid.n_z - 1)
    keep = j_high >= j_low
    pixel, z_low_um, z_high_um, amount_per_um = pixel[keep], z_low_um[keep], z_high_um[keep], amount_per_um[keep]
    j_low, j_high = j_low[keep], j_high[keep]
    flat = volume.reshape(-1)
    for k in range(int((j_high - j_low).max()) + 1 if j_low.size else 0):
        # Every column at once (no subsetting: most columns of a thick tissue reach every plane of
        # a chunk); columns that end before plane j_low + k get weight 0.
        j = np.minimum(j_low + k, j_high)
        slab_low_um = grid.z0_um + (j - 0.5) * grid.dz_um
        overlap_um = np.minimum(z_high_um, slab_low_um + grid.dz_um)
        overlap_um -= np.maximum(z_low_um, slab_low_um)
        np.clip(overlap_um, 0.0, None, out=overlap_um)
        overlap_um *= amount_per_um
        overlap_um[j_low + k > j_high] = 0.0
        np.add.at(flat, j * grid.size_px**2 + pixel, overlap_um)


# Column intervals of the tissue layers drawn last, within a memory budget: one view needs up to ~70 MB
# (the worm at 40x: its muscle shell at full resolution 35 MB, the gut 15 MB, the coarse haze grids the rest).
COLUMN_CACHE_MB = 128.0
_column_cache: OrderedDict = OrderedDict()  # (id(layer), size_px, pixel_um) -> (layer, parts, MB)


def _layer_columns(layer: TissueLayer, grid: _Grid) -> list:
    """A tissue's stained Z intervals through each pixel center of the grid (TissueLayer.columns, or
    its separate parts), kept for the last layers and grids: they depend on X and Y only, while a
    thick specimen is drawn in many chunks of planes (the worm's muscle shell took ~0.45 s per
    chunk, ~55 % of a 20 um focus step at 40x). The layer is kept with them, so its id stays unique."""
    key = (id(layer), grid.size_px, grid.pixel_um)
    if key not in _column_cache:
        coords_um = (np.arange(grid.size_px) - grid.size_px // 2) * grid.pixel_um
        if hasattr(layer, "column_boxes"):  # made of separate parts, each over its own box
            parts = list(layer.column_boxes(coords_um, coords_um))  # a generator: used more than once
        else:
            parts = [layer.columns(coords_um, coords_um)]
        _column_cache[key] = (layer, parts, _columns_mb(parts))
        while len(_column_cache) > 1 and sum(entry[2] for entry in _column_cache.values()) > COLUMN_CACHE_MB:
            _column_cache.popitem(last=False)
    _column_cache.move_to_end(key)
    return _column_cache[key][1]


def _columns_mb(parts: list) -> float:
    """Memory of column intervals: their arrays, and those a density drawn on request holds (closure)."""
    arrays = {}
    for _rows, _cols, intervals in parts:
        for value in (v for interval in intervals for v in interval):
            cells = getattr(value, "__closure__", None) or ()
            for item in (value, *(cell.cell_contents for cell in cells)):
                if isinstance(item, np.ndarray):
                    base = item if item.base is None else item.base
                    arrays[id(base)] = getattr(base, "nbytes", item.nbytes)
    return sum(arrays.values()) / 1e6


def _deposit_layer(volume: np.ndarray, layer: TissueLayer, grid: _Grid) -> None:
    """A continuous tissue: its stained Z intervals through each pixel center (see TissueLayer)."""
    low_um = grid.z0_um - grid.dz_um / 2
    high_um = low_um + grid.n_z * grid.dz_um
    for rows, cols, intervals in _layer_columns(layer, grid):
        for z_low_um, z_high_um, density_per_um3 in intervals:
            if callable(density_per_um3):  # computed on request, only where the planes are
                meets = (z_high_um > z_low_um) & (z_high_um > low_um) & (z_low_um < high_um)
                if not meets.any():
                    continue
                density_per_um3 = density_per_um3(meets)
            _deposit_columns(volume[:, rows, cols], z_low_um, z_high_um, density_per_um3 * grid.pixel_um**2, grid)


def _deposit_blob(volume: np.ndarray, blob: Blob, grid: _Grid) -> None:
    """Irregular textured compartment: outline, height and density at pixel centers (blobs.py)."""
    center, radius_um = grid.size_px // 2, blob.max_radius_um
    cx, cy = blob.center_um

    def pixel_range(c_um):
        first = max(0, int(np.floor((c_um - radius_um) / grid.pixel_um)) + center)
        return np.arange(first, min(grid.size_px, int(np.ceil((c_um + radius_um) / grid.pixel_um)) + center + 1))
    x_px, y_px = pixel_range(cx), pixel_range(cy)
    if x_px.size == 0 or y_px.size == 0:
        return
    x_um, y_um = (x_px - center) * grid.pixel_um - cx, (y_px - center) * grid.pixel_um - cy
    dx, dy = np.meshgrid(x_um, y_um)
    rho = blob.normalized_radius(dx, dy)
    rows, cols = np.flatnonzero((rho < 1).any(axis=1)), np.flatnonzero((rho < 1).any(axis=0))
    if rows.size == 0:
        return
    rows, cols = slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)  # crop to the outline
    x_px, y_px, x_um, y_um = x_px[cols], y_px[rows], x_um[cols], y_um[rows]
    dx, dy, rho = dx[rows, cols], dy[rows, cols], rho[rows, cols]
    z_low_um, z_high_um = blob.column_um(dx, dy, rho)
    amount_per_um = blob.density(x_um, y_um, rho, grid.pixel_um) * grid.pixel_um**2
    target = volume[:, y_px[0]:y_px[-1] + 1, x_px[0]:x_px[-1] + 1]
    _deposit_columns(target, z_low_um, z_high_um, amount_per_um, grid)
    if blob.excluded is not None and blob.excluded_factor != 1.0:
        _remove_excluded(target, blob, dx, dy, z_low_um, z_high_um, amount_per_um, grid)


def _remove_excluded(target, blob: Blob, dx_um, dy_um, z_low_um, z_high_um, amount_per_um, grid: _Grid) -> None:
    """Take (1 - factor) of the stain back out where the column passes through the
    excluded compartment (e.g. a cytoplasmic dye inside the nucleus)."""
    inner = blob.excluded
    ex, ey = inner.center_um
    rho = inner.normalized_radius(dx_um - ex, dy_um - ey)
    if not (rho < 1).any():
        return
    inner_low_um, inner_high_um = inner.column_um(dx_um - ex, dy_um - ey, rho)
    inner_low_um = np.maximum(inner_low_um, z_low_um)  # only where the cell itself has stain
    inner_high_um = np.minimum(inner_high_um, z_high_um)
    inner_high_um = np.where(inner_high_um > inner_low_um, inner_high_um, inner_low_um)
    _deposit_columns(target, inner_low_um, inner_high_um, -(1.0 - blob.excluded_factor) * amount_per_um, grid)
    np.clip(target, 0.0, None, out=target)  # round-off only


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
