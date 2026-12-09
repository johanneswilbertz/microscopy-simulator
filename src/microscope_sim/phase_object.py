"""Unstained matter in transmitted light: optical path difference and phase, layer by layer.

Physical model
--------------
Unstained cells absorb almost no light; they delay it. A layer of matter of
thickness t and refractive index n, surrounded by a medium of index n_m,
delays the light passing through it by the optical path difference

    opd_nm = (n - n_m) * t_nm          (positive = delayed relative to the medium)

which is a phase delay at wavelength lambda (in vacuum)

    phase_rad = 2 pi * opd_nm / lambda_nm.

Structures sit inside each other (a nucleolus inside the nucleus, mitochondria
in the cytoplasm). Their volumes are also counted in the parent structure
(presets.STRUCTURE_PARENT), so each adds only its excess index over the parent:

    opd = sum over structures s of (n_s - n_parent(s)) * thickness_s,

with n_parent = n_medium for top-level structures (cytoplasm, nucleus, beads).
Switching the medium (e.g. to a mountant close to the cells' index) therefore
changes only the top-level contrast, as in a real index-matched sample.

Absorption (natural-log amplitude loss) works the same way with the intensity
absorption coefficient mu (1/um): amplitude_loss = sum (mu_s - mu_parent) t / 2,
so the intensity transmission of a layer is exp(-2 amplitude_loss).

Layers: the specimen's matter (Specimen.transparent: unit-density volumes per
structure) is drawn onto the same kind of (z, y, x) grid as the fluorescence
(specimens.rasterize), which conserves volume. Thickness per voxel =
volume / pixel area. Results are cached per specimen, grid and medium.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .presets import (
    STRUCTURE_ABSORPTION_PER_UM, STRUCTURE_PARENT, STRUCTURE_REFRACTIVE_INDEX, TRANSMITTED_WAVELENGTH_NM,
    ImmersionMedium,
)
from .specimens import Specimen, rasterize


@dataclass(frozen=True, eq=False)
class OpticalLayers:
    """Transmitted-light description of a specimen on a (z, y, x) grid. Arrays are read-only."""

    z_planes_um: np.ndarray
    opd_nm: np.ndarray  # (n_z, size, size): optical path difference of each slab
    amplitude_loss: np.ndarray  # (n_z, size, size): natural-log amplitude attenuation of each slab

    def phase_rad(self, wavelength_nm: float = TRANSMITTED_WAVELENGTH_NM) -> np.ndarray:
        return phase_rad(self.opd_nm, wavelength_nm)


def phase_rad(opd_nm, wavelength_nm: float = TRANSMITTED_WAVELENGTH_NM):
    """Phase delay 2 pi opd / lambda (radians; positive = delayed)."""
    return 2.0 * math.pi * np.asarray(opd_nm) / wavelength_nm


def excess_index(structure: str, medium: ImmersionMedium) -> float:
    """n_structure - n_parent: what a structure adds on top of what surrounds it."""
    parent = STRUCTURE_PARENT[structure]
    n_parent = medium.refractive_index if parent is None else STRUCTURE_REFRACTIVE_INDEX[parent]
    return STRUCTURE_REFRACTIVE_INDEX[structure] - n_parent


def excess_absorption_per_um(structure: str) -> float:
    """mu_structure - mu_parent (the medium absorbs nothing)."""
    parent = STRUCTURE_PARENT[structure]
    mu_parent = 0.0 if parent is None else STRUCTURE_ABSORPTION_PER_UM[parent]
    return STRUCTURE_ABSORPTION_PER_UM[structure] - mu_parent


def optical_layers(
    specimen: Specimen, pixel_size_nm: float, size_px: int, z_planes_um, medium: ImmersionMedium | None = None,
) -> OpticalLayers:
    """Optical path difference and amplitude loss per slab (cached; see module docstring).

    `medium`: what the specimen sits in (None = specimen.medium). A specimen
    without matter (specimen.transparent is None) gives empty (zero) layers.
    """
    planes = tuple(float(z) for z in np.asarray(z_planes_um, dtype=float))
    return _optical_layers(specimen, float(pixel_size_nm), int(size_px), planes, medium or specimen.medium)


@lru_cache(maxsize=8)
def _optical_layers(
    specimen: Specimen, pixel_size_nm: float, size_px: int, planes: tuple[float, ...], medium: ImmersionMedium,
) -> OpticalLayers:
    shape = (len(planes), size_px, size_px)
    opd_nm, loss = np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)
    matter = specimen.transparent
    pixel_area_um2 = (pixel_size_nm / 1000.0) ** 2
    for structure in (matter.labels if matter is not None else ()):
        thickness_um = rasterize(matter.only(structure), pixel_size_nm, size_px, np.array(planes)) / pixel_area_um2
        opd_nm += np.float32(1000.0 * excess_index(structure, medium)) * thickness_um
        mu_per_um = excess_absorption_per_um(structure)
        if mu_per_um:
            loss += np.float32(0.5 * mu_per_um) * thickness_um
    for array in (opd_nm, loss):
        array.flags.writeable = False  # shared through the cache
    return OpticalLayers(np.array(planes), opd_nm, loss)
