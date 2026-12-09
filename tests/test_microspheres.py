"""Transmitted light: the mixed microsphere slide (polystyrene + silica, in water or mountant)."""

import numpy as np
import pytest

from microscope_sim.phase_object import optical_layers
from microscope_sim.presets import MOUNTANT, STRUCTURE_REFRACTIVE_INDEX, WATER
from microscope_sim.specimens import microsphere_slide

PIXEL_NM, SIZE_PX = 100.0, 64
PLANES_UM = np.arange(-0.5, 4.0, 0.25)


def _peak_opd_nm(slide, material):
    """OPD through the center of the first sphere of this material, summed over all slabs."""
    sphere = next(e for e in slide.transparent.ellipsoids if e.label == material)
    x_um, y_um, _ = sphere.center_um
    centered = slide.translated(-x_um, -y_um)
    return float(optical_layers(centered, PIXEL_NM, SIZE_PX, PLANES_UM).opd_nm.sum(axis=0)[SIZE_PX // 2, SIZE_PX // 2])


def test_slide_mixes_both_materials_without_overlap_on_the_glass():
    slide = microsphere_slide(seed=0, n_per_material=60, field_um=120.0)
    spheres = slide.transparent.ellipsoids
    assert sum(s.label == "polystyrene" for s in spheres) == sum(s.label == "silica" for s in spheres) == 60
    centers = np.array([s.center_um for s in spheres])
    distances = np.hypot(centers[:, None, 0] - centers[None, :, 0], centers[:, None, 1] - centers[None, :, 1])
    assert distances[~np.eye(len(spheres), dtype=bool)].min() >= 3.0  # touching at most
    assert np.allclose(centers[:, 2], 1.5)  # resting on the coverslip
    assert slide.labels == ()  # unstained: nothing to see in fluorescence


@pytest.mark.parametrize("material", ["polystyrene", "silica"])
def test_bead_opd_is_index_difference_times_diameter(material):
    """Through the center: (n_bead - n_medium) x 3 um, in water and in mountant."""
    for medium in (WATER, MOUNTANT):
        slide = microsphere_slide(seed=1, medium=medium, n_per_material=5, field_um=60.0)
        expected_nm = 1000 * (STRUCTURE_REFRACTIVE_INDEX[material] - medium.refractive_index) * 3.0
        assert _peak_opd_nm(slide, material) == pytest.approx(expected_nm, abs=15.0)


def test_mountant_hides_silica_but_not_polystyrene():
    """Index matching: silica (n ~1.46) all but vanishes in a 1.46 mountant; polystyrene keeps half its contrast."""
    water = microsphere_slide(seed=1, medium=WATER, n_per_material=5, field_um=60.0)
    mountant = microsphere_slide(seed=1, medium=MOUNTANT, n_per_material=5, field_um=60.0)
    assert abs(_peak_opd_nm(mountant, "silica")) < 0.05 * _peak_opd_nm(water, "silica")
    assert 0.4 < _peak_opd_nm(mountant, "polystyrene") / _peak_opd_nm(water, "polystyrene") < 0.6
