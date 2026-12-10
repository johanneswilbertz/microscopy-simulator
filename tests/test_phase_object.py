"""Transmitted light, T1: optical path difference and phase of unstained matter."""

import math

import numpy as np
import pytest

from microscope_sim.cells import cell_culture, cultured_cell, live_cell_culture
from microscope_sim.phase_object import excess_index, optical_layers, phase_rad
from microscope_sim.presets import (
    MOUNTANT, PBS, STRUCTURE_REFRACTIVE_INDEX, TRANSMITTED_WAVELENGTH_NM, WATER, ImmersionMedium,
)
from microscope_sim.specimens import Ellipsoid, Specimen, bead_slide

PIXEL_NM, SIZE_PX = 100.0, 96
PLANES_UM = np.arange(-1.0, 8.0, 0.25)


def _sphere_specimen(radius_um, structure="polystyrene", medium=WATER, extra=()):
    sphere = Ellipsoid((0.0, 0.0, 3.0), (radius_um,) * 3, 1.0, label=structure)
    return Specimen("sphere", medium=medium,
                    transparent=Specimen("sphere (matter)", ellipsoids=(sphere, *extra), medium=medium))


def _total_opd_um3(specimen, medium=None):
    """Sum of OPD over the grid x pixel area: (n - n_m) x volume, in um^3."""
    layers = optical_layers(specimen, PIXEL_NM, SIZE_PX, PLANES_UM, medium)
    return float(layers.opd_nm.sum()) / 1000.0 * (PIXEL_NM / 1000.0) ** 2


def test_phase_is_two_pi_opd_over_wavelength():
    assert phase_rad(0.0) == 0.0
    assert phase_rad(TRANSMITTED_WAVELENGTH_NM) == pytest.approx(2 * math.pi)
    assert phase_rad(100.0, 500.0) == pytest.approx(2 * math.pi * 0.2)


def test_opd_is_excess_index_times_volume_and_linear_in_delta_n():
    """Volume is conserved, so total OPD x area = (n - n_m) x volume; zero when the index matches."""
    volume_um3 = 4 / 3 * math.pi * 1.5**3
    for n_medium in (1.333, 1.46, 1.52):
        medium = ImmersionMedium("test", n_medium)
        expected = (STRUCTURE_REFRACTIVE_INDEX["polystyrene"] - n_medium) * volume_um3
        assert _total_opd_um3(_sphere_specimen(1.5), medium) == pytest.approx(expected, rel=0.02)
    matched = ImmersionMedium("matched", STRUCTURE_REFRACTIVE_INDEX["polystyrene"])
    assert _total_opd_um3(_sphere_specimen(1.5), matched) == 0.0


def test_opd_through_the_center_is_delta_n_times_thickness():
    """Peak OPD of a sphere = (n - n_m) x diameter (summed over all slabs): linear in thickness."""
    for radius_um in (1.0, 2.0):
        layers = optical_layers(_sphere_specimen(radius_um), PIXEL_NM, SIZE_PX, PLANES_UM)
        peak_nm = layers.opd_nm.sum(axis=0)[SIZE_PX // 2, SIZE_PX // 2]
        assert peak_nm == pytest.approx(1000 * (1.59 - 1.333) * 2 * radius_um, rel=0.02)


def test_inner_structures_add_only_their_excess_index():
    """A nucleolus inside a nucleus adds n_nucleolus - n_nucleus, not n_nucleolus - n_medium."""
    nucleolus = Ellipsoid((0.0, 0.0, 3.0), (0.8,) * 3, 1.0, label="nucleolus")
    both = _sphere_specimen(2.0, "nucleus", PBS, extra=(nucleolus,))
    expected = (excess_index("nucleus", PBS) * 4 / 3 * math.pi * 2.0**3
                + (1.385 - 1.355) * 4 / 3 * math.pi * 0.8**3)
    assert excess_index("nucleolus", PBS) == pytest.approx(1.385 - 1.355)
    assert _total_opd_um3(both) == pytest.approx(expected, rel=0.03)


def test_mountant_lowers_the_contrast_of_cells():
    """Index matching: cells (n ~1.36) in mountant (1.46) give a smaller |OPD| than in buffer, and negative."""
    cell = cultured_cell(seed=0)
    grid = (130.0, 256, np.arange(-0.5, 7.0, 0.25))
    in_pbs = optical_layers(cell, *grid).opd_nm.sum(axis=0)
    in_mountant = optical_layers(cell, *grid, medium=MOUNTANT).opd_nm.sum(axis=0)
    assert in_pbs.max() > 0 and in_mountant.min() < 0  # cells now have a LOWER index than their surroundings
    assert excess_index("cytoplasm", MOUNTANT) < 0


def test_cell_phase_is_realistic():
    """A cultured cell delays 550 nm light by ~1-3 rad at most (thickest part: nucleus with nucleoli)."""
    layers = optical_layers(cultured_cell(seed=0), 130.0, 256, np.arange(-0.5, 7.0, 0.25))
    peak_rad = layers.phase_rad().sum(axis=0).max()
    assert 0.8 < peak_rad < 3.5
    assert layers.amplitude_loss.max() == 0.0  # unstained matter absorbs nothing


def test_every_cell_is_visible_in_transmitted_light():
    """Cells without the transfected fluorescent protein are missing in that channel, not in brightfield."""
    culture = cell_culture(seed=1)
    stained_bodies = [b for b in culture.blobs if b.label == "mCherry"]
    matter_bodies = [b for b in culture.transparent.blobs if b.label == "cytoplasm"]
    nuclei = [b for b in culture.transparent.blobs if b.label == "nucleus"]
    assert len(matter_bodies) > len(stained_bodies)
    assert len(nuclei) == len([b for b in culture.blobs if b.label == "DAPI"])
    assert {"cytoplasm", "nucleus", "nucleolus"} <= set(culture.transparent.labels)
    assert {"cytoplasm", "nucleus"} <= set(live_cell_culture(seed=1).transparent.labels)


def test_cell_matter_has_its_own_graininess_and_leaves_out_small_stained_organelles():
    """Stain texture is dye distribution, not thickness: the matter has its own, independent graininess.
    Vesicles and mitochondria are invisible in brightfield."""
    for culture in (cell_culture(seed=1), live_cell_culture(seed=1)):
        matter = culture.transparent
        stained = {b.center_um: b for b in culture.blobs}
        for blob in matter.blobs:
            assert blob.texture  # finely granular
            twin = stained.get(blob.center_um)
            assert twin is None or (blob.texture_seed, blob.texture) != (twin.texture_seed, twin.texture)
        assert not matter.beads and not matter.clouds
        assert not {"vesicle", "mitochondrion"} & set(matter.labels)


def test_matter_moves_with_the_stage_and_layers_are_cached():
    slide = bead_slide(20, field_um=20.0, seed=0)
    moved = slide.translated(5.0, 0.0)
    assert moved.transparent.beads[0].position_um[0] == pytest.approx(slide.transparent.beads[0].position_um[0] + 5)
    first = optical_layers(slide, PIXEL_NM, SIZE_PX, PLANES_UM)
    assert optical_layers(slide, PIXEL_NM, SIZE_PX, PLANES_UM) is first
    assert not first.opd_nm.flags.writeable
