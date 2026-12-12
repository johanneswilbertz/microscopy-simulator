"""The live Arabidopsis cotyledon: reproducible tissue, walls and chloroplasts where they belong,
chlorophyll and wall autofluorescence in the right channels, and the thick-specimen engine."""

import time

import numpy as np
import pytest
from scipy.spatial import cKDTree

from microscope_sim import arabidopsis
from microscope_sim.arabidopsis import (
    ABAXIAL_Z_UM, ADAXIAL_Z_UM, CHLOROPHYLL_LABEL, CHLOROPLAST_THICKNESS, LEAF_HALF_UM, MEMBRANE_HALF_UM,
    PALISADE_Z_UM, WALL_LABEL, Epidermis, MesophyllCells, arabidopsis_cotyledon,
)
from microscope_sim.imager_cache import engine_depth_um
from microscope_sim.microscope import ARABIDOPSIS, AcquisitionSettings, VirtualMicroscope, stage_limit_um
from microscope_sim.slab_imaging import SlabImager
from microscope_sim.specimens import LensSet

CUBES = {"DAPI": ("DAPI (405 / 450-50)", (405.0,)), "GFP": ("GFP (488 / 525-50)", (488.0,)),
         "mCherry": ("mCherry (561 / 610-60)", (561.0,)), "Cy5": ("Cy5 (640 / 690-50)", (640.0,))}


@pytest.fixture(scope="module")
def leaf():
    return arabidopsis_cotyledon(seed=1)


def _chloroplasts(leaf) -> LensSet:
    return next(s for s in leaf.spheres if s.label == CHLOROPHYLL_LABEL)


def _mesophyll(leaf) -> list[MesophyllCells]:
    return [layer.cells for layer in leaf.layers if isinstance(layer.cells, MesophyllCells)]


def _epidermis(leaf) -> Epidermis:
    return next(layer.cells for layer in leaf.layers if layer.label == WALL_LABEL)


def _settings(cube: str, objective: str = "10x / 0.30 Dry", focus_um: float = 6.0) -> AcquisitionSettings:
    name, lasers = CUBES[cube]
    return AcquisitionSettings(ARABIDOPSIS, objective, focus_um, 1.0, 100.0, filter_cube_name=name,
                               lasers_on_nm=lasers)


def test_same_seed_same_leaf(leaf):
    again, other = arabidopsis_cotyledon(seed=1), arabidopsis_cotyledon(seed=2)
    assert np.array_equal(_chloroplasts(leaf).centers_um, _chloroplasts(again).centers_um)
    assert np.array_equal(_epidermis(leaf).seeds_um, _epidermis(again).seeds_um)
    assert not np.array_equal(_epidermis(leaf).seeds_um, _epidermis(other).seeds_um)
    assert set(leaf.labels) == {"EGFP", "mCherry", CHLOROPHYLL_LABEL, WALL_LABEL}


def test_leaf_fills_every_field_the_stage_can_reach(leaf):
    low_um, high_um = leaf.z_range_um
    assert low_um == pytest.approx(0.0, abs=0.01) and 100.0 < high_um < 115.0
    assert stage_limit_um(ARABIDOPSIS) + 170.0 < LEAF_HALF_UM  # 10x: half a field beyond the stage travel
    # Wall autofluorescence only in the upper epidermis (on the glass): a thin dye in a thick leaf.
    assert leaf.only(WALL_LABEL).z_range_um == pytest.approx(ADAXIAL_Z_UM)


def test_pavement_walls_are_lobed_and_stomata_have_pores(leaf, monkeypatch):
    """Wall length per area exceeds that of the straight-walled (Voronoi) pattern by the lobes."""
    x_um = np.arange(-100.0, 100.0, 0.15)

    def wall_length_per_um2(cells):
        wall_um, code = cells.maps(x_um, x_um)
        return (wall_um < 0.3).mean() / 0.6, code

    lobed, code = wall_length_per_um2(_epidermis(leaf))
    monkeypatch.setattr(arabidopsis, "LOBE_AMPLITUDE_UM", 0.0)
    straight, _ = wall_length_per_um2(_epidermis(arabidopsis_cotyledon(seed=1)))  # fresh maps
    assert lobed > 1.07 * straight  # ~10 %: the lobes fade out near the three-cell junctions
    assert 0.0 < (code == 2).mean() < (code == 1).mean() < 0.15  # pores inside guard cells, a few per field


def test_chloroplasts_are_lenses_lining_mesophyll_and_guard_cells(leaf):
    plastids = _chloroplasts(leaf)
    centers, radii = plastids.centers_um.astype(float), plastids.radii_um.astype(float)
    half_um = CHLOROPLAST_THICKNESS * radii
    assert plastids.thickness_ratio == CHLOROPLAST_THICKNESS and 1.0 <= radii.min() and radii.max() <= 3.0
    found = np.zeros(len(radii), dtype=bool)
    for cells in _mesophyll(leaf):
        dist, i = cKDTree(cells.centers_um).query(centers[:, :2])
        r_um = cells.radii_um[i]
        if cells.cylinder:  # on the side wall, within the cell's height
            inside = (dist + half_um <= r_um) & (centers[:, 2] - radii >= cells.z_um[i, 0]) \
                & (centers[:, 2] + radii <= cells.z_um[i, 1])
            peripheral = dist >= r_um - half_um - 2 * MEMBRANE_HALF_UM - 0.3
        else:
            dist = np.linalg.norm(centers - np.column_stack((cells.centers_um[i], cells.z_um[i, 0])), axis=1)
            inside = dist + half_um <= r_um
            peripheral = dist >= r_um - half_um - 2 * MEMBRANE_HALF_UM - 0.3
        assert np.all(peripheral[inside])  # against the wall, the vacuole fills the middle
        found |= inside
    guard = (centers[:, 2] < ADAXIAL_Z_UM[1]) | (centers[:, 2] > ABAXIAL_Z_UM[0])
    assert np.all(found | guard)
    assert 0 < guard.sum() < 0.05 * len(radii)  # few chloroplasts in the epidermis


def test_nuclei_lie_within_the_leaf_layers(leaf):
    nuclei = next(s for s in leaf.spheres if s.label == "mCherry")
    z_um, r_um = nuclei.centers_um[:, 2], nuclei.radii_um
    assert np.all(z_um - r_um >= 0.0) and np.all(z_um + r_um <= ABAXIAL_Z_UM[1])
    palisade = (z_um > PALISADE_Z_UM[0]) & (z_um < PALISADE_Z_UM[1])
    assert palisade.sum() > 1000 and len(r_um) > 4000


def test_chlorophyll_glows_red_and_walls_blue():
    """Chlorophyll (emission ~680 nm) shows in the mCherry and Cy5 channels, not in GFP or DAPI;
    the wall autofluorescence (emission ~460 nm) is brightest with 405 nm."""
    microscope = VirtualMicroscope(seed=0)
    for cube in ("mCherry", "Cy5"):
        assert CHLOROPHYLL_LABEL in microscope.visible_dyes(_settings(cube))
    for cube in ("DAPI", "GFP"):
        assert CHLOROPHYLL_LABEL not in microscope.visible_dyes(_settings(cube))
    assert microscope.visible_dyes(_settings("Cy5")) == [CHLOROPHYLL_LABEL]  # nothing else is far red
    wall = {cube: microscope.dye_photons(_settings(cube))[WALL_LABEL] for cube in ("DAPI", "GFP")}
    assert wall["DAPI"] > 3.0 * wall["GFP"]


def test_build_is_fast_and_small():
    start = time.perf_counter()
    leaf = arabidopsis_cotyledon(seed=3)
    assert time.perf_counter() - start < 0.5
    stored_mb = sum(a.nbytes for s in leaf.spheres for a in (s.centers_um, s.radii_um, s.fluorophores_per_um3)) / 1e6
    assert stored_mb < 10.0  # the cells themselves are maps computed per field


def test_a_thin_dye_inside_the_thick_leaf_gets_the_depth_engine():
    """The 12 um of wall autofluorescence, focused through 108 um of leaf, needs haze from up to
    108 um away: its engine is sized by the focus range. At 63x the dense chlorophyll (~37x the
    read noise) and nuclear mCherry (~9x) also bleed into the GFP channel, so four dyes need the
    depth engine: ~447 MB, just over the 400 MB budget ("Large setup" shows)."""
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    walls = microscope.dye_specimen(ARABIDOPSIS, WALL_LABEL)
    focus_range_um = microscope.focus_range_um(ARABIDOPSIS)
    assert engine_depth_um(walls) == pytest.approx(12.0)
    assert engine_depth_um(walls, focus_range_um) >= 100.0
    settings = _settings("GFP", "63x / 1.40 Oil")
    image = microscope.mean_photon_image(settings)
    assert np.isfinite(image).all() and image.mean() > 0
    assert set(microscope.visible_dyes(settings)) == {"EGFP", WALL_LABEL, CHLOROPHYLL_LABEL, "mCherry"}
    assert all(isinstance(microscope.imager(settings, dye), SlabImager) for dye in microscope.visible_dyes(settings))
    assert microscope.view_memory_mb([settings]) < 460.0


def test_cell_maps_are_kept_in_tiles_reused_after_a_stage_move():
    """Tiled maps equal a direct computation; moving the stage by whole pixels computes only the
    tiles that come into view (pixel centers stay on the same lattice in leaf coordinates)."""
    leaf = arabidopsis_cotyledon(seed=1)
    pixel_um = 0.325
    grid_um = (np.arange(600) - 300) * pixel_um
    for cells in (_epidermis(leaf), _mesophyll(leaf)[0]):
        assert len(getattr(cells, "radii_um", ())) < 2**15  # mesophyll cell numbers fit the int16 map
        calls = []
        tiles = cells._tiles
        compute = tiles.compute
        tiles.compute = lambda xs, ys: calls.append(1) or compute(xs, ys)
        x_um = grid_um + 7 * pixel_um
        for tiled, direct in zip(cells.maps(x_um, grid_um), compute(x_um, grid_um)):
            assert np.array_equal(tiled, direct)
        first = len(calls)
        cells.maps(x_um + 100 * pixel_um, grid_um)  # the stage moved ~33 um: one new column of tiles
        assert 0 < len(calls) - first <= first // 3
