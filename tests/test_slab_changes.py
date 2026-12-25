"""Living cells under a water lens: the thick-specimen engine (SlabImager) adds the stress signs of
light damage (signed point clouds) like the exact engine, instead of crashing (found in N1a).

The image is linear in the specimen, so adding only the difference to the spectra drawn so far must
give the image of an engine that had the changed specimen from the start."""

import numpy as np
import pytest

from microscope_sim.imaging import ImagingSetup
from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope
from microscope_sim.presets import OBJECTIVES
from microscope_sim.slab_imaging import SlabImager, plan_slab
from microscope_sim.specimens import Blob, PointCloud, Specimen

THICKNESS_UM = 6.0
STAGE_UM = (3.0, -2.0)


def _setup():
    return ImagingSetup(OBJECTIVES["40x / 1.20 Water"], 510.0, image_size_px=256)


def _cell(clouds=()):
    """A cell with an (empty) point cloud, as the live specimens have: the same focus blending (cubic)
    with and without changes."""
    empty = PointCloud(np.zeros((0, 3)), np.zeros(0), "EGFP")
    return Specimen("cell", blobs=(Blob((0.0, 0.0), (12.0, 9.0), 20.0, 0.0, 5.0, 50.0, "EGFP"),),
                    clouds=(empty, *clouds))


def _cloud(seed, n=5000, sign=1.0):
    rng = np.random.default_rng(seed)
    positions_um = np.column_stack([rng.uniform(-10, 10, (n, 2)), rng.uniform(0.5, 4.5, n)])
    return PointCloud(positions_um, sign * rng.uniform(5, 50, n), "EGFP")


def _imager(specimen, optics=None):
    setup = _setup()
    return SlabImager(setup, specimen, plan_slab(setup, THICKNESS_UM, exact_limit_mb=0.0),
                      focus_range_um=(0.0, THICKNESS_UM), stage_xy_um=STAGE_UM, optics=optics)


@pytest.fixture(scope="module")
def healthy():
    imager = _imager(_cell())
    return imager, {f: imager.image_at(f) for f in (1.0, 2.5, 4.0)}


def test_changes_give_the_image_of_the_changed_specimen(healthy):
    """Damage after images were drawn (chunks and haze already there) = an engine that had it from the start;
    replacing the changes and taking them away again also agree."""
    base, _ = healthy
    imager = _imager(_cell(), optics=base.otfs)
    for focus_um in (1.0, 2.5, 4.0):
        imager.image_at(focus_um)
    first, second = _cloud(1), PointCloud(*_merged(_cloud(1), _cloud(2, sign=-0.5)), "EGFP")
    for changes in (first, second):
        imager.set_changes(changes)
        reference = _imager(_cell((changes,)), optics=base.otfs)
        for focus_um in (1.0, 2.5, 4.0):
            expected = reference.image_at(focus_um)
            assert np.abs(imager.image_at(focus_um) - expected).max() < 2e-3 * expected.max()
    imager.set_changes(None)
    for focus_um, expected in healthy[1].items():
        assert np.abs(imager.image_at(focus_um) - expected).max() < 2e-3 * expected.max()


def _merged(a, b):
    return np.concatenate([a.positions_um, b.positions_um]), np.concatenate([a.fluorophores, b.fluorophores])


def test_the_same_changes_again_cost_nothing(healthy):
    imager, _ = healthy
    changes = _cloud(3)
    imager.set_changes(changes)
    image, chunks = imager.image_at(2.5), dict(imager._chunks)
    imager.set_changes(changes)
    assert all(imager._chunks[i] is chunk for i, chunk in chunks.items())  # nothing redrawn
    assert np.array_equal(imager.image_at(2.5), image)
    imager.set_changes(None)


def test_damaged_live_cells_under_the_water_lens_are_imaged():
    """The crash N1a found: stress signs on live cells imaged with the 40x/1.20 W lens."""
    name = "Live cells (Hoechst, EGFP, mito-mCherry)"
    microscope = VirtualMicroscope(seed=0)
    settings = AcquisitionSettings(name, "40x / 1.20 Water", 2.0, 1.0, 100.0)
    microscope.illuminate([(AcquisitionSettings(name, "40x / 1.20 Water", 2.0, 100.0, 100.0), 1.0)], 300.0,
                          bleach=False)
    microscope.let_time_pass(1800.0)
    assert microscope.update_stress(name, 0.0)
    image = microscope.mean_photon_image(settings)
    assert np.isfinite(image).all() and image.max() > 0
