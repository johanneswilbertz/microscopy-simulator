"""The moving-spot layer (point_sources.py): spots drawn on top of the cached static image must look
exactly like the same molecules imaged as part of the specimen (same PSF, focus blending, depth
steps and camera pixels), keep their light, and stay free of artefacts in the quick previews."""

import numpy as np
import pytest

from microscope_sim.imaging import ImagingSetup, WidefieldImager, preview_setup
from microscope_sim.presets import OBJECTIVES
from microscope_sim.slab_imaging import SlabImager, plan_slab
from microscope_sim.specimens import Bead, Blob, Specimen

MOLECULES = 1000.0


def _haze(thickness_um=4.0):
    """A faint layer that gives the imager its specimen planes (0 .. thickness)."""
    return Blob((0.0, 0.0), (30.0, 30.0), 0.0, 0.0, thickness_um, 1e-6, "EGFP")


def _bead_positions(setup, n=40, z_um=(1.0, 3.0), seed=1, steps=4):
    """Random positions on the specimen planes and on the quarter-pixel grid the layer draws at."""
    rng = np.random.default_rng(seed)
    z = np.round(rng.uniform(*z_um, n) / setup.z_step_um) * setup.z_step_um
    pixel_um = setup.internal_pixel_size_nm / 1000.0
    xy = np.rint(rng.uniform(-15.0, 15.0, (n, 2)) / pixel_um * steps) / steps * pixel_um
    return np.column_stack([xy, z])


def _compare(setup, positions_um, make_imager, focus_um=2.0):
    """(layer image, the same molecules imaged as exact beads of the specimen)."""
    beads = tuple(Bead(tuple(float(v) for v in p), MOLECULES, "EGFP") for p in positions_um)
    with_beads = make_imager(Specimen("beads", beads=beads, blobs=(_haze(),)))
    empty = make_imager(Specimen("empty", blobs=(_haze(),)))
    reference = with_beads.image_at(focus_um) - empty.image_at(focus_um)
    layer = empty.points_image(positions_um, np.full(len(positions_um), MOLECULES), focus_um)
    return layer, reference


@pytest.mark.parametrize("objective", ["63x / 1.40 Oil", "10x / 0.30 Dry"])
def test_spots_match_beads_imaged_with_the_specimen(objective):
    """Within 1 % of the peak in every pixel, also out of focus, at quarter-pixel positions; the
    total light agrees (a 10x lens uses 2 x 2 sub-pixels per camera pixel)."""
    setup = ImagingSetup(OBJECTIVES[objective], 510.0)
    layer, reference = _compare(setup, _bead_positions(setup), lambda s: WidefieldImager(setup, s))
    assert np.abs(layer - reference).max() < 0.01 * reference.max()
    assert layer.sum() == pytest.approx(reference.sum(), rel=2e-3)


def test_a_spot_keeps_its_light_at_every_focus():
    """Defocus spreads the spot but keeps its photons (as long as the blur stays in the field)."""
    setup = ImagingSetup(OBJECTIVES["63x / 1.40 Oil"], 510.0)
    imager = WidefieldImager(setup, Specimen("empty", blobs=(_haze(),)))
    point = np.array([[0.0, 0.0, 2.0]])
    totals = [imager.points_image(point, np.array([MOLECULES]), focus).sum() for focus in (2.0, 2.7, 3.5)]
    assert totals == pytest.approx([totals[0]] * 3, rel=0.01)
    assert imager.points_image(point, np.array([2 * MOLECULES]), 2.7).sum() == pytest.approx(2 * totals[1], rel=1e-5)


def test_preview_spots_are_smooth_and_never_negative():
    """Previews (coarse pixels and planes): spots at the nearest pixel with linear focus weights,
    so no Fourier-shift ringing (crosses) and no dark hole inside a defocused spot."""
    setup = preview_setup(ImagingSetup(OBJECTIVES["63x / 1.40 Oil"], 510.0))
    imager = WidefieldImager(setup, Specimen("empty", blobs=(_haze(),)))
    for z_um in np.linspace(0.3, 1.6, 8):
        image = imager.points_image(np.array([[0.37, -0.81, z_um]]), np.array([MOLECULES]), 2.0)
        assert image.min() > -1e-4 * image.max()
        row, col = np.unravel_index(np.argmax(image), image.shape)
        center = image[row - 3:row + 4, col - 3:col + 4]
        assert center[3, 3] == center.max()  # brightest in its middle: no dip, no ring


def test_spots_in_a_thick_specimen_match_its_beads():
    """The slab imager (thick specimens, e.g. a water lens) draws spots with its near-slab optics."""
    setup = ImagingSetup(OBJECTIVES["40x / 1.20 Water"], 510.0, image_size_px=256)
    thickness_um = 30.0
    positions_um = _bead_positions(setup, n=20, z_um=(10.0, 14.0))
    make = lambda s: SlabImager(  # noqa: E731
        setup, Specimen(s.name, beads=s.beads, blobs=(_haze(thickness_um),)),
        plan_slab(setup, thickness_um, exact_limit_mb=0.0), focus_range_um=(0.0, thickness_um))
    layer, reference = _compare(setup, positions_um, make, focus_um=12.0)
    assert np.abs(layer - reference).max() < 0.02 * reference.max()
    assert layer.sum() == pytest.approx(reference.sum(), rel=0.01)
