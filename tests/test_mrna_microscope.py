"""Single mRNAs in the microscope (N1a): the moving spots are drawn on top of the cached image of the
cells, move on the sample's clock, bleach with the light that reaches them, and work on every
microscope (camera exposure blur, point-scan line timing)."""

from dataclasses import replace

import numpy as np
import pytest

from microscope_sim.microscope import (
    MRNA_CELLS, SPECIMEN_CHANNELS, SPECIMEN_FACTORIES, AcquisitionSettings, VirtualMicroscope,
)
from microscope_sim.mrna import MRNA_LABEL
from microscope_sim.presets import LSCM_MICROSCOPE, SCAN_WINDOW_PATHS

OIL_63X = "63x / 1.40 Oil"


def _settings(**changes):
    return replace(AcquisitionSettings(MRNA_CELLS, OIL_63X, 2.0, 1.0, 100.0), **changes)


@pytest.fixture()
def microscope():
    return VirtualMicroscope(seed=0)


def _spot_gfps(microscope, settings):
    _, amounts = microscope._mrna_points(settings, MRNA_LABEL)
    return amounts.sum()


def test_the_mrna_cells_are_a_live_gfp_specimen():
    assert MRNA_CELLS in SPECIMEN_FACTORIES and SPECIMEN_CHANNELS[MRNA_CELLS] == ("GFP",)
    microscope = VirtualMicroscope(seed=0)
    assert microscope.phototoxicity(MRNA_CELLS) is not None  # living cells: light harms them
    assert microscope.mrna_simulation(MRNA_CELLS) is not None
    assert microscope.mrna_simulation("Fixed cells (DAPI, EGFP, mCherry)") is None


def test_spots_appear_on_top_of_the_cells_and_move_with_time(microscope):
    settings = _settings()
    static, spots = microscope._dye_image(settings, MRNA_LABEL, False, False, 2.0)
    assert spots is not None and spots.max() > 3 * static.max()  # a spot outshines the nuclear glow
    first = VirtualMicroscope(seed=0).mean_photon_image(settings)
    microscope = VirtualMicroscope(seed=0)
    assert np.array_equal(first, microscope.mean_photon_image(settings))  # seeded: the same story
    microscope.let_time_pass(1.0)
    later = microscope.mean_photon_image(settings)
    assert microscope.sample_time_s(MRNA_CELLS) == pytest.approx(1.0)
    assert np.abs(later - first).max() > 0.2 * first.max()


def test_light_bleaches_the_spots(microscope):
    settings = _settings(laser_power_mw=50.0)
    before = _spot_gfps(microscope, settings)
    microscope.illuminate([(settings, 1.0)], 5.0)
    after = _spot_gfps(microscope, settings)
    assert after < 0.9 * before
    dark = _settings()
    microscope.illuminate([(dark, 1.0)], 5.0, bleach=False)
    assert _spot_gfps(microscope, dark) == pytest.approx(after, rel=0.05)  # (mRNAs moving in and out)


def test_a_point_scan_records_the_spots_line_by_line(microscope):
    window = SCAN_WINDOW_PATHS["GFP"].name
    settings = _settings(microscope_name=LSCM_MICROSCOPE, lasers_on_nm=(488.0,), laser_power_mw=0.002,
                         filter_cube_name=window)
    image = microscope.mean_photon_image(settings)
    assert np.isfinite(image).all() and image.max() > 0
    assert microscope.acquire(settings).dtype == np.uint16
