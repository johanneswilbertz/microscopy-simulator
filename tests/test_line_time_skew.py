"""Line time skew of the point-scanning confocal (C1c): each line shows the sample at its own time, so a
stage moved during a scan shears (x) or stretches (y) the picture; a still stage changes nothing."""

from dataclasses import replace

import numpy as np
import pytest

from microscope_sim.microscope import AcquisitionSettings, ScanSettings, VirtualMicroscope
from microscope_sim.presets import LSCM_MICROSCOPE, SCAN_WINDOW_PATHS
from microscope_sim.scan import line_times_s, scanned_while_moving

N, MARGIN = 64, 24
WORLD = np.random.default_rng(3).random((N + 2 * MARGIN, N + 2 * MARGIN)).astype(np.float32)


def _view(row_px, col_px):
    """The picture at a stage position in whole pixels: its pixel p shows the sample at stage + p."""
    return WORLD[MARGIN + row_px: MARGIN + row_px + N, MARGIN + col_px: MARGIN + col_px + N]


def test_lines_are_scanned_one_after_another_top_line_first():
    times = line_times_s(0.5, end_s=10.0, lines=4)
    assert np.allclose(times, [9.5625, 9.6875, 9.8125, 9.9375])  # the middle of each quarter of the frame


@pytest.mark.parametrize("move_px", [(0, 12), (0, -12), (12, 0), (-12, 0), (8, -8)])
def test_each_line_shows_the_sample_where_the_stage_was_when_it_was_scanned(move_px):
    """A straight move from the previous frame's stage to now: line r at its own position in between."""
    before, now = np.array([0, 0]), np.array(move_px)
    fractions = np.repeat(np.linspace(0.0, 1.0, 5), [13, 13, 13, 13, 12])[:, None]  # lines in 5 groups
    stage_px = np.round(before + fractions * (now - before)).astype(int)  # whole pixels: exact sampling
    picture = scanned_while_moving([_view(*now), _view(*before)], [(0.0, 0.0), tuple(map(float, before - now))],
                                   (stage_px - now).astype(np.float32))
    for r in range(N):
        assert np.array_equal(picture[r], _view(*stage_px[r])[r]), f"line {r}"


def test_a_still_stage_keeps_the_picture_and_uncovered_pixels_take_the_nearest_edge():
    still = scanned_while_moving([_view(0, 0)], [(0.0, 0.0)], np.zeros((N, 2), np.float32))
    assert np.array_equal(still, _view(0, 0))
    beyond = scanned_while_moving([_view(0, 0)], [(0.0, 0.0)], np.full((N, 2), [0.0, 5.0], np.float32))
    assert np.array_equal(beyond[:, -5:], np.repeat(_view(0, 0)[:, -1:], 5, axis=1))


def _scan(stage_um=(0.0, 0.0)):
    return AcquisitionSettings("Fixed cells (DAPI, EGFP, mCherry)", "10x / 0.30 Dry", 3.0, (0.02,), 100.0,
                               lasers_on_nm=(488.0,), filter_cube_name=SCAN_WINDOW_PATHS["GFP"].name,
                               microscope_name=LSCM_MICROSCOPE, scan=ScanSettings(), stage_xy_um=stage_um)


def _correlation(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def test_moving_the_stage_during_a_scan_shears_the_frame_from_the_old_view_to_the_new():
    microscope = VirtualMicroscope(seed=1)
    pixel_um = microscope._field(_scan())[1]
    old, new = _scan(), _scan((20 * pixel_um, 0.0))
    microscope._scanned_mean(old, microscope.mean_photon_image(old))  # the previous frame
    microscope.let_time_pass(old.exposure_ms / 1000.0)  # one frame time later the stage is 20 px further
    sheared = microscope._scanned_mean(new, microscope.mean_photon_image(new))
    halfway = microscope.mean_photon_image(_scan((10 * pixel_um, 0.0)))
    assert _correlation(sheared[:8], microscope.mean_photon_image(old)[:8]) > 0.97  # top lines: the old view (sub-pixel: bilinear)
    assert _correlation(sheared[-8:], microscope.mean_photon_image(new)[-8:]) > 0.97  # bottom: the new one
    assert _correlation(sheared[252:260], halfway[252:260]) > 0.97  # the middle: halfway
    assert _correlation(sheared[252:260], microscope.mean_photon_image(new)[252:260]) < 0.5  # visibly sheared


def test_a_still_stage_or_another_view_gives_the_frame_unchanged():
    microscope = VirtualMicroscope(seed=1)
    settings = _scan()
    picture = microscope.mean_photon_image(settings)
    microscope._scanned_mean(settings, picture)
    microscope.let_time_pass(1.0)
    assert microscope._scanned_mean(settings, picture) is picture  # the stage did not move
    zoomed = replace(_scan((5.0, 0.0)), scan=ScanSettings(zoom=2.0))  # another view: a new path
    zoomed_picture = microscope.mean_photon_image(zoomed)
    assert microscope._scanned_mean(zoomed, zoomed_picture) is zoomed_picture
