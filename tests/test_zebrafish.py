"""The live zebrafish embryo (48 hpf): reproducible anatomy, structures where they belong, yolk
autofluorescence across channels, and the thick-specimen engine (speed, memory, smooth haze)."""

import time
from dataclasses import replace

import numpy as np
import pytest

from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope, ZEBRAFISH, stage_limit_um
from microscope_sim.slab_imaging import SlabImager
from microscope_sim.specimens import Specimen, rasterize
from microscope_sim.zebrafish import (
    AUTOFLUORESCENCE, CENTER_S_UM, CHEVRON_SLOPE, EYE_UM, HALF_HEIGHT_PROFILE_UM, HALF_WIDTH_PROFILE_UM, LENGTH_UM,
    FIBER_LAYERS, FIBER_WIDTH_UM, NOTOCHORD_PROFILE_UM, SOMITE_COUNT, VESSEL_WALL_UM, Z_MID_UM, EmbryoBody, _endothelium,
    _fibers, zebrafish_embryo,
)

CUBES = {"DAPI": ("DAPI (405 / 450-50)", (405.0,)), "GFP": ("GFP (488 / 525-50)", (488.0,)),
         "mCherry": ("mCherry (561 / 610-60)", (561.0,))}


@pytest.fixture(scope="module")
def embryo():
    return zebrafish_embryo(seed=1)


def _layer(embryo, kind):
    return next(layer for layer in embryo.layers if getattr(layer, "kind", "") == kind)


def _vessels(embryo):
    return next(layer for layer in embryo.layers if layer.label == "EGFP")


def _body_coordinates(body: EmbryoBody, x_um, y_um):
    """(s, d) of stage positions (inverse of EmbryoBody.stage_xy_um)."""
    s_um = np.asarray(x_um) + CENTER_S_UM
    return s_um, -np.asarray(y_um) - body.axis_d_um(s_um)


def _evaluated(intervals):
    """Intervals with every density as an array (a costly pattern comes as a function, computed when drawn)."""
    return [(low, high, density(high > low) if callable(density) else density) for low, high, density in intervals]


def test_same_seed_same_embryo(embryo):
    again, other = zebrafish_embryo(seed=1), zebrafish_embryo(seed=2)
    body = _layer(embryo, "body").body
    assert np.array_equal(body.somite_edges_um, _layer(again, "body").body.somite_edges_um)
    assert all(np.array_equal(a, b) for a, b in zip(_vessels(embryo).paths_um, _vessels(again).paths_um))
    assert not np.array_equal(body.somite_edges_um, _layer(other, "body").body.somite_edges_um)
    assert np.array_equal(body.cells.fiber_brightness, _layer(again, "body").body.cells.fiber_brightness)
    assert embryo.labels == ("EGFP", AUTOFLUORESCENCE, "mCherry")
    assert len(body.somite_edges_um) == SOMITE_COUNT + 1
    assert 4 * (SOMITE_COUNT - 1) < len(_vessels(embryo).paths_um) < 200  # two-part ISVs on both sides of each boundary


def test_embryo_lies_on_its_side_within_reach_of_the_stage(embryo):
    low_um, high_um = embryo.z_range_um
    assert low_um == pytest.approx(0.0, abs=0.01) and 150.0 < high_um < 170.0  # ~160 um, resting on the coverslip
    ends_x_um = np.array([0.0, LENGTH_UM]) - CENTER_S_UM
    reach_um = stage_limit_um(ZEBRAFISH) + 170.0  # 10x: half a field beyond the stage travel
    assert np.all(np.abs(ends_x_um) < reach_um)
    # Each dye spans only part of the depth: the cost of its engine grows with its thickness.
    spans = {label: np.diff(embryo.only(label).z_range_um)[0] for label in embryo.labels}
    assert spans["EGFP"] < 70.0 and spans["mCherry"] < 90.0 and spans[AUTOFLUORESCENCE] < 165.0


def test_yolk_lies_below_the_trunk_and_eyes_in_the_head(embryo):
    """Head left, dorsal up: the yolk is ventral (+Y in the image) of the axis, the eyes in the head."""
    body = _layer(embryo, "body").body
    ball, extension = embryo.ellipsoids
    for yolk in (ball, extension):
        s_um, d_um = _body_coordinates(body, yolk.center_um[0], yolk.center_um[1])
        assert d_um < -50.0 and yolk.label == AUTOFLUORESCENCE
        assert yolk.center_um[2] - yolk.semi_axes_um[2] >= -0.01  # touches, never enters, the glass
    (s_eye_um, _), _, (a_um, _, _) = EYE_UM
    assert s_eye_um + a_um < NOTOCHORD_PROFILE_UM[0][0]  # the eye lies in front of the notochord


def test_trunk_vessels_stay_inside_the_body(embryo):
    """Every trunk vessel point lies inside the body's cross-section (the heart lies outside, in front of the yolk)."""
    tubes, body = _vessels(embryo), _layer(embryo, "body").body
    for path_um, z_um, r_um in zip(tubes.paths_um, tubes.z_um, tubes.radii_um):
        s_um, d_um = _body_coordinates(body, path_um[:, 0], path_um[:, 1])
        if s_um.min() < 460.0:
            continue  # head vessels and heart
        half_h = EmbryoBody.profile(HALF_HEIGHT_PROFILE_UM, s_um)
        half_w = EmbryoBody.profile(HALF_WIDTH_PROFILE_UM, s_um)
        assert np.all((d_um / half_h) ** 2 + ((z_um - Z_MID_UM) / half_w) ** 2 < 1.0)


def test_muscle_avoids_the_notochord_and_forms_forward_pointing_chevrons(embryo):
    muscle = _layer(embryo, "muscle")
    x_um = np.arange(-150.0, 150.0, 0.5)
    y_um = np.array([-40.0, -0.1, 40.0])  # 40 um dorsal, on the axis, 40 um ventral (straight trunk)
    rows, cols, intervals = muscle.columns(x_um, y_um)
    intervals = _evaluated(intervals)
    noto_um = EmbryoBody.profile(NOTOCHORD_PROFILE_UM, x_um[cols] + CENTER_S_UM)
    for z_low, z_high, density in intervals:
        stained = density > 0
        assert np.all(np.abs(np.where(stained, z_low, Z_MID_UM + 99) - Z_MID_UM) >= noto_um - 1e-6)
    density = intervals[0][2]
    assert not density[1].any()  # the horizontal myoseptum
    gaps = [x_um[cols][np.flatnonzero(np.diff((density[r] == 0).astype(int)) == 1)] for r in (0, 2)]
    body = muscle.body
    edges_x = body.somite_edges_um - CENTER_S_UM
    first = edges_x[(edges_x > -140.0) & (edges_x < 100.0)][0]
    shifted = first + CHEVRON_SLOPE * 40.0  # the boundary 40 um off the axis lies further back (tip forward)
    for found in gaps:
        assert np.min(np.abs(found - shifted)) < 3.0


def test_muscle_outside_the_drawn_rows_gives_no_intervals(embryo):
    """A window along the muscle's length but beside the body (below the yolk, where the
    63x lens looked) has no muscle rows: no intervals, instead of an IndexError."""
    muscle = _layer(embryo, "muscle")
    x_um = np.arange(-900.0, -700.0, 1.0)
    y_um = np.arange(300.0, 400.0, 1.0)  # far beyond the body's half-height
    rows, cols, intervals = muscle.columns(x_um, y_um)
    assert rows.stop - rows.start == 0 and intervals == []


def test_lens_and_notochord_are_darker_than_the_tissue_around_them(embryo):
    """Tissue autofluorescence (the same dye as the yolk) shows the eye's lens and the notochord dark."""
    auto = embryo.only(AUTOFLUORESCENCE)
    auto = replace(auto, ellipsoids=())  # tissue only, without the yolk
    body = _layer(embryo, "body").body
    (s_eye, d_eye), _, _ = EYE_UM

    def column(s_um, d_um):
        x_um, y_um = body.stage_xy_um(s_um, d_um)
        volume = rasterize(auto.translated(-float(x_um), -float(y_um)), 1000.0, 3, np.arange(0.0, 161.0, 1.0))
        return volume[:, 1, 1].sum()

    assert column(s_eye, d_eye) < 0.95 * column(s_eye, d_eye + 50.0)  # through the lens vs. the retina
    assert column(1000.0, 0.0) < 0.85 * column(1000.0, 30.0)  # through the notochord vs. the neural tube
    assert (rasterize(auto, 4000.0, 900, np.arange(0.0, 161.0, 4.0)) >= 0).all()  # corrections never go negative


def test_drawing_conserves_light_at_any_pixel_size(embryo):
    planes_um = np.arange(-1.0, 163.0, 2.0)
    fine = rasterize(embryo, 1300.0, 2700, planes_um).sum()
    assert rasterize(embryo, 5200.0, 675, planes_um).sum() == pytest.approx(fine, rel=0.01)
    tubes = Specimen("vessels", layers=(_vessels(embryo),))
    # Rounded ends and the overlap where branches meet add a few percent to the tubes' own light.
    expected = _vessels(embryo).total_fluorophores
    assert rasterize(tubes, 1300.0, 2700, planes_um).sum() == pytest.approx(expected, rel=0.05)


def test_yolk_autofluorescence_spills_into_every_channel():
    """Bright in the GFP and DAPI channels, dimmer but present in mCherry (561 nm still excites it)."""
    microscope = VirtualMicroscope(seed=0)
    auto = {}
    for cube, (name, lasers) in CUBES.items():
        settings = AcquisitionSettings(ZEBRAFISH, "10x / 0.30 Dry", 80.0, 1.0, 100.0, filter_cube_name=name,
                                       lasers_on_nm=lasers)
        assert AUTOFLUORESCENCE in microscope.visible_dyes(settings)
        auto[cube] = microscope.dye_photons(settings)[AUTOFLUORESCENCE]
    assert auto["GFP"] == max(auto.values())
    assert 0.2 < auto["DAPI"] / auto["GFP"] < 1.0
    assert 0.01 < auto["mCherry"] / auto["GFP"] < 0.2


def test_build_and_drawing_are_fast_and_small(time_limit_s):
    start = time.perf_counter()
    embryo = zebrafish_embryo(seed=3)
    assert time.perf_counter() - start < time_limit_s(0.5)
    tubes = _vessels(embryo)
    stored_mb = sum(p.nbytes for p in tubes.paths_um) / 1e6
    assert stored_mb < 0.5  # analytic tissue: only the vessel paths are stored
    gfp = embryo.only("EGFP").translated(0.0, 0.0, 210.0)  # one 8-plane chunk at 10x (padded grid)
    planes_um = 76.0 + 2.75 * np.arange(8)
    start = time.perf_counter()
    rasterize(gfp.within_z(73.0, 99.0), 325.0, 1280, planes_um)
    assert time.perf_counter() - start < time_limit_s(1.0)


def _prepare(microscope, settings):
    slices = []
    while len(slices) < 300:
        start = time.thread_time()
        done = microscope.build_optics([settings], time_budget_ms=400.0)
        slices.append(time.thread_time() - start)
        if done:
            return slices
    raise AssertionError("preparation did not finish")


@pytest.fixture(scope="module")
def prepared():
    """The embryo prepared at 10x in the GFP channel (vessel EGFP + yolk autofluorescence), mid-trunk."""
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    settings = AcquisitionSettings(ZEBRAFISH, "10x / 0.30 Dry", 80.0, 1.0, 100.0)
    microscope.acquire(settings, preview=True)
    return microscope, settings, _prepare(microscope, settings)


def test_thick_engine_fits_the_browser_budget(prepared, time_limit_s):
    microscope, settings, slices = prepared
    assert set(microscope.visible_dyes(settings)) == {"EGFP", AUTOFLUORESCENCE}
    assert all(isinstance(microscope.imager(settings, dye), SlabImager) for dye in microscope.visible_dyes(settings))
    assert max(slices) < time_limit_s(1.5)
    exact = microscope.mean_photon_image(settings)
    assert microscope.mean_photon_image(settings, preview=True).mean() == pytest.approx(exact.mean(), rel=0.03)
    assert microscope.view_memory_mb([settings]) < 400.0 and not microscope.memory_heavy([settings])


def test_haze_changes_smoothly_with_focus(prepared):
    """Stepping the focus through the near slab and the haze hand-over never makes the image jump."""
    microscope, settings, _ = prepared
    means = np.array([microscope.mean_photon_image(replace(settings, focus_um=80.0 + 2.75 * k)).mean()
                      for k in range(-4, 5)])
    assert np.all(np.abs(np.diff(means)) / means[:-1] < 0.03)


def test_red_channel_fits_the_browser_budget():
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    name, lasers = CUBES["mCherry"]
    settings = AcquisitionSettings(ZEBRAFISH, "10x / 0.30 Dry", 80.0, 1.0, 100.0, filter_cube_name=name,
                                   lasers_on_nm=lasers)
    assert set(microscope.visible_dyes(settings)) == {"mCherry", AUTOFLUORESCENCE}
    _prepare(microscope, settings)
    assert np.isfinite(microscope.acquire(settings)).all()
    assert 0.0 < microscope.view_memory_mb([settings]) < 400.0


def _somite_patch(body, k=10, step_um=0.25):
    """(somite index, u, s, d) over the middle of somite k, 10-60 um above the axis (one fibre layer's view)."""
    low_um, high_um = body.somite_edges_um[k], body.somite_edges_um[k + 1]
    u_um, d_um = np.meshgrid(np.arange(low_um + 2.0, high_um - 2.0, step_um), np.arange(10.0, 60.0, step_um))
    return np.full(u_um.shape, k), u_um, u_um + 0.7 * d_um, d_um


@pytest.mark.parametrize("pixel_um", [0.25, 1.0, 4.0])
def test_muscle_fibres_average_one_at_any_pixel_size(embryo, pixel_um):
    """Fibre lines, brightness and nuclei only redistribute the mCherry: averaged over the somites,
    1 (on fine and coarse grids alike, where the fine detail fades)."""
    body = _layer(embryo, "body").body
    means = []
    for k in range(2, SOMITE_COUNT - 2):  # each patch holds only ~7 fibres of random brightness: average many
        index, u_um, s_um, d_um = _somite_patch(body, k, step_um=0.5)
        means += [_fibers(body, index.ravel(), band, u_um.ravel(), s_um.ravel(), d_um.ravel(), pixel_um).mean()
                  for band in (-4, -3, -2, 4, 5, 6)]
    assert np.mean(means) == pytest.approx(1.0, abs=0.03)


def test_muscle_shows_fibres_along_the_body_with_dark_nuclei(embryo):
    """Across the body the fibres alternate every ~FIBER_WIDTH_UM with dim lines between them;
    along a fibre the mCherry is smooth apart from a few dark nuclei."""
    body = _layer(embryo, "body").body
    k, u_um, s_um, d_um = _somite_patch(body, step_um=0.1)
    fibers = _fibers(body, k.ravel(), FIBER_LAYERS + 1, u_um.ravel(), s_um.ravel(), d_um.ravel(), 0.1).reshape(u_um.shape)
    across = fibers[:, fibers.shape[1] // 2]
    dips = np.flatnonzero((across[1:-1] < across[:-2]) & (across[1:-1] < across[2:]) & (across[1:-1] < 0.6 * np.median(across)))
    spacing_um = np.diff(0.1 * dips)
    assert np.median(spacing_um[spacing_um > 2.0]) == pytest.approx(FIBER_WIDTH_UM, rel=0.15)
    along = fibers / np.median(fibers, axis=1, keepdims=True)
    assert (along < 0.6).mean() > 0.02  # boundaries and nuclei: dark spots and lines
    assert np.percentile(fibers.std(axis=1) / fibers.mean(axis=1), 50) < 0.5  # rows mostly within one fibre


def test_vessels_are_hollow_with_a_bright_wall(embryo):
    """Through the middle of a vessel the EGFP lies only in the wall: a near and a far interval with
    the dark lumen between them; at the edge, one interval through the wall seen edge-on."""
    tubes = _vessels(embryo)
    i = int(np.argmax(tubes.radii_um))  # the heart: the widest tube
    path, z_um, r_um = tubes.paths_um[i], float(tubes.z_um[i]), float(tubes.radii_um[i])
    middle = (path[len(path) // 2] + path[len(path) // 2 - 1]) / 2
    grid = np.arange(-0.25, 0.26, 0.5)
    for rows, cols, intervals in tubes.translated(-middle[0], -middle[1]).column_boxes(grid, grid):
        intervals = _evaluated(intervals)
        lows = [float(np.max(np.where(dens > 0, low, -np.inf))) for low, _, dens in intervals]
        highs = [float(np.max(np.where(dens > 0, high, -np.inf))) for _, high, dens in intervals]
        if np.isfinite(lows).all() and lows[0] > z_um:
            assert lows[0] - z_um == pytest.approx(r_um - VESSEL_WALL_UM, abs=0.5)
            assert highs[0] - lows[0] < VESSEL_WALL_UM + 0.5
            return
    raise AssertionError("no column through the middle of the heart tube")


@pytest.mark.parametrize("pixel_um", [0.2, 4.0])
def test_endothelial_cells_average_one_and_show_nuclei(embryo, pixel_um):
    """The endothelial mosaic (cell brightness, junctions, nuclear bulges) averages 1 over the vessels
    (one vessel holds only a few dozen cells of random brightness: average 30)."""
    table = _layer(embryo, "body").body.cells
    along_um, angle = np.meshgrid(np.arange(0.0, 300.0, 0.2), np.linspace(-np.pi, np.pi, 100, endpoint=False))
    for radius_um in (2.0, 5.5):
        cells = [_endothelium(table, tube, along_um.ravel(), angle.ravel(), radius_um, pixel_um) for tube in range(30)]
        assert np.mean(cells) == pytest.approx(1.0, abs=0.03)
        if pixel_um < 1.0:
            assert cells[0].max() > 1.8 * np.median(cells[0])  # nuclei bulge out bright
