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
    NOTOCHORD_PROFILE_UM, SOMITE_COUNT, Z_MID_UM, EmbryoBody, zebrafish_embryo,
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


def test_same_seed_same_embryo(embryo):
    again, other = zebrafish_embryo(seed=1), zebrafish_embryo(seed=2)
    body = _layer(embryo, "body").body
    assert np.array_equal(body.somite_edges_um, _layer(again, "body").body.somite_edges_um)
    assert all(np.array_equal(a, b) for a, b in zip(_vessels(embryo).paths_um, _vessels(again).paths_um))
    assert not np.array_equal(body.somite_edges_um, _layer(other, "body").body.somite_edges_um)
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


def test_build_and_drawing_are_fast_and_small():
    start = time.perf_counter()
    embryo = zebrafish_embryo(seed=3)
    assert time.perf_counter() - start < 0.5
    tubes = _vessels(embryo)
    stored_mb = sum(p.nbytes for p in tubes.paths_um) / 1e6
    assert stored_mb < 0.5  # analytic tissue: only the vessel paths are stored
    gfp = embryo.only("EGFP").translated(0.0, 0.0, 210.0)  # one 8-plane chunk at 10x (padded grid)
    planes_um = 76.0 + 2.75 * np.arange(8)
    start = time.perf_counter()
    rasterize(gfp.within_z(73.0, 99.0), 325.0, 1280, planes_um)
    assert time.perf_counter() - start < 1.0


def _prepare(microscope, settings):
    slices = []
    while len(slices) < 300:
        start = time.perf_counter()
        done = microscope.build_optics([settings], time_budget_ms=400.0)
        slices.append(time.perf_counter() - start)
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


def test_thick_engine_fits_the_browser_budget(prepared):
    microscope, settings, slices = prepared
    assert set(microscope.visible_dyes(settings)) == {"EGFP", AUTOFLUORESCENCE}
    assert all(isinstance(microscope.imager(settings, dye), SlabImager) for dye in microscope.visible_dyes(settings))
    assert max(slices) < 1.5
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
