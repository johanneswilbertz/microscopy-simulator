"""The live C. elegans specimen: reproducible anatomy, structures inside the body, gut
autofluorescence across channels, and the thick-specimen engine (speed, memory, light)."""

import time
from dataclasses import replace

import numpy as np
import pytest

import microscope_sim.worm as worm_module
from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope, WORM, stage_limit_um
from microscope_sim.presets import QUAD_CUBE_NAME
from microscope_sim.slab_imaging import SlabImager
from microscope_sim.specimens import Specimen, rasterize
from microscope_sim.worm import (
    AUTOFLUORESCENCE, CUTICLE_UM, FLATTENING, GRANULE_COUNT, GRANULE_FREE_APICAL_UM, HEIGHT_SCALE, MUSCLE_ANGLES_DEG,
    MUSCLE_EDGE_WOBBLE_DEG, MUSCLE_NUCLEUS_ANGLES_DEG, MUSCLE_THICKNESS_UM, NUCLEI_PER_TISSUE, STEP_UM,
    STRIATION_DEPTH, STRIATION_PERIOD_UM,
    WIDTH_SCALE, _muscle_cells, arc_um, c_elegans, pixel_average, worm_body, worm_nuclei,
)

CUBES = {"DAPI": ("DAPI (405 / 450-50)", (405.0,)), "GFP": ("GFP (488 / 525-50)", (488.0,)),
         "mCherry": ("mCherry (561 / 610-60)", (561.0,))}


@pytest.fixture(scope="module")
def worm():
    return c_elegans(seed=1)


def _body_coordinates(worm, xyz):
    """(centerline index, d, h) of stage positions, in the round body (the squash undone)."""
    body = worm.layers[0].body
    _, i = body._tree.query(xyz[:, :2])
    offset = xyz[:, :2] - body.centerline_um[i]
    return i, np.einsum("ij,ij->i", offset, body.normal[i]) / WIDTH_SCALE, xyz[:, 2] / HEIGHT_SCALE - body.radius_um[i]


def test_same_seed_same_worm_and_counts(worm):
    again, other = c_elegans(seed=1), c_elegans(seed=2)
    for a, b in zip(worm.spheres, again.spheres):
        assert np.array_equal(a.centers_um, b.centers_um) and np.array_equal(a.fluorophores_per_um3, b.fluorophores_per_um3)
    assert not np.array_equal(worm.spheres[0].centers_um, other.spheres[0].centers_um)
    nuclei, clumps, nucleoli, granules = worm.spheres
    gut_nuclei = worm.ellipsoids
    assert sum(NUCLEI_PER_TISSUE.values()) == 959 == len(nuclei.radii_um) + len(gut_nuclei) == len(nucleoli.radii_um)
    assert len(gut_nuclei) == NUCLEI_PER_TISSUE["intestine"]
    assert nuclei.label == clumps.label == nucleoli.label == "mCherry" and all(e.label == "mCherry" for e in gut_nuclei)
    assert np.all((nuclei.radii_um >= 0.9) & (nuclei.radii_um <= 1.9))
    assert len(clumps.radii_um) > 10 * 959  # chromatin texture in every nucleus
    assert granules.label == AUTOFLUORESCENCE and GRANULE_COUNT < len(granules.radii_um) < 1.5 * GRANULE_COUNT
    assert worm.labels == ("EGFP", "Gut autofluorescence", "mCherry")


def test_worm_lies_on_the_glass_within_reach_of_the_stage(worm):
    low_um, high_um = worm.z_range_um
    assert low_um >= 0.0 and 45.0 < high_um < 55.0  # ~50 um thick (flattened), resting on the coverslip
    body = worm.layers[0].body
    length_um = np.sum(np.linalg.norm(np.diff(body.centerline_um, axis=0), axis=1))
    assert length_um == pytest.approx(1000.0, rel=0.01)
    reach_um = stage_limit_um(WORM) + 40.0  # 40x: half a field beyond the stage travel
    assert np.all(np.abs(body.centerline_um) < reach_um)


def test_nuclei_lie_inside_the_cuticle(worm):
    nuclei = worm.spheres[0]
    centers = np.concatenate((nuclei.centers_um, [e.center_um for e in worm.ellipsoids]))
    reach = np.concatenate((nuclei.radii_um, [max(e.semi_axes_um) for e in worm.ellipsoids]))
    i, d_um, h_um = _body_coordinates(worm, centers)
    radius_um = worm.layers[0].body.radius_um[i]
    assert np.all(np.hypot(d_um, h_um) + reach / HEIGHT_SCALE <= radius_um + 0.5 + 1e-6)  # enough under the oval
    assert np.all(centers[:, 2] - np.concatenate((nuclei.radii_um, [e.semi_axes_um[2] for e in worm.ellipsoids])) >= 0.0)


def _nuclei(seed=1):
    rng = np.random.default_rng(seed)
    body = worm_body(rng)
    return body, worm_nuclei(rng, body, _muscle_cells(rng))


def test_each_nucleus_holds_exactly_its_histone(worm):
    """Base + chromatin clumps + nucleolus (negative: it cancels the base) = density x volume."""
    _, nuclei = _nuclei()
    expected = float(np.sum(nuclei.density_per_um3 * nuclei.volumes_um3))
    drawn = sum(s.total_fluorophores for s in worm.spheres[:3]) + sum(e.total_fluorophores for e in worm.ellipsoids)
    assert drawn == pytest.approx(expected, rel=1e-9)
    nucleoli = worm.spheres[2]
    assert np.all(nucleoli.fluorophores_per_um3 < 0)  # a dark nucleolus in every nucleus


def test_chromatin_clumps_and_nucleoli_stay_inside_their_nucleus(worm):
    _, nuclei = _nuclei()
    clumps, nucleoli = worm.spheres[1], worm.spheres[2]
    for spheres in (clumps, nucleoli):
        gap = np.linalg.norm(spheres.centers_um[:, None, :] - nuclei.centers_um[None, ::7, :], axis=2)
        owner = np.argmin(gap, axis=1)  # nearest of every 7th nucleus: check those spheres only
        mine = gap[np.arange(len(owner)), owner] < 0.5 * nuclei.axes_um[::7].min(axis=1)[owner]
        reach = nuclei.axes_um[::7].max(axis=1)[owner[mine]]
        assert np.all(gap[np.arange(len(owner)), owner][mine] + spheres.radii_um[mine] <= reach + 1e-6)


def test_intestinal_nuclei_are_large_and_elongated_along_the_body(worm):
    body = worm.layers[0].body
    for nucleus in worm.ellipsoids:
        a, b, c = nucleus.semi_axes_um
        assert a > 1.4 * b and b == c and a > 3.5  # long axis ~8 um, vs ~2-3 um for other nuclei
        _, k = body._tree.query(nucleus.center_um[:2])
        heading_deg = np.degrees(np.arctan2(body.tangent[k, 1], body.tangent[k, 0]))
        assert abs((nucleus.angle_deg - heading_deg + 90.0) % 180.0 - 90.0) < 5.0


def test_granules_fill_the_gut_but_leave_the_lumen_free(worm):
    granules, body = worm.spheres[3], worm.layers[0].body
    i, d_um, h_um = _body_coordinates(worm, granules.centers_um)
    rho_um = np.hypot(d_um + body.intestine_shift_um[i], h_um)  # from the intestine's center
    assert np.all(rho_um + granules.radii_um <= body.intestine_radius_um[i] + 0.3)
    assert np.all(rho_um - granules.radii_um >= body.lumen_radius_um[i] + GRANULE_FREE_APICAL_UM - 0.3)
    s_um = i * STEP_UM
    assert 140.0 < s_um.min() and s_um.max() < 880.0  # from behind the pharynx to the rectum


def test_lumen_is_a_dark_gap_in_the_gut(worm):
    """Through the intestine's center the diffuse gut autofluorescence is missing where the lumen is."""
    gut, body = worm.layers[1], worm.layers[0].body
    k = 1000  # mid-body, s = 500 um
    center_xy = body.centerline_um[k] - body.normal[k] * WIDTH_SCALE * body.intestine_shift_um[k]
    x_um, y_um = np.array([center_xy[0] - 0.05, center_xy[0] + 0.05]), np.array([center_xy[1] - 0.05, center_xy[1] + 0.05])
    _, _, intervals = gut.columns(x_um, y_um)
    axis_um, lumen_um = HEIGHT_SCALE * body.radius_um[k], HEIGHT_SCALE * body.lumen_radius_um[k]
    for z_low, z_high, density in intervals:
        assert np.all(density > 0)
        assert np.all((z_high <= axis_um - lumen_um + 0.1) | (z_low >= axis_um + lumen_um - 0.1))


def test_muscle_stays_in_four_quadrants_under_the_cuticle(worm):
    """Every muscle voxel lies in the shell under the cuticle, away from the lateral lines and midlines."""
    body = worm.layers[0].body
    k = 1000
    planes_um = np.arange(0.0, 53.0, 0.5)
    stage = Specimen("muscle", layers=(worm.layers[0].translated(*-body.centerline_um[k]),))
    volume = rasterize(stage, 250.0, 256, planes_um)
    j, row, col = np.nonzero(volume > 0)
    xy = (np.column_stack((col, row)) - 128) * 0.25 + body.centerline_um[k]
    i, d_um, h_um = _body_coordinates(worm, np.column_stack((xy, planes_um[j])))
    rho_um = np.hypot(d_um, h_um)
    outer_um = body.radius_um[i] - CUTICLE_UM
    slack_um = 0.6 / HEIGHT_SCALE  # voxel size, in the round body
    assert np.all((rho_um > outer_um - MUSCLE_THICKNESS_UM - slack_um) & (rho_um < outer_um + slack_um))
    angle_deg = np.degrees(np.arctan2(np.abs(h_um), np.abs(d_um)))  # from the dorsal/ventral midline
    wobble_deg = max(MUSCLE_EDGE_WOBBLE_DEG)
    assert np.all((angle_deg > MUSCLE_ANGLES_DEG[0] - wobble_deg - 3.0) & (angle_deg < MUSCLE_ANGLES_DEG[-1] + wobble_deg + 3.0))
    for low, high in ((0, 60), (-60, 0)):  # all four quadrants are stained
        for sign in (1, -1):
            assert np.any((d_um * sign > 0) & (h_um > low) & (h_um < high))


def test_drawing_conserves_light_at_any_pixel_size(worm):
    """The whole worm drawn on a fine and on a 4x coarser grid (like near planes and far haze;
    haze pixels are at most ~1.3 um) holds the same light; nuclei and granules hold exactly their dye."""
    planes_um = np.arange(-1.0, 63.0, 2.0)
    fine = rasterize(worm, 825.6, 1300, planes_um).sum()
    assert rasterize(worm, 3302.4, 325, planes_um).sum() == pytest.approx(fine, rel=0.005)
    spheres = Specimen("spheres", spheres=worm.spheres)
    assert rasterize(spheres, 6604.8, 163, planes_um).sum() == pytest.approx(
        sum(s.total_fluorophores for s in worm.spheres), rel=1e-4)


def test_gut_autofluorescence_spills_into_several_channels():
    """Strongest in the DAPI channel (the worm has no blue dye), clearly in GFP, faintly in mCherry
    (the red tail: drawn, but ~1 % of the DAPI channel's signal)."""
    microscope = VirtualMicroscope(seed=0)
    per_molecule = {}
    for cube, (name, lasers) in CUBES.items():
        settings = AcquisitionSettings(WORM, "40x / 0.75 Dry", 30.0, 1.0, 100.0, filter_cube_name=name,
                                       lasers_on_nm=lasers)
        per_molecule[cube] = microscope.dye_photons(settings)
        visible = microscope.visible_dyes(settings)
        assert AUTOFLUORESCENCE in visible
    auto = {cube: photons[AUTOFLUORESCENCE] for cube, photons in per_molecule.items()}
    assert per_molecule["DAPI"]["EGFP"] < 0.1 * auto["DAPI"]  # the DAPI channel shows autofluorescence only
    assert 0.1 < auto["GFP"] / auto["DAPI"] < 0.4
    assert 0.0 < auto["mCherry"] / auto["DAPI"] < 0.03


def test_build_is_fast_and_small(time_limit_s):
    start = time.perf_counter()
    worm = c_elegans(seed=3)
    assert time.perf_counter() - start < time_limit_s(1.0)
    stored_mb = sum(a.nbytes for s in worm.spheres for a in (s.centers_um, s.radii_um, s.fluorophores_per_um3)) / 1e6
    body = worm.layers[0].body
    stored_mb += sum(getattr(body, f).nbytes for f in ("centerline_um", "tangent", "normal", "radius_um")) / 1e6
    assert stored_mb < 2.0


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
    """The worm prepared at 40x in the GFP channel (muscle GFP + gut autofluorescence)."""
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    settings = AcquisitionSettings(WORM, "40x / 0.75 Dry", 30.0, 1.0, 100.0)
    microscope.acquire(settings, preview=True)
    return microscope, settings, _prepare(microscope, settings)


def test_thick_engine_in_short_steps_with_a_close_preview(prepared, time_limit_s):
    microscope, settings, slices = prepared
    low_um, high_um = microscope.focus_range_um(WORM)
    assert low_um < 0.0 and high_um > 2 * HEIGHT_SCALE * 30.0  # focus through the whole (flattened) worm
    assert all(isinstance(microscope.imager(settings, dye), SlabImager) for dye in microscope.visible_dyes(settings))
    assert max(slices) < time_limit_s(1.5)
    exact = microscope.mean_photon_image(settings)
    assert microscope.mean_photon_image(settings, preview=True).mean() == pytest.approx(exact.mean(), rel=0.03)
    assert microscope.view_memory_mb([settings]) < 400.0


def test_far_surface_blur_spreads_beyond_the_field(prepared):
    """The worm is a band narrower than the 40x field: its light stays nearly all in view, but
    focused on one surface, the far surface's wide blur (~55 um away) spills past the field edges."""
    microscope, settings, _ = prepared
    means = [microscope.mean_photon_image(replace(settings, focus_um=z_um)).mean() for z_um in (5.0, 30.0, 55.0)]
    assert means[1] == max(means) and min(means) / max(means) > 0.85


@pytest.mark.parametrize("objective", ["10x / 0.30 Dry", "63x / 1.40 Oil"])
def test_three_colors_fit_the_browser_budget(objective):
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    settings = AcquisitionSettings(WORM, objective, 30.0, 1.0, 100.0, filter_cube_name=QUAD_CUBE_NAME,
                                   lasers_on_nm=(405.0, 488.0, 561.0))
    _prepare(microscope, settings)
    assert np.isfinite(microscope.acquire(settings)).all()
    assert not microscope.memory_heavy([settings])


def test_body_map_prepass_is_exact(worm, monkeypatch):
    """Testing every 8th pixel first (reach widened by a block diagonal) changes no pixel of the map."""
    body = next(layer for layer in worm.layers if hasattr(layer, "body")).body
    x_um = (np.arange(700) - 350) * 0.65 + 41.3
    fast = body._map(x_um, x_um)
    monkeypatch.setattr(type(body), "_near_body", lambda self, gx, gy, reach_um: np.ones(gx.shape, dtype=bool))
    full = body._map(x_um, x_um)
    assert fast[:2] == full[:2] and np.array_equal(fast[2], full[2])
    inside = full[2] >= 0
    assert inside.mean() > 0.05 and np.array_equal(fast[3][inside], full[3][inside])


def _face_on(worm, s_um, row=1, quadrant=1, n=4000, pixel_um=0.01):
    """Muscle GFP density along a line around the body (along the oval surface), at s, in one row: the shell
    seen face-on (h = rho), drawn with tiny pixels."""
    muscle, body = worm.layers[0].muscle, worm.layers[0].body
    k = body.index(s_um)
    bounds = muscle.angle_bounds_rad[quadrant, k]
    rho_um = body.radius_um[k] - CUTICLE_UM - MUSCLE_THICKNESS_UM / 2
    angle = np.linspace(bounds[row] + 0.02, bounds[row + 1] - 0.02, n)
    q, s = np.full(n, quadrant), np.full(n, float(s_um))
    density = muscle.shell_density(q, row, s, rho_um * np.cos(angle), rho_um * np.sin(angle), np.tile(bounds, (n, 1)),
                                   np.full(n, rho_um), pixel_um)
    return arc_um(rho_um, angle), density


def test_muscle_shows_striations_with_the_sarcomere_spacing(worm):
    """Around the body (face-on, fine pixels) the GFP is striped every 1.2-1.5 um, +/- ~STRIATION_DEPTH."""
    c_um, density = _face_on(worm, 400.0)
    detrended = density / np.convolve(density, np.ones(301) / 301, mode="same")
    middle = slice(400, -400)
    spectrum = np.abs(np.fft.rfft(detrended[middle] - detrended[middle].mean()))
    freq = np.fft.rfftfreq(len(detrended[middle]), c_um[1] - c_um[0])
    period_um = 1.0 / freq[np.argmax(spectrum[1:]) + 1]
    assert STRIATION_PERIOD_UM[0] * 0.9 < period_um < STRIATION_PERIOD_UM[1] * 1.1
    swing = (np.percentile(detrended[middle], 95) - np.percentile(detrended[middle], 5)) / 2
    assert 0.5 * STRIATION_DEPTH < swing < 1.5 * STRIATION_DEPTH


def test_stripes_finer_than_the_grid_are_averaged_away():
    """No moire: the stripe contrast a pixel keeps is sinc(f) for coarse stripes and 0 near the grid limit."""
    assert pixel_average(np.array([0.0]))[0] == pytest.approx(1.0)
    assert pixel_average(np.array([0.2]))[0] == pytest.approx(np.sinc(0.2))
    assert np.all(pixel_average(np.array([0.45, 0.5, 2.0])) == 0.0)


def test_muscle_dims_at_cell_junctions_and_nuclei(worm):
    """A muscle nucleus excludes the cytosolic GFP; a cell's end is a dim line."""
    muscle, body = worm.layers[0].muscle, worm.layers[0].body
    q, row, s_um = next((q, r, s) for q, r, s in muscle.centers() if 380.0 < s < 620.0 and r == 0)
    k = body.index(s_um)
    bounds = muscle.angle_bounds_rad[q, k]
    rho_um = body.radius_um[k] - CUTICLE_UM - MUSCLE_THICKNESS_UM / 2
    width_um = rho_um * (bounds[row + 1] - bounds[row])

    def gfp(s, angle):
        u = np.clip((angle - bounds[row]) / (bounds[row + 1] - bounds[row]), 0, 1)
        return muscle.density(np.array([q]), row, np.array([s]), np.array([angle]), rho_um, np.array([u]), width_um)[0][0]

    nucleus = np.radians(MUSCLE_NUCLEUS_ANGLES_DEG[row])
    assert gfp(s_um, nucleus) < 0.3 * gfp(s_um + 6.0, nucleus)
    middle = (bounds[row] + bounds[row + 1]) / 2
    edges = muscle.edges_um[q][row]
    end_um = edges[np.argmin(np.abs(edges - s_um)) + 1]  # the next cell end at the row's middle
    assert gfp(end_um, middle) < 0.6 * gfp(end_um - 5.0, middle)


def test_granules_have_cores_inside_them(worm):
    """Granules beyond GRANULE_COUNT are brighter cores, each inside its granule."""
    granules = worm.spheres[3]
    shells, cores = slice(0, GRANULE_COUNT), slice(GRANULE_COUNT, None)
    gap = np.linalg.norm(granules.centers_um[cores, None, :] - granules.centers_um[None, shells, :], axis=2)
    host = np.argmin(gap - granules.radii_um[None, shells], axis=1)
    assert np.all(gap[np.arange(len(host)), host] + granules.radii_um[cores] <= granules.radii_um[shells][host] + 1e-6)


def _across_body(layer, k=1000, step_um=0.1):
    """A line of pixels through the centerline at index k, along the grid axis closest to the
    body's normal there; returns the line (x, y) and the length across the body per pixel."""
    body = layer.body
    axis = int(np.argmax(np.abs(body.normal[k])))
    line_um = body.centerline_um[k, axis] + np.arange(-60.0, 60.0, step_um)
    other = np.array([body.centerline_um[k, 1 - axis]])
    x_um, y_um = (line_um, other) if axis == 0 else (other, line_um)
    return x_um, y_um, step_um * abs(body.normal[k, axis])


def test_coverslip_flattens_the_worm_without_changing_its_volume(worm):
    """Mid-body the worm is wider in the image and lower in Z than round, with the same cross-section area."""
    layer = worm.layers[0]
    x_um, y_um, per_px_um = _across_body(layer)
    _, _, index, _ = layer.body.coordinates(x_um, y_um)
    width_um = np.count_nonzero(index >= 0) * per_px_um
    height_um = layer.z_extent_um[1]
    assert height_um / width_um == pytest.approx(FLATTENING, rel=0.03)
    assert np.pi / 4 * width_um * height_um == pytest.approx(np.pi * layer.body.radius_um[1000] ** 2, rel=0.03)


def _muscle_near_glass_um(layer, depth_um=3.0):
    """Width across the body (mid-body) of the muscle lying within depth_um of its lowest point."""
    x_um, y_um, per_px_um = _across_body(layer)
    _, _, intervals = layer.columns(x_um, y_um)
    lowest_um = min(float(z_low[density > 0].min()) for z_low, _, density in intervals)
    near = np.zeros(intervals[0][0].shape, dtype=bool)
    for z_low, _, density in intervals:
        near |= (density > 0) & (z_low < lowest_um + depth_um)
    return np.count_nonzero(near) * per_px_um


def test_flattened_underside_brings_more_muscle_into_one_plane(worm, monkeypatch):
    """The flattened underside curves less, so ~1.4x more muscle lies within 3 um of the glass than
    in a round worm."""
    flat_um = _muscle_near_glass_um(worm.layers[0])
    monkeypatch.setattr(worm_module, "WIDTH_SCALE", 1.0)
    monkeypatch.setattr(worm_module, "HEIGHT_SCALE", 1.0)
    round_um = _muscle_near_glass_um(c_elegans(seed=1).layers[0])
    assert flat_um > 1.25 * round_um
