"""Z-stacks: plane positions, cost before recording, cumulative bleaching, light dose, Nyquist."""

from dataclasses import replace

import numpy as np
import pytest

from microscope_sim.focus import contact_focus_position_um
from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope
from microscope_sim.optics import axial_nyquist_step_um
from microscope_sim.presets import OBJECTIVES, Z_STEP_SETTLE_S, ZSTACK_FRAME_LIMIT, ZSTACK_FRAME_WARNING
from microscope_sim.zstack import (
    ZStackPlan, ZStackRecorder, axial_nyquist_step_for, brightest_row_px, frame_plan, max_intensity_projection, record_frame,
    record_zstack, stack_cost, stack_duration_s, stacks_to_keep, xz_aspect_ratio, xz_section,
)

CELLS = "Fixed cells (DAPI, EGFP, mCherry)"
LIVE = "Live cells (Hoechst, EGFP, mito-mCherry)"
BEADS = "Multi-color beads (sub-resolution)"
GFP_40X = AcquisitionSettings(CELLS, "40x / 0.75 Dry", 1.5, 1.0, 100.0)


def _record(microscope, settings, plan, **kwargs):
    """Single-channel stack: the laser is on for the whole exposure of each plane."""
    return record_zstack(microscope, plan, {"Camera": settings}, [(settings, 1.0)],
                         settings.exposure_ms / 1000.0, **kwargs)


def _cost(microscope, settings, plan, **kwargs):
    return stack_cost(microscope, plan, {"Camera": settings}, [(settings, 1.0)],
                      settings.exposure_ms / 1000.0, **kwargs)


def test_planes_run_from_bottom_to_top_in_whole_steps():
    assert np.allclose(ZStackPlan(-1.0, 1.0, 0.5).planes_um, [-1.0, -0.5, 0.0, 0.5, 1.0])
    assert ZStackPlan(0.0, 1.1, 0.5).n_planes == 3  # a last partial step is left out
    assert ZStackPlan(2.0, 2.0, 0.3).n_planes == 1


@pytest.mark.parametrize("bottom, top, step", [(0.0, 1.0, 0.0), (0.0, 1.0, -0.2), (1.0, 0.0, 0.2)])
def test_invalid_plans_are_rejected(bottom, top, step):
    with pytest.raises(ValueError):
        ZStackPlan(bottom, top, step)


def test_duration_counts_every_exposure_and_every_focus_move():
    assert stack_duration_s(10, 0.2) == pytest.approx(10 * 0.2 + 9 * Z_STEP_SETTLE_S)
    assert stack_duration_s(1, 0.2) == pytest.approx(0.2)  # one plane: no move


def test_stack_has_one_frame_per_plane_and_follows_binning():
    microscope = VirtualMicroscope(seed=0)
    binned = replace(GFP_40X, binning=2)
    stack = _record(microscope, binned, ZStackPlan(0.0, 1.0, 0.5), bleach=False)
    assert stack.frames_adu["Camera"].shape == (3, 256, 256)
    assert stack.frames_adu["Camera"].dtype == np.uint16
    assert stack.pixel_size_um == pytest.approx(2 * 6.5 / 40)


def test_recording_is_reproducible_with_the_same_seed():
    plan = ZStackPlan(0.0, 1.0, 0.5)
    first = _record(VirtualMicroscope(seed=3), GFP_40X, plan).frames_adu["Camera"]
    second = _record(VirtualMicroscope(seed=3), GFP_40X, plan).frames_adu["Camera"]
    assert np.array_equal(first, second)


def test_earlier_planes_bleach_the_later_ones():
    """Ten planes at (almost) the same focus with strong light: each frame is dimmer than the one
    before, and the signal lost matches the predicted surviving fraction."""
    microscope = VirtualMicroscope(seed=0)
    bright = replace(GFP_40X, laser_power_mw=20.0, exposure_ms=200.0)
    plan = ZStackPlan(1.5, 1.509, 0.001)
    cost = _cost(microscope, bright, plan)
    frames = _record(microscope, bright, plan).frames_adu["Camera"].reshape(plan.n_planes, -1)
    # Bright vesicles saturate the first frames, which would hide their fading: leave them out.
    never_clipped = frames[0] < microscope.camera.max_adu
    signal = frames[:, never_clipped].mean(axis=1) - microscope.camera.offset_adu
    assert np.all(np.diff(signal) < 0)
    remaining = microscope.fluorescence_remaining(bright)["EGFP"]
    # The estimate errs slightly on the safe side (the beam is brighter at the center).
    assert cost.fluorescence_remaining["EGFP"] <= remaining
    assert remaining == pytest.approx(cost.fluorescence_remaining["EGFP"], rel=0.01)
    assert remaining < 0.6
    # The last frame was recorded after 9 of the 10 planes' light.
    assert signal[-1] / signal[0] == pytest.approx(remaining ** (9 / 10), rel=0.05)


def test_without_photobleaching_nothing_fades():
    microscope = VirtualMicroscope(seed=0)
    _record(microscope, replace(GFP_40X, laser_power_mw=20.0), ZStackPlan(0.0, 2.0, 0.5), bleach=False)
    assert microscope.fluorescence_remaining(GFP_40X)["EGFP"] == 1.0


def test_live_cells_receive_the_predicted_dose_even_without_bleaching():
    """The cost estimate is the dose the most exposed cell in view actually receives. The
    photobleaching switch spares the dyes, never the cells (as in live viewing)."""
    live = AcquisitionSettings(LIVE, "40x / 0.75 Dry", 1.5, 1.0, 100.0)
    plan = ZStackPlan(0.0, 4.0, 0.25)
    microscope = VirtualMicroscope(seed=0)
    cost = _cost(microscope, live, plan, bleach=False)
    _record(microscope, live, plan, bleach=False)
    received = microscope.phototoxicity_status([(live, 1.0)]).max_dose_j_per_cm2
    assert cost.dose_j_per_cm2 > 1.0
    assert received == pytest.approx(cost.dose_j_per_cm2, rel=0.01)
    assert microscope.phototoxicity(LIVE).clock_s == pytest.approx(cost.duration_s)  # focus moves take time too


def test_fixed_samples_have_no_dose():
    assert _cost(VirtualMicroscope(), GFP_40X, ZStackPlan(0.0, 1.0, 0.5)).dose_j_per_cm2 is None


def test_bead_stack_peaks_in_focus_and_fades_on_both_sides():
    """Axial profile of sub-resolution beads: the widefield PSF is brightest at best focus."""
    beads = AcquisitionSettings(BEADS, "63x / 1.40 Oil", 0.0, 0.1, 100.0)
    stack = _record(VirtualMicroscope(seed=0), beads, ZStackPlan(-2.0, 3.0, 0.25), bleach=False)
    peaks = stack.frames_adu["Camera"].reshape(len(stack.planes_um), -1).max(axis=1).astype(float)
    best = int(np.argmax(peaks))
    assert 0 < best < len(peaks) - 1
    assert peaks[0] < 0.3 * peaks[best] and peaks[-1] < 0.3 * peaks[best]


def test_nyquist_step_uses_the_formula_and_shrinks_with_na():
    microscope = VirtualMicroscope()
    expected = axial_nyquist_step_um(522.0, 0.75, 1.0)  # EGFP's light detected through the GFP filter
    single = replace(GFP_40X, specimen_name=BEADS, lasers_on_nm=(488.0,))
    steps = {name: axial_nyquist_step_for(microscope, {"c": replace(single, objective_name=name)})
             for name in OBJECTIVES}
    assert steps["40x / 0.75 Dry"] <= expected + 1e-9  # strictest dye in view (can be bluer than EGFP)
    assert steps["10x / 0.30 Dry"] > steps["40x / 0.75 Dry"] > steps["63x / 1.40 Oil"] > steps["100x / 1.45 Oil"]


def test_nyquist_step_uses_the_liquid_actually_under_the_lens():
    """B16: water on an oil lens: the focus moves in water (n 1.333, usable NA 1.333), so the
    axial band and the Nyquist step follow water's index, not the lens's design index."""
    import math
    microscope = VirtualMicroscope()
    oil = replace(GFP_40X, specimen_name=BEADS, lasers_on_nm=(488.0,), objective_name="63x / 1.40 Oil")
    matched = axial_nyquist_step_for(microscope, {"c": oil})
    in_water = axial_nyquist_step_for(microscope, {"c": replace(oil, immersion_name="Water")})
    band_oil, band_water = 1.518 - math.sqrt(1.518**2 - 1.40**2), 1.333
    assert in_water / matched == pytest.approx(band_oil / band_water, rel=1e-6)


def test_cost_flags_undersampling_and_lens_contact():
    microscope = VirtualMicroscope()
    nyquist_um = _cost(microscope, GFP_40X, ZStackPlan(0.0, 2.0, 0.1)).nyquist_step_um
    assert not _cost(microscope, GFP_40X, ZStackPlan(0.0, 2.0, nyquist_um)).undersampled
    assert _cost(microscope, GFP_40X, ZStackPlan(0.0, 4.0, 2 * nyquist_um)).undersampled
    contact_um = contact_focus_position_um(OBJECTIVES[GFP_40X.objective_name])
    assert not _cost(microscope, GFP_40X, ZStackPlan(0.0, 2.0, 0.5)).lens_touches_coverslip
    assert _cost(microscope, GFP_40X, ZStackPlan(contact_um - 1.0, contact_um + 1.0, 0.5)).lens_touches_coverslip


def test_max_intensity_projection_takes_each_pixel_brightest_plane():
    frames = np.array([[[1, 9], [3, 0]], [[5, 2], [3, 7]]], dtype=np.uint16)
    projection = max_intensity_projection(frames)
    assert projection.dtype == np.uint16
    assert np.array_equal(projection, [[5, 9], [3, 7]])


def test_projection_of_noisy_planes_raises_the_background():
    """The maximum of many noisy planes is brighter than a typical plane: background is not preserved."""
    stack = _record(VirtualMicroscope(seed=0), GFP_40X, ZStackPlan(-1.0, 4.0, 0.5), bleach=False)
    frames = stack.frames_adu["Camera"]
    background = lambda image: float(np.percentile(image, 10))  # dark pixels between the cells
    assert background(max_intensity_projection(frames)) > max(background(f) for f in frames)


def _width_um(profile, center, step_um):
    """Full width at half maximum of a peak above its local background (whole samples, in um)."""
    above = profile - np.min(profile)
    half = above[center] / 2.0
    left = center
    while left > 0 and above[left - 1] >= half:
        left -= 1
    right = center
    while right < len(above) - 1 and above[right + 1] >= half:
        right += 1
    return (right - left + 1) * step_um


def _bead_widths_um(objective_name, bottom_um, top_um):
    """(lateral, axial) FWHM of the brightest bead in a fine stack, read from its side view.
    The axial width is converted from knob travel to depth in the sample (focal shift)."""
    beads = AcquisitionSettings(BEADS, objective_name, 0.0, 0.1, 100.0)
    microscope = VirtualMicroscope(seed=0)
    stack = _record(microscope, beads, ZStackPlan(bottom_um, top_um, 0.1), bleach=False)
    frames = stack.frames_adu["Camera"]
    plane, row, col = np.unravel_index(np.argmax(frames), frames.shape)
    side = xz_section(frames, int(row)).astype(float)
    assert side.shape == (len(stack.planes_um), frames.shape[2])
    window = slice(max(col - 15, 0), col + 16)
    return (_width_um(side[plane, window], int(col) - window.start, stack.pixel_size_um),
            _width_um(side[:, col], int(plane), stack.z_step_um) * microscope.axial_scale(beads))


def test_side_view_shows_beads_stretched_along_z_more_at_lower_na():
    """Widefield PSF in XZ: a sub-resolution bead is longer along Z than across, and the
    stretch grows as NA falls (axial width ~ 1/NA^2, lateral ~ 1/NA)."""
    lateral_dry_um, axial_dry_um = _bead_widths_um("40x / 0.75 Dry", -3.0, 5.0)
    lateral_oil_um, axial_oil_um = _bead_widths_um("63x / 1.40 Oil", -2.0, 3.0)
    assert axial_dry_um > 2.5 * lateral_dry_um  # ~2.8 (widths counted in whole pixels and planes)
    assert axial_oil_um > 2.0 * lateral_oil_um
    assert axial_dry_um / lateral_dry_um > axial_oil_um / lateral_oil_um


def test_side_view_rows_and_proportions():
    frames = np.zeros((4, 6, 8), dtype=np.uint16)
    frames[:, 2, :] = np.arange(4)[:, None]  # row 2 holds each plane's index
    assert np.array_equal(xz_section(frames, 2)[:, 0], [0, 1, 2, 3])  # bottom plane first
    assert brightest_row_px(frames) == 2
    with pytest.raises(ValueError):
        xz_section(frames, 6)
    # 20 planes of 0.5 um (10 um deep) over 8 px of 2.5 um (20 um wide): half as high as wide.
    assert xz_aspect_ratio(20, 0.5, 8, 2.5) == pytest.approx(0.5)


def test_stacks_above_the_frame_limit_are_refused():
    """Browser limit on planes x channels: refused before any light reaches the sample."""
    assert ZSTACK_FRAME_WARNING < ZSTACK_FRAME_LIMIT
    microscope = VirtualMicroscope(seed=0)
    three = {name: GFP_40X for name in ("a", "b", "c")}
    too_many = ZStackPlan(0.0, 0.1 * (ZSTACK_FRAME_LIMIT // 3), 0.1)  # one plane more than the limit allows
    assert too_many.n_planes * 3 > ZSTACK_FRAME_LIMIT
    with pytest.raises(ValueError):
        record_zstack(microscope, too_many, three, [(GFP_40X, 1.0)], 0.1)
    assert microscope.fluorescence_remaining(GFP_40X)["EGFP"] == 1.0


def test_closed_shutter_records_dark_frames_without_light_on_the_sample():
    """B10: with the shutter closed a stack holds dark frames (offset and read noise, as in the live
    view): nothing bleaches, live cells get no dose, the plan shows no light time, and the sample's
    clock still runs for the whole stack."""
    live = AcquisitionSettings(LIVE, "40x / 0.75 Dry", 1.5, 20.0, 100.0)
    plan = ZStackPlan(0.0, 1.0, 0.25)
    microscope = VirtualMicroscope(seed=0)
    cost = _cost(microscope, live, plan, shutter_open=False)
    stack = _record(microscope, live, plan, shutter_open=False)
    frames = stack.frames_adu["Camera"]
    dark = microscope.dark_frame(live)
    assert not stack.shutter_open and frames.shape == (plan.n_planes, *dark.shape)
    assert abs(float(frames.mean()) - float(dark.mean())) < 1.0  # offset only, no specimen
    assert float(frames.std()) == pytest.approx(float(dark.std()), rel=0.1)  # read noise only
    assert cost.light_on_s == 0.0 and cost.dose_j_per_cm2 is None
    assert all(f == 1.0 for f in cost.fluorescence_remaining.values())
    assert all(f == 1.0 for f in microscope.fluorescence_remaining(live).values())
    assert microscope.phototoxicity(LIVE).cell_doses_j_per_cm2().max() == 0.0
    assert microscope.phototoxicity(LIVE).clock_s == pytest.approx(cost.duration_s)


def test_open_shutter_stack_still_shows_the_specimen():
    microscope = VirtualMicroscope(seed=0)
    stack = _record(microscope, GFP_40X, ZStackPlan(1.5, 1.5, 0.5))
    assert stack.shutter_open
    assert float(stack.frames_adu["Camera"].mean()) > float(microscope.dark_frame(GFP_40X).mean()) + 20.0


# Acquire (single frames): a frame is a one-plane stack at the current focus.
def test_a_frame_is_one_exact_exposure_at_the_current_focus():
    settings = replace(GFP_40X, focus_um=1.2)
    frame = record_frame(VirtualMicroscope(seed=5), {"Camera": settings}, [(settings, 1.0)], 0.1)
    assert frame.frames_adu["Camera"].shape == (1, 512, 512)
    assert np.allclose(frame.planes_um, [1.2])
    assert frame.duration_s == pytest.approx(0.1)  # one image, no focus move
    same = VirtualMicroscope(seed=5).acquire(settings)  # what an exact live frame records with the same seed
    assert np.array_equal(frame.frames_adu["Camera"][0], same)
    assert frame_plan(1.2).n_planes == 1


def test_a_frame_bleaches_the_sample_and_a_closed_shutter_gives_a_dark_frame():
    microscope = VirtualMicroscope(seed=0)
    bright = replace(GFP_40X, laser_power_mw=(50.0,), exposure_ms=500.0)
    before = microscope.fluorescence_remaining(bright)["EGFP"]
    record_frame(microscope, {"Camera": bright}, [(bright, 1.0)], 0.5)
    assert microscope.fluorescence_remaining(bright)["EGFP"] < before  # a real exposure costs dye
    lit = microscope.fluorescence_remaining(bright)["EGFP"]
    dark = record_frame(microscope, {"Camera": bright}, [(bright, 1.0)], 0.5, shutter_open=False)
    assert not dark.shutter_open
    assert microscope.fluorescence_remaining(bright)["EGFP"] == pytest.approx(lit)  # no light, no bleaching
    signal = record_frame(VirtualMicroscope(seed=0), {"Camera": bright}, [(bright, 1.0)], 0.5)
    assert dark.frames_adu["Camera"].mean() < signal.frames_adu["Camera"].mean()


def test_frames_and_stacks_share_the_results_limits():
    microscope = VirtualMicroscope(seed=0)
    frame = record_frame(microscope, {"Camera": GFP_40X}, [(GFP_40X, 1.0)], 0.1)
    stack = _record(microscope, GFP_40X, ZStackPlan(0.0, 1.0, 0.5))
    assert stacks_to_keep([frame] * 30, 20, 300.0) == 20  # frames: the count limit
    assert stacks_to_keep([stack, frame, frame], 20, 1.2) == 2  # memory: the newest that fit (0.5 MB per frame)


def test_a_stack_recorded_in_short_slices_is_the_same_stack():
    """Phase 1 step 3: the browser records a stack in slices of ~0.4 s (ZStackRecorder.step), so the page
    stays responsive. Slicing changes nothing in the result; the time left is estimated from the pace."""
    plan = ZStackPlan(0.0, 1.5, 0.5)
    whole = _record(VirtualMicroscope(seed=3), GFP_40X, plan)
    recorder = ZStackRecorder(VirtualMicroscope(seed=3), plan, {"Camera": GFP_40X}, [(GFP_40X, 1.0)],
                              GFP_40X.exposure_ms / 1000.0)
    assert recorder.seconds_left() is None and not recorder.finished
    with pytest.raises(RuntimeError):
        recorder.result()
    assert not recorder.step(max_planes=1) and recorder.planes_done == 1
    assert recorder.seconds_left() > 0.0
    slices = 1
    while not recorder.step(time_budget_ms=1.0):  # tiny slices: at least one piece of work each
        slices += 1
    assert slices >= 2 and recorder.seconds_left() == 0.0
    sliced = recorder.result()
    assert np.array_equal(sliced.frames_adu["Camera"], whole.frames_adu["Camera"])
    assert sliced.duration_s == whole.duration_s


def test_a_cancelled_stack_leaves_only_the_light_already_given():
    """A cancelled stack is dropped (nothing saved), but the planes recorded so far did light the
    sample: their bleaching stays, and no more than that."""
    bright = replace(GFP_40X, laser_power_mw=20.0, exposure_ms=200.0)
    plan = ZStackPlan(1.5, 1.509, 0.001)  # ten planes
    schedule, cycle_s = [(bright, 1.0)], bright.exposure_ms / 1000.0
    full, part = VirtualMicroscope(seed=0), VirtualMicroscope(seed=0)
    ZStackRecorder(full, plan, {"Camera": bright}, schedule, cycle_s).step()
    recorder = ZStackRecorder(part, plan, {"Camera": bright}, schedule, cycle_s)
    recorder.step(max_planes=3)
    del recorder  # cancelled
    left_full, left_part = (m.fluorescence_remaining(bright)["EGFP"] for m in (full, part))
    assert left_full < left_part < 1.0
    expected = _cost(VirtualMicroscope(seed=0), bright, ZStackPlan(1.5, 1.502, 0.001)).fluorescence_remaining["EGFP"]
    assert left_part == pytest.approx(expected, rel=0.01)  # three planes' worth


def test_the_frame_bookkeeping_of_a_whole_stack_block_stays_cached(monkeypatch):
    """U14: every recording slice checks the optics of all frames of a block (SUMS_BLOCK_PLANES planes x
    up to 4 channels, plus the live view). If the per-frame caches hold fewer, each check evicts what the
    next one needs: the 0-100 um zebrafish stack took 35 min in the browser (10.7 min before the block
    engine). A second pass over a 4-channel block must compute nothing again."""
    from microscope_sim import microscope as module
    from microscope_sim.zstack import SUMS_BLOCK_PLANES
    m = VirtualMicroscope(seed=0)
    cubes = ["DAPI (405 / 450-50)", "GFP (488 / 525-50)", "mCherry (561 / 610-60)", "Cy5 (640 / 690-50)"]
    frames = [replace(GFP_40X, focus_um=0.5 * i, filter_cube_name=c) for i in range(SUMS_BLOCK_PLANES) for c in cubes]
    m.set_view(frames[:2])
    for s in frames:
        for label in m.exact_dyes(s):
            m._needed_steps(s, label)
    computed = []
    for name in ("_compute_dye_photons", "_compute_imager_key", "_compute_needed_steps", "light_dyes"):
        original = getattr(m, name)
        monkeypatch.setattr(m, name, lambda *a, _f=original, _n=name: computed.append(_n) or _f(*a))
    for s in frames:
        for label in m.exact_dyes(s):
            m._needed_steps(s, label)
    assert len(frames) + 2 <= module.PHOTON_CACHE_SIZE
    assert computed == []
