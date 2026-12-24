"""The thick bead block in the virtual microscope: engine choice, background preparation in
short steps, previews while a new stage position or depth is drawn, and memory."""

import time
from dataclasses import replace

import numpy as np
import pytest

from microscope_sim.imager_cache import slab_plan
from microscope_sim.microscope import SPECIMEN_FACTORIES, AcquisitionSettings, VirtualMicroscope
from microscope_sim.presets import BROWSER_MEMORY_LIMIT_MB, BROWSER_MEMORY_WARNING_MB, FOCUS_RANGE_UM, QUAD_CUBE_NAME
from microscope_sim.slab_imaging import SlabImager

BLOCK = "Thick bead block, 100 µm gel (DAPI, EGFP, mCherry)"
CELLS = "Fixed cells (DAPI, EGFP, mCherry)"
assert {BLOCK, CELLS} <= set(SPECIMEN_FACTORIES)


def _settings(**changes):
    base = dict(specimen_name=BLOCK, objective_name="63x / 1.40 Oil", focus_um=50.0,
                laser_power_mw=1.0, exposure_ms=100.0)
    return AcquisitionSettings(**{**base, **changes})


def _prepare(microscope, settings, max_slices=200):
    """Run the app's background preparation in 400 ms slices; returns the slice times (s).

    Times are the CPU time of this thread (the engine runs on one thread), so other programs
    busy at the same time (e.g. tests running in parallel) do not make the test fail."""
    times = []
    while len(times) < max_slices:
        start = time.thread_time()
        done = microscope.build_optics([settings], time_budget_ms=400.0)
        times.append(time.thread_time() - start)
        if done:
            return times
    raise AssertionError("preparation did not finish")


@pytest.fixture(scope="module")
def prepared():
    """A microscope that has prepared the block at 63x (EGFP through the GFP cube)."""
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    settings = _settings()
    microscope.acquire(settings, preview=True)
    return microscope, settings, _prepare(microscope, settings)


def test_block_is_focused_through_its_depth_with_the_slab_engine(prepared):
    microscope, settings, _ = prepared
    low_um, high_um = microscope.focus_range_um(BLOCK)
    assert low_um == FOCUS_RANGE_UM[0] and 100.0 < high_um < 105.0
    assert microscope.focus_range_um(CELLS) == FOCUS_RANGE_UM  # thin specimens unchanged
    assert isinstance(microscope.imager(settings, "EGFP"), SlabImager)


def test_preparation_runs_in_short_steps_and_the_preview_is_close(prepared, time_limit_s):
    """No background step blocks the app for long; the preview has the exact image's light."""
    microscope, settings, slice_s = prepared
    assert max(slice_s) < time_limit_s(1.0)  # one step (choosing the engine, ~0.5 s) may exceed the 0.4 s slice
    assert microscope.frame_ready(settings)
    exact = microscope.mean_photon_image(settings)
    preview = microscope.mean_photon_image(settings, preview=True)
    assert preview.mean() == pytest.approx(exact.mean(), rel=0.03)


def test_total_light_does_not_depend_on_focus(prepared):
    """Widefield collects every bead's light at any focus: only how sharp it is changes."""
    microscope, settings, _ = prepared
    means = [microscope.mean_photon_image(replace(settings, focus_um=z_um)).mean() for z_um in (5.0, 50.0, 95.0)]
    assert max(means) / min(means) < 1.02


def test_new_stage_position_and_depth_show_a_preview_first(prepared):
    microscope, settings, _ = prepared
    moved = replace(settings, stage_xy_um=(60.0, 0.0))
    assert microscope.pending_preparation(moved) == "stage" and microscope.needs_preview(moved)
    _prepare(microscope, moved)
    assert microscope.frame_ready(moved) and not microscope.needs_preview(moved)
    deeper = replace(moved, focus_um=80.0)
    assert microscope.pending_preparation(deeper) == "depth" and microscope.needs_preview(deeper)
    # cached nearby: a focus in the same interpolation cell of the focus lattice (~0.14 um planes)
    edge_um = microscope._focus_edge_um(moved)[0]
    dz_um = microscope.imager(moved, "EGFP").setup.z_step_um
    shift_um = (0.4 if (edge_um / dz_um) % 1.0 < 0.5 else -0.4) * dz_um / microscope.axial_scale(moved)
    assert microscope.pending_preparation(replace(moved, focus_um=50.0 + shift_um)) is None


def test_frames_far_apart_keep_only_the_depth_steps_they_need(prepared):
    """Frames taken one after another (a Z-stack) release the depth steps they have passed: otherwise
    every step's tables piled up (a deep 63x stack filled the memory and evicted the imagers on every
    plane, B22)."""
    microscope, settings, _ = prepared
    for focus_um in (10.0, 90.0):
        frame = replace(settings, focus_um=focus_um)
        microscope.acquire(frame)
        held = {key for key in microscope._imagers._builders if key[0].depth_travel_waves}
        assert held <= microscope._wanted_optics([frame])  # only the steps this focus needs, and the next


def test_low_na_red_keeps_the_exact_engine():
    """At 10x the axial step is ~5 um: 100 um of red light is only ~25 planes, cheap enough exactly."""
    microscope = VirtualMicroscope(seed=0)
    settings = _settings(objective_name="10x / 0.30 Dry", filter_cube_name="mCherry (561 / 610-60)",
                         lasers_on_nm=(561.0,))
    setup, _ = microscope._imager_key(settings, "mCherry")
    assert slab_plan(setup, microscope.dye_specimen(BLOCK, "mCherry")) is None
    assert microscope.acquire(settings).mean() > microscope.camera.offset_adu


def test_three_colors_fit_the_browser_budget():
    """All three dyes at 63x (quad cube, three lasers): their imagers stay within the 400 MB cache budget plus
    what the deep near windows of all three dyes hold (B22d; measured 540 MB),
    and the browser's predicted peak stays below the warning level."""
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    settings = _settings(filter_cube_name=QUAD_CUBE_NAME, lasers_on_nm=(405.0, 488.0, 561.0))
    assert len(microscope.visible_dyes(settings)) == 3
    _prepare(microscope, settings)
    frame = microscope.acquire(settings)
    assert np.isfinite(frame).all()
    assert microscope._imagers.memory_mb < 650.0
    assert not microscope.memory_heavy([settings])


def test_only_a_view_close_to_the_browser_memory_limit_is_flagged(monkeypatch):
    """B15: three colors at 10x hold ~380 MB of engines (planes 2.5-3.3 um apart; ~520 MB before B22's
    half-row OTFs), about the 400 MB cache budget, and the browser peaks near 1.3 GB of its 4 GiB: no warning. The warning
    comes only when the predicted peak passes BROWSER_MEMORY_WARNING_MB (~1.3 GB of reserve)."""
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    single = _settings(objective_name="10x / 0.30 Dry")
    multi = replace(single, filter_cube_name=QUAD_CUBE_NAME, lasers_on_nm=(405.0, 488.0, 561.0))
    _prepare(microscope, multi)
    microscope.acquire(multi)
    assert microscope.view_memory_mb([multi]) > 300.0 and not microscope.memory_heavy([multi])
    assert microscope.predicted_browser_peak_mb([multi]) < BROWSER_MEMORY_WARNING_MB < BROWSER_MEMORY_LIMIT_MB - 1000
    # A view whose engines would bring the predicted peak past the warning level is flagged.
    room_mb = BROWSER_MEMORY_WARNING_MB - microscope.predicted_browser_peak_mb([multi])
    view_mb = microscope.view_memory_mb([multi])
    monkeypatch.setattr(microscope, "view_memory_mb", lambda frames: view_mb + room_mb + 1.0)
    assert microscope.memory_heavy([multi])
