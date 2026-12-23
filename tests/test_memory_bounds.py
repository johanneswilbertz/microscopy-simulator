"""Browser memory limits (code review batch 2): previews and recorded Z-stacks stay bounded."""

import numpy as np
import pytest

from microscope_sim import microscope as microscope_module
from microscope_sim.imager_cache import ImagerCache
from microscope_sim.microscope import PREVIEW_MEMORY_MB, AcquisitionSettings, VirtualMicroscope
from microscope_sim.presets import CHANNELS
from microscope_sim.zstack import ZStack, ZStackPlan, record_zstack, stack_memory_mb, stacks_to_keep

ZEBRAFISH = "Zebrafish embryo, 48 hpf (vessel GFP, muscle mCherry)"
CELLS = "Fixed cells (DAPI, EGFP, mCherry)"


def _drag(microscope, positions):
    """Preview frames while dragging the stage across a thick specimen; returns the last settings."""
    gfp = CHANNELS["GFP"]
    for i in range(positions):
        settings = AcquisitionSettings(ZEBRAFISH, "40x / 0.75 Dry", 40.0, 0.1, 100.0, filter_cube_name=gfp.cube_name,
                                       lasers_on_nm=(gfp.laser_nm,), stage_xy_um=(60.0 * i, 0.0))
        microscope.set_view([settings])
        microscope.acquire(settings, preview=True)
    return settings


def test_previews_of_a_thick_specimen_stay_within_their_memory_limit():
    microscope = VirtualMicroscope(seed=0)
    settings = _drag(microscope, 6)
    assert ImagerCache.light_memory_mb(list(microscope._previews.values())) <= PREVIEW_MEMORY_MB
    for label in microscope.visible_dyes(settings):  # the frame on screen keeps its previews
        assert microscope._preview_key(settings, label) in microscope._previews


def test_the_preview_limit_does_not_change_the_image(monkeypatch):
    limited = VirtualMicroscope(seed=0)
    settings = _drag(limited, 4)
    monkeypatch.setattr(microscope_module, "PREVIEW_MEMORY_MB", 1e9)
    unlimited = VirtualMicroscope(seed=0)
    _drag(unlimited, 4)
    np.testing.assert_array_equal(limited.mean_photon_image(settings, preview=True),
                                  unlimited.mean_photon_image(settings, preview=True))


def test_a_recorded_stack_holds_exactly_the_frames_taken_plane_by_plane():
    """Planes are written into preallocated arrays (no extra copy at the end): same frames as before."""
    settings = AcquisitionSettings(CELLS, "40x / 0.75 Dry", 1.0, 0.1, 50.0)
    plan = ZStackPlan(0.5, 1.5, 0.5)
    stack = record_zstack(VirtualMicroscope(seed=0), plan, {"Camera": settings}, [], 0.05, bleach=False)
    reference = VirtualMicroscope(seed=0)
    expected = np.stack([reference.acquire(AcquisitionSettings(CELLS, "40x / 0.75 Dry", float(z), 0.1, 50.0))
                         for z in plan.planes_um])
    assert stack.frames_adu["Camera"].dtype == np.uint16
    np.testing.assert_array_equal(stack.frames_adu["Camera"], expected)


def _stack(n_planes):
    frames = {"Camera": np.zeros((n_planes, 512, 512), dtype=np.uint16)}  # 0.52 MB per plane
    return ZStack(np.arange(n_planes, dtype=float), frames, 0.5, 0.1, 1.0)


def test_results_keep_the_newest_stacks_that_fit_the_memory_limit():
    assert stack_memory_mb(_stack(100)) == pytest.approx(52.4, rel=0.01)
    small = [_stack(10)] * 7
    assert stacks_to_keep(small, max_count=5, budget_mb=300.0) == 5  # the count limit
    big = [_stack(100), _stack(300), _stack(100), _stack(300)]  # 52, 157, 52, 157 MB
    assert stacks_to_keep(big, max_count=5, budget_mb=300.0) == 2  # 157 + 52 fit; + 157 would not
    assert stacks_to_keep([_stack(600)], max_count=5, budget_mb=300.0) == 1  # the newest always stays


def test_three_colors_at_63x_do_not_show_the_large_setup_warning():
    """B15: three colors at 63x hold ~410 MB of engines; the browser then peaks near 1.2 GB of its
    4 GiB, so the memory note (which students would learn to ignore) stays off."""
    from microscope_sim.channels import SEQUENTIAL, ChannelSetting, channel_acquisitions
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    base = AcquisitionSettings(CELLS, "63x / 1.40 Oil", 1.5, 1.0, 100.0)
    frames = list(channel_acquisitions(base, [ChannelSetting(n, 1.0, 100.0) for n in ("DAPI", "GFP", "mCherry")],
                                       SEQUENTIAL).values())
    microscope.set_view(frames)
    while not microscope.build_optics(frames, time_budget_ms=400.0):
        pass
    assert microscope.view_memory_mb(frames) > 400.0  # more than the cache budget ...
    assert not microscope.memory_heavy(frames)  # ... but far from the browser's limit


def test_a_lens_in_the_wrong_medium_is_sampled_for_the_light_it_passes():
    """A water lens in air passes NA 1.0 at most (steeper rays cannot cross the air gap), so its image
    holds no finer detail: the grid is sampled for NA 1.0, not 1.20. Before, this one view held ~830 MB
    (1280 px grid, 0.17 um planes) and long browser sessions ran out of memory. A matched lens keeps
    its design NA."""
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=4000.0)
    in_air = AcquisitionSettings(CELLS, "40x / 1.20 Water", 6.0, 1.0, 100.0, immersion_name="Air")
    in_water = AcquisitionSettings(CELLS, "40x / 1.20 Water", 6.0, 1.0, 100.0, immersion_name="Water")
    air_setup, water_setup = microscope._imager_key(in_air, "EGFP")[0], microscope._imager_key(in_water, "EGFP")[0]
    assert air_setup.sampling_numerical_aperture == pytest.approx(1.0)
    assert water_setup.sampling_numerical_aperture == pytest.approx(1.20)
    assert air_setup.internal_padded_size_px < water_setup.internal_padded_size_px
    assert air_setup.z_step_um > water_setup.z_step_um
    microscope.acquire(in_air)
    assert microscope._imagers.memory_mb < 300.0


def test_in_the_browser_the_real_memory_decides_the_memory_note(monkeypatch):
    """Phase 1 step 2: the note follows the tab's real memory (it never shrinks), not the predicted peak,
    which was ~1 GB too high on a fresh page and blind to a long session. Outside the browser there is no
    heap to read, so the prediction stands in; a missing Pyodide attribute falls back the same way."""
    from microscope_sim.presets import BROWSER_MEMORY_WARNING_MB
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    frames = [AcquisitionSettings(CELLS, "63x / 1.40 Oil", 1.5, 1.0, 100.0)]
    assert microscope_module.browser_heap_mb() is None  # native Python
    assert not microscope.memory_heavy(frames, heap_mb=BROWSER_MEMORY_WARNING_MB - 1.0)
    assert microscope.memory_heavy(frames, heap_mb=BROWSER_MEMORY_WARNING_MB + 1.0)  # a long session, light view
    assert microscope.memory_heavy(frames) == (microscope.predicted_browser_peak_mb(frames) > BROWSER_MEMORY_WARNING_MB)
    monkeypatch.setattr(microscope_module.sys, "platform", "emscripten")  # browser without pyodide_js here
    assert microscope_module.browser_heap_mb() is None
