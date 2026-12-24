"""Tests of the virtual microscope pipeline used by the UI."""

import time

import numpy as np
import pytest

from microscope_sim.display import auto_contrast_limits, to_display_rgb
from microscope_sim.microscope import SPECIMEN_FACTORIES, AcquisitionSettings, VirtualMicroscope

CELLS, LIVE_CELLS, BEADS = (
    "Fixed cells (DAPI, EGFP, mCherry)", "Live cells (Hoechst, EGFP, mito-mCherry)", "Multi-color beads (sub-resolution)",
)
assert {CELLS, LIVE_CELLS, BEADS} <= set(SPECIMEN_FACTORIES)


@pytest.fixture(scope="module")
def microscope():
    return VirtualMicroscope(seed=0)


def _settings(**changes):
    base = dict(specimen_name=CELLS, objective_name="40x / 0.75 Dry", focus_um=1.5,
                laser_power_mw=0.1, exposure_ms=100.0, binning=1)
    return AcquisitionSettings(**{**base, **changes})


def test_frame_is_16_bit_and_binning_halves_size(microscope):
    frame = microscope.acquire(_settings())
    assert frame.dtype == np.uint16 and frame.shape == (512, 512)
    assert microscope.acquire(_settings(binning=2)).shape == (256, 256)


def test_more_light_gives_more_signal(microscope):
    offset = microscope.camera.offset_adu
    dim = microscope.acquire(_settings(exposure_ms=10.0)).astype(float) - offset
    bright = microscope.acquire(_settings(exposure_ms=100.0)).astype(float) - offset
    assert bright.mean() == pytest.approx(10 * dim.mean(), rel=0.05)


def test_imager_is_cached_per_objective(microscope):
    assert microscope.imager(_settings(), "EGFP") is microscope.imager(_settings(focus_um=3.0), "EGFP")
    assert microscope.specimen(CELLS) is microscope.specimen(CELLS)


def test_bead_slide_shows_beads(microscope):
    frame = microscope.acquire(_settings(specimen_name=BEADS, focus_um=0.0, laser_power_mw=1.0))
    assert frame.max() > 10 * np.median(frame)


def test_prefetch_finishes_within_its_time_budget(microscope, time_limit_s):
    settings = _settings()
    microscope.acquire(settings)  # as in the app: the first image (specimen, dye scan) comes before any prefetch
    start = time.perf_counter()
    microscope.prefetch(settings, time_budget_ms=100.0)
    assert time.perf_counter() - start < time_limit_s(0.3)  # one plane may overrun the budget


def test_slider_update_is_fast_once_focus_is_cached(microscope, time_limit_s):
    """Power/exposure/display changes: new noise + display only (< 100 ms target)."""
    microscope.acquire(_settings(laser_power_mw=0.5))  # DAPI bleed-through shows from ~0.25 mW: built once
    start = time.perf_counter()
    for power_mw in (0.05, 0.2, 0.5):
        frame = microscope.acquire(_settings(laser_power_mw=power_mw))
        to_display_rgb(frame, *auto_contrast_limits(frame), microscope.camera, hilo=True)
    assert (time.perf_counter() - start) / 3 < time_limit_s(0.1)


def test_stage_is_clamped_and_snapped_to_pixels():
    from microscope_sim.microscope import snap_stage_um
    from microscope_sim.presets import STAGE_LIMIT_UM
    x_um, y_um = snap_stage_um((1e6, 0.26), 0.1)
    assert x_um == pytest.approx(STAGE_LIMIT_UM) and y_um == pytest.approx(0.3)


def test_stage_position_changes_the_view(microscope):
    here = microscope.acquire(_settings(laser_power_mw=1.0)).astype(float)
    there = microscope.acquire(_settings(laser_power_mw=1.0, stage_xy_um=(60.0, 0.0))).astype(float)
    assert np.corrcoef(here.ravel(), there.ravel())[0, 1] < 0.5


def test_pending_preparation_explains_slow_steps():
    from microscope_sim.didactic_help import WAIT_MESSAGES
    fresh = VirtualMicroscope(seed=0)
    settings = _settings(objective_name="10x / 0.30 Dry")
    assert fresh.pending_preparation(settings) == "startup"
    fresh.acquire(settings)
    assert fresh.pending_preparation(_settings(objective_name="10x / 0.30 Dry", focus_um=3.0)) is None
    assert fresh.pending_preparation(_settings(objective_name="10x / 0.30 Dry", stage_xy_um=(50.0, 0.0))) == "stage"
    assert fresh.pending_preparation(_settings(objective_name="40x / 0.75 Dry")) == "objective"
    assert fresh.pending_preparation(_settings(specimen_name=BEADS)) == "specimen"
    assert fresh.pending_preparation(_settings(
        objective_name="10x / 0.30 Dry", filter_cube_name="DAPI (405 / 450-50)", lasers_on_nm=(405.0,),
    )) == "color"
    for reason in ("startup", "specimen", "objective", "color", "stage", "depth"):
        title, explanation = WAIT_MESSAGES[reason]
        assert title.format(objective="x", specimen="y") and explanation


def test_immersion_changes_are_explained_and_cached_separately():
    fresh = VirtualMicroscope(seed=0)
    settings = _settings(objective_name="63x / 1.40 Oil", immersion_name="Immersion oil")
    fresh.acquire(settings)
    no_oil = _settings(objective_name="63x / 1.40 Oil", immersion_name="Air")
    assert fresh.pending_preparation(no_oil) == "immersion"
    assert fresh.immersion_status(no_oil) == "missing"
    assert fresh.effective_numerical_aperture(no_oil) == 1.0
    # 10x never touches the drop: no new optics needed
    assert fresh.lens_medium(_settings(objective_name="10x / 0.30 Dry", immersion_name="Immersion oil")) is None


def test_preview_then_background_build_gives_the_exact_image(time_limit_s):
    """A new objective first shows a quick preview with the same total light;
    after the optics are built in short slices, exact frames are fast."""
    import time
    from dataclasses import replace
    microscope = VirtualMicroscope(seed=0)
    settings = AcquisitionSettings(
        "Fixed cells (DAPI, EGFP, mCherry)", "40x / 0.75 Dry", 1.5, laser_power_mw=0.1, exposure_ms=100.0,
    )
    microscope.acquire(settings)
    oil = replace(settings, objective_name="63x / 1.40 Oil", immersion_name="Immersion oil")
    assert not microscope.optics_ready(oil)
    preview = microscope.mean_photon_image(oil, preview=True)
    assert not microscope.optics_ready(oil)  # the preview computes no exact optics
    slices = 0
    while not microscope.build_optics([oil], time_budget_ms=100.0):
        slices += 1
    assert slices >= 2 and microscope.optics_ready(oil)
    start = time.perf_counter()
    exact = microscope.mean_photon_image(oil)
    assert time.perf_counter() - start < time_limit_s(0.2)  # everything for this view is ready
    assert preview.sum() == pytest.approx(exact.sum(), rel=0.05)


def test_multichannel_optics_are_ready_channel_by_channel_and_finish_in_the_background():
    """Each channel's exact frame is ready before the next one's; the remaining
    OTFs (other focus positions) are finished afterwards, by prefetch."""
    from dataclasses import replace
    from microscope_sim.channels import SEQUENTIAL, ChannelSetting, channel_acquisitions
    microscope = VirtualMicroscope(seed=0)
    base = AcquisitionSettings("Fixed cells (DAPI, EGFP, mCherry)", "63x / 1.40 Oil", 1.5, 0.1, 100.0)
    frames = list(channel_acquisitions(
        base, [ChannelSetting(n, 1.0, 100.0) for n in ("DAPI", "GFP", "mCherry")], SEQUENTIAL,
    ).values())
    microscope.set_view(frames)
    first_ready = None
    while not microscope.build_optics(frames, time_budget_ms=50.0):
        if first_ready is None and microscope.frame_ready(frames[0]):
            first_ready = sum(microscope.frame_ready(f) for f in frames)
    # the first channel (and GFP, whose dye it also shows as bleed-through) could be
    # shown while mCherry was still being computed
    assert first_ready is not None and first_ready < len(frames)
    assert all(microscope.frame_ready(f) for f in frames)
    # focal plane at the top of the focus range: it needs larger |dz| than the focus near the
    # coverslip (OTFs are stored once per |dz|, so a focus at mid depth is already covered)
    # B22: the cells lie in water under an oil lens, so a focus that far down also needs the optics of
    # deeper depth steps; prefetch builds only the next one, the rest is built when the focus gets there
    far = replace(frames[1], focus_um=10.0)
    assert not microscope.optics_ready(far)  # far focus planes are not computed yet
    for _ in range(200):
        if microscope.prefetch(frames[1], time_budget_ms=200.0):
            break
    assert microscope.pending_preparation(far) == "depth"  # every depth-0 OTF is done, only steps remain
    while not microscope.build_optics([far], time_budget_ms=1000.0):
        pass
    assert microscope.optics_ready(far)

def test_transmitted_light_is_modelled_for_cells_and_beads_only():
    """B7: the app greys out transmitted light for specimens without a model (thick tissues, the gel
    block), which would otherwise show an empty, over-exposed lamp field."""
    microscope = VirtualMicroscope(seed=0)
    without = {name for name in SPECIMEN_FACTORIES if not microscope.has_transmitted_light_model(name)}
    assert without == {name for name in SPECIMEN_FACTORIES
                       if name.startswith(("C. elegans", "Zebrafish", "Arabidopsis", "Thick bead block"))}
    assert microscope.has_transmitted_light_model(CELLS) and microscope.has_transmitted_light_model(BEADS)


def test_a_frame_acquired_before_its_optics_are_finished_is_still_exact():
    """Browser test finding (S1 branch): optics are built nearest the live focus first, so a click on
    Acquire right after a focus or lens change (or a Z-stack plane far from the live focus) found
    the OTFs of its own focus unfinished and raised "OTFs ... are not computed yet". `acquire` now
    finishes them first; the frame equals one taken with all optics ready."""
    import math
    from dataclasses import replace

    far = AcquisitionSettings(CELLS, "40x / 0.75 Dry", 7.5, 0.02, 100.0)
    near = replace(far, focus_um=-2.5)
    early = VirtualMicroscope(seed=3)
    assert early.build_optics([far], time_budget_ms=math.inf)  # only the far focus is ready
    assert not early.frame_ready(near)
    frame = early.acquire(near)  # raised RuntimeError before the fix
    assert frame.shape == (512, 512)
    np.testing.assert_allclose(early.mean_photon_image(near), VirtualMicroscope(seed=3).mean_photon_image(near),
                               rtol=1e-5, atol=1e-6)
