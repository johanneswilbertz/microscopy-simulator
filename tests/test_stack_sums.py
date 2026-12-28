"""The one-pass stack sums (stack_sums.py, issue #153) as the Z-stack recorder uses them: work in short
slices without changing the result, progress that only grows, no optics rebuilt while the planes are
recorded, and the summed images freed when the stack is finished or cancelled. (Image parity with
single frames: tests/test_stack_parity.py.)"""

from dataclasses import replace

import numpy as np
import pytest

from microscope_sim.channels import SEQUENTIAL, ChannelSetting, acquisition_time_s, channel_acquisitions, \
    illumination_schedule
from microscope_sim import zstack
from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope, ZEBRAFISH
from microscope_sim.slab_imaging import SlabImager
from microscope_sim.zstack import ZStackPlan, ZStackRecorder


@pytest.fixture(scope="module")
def stack():
    """A 63x oil stack of the zebrafish at 10 um (two depth steps blended), its optics built."""
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    base = AcquisitionSettings(ZEBRAFISH, "63x / 1.40 Oil", 10.0, 0.5, 100.0)
    rows = [ChannelSetting("GFP", 0.5, 100.0)]
    acquisitions = channel_acquisitions(base, rows, SEQUENTIAL)
    plan = ZStackPlan(10.0, 11.0 + 1e-9, 0.25)
    planes = [replace(base, focus_um=float(z)) for z in plan.planes_um]
    while not all(map(microscope.engines_ready, planes)):
        microscope.build_optics(planes, time_budget_ms=1000.0, images=False)
    return microscope, acquisitions, illumination_schedule(acquisitions, rows, SEQUENTIAL), \
        acquisition_time_s(rows, SEQUENTIAL), plan, planes


def _stack_images_held(microscope, planes) -> bool:
    return any(microscope._has_stack_image(p, label, microscope._focus_edge_um(p)[0])
               for p in planes for label in microscope.exact_dyes(p))


def test_sums_in_short_slices_equal_one_go(stack):
    microscope, _, _, _, _, planes = stack
    whole = microscope.stack_sums(planes)
    assert whole, "the thick specimen's images are summed in one pass"
    for job in whole:
        assert job.advance()
    sliced = microscope.stack_sums(planes)
    for job in sliced:
        progress = [job.progress]
        while not job.advance(time_budget_ms=0.0):
            progress.append(job.progress)
        assert np.all(np.diff(progress) >= 0.0) and job.progress == pytest.approx(1.0)
    for a, b in zip(whole, sliced):
        assert a.images.keys() == b.images.keys()
        for z in a.images:
            np.testing.assert_array_equal(a.images[z], b.images[z])


def test_progress_grows_and_the_planes_need_no_new_optics(stack, monkeypatch):
    microscope, acquisitions, schedule, cycle_s, plan, planes = stack
    recorder = ZStackRecorder(microscope, plan, acquisitions, schedule, cycle_s, bleach=False)
    done, computing = [recorder.fraction_done()], False
    while not recorder._summed:
        recorder.step(time_budget_ms=0.0)  # the slice that finishes the sums records one plane at most
        done.append(recorder.fraction_done())
        computing = computing or recorder.computing
    assert computing and recorder.seconds_left() is not None

    def no_optics(*args, **kwargs):
        raise AssertionError("optics rebuilt for a plane whose image was summed")
    monkeypatch.setattr(microscope, "_build_steps", no_optics)
    while not recorder.step(time_budget_ms=50.0, max_planes=1):
        done.append(recorder.fraction_done())
    done.append(recorder.fraction_done())
    assert np.all(np.diff(done) >= 0.0) and done[-1] == 1.0
    assert not _stack_images_held(microscope, planes), "a finished stack frees its summed images"


def test_a_cancelled_stack_frees_its_summed_images(stack):
    microscope, acquisitions, schedule, cycle_s, plan, planes = stack
    recorder = ZStackRecorder(microscope, plan, acquisitions, schedule, cycle_s, bleach=False)
    while not recorder._summed:
        recorder.step(time_budget_ms=0.0)  # the slice that finishes the sums records one plane at most
    assert _stack_images_held(microscope, planes) and recorder.planes_done < plan.n_planes
    recorder.cancel()
    assert not _stack_images_held(microscope, planes)


def test_blocks_of_planes_give_the_same_stack(stack, monkeypatch):
    """Summed in blocks of 2 planes (memory), the stack is the same frame for frame: each plane's sum does
    not depend on which planes share its block; at most one block of images is held at a time."""
    microscope, acquisitions, schedule, cycle_s, plan, _ = stack

    def record(block_planes: int):
        monkeypatch.setattr(zstack, "SUMS_BLOCK_PLANES", block_planes)
        microscope._rng = np.random.default_rng(1)
        recorder, held = ZStackRecorder(microscope, plan, acquisitions, schedule, cycle_s, bleach=False), 0
        while not recorder.step(time_budget_ms=0.0):
            held = max([held] + [len(i._stack_images) for i in microscope._imagers._imagers.values()
                                 if isinstance(i, SlabImager)])
        return recorder.result(), held

    whole, held_whole = record(32)
    blocks, held_blocks = record(2)
    assert held_whole > 2 >= held_blocks > 0
    for name in whole.frames_adu:
        np.testing.assert_array_equal(whole.frames_adu[name], blocks.frames_adu[name])


def test_the_computing_time_is_estimated_from_the_live_view(stack):
    """No estimate before the live view computed a focus image of the thick specimen; then one from its
    measured sums and chunk drawing (the time this computer took), growing with the number of planes, plus
    recording each frame as long as the live frames took (without their new focus images)."""
    _, acquisitions, _, _, plan, _ = stack
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    frames = list(acquisitions.values())
    assert microscope.stack_compute_s(frames, plan.planes_um) is None
    while not all(map(microscope.frame_ready, frames)):
        microscope.build_optics(frames, time_budget_ms=1000.0)
    few, many = (microscope.stack_compute_s(frames, plan.planes_um[:n]) for n in (2, plan.n_planes))
    assert 0.0 < few < many
    for frame in frames:
        microscope.acquire(frame)
    with_recording = microscope.stack_compute_s(frames, plan.planes_um)
    record_s = float(np.median(microscope._record_s))
    microscope._record_s.clear()
    assert 0.0 < record_s < 1.0
    assert with_recording == pytest.approx(microscope.stack_compute_s(frames, plan.planes_um)
                                           + plan.n_planes * len(frames) * record_s)


def test_a_thin_specimen_gets_no_computing_time():
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    frame = AcquisitionSettings("Fixed cells (DAPI, EGFP, mCherry)", "40x / 0.75 Dry", 2.0, 0.5, 100.0)
    microscope.acquire(frame)
    assert microscope.stack_compute_s([frame], [1.0, 2.0, 3.0]) is None
