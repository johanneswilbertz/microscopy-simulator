"""Issue #153: what a Z-stack of a thick specimen records must not depend on how the stack engine orders
its sums. A stack sums its images in one pass (stack_sums.py); the live view sums one focus at a time:

- parity: the noise-free photons of every recorded plane equal a single frame at that plane (the live
  view's path, `mean_photon_image`, without the stack's summed images), within 1e-4 of the image peak.
  The bead block is compared with a finer band cutoff in both engines (BAND_CONTRAST 1e-6): at 1e-3
  the two orders keep a different share of the beads' weak high frequencies (~1 % of the peak).
  Tissue (worm, zebrafish, leaf) uses the looser TISSUE_BAND_CONTRAST 1e-2 (U14, faster deep views), and
  the two orders differ by up to ~0.1 % of the peak there (leaf 40x water 1.2e-3, zebrafish 10x 8e-4):
  TISSUE_TOLERANCE, far below a visible change.
  Noisy frames are never compared:
  numpy's Poisson sampler draws a varying number of random values, so a tiny change reshuffles all
  later noise;
- dose: bleaching and the light dose after a stack equal those of the same light without any images.

Cases: every thick specimen; the 10x dry, 40x water and 63x oil lenses; widefield, spinning disk and
point scan. Planes lie on and between the focus lattice; at 10 um the oil lenses (water samples) already
blend two depth steps, while matched lenses (water, dry 10x) never need depth steps."""

from dataclasses import replace

import numpy as np
import pytest

from microscope_sim.channels import SCAN_SEQUENTIAL, SEQUENTIAL, ChannelSetting, acquisition_time_s, channel_acquisitions, \
    illumination_schedule
from microscope_sim import depth_slab, slab_imaging
from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope, ZEBRAFISH, WORM, ARABIDOPSIS
from microscope_sim.slab_imaging import SlabImager
from microscope_sim.zstack import ZStackPlan, ZStackRecorder, z_step_settle_s

BEAD_BLOCK = "Thick bead block, 100 µm gel (DAPI, EGFP, mCherry)"
TEACHING, DISK, SCAN = "Teaching microscope", "Spinning disk (CSU-W1 type)", "Point-scanning confocal (LSM type)"
TOLERANCE = 1e-4  # of the image peak
TISSUE_TOLERANCE = 2e-3  # of the image peak, tissue at TISSUE_BAND_CONTRAST (module notes)
N_PLANES, STEP_UM = 3, 0.35  # 0.35 um: planes on and between the focus lattice of every lens

BOTTOM_UM = 10.0  # stack bottom, um of focus travel
# (specimen, objective, microscope); the zebrafish with 63x oil on the widefield is the two-colour test
CASES = [
    (ZEBRAFISH, "40x / 1.20 Water", TEACHING),
    (ZEBRAFISH, "10x / 0.30 Dry", TEACHING),
    (WORM, "63x / 1.40 Oil", TEACHING),
    (ARABIDOPSIS, "40x / 1.20 Water", TEACHING),
    (BEAD_BLOCK, "63x / 1.40 Oil", TEACHING),
    (ZEBRAFISH, "63x / 1.40 Oil", DISK),
    (ZEBRAFISH, "40x / 1.20 Water", SCAN),
]


def _stack(specimen: str, objective: str, microscope_name: str, channels=("GFP",), bottom_um: float = BOTTOM_UM):
    """(acquisitions, schedule, cycle s, plan) of a small sequential stack."""
    base = AcquisitionSettings(specimen, objective, bottom_um, 0.5, 100.0, microscope_name=microscope_name)
    rows = [ChannelSetting(name, 0.5, 100.0) for name in channels]
    mode = SCAN_SEQUENTIAL if base.point_scan else SEQUENTIAL
    acquisitions = channel_acquisitions(base, rows, mode)
    plan = ZStackPlan(bottom_um, bottom_um + STEP_UM * (N_PLANES - 1) + 1e-9, STEP_UM)
    return acquisitions, illumination_schedule(acquisitions, rows, mode), acquisition_time_s(rows, mode), plan


def _single_frame(microscope: VirtualMicroscope, settings: AcquisitionSettings) -> np.ndarray:
    """A single frame's photons as the live view computes them: the stack's summed images set aside."""
    held = [(imager, imager._stack_images) for imager in microscope._imagers._imagers.values()
            if isinstance(imager, SlabImager)]
    for imager, _ in held:
        imager._stack_images = {}
    try:
        return microscope.mean_photon_image(settings)
    finally:
        for imager, images in held:
            imager._stack_images = images


def _record_with_references(microscope: VirtualMicroscope, stack, bleach: bool) -> list:
    """Record the stack; for every frame, (photons the detector received, a single frame's photons at
    that plane and moment)."""
    acquisitions, schedule, cycle_s, plan = stack
    pairs, record = [], microscope._record

    def capture(settings, mean_photons, camera):
        pairs.append((np.array(mean_photons), _single_frame(microscope, settings)))
        return record(settings, mean_photons, camera)

    microscope._record = capture
    recorder = ZStackRecorder(microscope, plan, acquisitions, schedule, cycle_s, bleach=bleach)
    while not recorder.finished:
        recorder.step(max_planes=1)
    microscope._record = record
    return pairs


@pytest.mark.parametrize("specimen, objective, microscope_name", CASES)
def test_stack_planes_equal_single_frames(specimen, objective, microscope_name, monkeypatch):
    if specimen == BEAD_BLOCK:
        for module in (slab_imaging, depth_slab):
            monkeypatch.setattr(module, "BAND_CONTRAST", 1e-6)
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    stack = _stack(specimen, objective, microscope_name)
    settings = next(iter(stack[0].values()))
    assert any(isinstance(microscope.imager(settings, label), SlabImager)
               for label in microscope.exact_dyes(settings)), "not the thick-specimen engine"
    pairs = _record_with_references(microscope, stack, bleach=True)
    assert len(pairs) == N_PLANES
    tolerance = TOLERANCE if specimen == BEAD_BLOCK else TISSUE_TOLERANCE
    for recorded, single in pairs:
        assert single.max() > 0
        assert np.abs(recorded - single).max() <= tolerance * single.max()


def test_two_colour_stack_planes_equal_single_frames():
    """The reported case of #153 in two colours (shallower): each channel's planes match its frames."""
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    pairs = _record_with_references(microscope, _stack(ZEBRAFISH, "63x / 1.40 Oil", TEACHING, ("GFP", "mCherry")),
                                    bleach=True)
    assert len(pairs) == 2 * N_PLANES
    for recorded, single in pairs:
        assert np.abs(recorded - single).max() <= TISSUE_TOLERANCE * single.max()


@pytest.mark.parametrize("bleach", [True, False])
def test_bleaching_and_dose_after_a_stack_equal_the_light_alone(bleach):
    """The stack's light, replayed without images on a second microscope, leaves the same bleaching
    maps, surviving fractions and light-damage dose."""
    stack = _stack(ZEBRAFISH, "10x / 0.30 Dry", TEACHING, ("GFP", "mCherry"))
    acquisitions, schedule, cycle_s, plan = stack
    recorded, replayed = VirtualMicroscope(seed=0), VirtualMicroscope(seed=0)
    _record_with_references(recorded, stack, bleach=bleach)
    for i in range(plan.n_planes):
        if i:
            replayed.let_time_pass(z_step_settle_s(acquisitions))
        replayed.illuminate(schedule, cycle_s, bleach=bleach)
    for settings in acquisitions.values():
        assert recorded.fluorescence_remaining(settings) == pytest.approx(replayed.fluorescence_remaining(settings))
        for label in recorded.visible_dyes(settings):
            np.testing.assert_allclose(recorded._bleach_map(settings.specimen_name, label).depth,
                                       replayed._bleach_map(settings.specimen_name, label).depth, rtol=1e-6)
    tracker = recorded.phototoxicity(ZEBRAFISH)
    if tracker is not None:
        np.testing.assert_allclose(tracker.cell_doses_j_per_cm2(),
                                   replayed.phototoxicity(ZEBRAFISH).cell_doses_j_per_cm2(), rtol=1e-6)
    if bleach:
        assert min(recorded.fluorescence_remaining(next(iter(acquisitions.values()))).values()) < 1.0


def test_a_stack_of_a_bleaching_sample_dims_plane_by_plane():
    """With bleaching on, each plane is recorded with the bleaching up to that plane (bleaching dims the
    dye image after the blur), so a strong light makes later planes dimmer than an unbleached frame."""
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    acquisitions, schedule, cycle_s, plan = _stack(ZEBRAFISH, "10x / 0.30 Dry", TEACHING)
    bright = {name: replace(s, laser_power_mw=50.0, exposure_ms=1000.0) for name, s in acquisitions.items()}
    schedule = [(bright[name], duty) for name, (_, duty) in zip(acquisitions, schedule)]
    pairs = _record_with_references(microscope, (bright, schedule, 1.0, plan), bleach=True)
    unbleached = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    last = replace(next(iter(bright.values())), focus_um=float(plan.planes_um[-1]))
    assert pairs[-1][0].sum() < 0.999 * unbleached.mean_photon_image(last).sum()
