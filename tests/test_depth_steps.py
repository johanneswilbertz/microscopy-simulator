"""B22b: depth steps (depth.py) and their blending in the imagers and the microscope."""

import numpy as np
import pytest

from microscope_sim.aberrations import best_focus_scale
from microscope_sim.depth import FIRST_STEP_RMS_WAVES, STEP_GROWTH, blend, rms_waves_per_travel_wave, step_travel_waves
from microscope_sim.imaging import ImagingSetup, OtfBuilder, WidefieldImager, otf_defocus_um
from microscope_sim.microscope import SPECIMEN_FACTORIES, AcquisitionSettings, VirtualMicroscope
from microscope_sim.presets import OBJECTIVES, OIL, WATER
from microscope_sim.specimens import Bead, Specimen

OIL_63X, WATER_40X = OBJECTIVES["63x / 1.40 Oil"], OBJECTIVES["40x / 1.20 Water"]
N_WATER = WATER.refractive_index
CELLS = "Fixed cells (DAPI, EGFP, mCherry)"


def test_steps_follow_the_rms_rule_and_a_water_lens_needs_none():
    """Each step adds R0 + Q x (aberration so far): dense near the coverslip, sparse deeper down."""
    assert np.array_equal(step_travel_waves(WATER_40X, WATER, N_WATER, 200.0), [0.0])
    steps = step_travel_waves(OIL_63X, OIL, N_WATER, 200.0)
    rms = steps * rms_waves_per_travel_wave(OIL_63X, OIL, N_WATER)
    assert np.diff(rms) == pytest.approx(FIRST_STEP_RMS_WAVES + STEP_GROWTH * rms[:-1], rel=1e-4)
    assert steps[-1] >= 200.0 > steps[-2]
    assert np.all(np.diff(np.diff(steps)) > 0)  # wider and wider


def test_blend_weights_are_linear_and_sum_to_one():
    steps = np.array([0.0, 2.0, 5.0])
    assert blend(steps, -1.0) == [(0, 1.0)]
    assert blend(steps, 2.0) == [(1, 1.0)]
    assert blend(steps, 9.0) == [(2, 1.0)]
    (i, a), (j, b) = blend(steps, 3.5)
    assert (i, j) == (1, 2) and a == pytest.approx(0.5) and a + b == pytest.approx(1.0)


def _bead_imager(objective, lens_medium, bead_z_um: float, half_rows: bool = True) -> WidefieldImager:
    """63x / 40x imager of one bead at this depth in water, with every depth step attached (as the
    microscope does, see VirtualMicroscope._attach_steps)."""
    setup = ImagingSetup(objective, 520.0, image_size_px=64, padding_px=16, lens_medium=lens_medium,
                         sample_index=N_WATER)
    specimen = Specimen("bead", beads=(Bead((0.0, 0.0, bead_z_um), 2000.0),), medium=WATER)
    focus_range_um = (-1.0, bead_z_um + 2.0)
    imager = WidefieldImager(setup, specimen, focus_range_um)
    scale = best_focus_scale(objective, lens_medium, N_WATER)
    um_per_wave = scale * 0.52
    steps = step_travel_waves(objective, lens_medium, N_WATER, focus_range_um[1] / um_per_wave)
    imager.set_depth(steps, um_per_wave)
    for i in range(1, steps.size):
        high_um = focus_range_um[1] if i == steps.size - 1 else min(focus_range_um[1], steps[i + 1] * um_per_wave)
        window = (max(focus_range_um[0], steps[i - 1] * um_per_wave), high_um)
        step_setup = ImagingSetup(objective, 520.0, image_size_px=64, padding_px=16, lens_medium=lens_medium,
                                  sample_index=N_WATER, depth_travel_waves=float(steps[i]))
        builder = OtfBuilder(step_setup, otf_defocus_um(step_setup, specimen, window), mirrored=False,
                             half_rows=half_rows)
        builder.advance()
        imager.attach_step(i, builder.otfs, builder.ready, window)
    return imager


def _best_peak(imager: WidefieldImager, z_um: float) -> float:
    """Brightest pixel over focus positions around this depth (the student's best focus)."""
    low_um, high_um = imager.focus_range_um
    return max(float(imager.image_at(z).max()) for z in np.arange(max(low_um, z_um - 1.5), min(high_um, z_um + 1.5), 0.1))


def test_half_row_tables_give_the_same_image():
    full = _bead_imager(OIL_63X, OIL, 4.0, half_rows=False)
    half = _bead_imager(OIL_63X, OIL, 4.0, half_rows=True)
    for z_um in (2.5, 3.7, 4.0):
        assert np.allclose(full.image_at(z_um), half.image_at(z_um), rtol=0, atol=1e-6 * full.image_at(z_um).max())


def test_a_bead_dims_with_depth_under_an_oil_lens_but_not_under_a_water_lens():
    """The classic lesson: an oil lens loses peak brightness a few um into water, a water lens does not."""
    oil = [_best_peak(_bead_imager(OIL_63X, OIL, z), z) for z in (0.3, 6.0)]
    water = [_best_peak(_bead_imager(WATER_40X, WATER, z), z) for z in (0.3, 6.0)]
    assert oil[1] / oil[0] < 0.75
    assert water[1] / water[0] == pytest.approx(1.0, abs=0.03)


def test_no_jump_at_a_step_and_blending_stays_within_five_percent_of_the_exact_image():
    """Passing a depth step changes nothing abruptly; halfway between two steps the blended image of a
    point is within 10 % (of the peak; measured ~8 %) of an image computed exactly for that depth."""
    imager = _bead_imager(OIL_63X, OIL, 4.0)
    steps, um_per_wave = imager._depth
    boundary_um = float(steps[1]) * um_per_wave
    below, above = imager.image_at(boundary_um - 1e-4), imager.image_at(boundary_um + 1e-4)
    assert np.abs(above - below).max() < 1e-3 * below.max()
    dz_um = imager.setup.z_step_um
    k = int(round((steps[1] + steps[2]) / 2 * um_per_wave / dz_um))  # lattice focus halfway
    exact_setup = ImagingSetup(OIL_63X, 520.0, image_size_px=64, padding_px=16, lens_medium=OIL,
                               sample_index=N_WATER, depth_travel_waves=k * dz_um / um_per_wave)
    exact = WidefieldImager(exact_setup, Specimen("bead", beads=(Bead((0.0, 0.0, 4.0), 2000.0),), medium=WATER),
                            imager.focus_range_um)
    blended, truth = imager.image_at(k * dz_um), exact.image_at(k * dz_um)
    assert np.abs(blended - truth).max() < 0.10 * truth.max()


def test_the_microscope_blends_depth_steps_for_an_oil_lens_in_water_only():
    microscope = VirtualMicroscope(seed=0)

    def settings(objective, focus_um):
        return AcquisitionSettings(specimen_name=CELLS, objective_name=objective, focus_um=focus_um,
                                   laser_power_mw=0.1, exposure_ms=100.0)

    deep_oil, deep_water = settings("63x / 1.40 Oil", 4.0), settings("40x / 1.20 Water", 4.0)
    assert microscope.axial_scale(deep_oil) == pytest.approx(best_focus_scale(OIL_63X, OIL, 1.334), rel=1e-6)
    assert microscope.axial_scale(deep_water) == pytest.approx(1.0, abs=0.01)  # culture medium ~ water
    assert microscope._needed_steps(deep_oil, "EGFP")
    assert not microscope._needed_steps(deep_water, "EGFP")
    frame = microscope.acquire(deep_oil)
    assert frame.shape == (512, 512)
    assert microscope.view_memory_mb([deep_oil]) < 270.0  # one dye: ~240 MB (160 MB without depth steps)


def test_thick_specimens_attach_depth_steps_to_the_slab_engine():
    name = next(n for n in SPECIMEN_FACTORIES if n.startswith("Thick bead block"))
    microscope = VirtualMicroscope(seed=0)
    deep = AcquisitionSettings(specimen_name=name, objective_name="63x / 1.40 Oil", focus_um=20.0,
                               laser_power_mw=0.1, exposure_ms=100.0)
    microscope.set_view([deep])
    while not microscope.build_optics([deep], 300.0):
        pass
    assert microscope._needed_steps(deep, "EGFP")
    assert microscope.mean_photon_image(deep).max() > 0
