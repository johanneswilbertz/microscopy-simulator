"""Photobleaching: decay law, light-dose scaling, illuminated area, multi-channel light schedules."""

import math
from dataclasses import replace

import numpy as np
import pytest

from microscope_sim.bleaching import BleachMap, bleach_quantum_yield
from microscope_sim.illumination import beam_radius_um, field_mean
from microscope_sim.channels import (
    SEQUENTIAL, SIMULTANEOUS, ChannelSetting, channel_acquisitions, illumination_schedule,
)
from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope
from microscope_sim.presets import DAPI, EGFP, MCHERRY

CELLS = "Fixed cells (DAPI, EGFP, mCherry)"
GFP_40X = AcquisitionSettings(CELLS, "40x / 0.75 Dry", 1.5, 1.0, 100.0)


def test_bleaching_yield_reproduces_the_published_photostability():
    """Shaner et al. 2005: at 1,000 emitted photons/s per molecule, EGFP drops to
    half in 174 s and mCherry in 96 s."""
    for dye, t_half_s in ((EGFP, 174.0), (MCHERRY, 96.0)):
        excitation_per_s = 1000.0 / dye.quantum_yield
        assert math.exp(-bleach_quantum_yield(dye) * excitation_per_s * t_half_s) == pytest.approx(0.5)
    assert bleach_quantum_yield(DAPI) > bleach_quantum_yield(EGFP)  # DAPI fades faster


def _center_survival(microscope, settings, label):
    """Surviving fraction at the center of the field (= the beam's peak)."""
    survival = microscope.survival(settings, label)
    n = survival.shape[0]
    return float(survival[n // 2 - 1:n // 2 + 1, n // 2 - 1:n // 2 + 1].mean())


def test_survival_decays_exponentially_with_light_dose():
    """S = exp(-rate * t) at the beam center: doubling the power is the same as doubling the time."""
    microscope = VirtualMicroscope(seed=0)
    rate = microscope.bleach_rates_per_s(GFP_40X)["EGFP"]
    width_um = microscope._field(GFP_40X)[2]
    peak = 1.0 / field_mean(width_um, beam_radius_um(width_um))
    microscope.illuminate([(GFP_40X, 1.0)], 10.0)
    after_10_s = _center_survival(microscope, GFP_40X, "EGFP")
    assert after_10_s == pytest.approx(math.exp(-10.0 * rate * peak), rel=2e-3)
    microscope.illuminate([(GFP_40X, 1.0)], 10.0)
    assert _center_survival(microscope, GFP_40X, "EGFP") == pytest.approx(after_10_s**2, rel=2e-3)
    twice_the_power = replace(GFP_40X, laser_power_mw=2.0)
    assert microscope.bleach_rates_per_s(twice_the_power)["EGFP"] == pytest.approx(2 * rate)


def test_higher_magnification_bleaches_faster_at_the_same_laser_power():
    """The same power on a smaller field: irradiance and bleaching rate scale with M^2."""
    microscope = VirtualMicroscope(seed=0)
    rate_40x = microscope.bleach_rates_per_s(GFP_40X)["EGFP"]
    rate_100x = microscope.bleach_rates_per_s(replace(GFP_40X, objective_name="100x / 1.45 Oil"))["EGFP"]
    assert rate_100x / rate_40x == pytest.approx((100 / 40) ** 2)


def test_only_light_reaching_the_sample_bleaches():
    """A laser blocked by the cube's excitation filter bleaches nothing; a laser that
    passes also bleaches other dyes that absorb it (405 nm excites some EGFP)."""
    microscope = VirtualMicroscope(seed=0)
    blocked = replace(GFP_40X, lasers_on_nm=(405.0,))  # GFP cube: 405 nm cannot pass
    assert all(rate == 0.0 for rate in microscope.bleach_rates_per_s(blocked).values())
    dapi_cube = replace(GFP_40X, filter_cube_name="DAPI (405 / 450-50)", lasers_on_nm=(405.0,))
    rates = microscope.bleach_rates_per_s(dapi_cube)
    assert rates["DAPI"] > rates["EGFP"] > 0.0


def test_bleached_spot_is_round_soft_and_reaches_beyond_the_field():
    """The Gaussian beam bleaches a disk: strongest in the middle, equal at equal
    distance in every direction, and also around the field the camera sees."""
    microscope = VirtualMicroscope(seed=0)
    microscope.illuminate([(replace(GFP_40X, objective_name="100x / 1.45 Oil"), 1.0)], 300.0)
    survival = microscope.survival(GFP_40X, "EGFP")  # seen at 40x: the spot is 2.5x smaller than the view
    n, pixel_um = survival.shape[0], microscope._field(GFP_40X)[1]
    r_px = int(round(20.0 / pixel_um))  # 20 um from the beam center
    c = n // 2
    on_axis, diagonal = survival[c, c + r_px], survival[c + int(r_px / 2**0.5), c + int(r_px / 2**0.5)]
    assert survival[c, c] < on_axis < survival[c, c + 2 * r_px] < 1.0
    assert diagonal == pytest.approx(on_axis, abs=0.02)  # round, not square
    field_100x_um = microscope._field(replace(GFP_40X, objective_name="100x / 1.45 Oil"))[2]
    assert survival[c, c + int(0.75 * field_100x_um / pixel_um)] < 0.95  # bleached outside the 100x view


def test_far_away_sample_stays_fresh():
    """Several beam radii from where the light was, the sample is untouched."""
    microscope = VirtualMicroscope(seed=0)
    at_100x = replace(GFP_40X, objective_name="100x / 1.45 Oil")
    microscope.illuminate([(at_100x, 1.0)], 1000.0)
    assert microscope.fluorescence_remaining(at_100x)["EGFP"] < 0.05
    width_um = microscope._field(at_100x)[2]
    away = replace(at_100x, stage_xy_um=(3.0 * beam_radius_um(width_um) + width_um, 0.0))  # 173 um
    assert microscope.fluorescence_remaining(away)["EGFP"] == pytest.approx(1.0)


def test_bleaching_dims_every_focal_plane_equally():
    """Widefield light passes through the whole sample: each point is dimmed by
    the same factor at every focus position. (One dye: mCherry alone in its channel. In the GFP
    channel DAPI bleed-through bleaches at another rate, and the mix changes with focus.)"""
    microscope = VirtualMicroscope(seed=0)
    red = replace(GFP_40X, filter_cube_name="mCherry (561 / 610-60)", lasers_on_nm=(561.0,))
    near, far = red, replace(red, focus_um=4.0)
    assert microscope.visible_dyes(red) == ["mCherry"]
    before = [microscope.mean_photon_image(s) for s in (near, far)]
    microscope.illuminate([(red, 1.0)], 30.0)
    ratios = [microscope.mean_photon_image(s) / b for s, b in zip((near, far), before)]
    bright = (before[0] > before[0].mean()) & (before[1] > before[1].mean())
    assert np.allclose(ratios[0][bright], ratios[1][bright], rtol=1e-3)
    assert ratios[0][bright].max() < 1.0


def test_bleach_map_records_the_whole_light_dose():
    """Summed over the map, a beam adds peak * pi w^2 / 2 (the integral of a 2D Gaussian)."""
    bleach_map = BleachMap(100.0, step_um=2.0)
    bleach_map.add_beam((0.7, -1.3), 20.0, 1.0)
    total = bleach_map.depth.sum() * bleach_map.step_um**2
    assert total == pytest.approx(math.pi * 20.0**2 / 2, rel=1e-3)


def test_simultaneous_live_imaging_bleaches_more_than_sequential():
    """Sequential: each laser only during its own exposure. Simultaneous: all lasers all the time."""
    channels = [ChannelSetting(n, 1.0, 100.0) for n in ("DAPI", "GFP", "mCherry")]
    doses = {}
    for mode in (SEQUENTIAL, SIMULTANEOUS):
        microscope = VirtualMicroscope(seed=0)
        acquisitions = channel_acquisitions(GFP_40X, channels, mode)
        schedule = illumination_schedule(acquisitions, channels, mode)
        microscope.illuminate(schedule, 20.0)
        doses[mode] = microscope.fluorescence_remaining(acquisitions["mCherry"])["mCherry"]
    sequential_duty = 0.1 / (0.3 + 2 * 0.5)  # mCherry's 100 ms per cycle of 3 exposures + 2 turret moves
    assert illumination_schedule(channel_acquisitions(GFP_40X, channels, SEQUENTIAL), channels, SEQUENTIAL)[2][1] \
        == pytest.approx(sequential_duty)
    assert doses[SIMULTANEOUS] < doses[SEQUENTIAL] < 1.0


def test_closed_shutter_gives_a_dark_frame():
    microscope = VirtualMicroscope(seed=0)
    dark = microscope.dark_frame(GFP_40X).astype(float)
    assert abs(dark.mean() - microscope.camera.offset_adu) < 3 * microscope.camera.read_noise_e


def test_no_bleaching_means_no_change_and_no_work():
    microscope = VirtualMicroscope(seed=0)
    assert microscope.survival(GFP_40X, "EGFP") is None
    assert microscope.fluorescence_remaining(GFP_40X) == {label: 1.0 for label in microscope.visible_dyes(GFP_40X)}
