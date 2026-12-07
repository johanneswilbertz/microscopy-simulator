"""Multi-channel acquisition: per-line laser power, sequential vs. simultaneous excitation, overlay."""

import numpy as np
import pytest

from microscope_sim.channels import (
    SEQUENTIAL, SIMULTANEOUS, ChannelSetting, acquisition_time_s, channel_acquisitions, illumination_time_s,
)
from microscope_sim.display import false_color_overlay
from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope
from microscope_sim.photon_budget import line_powers_mw
from microscope_sim.presets import (
    CHANNELS, CUBE_TURRET_SWITCH_S, FILTER_WHEEL_SWITCH_S, LIGHT_PATHS, emission_wheel_path,
)

CELLS = "Cultured cells (DAPI, EGFP, mCherry)"
BASE = AcquisitionSettings(CELLS, "40x / 0.75 Dry", 1.5, 0.1, 100.0)
ALL = [ChannelSetting(name, 0.1, 100.0) for name in CHANNELS]


@pytest.fixture(scope="module")
def microscope():
    return VirtualMicroscope(seed=0)


def test_each_laser_line_has_its_own_power(microscope):
    """Photons scale with the power of the line the cube passes, not with the others."""
    def egfp(powers_mw):
        settings = AcquisitionSettings(CELLS, "40x / 0.75 Dry", 1.5, powers_mw, 100.0, lasers_on_nm=(405.0, 488.0))
        return microscope.dye_photons(settings)["EGFP"]
    assert egfp((5.0, 1.0)) == pytest.approx(egfp((0.1, 1.0)))  # 405 nm is blocked by the GFP cube
    assert egfp((0.1, 2.0)) == pytest.approx(2 * egfp((0.1, 1.0)))
    with pytest.raises(ValueError):
        line_powers_mw((405.0, 488.0), (1.0,))


def test_irradiance_is_reported_per_line(microscope):
    settings = AcquisitionSettings(CELLS, "40x / 0.75 Dry", 1.5, (0.1, 1.0), 100.0, lasers_on_nm=(405.0, 488.0))
    irradiance = microscope.irradiance_w_per_cm2(settings)
    assert irradiance[488.0] == pytest.approx(10 * irradiance[405.0])


def test_sequential_uses_each_channels_own_cube_and_laser():
    acquisitions = channel_acquisitions(BASE, [ChannelSetting("GFP", 0.5, 20.0)], SEQUENTIAL)
    gfp = acquisitions["GFP"]
    assert gfp.filter_cube_name == CHANNELS["GFP"].cube_name
    assert gfp.lasers_on_nm == (488.0,) and gfp.laser_power_mw == 0.5 and gfp.exposure_ms == 20.0
    assert (gfp.objective_name, gfp.focus_um, gfp.stage_xy_um) == (BASE.objective_name, BASE.focus_um, BASE.stage_xy_um)


def test_simultaneous_keeps_all_lasers_on_and_switches_emission_filters():
    acquisitions = channel_acquisitions(BASE, ALL[:3], SIMULTANEOUS)
    for name, settings in acquisitions.items():
        assert settings.lasers_on_nm == (405.0, 488.0, 561.0)
        assert settings.filter_cube_name == emission_wheel_path(CHANNELS[name]).name
        assert settings.filter_cube_name in LIGHT_PATHS


def test_simultaneous_excitation_adds_cross_excitation_bleed_through(microscope):
    """DAPI, lit by the 405 nm laser during the GFP frame, leaks into the GFP channel;
    in sequential mode the GFP frame uses only 488 nm, which barely excites DAPI."""
    sequential = microscope.dye_photons(channel_acquisitions(BASE, ALL, SEQUENTIAL)["GFP"])
    simultaneous = microscope.dye_photons(channel_acquisitions(BASE, ALL, SIMULTANEOUS)["GFP"])
    assert simultaneous["DAPI"] > 100 * sequential["DAPI"]
    assert simultaneous["DAPI"] > 0.01 * simultaneous["EGFP"]  # a visible fraction
    assert simultaneous["EGFP"] == pytest.approx(sequential["EGFP"], rel=0.6)  # same dye, narrower filter


def test_cy5_channel_shows_only_weak_mcherry_bleed_through(microscope):
    """No far-red dye in the sample: the Cy5 frame only gets mCherry, weakly
    excited at 640 nm, through its red emission tail (a real, known leak)."""
    acquisitions = channel_acquisitions(BASE, ALL, SEQUENTIAL)
    cy5 = microscope.dye_photons(acquisitions["Cy5"])
    own = microscope.dye_photons(acquisitions["mCherry"])["mCherry"]
    assert set(microscope.visible_dyes(acquisitions["Cy5"])) <= {"mCherry"}
    assert 0 < cy5["mCherry"] < 0.1 * own


def test_sequential_is_slower_but_lights_each_dye_only_during_its_frame():
    exposures = [ChannelSetting("DAPI", 0.1, 50.0), ChannelSetting("GFP", 0.1, 100.0), ChannelSetting("mCherry", 0.1, 200.0)]
    assert acquisition_time_s(exposures, SEQUENTIAL) == pytest.approx(0.35 + 2 * CUBE_TURRET_SWITCH_S)
    assert acquisition_time_s(exposures, SIMULTANEOUS) == pytest.approx(0.35 + 2 * FILTER_WHEEL_SWITCH_S)
    assert illumination_time_s(exposures, SEQUENTIAL)["DAPI"] == pytest.approx(0.05)
    assert illumination_time_s(exposures, SIMULTANEOUS)["DAPI"] == pytest.approx(0.35 + 2 * FILTER_WHEEL_SWITCH_S)


def test_overlay_adds_colors_and_clips():
    on, off = np.full((2, 2), 1100.0), np.full((2, 2), 100.0)
    limits = [(100.0, 1100.0)] * 2
    green, magenta = CHANNELS["GFP"].color_rgb, CHANNELS["mCherry"].color_rgb
    np.testing.assert_array_equal(false_color_overlay([on, off], limits, [green, magenta])[0, 0], (0, 255, 0))
    np.testing.assert_array_equal(false_color_overlay([on, on], limits, [green, magenta])[0, 0], (255, 255, 255))
    np.testing.assert_array_equal(false_color_overlay([off, off], limits, [green, magenta])[0, 0], (0, 0, 0))
