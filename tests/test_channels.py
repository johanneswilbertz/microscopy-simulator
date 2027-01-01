"""Multi-channel acquisition: per-line laser power, sequential vs. simultaneous excitation, overlay."""

import numpy as np
import pytest

from microscope_sim.channels import (
    SEQUENTIAL, SIMULTANEOUS, ChannelSetting, acquisition_time_s, channel_acquisitions, illumination_time_s,
)
from microscope_sim.display import false_color_overlay
from microscope_sim.microscope import SPECIMEN_FACTORIES, AcquisitionSettings, VirtualMicroscope, default_channels
from microscope_sim.photon_budget import line_powers_mw
from microscope_sim.presets import (
    CHANNELS, CUBE_TURRET_SWITCH_S, FILTER_WHEEL_SWITCH_S, LIGHT_PATHS, emission_wheel_path,
)

CELLS = "Fixed cells (DAPI, EGFP, mCherry)"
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


def test_no_specimen_shows_red_next_to_green():
    """D3: red-green colour-blind students cannot tell a red overlay from a green one, so no specimen's
    channels pair them: Cy5 is magenta (like mCherry; no specimen labels both), as in the figures."""
    assert CHANNELS["Cy5"].color_rgb == CHANNELS["mCherry"].color_rgb == (1.0, 0.0, 1.0)
    for specimen in SPECIMEN_FACTORIES:
        colors = [CHANNELS[name].color_rgb for name in default_channels(specimen)]
        red = [c for c in colors if c[0] > 0.8 and c[1] < 0.3 and c[2] < 0.3]
        green = [c for c in colors if c[1] > 0.8 and c[0] < 0.3 and c[2] < 0.3]
        assert not (red and green), specimen
        assert not ("Cy5" in default_channels(specimen) and "mCherry" in default_channels(specimen)), specimen


# --- The transmitted-light channel ---------------------------------------------------------------

from dataclasses import replace  # noqa: E402

from microscope_sim.channels import analyzer_swap_s, illumination_schedule  # noqa: E402
from microscope_sim.presets import (  # noqa: E402
    ANALYZER_SWITCH_S, TRANSMITTED_CHANNEL, TRANSMITTED_CHANNEL_COLOR_RGB, channel_color_rgb,
)

TL = ChannelSetting(TRANSMITTED_CHANNEL, 0.0, 30.0)
GFP_RFP = [ChannelSetting("GFP", 0.5, 100.0), ChannelSetting("mCherry", 1.0, 200.0)]


def test_transmitted_frame_uses_the_lamp_and_no_laser():
    base = replace(BASE, condenser="DIC", lamp_percent=60.0)
    for mode in (SEQUENTIAL, SIMULTANEOUS):
        frames = channel_acquisitions(base, GFP_RFP + [TL], mode)
        assert frames[TRANSMITTED_CHANNEL].transmitted and frames[TRANSMITTED_CHANNEL].lasers_on_nm == ()
        assert frames[TRANSMITTED_CHANNEL].exposure_ms == 30.0 and frames[TRANSMITTED_CHANNEL].condenser == "DIC"
        assert not frames["GFP"].transmitted
    simultaneous = channel_acquisitions(base, GFP_RFP + [TL], SIMULTANEOUS)
    assert simultaneous["GFP"].lasers_on_nm == (488.0, 561.0)  # the lamp channel adds no laser line


def test_transmitted_frame_costs_a_light_path_change_and_dic_an_analyzer_move():
    exposures_s = (100.0 + 200.0 + 30.0) / 1000.0
    assert acquisition_time_s(GFP_RFP + [TL], SEQUENTIAL, "Ph2") == pytest.approx(exposures_s + 2 * CUBE_TURRET_SWITCH_S)
    assert acquisition_time_s(GFP_RFP + [TL], SEQUENTIAL, "DIC") == pytest.approx(
        exposures_s + 2 * CUBE_TURRET_SWITCH_S + ANALYZER_SWITCH_S)
    assert acquisition_time_s(GFP_RFP + [TL], SIMULTANEOUS, "DIC") == pytest.approx(
        exposures_s + 2 * FILTER_WHEEL_SWITCH_S + ANALYZER_SWITCH_S)
    assert analyzer_swap_s([TL], "DIC") == 0.0  # DIC alone: the analyzer simply stays in
    assert analyzer_swap_s(GFP_RFP, "DIC") == 0.0  # no DIC frame


def test_lasers_are_off_during_the_transmitted_exposure():
    """Sequential: the lamp frame adds no laser time. Simultaneous: lasers stay on through the
    analyzer move, but are blanked while the transmitted frame is exposed."""
    base = replace(BASE, condenser="DIC")
    sequential = illumination_time_s(GFP_RFP + [TL], SEQUENTIAL, "DIC")
    assert TRANSMITTED_CHANNEL not in sequential and sequential["GFP"] == pytest.approx(0.1)
    cycle_s = acquisition_time_s(GFP_RFP + [TL], SIMULTANEOUS, "DIC")
    simultaneous = illumination_time_s(GFP_RFP + [TL], SIMULTANEOUS, "DIC")
    assert simultaneous["GFP"] == pytest.approx(cycle_s - 0.030)
    frames = channel_acquisitions(base, GFP_RFP + [TL], SIMULTANEOUS)
    [(lit, duty)] = illumination_schedule(frames, GFP_RFP + [TL], SIMULTANEOUS, "DIC")
    assert not lit.transmitted and duty == pytest.approx((cycle_s - 0.030) / cycle_s)
    assert illumination_schedule(channel_acquisitions(base, [TL], SEQUENTIAL), [TL], SEQUENTIAL, "DIC") == []


def test_transmitted_channel_is_grey_and_cy5_is_not():
    assert channel_color_rgb(TRANSMITTED_CHANNEL) == TRANSMITTED_CHANNEL_COLOR_RGB
    assert len(set(TRANSMITTED_CHANNEL_COLOR_RGB)) == 1  # grey
    assert len(set(channel_color_rgb("Cy5"))) > 1
    assert all(channel_color_rgb(n) == CHANNELS[n].color_rgb for n in CHANNELS)


def test_transmitted_frame_images_the_cells_in_multi_channel(microscope):
    frames = channel_acquisitions(replace(BASE, lamp_percent=30.0), [ChannelSetting("GFP", 0.5, 100.0), TL],
                                  SEQUENTIAL)
    lamp = microscope.acquire(frames[TRANSMITTED_CHANNEL])
    gfp = microscope.acquire(frames["GFP"])
    assert np.median(lamp) > 5 * np.median(gfp)  # a bright lamp background, unlike the dark fluorescence frame


def test_led_microscope_switches_leds_behind_its_one_cube(microscope):
    """LED widefield microscope: each channel's frame has only its own LED on, through set 90 HE, and the LED
    switch is far faster than a cube turret. Each LED lights mainly its own dye."""
    from microscope_sim.channels import LED_SEQUENTIAL
    from microscope_sim.presets import LED_MICROSCOPE, LED_SWITCH_S, SET_90_HE

    base = AcquisitionSettings(CELLS, "10x / 0.30 Dry", 1.5, 1.0, 100.0, filter_cube_name=SET_90_HE.name,
                               microscope_name=LED_MICROSCOPE)
    channels = [ChannelSetting(name, 0.0, 100.0, led_intensity_percent=30.0) for name in ("DAPI", "GFP", "mCherry")]
    acquisitions = channel_acquisitions(base, channels, LED_SEQUENTIAL)
    for name, dye in (("DAPI", "DAPI"), ("GFP", "EGFP"), ("mCherry", "mCherry")):
        frame = acquisitions[name]
        assert frame.filter_cube_name == SET_90_HE.name and frame.lasers_on_nm == ()
        assert frame.leds_on_nm == (CHANNELS[name].led_nm,) and frame.led_intensity_percent == 30.0
        photons = microscope.dye_photons(frame)
        assert max(photons, key=photons.get) == dye
    assert acquisition_time_s(channels, LED_SEQUENTIAL) == pytest.approx(0.3 + 2 * LED_SWITCH_S)
    assert LED_SWITCH_S < FILTER_WHEEL_SWITCH_S < CUBE_TURRET_SWITCH_S
    assert illumination_time_s(channels, LED_SEQUENTIAL) == {name: 0.1 for name in ("DAPI", "GFP", "mCherry")}


def test_led_microscope_takes_a_transmitted_frame_in_multi_channel(microscope):
    """B7: on the LED widefield microscope the app passes one intensity per LED (a tuple). The transmitted
    frame switches every LED off, so it must drop those intensities too; before the fix, preparing
    the view raised "give one value per light line that is on" for every specimen."""
    from microscope_sim.channels import LED_SEQUENTIAL
    from microscope_sim.presets import LED_MICROSCOPE, SET_90_HE

    base = AcquisitionSettings(CELLS, "10x / 0.30 Dry", 1.5, 0.0, 100.0, filter_cube_name=SET_90_HE.name,
                               leds_on_nm=(385.0, 470.0), led_intensity_percent=(50.0, 20.0), lamp_percent=30.0,
                               microscope_name=LED_MICROSCOPE)
    channels = [ChannelSetting("GFP", 0.0, 100.0, led_intensity_percent=20.0), TL]
    frames = channel_acquisitions(base, channels, LED_SEQUENTIAL)
    lamp = frames[TRANSMITTED_CHANNEL]
    assert lamp.transmitted and lamp.leds_on_nm == () and lamp.led_intensity_percent == ()
    microscope.set_view(list(frames.values()))  # where the app failed
    assert microscope.dye_photons(lamp) is not None
    image = microscope.acquire(lamp)
    assert np.median(image) > 5 * np.median(microscope.acquire(frames["GFP"]))  # bright lamp background
    assert frames["GFP"].leds_on_nm == (470.0,) and frames["GFP"].led_intensity_percent == 20.0  # unchanged


def test_egfp_bleeds_into_the_mcherry_channel_only_with_simultaneous_excitation():
    """B18 (README numbers): at equal laser powers, 488 nm light during the mCherry frame
    makes EGFP add ~9 % of its green signal there; sequentially 561 nm alone hardly excites it."""
    microscope = VirtualMicroscope(seed=0)
    base = AcquisitionSettings(CELLS, "63x / 1.40 Oil", 0.0, 1.0, 100.0)
    channels = [ChannelSetting(name, 1.0, 100.0) for name in ("DAPI", "GFP", "mCherry")]
    share = {}
    for mode in (SEQUENTIAL, SIMULTANEOUS):
        photons = {n: microscope.dye_photons(s) for n, s in channel_acquisitions(base, channels, mode).items()}
        share[mode] = photons["mCherry"]["EGFP"] / photons["GFP"]["EGFP"]
    assert share[SEQUENTIAL] < 1e-5
    assert 0.07 < share[SIMULTANEOUS] < 0.11
