"""LED light engine of the LED widefield microscope (PROJECT.md H2+H3): Colibri 7 LEDs through the set 90 HE cube."""

import numpy as np
import pytest

from microscope_sim.bleaching import BleachMap
from microscope_sim.illumination import FlatField
from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope
from microscope_sim.photon_budget import led_irradiance_w_per_cm2
from microscope_sim.phototoxicity import phototoxic_weight
from microscope_sim.presets import (
    CHANNELS, COLIBRI_7, LED_MICROSCOPE, LED_REFERENCE_NA, MICROSCOPES, PHOTOTOXIC_WEIGHT_PER_LINE, SET_90_HE,
    TEACHING_MICROSCOPE, FilterCube,
)
from microscope_sim.spectra import GRID_STEP_NM, led_band_through_cube, led_transmitted_fraction

FIXED = "Fixed cells (DAPI, EGFP, mCherry)"
LED_10X, LED_63X = "10x / 0.30 Dry", "63x / 1.40 Oil"  # the shared nosepiece (S1)
ALL_PASS = FilterCube("all pass", ((500.0, 1000.0),), ((500.0, 1000.0),))


def _led(objective=LED_63X, leds=(470.0,), percent=50.0, xy=(0.0, 0.0)):
    immersion = "Immersion oil" if "Oil" in objective else None
    return AcquisitionSettings(FIXED, objective, 1.5, 1.0, 100.0, stage_xy_um=xy, immersion_name=immersion,
                               filter_cube_name=SET_90_HE.name, leds_on_nm=leds, led_intensity_percent=percent,
                               microscope_name=LED_MICROSCOPE)


def test_the_led_microscope_has_leds_and_only_the_set_90_cube():
    model = MICROSCOPES[LED_MICROSCOPE]
    assert model.led_source is COLIBRI_7 and model.filter_cube_names == (SET_90_HE.name,)
    assert MICROSCOPES[TEACHING_MICROSCOPE].led_source is None  # the teaching microscope keeps its lasers


def test_led_irradiance_scales_with_na_squared_not_with_magnification():
    """Fixed radiance: E ~ NA^2 (the lens collects a cone of light), unlike a laser focused to a spot ~ M^2."""
    led = COLIBRI_7.led(470.0)
    assert led_irradiance_w_per_cm2(led, 100.0, LED_REFERENCE_NA) == pytest.approx(led.irradiance_w_per_cm2)
    assert led_irradiance_w_per_cm2(led, 100.0, 0.7) == pytest.approx(led.irradiance_w_per_cm2 / 4)
    assert led_irradiance_w_per_cm2(led, 50.0, 1.4) == pytest.approx(led.irradiance_w_per_cm2 / 2)
    microscope = VirtualMicroscope(seed=0)
    e_10x = microscope.irradiance_w_per_cm2(_led(LED_10X))[470.0]
    e_63x = microscope.irradiance_w_per_cm2(_led(LED_63X))[470.0]
    assert e_63x / e_10x == pytest.approx((1.40 / 0.30) ** 2, rel=0.02)  # not (63 / 10)^2 = 40


def test_the_cube_attenuates_the_led_band_once():
    """The reference irradiance is the whole band before the cube: an all-pass filter keeps all of it,
    set 90 passes most of the 385/470/625 nm LEDs and blocks the 420 nm LED between its bands."""
    for led in COLIBRI_7.leds:
        assert led_transmitted_fraction(led, ALL_PASS) == pytest.approx(1.0, abs=1e-3)
    for nm in (385.0, 470.0, 625.0):
        assert led_transmitted_fraction(COLIBRI_7.led(nm), SET_90_HE) > 0.6
    assert led_transmitted_fraction(COLIBRI_7.led(420.0), SET_90_HE) < 0.01
    wavelengths_nm, _ = led_band_through_cube(COLIBRI_7.led(470.0), SET_90_HE)
    assert GRID_STEP_NM <= 1.0 and np.diff(wavelengths_nm).min() == pytest.approx(GRID_STEP_NM)  # gaps: blocked


def test_irradiance_readout_is_the_part_passing_the_cube():
    microscope = VirtualMicroscope(seed=0)
    settings = _led()
    before_cube = microscope.led_field_mean_w_per_cm2(settings)[470.0]
    shown = microscope.irradiance_w_per_cm2(settings)[470.0]
    assert shown == pytest.approx(before_cube * led_transmitted_fraction(COLIBRI_7.led(470.0), SET_90_HE))


def test_a_blocked_led_lights_nothing():
    microscope = VirtualMicroscope(seed=0)
    settings = _led(leds=(420.0,))
    assert not microscope.excitation_reaches_sample(settings)
    assert microscope.visible_dyes(settings) == []
    assert microscope.irradiance_w_per_cm2(settings) == {}


def test_signal_is_linear_in_led_intensity():
    microscope = VirtualMicroscope(seed=0)
    low, high = microscope.dye_photons(_led(percent=10.0)), microscope.dye_photons(_led(percent=50.0))
    assert high["EGFP"] == pytest.approx(5 * low["EGFP"])


def test_each_led_excites_its_own_dye():
    microscope = VirtualMicroscope(seed=0)
    for nm, label in ((385.0, "DAPI"), (470.0, "EGFP"), (567.0, "mCherry")):
        photons = microscope.dye_photons(_led(leds=(nm,)))
        assert max(photons, key=photons.get) == label
        assert microscope.own_channel(_led(leds=(nm,)), label)
    assert not microscope.own_channel(_led(leds=(385.0,)), "mCherry")


def test_the_led_is_dimmer_than_the_focused_laser():
    """A wide-field LED spreads its power over the whole field of number 23 mm: at 63x, even at 100 %, it
    bleaches EGFP more slowly than the teaching laser at 1 mW (measured 0.43x with the P10 LED estimate)."""
    microscope = VirtualMicroscope(seed=0)
    gfp = CHANNELS["GFP"]
    laser = AcquisitionSettings(FIXED, "63x / 1.40 Oil", 1.5, 1.0, 100.0,
                                filter_cube_name=gfp.cube_name, lasers_on_nm=(gfp.laser_nm,))
    assert microscope.bleach_rates_per_s(_led(percent=100.0))["EGFP"] < 0.6 * microscope.bleach_rates_per_s(laser)["EGFP"]


def test_flat_field_is_even_with_mild_corner_falloff_and_dark_outside_the_disc():
    field = FlatField(field_width_um=100.0, radius_um=150.0, corner_falloff=0.10)
    profile = field.pixel_profile(128, 100.0 / 128)
    assert profile.mean() == pytest.approx(1.0, rel=1e-3)
    assert profile[0, 0] / profile[64, 64] == pytest.approx(0.90, abs=0.01)
    assert field.relative(np.array(149.0**2)) > 0 and field.relative(np.array(151.0**2)) == 0


def test_led_bleaches_beyond_the_camera_field_inside_the_disc_only():
    microscope = VirtualMicroscope(seed=0)
    settings = _led(LED_63X)
    field = microscope._led_field(settings)
    assert field.radius_um > field.field_width_um  # the 23 mm field number lights more than the camera sees
    bleach = BleachMap(half_extent_um=2 * field.radius_um)
    bleach.add_flat_field((0.0, 0.0), field, peak_depth=1.0)
    beyond_camera, outside_disc = 0.9 * field.radius_um, 1.2 * field.radius_um
    depth = bleach.values_at(np.array([[0.0, 0.0], [beyond_camera, 0.0], [outside_disc, 0.0]]))
    assert depth[0] == pytest.approx(1.0, abs=0.01)
    assert depth[1] > 0.2 and depth[2] == 0.0  # still clearly bleached far outside the camera field


def test_phototoxicity_curve_reproduces_the_laser_weights_and_falls_with_wavelength():
    for nm, weight in PHOTOTOXIC_WEIGHT_PER_LINE.items():
        assert phototoxic_weight(nm, hoechst_stained=False) == pytest.approx(weight)
    assert phototoxic_weight(405.0, False) == pytest.approx(40.0)
    assert phototoxic_weight(640.0, False) == pytest.approx(1 / 100)
    wavelengths_nm = np.arange(370.0, 700.0, 1.0)
    weights = phototoxic_weight(wavelengths_nm, hoechst_stained=False)
    assert np.all(np.diff(weights) <= 0)
    hoechst = phototoxic_weight(wavelengths_nm, hoechst_stained=True)
    np.testing.assert_allclose(hoechst[wavelengths_nm < 430], 1.5 * weights[wavelengths_nm < 430])
    np.testing.assert_allclose(hoechst[wavelengths_nm >= 430], weights[wavelengths_nm >= 430])


def test_the_led_view_shows_the_same_specimen_with_an_even_field():
    microscope = VirtualMicroscope(seed=0)
    settings = _led(LED_10X, leds=(470.0,))
    illumination = microscope.illumination(settings)
    assert illumination.mean() == pytest.approx(1.0, rel=1e-3)
    assert illumination.min() > 0.85  # a laser beam falls off far more toward the corners
    image = microscope.acquire(settings)
    assert image.shape == (512, 512) and image.max() > image.min()


def test_the_470_nm_led_excites_neighbouring_dyes_only_slightly():
    """B18 (README numbers): through the multiband set 90 HE, per molecule the 470 nm LED
    gives mCherry ~1.6 % and DAPI ~0.06 % of EGFP's signal."""
    photons = VirtualMicroscope(seed=0).dye_photons(_led())
    assert 0.010 < photons["mCherry"] / photons["EGFP"] < 0.025
    assert 0.0002 < photons["DAPI"] / photons["EGFP"] < 0.002
