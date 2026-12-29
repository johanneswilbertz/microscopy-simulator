"""P10: a fixed sample starts clearly visible; living specimens keep the gentle default (phototoxicity)."""

import numpy as np
import pytest

from microscope_sim.microscope import (
    BEAD_BLOCK, FIXED_CELLS, FIXED_SAMPLE_LIGHT, LIVING_LED_PERCENT, AcquisitionSettings, VirtualMicroscope,
    default_light,
)
from microscope_sim.presets import (
    DEFAULT_LASER_POWER_MW, DEFAULT_LED_INTENSITY_PERCENT, LED_INTENSITY_STEPS_PERCENT,
    LED_IRRADIANCE_ESTIMATE_FACTOR, LSCM_MICROSCOPE, MICROSCOPES, SPINNING_DISK_MICROSCOPE, TEACHING_MICROSCOPE,
)

LIVE_CELLS = "Live cells (Hoechst, EGFP, mito-mCherry)"


def test_living_specimens_keep_each_microscopes_gentle_default():
    """The 0.02 mW phototoxicity calibration stays; the LED's 10 % gives at most the light of the old 50 %."""
    for model in MICROSCOPES.values():
        laser_mw, led_percent = default_light(LIVE_CELLS, model)
        assert laser_mw == model.default_laser_power_mw
        assert led_percent == LIVING_LED_PERCENT
    assert default_light(LIVE_CELLS, MICROSCOPES[TEACHING_MICROSCOPE])[0] == DEFAULT_LASER_POWER_MW
    assert LIVING_LED_PERCENT * LED_IRRADIANCE_ESTIMATE_FACTOR <= DEFAULT_LED_INTENSITY_PERCENT


def test_fixed_samples_start_on_the_sliders_steps_and_the_point_scan_keeps_its_tuning():
    for specimen in FIXED_SAMPLE_LIGHT:
        for model in MICROSCOPES.values():
            laser_mw, led_percent = default_light(specimen, model)
            assert laser_mw in model.laser_power_steps_mw and led_percent in LED_INTENSITY_STEPS_PERCENT
        assert default_light(specimen, MICROSCOPES[LSCM_MICROSCOPE])[0] == MICROSCOPES[LSCM_MICROSCOPE].default_laser_power_mw
        assert default_light(specimen, MICROSCOPES[SPINNING_DISK_MICROSCOPE])[0] == FIXED_SAMPLE_LIGHT[specimen].disk_laser_mw


def _electrons(specimen: str, objective: str, focus_um: float = 1.5) -> tuple[float, float]:
    """(brightest 0.05 % of pixels in e, saturated fraction) at the start light on the teaching microscope."""
    microscope = VirtualMicroscope(seed=0)
    laser_mw, _ = default_light(specimen, MICROSCOPES[TEACHING_MICROSCOPE])
    immersion = "Immersion oil" if objective.endswith("Oil") else None
    settings = AcquisitionSettings(specimen, objective, focus_um, laser_mw, 100.0, immersion_name=immersion)
    camera = microscope.camera_for(settings)
    adu = microscope.acquire(settings).astype(float)
    e = (adu - camera.offset_adu) * camera.gain_e_per_adu
    return float(np.percentile(e, 99.95)), float(np.mean(adu >= camera.saturated_from_adu))


@pytest.mark.parametrize("specimen", [FIXED_CELLS, BEAD_BLOCK])
def test_a_fixed_sample_starts_clearly_visible_and_63x_stays_almost_unsaturated(specimen):
    """Measured 2026-12-29: fixed cells 1,040 e at 40x (was ~40 e at 0.02 mW), bead block 1,160 e;
    at 63x oil at most 0.01 % of the pixels saturate."""
    bright_e, _ = _electrons(specimen, "40x / 0.75 Dry")
    assert 700.0 < bright_e < 3000.0
    _, saturated = _electrons(specimen, "63x / 1.40 Oil")
    assert saturated < 5e-4
