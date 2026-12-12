"""The AxioObserver's camera (AUDIT H4): ORCA-Flash4.0 LT preset, QE curve, saturation, photon transfer."""

from dataclasses import replace

import numpy as np
import pytest

from microscope_sim.camera import acquire_frame, is_saturated
from microscope_sim.display import HI_COLOR_RGB, to_display_rgb
from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope
from microscope_sim.photon_transfer import photon_transfer
from microscope_sim.presets import (
    MICROSCOPES, ORCA_FLASH4_LT_CAMERA as ORCA, SCMOS_CAMERA, SET_90_HE, TEACHING_MICROSCOPE,
)

CELLS = "Fixed cells (DAPI, EGFP, mCherry)"
AXIO_10X = "10x / 0.45 Dry, WD 1.4 mm"


def _led(leds=(470.0,)):
    return AcquisitionSettings(CELLS, AXIO_10X, 1.5, 1.0, 100.0, filter_cube_name=SET_90_HE.name, leds_on_nm=leds)


def test_each_microscope_records_with_its_own_camera():
    microscope = VirtualMicroscope(seed=0)
    assert MICROSCOPES["Zeiss AxioObserver Z1"].camera is ORCA
    assert MICROSCOPES[TEACHING_MICROSCOPE].camera is SCMOS_CAMERA
    assert microscope.camera_for(_led()) is ORCA
    assert microscope.camera_for(AcquisitionSettings(CELLS, "40x / 0.75 Dry", 1.5, 1.0, 100.0)) is SCMOS_CAMERA
    assert VirtualMicroscope(camera=SCMOS_CAMERA).camera_for(_led()) is SCMOS_CAMERA  # an explicit camera wins


def test_the_dark_frame_shows_the_orca_offset_and_read_noise():
    """Shutter closed: offset 100 ADU, noise sigma_read / gain = 1.5 / 0.46 ~ 3.3 ADU."""
    dark = VirtualMicroscope(seed=0).dark_frame(_led()).astype(float)
    assert dark.mean() == pytest.approx(ORCA.offset_adu, abs=0.1)
    assert dark.std() == pytest.approx(ORCA.read_noise_e / ORCA.gain_e_per_adu, rel=0.03)


def test_a_full_well_below_the_digitizer_top_still_counts_as_saturated():
    """30,000 e at 0.46 e/ADU reads ~65,317 ADU, below 65,535: still flagged (and shown red with Hi/Lo)."""
    frame = acquire_frame(np.full((64, 64), 1e6, dtype=np.float32), ORCA, np.random.default_rng(0))
    assert frame.max() < ORCA.max_adu
    assert is_saturated(frame, ORCA).all()
    assert (to_display_rgb(frame, 100, 60000, ORCA, hilo=True) == HI_COLOR_RGB).all()
    bright = acquire_frame(np.full((64, 64), 25_000 / ORCA.quantum_efficiency, dtype=np.float32), ORCA,
                           np.random.default_rng(0))
    assert not is_saturated(bright, ORCA).any()  # 25,000 e: bright, not full
    assert SCMOS_CAMERA.saturated_from_adu == SCMOS_CAMERA.max_adu  # the teaching camera is unchanged


def test_qe_curve_peaks_in_green_orange_and_dims_blue_and_far_red():
    assert ORCA.qe_at(575.0) == pytest.approx(ORCA.quantum_efficiency)
    assert ORCA.qe_at(450.0) < 0.8 * ORCA.quantum_efficiency
    assert ORCA.qe_at(700.0) < 0.8 * ORCA.quantum_efficiency
    assert SCMOS_CAMERA.qe_at(450.0) == SCMOS_CAMERA.quantum_efficiency  # one QE for all colors
    with pytest.raises(ValueError):
        replace(ORCA, quantum_efficiency=0.9)  # must be the curve's peak


def test_the_qe_curve_weights_each_dye_by_its_color():
    """Through set 90 each dye is detected at its own color: the ORCA's QE weights the photons."""
    microscope = VirtualMicroscope(seed=0)
    weights = {label: microscope.qe_weight(_led(), label) for label in ("DAPI", "EGFP", "mCherry")}
    assert all(0.0 < w <= 1.0 for w in weights.values())
    assert weights["DAPI"] < weights["EGFP"]  # blue detected less well than green
    flat = VirtualMicroscope(seed=0, camera=SCMOS_CAMERA)
    assert flat.qe_weight(_led(), "DAPI") == 1.0
    settings = _led((385.0,))
    photons = microscope.dye_photons(settings)["DAPI"]
    ratio = microscope.peak_signal_e(settings, "DAPI", photons) / flat.peak_signal_e(settings, "DAPI", photons)
    assert ratio == pytest.approx(ORCA.quantum_efficiency * weights["DAPI"] / SCMOS_CAMERA.quantum_efficiency)


def _pair(camera, photons, rng):
    frame = np.full((256, 256), photons, dtype=np.float32)
    return acquire_frame(frame, camera, rng), acquire_frame(frame, camera, rng)


def test_photon_transfer_recovers_the_camera_it_was_measured_on():
    """Simulated E3: dark pair and 10 flat levels up to beyond saturation give back gain, read noise and offset."""
    rng = np.random.default_rng(1)
    electrons = [200, 500, 1000, 2000, 4000, 8000, 12000, 18000, 26000, 60000]
    flats = [_pair(ORCA, e / ORCA.quantum_efficiency, rng) for e in electrons]
    result = photon_transfer(_pair(ORCA, 0.0, rng), flats)
    assert result.gain_e_per_adu == pytest.approx(ORCA.gain_e_per_adu, rel=0.03)
    assert result.read_noise_e == pytest.approx(ORCA.read_noise_e, rel=0.05)
    assert result.offset_adu == pytest.approx(ORCA.offset_adu, abs=0.5)
    assert result.full_well_e == pytest.approx(26000, rel=0.05)  # brightest level below saturation
    unsaturated = photon_transfer(_pair(ORCA, 0.0, rng), flats[:-1])
    assert unsaturated.full_well_e is None
