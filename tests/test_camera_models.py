"""Cameras (PROJECT.md H4, S1): every microscope records with the one shared camera; the camera model
also supports a measured QE curve, a full well below the digitizer top and photon-transfer values,
checked here on an ORCA-Flash4.0-like camera (the preset left the app with S1, the physics stays)."""

import numpy as np
import pytest

from dataclasses import replace

from microscope_sim.camera import acquire_frame, is_saturated
from microscope_sim.display import HI_COLOR_RGB, to_display_rgb
from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope
from microscope_sim.photon_transfer import photon_transfer
from microscope_sim.presets import (
    CAMERA_PIXEL_SIZE_UM, LED_MICROSCOPE, MICROSCOPES, SCMOS_CAMERA, SET_90_HE, Camera,
)

CELLS = "Fixed cells (DAPI, EGFP, mCherry)"
# Datasheet values of a Hamamatsu ORCA-Flash4.0 LT: full well 30,000 e at 0.46 e/ADU digitizes to
# ~65,317 ADU, just below 65,535; front-illuminated QE curve with its peak (~72 %) at 550-600 nm.
QE_CURVE_CAMERA = Camera(
    name="ORCA-Flash4.0-like test camera", pixel_size_um=CAMERA_PIXEL_SIZE_UM, quantum_efficiency=0.72,
    read_noise_e=1.5, full_well_e=30_000.0, gain_e_per_adu=0.46, offset_adu=100, bit_depth=16,
    qe_curve=((350.0, 0.20), (400.0, 0.38), (450.0, 0.56), (500.0, 0.67), (550.0, 0.72), (600.0, 0.72),
              (650.0, 0.66), (700.0, 0.55), (750.0, 0.44), (800.0, 0.33), (900.0, 0.16), (1000.0, 0.05)),
)


def _led(leds=(470.0,)):
    return AcquisitionSettings(CELLS, "10x / 0.30 Dry", 1.5, 1.0, 100.0, filter_cube_name=SET_90_HE.name,
                               leds_on_nm=leds, microscope_name=LED_MICROSCOPE)


def test_every_microscope_records_with_the_one_shared_camera():
    microscope = VirtualMicroscope(seed=0)
    assert all(model.camera is SCMOS_CAMERA for model in MICROSCOPES.values())
    assert microscope.camera_for(_led()) is SCMOS_CAMERA
    assert VirtualMicroscope(camera=QE_CURVE_CAMERA).camera_for(_led()) is QE_CURVE_CAMERA  # an explicit camera wins


def test_the_dark_frame_shows_the_offset_and_read_noise():
    """Shutter closed: offset 100 ADU, noise sigma_read / gain = 1.5 / 0.46 ~ 3.3 ADU."""
    dark = VirtualMicroscope(seed=0, camera=QE_CURVE_CAMERA).dark_frame(_led()).astype(float)
    assert dark.mean() == pytest.approx(QE_CURVE_CAMERA.offset_adu, abs=0.1)
    assert dark.std() == pytest.approx(QE_CURVE_CAMERA.read_noise_e / QE_CURVE_CAMERA.gain_e_per_adu, rel=0.03)


def test_a_full_well_below_the_digitizer_top_still_counts_as_saturated():
    """30,000 e at 0.46 e/ADU reads ~65,317 ADU, below 65,535: still flagged (and shown red with Hi/Lo)."""
    camera = QE_CURVE_CAMERA
    frame = acquire_frame(np.full((64, 64), 1e6, dtype=np.float32), camera, np.random.default_rng(0))
    assert frame.max() < camera.max_adu
    assert is_saturated(frame, camera).all()
    assert (to_display_rgb(frame, 100, 60000, camera, hilo=True) == HI_COLOR_RGB).all()
    bright = acquire_frame(np.full((64, 64), 25_000 / camera.quantum_efficiency, dtype=np.float32), camera,
                           np.random.default_rng(0))
    assert not is_saturated(bright, camera).any()  # 25,000 e: bright, not full
    assert SCMOS_CAMERA.saturated_from_adu == SCMOS_CAMERA.max_adu  # the shared camera saturates at the top


def test_qe_curve_peaks_in_green_orange_and_dims_blue_and_far_red():
    camera = QE_CURVE_CAMERA
    assert camera.qe_at(575.0) == pytest.approx(camera.quantum_efficiency)
    assert camera.qe_at(450.0) < 0.8 * camera.quantum_efficiency
    assert camera.qe_at(700.0) < 0.8 * camera.quantum_efficiency
    assert SCMOS_CAMERA.qe_at(450.0) == SCMOS_CAMERA.quantum_efficiency  # one QE for all colors
    with pytest.raises(ValueError):
        replace(camera, quantum_efficiency=0.9)  # must be the curve's peak


def test_the_qe_curve_weights_each_dye_by_its_color():
    """Through set 90 each dye is detected at its own color: a QE curve weights the photons."""
    microscope = VirtualMicroscope(seed=0, camera=QE_CURVE_CAMERA)
    weights = {label: microscope.qe_weight(_led(), label) for label in ("DAPI", "EGFP", "mCherry")}
    assert all(0.0 < w <= 1.0 for w in weights.values())
    assert weights["DAPI"] < weights["EGFP"]  # blue detected less well than green
    flat = VirtualMicroscope(seed=0)
    assert flat.qe_weight(_led(), "DAPI") == 1.0
    settings = _led((385.0,))
    photons = microscope.dye_photons(settings)["DAPI"]
    ratio = microscope.peak_signal_e(settings, "DAPI", photons) / flat.peak_signal_e(settings, "DAPI", photons)
    assert ratio == pytest.approx(QE_CURVE_CAMERA.quantum_efficiency * weights["DAPI"] / SCMOS_CAMERA.quantum_efficiency)


def _pair(camera, photons, rng):
    frame = np.full((256, 256), photons, dtype=np.float32)
    return acquire_frame(frame, camera, rng), acquire_frame(frame, camera, rng)


@pytest.mark.parametrize("camera", [QE_CURVE_CAMERA, SCMOS_CAMERA], ids=["full-well-below-top", "shared"])
def test_photon_transfer_recovers_the_camera_it_was_measured_on(camera):
    """Simulated E3: dark pair and 10 flat levels up to beyond saturation give back gain, read noise and offset."""
    rng = np.random.default_rng(1)
    electrons = [200, 500, 1000, 2000, 4000, 8000, 12000, 18000, 26000, 60000]
    flats = [_pair(camera, e / camera.quantum_efficiency, rng) for e in electrons]
    result = photon_transfer(_pair(camera, 0.0, rng), flats)
    assert result.gain_e_per_adu == pytest.approx(camera.gain_e_per_adu, rel=0.03)
    assert result.read_noise_e == pytest.approx(camera.read_noise_e, rel=0.05)
    assert result.offset_adu == pytest.approx(camera.offset_adu, abs=0.5)
    assert result.full_well_e == pytest.approx(26000, rel=0.05)  # brightest level below saturation
    unsaturated = photon_transfer(_pair(camera, 0.0, rng), flats[:-1])
    assert unsaturated.full_well_e is None
