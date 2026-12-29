"""G1: sCMOS gain modes. Gain decides how electrons are spread over grey levels: it trades read noise
against dynamic range, but creates no signal. Once shot noise dominates (a few hundred e) the modes give
the same signal-to-noise ratio; for dim signals read noise and quantization (gain^2 / 12) decide."""

import numpy as np
import pytest

from microscope_sim.camera import acquire_frame, is_saturated
from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope
from microscope_sim.presets import CAMERA_GAIN_MODES, DEFAULT_CAMERA_GAIN_MODE, SCMOS_CAMERA
from microscope_sim.snapshot import SnapshotContext, metadata_csv, snapshot_metadata

HDR, HIGH, LOW = "16-bit high dynamic range", "12-bit high gain", "12-bit low gain"
CELLS = "Fixed cells (DAPI, EGFP, mCherry)"


def _electrons(camera, mean_e: float, seed: int = 0) -> np.ndarray:
    """A flat 256 x 256 frame of `mean_e` photoelectrons per pixel, back in electrons (offset removed)."""
    photons = np.full((256, 256), mean_e / camera.quantum_efficiency, dtype=np.float32)
    adu = acquire_frame(photons, camera, np.random.default_rng(seed))
    return (adu.astype(float) - camera.offset_adu) * camera.gain_e_per_adu


def _snr(name: str, mean_e: float) -> float:
    e = _electrons(SCMOS_CAMERA.in_mode(name), mean_e)
    return float(e.mean() / e.std())


def _snr_theory(name: str, mean_e: float) -> float:
    """S / sqrt(S + read noise^2 + gain^2 / 12): shot, read and uniform quantization noise (e)."""
    camera = SCMOS_CAMERA.in_mode(name)
    return mean_e / np.sqrt(mean_e + camera.read_noise_e**2 + camera.gain_e_per_adu**2 / 12)


def test_the_default_mode_is_todays_camera():
    """Images stay as they were: the 16-bit mode has exactly the camera's gain, read noise and bits."""
    assert SCMOS_CAMERA.gain_mode == DEFAULT_CAMERA_GAIN_MODE == HDR
    assert SCMOS_CAMERA.in_mode(HDR) is SCMOS_CAMERA
    mode = CAMERA_GAIN_MODES[HDR]
    assert (mode.gain_e_per_adu, mode.read_noise_e, mode.bit_depth) == (
        SCMOS_CAMERA.gain_e_per_adu, SCMOS_CAMERA.read_noise_e, SCMOS_CAMERA.bit_depth)


def test_high_gain_saturates_at_about_a_thousand_electrons():
    """4095 levels x 0.25 e: a 2,000 e pixel is lost in high gain but fine in the other two modes."""
    for name, saturated in ((HIGH, True), (HDR, False), (LOW, False)):
        camera = SCMOS_CAMERA.in_mode(name)
        photons = np.full((64, 64), 2000.0 / camera.quantum_efficiency, dtype=np.float32)
        frame = acquire_frame(photons, camera, np.random.default_rng(1))
        assert bool(is_saturated(frame, camera).all()) is saturated, name
        assert frame.max() <= camera.max_adu
    high = SCMOS_CAMERA.in_mode(HIGH)  # the offset takes the bottom 100 levels: not 4095 x 0.25 = 1023.75 e
    assert (high.max_adu - high.offset_adu) * high.gain_e_per_adu == 998.75
    assert high.saturated_from_adu == high.max_adu == 4095


def test_binning_in_a_12_bit_mode_sums_into_the_same_4095_levels():
    """2 x 2 pixels of 300 e: 1,200 e do not fit high gain's ~1,000 e range, so the binned frame is saturated
    (and flagged); in 16-bit the same sum is far from the top."""
    for name, saturated in ((HIGH, True), (HDR, False)):
        camera = SCMOS_CAMERA.in_mode(name)
        photons = np.full((64, 64), 300.0 / camera.quantum_efficiency, dtype=np.float32)
        frame = acquire_frame(photons, camera, np.random.default_rng(1), binning=2)
        assert frame.shape == (32, 32) and frame.max() <= camera.max_adu
        assert bool(is_saturated(frame, camera).all()) is saturated, name


def test_low_gain_records_in_coarse_steps_with_quantization_noise():
    """One grey level = 7.5 e: a dim flat field shows few distinct levels, and its noise is shot noise,
    read noise and the quantization noise gain^2 / 12 together."""
    low, hdr = SCMOS_CAMERA.in_mode(LOW), SCMOS_CAMERA.in_mode(HDR)
    dim_e = 20.0
    assert np.unique(_electrons(low, dim_e)).size < np.unique(_electrons(hdr, dim_e)).size / 5
    expected_var = dim_e + low.read_noise_e**2 + low.gain_e_per_adu**2 / 12
    assert _electrons(low, dim_e).var() == pytest.approx(expected_var, rel=0.1)


def test_in_the_dark_high_gain_is_quietest_and_low_gain_swallows_the_read_noise():
    """No light: only read noise. High gain is the quietest; in low gain the read noise (1.6 e) is far below
    one grey level (7.5 e), so nearly every pixel reads the same value: detail under one level is lost."""
    noise = {name: _electrons(SCMOS_CAMERA.in_mode(name), 0.0).std() for name in (HIGH, HDR)}
    assert noise[HIGH] < noise[HDR]
    assert noise[HIGH] == pytest.approx(1.1, rel=0.1)
    dark_low = _electrons(SCMOS_CAMERA.in_mode(LOW), 0.0)
    assert np.mean(dark_low == 0.0) > 0.9


def test_once_shot_noise_dominates_gain_does_not_change_the_signal_to_noise_ratio():
    """500 e fits every mode; shot noise (22 e) dwarfs read and quantization noise, so the SNRs agree
    within 1 %, each within 1.5 % of shot + read + quantization noise."""
    snr = {name: _snr(name, 500.0) for name in (HIGH, HDR, LOW)}
    assert max(snr.values()) / min(snr.values()) < 1.01
    for name, value in snr.items():
        assert value == pytest.approx(_snr_theory(name, 500.0), rel=0.015), name


def test_for_a_dim_signal_high_gain_wins_and_low_gain_loses():
    """20 e: read noise and quantization matter. High gain 4.3, 16-bit 4.2, low gain 3.8 (its 7.5 e steps
    add 2.17 e rms): the modes differ by ~12 %, as S / sqrt(S + read^2 + gain^2 / 12) predicts."""
    snr = {name: _snr(name, 20.0) for name in (HIGH, HDR, LOW)}
    assert snr[HIGH] > snr[HDR] > snr[LOW]
    assert snr[HIGH] / snr[LOW] > 1.08
    for name, value in snr.items():
        assert value == pytest.approx(_snr_theory(name, 20.0), rel=0.02), name


def test_the_microscope_records_and_exports_the_chosen_mode():
    """A frame in a 12-bit mode stays within 4095; the metadata names the mode and its typical values."""
    microscope = VirtualMicroscope(seed=0)
    settings = AcquisitionSettings(CELLS, "40x / 0.75 Dry", 1.5, 1.0, 100.0, camera_gain_mode=HIGH)
    camera = microscope.camera_for(settings)
    assert (camera.gain_mode, camera.bit_depth, camera.max_adu) == (HIGH, 12, 4095)
    frame = microscope.acquire(settings)
    assert frame.max() <= 4095
    meta = snapshot_metadata(microscope, {"Camera": settings}, {"Camera": frame}, {"Camera": (100.0, 400.0)},
                             SnapshotContext("2026-12-29T10:00:00", False, "sequential", 0.1, True, False))
    assert meta["camera"]["gain_mode"] == HIGH and meta["camera"]["bit_depth"] == 12
    assert "read_noise_e_rms" in meta["camera"]["typical_values"]
    csv_text = metadata_csv(meta).decode("cp1252")
    assert "camera: gain_mode;12-bit high gain" in csv_text
    assert "camera: typical_values;gain_e_per_adu / read_noise_e_rms / bit_depth" in csv_text
