"""The point-scanning confocal in the microscope (C1a part 1): settings, pinhole, light dose, field,
channels on two detectors, the linear-regime figure and the metadata.

The point-scan PSF engine itself is tested in test_confocal.py; here the microscope must hand it the
student's pinhole and the right laser line, light the scanned square for the scan's own times, and
record with the PMT."""

from dataclasses import replace

import numpy as np
import pytest

from microscope_sim import presets
from microscope_sim.channels import (
    SCAN_SEQUENTIAL, SCAN_SIMULTANEOUS, SCAN_SWITCH_S, SEQUENTIAL, ChannelSetting, acquisition_time_s,
    channel_acquisitions, illumination_schedule,
)
from microscope_sim.confocal import ConfocalOptics, pinhole_radius_nm, saturated_signal_fraction
from microscope_sim.imaging import to_camera_pixels
from microscope_sim.microscope import AcquisitionSettings, ScanSettings, VirtualMicroscope
from microscope_sim.point_detector import offset_adu
from microscope_sim.presets import (
    CHANNELS, LASER_LINES_NM, LSCM_MICROSCOPE, LSM_SCAN_HEAD, MICROSCOPE_MODELS, MICROSCOPES, SCAN_WINDOW_PATHS,
    TEACHING_MICROSCOPE,
)
from microscope_sim.scan import frame_time_ms, lit_time_ms, scan_duty
from microscope_sim.snapshot import SnapshotContext, light_source_info, snapshot_metadata

CELLS = "Fixed cells (DAPI, EGFP, mCherry)"
BLOCK = "Thick bead block, 100 µm gel (DAPI, EGFP, mCherry)"
OIL_63X, DRY_10X, WATER_40X = "63x / 1.40 Oil", "10x / 0.30 Dry", "40x / 1.20 Water"
GFP_WINDOW = SCAN_WINDOW_PATHS["GFP"].name


def _settings(objective=OIL_63X, specimen=CELLS, power_mw=0.002, scan=ScanSettings(), **changes):
    settings = AcquisitionSettings(specimen, objective, 3.0, (power_mw,), 100.0, lasers_on_nm=(488.0,),
                                   filter_cube_name=GFP_WINDOW, microscope_name=LSCM_MICROSCOPE, scan=scan)
    return replace(settings, **changes)


@pytest.fixture(scope="module")
def microscope():
    return VirtualMicroscope(seed=5)


def test_the_point_scanner_is_on_the_microscope_menu():
    """C1a part 2 put it on the app's menu with its controls."""
    model = MICROSCOPE_MODELS[LSCM_MICROSCOPE]
    assert model.modality == "point_scan" and not model.has_transmitted_light
    assert MICROSCOPES[LSCM_MICROSCOPE] is model
    assert model.filter_cube_names == tuple(SCAN_WINDOW_PATHS[name].name for name in CHANNELS)


def test_the_frame_time_replaces_exposure_and_binning():
    scan = ScanSettings(pixel_dwell_us=2.0, averaging=2)
    settings = _settings(scan=scan, binning=2)
    assert settings.exposure_ms == pytest.approx(frame_time_ms(2.0, 2)) and settings.binning == 1
    widefield = replace(settings, microscope_name=TEACHING_MICROSCOPE, exposure_ms=50.0, binning=2)
    assert widefield.exposure_ms == 50.0 and widefield.binning == 2


def test_the_detection_windows_leave_out_the_lasers_and_do_not_overlap():
    """Technical check 3: two detectors can record two channels at once."""
    windows = sorted(path.emission_bands_nm[0] for path in SCAN_WINDOW_PATHS.values())
    edges = [(c - w / 2, c + w / 2) for c, w in windows]
    assert all(high < next_low for (_, high), (next_low, _) in zip(edges, edges[1:]))
    assert not any(low <= nm <= high for low, high in edges for nm in LASER_LINES_NM)


def test_the_pinhole_is_set_in_airy_units_at_the_channel_window(microscope):
    """1 AU at 63x / 1.40 and the GFP window (522.5 nm): 1.22 x 0.5225 / 1.40 x 63 = 28.7 um. Each dye's PSF
    gets that physical pinhole, whatever NA the lens reaches in the sample."""
    settings = _settings()
    assert microscope.pinhole_um(settings) == pytest.approx(1.22 * 0.5225 / 1.40 * 63.0, rel=1e-6)
    assert microscope.pinhole_au(settings, "EGFP") == pytest.approx(1.0, abs=0.03)
    for objective in (OIL_63X, WATER_40X):
        setting = _settings(objective)
        setup = microscope._imager_key(setting, "EGFP")[0]
        radius_nm = pinhole_radius_nm(setup.confocal.pinhole_au, setup.emission_wavelength_nm,
                                      setup.usable_numerical_aperture)
        magnification = presets.OBJECTIVES[objective].magnification
        assert radius_nm == pytest.approx(microscope.pinhole_um(setting) * 500.0 / magnification, rel=1e-9)
        assert setup.confocal.disk_pitch_ratio is None and setup.confocal.excitation_wavelength_nm == 488.0
    wide_open = _settings(scan=ScanSettings(pinhole_au=None))
    assert microscope.pinhole_um(wide_open) is None
    assert microscope._imager_key(wide_open, "EGFP")[0].confocal.pinhole_au is None


def test_the_signal_follows_the_time_the_laser_lights_each_point(microscope):
    """Photons per molecule ~ power x pixel dwell x pixels x averaging (the beam is blanked during the
    flyback); a widefield frame lit for the same time at the same mean power gets the same excitation."""
    one = microscope.dye_photons(_settings())["EGFP"]
    assert microscope.dye_photons(_settings(scan=ScanSettings(pixel_dwell_us=2.0)))["EGFP"] == pytest.approx(2 * one)
    assert microscope.dye_photons(_settings(scan=ScanSettings(averaging=4)))["EGFP"] == pytest.approx(4 * one)
    scanned = _settings()
    rates = microscope.excitation_rates_per_s(scanned)["EGFP"] * scanned.exposure_ms
    widefield = replace(scanned, microscope_name=TEACHING_MICROSCOPE, exposure_ms=lit_time_ms(1.0))
    assert rates == pytest.approx(microscope.excitation_rates_per_s(widefield)["EGFP"] * widefield.exposure_ms)
    assert microscope.irradiance_w_per_cm2(scanned)[488.0] == pytest.approx(
        scan_duty(1.0) * microscope.irradiance_w_per_cm2(widefield)[488.0])


def test_the_scan_lights_its_square_evenly(microscope):
    np.testing.assert_allclose(microscope.illumination(_settings()), 1.0)
    settings = _settings(specimen=CELLS)
    microscope.illuminate([(settings, 1.0)], 10.0)
    bleach = microscope._bleach_map(CELLS, "EGFP")
    inside = bleach.values_at(np.array([[0.0, 0.0], [10.0, -10.0]]))
    outside = bleach.values_at(np.array([[60.0, 0.0]]))
    assert inside[0] > 0.0 and inside[1] == pytest.approx(inside[0], rel=1e-5) and outside[0] == 0.0


def test_the_frame_is_recorded_by_the_pmt(microscope):
    settings = _settings()
    frame = microscope.acquire(settings)
    assert frame.dtype == np.uint16 and frame.max() <= 255
    assert 30 < frame.max() < 255  # the defaults fill a good part of the 8-bit range on bright cells
    dark = microscope.dark_frame(settings)
    # Only the offset, apart from a few dark counts (200/s x 1 us x 262,144 pixels ~ 50, most < 1 grey level).
    assert np.median(dark) == round(offset_adu(settings.scan.offset_percent, 8))
    assert np.percentile(dark, 99.9) <= 2 and dark.max() < 10
    camera = microscope.camera_for(settings)
    assert camera.max_adu == 255 and camera.name == "GaAsP"


def test_gaasp_collects_more_green_light_than_the_multialkali_pmt(microscope):
    def electrons(name):
        settings = _settings(scan=ScanSettings(detector_name=name))
        camera = microscope.camera_for(settings)
        return camera.quantum_efficiency * microscope.qe_weight(settings, "EGFP")
    assert electrons("GaAsP") > 2.0 * electrons("Multialkali PMT")


def test_opening_the_pinhole_passes_more_light_from_the_focus(microscope):
    """Technical check 1 at the microscope: the in-focus signal rises with the pinhole."""
    totals = [microscope.mean_photon_image(_settings(scan=ScanSettings(pinhole_au=au))).sum()
              for au in (0.5, 1.0, None)]
    assert totals[0] < totals[1] < totals[2]


def test_the_pinhole_removes_the_haze_of_a_thick_block(microscope):
    """The 100 um bead block at 10x, focused inside it: widefield shows a bright haze of out-of-focus beads;
    1 AU removes most of it."""
    def background_per_peak(name):
        # Linear in the power: 0.2 mW lifts the widefield beads above the camera's read noise.
        settings = replace(_settings(DRY_10X, specimen=BLOCK, power_mw=0.2, focus_um=50.0), microscope_name=name)
        if name == TEACHING_MICROSCOPE:
            settings = replace(settings, filter_cube_name="GFP (488 / 525-50)")
        image = microscope.mean_photon_image(settings)
        return np.median(image) / np.percentile(image, 99.9)
    assert background_per_peak(LSCM_MICROSCOPE) < 0.3 * background_per_peak(TEACHING_MICROSCOPE)


def _channels(frame_ms):
    return [ChannelSetting("GFP", 0.002, frame_ms), ChannelSetting("mCherry", 0.002, frame_ms)]


def test_two_channels_sequentially_or_on_two_detectors_at_once(microscope):
    """Technical check 3: simultaneous detection lights both lasers in one scan, so EGFP (excited by 488 nm)
    leaks into the mCherry window; sequential frames light one laser each and need two frame times."""
    base = _settings()
    channels = _channels(base.exposure_ms)
    sequential = channel_acquisitions(base, channels, SCAN_SEQUENTIAL)
    simultaneous = channel_acquisitions(base, channels, SCAN_SIMULTANEOUS)
    assert sequential["mCherry"].lasers_on_nm == (561.0,) and simultaneous["mCherry"].lasers_on_nm == (488.0, 561.0)
    assert sequential["mCherry"].filter_cube_name == SCAN_WINDOW_PATHS["mCherry"].name
    leak_sequential = microscope.dye_photons(sequential["mCherry"])["EGFP"]
    leak_simultaneous = microscope.dye_photons(simultaneous["mCherry"])["EGFP"]
    assert leak_simultaneous > 0.0 and leak_simultaneous > 10.0 * leak_sequential
    frame_s = base.exposure_ms / 1000.0
    assert acquisition_time_s(channels, SCAN_SIMULTANEOUS) == pytest.approx(frame_s)
    assert acquisition_time_s(channels, SCAN_SEQUENTIAL) == pytest.approx(2 * frame_s + SCAN_SWITCH_S)
    schedule = illumination_schedule(simultaneous, channels, SCAN_SIMULTANEOUS)
    assert len(schedule) == 1 and schedule[0][1] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        channel_acquisitions(base, channels, SEQUENTIAL)


def test_the_peak_excited_fraction_grows_with_power(microscope):
    """Technical check 5: k_exc tau at the spot centre; linear in power, small at the default."""
    low = microscope.peak_excited_fraction(_settings())["EGFP"]
    high = microscope.peak_excited_fraction(_settings(power_mw=0.2))["EGFP"]
    assert low < 0.02 and high == pytest.approx(100 * low) and high > 0.1
    assert microscope.peak_excited_fraction(replace(_settings(), microscope_name=TEACHING_MICROSCOPE)) == {}


def test_the_metadata_describe_the_scan(microscope):
    settings = _settings(scan=ScanSettings(pinhole_au=1.5, pixel_dwell_us=2.0, averaging=2))
    frame = np.zeros((8, 8), dtype=np.uint16)
    context = SnapshotContext("2026-12-19T00:00:00", False, SCAN_SEQUENTIAL, 0.1, True, False)
    metadata = snapshot_metadata(microscope, {"GFP": settings}, {"GFP": frame}, {"GFP": (0.0, 1.0)}, context)
    modality = metadata["modality"]
    assert modality["type"] == "point scan" and modality["pinhole_au_setting"] == 1.5
    assert modality["pixel_dwell_us"] == 2.0 and modality["line_averaging"] == 2
    assert modality["frame_time_ms"] == pytest.approx(frame_time_ms(2.0, 2), abs=0.01)
    assert modality["detector"] == "GaAsP" and modality["bit_depth"] == 8
    assert {"detector_peak_qe", "excess_noise_factor", "emission_transmission"} <= set(modality["typical_values"])
    assert metadata["camera"]["bit_depth"] == 8
    info = light_source_info(microscope, settings)
    assert info["pinhole_um"] == pytest.approx(1.5 * 1.22 * 0.5225 / 1.40 * 63.0, abs=0.01)
    assert info["pinhole_au"]["EGFP"] == pytest.approx(1.5, abs=0.05)
    assert info["peak_excited_fraction"]["EGFP"] > 0.0
    assert not LSM_SCAN_HEAD.losses_verified


def test_a_point_scan_stack_moves_the_piezo_between_planes():
    """Z-stacks on the point scan: the piezo settles in ~10 ms, not the stepper drive's 50 ms."""
    from microscope_sim.presets import Z_STEP_SETTLE_S
    from microscope_sim.scan import PIEZO_SETTLE_S
    from microscope_sim.zstack import stack_duration_s, z_step_settle_s
    scanned = {"GFP": _settings()}
    widefield = {"Camera": replace(_settings(), microscope_name=TEACHING_MICROSCOPE)}
    assert z_step_settle_s(scanned) == PIEZO_SETTLE_S and z_step_settle_s(widefield) == Z_STEP_SETTLE_S
    assert stack_duration_s(11, 0.5, PIEZO_SETTLE_S) == pytest.approx(11 * 0.5 + 10 * PIEZO_SETTLE_S)


def test_the_problem_report_names_the_scan_settings():
    from microscope_sim.problem_report import settings_lines
    lines = settings_lines(LSCM_MICROSCOPE, {"Camera": _settings(scan=ScanSettings(pinhole_au=None, averaging=2))})
    scan_line = next(line for line in lines if line.startswith("scan:"))
    assert "pinhole open" in scan_line and "2x averaging" in scan_line and "GaAsP" in scan_line


# --- C1b: zoom, bidirectional scan, photon counting, dye saturation, line integration ---------------------


def test_zoom_shrinks_the_pixels_and_concentrates_the_light(microscope):
    """The same 512 x 512 pixels over field / zoom: zoom 2 halves the pixel, quadruples the irradiance and
    the light per pixel area, and keeps the frame time. Its frame holds what the centre quarter held."""
    one, two = _settings(objective=DRY_10X), _settings(objective=DRY_10X, scan=ScanSettings(zoom=2.0))
    assert microscope.sensor_pixel_um(two) == pytest.approx(microscope.sensor_pixel_um(one) / 2.0)
    assert microscope.camera_for(two).pixel_size_um == pytest.approx(microscope.sensor_pixel_um(two))
    assert two.scan.frame_time_ms == one.scan.frame_time_ms
    assert microscope.irradiance_w_per_cm2(two)[488.0] == pytest.approx(4.0 * microscope.irradiance_w_per_cm2(one)[488.0])
    centre = microscope.mean_photon_image(one)[128:384, 128:384].sum()
    assert microscope.mean_photon_image(two).sum() == pytest.approx(4.0 * centre, rel=0.05)
    with pytest.raises(ValueError):
        ScanSettings(zoom=0.5)


def test_bidirectional_scanning_gives_the_same_frame_sooner(microscope):
    one, both = _settings(), _settings(scan=ScanSettings(bidirectional=True))
    assert both.scan.frame_time_ms < 0.85 * one.scan.frame_time_ms
    assert microscope.dye_photons(both)["EGFP"] == pytest.approx(microscope.dye_photons(one)["EGFP"])
    np.testing.assert_allclose(microscope.mean_photon_image(both), microscope.mean_photon_image(one), rtol=1e-6)


def test_photon_counting_records_counts_without_offset(microscope):
    settings = _settings(scan=ScanSettings(photon_counting=True))
    camera = microscope.camera_for(settings)
    assert "photon counting" in camera.name and camera.offset_adu == 0 and camera.read_noise_e == 0.0
    frame = microscope.acquire(settings)
    assert frame.dtype == np.uint16 and frame.max() > 3
    assert np.median(microscope.dark_frame(settings)) == 0


def test_saturation_makes_the_signal_sub_linear_in_power(microscope):
    """Technical check 5 (C1b): at 63x the dye saturates from ~0.03 mW (k tau ~ 0.1); the in-focus peak
    per mW falls, smoothly across the table steps (0.1 and 0.11 mW straddle one)."""
    def peak_per_mw(power_mw):
        return microscope.mean_photon_image(_settings(power_mw=power_mw)).max() / power_mw
    low, mid, edge, high = peak_per_mw(0.002), peak_per_mw(0.1), peak_per_mw(0.11), peak_per_mw(1.0)
    assert low > mid > edge > high and high < 0.7 * low
    assert edge == pytest.approx(mid, rel=0.03)  # no jump at the step


def test_a_saturated_dye_bleaches_less_per_milliwatt(microscope):
    low, high = _settings(), _settings(power_mw=0.2)
    s = microscope.peak_excited_fraction(high)["EGFP"]
    ratio = microscope.bleach_rates_per_s(high)["EGFP"] / microscope.bleach_rates_per_s(low)["EGFP"]
    assert ratio == pytest.approx(100.0 * saturated_signal_fraction(s) / microscope.saturation_fraction(low, "EGFP"))
    assert ratio < 90.0
    with pytest.raises(ValueError):
        ConfocalOptics(488.0, 1.0, disk_pitch_ratio=5.0, saturation=1.0)


def test_the_scan_line_integrates_along_x_only():
    """A camera pixel sums its whole area; the scanned spot sweeps along x on one line height. An even field
    gives the same value; stripes along x (finer than a pixel in y) do not."""
    flat = np.ones((8, 8))
    np.testing.assert_allclose(to_camera_pixels(flat, 2, 4, line_scan=True), to_camera_pixels(flat, 2, 4))
    stripes = np.zeros((8, 8))
    stripes[[1, 2, 5, 6], :] = 1.0  # bright on the central sub-rows of each pixel
    np.testing.assert_allclose(to_camera_pixels(stripes, 2, 4), 8.0)
    np.testing.assert_allclose(to_camera_pixels(stripes, 2, 4, line_scan=True), 16.0)
    np.testing.assert_allclose(to_camera_pixels(stripes, 8, 1, line_scan=True), stripes)


def test_the_metadata_and_problem_report_name_the_c1b_settings(microscope):
    from microscope_sim.problem_report import settings_lines
    scan = ScanSettings(zoom=2.0, bidirectional=True, photon_counting=True)
    settings = _settings(power_mw=0.2, scan=scan)
    frame = np.zeros((8, 8), dtype=np.uint16)
    context = SnapshotContext("2026-12-20T00:00:00", False, SCAN_SEQUENTIAL, 0.1, True, False)
    metadata = snapshot_metadata(microscope, {"GFP": settings}, {"GFP": frame}, {"GFP": (0.0, 1.0)}, context)
    modality = metadata["modality"]
    assert modality["zoom"] == 2.0 and modality["scan_direction"] == "bidirectional"
    assert modality["detection_mode"].startswith("photon counting") and modality["detector_gain_v"] is None
    assert modality["dead_time_ns"] == 10.0
    assert 0.0 < light_source_info(microscope, settings)["saturated_signal_fraction"]["EGFP"] < 0.9
    scan_line = next(line for line in settings_lines(LSCM_MICROSCOPE, {"GFP": settings}) if line.startswith("scan:"))
    assert "zoom 2" in scan_line and "bidirectional" in scan_line and "photon counting" in scan_line


def test_zoom_bleaches_only_the_smaller_square():
    """The classic zoom lesson: after a zoomed scan, zooming out shows a darker square."""
    microscope = VirtualMicroscope(seed=5)
    settings = _settings(objective=DRY_10X, scan=ScanSettings(zoom=2.0))  # field 333 um, zoomed 166 um
    microscope.illuminate([(settings, 1.0)], 10.0)
    bleach = microscope._bleach_map(CELLS, "EGFP").values_at(np.array([[0.0, 0.0], [70.0, 70.0], [120.0, 0.0]]))
    assert bleach[0] > 0.0 and bleach[1] == pytest.approx(bleach[0], rel=1e-5) and bleach[2] == 0.0


def test_the_scan_sampling_readout_judges_the_zoomed_pixel():
    """C1b part 2: the pixel at the sample against lambda / (4 NA) at the window: 63x is slightly too coarse at
    zoom 1 (103 vs 93 nm) and fine at 1.5; 100x is fine at zoom 1 and oversampled at 2."""
    from microscope_sim.microscope import scan_sampling
    one, more = scan_sampling(OIL_63X, GFP_WINDOW, 1.0), scan_sampling(OIL_63X, GFP_WINDOW, 1.5)
    assert one.verdict == "under" and more.verdict == "good"
    assert one.pixel_nm == pytest.approx(6500.0 / 63.0) and more.pixel_nm == pytest.approx(one.pixel_nm / 1.5)
    assert one.field_um == pytest.approx(512 * one.pixel_nm / 1000.0)
    assert scan_sampling("100x / 1.45 Oil", GFP_WINDOW, 1.0).verdict == "good"
    assert scan_sampling("100x / 1.45 Oil", GFP_WINDOW, 2.0).verdict == "over"
