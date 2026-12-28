"""Time-lapses (T1a): frames at a fixed interval on the sample's clock, light only during the exposures,
real-time recording that never takes a frame early, the cost before recording, and the export."""

import io
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from microscope_sim.microscope import MRNA_CELLS, AcquisitionSettings, VirtualMicroscope
from microscope_sim.presets import CHANNELS, ZSTACK_FRAME_LIMIT
from microscope_sim.snapshot import timelapse_tiff_bytes
from microscope_sim.timelapse import (
    TimeLapsePlan, TimeLapseRecorder, frame_interval_s, frame_times_s, kymograph, kymograph_rows_per_frame,
    record_timelapse, timelapse_cost, timelapse_duration_s,
)

FIXED = "Fixed cells (DAPI, EGFP, mCherry)"
LIVE = "Live cells (Hoechst, EGFP, mito-mCherry)"
CYCLE_S = 0.1


def _settings(specimen=FIXED, power_mw=1.0, objective="10x / 0.30 Dry"):
    ch = CHANNELS["GFP"]
    return AcquisitionSettings(specimen, objective, 1.5, power_mw, 100.0, filter_cube_name=ch.cube_name,
                               lasers_on_nm=(ch.laser_nm,))


def _record(microscope, plan, settings, **options):
    return record_timelapse(microscope, plan, {"Camera": settings}, [(settings, 1.0)], CYCLE_S, **options)


class _Clock:
    def __init__(self):
        self.now_s = 100.0

    def __call__(self):
        return self.now_s


def test_the_interval_is_never_shorter_than_one_image():
    assert frame_interval_s(TimeLapsePlan(5, 0.0), CYCLE_S) == CYCLE_S  # as fast as possible: streaming
    assert frame_interval_s(TimeLapsePlan(5, 2.0), CYCLE_S) == 2.0
    assert np.allclose(frame_times_s(TimeLapsePlan(3, 2.0), CYCLE_S), [0.0, 2.0, 4.0])
    assert timelapse_duration_s(TimeLapsePlan(3, 2.0), CYCLE_S) == pytest.approx(4.1)
    with pytest.raises(ValueError):
        TimeLapsePlan(0, 1.0)
    with pytest.raises(ValueError):
        TimeLapsePlan(3, -1.0)


def test_the_sample_clock_moves_by_the_time_lapse_duration():
    microscope = VirtualMicroscope(seed=0)
    plan = TimeLapsePlan(4, 5.0)
    series = _record(microscope, plan, _settings(LIVE))
    assert microscope.sample_time_s(LIVE) == pytest.approx(timelapse_duration_s(plan, CYCLE_S))
    assert np.allclose(series.times_s, [0.0, 5.0, 10.0, 15.0]) and series.frames_adu["Camera"].shape[0] == 4
    assert series.wall_s < series.duration_s  # recorded without waiting (record_timelapse)


def test_light_is_on_only_during_the_exposures():
    """The same frames bleach the sample the same, whether they are 0.1 s or 30 s apart."""
    remaining = []
    for interval_s in (0.0, 30.0):
        microscope = VirtualMicroscope(seed=0)
        settings = _settings(power_mw=20.0)
        _record(microscope, TimeLapsePlan(5, interval_s), settings)
        remaining.append(microscope.fluorescence_remaining(settings)["EGFP"])
    assert remaining[0] < 0.99 and remaining[1] == pytest.approx(remaining[0], rel=1e-9)
    cost = timelapse_cost(VirtualMicroscope(seed=0), TimeLapsePlan(5, 30.0), [(_settings(), 1.0)], CYCLE_S)
    assert cost.light_on_s == pytest.approx(5 * CYCLE_S) and cost.duration_s == pytest.approx(120.1)


def test_later_frames_are_dimmer_and_the_cost_predicts_the_bleaching():
    microscope = VirtualMicroscope(seed=0)
    settings, plan = _settings(power_mw=50.0), TimeLapsePlan(10, 1.0)
    cost = timelapse_cost(microscope, plan, [(settings, 1.0)], CYCLE_S)
    series = _record(microscope, plan, settings)
    means = series.frames_adu["Camera"].reshape(10, -1).mean(axis=1)
    assert means[-1] < means[0]
    assert cost.fluorescence_remaining["EGFP"] == pytest.approx(
        microscope.fluorescence_remaining(settings)["EGFP"], abs=0.02)


def test_live_cells_get_the_predicted_dose():
    microscope = VirtualMicroscope(seed=0)
    settings, plan = _settings(LIVE, objective="40x / 0.75 Dry"), TimeLapsePlan(5, 2.0)
    schedule = [(settings, 1.0)]
    cost = timelapse_cost(microscope, plan, schedule, CYCLE_S)
    before = microscope.phototoxicity_status(schedule).max_dose_j_per_cm2
    _record(microscope, plan, settings)
    added = microscope.phototoxicity_status(schedule).max_dose_j_per_cm2 - before
    assert cost.dose_j_per_cm2 > 0 and added == pytest.approx(cost.dose_j_per_cm2, rel=0.05)


def test_frames_are_recorded_in_real_time_never_early():
    microscope, clock = VirtualMicroscope(seed=0), _Clock()
    settings = _settings()
    recorder = TimeLapseRecorder(microscope, TimeLapsePlan(3, 10.0), {"Camera": settings}, [(settings, 1.0)],
                                 CYCLE_S, clock=clock)
    assert not recorder.step() and recorder.frames_done == 1  # the first frame at once
    clock.now_s += 4.0
    assert not recorder.step() and recorder.frames_done == 1  # 6 s before the second is due
    assert recorder.due_in_s() == pytest.approx(6.0)
    assert recorder.seconds_left() == pytest.approx(16.0 + CYCLE_S)
    clock.now_s += 6.0
    recorder.step()
    clock.now_s += 10.0
    assert recorder.step() and recorder.result().wall_s == pytest.approx(20.0 + CYCLE_S)


def test_a_slow_computer_records_slower_than_real_time_at_the_right_sample_times():
    microscope, clock = VirtualMicroscope(seed=0), _Clock()
    settings = _settings(LIVE)
    recorder = TimeLapseRecorder(microscope, TimeLapsePlan(3, 0.2), {"Camera": settings}, [(settings, 1.0)],
                                 CYCLE_S, clock=clock)
    while not recorder.step(time_budget_ms=0.0):  # one piece of work per slice
        clock.now_s += 1.0  # each takes 1 s to compute: 5x slower than the interval
    series = recorder.result()
    assert np.allclose(series.times_s, [0.0, 0.2, 0.4]) and series.wall_s > series.duration_s
    assert microscope.sample_time_s(LIVE) == pytest.approx(0.5)


def test_with_the_shutter_closed_frames_are_dark_and_nothing_bleaches():
    microscope = VirtualMicroscope(seed=0)
    settings = _settings(LIVE, power_mw=50.0)
    series = _record(microscope, TimeLapsePlan(3, 1.0), settings, shutter_open=False)
    assert not series.shutter_open and microscope.fluorescence_remaining(settings)["EGFP"] == 1.0
    assert microscope.sample_time_s(LIVE) == pytest.approx(2.1)
    assert series.frames_adu["Camera"].max() < 0.2 * 65535


def test_too_many_frames_are_refused():
    settings = _settings()
    with pytest.raises(ValueError):
        TimeLapseRecorder(VirtualMicroscope(seed=0), TimeLapsePlan(ZSTACK_FRAME_LIMIT + 1, 1.0),
                          {"Camera": settings}, [(settings, 1.0)], CYCLE_S)


def test_mrnas_move_between_frames_and_the_kymograph_follows_one_row():
    microscope = VirtualMicroscope(seed=0)
    settings = replace(_settings(MRNA_CELLS, power_mw=1.0, objective="63x / 1.40 Oil"), exposure_ms=50.0)
    series = _record(microscope, TimeLapsePlan(3, 2.0), settings)
    frames = series.frames_adu["Camera"].astype(float)
    assert np.abs(frames[2] - frames[0]).max() > 0.2 * frames[0].max()
    kymo = kymograph(series.frames_adu["Camera"], 100)
    assert kymo.shape == (3, frames.shape[2]) and np.array_equal(kymo[1], series.frames_adu["Camera"][1, 100])
    assert kymograph_rows_per_frame(3, 512) == 85 and kymograph_rows_per_frame(600, 512) == 1


def test_the_tiff_opens_as_a_time_series_with_its_interval():
    frames = np.arange(3 * 4 * 5, dtype=np.uint16).reshape(3, 4, 5)
    image = Image.open(io.BytesIO(timelapse_tiff_bytes(frames, 0.1, 2.5)))
    assert image.n_frames == 3
    description = image.tag_v2[270]
    assert "frames=3" in description and "finterval=2.5" in description and "unit=micron" in description
    image.seek(2)
    assert np.array_equal(np.asarray(image), frames[2])


def test_the_zip_holds_the_series_and_its_timing():
    import json
    import zipfile
    from microscope_sim.channels import SEQUENTIAL
    from microscope_sim.snapshot import StackContext, timelapse_metadata, timelapse_zip
    microscope, settings, plan = VirtualMicroscope(seed=0), _settings(), TimeLapsePlan(3, 2.0)
    cost = timelapse_cost(microscope, plan, [(settings, 1.0)], CYCLE_S)
    series = _record(microscope, plan, settings)
    context = StackContext("2026-12-27T10:00:00", False, SEQUENTIAL, True, {"EGFP": 0.9}, "Frame 1 of 3 (0.0 s)")
    metadata = timelapse_metadata(microscope, {"Camera": settings}, series, cost, context)
    assert metadata["format"] == "microscope-sim Time-lapse"
    assert metadata["timelapse"]["frame_times_s"] == [0.0, 2.0, 4.0] and metadata["timelapse"]["interval_s"] == 2.0
    archive = zipfile.ZipFile(io.BytesIO(timelapse_zip(b"png", series, metadata)))
    assert set(archive.namelist()) == {"image.png", "Camera_timelapse.tif", "metadata.json", "metadata.csv"}
    assert json.loads(archive.read("metadata.json"))["timelapse"]["frames"] == 3


def test_a_stopped_time_lapse_keeps_its_frames_and_the_live_view_gets_the_latest():
    microscope, clock = VirtualMicroscope(seed=0), _Clock()
    settings = _settings()
    recorder = TimeLapseRecorder(microscope, TimeLapsePlan(5, 10.0), {"Camera": settings}, [(settings, 1.0)],
                                 CYCLE_S, clock=clock)
    assert recorder.latest_frames() == {}
    with pytest.raises(RuntimeError):
        recorder.result(stopped=True)  # nothing recorded yet
    recorder.step()
    clock.now_s += 10.0
    recorder.step()
    assert np.array_equal(recorder.latest_frames()["Camera"], recorder._series["Camera"][1])
    clock.now_s += 3.0
    series = recorder.result(stopped=True)
    assert series.frames_adu["Camera"].shape[0] == 2 and np.allclose(series.times_s, [0.0, 10.0])
    assert series.duration_s == pytest.approx(10.0 + CYCLE_S) and series.wall_s == pytest.approx(13.0 + CYCLE_S)


def test_the_track_view_colours_each_pixel_by_the_time_of_its_brightest_frame():
    from microscope_sim.display import TIME_COLOURS_RGB, peak_time_fraction, time_coded_rgb, time_colour
    frames = np.full((3, 2, 2), 100, dtype=np.uint16)
    frames[0, 0, 0] = frames[2, 1, 1] = 1100  # a spot early (top left) and late (bottom right)
    assert peak_time_fraction(frames)[0, 0] == 0.0 and peak_time_fraction(frames)[1, 1] == 1.0
    rgb = time_coded_rgb(frames.max(axis=0), peak_time_fraction(frames), 100.0, 1100.0)
    assert np.allclose(rgb[0, 0] / 255.0, TIME_COLOURS_RGB[0], atol=0.01)  # early: blue
    assert np.allclose(rgb[1, 1] / 255.0, TIME_COLOURS_RGB[-1], atol=0.01)  # late: yellow
    assert rgb[0, 1].max() == 0  # background at the black level: black
    assert np.allclose(time_colour(0.5), TIME_COLOURS_RGB[1])
    assert min(0.3 * r + 0.59 * g + 0.11 * b for r, g, b in TIME_COLOURS_RGB) > 0.35  # no dark colour on black
