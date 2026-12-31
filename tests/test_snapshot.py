"""Snapshot export: raw data unchanged, calibrated for Fiji, and every setting in the metadata."""

import io
import json
import zipfile
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from microscope_sim import __version__, presets
from microscope_sim.channels import SEQUENTIAL, ChannelSetting, channel_acquisitions
from microscope_sim.display import HILO_OFF, HILO_SAFE
from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope
from microscope_sim.optics import field_of_view_um
from microscope_sim.snapshot import (
    SnapshotContext, StackContext, metadata_csv, png_with_scale_bar, snapshot_filename, snapshot_metadata, snapshot_zip,
    stack_tiff_bytes, tiff_bytes, tiff_name, with_display, zstack_metadata, zstack_zip,
)
from microscope_sim.zstack import ZStack, ZStackCost, ZStackPlan, record_zstack, stack_cost

CELLS = "Fixed cells (DAPI, EGFP, mCherry)"
CREATED = "2026-12-13T14:05:09"
LED_63X = "63x / 1.40 Oil"


def _laser(**changes):
    return replace(AcquisitionSettings(CELLS, "40x / 0.75 Dry", 1.5, 0.8, 120.0), **changes)


def _led(**changes):
    return replace(AcquisitionSettings(CELLS, LED_63X, 0.0, (), 50.0, filter_cube_name=presets.SET_90_HE.name,
                                       microscope_name=presets.LED_MICROSCOPE,
                                       lasers_on_nm=(), leds_on_nm=(470.0,), led_intensity_percent=(30.0,)), **changes)


def _context(**changes):
    return replace(SnapshotContext(CREATED, False, SEQUENTIAL, 0.12, True, False), **changes)


def _frame(size_px=presets.IMAGE_SIZE_PX, seed=0):
    return np.random.default_rng(seed).integers(100, 60_000, (size_px, size_px)).astype(np.uint16)


def _metadata(microscope, acquisitions, context=None, size_px=presets.IMAGE_SIZE_PX):
    frames = {name: _frame(size_px) for name in acquisitions}
    limits = {name: (110.0, 5000.0) for name in acquisitions}
    return snapshot_metadata(microscope, acquisitions, frames, limits, context or _context()), frames


def test_tiff_keeps_the_raw_adu_and_the_pixel_size_for_fiji():
    frame = _frame()
    image = Image.open(io.BytesIO(tiff_bytes(frame, 0.1625)))
    assert np.array_equal(np.array(image), frame) and np.array(image).dtype == np.uint16
    assert float(image.tag_v2[282]) == pytest.approx(1 / 0.1625, rel=1e-6)
    assert float(image.tag_v2[283]) == pytest.approx(1 / 0.1625, rel=1e-6)
    assert "unit=micron" in image.tag_v2[270]


def test_laser_metadata_names_objective_light_exposure_and_camera():
    microscope = VirtualMicroscope(seed=0)
    metadata, _ = _metadata(microscope, {"Camera": _laser()})
    json.dumps(metadata)  # plain JSON data only
    assert metadata["app_version"] == __version__ and metadata["created"] == CREATED
    assert metadata["microscope"] == "Teaching microscope" and metadata["specimen"] == CELLS
    assert metadata["objective"]["name"] == "40x / 0.75 Dry"
    assert metadata["objective"]["numerical_aperture"] == 0.75
    channel = metadata["channels"]["Camera"]
    assert channel["exposure_ms"] == 120.0 and channel["file"] == "Camera.tif"
    assert channel["light"]["type"] == "Lasers" and channel["light"]["power_mw"] == {"488 nm": 0.8}
    assert channel["light"]["filter_cube"] == "GFP (488 / 525-50)"
    assert channel["light"]["irradiance_w_per_cm2"]["488 nm"] > 0
    assert set(channel["photons_per_molecule"]) == {"DAPI", "EGFP", "mCherry"}
    assert metadata["camera"]["name"] == "Generic sCMOS"
    assert metadata["position"]["focus_um"] == 1.5


def test_pixel_size_is_field_of_view_over_pixels_and_doubles_with_binning():
    microscope = VirtualMicroscope(seed=0)
    fov_um = field_of_view_um(presets.IMAGE_SIZE_PX, 6.5, 40.0)
    single, _ = _metadata(microscope, {"Camera": _laser()})
    binned, _ = _metadata(microscope, {"Camera": _laser(binning=2)}, size_px=presets.IMAGE_SIZE_PX // 2)
    assert single["field_of_view_um"] == pytest.approx(fov_um, abs=0.01)
    assert single["channels"]["Camera"]["pixel_size_at_sample_um"] == pytest.approx(fov_um / 512, rel=1e-4)
    assert binned["channels"]["Camera"]["pixel_size_at_sample_um"] == pytest.approx(2 * fov_um / 512, rel=1e-4)
    assert binned["channels"]["Camera"]["binning"] == 2


def test_led_metadata_on_the_led_microscope():
    microscope = VirtualMicroscope(seed=0)
    metadata, _ = _metadata(microscope, {"Camera": _led()})
    light = metadata["channels"]["Camera"]["light"]
    assert metadata["microscope"] == presets.LED_MICROSCOPE
    assert metadata["camera"]["name"] == presets.SCMOS_CAMERA.name
    assert light["type"] == "LED (Colibri 7)" and light["intensity_percent"] == {"470 nm": 30.0}
    assert light["filter_cube"] == presets.SET_90_HE.name and "power_mw" not in light


def test_transmitted_light_metadata_names_lamp_and_condenser():
    microscope = VirtualMicroscope(seed=0)
    settings = _laser(illumination="Transmitted light", condenser=presets.DIC_POSITION, lamp_percent=40.0)
    light = _metadata(microscope, {"Camera": settings})[0]["channels"]["Camera"]
    assert light["light"]["type"] == "Transmitted-light lamp" and light["light"]["lamp_percent"] == 40.0
    assert light["light"]["condenser"] == presets.DIC_POSITION and "dic_bias_nm" in light["light"]
    assert "photons_per_molecule" not in light


def test_multichannel_zip_holds_png_one_tiff_per_channel_and_metadata():
    microscope = VirtualMicroscope(seed=0)
    channels = [ChannelSetting("DAPI", 0.5, 50.0), ChannelSetting("GFP", 1.0, 100.0)]
    acquisitions = channel_acquisitions(_laser(), channels, SEQUENTIAL)
    metadata, frames = _metadata(microscope, acquisitions, _context(multi_channel=True, preview_names=("GFP",)))
    png = png_with_scale_bar(np.zeros((512, 512, 3), np.uint8), 50.0, metadata["field_of_view_um"], "50 µm")
    archive = zipfile.ZipFile(io.BytesIO(snapshot_zip(png, frames, metadata)))
    assert sorted(archive.namelist()) == ["DAPI.tif", "GFP.tif", "image.png", "metadata.csv", "metadata.json"]
    stored = json.loads(archive.read("metadata.json"))
    assert stored["acquisition"]["mode"] == "Multi-channel" and stored["acquisition"]["excitation_mode"] == SEQUENTIAL
    assert stored["channels"]["DAPI"]["exposure_ms"] == 50.0 and stored["channels"]["GFP"]["light"]["power_mw"] == {"488 nm": 1.0}
    assert stored["channels"]["GFP"]["quick_preview"] and not stored["channels"]["DAPI"]["quick_preview"]
    assert np.array_equal(np.array(Image.open(io.BytesIO(archive.read("GFP.tif")))), frames["GFP"])


def test_closed_shutter_and_live_cells_are_recorded():
    microscope = VirtualMicroscope(seed=0)
    metadata, _ = _metadata(microscope, {"Camera": _laser()}, _context(shutter_open=False))
    assert metadata["acquisition"]["shutter"].startswith("closed") and metadata["live_cells"] is None


def test_scale_bar_is_drawn_bottom_right_with_the_right_length():
    png = png_with_scale_bar(np.zeros((512, 512, 3), np.uint8), 50.0, 200.0, "50 µm")
    rgb = np.array(Image.open(io.BytesIO(png)))
    bar_row = rgb[512 - 16 - 1]  # margin 512 // 32 = 16 px
    white_px = np.flatnonzero(bar_row[:, 0] == 255)
    assert white_px.size == pytest.approx(128, abs=2)  # 50 / 200 of 512 px
    assert white_px.max() == 512 - 16


def test_scale_bar_label_says_um_and_is_drawn_above_the_bar(monkeypatch):
    """Pillow's default fonts have no "µ" glyph: the label says "um"."""
    from microscope_sim import snapshot

    drawn = []
    real_text = snapshot.ImageDraw.ImageDraw.text
    monkeypatch.setattr(snapshot.ImageDraw.ImageDraw, "text",
                        lambda self, xy, text, **kw: (drawn.append(text), real_text(self, xy, text, **kw)))
    rgb = np.array(Image.open(io.BytesIO(png_with_scale_bar(np.zeros((512, 512, 3), np.uint8), 50.0, 200.0, "50 µm"))))
    assert drawn == ["50 um"]
    assert (rgb[440:490, 360:500] == 255).any()  # the label above the bar is drawn


def test_names_are_safe_for_files():
    assert tiff_name("Cy5 / far red") == "Cy5_far_red.tif"
    assert snapshot_filename("Live cells (Hoechst, EGFP, mito-mCherry)", CREATED) == (
        "snapshot_Live_cells_Hoechst_EGFP_mito-mCherry_2026-12-13_1405.zip")


# --- Z-stack export -------------------------------------------------------------------------------

def _stack_context(**changes):
    return replace(StackContext(CREATED, False, SEQUENTIAL, True, {"EGFP": 0.9}, "Plane 2 of 3 (focus +1.00 um)"),
                   **changes)


def test_stack_tiff_has_every_plane_in_order_and_the_z_spacing_for_fiji():
    frames = np.stack([_frame(64, seed=i) for i in range(5)])
    image = Image.open(io.BytesIO(stack_tiff_bytes(frames, 0.1625, 0.25)))
    assert image.n_frames == 5
    for i in range(5):
        image.seek(i)
        assert np.array_equal(np.array(image), frames[i]) and np.array(image).dtype == np.uint16
    image.seek(0)
    header = image.tag_v2[270]
    assert "images=5" in header and "slices=5" in header and "spacing=0.25" in header and "unit=micron" in header
    assert float(image.tag_v2[282]) == pytest.approx(1 / 0.1625, rel=1e-6)


def test_closed_shutter_stack_says_so_in_its_metadata():
    """B10: a stack recorded with the shutter closed is marked as dark frames."""
    microscope = VirtualMicroscope(seed=0)
    settings = _laser(objective_name="10x / 0.30 Dry")
    acquisitions, schedule = {"Camera": settings}, [(settings, 1.0)]
    plan = ZStackPlan(0.0, 2.0, 2.0)
    cost = stack_cost(microscope, plan, acquisitions, schedule, 0.12, shutter_open=False)
    stack = record_zstack(microscope, plan, acquisitions, schedule, 0.12, shutter_open=False)
    z = zstack_metadata(microscope, acquisitions, stack, cost, _stack_context())["zstack"]
    assert z["shutter"].startswith("closed") and z["light_on_s"] == 0.0


def test_recorded_stack_exports_its_plan_cost_and_raw_planes():
    microscope = VirtualMicroscope(seed=0)
    settings = _laser(objective_name="10x / 0.30 Dry")
    acquisitions, schedule = {"Camera": settings}, [(settings, 1.0)]
    plan = ZStackPlan(0.0, 4.0, 2.0)
    cost = stack_cost(microscope, plan, acquisitions, schedule, 0.12)
    stack = record_zstack(microscope, plan, acquisitions, schedule, 0.12)
    metadata = zstack_metadata(microscope, acquisitions, stack, cost, _stack_context())
    json.dumps(metadata)
    z = metadata["zstack"]
    assert metadata["format"] == "microscope-sim Z-stack" and metadata["objective"]["name"] == "10x / 0.30 Dry"
    assert z["planes"] == 3 and z["focus_positions_um"] == [0.0, 2.0, 4.0] and z["z_step_um"] == 2.0
    assert z["z_step_in_sample_um"] == pytest.approx(2.0 * microscope.axial_scale(settings), abs=1e-3)
    assert z["nyquist_step_um"] == pytest.approx(cost.nyquist_step_um, abs=1e-3)
    # B16: both steps are focus travel; their "_in_sample_um" twins compare them in the sample
    assert z["nyquist_step_in_sample_um"] == pytest.approx(cost.nyquist_step_um * z["axial_scale"], abs=2e-3)
    assert z["fluorescence_remaining_after_percent"] == {"EGFP": 90.0} and z["shutter"] == "open"
    channel = metadata["channels"]["Camera"]
    assert channel["file"] == "Camera_stack.tif" and channel["exposure_ms"] == 120.0
    assert channel["light"]["power_mw"] == {"488 nm": 0.8}
    assert channel["pixel_size_at_sample_um"] == pytest.approx(0.65, rel=1e-4)
    assert channel["brightest_pixel_adu"] == int(stack.frames_adu["Camera"].max())

    archive = zipfile.ZipFile(io.BytesIO(zstack_zip(b"png", stack, metadata)))
    assert sorted(archive.namelist()) == ["Camera_stack.tif", "image.png", "metadata.csv", "metadata.json"]
    assert archive.getinfo("Camera_stack.tif").compress_type == zipfile.ZIP_STORED
    tiff = Image.open(io.BytesIO(archive.read("Camera_stack.tif")))
    tiff.seek(2)
    assert np.array_equal(np.array(tiff), stack.frames_adu["Camera"][2])  # top plane last
    assert json.loads(archive.read("metadata.json"))["image_png_shows"] == "Plane 2 of 3 (focus +1.00 um)"


def test_multichannel_stack_has_one_tiff_per_channel():
    microscope = VirtualMicroscope(seed=0)
    channels = [ChannelSetting("DAPI", 0.5, 50.0), ChannelSetting("GFP", 1.0, 100.0)]
    acquisitions = channel_acquisitions(_laser(), channels, SEQUENTIAL)
    frames = {name: np.stack([_frame(64, seed=i) for i in range(2)]) for name in acquisitions}
    stack = ZStack(np.array([0.0, 0.5]), frames, 0.5, 0.1625, 2.6)
    cost = ZStackCost(2, 2.6, 0.3, {}, None, 0.4, True, False)
    metadata = zstack_metadata(microscope, acquisitions, stack, cost, _stack_context(multi_channel=True))
    assert metadata["zstack"]["mode"] == "Multi-channel" and metadata["zstack"]["undersampled"]
    assert metadata["zstack"]["light_dose_added_j_per_cm2_488nm_equivalent"] is None
    names = zipfile.ZipFile(io.BytesIO(zstack_zip(b"png", stack, metadata))).namelist()
    assert sorted(names) == ["DAPI_stack.tif", "GFP_stack.tif", "image.png", "metadata.csv", "metadata.json"]
    assert snapshot_filename(CELLS, CREATED, "zstack").startswith("zstack_Fixed_cells")


def test_metadata_csv_opens_as_two_columns_in_excel():
    """B2: `sep=;` first, then setting;value rows; channel rows start with the channel name."""
    import csv

    microscope = VirtualMicroscope(seed=0)
    channels = [ChannelSetting("DAPI", 0.5, 50.0), ChannelSetting("GFP", 1.0, 100.0)]
    metadata, _ = _metadata(microscope, channel_acquisitions(_laser(), channels, SEQUENTIAL),
                            _context(multi_channel=True))
    lines = metadata_csv(metadata).decode("cp1252").split("\r\n")
    assert lines[0] == "sep=;" and lines[1] == "setting;value"
    rows = dict(csv.reader(lines[2:-1], delimiter=";"))
    assert rows["GFP: exposure_ms"] == "100.0" and rows["DAPI: exposure_ms"] == "50.0"
    assert rows["GFP: light: power_mw: 488 nm"] == "1.0"
    assert rows["objective: numerical_aperture"] == "0.75" and rows["specimen"] == CELLS
    assert rows["position: stage_xy_um"] == "0.0 / 0.0" and rows["live_cells"] == ""
    assert all(len(row) == 2 for row in csv.reader(lines[2:-1], delimiter=";"))


def test_metadata_records_whether_the_png_uses_the_hi_lo_lut():
    """B17: image.png depends on the Hi/Lo LUT (red = saturated, blue = at or below the offset), so the
    metadata (JSON and CSV) says which LUT drew it; the raw TIFFs never change."""
    microscope = VirtualMicroscope(seed=0)
    acquisitions = {"Camera": _laser()}
    plain = _metadata(microscope, acquisitions)[0]["image_png_lut"]
    hilo = _metadata(microscope, acquisitions, _context(hilo_lut=True))[0]
    assert plain.startswith("Normal") and hilo["image_png_lut"].startswith("Hi/Lo")
    assert "image_png_lut;Hi/Lo: red = saturated, blue = no signal (at or below the camera offset)" in metadata_csv(hilo).decode("cp1252")
    safe = _metadata(microscope, acquisitions, _context(hilo_lut=HILO_SAFE))[0]["image_png_lut"]  # U10
    assert safe == "Hi/Lo: magenta = saturated, cyan = no signal (at or below the camera offset)"
    assert _metadata(microscope, acquisitions, _context(hilo_lut=HILO_OFF))[0]["image_png_lut"] == plain


def test_stack_metadata_records_the_hi_lo_lut_of_its_png():
    microscope = VirtualMicroscope(seed=0)
    settings = _laser(objective_name="10x / 0.30 Dry")
    acquisitions, schedule = {"Camera": settings}, [(settings, 1.0)]
    plan = ZStackPlan(0.0, 2.0, 2.0)
    cost = stack_cost(microscope, plan, acquisitions, schedule, 0.12)
    stack = record_zstack(microscope, plan, acquisitions, schedule, 0.12)
    context = replace(_stack_context(), hilo_lut=True)
    assert zstack_metadata(microscope, acquisitions, stack, cost, context)["image_png_lut"].startswith("Hi/Lo")


def test_display_chosen_in_results_is_added_without_changing_the_acquired_values():
    """A frame's metadata is made when it is acquired; the Results tab's display levels and LUT
    are filled in at download and change nothing else."""
    microscope = VirtualMicroscope(seed=0)
    acquired, _ = _metadata(microscope, {"Camera": _laser()})
    shown = with_display(acquired, {"Camera": (200.0, 900.0)}, hilo_lut=True)
    assert shown["channels"]["Camera"]["display_black_white_adu"] == [200.0, 900.0]
    assert shown["image_png_lut"].startswith("Hi/Lo")
    assert acquired["channels"]["Camera"]["display_black_white_adu"] == [110.0, 5000.0]  # the original is untouched
    unchanged = {k: v for k, v in shown["channels"]["Camera"].items() if k != "display_black_white_adu"}
    assert unchanged == {k: v for k, v in acquired["channels"]["Camera"].items() if k != "display_black_white_adu"}
    assert "image_png_shows" not in shown
    solo = with_display(acquired, {"Camera": (200.0, 900.0)}, hilo_lut=False, shows="Frame 1 · GFP alone")
    assert solo["image_png_shows"] == "Frame 1 · GFP alone"  # B4: a channel shown alone is saved as shown
    assert "image_png_shows;Frame 1 · GFP alone" in metadata_csv(solo).decode("cp1252")
