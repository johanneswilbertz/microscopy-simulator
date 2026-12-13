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
from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope
from microscope_sim.optics import field_of_view_um
from microscope_sim.snapshot import (
    SnapshotContext, png_with_scale_bar, snapshot_filename, snapshot_metadata, snapshot_zip, tiff_bytes, tiff_name,
)

CELLS = "Fixed cells (DAPI, EGFP, mCherry)"
CREATED = "2026-12-13T14:05:09"
AXIO_63X = "63x / 1.40 Oil, WD 0.19 mm"


def _laser(**changes):
    return replace(AcquisitionSettings(CELLS, "40x / 0.75 Dry", 1.5, 0.8, 120.0), **changes)


def _led(**changes):
    return replace(AcquisitionSettings(CELLS, AXIO_63X, 0.0, (), 50.0, filter_cube_name=presets.SET_90_HE.name,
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


def test_led_metadata_on_the_axioobserver():
    microscope = VirtualMicroscope(seed=0)
    metadata, _ = _metadata(microscope, {"Camera": _led()})
    light = metadata["channels"]["Camera"]["light"]
    assert metadata["microscope"] == "Zeiss AxioObserver Z1"
    assert metadata["camera"]["name"] == "Hamamatsu ORCA-Flash4.0 LT"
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
    assert sorted(archive.namelist()) == ["DAPI.tif", "GFP.tif", "image.png", "metadata.json"]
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
