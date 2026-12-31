"""Snapshot and Z-stack export: the picture on screen, the raw camera data and every setting, in one ZIP.

A snapshot holds three kinds of files, because they answer different questions:

- `image.png`: the picture as displayed (contrast stretched, false colors, scale bar). It is
  for looking and for reports, NOT for measuring: its 8-bit values depend on the display
  black/white levels, and saturated-looking pixels may only be clipped by the display.
- one 16-bit TIFF per channel (`<channel>.tif`): the camera values in ADU, exactly as
  digitized (offset included, nothing stretched). Its pixel size at the sample is stored the
  way ImageJ / Fiji reads it, so their measurements and scale bars come out in micrometers.
- `metadata.json`: the microscope, objective, light, camera and position that made the
  frames, and what the frames show (brightest pixel, saturation, bleaching, light dose).
- `metadata.csv`: the same values as a two-column table (setting; value) that opens in
  Excel: units in the setting name, channel settings prefixed with the channel
  ("GFP: exposure_ms"). JSON is for scripts, CSV for students.

A recorded Z-stack is exported the same way, with one multi-page TIFF per channel that
ImageJ / Fiji opens as a calibrated stack (pixel size and Z step), the Results picture as
shown, and the stack's plan and cost in the metadata. A time-lapse (T1) likewise: one multi-page
TIFF per channel that ImageJ / Fiji opens as a time series with its frame interval.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import __version__
from .camera import is_saturated
from .display import HILO_COLORS, HILO_SAFE, hilo_colors
from .microscope import AcquisitionSettings, PhototoxicityStatus, VirtualMicroscope
from .optics import field_of_view_um
from .photon_budget import per_line
from .presets import CAMERA_GAIN_MODES, DIC_POSITION, IMAGE_SIZE_PX, OBJECTIVE_TYPICAL_VALUES, OBJECTIVES, Camera
from .timelapse import TimeLapse, TimeLapseCost
from .zstack import ZStack, ZStackCost

# Version of the metadata's layout (its keys, not their values): raise it whenever a key is added, removed or
# renamed, so scripts that read metadata.json can tell. tests/metadata_schema.json holds every key of this
# version and the test fails until both are updated. 2: `typical_values` lists replace the `*_verified` flags. 3: time-lapse metadata (T1).
# 4: the camera's gain mode and its typical values (G1).
METADATA_SCHEMA_VERSION = 4


@dataclass(frozen=True)
class SnapshotContext:
    """What the app knows about the moment of the snapshot besides each frame's settings."""

    created: str  # local date and time, ISO 8601
    multi_channel: bool
    excitation_mode: str  # how the channels were excited (multi-channel only)
    time_per_image_s: float  # one full (multi-channel) image
    shutter_open: bool  # False: the frames are dark frames (no light on the sample)
    photobleaching_on: bool
    preview_names: tuple[str, ...] = ()  # frames shown as a quick preview (approximate optics)
    phototoxicity: PhototoxicityStatus | None = None  # live cells only
    hilo_lut: bool | str = False  # image.png's Hi/Lo LUT: a display.HILO_* choice (True = red / blue)


def png_lut_info(hilo_lut) -> str:
    """How image.png's colors were made: the Hi/Lo LUT paints saturated pixels red (or magenta) and
    pixels at or below the camera offset blue (or cyan); raw data and TIFFs are unchanged, the LUT is a
    display choice only. `hilo_lut`: a display.HILO_* choice, or True / False for red / blue or none."""
    colors = hilo_colors(hilo_lut)
    if colors is None:
        return "Normal (no Hi/Lo colors)"
    hi, lo = ("magenta", "cyan") if colors == HILO_COLORS[HILO_SAFE] else ("red", "blue")
    return f"Hi/Lo: {hi} = saturated, {lo} = no signal (at or below the camera offset)"


def _lines(values: dict[float, float], digits: int = 4) -> dict[str, float]:
    """{488.0: 1.234567} -> {"488 nm": 1.235}: JSON keys must be text."""
    return {f"{nm:.0f} nm": float(f"{v:.{digits}g}") for nm, v in sorted(values.items())}


def frame_pixel_size_um(settings: AcquisitionSettings, camera: Camera, frame_adu: np.ndarray) -> float:
    """Pixel size at the sample of a recorded frame: field of view / pixels across.

    FOV = N_pixels * p_camera / M (independent of binning); binning 2x2 halves the
    pixels across, so it doubles the pixel size.
    """
    magnification = OBJECTIVES[settings.objective_name].magnification
    return field_of_view_um(IMAGE_SIZE_PX, camera.pixel_size_um, magnification) / frame_adu.shape[1]


def _objective_info(microscope: VirtualMicroscope, settings: AcquisitionSettings) -> dict:
    objective = OBJECTIVES[settings.objective_name]
    return {
        "name": objective.name,
        "magnification": objective.magnification,
        "numerical_aperture": objective.numerical_aperture,
        "immersion_designed_for": objective.immersion.name,
        "immersion_applied": settings.immersion_name or objective.immersion.name,
        "working_distance_mm": objective.working_distance_mm,
        "phase_ring": objective.phase_ring,
        "usable_numerical_aperture": round(microscope.effective_numerical_aperture(settings), 3),
        "spherical_aberration_waves_rms": round(microscope.rms_aberration_waves(settings), 2),
        "usable_numerical_aperture_in_sample": round(microscope.usable_numerical_aperture(settings), 3),
        "focal_shift_per_travel": round(microscope.axial_scale(settings), 4),
        "depth_spherical_aberration_waves_rms": round(microscope.depth_aberration_waves(settings), 2),
        "typical_values": list(OBJECTIVE_TYPICAL_VALUES.get(objective.name, ())),
    }


def _camera_info(camera: Camera, point_scan: bool) -> dict:
    """The camera (on the point scan its detector chain described as one) and its gain mode (G1; None on the
    point scan, whose detector has its own gain)."""
    mode = None if point_scan else CAMERA_GAIN_MODES[camera.gain_mode]
    return {
        "name": camera.name,
        "sensor_pixel_size_um": camera.pixel_size_um,
        "peak_quantum_efficiency": camera.quantum_efficiency,
        "read_noise_e_rms": camera.read_noise_e,
        "full_well_e": camera.full_well_e,
        "gain_e_per_adu": camera.gain_e_per_adu,
        "offset_adu": camera.offset_adu,
        "bit_depth": camera.bit_depth,
        "saturated_from_adu": camera.saturated_from_adu,
        "gain_mode": None if point_scan else camera.gain_mode,
        "typical_values": [] if mode is None or mode.verified else ["gain_e_per_adu", "read_noise_e_rms", "bit_depth"],
    }


def light_source_info(microscope: VirtualMicroscope, settings: AcquisitionSettings) -> dict:
    """The light that made one frame: transmitted lamp and condenser, LEDs or lasers."""
    if settings.transmitted:
        info = {"type": "Transmitted-light lamp", "lamp_percent": settings.lamp_percent,
                "condenser": settings.condenser, "condenser_aperture_na": settings.condenser_na}
        if settings.condenser == DIC_POSITION:
            info["dic_bias_nm"] = settings.dic_bias_nm
        return info
    source = settings.model.led_source
    if source is not None:
        info = {"type": f"LED ({source.name})",
                "intensity_percent": _lines(per_line(settings.leds_on_nm, settings.led_intensity_percent))}
    else:
        info = {"type": "Lasers", "power_mw": _lines(per_line(settings.lasers_on_nm, settings.laser_power_mw))}
    info["filter_cube"] = settings.filter_cube_name
    info["irradiance_w_per_cm2"] = _lines(microscope.irradiance_w_per_cm2(settings), 3)
    if settings.model.modality != "widefield":  # the pinhole each visible dye's PSF used (its detected color)
        pinhole_um = microscope.pinhole_um(settings)
        info["pinhole_um"] = None if pinhole_um is None else round(pinhole_um, 2)
        info["pinhole_au"] = {dye: None if pinhole_um is None else round(microscope.pinhole_au(settings, dye), 3)
                              for dye in microscope.visible_dyes(settings)}
    if settings.point_scan:
        info["power_at_sample"] = True
        info["peak_excited_fraction"] = {dye: float(f"{f:.3g}")
                                         for dye, f in microscope.peak_excited_fraction(settings).items()}
        info["saturated_signal_fraction"] = {dye: round(microscope.saturation_fraction(settings, dye), 3)
                                             for dye in info["peak_excited_fraction"]}
    return info


def _channel_info(
    microscope: VirtualMicroscope, name: str, settings: AcquisitionSettings, frame_adu: np.ndarray,
    limits_adu: tuple[float, float], context: SnapshotContext,
) -> dict:
    """One frame: its light, exposure and what it shows (display levels are for image.png only)."""
    camera = microscope.camera_for(settings)
    info = {
        "file": tiff_name(name),
        "light": light_source_info(microscope, settings),
        "exposure_ms": settings.exposure_ms,
        "binning": settings.binning,
        "pixels": [int(frame_adu.shape[1]), int(frame_adu.shape[0])],
        "pixel_size_at_sample_um": round(frame_pixel_size_um(settings, camera, frame_adu), 5),
        "brightest_pixel_adu": int(frame_adu.max()),
        "saturated_percent": round(100.0 * float(np.mean(is_saturated(frame_adu, camera))), 3),
        "display_black_white_adu": [round(float(v), 1) for v in limits_adu],
        "quick_preview": name in context.preview_names,
    }
    if not settings.transmitted:
        info["photons_per_molecule"] = {dye: float(f"{n:.3g}") for dye, n in microscope.dye_photons(settings).items()}
        info["fluorescence_remaining_percent"] = {
            dye: round(100.0 * r, 1) for dye, r in microscope.fluorescence_remaining(settings).items()}
    return info


def _phototoxicity_info(status: PhototoxicityStatus | None) -> dict | None:
    if status is None:
        return None
    return {
        "dose_rate_j_per_cm2_s_488nm_equivalent": float(f"{status.dose_rate_j_per_cm2_s:.3g}"),
        "max_dose_j_per_cm2_488nm_equivalent": round(status.max_dose_j_per_cm2, 1),
        "cells_in_view": status.cells_in_view,
        "fragmenting_cells": status.fragmenting_cells,
        "blebbing_cells": status.blebbing_cells,
    }


def _scan_info(settings: AcquisitionSettings) -> dict:
    """The point scan's settings shared by every channel (typical values listed; C1a, C1b). In photon
    counting the gain and offset do not apply (None) and the counter's dead time is given."""
    scan, head = settings.scan, settings.model.scan_head
    detector = head.detector(scan.detector_name)
    counting = scan.photon_counting
    return {
        "type": "point scan", "scan_head": head.name,
        "scan_direction": "bidirectional" if scan.bidirectional else "unidirectional", "zoom": scan.zoom,
        "pixel_dwell_us": scan.pixel_dwell_us, "line_averaging": scan.averaging,
        "frame_time_ms": round(scan.frame_time_ms, 2), "pinhole_au_setting": scan.pinhole_au,
        "detection_mode": "photon counting (counts summed over averaging)" if counting else "analog (mean)",
        "detector": detector.name, "detector_gain_v": None if counting else scan.gain_v,
        "detector_offset_percent": None if counting else scan.offset_percent,
        "dead_time_ns": detector.dead_time_ns if counting else None, "bit_depth": scan.bits, "detector_peak_qe": detector.quantum_efficiency,
        "excess_noise_factor": detector.excess_noise_factor, "emission_transmission": head.emission_transmission,
        "typical_values": _typical(
            (not detector.verified, ("detector_peak_qe", "excess_noise_factor", "dead_time_ns")),
            (not head.losses_verified, ("emission_transmission",))),
    }


def _typical(*groups: tuple[bool, tuple[str, ...]]) -> list[str]:
    """Names of the values that are typical (datasheet or literature), not measured on the lab's instrument."""
    return [name for typical, names in groups if typical for name in names]


def _modality_info(settings: AcquisitionSettings) -> dict:
    """How the images were formed: widefield, the spinning disk's unit or the point scan (typical values listed)."""
    if settings.point_scan:
        return _scan_info(settings)
    unit = settings.model.disk_unit
    if unit is None:
        return {"type": "widefield"}
    return {
        "type": "spinning disk", "unit": unit.name,
        "pinhole_um": unit.disk.pinhole_um, "pinhole_pitch_um": unit.disk.pitch_um,
        "fill_factor": round(unit.disk.fill_factor, 5), "lit_field_mm": list(unit.field_mm),
        "excitation_throughput": unit.excitation_throughput, "emission_transmission": unit.emission_transmission,
        "typical_values": _typical((not unit.disk.pitch_verified, ("pinhole_pitch_um", "fill_factor")),
                                   (not unit.losses_verified, ("excitation_throughput", "emission_transmission"))),
    }


def _setup_info(microscope: VirtualMicroscope, first: AcquisitionSettings, kind: str, created: str) -> dict:
    """What every export shares: format, app version, specimen, microscope, objective, camera, field."""
    camera = microscope.camera_for(first)
    magnification = OBJECTIVES[first.objective_name].magnification
    return {
        "format": f"microscope-sim {kind}", "schema_version": METADATA_SCHEMA_VERSION,
        "app_version": __version__, "created": created,
        "specimen": first.specimen_name,
        "microscope": first.microscope_name,
        "modality": _modality_info(first),
        "objective": _objective_info(microscope, first),
        "camera": _camera_info(camera, first.point_scan),
        "field_of_view_um": round(field_of_view_um(IMAGE_SIZE_PX, camera.pixel_size_um, magnification), 2),
    }


def snapshot_metadata(
    microscope: VirtualMicroscope, acquisitions: dict[str, AcquisitionSettings], frames_adu: dict[str, np.ndarray],
    display_limits: dict[str, tuple[float, float]], context: SnapshotContext,
) -> dict:
    """Every setting and readout of the frames on screen, as JSON-ready plain data."""
    first = next(iter(acquisitions.values()))
    return {
        **_setup_info(microscope, first, "snapshot", context.created),
        "position": {
            "stage_xy_um": [round(v, 2) for v in first.stage_xy_um],
            "focus_um": round(first.focus_um, 3),
            "focal_plane_above_coverslip_um": round(microscope.focal_plane_um(first), 3),
            "lens_coverslip_gap_um": round(microscope.lens_gap_um(first), 1),
        },
        "acquisition": {
            "mode": "Multi-channel" if context.multi_channel else "Single channel",
            "illumination": first.illumination,
            "excitation_mode": context.excitation_mode if context.multi_channel else None,
            "time_per_image_s": round(context.time_per_image_s, 4),
            "shutter": "open (live)" if context.shutter_open else "closed (dark frames: camera noise only)",
            "photobleaching_simulated": context.photobleaching_on,
        },
        "channels": {name: _channel_info(microscope, name, acquisitions[name], adu, display_limits[name], context)
                     for name, adu in frames_adu.items()},
        "live_cells": _phototoxicity_info(context.phototoxicity),
        "image_png_lut": png_lut_info(context.hilo_lut),
    }


def with_display(
    metadata: dict, display_limits: dict[str, tuple[float, float]], hilo_lut: bool | str, shows: str | None = None,
) -> dict:
    """A copy of a frame's metadata with the display used for image.png at download time.

    The metadata is made when the frame is acquired (dye left, photons and dose are those of that
    moment); the display levels and LUT are chosen later in the Results tab and only shape image.png.
    `shows`: what image.png shows, e.g. "Frame 2 · focus +1.50 µm · GFP alone" (one channel shown
    alone, in grey, B4); the raw TIFFs always hold every channel.
    """
    channels = {name: {**info, "display_black_white_adu": [round(float(v), 1) for v in display_limits[name]]}
                for name, info in metadata["channels"].items()}
    shown = {} if shows is None else {"image_png_shows": shows}
    return {**metadata, "channels": channels, "image_png_lut": png_lut_info(hilo_lut), **shown}


def tiff_name(channel_name: str) -> str:
    """A safe file name for a channel's TIFF: "Cy5 / far red" -> "Cy5_far_red.tif"."""
    return re.sub(r"[^A-Za-z0-9.-]+", "_", channel_name).strip("_") + ".tif"


def tiff_bytes(frame_adu: np.ndarray, pixel_size_um: float) -> bytes:
    """A 16-bit grayscale TIFF of the raw ADU values, calibrated for ImageJ / Fiji.

    ImageJ reads the unit from its ImageDescription header ("unit=micron") and the
    pixel size from XResolution / YResolution (pixels per unit).
    """
    image = Image.fromarray(np.ascontiguousarray(frame_adu, dtype=np.uint16))
    pixels_per_um = 1.0 / pixel_size_um
    buffer = io.BytesIO()
    image.save(buffer, format="TIFF", tiffinfo={
        270: "ImageJ=1.54f\nunit=micron\n", 282: pixels_per_um, 283: pixels_per_um, 296: 1,
    })
    return buffer.getvalue()


def _label_mask(label: str) -> Image.Image:
    """The label as a white-on-black mask, in Pillow's built-in bitmap font shown 2x (the same
    in the browser, which has no FreeType). Neither default font has a "µ" glyph: "um"."""
    font = ImageFont.load_default_imagefont()
    label = label.replace("µ", "u")
    _, _, right, bottom = font.getbbox(label)
    mask = Image.new("L", (int(right) + 2, int(bottom) + 2))
    ImageDraw.Draw(mask).text((0, 0), label, fill=255, font=font)
    return mask.resize((2 * mask.width, 2 * mask.height), Image.Resampling.NEAREST)


def png_with_scale_bar(rgb: np.ndarray, bar_um: float, field_of_view_um: float, label: str) -> bytes:
    """The displayed picture as PNG, with a white scale bar and its length at the bottom right
    (outlined in black, so both stay readable over bright structures)."""
    image = Image.fromarray(rgb)
    width_px, height_px = image.size
    bar_px = max(1, round(width_px * bar_um / field_of_view_um))
    margin_px, thick_px = width_px // 32, max(2, width_px // 128)
    x1, y1 = width_px - margin_px, height_px - margin_px
    draw = ImageDraw.Draw(image)
    draw.rectangle([x1 - bar_px - 1, y1 - thick_px - 1, x1 + 1, y1 + 1], fill=(0, 0, 0))
    draw.rectangle([x1 - bar_px, y1 - thick_px, x1, y1], fill=(255, 255, 255))
    mask = _label_mask(label)
    x, y = round(x1 - bar_px / 2 - mask.width / 2), y1 - thick_px - mask.height - 3
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        image.paste((0, 0, 0), (x + dx, y + dy), mask)
    image.paste((255, 255, 255), (x, y), mask)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _csv_text(value) -> str:
    """One cell: numbers as Python writes them, lists joined by ' / ', None empty."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (list, tuple)):
        return " / ".join(_csv_text(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _csv_rows(value, path: tuple[str, ...]) -> list[tuple[str, str]]:
    """(setting, value) rows of nested metadata, keys joined by ': '. The "channels"
    level is left out, so channel rows start with the channel name ("GFP: exposure_ms")."""
    if not isinstance(value, dict):
        return [(": ".join(path), _csv_text(value))]
    rows = []
    for key, item in value.items():
        rows += _csv_rows(item, path if (not path and key == "channels") else (*path, str(key)))
    return rows


def metadata_csv(metadata: dict) -> bytes:
    """The metadata as a two-column table for Excel. Semicolon-separated with a `sep=;` first
    line, which Excel follows in any language setting (French Excel reads ',' as the decimal
    mark). Encoded for Windows Excel (cp1252; the metadata is plain text)."""
    buffer = io.StringIO()
    buffer.write("sep=;\r\n")
    writer = csv.writer(buffer, delimiter=";", lineterminator="\r\n")
    writer.writerow(["setting", "value"])
    writer.writerows(_csv_rows(metadata, ()))
    return buffer.getvalue().encode("cp1252", errors="replace")


def snapshot_zip(png: bytes, frames_adu: dict[str, np.ndarray], metadata: dict) -> bytes:
    """One ZIP: image.png, one raw TIFF per channel, metadata.json and metadata.csv."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("image.png", png)
        for name, adu in frames_adu.items():
            channel = metadata["channels"][name]
            archive.writestr(channel["file"], tiff_bytes(adu, channel["pixel_size_at_sample_um"]))
        archive.writestr("metadata.json", json.dumps(metadata, indent=2, ensure_ascii=False))
        archive.writestr("metadata.csv", metadata_csv(metadata))
    return buffer.getvalue()


def snapshot_filename(specimen_name: str, created: str, kind: str = "snapshot") -> str:
    """e.g. "snapshot_HeLa_cells_2026-12-13_1405.zip" (created: ISO date and time; kind: "zstack" for stacks)."""
    stamp = created[:16].replace("T", "_").replace(":", "")
    return f"{kind}_{re.sub(r'[^A-Za-z0-9-]+', '_', specimen_name).strip('_')}_{stamp}.zip"


@dataclass(frozen=True)
class StackContext:
    """What the app kept with a recorded stack besides its frames and plan."""

    created: str  # export date and time, ISO 8601
    multi_channel: bool
    excitation_mode: str
    photobleaching_on: bool
    fluorescence_remaining_after: dict[str, float]  # fraction per dye after the stack
    view: str  # what image.png shows, e.g. "Plane 12 of 40 (focus +1.20 um)"
    hilo_lut: bool | str = False  # image.png's Hi/Lo LUT: a display.HILO_* choice (True = red / blue)


def stack_tiff_name(channel_name: str) -> str:
    """"GFP" -> "GFP_stack.tif"."""
    return tiff_name(channel_name).removesuffix(".tif") + "_stack.tif"


def stack_tiff_bytes(frames_adu: np.ndarray, pixel_size_um: float, z_step_um: float) -> bytes:
    """A multi-page 16-bit TIFF (bottom plane first) that ImageJ / Fiji opens as a Z-stack.

    ImageJ reads the plane count ("images", "slices"), the unit and the Z spacing
    from its ImageDescription header, and the pixel size from X/YResolution.
    """
    n_planes = frames_adu.shape[0]
    pages = [Image.fromarray(np.ascontiguousarray(plane, dtype=np.uint16)) for plane in frames_adu]
    description = (f"ImageJ=1.54f\nimages={n_planes}\nslices={n_planes}\nunit=micron\n"
                   f"spacing={z_step_um:g}\nloop=false\n")
    pixels_per_um = 1.0 / pixel_size_um
    buffer = io.BytesIO()
    pages[0].save(buffer, format="TIFF", save_all=True, append_images=pages[1:], tiffinfo={
        270: description, 282: pixels_per_um, 283: pixels_per_um, 296: 1,
    })
    return buffer.getvalue()


def timelapse_tiff_name(channel_name: str) -> str:
    """"GFP" -> "GFP_timelapse.tif"."""
    return tiff_name(channel_name).removesuffix(".tif") + "_timelapse.tif"


def timelapse_tiff_bytes(frames_adu: np.ndarray, pixel_size_um: float, interval_s: float) -> bytes:
    """A multi-page 16-bit TIFF (first frame first) that ImageJ / Fiji opens as a time series: it reads
    the frame count ("images", "frames"), the frame interval ("finterval", seconds) and the unit from
    its ImageDescription header, and the pixel size from X/YResolution."""
    n_frames = frames_adu.shape[0]
    pages = [Image.fromarray(np.ascontiguousarray(frame, dtype=np.uint16)) for frame in frames_adu]
    description = (f"ImageJ=1.54f\nimages={n_frames}\nframes={n_frames}\nunit=micron\n"
                   f"finterval={interval_s:g}\ntunit=sec\nloop=false\n")
    pixels_per_um = 1.0 / pixel_size_um
    buffer = io.BytesIO()
    pages[0].save(buffer, format="TIFF", save_all=True, append_images=pages[1:], tiffinfo={
        270: description, 282: pixels_per_um, 283: pixels_per_um, 296: 1,
    })
    return buffer.getvalue()


def _stack_channel_info(
    microscope: VirtualMicroscope, name: str, settings: AcquisitionSettings, frames_adu: np.ndarray,
    pixel_size_um: float, file_name: str | None = None,
) -> dict:
    """One channel of a stack or time-lapse: its light and exposure, and the brightest / saturated
    pixels of all frames."""
    camera = microscope.camera_for(settings)
    return {
        "file": file_name or stack_tiff_name(name),
        "light": light_source_info(microscope, settings),
        "exposure_ms": settings.exposure_ms,
        "binning": settings.binning,
        "pixels": [int(frames_adu.shape[2]), int(frames_adu.shape[1])],
        "pixel_size_at_sample_um": round(pixel_size_um, 5),
        "brightest_pixel_adu": int(frames_adu.max()),
        "saturated_percent": round(100.0 * float(np.mean(is_saturated(frames_adu, camera))), 3),
    }


def zstack_metadata(
    microscope: VirtualMicroscope, acquisitions: dict[str, AcquisitionSettings], stack: ZStack, cost: ZStackCost,
    context: StackContext,
) -> dict:
    """A recorded stack's settings, plan and cost as JSON-ready plain data.

    The Z step and the Nyquist step are focus-drive travel (as in a real microscope's
    file). With a refractive-index mismatch the focal plane moves step x axial_scale in
    the sample: the `_in_sample_um` values compare the two in the sample.
    """
    first = next(iter(acquisitions.values()))
    axial_scale = microscope.axial_scale(first)
    return {
        **_setup_info(microscope, first, "Z-stack", context.created),
        "stage_xy_um": [round(v, 2) for v in first.stage_xy_um],
        "zstack": {
            "planes": len(stack.planes_um),
            "focus_positions_um": [round(float(z), 3) for z in stack.planes_um],
            "z_step_um": stack.z_step_um,
            "axial_scale": round(axial_scale, 4),
            "z_step_in_sample_um": round(stack.z_step_um * axial_scale, 4),
            "nyquist_step_um": round(cost.nyquist_step_um, 3),
            "nyquist_step_in_sample_um": round(cost.nyquist_step_um * axial_scale, 3),
            "undersampled": cost.undersampled,
            "duration_s": round(stack.duration_s, 2),
            "light_on_s": round(cost.light_on_s, 2),
            "mode": "Multi-channel" if context.multi_channel else "Single channel",
            "illumination": first.illumination,
            "excitation_mode": context.excitation_mode if context.multi_channel else None,
            "shutter": "open" if stack.shutter_open else "closed (dark frames: camera noise only)",
            "photobleaching_simulated": context.photobleaching_on,
            "fluorescence_remaining_after_percent": {
                dye: round(100.0 * r, 1) for dye, r in context.fluorescence_remaining_after.items()},
            "light_dose_added_j_per_cm2_488nm_equivalent": (
                None if cost.dose_j_per_cm2 is None else round(cost.dose_j_per_cm2, 2)),
        },
        "image_png_shows": context.view,
        "image_png_lut": png_lut_info(context.hilo_lut),
        "channels": {name: _stack_channel_info(microscope, name, acquisitions[name], adu, stack.pixel_size_um)
                     for name, adu in stack.frames_adu.items()},
    }


def _series_zip(png: bytes, tiffs, metadata: dict) -> bytes:
    """One ZIP: image.png, one multi-page TIFF per channel (`tiffs`: (name, function giving its bytes)),
    metadata.json and metadata.csv. The TIFFs are stored uncompressed: camera noise barely compresses,
    and deflating tens of megabytes would take seconds in the browser."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("image.png", png)
        for name, make_tiff in tiffs:
            data = make_tiff()
            archive.writestr(metadata["channels"][name]["file"], data, compress_type=zipfile.ZIP_STORED)
            del data  # one channel's TIFF in memory at a time
        archive.writestr("metadata.json", json.dumps(metadata, indent=2, ensure_ascii=False))
        archive.writestr("metadata.csv", metadata_csv(metadata))
    return buffer.getvalue()


def zstack_zip(png: bytes, stack: ZStack, metadata: dict) -> bytes:
    """A stack's ZIP (_series_zip), one Z-stack TIFF per channel."""
    return _series_zip(png, [
        (name, lambda frames=frames: stack_tiff_bytes(frames, stack.pixel_size_um, stack.z_step_um))
        for name, frames in stack.frames_adu.items()], metadata)


def timelapse_metadata(
    microscope: VirtualMicroscope, acquisitions: dict[str, AcquisitionSettings], series: TimeLapse,
    cost: TimeLapseCost, context: StackContext,
) -> dict:
    """A recorded time-lapse's settings, timing and cost as JSON-ready plain data. `recorded_in_s` is
    the wall-clock time the recording took: longer than the duration means slower than real time
    (each frame still shows the sample at its own time)."""
    first = next(iter(acquisitions.values()))
    return {
        **_setup_info(microscope, first, "Time-lapse", context.created),
        "stage_xy_um": [round(v, 2) for v in first.stage_xy_um],
        "timelapse": {
            "frames": len(series.times_s),
            "interval_s": round(series.interval_s, 4),
            "frame_times_s": [round(float(t), 4) for t in series.times_s],
            "focus_um": round(series.focus_um, 3),
            "duration_s": round(series.duration_s, 2),
            "recorded_in_s": round(series.wall_s, 2),
            "light_on_s": round(cost.light_on_s, 2),
            "light_between_frames": "off (on only during the exposures)",
            "mode": "Multi-channel" if context.multi_channel else "Single channel",
            "illumination": first.illumination,
            "excitation_mode": context.excitation_mode if context.multi_channel else None,
            "shutter": "open" if series.shutter_open else "closed (dark frames: camera noise only)",
            "photobleaching_simulated": context.photobleaching_on,
            "fluorescence_remaining_after_percent": {
                dye: round(100.0 * r, 1) for dye, r in context.fluorescence_remaining_after.items()},
            "light_dose_added_j_per_cm2_488nm_equivalent": (
                None if cost.dose_j_per_cm2 is None else round(cost.dose_j_per_cm2, 2)),
        },
        "image_png_shows": context.view,
        "image_png_lut": png_lut_info(context.hilo_lut),
        "channels": {name: _stack_channel_info(microscope, name, acquisitions[name], adu, series.pixel_size_um,
                                               timelapse_tiff_name(name))
                     for name, adu in series.frames_adu.items()},
    }


def timelapse_zip(png: bytes, series: TimeLapse, metadata: dict) -> bytes:
    """A time-lapse's ZIP (_series_zip), one time-series TIFF per channel."""
    return _series_zip(png, [
        (name, lambda frames=frames: timelapse_tiff_bytes(frames, series.pixel_size_um, series.interval_s))
        for name, frames in series.frames_adu.items()], metadata)
