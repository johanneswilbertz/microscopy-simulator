"""Contract of metadata.json: its keys belong to one schema version.

Scripts that read the exported metadata rely on its keys. This test collects every key path of the
metadata of a frame, of a Z-stack and of a time-lapse, over the cases that add their own keys (lasers, LEDs, transmitted
light, multi-channel, live cells, spinning disk, point scan analog and photon counting, the Results
display). They must equal the list stored for the current `METADATA_SCHEMA_VERSION` in
tests/metadata_schema.json. After adding, removing or renaming a key: raise the version in snapshot.py,
then rewrite the list with

    .venv\\Scripts\\python tests/test_metadata_schema.py
"""

import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from microscope_sim import presets
from microscope_sim.channels import SEQUENTIAL, ChannelSetting, channel_acquisitions
from microscope_sim.microscope import AcquisitionSettings, PhototoxicityStatus, ScanSettings, VirtualMicroscope
from microscope_sim.snapshot import (
    METADATA_SCHEMA_VERSION, SnapshotContext, StackContext, snapshot_metadata, timelapse_metadata, with_display,
    zstack_metadata,
)
from microscope_sim.timelapse import TimeLapsePlan, record_timelapse, timelapse_cost
from microscope_sim.zstack import ZStackPlan, record_zstack, stack_cost

SCHEMA_PATH = Path(__file__).with_name("metadata_schema.json")
CELLS = "Fixed cells (DAPI, EGFP, mCherry)"
LIVE = "Live cells (Hoechst, EGFP, mito-mCherry)"
CREATED = "2026-12-24T10:00:00"
NAME = re.compile(r"[a-z][a-z0-9_]*$")  # a fixed key; any other (a channel, dye or laser line) is data


def key_paths(value, path: str = "") -> set[str]:
    """Every key path of a JSON value: data keys (channel names, dyes, "488 nm") become "*"."""
    if isinstance(value, dict):
        paths = set()
        for key, item in value.items():
            child = f"{path}.{key if NAME.match(key) else '*'}".lstrip(".")
            paths |= {child} | key_paths(item, child)
        return paths
    if isinstance(value, list):
        return set().union(*(key_paths(item, f"{path}[]") for item in value)) if value else set()
    return set()


def _laser(**changes):
    return replace(AcquisitionSettings(CELLS, "40x / 0.75 Dry", 1.5, 0.8, 120.0), **changes)


def _frame_cases():
    """(acquisitions, context) pairs that between them use every key of a frame's metadata."""
    led = AcquisitionSettings(CELLS, "63x / 1.40 Oil", 0.0, (), 50.0, filter_cube_name=presets.SET_90_HE.name,
                              microscope_name=presets.LED_MICROSCOPE, lasers_on_nm=(), leds_on_nm=(470.0,),
                              led_intensity_percent=(30.0,))
    scan = AcquisitionSettings(CELLS, "63x / 1.40 Oil", 3.0, (0.002,), 100.0, lasers_on_nm=(488.0,),
                               filter_cube_name=presets.SCAN_WINDOW_PATHS["GFP"].name,
                               microscope_name=presets.LSCM_MICROSCOPE)
    channels = [ChannelSetting("DAPI", 0.5, 50.0), ChannelSetting("GFP", 1.0, 100.0)]
    plain = SnapshotContext(CREATED, False, SEQUENTIAL, 0.12, True, False)
    stressed = PhototoxicityStatus(12, 0.5, 3.0, 20.0, 1, 0)
    return [
        ({"Camera": _laser()}, plain),
        (channel_acquisitions(_laser(), channels, SEQUENTIAL), replace(plain, multi_channel=True, preview_names=("GFP",))),
        ({"Camera": led}, plain),
        ({"Camera": _laser(illumination="Transmitted light", condenser=presets.DIC_POSITION, lamp_percent=40.0)}, plain),
        ({"Camera": _laser(specimen_name=LIVE)}, replace(plain, phototoxicity=stressed)),
        ({"Camera": _laser(microscope_name=presets.SPINNING_DISK_MICROSCOPE)}, plain),
        ({"Camera": scan}, plain),
        ({"Camera": replace(scan, scan=ScanSettings(photon_counting=True))}, plain),
    ]


def schema_now() -> dict:
    """The key paths of frame, Z-stack and time-lapse metadata as the code writes them now."""
    microscope = VirtualMicroscope(seed=0)
    frame_paths = set()
    for acquisitions, context in _frame_cases():
        frames = {name: np.full((8, 8), 200, np.uint16) for name in acquisitions}
        limits = {name: (110.0, 5000.0) for name in acquisitions}
        metadata = snapshot_metadata(microscope, acquisitions, frames, limits, context)
        shown = with_display(metadata, limits, hilo_lut=True, shows="Frame 1 · GFP alone")
        frame_paths |= key_paths(json.loads(json.dumps(shown)))
    settings = _laser(objective_name="10x / 0.30 Dry")
    acquisitions, schedule, plan = {"Camera": settings}, [(settings, 1.0)], ZStackPlan(0.0, 2.0, 2.0)
    cost = stack_cost(microscope, plan, acquisitions, schedule, 0.12)
    stack = record_zstack(microscope, plan, acquisitions, schedule, 0.12)
    context = StackContext(CREATED, False, SEQUENTIAL, True, {"EGFP": 0.9}, "Plane 1 of 2 (focus +0.00 um)")
    stack_paths = key_paths(json.loads(json.dumps(zstack_metadata(microscope, acquisitions, stack, cost, context))))
    series_plan = TimeLapsePlan(2, 0.0)
    series_cost = timelapse_cost(microscope, series_plan, schedule, 0.12)
    series = record_timelapse(microscope, series_plan, acquisitions, schedule, 0.12)
    series_paths = key_paths(json.loads(json.dumps(timelapse_metadata(
        microscope, acquisitions, series, series_cost, replace(context, view="Frame 1 of 2 (0.00 s)")))))
    return {"schema_version": METADATA_SCHEMA_VERSION, "frame": sorted(frame_paths), "zstack": sorted(stack_paths),
            "timelapse": sorted(series_paths)}


def test_the_metadata_keys_are_those_of_its_schema_version():
    stored, now = json.loads(SCHEMA_PATH.read_text(encoding="utf-8")), schema_now()
    for kind in ("frame", "zstack", "timelapse"):
        known = set(stored.get(kind, ()))
        added, removed = sorted(set(now[kind]) - known), sorted(known - set(now[kind]))
        assert not (added or removed) and stored["schema_version"] == now["schema_version"], (
            f"{kind} metadata keys changed (added {added}, removed {removed}): raise METADATA_SCHEMA_VERSION "
            f"in snapshot.py (stored {stored['schema_version']}, code {now['schema_version']}) and rewrite "
            "tests/metadata_schema.json with: .venv\\Scripts\\python tests/test_metadata_schema.py")
    assert {"schema_version", "format", "app_version"} <= set(now["frame"]) & set(now["zstack"]) & set(now["timelapse"])


if __name__ == "__main__":
    SCHEMA_PATH.write_text(json.dumps(schema_now(), indent=1) + "\n", encoding="utf-8")
    sys.exit(f"wrote {SCHEMA_PATH.name} for schema version {METADATA_SCHEMA_VERSION}")
