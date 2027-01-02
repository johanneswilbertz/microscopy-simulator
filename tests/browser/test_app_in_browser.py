"""End-to-end tests: the real browser (WebAssembly) version of the app, driven like a student.

Native tests run the engine as 64-bit Python; the browser runs it as 32-bit Pyodide, where
some numpy calls fail that pass natively (e.g. int64 repeat counts). Such a failure is
silent on the page: the image just does not change. These tests load every specimen
and use the main controls in a headless browser; each test also fails if Python in the
browser reported any error (see conftest.no_browser_errors).

The tests share one page and run in file order, like one student session.
Run them with:  .venv\\Scripts\\python -m pytest tests/browser --browser
"""

import io
import json
import re
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest
from PIL import Image

from app_driver import PREVIEW_TEXT
from microscope_sim.display import HILO_OFF, HILO_SAFE, false_color_overlay, to_display_rgb
from microscope_sim import presets
from microscope_sim.didactic_help import (
    DISK_GREYED_OUT_REASONS, DISPLAY_BLEACHING_NOTE, GREYED_OUT_REASONS, HELP, LSCM_GREYED_OUT_REASONS, MEMORY_HEAVY_NOTE,
    PREVIEW_BADGE,
)
from microscope_sim.microscope import CYTOSKELETON, MRNA_CELLS, SPECIMEN_FACTORIES

pytestmark = pytest.mark.browser

PREPARE_S = 300.0  # longest wait for a specimen or objective to be ready in the browser
CHANGE_S = 120.0  # longest wait for a new image after a simple change
QUICK_SPECIMEN = "Fixed cells (DAPI, EGFP, mCherry)"


def _choose(app, label: str, option: str, timeout_s: float = CHANGE_S) -> None:
    """Pick a dropdown option and wait until its image is shown (no wait if already chosen)."""
    before = None if app.selected(label) == option else app.image_signature()
    app.select(label, option)
    app.settle(before, timeout_s, f"{label} = {option}")


def _shows_a_picture(app) -> bool:
    """The live image is not one flat grey level (an empty or failed frame would be)."""
    return float(app.image().std()) > 0.0


def test_the_app_starts_with_a_live_image(app):
    app.settle(None, PREPARE_S, "the first specimen")
    assert _shows_a_picture(app)


@pytest.mark.parametrize("specimen", list(SPECIMEN_FACTORIES))
def test_every_specimen_loads(app, specimen):
    app.tab("Settings")
    _choose(app, "Specimen", specimen, PREPARE_S)
    assert _shows_a_picture(app)


def test_every_objective_gives_an_image(app):
    app.tab("Settings")
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)
    app.tab("Objective")
    first = app.selected("Objective")
    for objective in app.options("Objective"):
        _choose(app, "Objective", objective, PREPARE_S)
        assert _shows_a_picture(app), objective
    _choose(app, "Objective", first, PREPARE_S)


def test_every_filter_cube_gives_an_image(app):
    app.tab("Light")
    first = app.selected("Filter cube")
    assert set(app.options("Filter cube")) == set(presets.FILTER_CUBES)
    for cube in app.options("Filter cube"):
        _choose(app, "Filter cube", cube)
        assert _shows_a_picture(app), cube
    _choose(app, "Filter cube", first)


def test_multi_channel_shows_a_color_overlay(app):
    app.tab("Light")
    before = app.image_signature()
    app.radio("Acquisition", "Multi-channel")
    app.settle(before, PREPARE_S, "multi-channel")
    # A frame asked for by the idle work can arrive just before the merge: wait for the colors.
    app.wait(lambda: app.image().ndim == 3, CHANGE_S, "the color merge")
    picture = app.image()
    assert picture.ndim == 3 and picture.std(axis=-1).max() > 0  # channels in different colors
    before = app.image_signature()
    app.radio("Acquisition", "Single channel")
    app.settle(before, CHANGE_S, "single channel")


def _channel_label(name: str) -> str:
    return HELP["channel_on"].label.format(channel=name, laser_nm=presets.CHANNELS[name].laser_nm)


def test_a_new_specimen_switches_on_its_channels_and_keeps_multi_channel(app):
    """G1: the cytoskeleton starts with Cy5 (its microtubules) instead of mCherry, the fixed cells with
    mCherry again; the specimen change keeps multi-channel mode (only the channel cards restart)."""
    app.tab("Settings")
    _choose(app, "Specimen", CYTOSKELETON, PREPARE_S)
    app.tab("Light")
    before = app.image_signature()
    app.radio("Acquisition", "Multi-channel")
    app.settle(before, PREPARE_S, "multi-channel cytoskeleton")
    assert app.is_checked(_channel_label("Cy5")) and not app.is_checked(_channel_label("mCherry"))
    app.tab("Settings")
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)
    app.tab("Light")
    app.wait(lambda: app.is_checked(_channel_label("mCherry")) and not app.is_checked(_channel_label("Cy5")),
             CHANGE_S, "the fixed cells' channels")
    assert len(app.thumbnails()) >= 3  # still multi-channel: one thumbnail per channel
    before = app.image_signature()
    app.radio("Acquisition", "Single channel")
    app.settle(before, CHANGE_S, "single channel")

def test_transmitted_light_in_every_condenser_position(app):
    before = app.image_signature()
    app.radio("Illumination", "Transmitted light")
    app.settle(before, PREPARE_S, "transmitted light")
    app.tab("Light")
    for position in presets.CONDENSER_POSITIONS:
        _choose(app, "Condenser turret", position, PREPARE_S)
        assert _shows_a_picture(app), position
    _choose(app, "Condenser turret", presets.CONDENSER_POSITIONS[0], PREPARE_S)
    before = app.image_signature()
    app.radio("Illumination", "Fluorescence")
    app.settle(before, CHANGE_S, "fluorescence")


def test_led_microscope_adds_a_transmitted_frame_in_multi_channel(app):
    """B7: on the LED widefield microscope, ticking the transmitted-light frame in multi-channel mode raised
    "give one value per light line that is on" in the browser (any specimen)."""
    app.tab("Settings")
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)
    _choose(app, "Microscope", presets.LED_MICROSCOPE, PREPARE_S)
    app.tab("Light")
    before = app.image_signature()
    app.radio("Acquisition", "Multi-channel")
    app.settle(before, PREPARE_S, "LED multi-channel")
    before = app.image_signature()
    app.checkbox(HELP["transmitted_channel_on"].label, True)
    app.settle(before, PREPARE_S, "the transmitted frame")
    assert _shows_a_picture(app)
    app.checkbox(HELP["transmitted_channel_on"].label, False)
    before = app.image_signature()
    app.radio("Acquisition", "Single channel")
    app.settle(before, CHANGE_S, "single channel")
    app.tab("Settings")
    _choose(app, "Microscope", presets.TEACHING_MICROSCOPE, PREPARE_S)


def test_transmitted_light_is_greyed_out_for_thick_specimens(app):
    """B7: the worm has no transmitted-light model; its reason shows, and goes again for cells."""
    reason = GREYED_OUT_REASONS["illumination"][:40]
    app.tab("Settings")
    _choose(app, "Specimen", "C. elegans, live adult (muscle GFP, nuclear mCherry)", PREPARE_S)
    app.wait(lambda: reason in app.text(), CHANGE_S, "the greyed-out reason for the worm")
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)
    app.wait(lambda: reason not in app.text(), CHANGE_S, "the reason to disappear for the cells")


def test_photobleaching_sets_the_display_range(app):
    """B8: Auto contrast by default; photobleaching on gives Manual with a note, off gives Auto
    again; a new specimen turns photobleaching off and the display back to Auto."""
    bleaching, display = HELP["photobleaching"].label, HELP["display_range"].label
    note = DISPLAY_BLEACHING_NOTE.strip("*")[:40]
    app.tab("Settings")
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)
    assert not app.is_checked(bleaching) and app.selected(display) == "Auto contrast"
    app.checkbox(bleaching, True)
    app.wait(lambda: app.selected(display) == "Manual", CHANGE_S, "Manual display with photobleaching on")
    app.wait(lambda: note in app.text(), CHANGE_S, "the note why the display is Manual")
    app.checkbox(bleaching, False)
    app.wait(lambda: app.selected(display) == "Auto contrast", CHANGE_S, "Auto contrast with photobleaching off")
    assert note not in app.text()
    app.checkbox(bleaching, True)
    app.wait(lambda: app.selected(display) == "Manual", CHANGE_S, "Manual display again")
    _choose(app, "Specimen", "Live cells (Hoechst, EGFP, mito-mCherry)", PREPARE_S)
    app.wait(lambda: app.selected(display) == "Auto contrast", CHANGE_S, "Auto contrast for the new specimen")
    assert not app.is_checked(bleaching)
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)


def _shutter_open(app) -> bool:
    return app.js("control('Shutter', '[role=radio]').find(r=>(r.getAttribute('aria-label')||r.value||"
                  "r.parentElement.innerText).trim()==='Open (live)').getAttribute('aria-checked')") == "true"


def test_a_microscope_change_opens_the_shutter_closed_by_a_time_lapse(app):
    """Issue #155: after a stack or time-lapse the shutter is closed; another microscope starts with the
    live view running again (a specimen change does not open it)."""
    app.tab("Z & time")
    app.checkbox("Acquire as time-lapse", True)
    app.slider_keys("Frames", -list(presets.TIMELAPSE_FRAME_STEPS).index(20))  # 20 -> 5 frames
    app.select("Interval", "As fast as possible")
    app.wait(lambda: "Acquire records a time-lapse: 5 frames" in app.text(), CHANGE_S, "the time-lapse plan")
    app.acquire()
    app.wait(lambda: "Frame 1 of 5" in app.text(), PREPARE_S, "the time-lapse in Results")
    app.wait(lambda: not _shutter_open(app), CHANGE_S, "the shutter closed after recording")
    app.tab("Live")  # the recording showed Results: back to the live image
    app.tab("Z & time")
    app.checkbox("Acquire as time-lapse", False)
    app.select("Interval", "1 s")
    app.slider_keys("Frames", list(presets.TIMELAPSE_FRAME_STEPS).index(20))
    app.tab("Settings")
    app.select("Specimen", "Multi-color beads (sub-resolution)")  # closed: dark frames look alike, no image wait
    app.wait(lambda: app.selected("Specimen").startswith("Multi-color beads"), CHANGE_S, "the new slide")
    time.sleep(3.0)  # a shutter rebuilt by the specimen change would reach the page by now
    assert not _shutter_open(app)  # a new slide keeps the shutter as it was
    app.select("Microscope", presets.LED_MICROSCOPE)
    app.wait(lambda: _shutter_open(app), CHANGE_S, "the shutter open on the other microscope")
    app.settle(None, PREPARE_S, "the live view on the other microscope")
    _choose(app, "Microscope", presets.TEACHING_MICROSCOPE, PREPARE_S)
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)


def test_a_fixed_sample_starts_bright_and_live_cells_start_gentle(app):
    """P10: choosing a specimen sets the start light (fixed cells 0.5 mW, live cells 0.02 mW), and only
    that: an exposure set earlier stays."""
    laser, exposure = HELP["laser_power_mw"].label, HELP["exposure_ms"].label
    app.tab("Settings")
    _choose(app, "Specimen", "Live cells (Hoechst, EGFP, mito-mCherry)", PREPARE_S)
    app.tab("Light")
    app.wait(lambda: app.slider_value(laser) == "0.02", CHANGE_S, "the gentle start light for live cells")
    app.slider_keys(exposure, 1)
    app.wait(lambda: app.slider_value(exposure) == "200", CHANGE_S, "the exposure at 200 ms")
    app.tab("Settings")
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)
    app.tab("Light")
    app.wait(lambda: app.slider_value(laser) == "0.5", CHANGE_S, "the bright start light for fixed cells")
    assert app.slider_value(exposure) == "200"
    app.slider_keys(exposure, -1)
    app.wait(lambda: app.slider_value(exposure) == "100", CHANGE_S, "the exposure back at 100 ms")


def _focal_plane(app) -> str | None:
    """The Details row 'Focal plane in the sample' (what Python imaged), e.g. '+2.1'; read from the
    collapsed Details box's text content (the page text holds only what is shown)."""
    details = app.js("deepAll('details').map(d => d.textContent).join(' ')") or ""
    found = re.search(r"Focal plane in the sample\s*([+\-−]?\d+\.\d) µm", details)
    return found.group(1) if found else None


def test_a_new_specimen_starts_focused_at_the_coverslip(app):
    """U16 step 2: a specimen change moves the focus back to its start (the knobs and the image), not
    the depth the last slide was left at; turning the focus afterwards keeps the specimen (the menus
    cell must not name the focus drive, or each focus step rebuilt the menus with fixed cells)."""
    live = "Live cells (Hoechst, EGFP, mito-mCherry)"
    start_um, start_plane = app.focus_um(), _focal_plane(app)
    assert start_um == 1.5 and start_plane is not None
    app.fine_focus(+5)
    app.wait(lambda: app.focus_um() == 2.75 and _focal_plane(app) not in (None, start_plane), CHANGE_S,
             "the focus 1.25 um deeper")
    app.tab("Settings")
    _choose(app, "Specimen", live, PREPARE_S)
    app.wait(lambda: app.focus_um() == 1.5, CHANGE_S, "the focus back at the start")
    app.fine_focus(+1)  # the knobs go on from the new position, on the same specimen
    app.wait(lambda: app.focus_um() == 1.75, CHANGE_S, "the focus at +1.75 um")
    app.settle(None, CHANGE_S, "the image at +1.75 um")
    assert app.selected("Specimen") == live
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)
    app.wait(lambda: app.focus_um() == 1.5 and _focal_plane(app) == start_plane, CHANGE_S,
             "the image at the start focus")


def _details(app) -> str:
    """The collapsed Details box's text content (the page text holds only what is shown)."""
    return app.js("deepAll('details').map(d => d.textContent).join(' ')") or ""


def _sampling(app, dye: str) -> str | None:
    """A dye's verdict in the Details row 'Pixel against Nyquist', e.g. 'fine enough'."""
    found = re.search(rf"{dye} needs ≤ \d+ nm, (.*?(?:fine enough|detail is lost|no more detail))",
                      " ".join(_details(app).split()))
    return found.group(1) if found else None


def test_details_show_resolution_depth_and_nyquist(app):
    """U8: Details name the Rayleigh resolution, the in-focus depth and the pixel against Nyquist per dye:
    at 40x/0.75 the 162 nm pixel samples EGFP finely enough but DAPI's shorter light too coarsely.
    Read at the start view only, without clicking a tab: switching lenses or tabs here made later tab tests flaky."""
    app.tab("Settings")
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)
    app.wait(lambda: _sampling(app, "EGFP") == "fine enough", CHANGE_S, "the 40x pixel fine enough for EGFP")
    text = _details(app)
    assert all(row in text for row in ("Resolution (Rayleigh, 0.61 λ/NA)", "In-focus depth", "Pixel against Nyquist"))
    assert "EGFP 0.42 µm (522 nm, NA 0.75)" in " ".join(text.split())  # the start lens, 40x / 0.75
    assert (_sampling(app, "DAPI") or "").endswith("too coarse: finer detail is lost")


def _press(app, key: str, code: int) -> None:
    for kind in ("keyDown", "keyUp"):
        app.browser.call("Input.dispatchKeyEvent", type=kind, key=key, code=key, windowsVirtualKeyCode=code)


_CARD_SHOWN = ("(()=>{const h=deepAll('.ms-help.%s')[0]; const c=h&&h.querySelector(':scope > .ms-card');"
               " return !!c && getComputedStyle(c).visibility==='visible'})()")


def test_help_cards_open_from_the_keyboard_and_pin_on_touch(app):
    """U10: a help card opens while its control has the keyboard focus (Tab) and Esc closes it; the touch
    screen's (i) button pins a card open and a second tap closes it; the focus knobs are sliders with their
    position for screen readers. No tab clicks (see test_details_show_resolution_depth_and_nyquist)."""
    fine = "deepAll('[role=slider][aria-label=\"Fine focus\"]')[0]"
    app.wait(lambda: app.js(f"!!{fine}"), CHANGE_S, "the fine focus knob as a slider")
    shown_um = float(app.js(f"{fine}.getAttribute('aria-valuetext')").split()[0])
    assert shown_um == pytest.approx(app.focus_um(), abs=0.01)
    try:
        for _ in range(40):  # Tab through the page until a control with a help card has the focus
            _press(app, "Tab", 9)
            if app.js("deepAll('.ms-help.ms-key').length > 0"):
                break
        app.wait(lambda: app.js(_CARD_SHOWN % "ms-key"), 5, "the card of the focused control")
        _press(app, "Escape", 27)
        app.wait(lambda: not app.js(_CARD_SHOWN % "ms-key"), 5, "the card closed with Esc")
    finally:
        app.js("document.activeElement && document.activeElement.blur()")
    info = "deepAll('.ms-info')[0]"
    app.js(f"{info}.click()")
    app.wait(lambda: app.js(_CARD_SHOWN % "ms-pin"), 5, "the card pinned open")
    assert app.js(f"{info}.getAttribute('aria-expanded')") == "true"
    app.js(f"{info}.click()")
    assert app.js("deepAll('.ms-help.ms-pin').length") == 0


def test_the_header_holds_the_hints_switch_and_the_image_names_its_lens(app):
    """U6: the Didactic hints switch is in the page header, not in a control tab, and turns every help card
    off and on. U7: the line above the live image names the objective and the microscope."""
    hints = HELP["didactic_hints"].label
    app.wait(lambda: "40x / 0.75 Dry · " + presets.TEACHING_MICROSCOPE in app.text(), CHANGE_S, "the lens above the image")
    inside = (f"(()=>{{const s=control({json.dumps(hints)}, 'input[type=checkbox], [role=checkbox], [role=switch]')[0];"
              " const h=deepAll('.ms-tools')[0]; if(!s||!h) return false; const a=s.getBoundingClientRect(),"
              " b=h.getBoundingClientRect(); return a.top>=b.top-1 && a.bottom<=b.bottom+1})()")
    app.wait(lambda: app.js(inside), CHANGE_S, "the hints switch in the page header")
    cards = "deepAll('.ms-card').length"
    assert app.js(cards) > 10
    try:
        app.checkbox(hints, False)
        app.wait(lambda: app.js(cards) == 0, CHANGE_S, "no help cards with the hints off")
    finally:
        app.checkbox(hints, True)
    app.wait(lambda: app.js(cards) > 10, CHANGE_S, "the help cards back")


def test_the_specimen_menu_stays_inside_the_control_panel(app):
    """The longest specimen names (~60 characters) made the closed menu wider than the 360 px panel, so it
    reached under the live image; it now takes the panel's width."""
    app.tab("Settings")
    fits = ("(()=>{const m=control('Specimen', 'select')[0]; const p=deepAll('[data-ms-page]')[0];"
            " if(!m||!p) return false; return m.getBoundingClientRect().right<=p.getBoundingClientRect().right+1})()")
    app.wait(lambda: app.js(fits), CHANGE_S, "the specimen menu inside the panel")


def test_the_light_damage_warning_says_photobleaching_off_does_not_stop_it(app):
    """Issue #151: light damage of live cells is simulated whatever the photobleaching switch says; while
    it is off, the warning says so. 0.05 mW at 40x: damage ~80 s away, within the warning's lead."""
    off_note = "Photobleaching is switched off, but light damage is simulated anyway"
    app.tab("Settings")
    _choose(app, "Specimen", "Live cells (Hoechst, EGFP, mito-mCherry)", PREPARE_S)
    assert not app.is_checked(HELP["photobleaching"].label)
    app.tab("Light")
    app.slider_keys(HELP["laser_power_mw"].label, 1)  # 0.02 -> 0.05 mW
    app.wait(lambda: "The light is harming these live cells" in app.text() and off_note in app.text(),
             CHANGE_S, "the warning with the photobleaching note")
    app.tab("Settings")
    app.checkbox(HELP["photobleaching"].label, True)
    app.wait(lambda: off_note not in app.text(), CHANGE_S, "the note gone with photobleaching on")
    assert "The light is harming these live cells" in app.text()
    app.radio("Shutter", "Closed")
    app.checkbox(HELP["photobleaching"].label, False)
    app.tab("Light")
    app.slider_keys(HELP["laser_power_mw"].label, -1)
    app.tab("Settings")
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)
    app.radio("Shutter", "Open (live)")


IMMERSION_NOTES = ("Wrong immersion liquid", "No immersion oil under", "No water under", "dips into the immersion")


def _immersion_note_is(app, expected: str | None) -> bool:
    """Exactly the expected immersion note (or none) is on the page."""
    text = app.text()
    return all((note == expected) == (note in text) for note in IMMERSION_NOTES)


def test_immersion_notes_follow_the_medium_and_a_new_slide_clears_the_drop(app):
    """B11: the note follows every medium change; B12: a water lens asks for water;
    B13: an objective change keeps the drop, a specimen change (new slide) clears it."""
    medium = HELP["immersion"].label
    app.tab("Settings")
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)
    app.tab("Objective")
    first = app.selected("Objective")
    _choose(app, "Objective", "63x / 1.40 Oil", PREPARE_S)
    for liquid, note in [("Water", "Wrong immersion liquid"), ("Immersion oil", None),
                         ("None (air)", "No immersion oil under"), ("Immersion oil", None),
                         ("Water", "Wrong immersion liquid")]:
        _choose(app, medium, liquid, PREPARE_S)
        app.wait(lambda: _immersion_note_is(app, note), CHANGE_S, f"the note for {liquid}: {note}")
    _choose(app, "Objective", "40x / 1.20 Water", PREPARE_S)
    assert app.selected(medium) == "Water"  # the drop stays on the coverslip
    _choose(app, medium, "None (air)", PREPARE_S)
    app.wait(lambda: _immersion_note_is(app, "No water under"), CHANGE_S, "the water lens asking for water")
    assert "oil" not in app.text().split("No water under")[1][:300]
    _choose(app, medium, "Water", PREPARE_S)
    app.tab("Settings")
    _choose(app, "Specimen", "Live cells (Hoechst, EGFP, mito-mCherry)", PREPARE_S)
    app.tab("Objective")
    app.wait(lambda: app.selected(medium) == "None (air)", CHANGE_S, "a new slide without the drop")
    _choose(app, "Objective", first, PREPARE_S)
    app.tab("Settings")
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)


def test_changing_the_microscope_resets_imaging_settings_but_keeps_the_spot(app):
    """B9, S1: a microscope change gives that microscope's default cube and medium; specimen,
    objective (every microscope carries the same lenses), stage and focus stay. Coming back gives
    the default cube again."""
    teaching, led = presets.TEACHING_MICROSCOPE, presets.LED_MICROSCOPE
    cube, medium = HELP["filter_cube"].label, HELP["immersion"].label
    app.tab("Settings")
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)
    app.tab("Objective")
    _choose(app, "Objective", "10x / 0.30 Dry", PREPARE_S)
    _choose(app, medium, "Water", PREPARE_S)
    app.tab("Light")
    _choose(app, cube, "mCherry (561 / 610-60)")
    app.fine_focus(+2)
    app.settle(None, CHANGE_S, "the new focus")
    focus_um = app.focus_um()
    app.tab("Settings")
    _choose(app, "Microscope", led, PREPARE_S)
    assert app.selected("Specimen") == QUICK_SPECIMEN and app.focus_um() == pytest.approx(focus_um)
    app.tab("Objective")
    assert app.selected("Objective") == "10x / 0.30 Dry"  # the same lens on the other stand
    app.wait(lambda: app.selected(medium) == "None (air)", CHANGE_S, "the drop gone on the other stand")
    app.tab("Settings")
    _choose(app, "Microscope", teaching, PREPARE_S)
    app.tab("Objective")
    assert app.selected("Objective") == "10x / 0.30 Dry"
    app.tab("Light")
    assert app.selected(cube) == "GFP (488 / 525-50)"
    assert app.focus_um() == pytest.approx(focus_um)
    app.fine_focus(-2)
    app.tab("Objective")
    _choose(app, "Objective", presets.MICROSCOPES[teaching].default_objective, PREPARE_S)


def test_transmitted_light_on_the_led_microscope_starts_unsaturated(app):
    """B14: the LED microscope's default lamp setting keeps its brightfield image off the full well."""
    app.tab("Settings")
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)
    _choose(app, "Microscope", presets.LED_MICROSCOPE, PREPARE_S)
    before = app.image_signature()
    app.radio("Illumination", "Transmitted light")
    app.settle(before, PREPARE_S, "transmitted light")
    app.wait(lambda: "saturated 0.00 %" in app.text(), CHANGE_S, "an unsaturated brightfield image")
    before = app.image_signature()
    app.radio("Illumination", "Fluorescence")
    app.settle(before, CHANGE_S, "fluorescence")
    _choose(app, "Microscope", presets.TEACHING_MICROSCOPE, PREPARE_S)


def test_the_spinning_disk_images_with_every_objective_and_shows_its_pinhole(app):
    """C2a: the disk gives an image with every lens, shows its pinhole in Airy units in the Light tab and
    greys out transmitted light with the stand's reason; back on the teaching microscope it is gone."""
    reason = DISK_GREYED_OUT_REASONS["illumination"][:40]
    app.tab("Settings")
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)
    _choose(app, "Microscope", presets.SPINNING_DISK_MICROSCOPE, PREPARE_S)
    app.wait(lambda: reason in app.text(), CHANGE_S, "the disk's reason for no transmitted light")
    app.tab("Light")
    app.wait(lambda: "AU at 525 nm" in app.text(), CHANGE_S, "the pinhole readout in Airy units")
    app.tab("Objective")
    first = app.selected("Objective")
    for objective in app.options("Objective"):
        _choose(app, "Objective", objective, PREPARE_S)
        assert _shows_a_picture(app), objective
    _choose(app, "Objective", first, PREPARE_S)
    app.tab("Settings")
    _choose(app, "Microscope", presets.TEACHING_MICROSCOPE, PREPARE_S)
    app.wait(lambda: reason not in app.text(), CHANGE_S, "the disk's reason to disappear")


def _live_frames(app, seconds: float) -> int:
    """New live images shown within `seconds`, without touching a control."""
    shown, start = [app.image_signature()], time.monotonic()
    while time.monotonic() - start < seconds:
        signature = app.image_signature()
        if signature and signature != shown[-1]:
            shown.append(signature)
        time.sleep(0.05)
    return len(shown) - 1


def test_single_mrnas_move_in_the_live_view(app, time_limit_s):
    """N1b: with the shutter open the live view of the mRNA cells refreshes by itself (the spots move on
    the sample's clock, one frame per 0.25 s live-timer tick at most), on the teaching microscope and the
    spinning disk, and a click never waits long behind it, also while focusing; with the shutter closed
    the image stays still. Computer B: 3.3-3.6 frames per s (2 with the old 0.5 s tick), waits <= 0.4 s
    (one frame), once ~1.2 s just after a microscope change (the spots' PSF pieces for its optics), hence
    the 3 s before measuring."""
    app.tab("Settings")
    _choose(app, "Specimen", MRNA_CELLS, PREPARE_S)
    for microscope in (presets.TEACHING_MICROSCOPE, presets.SPINNING_DISK_MICROSCOPE):
        _choose(app, "Microscope", microscope, PREPARE_S)
        app.settle(None, PREPARE_S, f"the mRNA cells on the {microscope}")
        _live_frames(app, 3.0)
        app.watch_stalls()
        frames = _live_frames(app, 10.0)
        stalls_ms = sorted(app.stalls_ms())
        print(f"{microscope}: {frames} live frames in 10 s; waits over 250 ms: {[round(s) for s in stalls_ms]}")
        assert frames >= 25 / time_limit_s(1.0), f"{frames} frames in 10 s on the {microscope}"
        assert not stalls_ms or stalls_ms[-1] < 1000 * time_limit_s(1.0), f"longest wait {stalls_ms[-1]:.0f} ms"
    app.watch_stalls()
    for _ in range(4):
        app.fine_focus(+1)
        time.sleep(0.5)
    app.settle(None, PREPARE_S, "the mRNA cells after focusing")
    stalls_ms = sorted(app.stalls_ms())
    print(f"focusing: waits over 250 ms: {[round(s) for s in stalls_ms]}")
    assert not stalls_ms or stalls_ms[-1] < 1000 * time_limit_s(1.5), f"longest wait {stalls_ms[-1]:.0f} ms"
    app.radio("Shutter", "Closed")
    app.wait(lambda: "Shutter closed" in app.text(), CHANGE_S, "the closed-shutter note")
    time.sleep(1.0)  # the dark frame
    assert _live_frames(app, 3.0) == 0
    app.radio("Shutter", "Open (live)")
    app.wait(lambda: "Shutter closed" not in app.text(), CHANGE_S, "the note to go")
    _choose(app, "Microscope", presets.TEACHING_MICROSCOPE, PREPARE_S)
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)


def test_the_point_scanning_confocal_has_a_detector_tab_and_its_pinhole(app):
    """C1a: on the point scan the camera tab is called Detector and holds the scan and detector settings
    with the frame time; the Light tab sets the pinhole in Airy units and shows its size; exposure, binning
    and transmitted light are greyed out with their reasons. Back on the teaching microscope: Camera."""
    lamp_reason = LSCM_GREYED_OUT_REASONS["illumination"][:40]
    app.tab("Settings")
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)
    _choose(app, "Microscope", presets.LSCM_MICROSCOPE, PREPARE_S)
    app.wait(lambda: lamp_reason in app.text(), CHANGE_S, "the point scan's reason for no transmitted light")
    app.tab("Detector")
    rows = app.js("(()=>{const t=deepAll('[role=tablist]').find(b=>b.dataset.msControls==='yes');"
                  " return new Set([...t.children].map(c=>Math.round(c.getBoundingClientRect().top))).size})()")
    assert rows == 1, "the control tabs fit on one line, also with the longer Detector label"
    app.wait(lambda: "Frame time" in app.text() and LSCM_GREYED_OUT_REASONS["binning"][:30] in app.text(),
             CHANGE_S, "the Detector page with the frame time and the greyed binning")
    app.tab("Light")
    app.wait(lambda: "µm (GFP)" in app.text() and LSCM_GREYED_OUT_REASONS["exposure_ms"][:30] in app.text(),
             CHANGE_S, "the pinhole size and the greyed exposure")
    assert _shows_a_picture(app)
    _choose(app, HELP["pinhole_au"].label, "open", PREPARE_S)
    assert _shows_a_picture(app)
    _choose(app, HELP["pinhole_au"].label, "1 AU", PREPARE_S)
    app.tab("Settings")
    _choose(app, "Microscope", presets.TEACHING_MICROSCOPE, PREPARE_S)
    app.wait(lambda: lamp_reason not in app.text(), CHANGE_S, "the point scan's reason to disappear")
    app.tab("Camera")  # the tab is called Camera again


def test_the_scan_zoom_direction_and_photon_counting_behind_show_all(app):
    """C1b: with Show all, the Detector page offers detection mode, scan direction and zoom. Zoom changes the
    pixel readout and the image; both ways shortens the frame time; photon counting greys out gain and offset.
    Without Show all a changed setting is named in a note. Everything is set back at the end."""
    show_all = HELP["show_all"].label
    app.tab("Settings")
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)
    _choose(app, "Microscope", presets.LSCM_MICROSCOPE, PREPARE_S)
    app.checkbox(show_all, True)
    app.tab("Detector")
    app.wait(lambda: "zoom 1x" in app.text() and "scanned one way" in app.text(), CHANGE_S,
             "the pixel readout at zoom 1 and the one-way frame time")
    app.radio(HELP["scan_direction"].label, "Both ways")
    app.wait(lambda: "scanned both ways" in app.text(), CHANGE_S, "the frame time scanned both ways")
    _choose(app, HELP["scan_zoom"].label, "2x", PREPARE_S)
    app.wait(lambda: "zoom 2x" in app.text(), CHANGE_S, "the pixel readout at zoom 2")
    assert _shows_a_picture(app)
    before = app.image_signature()
    app.radio(HELP["photon_counting"].label, "Photon counting")
    app.settle(before, PREPARE_S, "photon counting")
    app.wait(lambda: LSCM_GREYED_OUT_REASONS["detector_gain_v"][:30] in app.text(), CHANGE_S,
             "the greyed gain in photon counting")
    assert _shows_a_picture(app)
    app.tab("Settings")
    app.checkbox(show_all, False)
    app.tab("Detector")
    app.wait(lambda: f"{HELP['scan_zoom'].label}: 2x" in app.text(), CHANGE_S, "the note on the hidden zoom")
    app.tab("Settings")
    app.checkbox(show_all, True)
    app.tab("Detector")
    app.radio(HELP["photon_counting"].label, "Analog")
    app.radio(HELP["scan_direction"].label, "One way")
    _choose(app, HELP["scan_zoom"].label, "1x", PREPARE_S)
    app.tab("Settings")
    app.checkbox(show_all, False)
    _choose(app, "Microscope", presets.TEACHING_MICROSCOPE, PREPARE_S)
    app.tab("Camera")


def test_the_camera_gain_mode_behind_show_all_resets_with_the_microscope(app):
    """G1: with Show all, the Camera tab offers the gain mode. 12-bit high gain records at most 4095 grey
    levels (the canvas saturates there) and the facts say so; hidden, a note names it; a microscope change
    sets it back to 16-bit (B9)."""
    show_all, gain = HELP["show_all"].label, HELP["camera_gain_mode"].label
    app.tab("Settings")
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)
    app.checkbox(show_all, True)
    app.tab("Camera")
    _choose(app, gain, "12-bit high gain")
    app.wait(lambda: "12-bit high gain" in app.text() and "4,095" in app.text(), CHANGE_S, "the 12-bit facts")
    frames, look = app.painted_frame()
    assert look["sat_adu"] == 4095 and max(int(f.max()) for f in frames.values()) <= 4095
    assert _shows_a_picture(app)
    app.tab("Settings")
    app.checkbox(show_all, False)
    app.tab("Camera")
    app.wait(lambda: f"{gain}: 12-bit high gain" in app.text(), CHANGE_S, "the note on the hidden gain mode")
    app.tab("Settings")
    _choose(app, "Microscope", presets.LED_MICROSCOPE, PREPARE_S)
    app.tab("Camera")
    app.wait(lambda: "16-bit high dynamic range" in app.text() and "65,535" in app.text(), CHANGE_S,
             "the 16-bit mode again on the other microscope")
    app.tab("Settings")
    _choose(app, "Microscope", presets.TEACHING_MICROSCOPE, PREPARE_S)
    app.tab("Camera")


def test_a_tab_clicked_while_the_app_is_busy_stays_open(app):
    """A tab clicked while Python is still busy (here rebuilding the controls for another
    microscope) stays open, the bar and the page agreeing. Before, the redraw already under way
    showed the old tab, and a later redraw could jump to yet another one (the B9 and B14 tests
    failed this way in CI); then a tab bar rebuilt with the microscope could show Settings over
    the Objective page (fixed by the never-rebuilt TabBar; one switch in ~5 failed before)."""
    medium = HELP["immersion"].label
    app.tab("Settings")
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)
    scopes = (presets.LED_MICROSCOPE, presets.TEACHING_MICROSCOPE)
    for k, tab in enumerate(("Objective", "Light", "Camera", "Objective")):
        app.tab("Settings")
        before = app.image_signature()
        app.select("Microscope", scopes[k % 2])  # Python is busy for a few seconds now
        app.tab(tab)  # clicked at once, while it works
        app.settle(before, PREPARE_S, f"the other microscope ({k})")
        app.wait(lambda: tab in app.open_tabs(), CHANGE_S, f"the {tab} tab to be open after the redraw ({k})")
    app.selected(medium)  # the Objective page's controls are shown under the Objective tab
    app.tab("Settings")
    _choose(app, "Microscope", presets.TEACHING_MICROSCOPE, PREPARE_S)


def test_dragging_the_stage_keeps_the_objective_and_the_specimen(app):
    """B20: a drag re-ran the menus cell, which rebuilt the imaging controls with their default
    lens: a 63x or 100x objective jumped back to 40x Dry."""
    app.tab("Settings")
    app.select("Specimen", "Live cells (Hoechst, EGFP, mito-mCherry)")
    app.tab("Objective")
    app.select("Objective", "63x / 1.40 Oil")
    app.select("Immersion medium", "Immersion oil")
    app.wait(lambda: PREVIEW_TEXT not in app.text(), PREPARE_S, "the exact 63x image")
    before = app.image_signature()
    app.drag_stage(120, 60)
    app.wait(lambda: app.image_signature() not in ("", before), CHANGE_S, "the image at the new stage position")
    time.sleep(2.0)  # a rebuilt control would reach the page a moment after the new image
    assert app.selected("Objective") == "63x / 1.40 Oil"
    assert app.selected("Immersion medium") == "Immersion oil"
    app.tab("Settings")
    assert app.selected("Specimen").startswith("Live cells")
    app.drag_stage(-120, -60)  # back to the starting spot for the next tests
    app.select("Specimen", "Fixed cells (DAPI, EGFP, mCherry)")
    # The new slide clears the oil drop: leave the default lens, not a 63x oil lens in air, for the
    # next tests (with B22's depth optics that is the slowest case and timed out in CI).
    app.tab("Objective")
    _choose(app, "Objective", presets.MICROSCOPES[presets.TEACHING_MICROSCOPE].default_objective, PREPARE_S)


def _preview_badge_shown(app) -> bool:
    return bool(app.js(f"deepAll('div').filter(visible).some(d => d.textContent === {json.dumps(PREVIEW_BADGE[0])})"))


def test_a_preview_carries_a_badge_on_the_image_until_the_exact_image_arrives(app):
    """U15: while the exact optics are computed the image is a preview; a badge on the image says so
    (with the note below it) and goes away with the exact image."""
    app.tab("Objective")
    first = app.selected("Objective")
    app.select("Objective", "40x / 1.20 Water")
    app.select("Immersion medium", "Immersion oil")  # a wrong medium: optics not computed before
    app.wait(lambda: PREVIEW_TEXT in app.text(), CHANGE_S, "the preview")
    assert _preview_badge_shown(app)
    app.wait(lambda: PREVIEW_TEXT not in app.text(), PREPARE_S, "the exact image")
    # the badge is on the image, the note below it: two outputs, updated one after the other
    app.wait(lambda: not _preview_badge_shown(app), CHANGE_S, "the badge to go with the exact image")
    app.select("Immersion medium", "None (air)")
    _choose(app, "Objective", first, PREPARE_S)


def test_the_image_fills_its_column_and_notes_do_not_move_what_is_below(app):
    """B6: the live image takes its part's width, at most 800 px, and while pinned at most the
    window height - 170 px with the review column beside it (L1), - 400 px with it below, so a row
    of thumbnails stays reachable. B5: a note appearing under the image (here the closed-shutter
    note) never moves the histogram."""
    app.tab("Live")
    app.wait(lambda: app.box(".ms-pinned") is not None and app.box("canvas[data-live=image]") is not None,
             CHANGE_S, "the pinned image area")
    assert app.box(".ms-pinned")["position"] == "sticky"  # a tall window: the image stays in view
    part = app.box(".ms-image-part")["width"]
    below_px = 170 if app.js("window.innerWidth") >= 1280 else 400
    expected = max(320, min(part, 800, app.js("window.innerHeight") - below_px))
    image = app.box("canvas[data-live=image]")
    assert image["width"] == pytest.approx(expected, abs=1) and image["height"] == pytest.approx(image["width"])
    histogram = ("deepAll('svg').filter(visible).sort((a,b)=>b.getBoundingClientRect().width"
                 "-a.getBoundingClientRect().width)[0].getBoundingClientRect().top")  # the widest chart
    histogram_y = app.js(histogram)
    app.radio("Shutter", "Closed")
    app.wait(lambda: "Shutter closed" in app.text(), CHANGE_S, "the closed-shutter note")
    assert app.js(histogram) == pytest.approx(histogram_y, abs=1)
    app.radio("Shutter", "Open (live)")
    app.wait(lambda: "Shutter closed" not in app.text(), CHANGE_S, "the note to go")


def test_a_low_window_does_not_pin_the_image_over_the_controls(app, browser):
    """B1: in a window lower than 760 px a pinned image would cover the display controls below it."""
    browser.call("Emulation.setDeviceMetricsOverride", width=1366, height=700, deviceScaleFactor=1, mobile=False)
    try:
        app.wait(lambda: app.box(".ms-pinned")["position"] == "static", 10, "the image to be unpinned")
        assert app.box("canvas[data-live=image]")["width"] <= 700 - 140 + 1  # it fits the window
    finally:
        browser.call("Emulation.clearDeviceMetricsOverride")
    app.wait(lambda: app.box(".ms-pinned")["position"] == "sticky", 10, "the image to be pinned again")


def test_the_review_column_is_beside_the_image_in_wide_windows_and_below_in_narrow_ones(app, browser):
    """L1: thumbnails, histogram, display and numbers sit right of the image when the window is at
    least 1280 px wide, and under the image in narrower windows; in both tabs."""
    app.tab("Live")
    app.acquire()  # so the Results tab has a frame to review
    app.wait(lambda: "is in the Results tab" in app.text(), PREPARE_S, "the acquired frame")
    for tab in ("Live", "Results"):
        app.tab(tab)
        app.wait(lambda: app.box(".ms-review") is not None, CHANGE_S, f"the review column in {tab}")
        try:
            for width_px, beside in ((1400, True), (1100, False)):
                browser.call("Emulation.setDeviceMetricsOverride", width=width_px, height=900,
                             deviceScaleFactor=1, mobile=False)
                def placed():
                    image, review = app.box(".ms-image-part"), app.box(".ms-review")
                    if beside:
                        return review["x"] >= image["x"] + image["width"] and review["y"] == pytest.approx(image["y"], abs=1)
                    return review["y"] >= image["y"] + image["height"] - 1 and review["x"] == pytest.approx(image["x"], abs=1)
                app.wait(placed, 10, f"the review column {'beside' if beside else 'below'} the image ({tab})")
        finally:
            browser.call("Emulation.clearDeviceMetricsOverride")
    app.tab("Live")


def _reference_picture(frames, look):
    """What Python's display functions make of the data the live canvas was painted from."""
    layers = [layer for layer in look["layers"] if layer["name"] in frames]
    if len(layers) == 1 and layers[0]["color"] is None:  # one grey channel, with Hi/Lo if on
        camera = SimpleNamespace(saturated_from_adu=look["sat_adu"], offset_adu=look["lo_adu"])
        layer = layers[0]
        return to_display_rgb(frames[layer["name"]], layer["black"], layer["white"], camera, hilo=look["hilo"])
    return false_color_overlay([frames[l["name"]] for l in layers], [(l["black"], l["white"]) for l in layers],
                               [tuple(l["color"]) for l in layers])


def _assert_canvas_matches_python(app, what):
    frames, look = app.painted_frame()
    shown = app.live_image()
    shown = shown if shown.ndim == 3 else np.repeat(shown[..., None], 3, axis=-1)
    expected = _reference_picture(frames, look)
    assert shown.shape == expected.shape, what
    assert int(np.abs(shown.astype(int) - expected).max()) <= 1, what  # float rounding only


def test_the_live_canvas_paints_what_the_display_functions_make(app):
    """#153 step 4: the page paints the raw channels itself. Its pixels must equal
    display.to_display_rgb (grey, Hi/Lo) and display.false_color_overlay (merge)."""
    _assert_canvas_matches_python(app, "one grey channel")
    app.select(HELP["hilo_lut"].label, HILO_SAFE)  # U10: the color-blind-safe colors, painted on the page
    app.wait(lambda: app.painted_frame()[1]["hilo"], CHANGE_S, "Hi/Lo on")
    time.sleep(1.0)
    _assert_canvas_matches_python(app, "grey with Hi/Lo")
    app.tab("Light")
    before = app.image_signature()
    app.radio("Acquisition", "Multi-channel")
    app.settle(before, PREPARE_S, "multi-channel")
    app.wait(lambda: len(app.thumbnails()) >= 2, CHANGE_S, "the channel thumbnails")
    time.sleep(1.0)
    _assert_canvas_matches_python(app, "the color merge")
    first = app.thumbnails()[0]["name"]
    app.click_thumbnail(first)
    app.wait(lambda: app.thumbnails()[0]["name"] == "", CHANGE_S, f"{first} alone")
    time.sleep(1.0)
    _assert_canvas_matches_python(app, f"{first} alone, grey with Hi/Lo")
    app.click_thumbnail(first)
    app.wait(lambda: app.thumbnails()[0]["name"] != "", CHANGE_S, "the merge again")
    app.select(HELP["hilo_lut"].label, HILO_OFF)
    before = app.image_signature()
    app.radio("Acquisition", "Single channel")
    app.settle(before, CHANGE_S, "single channel")


def test_channel_thumbnails_show_one_channel_alone_and_it_is_saved_so(app, browser, tmp_path):
    """B4: grey thumbnails, two per row; a click shows that channel alone (grey) in the
    image, a second click the merge. While one is alone a "Merged" tile comes first and brings the
    merge back too. In Results a download saves image.png as shown."""
    app.tab("Light")
    before = app.image_signature()
    app.radio("Acquisition", "Multi-channel")
    app.settle(before, PREPARE_S, "multi-channel")
    app.wait(lambda: len(app.thumbnails()) >= 2, CHANGE_S, "the channel thumbnails")
    tiles = app.thumbnails()
    assert all(t["width"] >= 130 for t in tiles)  # two per row in the review column (L1)
    assert tiles[0]["top"] == pytest.approx(tiles[1]["top"])  # two per row
    assert app.image().ndim == 3  # the merged color image
    first = tiles[0]["name"]
    app.click_thumbnail(first)
    app.wait(lambda: app.image().ndim == 2, CHANGE_S, f"{first} alone in grey")
    app.wait(lambda: app.thumbnails()[0]["name"] == "", CHANGE_S, "the Merged tile first")
    app.acquire()
    app.wait(lambda: "is in the Results tab" in app.text(), PREPARE_S, "the acquired frame")
    app.click_thumbnail(first)
    app.wait(lambda: app.image().ndim == 3, CHANGE_S, "the merged image again")
    app.tab("Results")
    app.wait(lambda: app.selected("Acquisition").startswith("Frame"), CHANGE_S, "the frame in Results")
    app.wait(lambda: len(app.thumbnails()) >= 2, CHANGE_S, "the Results thumbnails")
    app.click_thumbnail(first)
    app.wait(lambda: f"{first} alone" in app.text(), CHANGE_S, "the solo caption in Results")
    browser.call("Browser.setDownloadBehavior", session=None, behavior="allow", downloadPath=str(tmp_path))
    app.click_text("Download frame")
    app.wait(lambda: any(tmp_path.glob("*.zip")), CHANGE_S, "the frame download")
    time.sleep(1.0)  # let the browser finish writing the file
    archive = zipfile.ZipFile(next(Path(tmp_path).glob("*.zip")))
    assert json.loads(archive.read("metadata.json"))["image_png_shows"].endswith(f"{first} alone")
    png = np.asarray(Image.open(io.BytesIO(archive.read("image.png"))).convert("RGB"))
    assert np.array_equal(png[..., 0], png[..., 1]) and np.array_equal(png[..., 1], png[..., 2])  # grey: the solo
    app.wait(lambda: app.thumbnails()[0]["name"] == "", CHANGE_S, "the Merged tile in Results")
    app.click_thumbnail("")  # the Merged tile: back to the merge (and for the next tests)
    app.wait(lambda: f"{first} alone" not in app.text(), CHANGE_S, "the merged image again in Results")
    assert app.image().ndim == 3 and all(t["name"] for t in app.thumbnails())  # Merged tile gone
    app.tab("Live")
    app.tab("Light")
    before = app.image_signature()
    app.radio("Acquisition", "Single channel")
    app.settle(before, CHANGE_S, "single channel")


def test_report_a_problem_carries_the_settings_and_the_last_python_error(app, browser):
    """F1: "Report a problem" in the header opens a panel; its GitHub link opens the app's issue form
    with the report filled in: build, browser, the current settings and the last error that Python
    printed (simulated here: in the published app such errors appear only in the console)."""
    app.tab("Settings")
    specimen = app.selected("Specimen")
    app.click_text("Report a problem")
    app.wait(lambda: app.box("[data-report-panel]") is not None, 10, "the report panel")
    app.js("console.log('%c[STDERR]', 'color:red', 'Traceback (most recent call last):\\n  File \"x.py\"\\n"
           "KeyError: from_the_test')")
    time.sleep(1.0)  # let the browser report the log line, then drop it: it is not a real error
    browser.errors[:] = [e for e in browser.errors if "from_the_test" not in e]
    app.js("deepAll('[data-open]').filter(visible)[0].dispatchEvent(new Event('focus'))")
    query = parse_qs(urlsplit(app.js("deepAll('[data-open]').filter(visible)[0].href")).query)
    report = query["report"][0]
    assert query["template"] == ["bug_from_app.yml"] and query["labels"] == ["bug"]
    assert report.startswith("version: ") and "\nbrowser: " in report
    assert f"specimen: {specimen}" in report and "objective: " in report
    assert report.rstrip().endswith("KeyError: from_the_test")
    app.click_text("Report a problem")  # a second click closes the panel
    app.wait(lambda: app.box("[data-report-panel]") is None, 10, "the panel to close")


def test_arrow_keys_move_the_fine_focus(app):
    start_um = app.focus_um()
    app.fine_focus(+3)
    app.wait(lambda: app.focus_um() > start_um, 10, "the focus to move up")
    app.fine_focus(-3)
    app.wait(lambda: app.focus_um() == pytest.approx(start_um), 10, "the focus to come back")


ZEBRAFISH = "Zebrafish embryo, 48 hpf (vessel GFP, muscle mCherry)"


def test_focusing_deep_in_thick_tissue_keeps_the_app_responsive(app, time_limit_s):
    """Phase 1 step 5: a click never waits long behind Python. Focusing deep into the zebrafish, the
    worker was blocked up to 3.4 s and ~1.5 s after every focus key (each new frame also ran a 0.4 s
    background slice); now the background work runs on timer ticks only (computer B: longest 1.7 s
    once, at a 20 um step; most 0.4-0.8 s)."""
    app.tab("Settings")
    _choose(app, "Specimen", ZEBRAFISH, PREPARE_S)
    start_um = app.focus_um()
    app.watch_stalls()
    for _ in range(2):
        app.fine_focus(+1, coarse=True)  # 20 um deeper
        app.fine_focus(+4)
        app.wait(lambda: PREVIEW_TEXT not in app.text(), PREPARE_S, "the exact image deeper in the zebrafish")
    stalls_ms = sorted(app.stalls_ms())
    assert app.focus_um() > start_um + 30.0
    assert stalls_ms and stalls_ms[-1] < 1000 * time_limit_s(2.5), f"longest wait {stalls_ms[-1]:.0f} ms"
    worst_tenth_ms = stalls_ms[int(0.9 * len(stalls_ms))]
    assert worst_tenth_ms < 1000 * time_limit_s(1.0), f"waits {[round(s) for s in stalls_ms[-10:]]} ms"
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)


def test_a_z_stack_is_acquired_and_shown_in_results(app):
    app.tab("Z & time")
    app.checkbox("Acquire as Z-stack", True)
    count = app.results_count()
    app.wait(lambda: "set the bottom and top of the stack first" in app.text(), CHANGE_S, "the reason under Acquire")
    app.acquire()  # no range yet: refused, with the reason under the button
    app.wait(lambda: "Nothing was acquired" in app.text(), CHANGE_S, "the refusal under Acquire")
    assert app.results_count() == count
    app.button("Set bottom")
    app.fine_focus(+4)
    time.sleep(1.0)  # let the new focus reach Python
    app.button("Set top")
    app.wait(lambda: "Acquire records a Z-stack" in app.text(), CHANGE_S, "the planned stack under Acquire")
    # #152: the chosen step stands next to the Nyquist step, with how far it is from it
    assert re.search(r"Z step\s+\d+\.\d\d µm, (within the Nyquist step|\d+\.\dx (coarser|finer))", app.text())
    app.acquire()
    app.wait(lambda: app.selected("Acquisition").startswith("Z-stack"), PREPARE_S, "the Z-stack in Results")
    assert any(t.startswith("Results") for t in app.open_tabs())  # after a stack the Results tab opens by itself
    for view in ("Max intensity projection", "XZ side view", "Single plane"):
        before = app.image_signature()
        app.radio("View", view)
        app.wait(lambda: app.image_signature() not in ("", before), CHANGE_S, f"the {view}")
    assert app.has_text_button("Download Z-stack")
    app.tab("Z & time")
    app.checkbox("Acquire as Z-stack", False)  # back to single frames for the next tests
    app.tab("Live")
    app.radio("Shutter", "Open (live)")  # a stack closes the shutter
    app.fine_focus(-4)


def _focus_by(app, distance_um: float) -> None:
    """Fine-focus by about `distance_um` (arrow keys, whatever the knob's sensitivity)."""
    target_um = app.focus_um() + distance_um
    while (app.focus_um() - target_um) * (1 if distance_um > 0 else -1) < -1e-6:
        app.fine_focus(10 if distance_um > 0 else -10)
        time.sleep(0.5)


def test_a_z_stack_is_recorded_in_slices_and_can_be_cancelled(app):
    """Phase 1 step 3: a stack is recorded in short slices; the line under Acquire counts the planes and
    the time left, and Cancel shows only meanwhile. A cancelled stack is discarded (nothing in Results)
    and the shutter closes, as after a finished stack."""
    app.tab("Z & time")
    app.checkbox("Acquire as Z-stack", True)
    steps_down = list(presets.Z_STEP_OPTIONS_UM).index(0.5)  # the default step, down to the finest (0.1 um)
    app.slider_keys("Z step (µm)", -steps_down)
    app.button("Set bottom")
    _focus_by(app, 10.0)
    time.sleep(1.0)  # let the new focus reach Python
    app.button("Set top")
    app.wait(lambda: "Acquire records a Z-stack" in app.text(), CHANGE_S, "the planned stack under Acquire")
    assert not app.has_text_button("Cancel")
    count = app.results_count()
    app.acquire()
    app.wait(lambda: "Recording the Z-stack" in app.text() and "s left" in app.text(), CHANGE_S, "the progress")
    app.click_text("Cancel")
    app.wait(lambda: "Z-stack cancelled" in app.text(), CHANGE_S, "the cancelled stack")
    assert "nothing was saved" in app.text() and not app.has_text_button("Cancel")
    time.sleep(1.0)
    assert app.results_count() == count
    assert "Shutter closed" in app.text()
    app.tab("Z & time")
    app.slider_keys("Z step (µm)", steps_down)
    app.checkbox("Acquire as Z-stack", False)
    app.tab("Live")
    app.radio("Shutter", "Open (live)")
    _focus_by(app, -10.0)


def test_a_time_lapse_is_recorded_in_real_time_shown_in_results_and_can_be_stopped(app):
    """T1b: with Acquire as time-lapse on, the Z & time tab shows the cost first; Acquire records the
    frames in real time (5 frames 1 s apart take ~4 s), showing each new frame live; the series opens in
    Results with a frame slider, a projection over time and a kymograph. Stopped early, the frames so far
    are kept. Both acquisition modes at once are refused with a reason."""
    app.tab("Settings")
    _choose(app, "Specimen", MRNA_CELLS, PREPARE_S)
    app.settle(None, PREPARE_S, "the mRNA cells")
    app.tab("Z & time")
    app.checkbox("Acquire as time-lapse", True)
    app.slider_keys("Frames", -list(presets.TIMELAPSE_FRAME_STEPS).index(20))  # 20 -> 5 frames
    app.wait(lambda: "Planned time-lapse" in app.text() and "Acquire records a time-lapse: 5 frames" in app.text(),
             CHANGE_S, "the time-lapse cost and plan")
    start = time.monotonic()
    app.acquire()
    app.wait(lambda: "Recording the time-lapse" in app.text(), CHANGE_S, "the progress under Acquire")
    # The caption first: reading the Acquisition dropdown before Results exists fails after 15 s on a
    # slow computer (the driver's own wait), whatever the timeout here (CI, 2026-12-27).
    app.wait(lambda: "Frame 1 of 5" in app.text(), PREPARE_S, "the time-lapse in Results")
    elapsed_s = time.monotonic() - start
    # The dropdown is drawn by another cell than the caption and may follow it a moment later (a slow
    # full browser run, 2027-01-02).
    app.wait(lambda: app.selected("Acquisition").startswith("Time-lapse"), CHANGE_S, "the series in the dropdown")
    assert elapsed_s > 3.5, f"5 frames 1 s apart recorded in {elapsed_s:.1f} s: not real time"
    assert "5 frames" in app.selected("Acquisition")
    first_series = app.selected("Acquisition")  # its number depends on the tests before
    for view in ("Tracks (max over time)", "Kymograph", "Single frame"):
        before = app.image_signature()
        app.radio("View", view)
        app.wait(lambda: app.image_signature() not in ("", before), CHANGE_S, f"the {view}")
        if view.startswith("Tracks"):  # one channel: coloured by time, with its colour bar (T1c)
            assert "coloured by time" in app.text()
            assert "Tracks are approximate" in app.text() or "No tracks found" in app.text()
    app.checkbox("Show tracks", True)  # the tracks over the single frame (T1d); none at the default 0.02 mW,
    app.wait(lambda: re.search(r"Frame 1 of 5 · t = 0 s · \d+ tracks", app.text())  # so the picture may not change
             and ("Tracks are approximate" in app.text() or "No tracks found" in app.text()), CHANGE_S, "the tracks overlay")
    app.checkbox("Show tracks", False)
    assert app.has_text_button("Download time-lapse")
    # Stopped early: the frames recorded so far go to Results.
    app.tab("Live")
    app.radio("Shutter", "Open (live)")
    app.tab("Z & time")
    app.select("Interval", "2 s")
    app.wait(lambda: "one every 2 s" in app.text(), CHANGE_S, "the new interval under Acquire")
    app.acquire()
    app.wait(lambda: "frame 2 of 5" in app.text(), 3 * PREPARE_S, "two recorded frames")
    app.click_text("Cancel")
    app.wait(lambda: "Time-lapse stopped" in app.text(), CHANGE_S, "the stopped time-lapse")
    app.wait(lambda: app.selected("Acquisition").startswith("Time-lapse")
             and app.selected("Acquisition") != first_series, PREPARE_S, "the stopped series")
    assert "2 frames" in app.selected("Acquisition") or "3 frames" in app.selected("Acquisition")
    # Both modes on: refused with the reason.
    app.tab("Z & time")
    app.checkbox("Acquire as Z-stack", True)
    app.wait(lambda: "both on" in app.text(), CHANGE_S, "the both-modes reason")
    app.checkbox("Acquire as Z-stack", False)
    app.tab("Z & time")
    app.checkbox("Acquire as time-lapse", False)
    app.select("Interval", "1 s")
    app.slider_keys("Frames", list(presets.TIMELAPSE_FRAME_STEPS).index(20))
    app.tab("Live")
    app.radio("Shutter", "Open (live)")
    app.tab("Settings")
    _choose(app, "Specimen", QUICK_SPECIMEN, PREPARE_S)


def test_a_frame_is_acquired_kept_in_results_and_downloaded_there(app, browser, tmp_path):
    app.tab("Live")
    assert not app.has_text_button("Download")  # downloads happen only in the Results tab
    app.wait(lambda: "Acquire takes one frame" in app.text(), CHANGE_S, "the frame plan under Acquire")
    count = app.results_count()
    app.acquire()
    app.wait(lambda: "is in the Results tab" in app.text(), PREPARE_S, "the acquired frame")
    app.wait(lambda: app.results_count() == count + 1, CHANGE_S, "the Results tab to count the frame")
    assert "Live" in app.open_tabs()  # live view goes on after a frame
    app.tab("Results")
    app.wait(lambda: app.selected("Acquisition").startswith("Frame"), CHANGE_S, "the frame in Results")
    assert not app.has_text_button("Download Z-stack")
    assert "Max intensity projection" not in app.text()  # no stack views for a frame
    browser.call("Browser.setDownloadBehavior", session=None, behavior="allow", downloadPath=str(tmp_path))
    app.click_text("Download frame")
    app.wait(lambda: any(tmp_path.glob("*.zip")), CHANGE_S, "the frame download")
    time.sleep(1.0)  # let the browser finish writing the file
    names = zipfile.ZipFile(next(Path(tmp_path).glob("*.zip"))).namelist()
    assert any(n.endswith(".png") for n in names)
    assert any(n.endswith((".tif", ".tiff")) for n in names)
    assert any(n.endswith(".json") for n in names)
    metadata = json.loads(zipfile.ZipFile(next(Path(tmp_path).glob("*.zip"))).read("metadata.json"))
    assert metadata["image_png_lut"].startswith("Normal")  # B17: the Hi/Lo switch is off
    assert metadata["acquisition"]["shutter"].startswith("open")
    assert "metadata.csv" in names  # B2: the table students open in Excel
    app.tab("Live")


MEMORY_NOTE_TITLE = MEMORY_HEAVY_NOTE.split(":**")[0].strip("*")  # "Browser memory nearly full"
HEAP_PY = "from microscope_sim.microscope import browser_heap_mb\nbrowser_heap_mb()"
GROW_HEAP_PY = """import numpy as _np
from microscope_sim.microscope import browser_heap_mb as _heap_mb
_held = []
while _heap_mb() < {target_mb}:  # held at once, like a brief peak; freed again, the heap stays this big
    _held.append(_np.ones(200_000_000, _np.uint8))
del _held
_heap_mb()"""


def test_a_tab_near_its_memory_limit_asks_to_download_and_reload(app, site_url):
    """Phase 1 step 2: Python in the browser reads the tab's real memory, and the memory note follows
    it. The heap is grown past the warning level as a long session does (it never shrinks); then the
    page is reloaded, so no later test inherits it. Last in the file for that reason."""
    heap_mb = app.python(HEAP_PY)
    js_mb = app.browser.call("Runtime.evaluate", session=app.browser.workers[-1], returnByValue=True,
                             expression="pyodide._module.HEAPU8.buffer.byteLength / 1e6")["result"]["value"]
    assert heap_mb == pytest.approx(js_mb) and heap_mb > presets.BROWSER_STARTUP_MB / 2
    if heap_mb < presets.BROWSER_MEMORY_WARNING_MB:
        assert MEMORY_NOTE_TITLE not in app.text()
    grown_mb = app.python(GROW_HEAP_PY.format(target_mb=presets.BROWSER_MEMORY_WARNING_MB + 100.0))
    assert presets.BROWSER_MEMORY_WARNING_MB < grown_mb < presets.BROWSER_MEMORY_LIMIT_MB
    app.radio("Shutter", "Closed")  # any change redraws the notes under the image
    app.wait(lambda: MEMORY_NOTE_TITLE in app.text(), CHANGE_S, "the memory note")
    assert "reload the page" in app.text()
    app.browser.workers.clear()
    app.open(site_url)  # a fresh page, as the note asks: start-up memory, no note
    assert app.python(HEAP_PY) < presets.BROWSER_MEMORY_WARNING_MB
    assert MEMORY_NOTE_TITLE not in app.text()
