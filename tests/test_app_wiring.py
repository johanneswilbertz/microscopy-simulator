"""The app's reactive wiring: display-only controls must never record a new camera frame.

In marimo, a cell's function parameters are the names it depends on, and its
return values are the names it defines. When a control changes, every cell
downstream of it re-runs. If a display control (contrast, Hi/Lo LUT, hints)
reached the cell that records the frame, toggling it would draw a new noise
realization, although "the display never changes the data". These tests
follow the dependency chain in the source code.
"""

import ast
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app" / "microscope_app.py"
DISPLAY_ONLY = {
    "display_controls", "display_range", "manual_display_range", "manual_display_from_image",
    "live_thumbnails", "results_thumbnails",  # B4: a click shows one channel alone; the display only
    "didactic_hints",  # U6: its own switch in the page header
}
DISPLAY_CONTROL_IDS = {"display_range", "hilo_lut", "didactic_hints"}


def _cells() -> list[tuple[set[str], set[str]]]:
    """(names a cell uses, names it defines) for every @app.cell function."""
    cells = []
    for node in ast.parse(APP.read_text(encoding="utf-8")).body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if not any(isinstance(d, ast.Attribute) and d.attr == "cell" for d in node.decorator_list):
            continue
        uses = {arg.arg for arg in node.args.args}
        defines = set()
        for stmt in node.body:
            if isinstance(stmt, ast.Return) and stmt.value is not None:
                values = stmt.value.elts if isinstance(stmt.value, ast.Tuple) else [stmt.value]
                defines |= {v.id for v in values if isinstance(v, ast.Name)}
        cells.append((uses, defines))
    return cells


def _downstream(sources: set[str]) -> set[str]:
    """All names that are recomputed when any of `sources` changes."""
    reached = set(sources)
    changed = True
    while changed:
        changed = False
        for uses, defines in _cells():
            if uses & reached and not defines <= reached:
                reached |= defines
                changed = True
    return reached


def test_display_controls_do_not_trigger_a_new_frame():
    downstream = _downstream(DISPLAY_ONLY)
    assert "settings" not in downstream
    assert "frames_adu" not in downstream


def test_acquisition_controls_do_trigger_a_new_frame():
    """Sanity check of the test itself: the chain from real controls is found."""
    assert "frames_adu" in _downstream({"controls"})


def test_display_controls_are_not_in_the_acquisition_dictionary():
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "controls":
            keys = {k.value for k in node.value.args[0].keys}
            assert not keys & DISPLAY_CONTROL_IDS
            return
    raise AssertionError("no `controls = mo.ui.dictionary(...)` found in the app")


# Controls a student sets by hand: rebuilding one returns it to its start value.
STUDENT_SETTINGS = {
    "controls", "channel_controls", "specimen_menu", "microscope_menu", "immersion", "display_range", "photobleaching", "shutter",
    "zstack_mode", "acquire_button", "control_tabs", "results_item", "results_view",
}


def test_moving_the_stage_rebuilds_no_student_control():
    """B20: a drag changes `stage_view`, and marimo re-runs every cell that names it. The menus cell
    named it, so a drag rebuilt the microscope menu and with it the imaging controls: a 63x or 100x
    lens jumped back to 40x Dry. Only the settings and the image may follow the stage."""
    downstream = _downstream({"stage_view"})
    assert "settings" in downstream and "frames_adu" in downstream  # the image does follow the stage
    assert not downstream & STUDENT_SETTINGS, downstream & STUDENT_SETTINGS
    assert "view_tabs" not in downstream  # nor is the whole page rebuilt on every drag



def test_the_control_tab_bar_is_never_rebuilt():
    """The tab bar is made once (TabBar): a bar rebuilt by a control change lost tab clicks made while
    Python was busy, and one rebuilt with the microscope (the point scan's "Detector" tab) could show
    one tab while the panel showed another. A microscope change only renames its tabs."""
    assert "control_tab_labels" in _downstream({"microscope_menu"})
    assert "control_tabs" not in _downstream({"microscope_menu", "controls", "channel_controls", "stage_view",
                                              "specimen_menu", "focus_drive", "display_controls"})


def test_a_new_specimen_resets_only_the_channel_cards():
    """G1: choosing a specimen switches on the channels its labels need (the cytoskeleton's Cy5), so the
    channel cards are rebuilt with it; the other imaging controls (multi-channel mode, lamp, ...) stay."""
    downstream = _downstream({"specimen_menu"})
    assert "channel_controls" in downstream
    assert "controls" not in downstream
