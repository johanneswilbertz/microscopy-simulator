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
DISPLAY_ONLY = {"display_controls", "display_range", "manual_display_range", "manual_display_from_image"}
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
