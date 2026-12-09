"""Every UI control must have a complete didactic help entry (CLAUDE.md rule)."""

import ast
from pathlib import Path

import pytest

from microscope_sim.didactic_help import HELP

APP_FILES = sorted(Path(__file__).resolve().parents[1].joinpath("app").glob("*.py"))
NOT_STUDENT_CONTROLS = {"refresh", "dictionary"}  # invisible idle timer; the controls container
DISPLAY_ONLY = {"live_notes", "live_details", "live_readout", "live_results", "live_zstack"}  # widgets that only show changing text, no input


def _is_mo_ui_call(node: ast.AST) -> bool:
    """True for calls like mo.ui.slider(...)."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "ui"
        and isinstance(node.func.value.value, ast.Name)
        and node.func.value.value.id == "mo"
    )


def _help_key_in_label(call: ast.Call) -> str | None:
    """'x' if the control's label is built from HELP["x"] (e.g. label=HELP["x"].label)."""
    for keyword in call.keywords:
        if keyword.arg != "label":
            continue
        for node in ast.walk(keyword.value):
            if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "HELP"
                    and isinstance(node.slice, ast.Constant)):
                return node.slice.value
    return None


def _controls(tree: ast.AST) -> tuple[list[ast.Call], dict[int, str]]:
    """All mo.ui calls, and the help id of each: the HELP key its label is
    built from (works for controls created in loops), else its key inside
    mo.ui.dictionary({...}), or the variable it is assigned to
    (e.g. `stage_view = mo.ui.anywidget(...)`)."""
    calls = [n for n in ast.walk(tree) if _is_mo_ui_call(n) and n.func.attr not in NOT_STUDENT_CONTROLS]
    keyed = {id(call): key for call in calls if (key := _help_key_in_label(call)) is not None}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if _is_mo_ui_call(node.value):
                keyed.setdefault(id(node.value), node.targets[0].id)  # a HELP label key comes first
        if _is_mo_ui_call(node) and node.func.attr == "dictionary" and isinstance(node.args[0], ast.Dict):
            node = node.args[0]  # only dicts wrapped in mo.ui.dictionary are reactive
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and _is_mo_ui_call(value):
                    keyed.setdefault(id(value), key.value)
    return calls, keyed


def test_app_files_exist():
    assert APP_FILES


@pytest.mark.parametrize("path", APP_FILES, ids=lambda p: p.name)
def test_every_ui_control_has_a_help_entry(path):
    calls, keyed = _controls(ast.parse(path.read_text(encoding="utf-8")))
    for call in calls:
        if keyed.get(id(call)) in DISPLAY_ONLY:
            continue
        assert id(call) in keyed, f"{path.name}:{call.lineno}: create controls inside mo.ui.dictionary({...}) or assign them to a variable"
        assert keyed[id(call)] in HELP, f"{path.name}:{call.lineno}: no HELP entry '{keyed[id(call)]}'"


@pytest.mark.parametrize("control_id", list(HELP))
def test_help_entries_answer_all_three_questions(control_id):
    entry = HELP[control_id]
    for text in (entry.label, entry.physics, entry.image, entry.trade_offs):
        assert text.strip()
    assert len(entry.physics + entry.image + entry.trade_offs) < 700  # stays readable in a tooltip
