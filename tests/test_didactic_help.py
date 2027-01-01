"""Every UI control must have a complete didactic help entry (CLAUDE.md rule)."""

import ast
from pathlib import Path

import pytest

from microscope_sim.didactic_help import HELP

APP_FILES = sorted(Path(__file__).resolve().parents[1].joinpath("app").glob("*.py"))
NOT_STUDENT_CONTROLS = {"refresh", "dictionary"}  # invisible idle timer; the controls container
DISPLAY_ONLY = {"live_notes", "live_lens", "live_details", "live_readout", "live_results", "live_zstack", "live_timelapse", "live_acquire", "live_results_info"}  # widgets that only show changing text, no input


def _is_mo_ui_call(node: ast.AST) -> bool:
    """True for calls like mo.ui.slider(...), and for mo.download(...) (a button too)."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
        return False
    if isinstance(node.func.value, ast.Name):
        return node.func.value.id == "mo" and node.func.attr == "download"
    return (
        isinstance(node.func.value, ast.Attribute)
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
    assert len(entry.physics + entry.image + entry.trade_offs) <= 500  # stays readable in a tooltip


def test_greyed_out_reasons_belong_to_controls_and_fill_in():
    from microscope_sim.didactic_help import DISK_GREYED_OUT_REASONS, GREYED_OUT_REASONS, LSCM_GREYED_OUT_REASONS

    for control_id, reason in (*GREYED_OUT_REASONS.items(), *DISK_GREYED_OUT_REASONS.items(),
                               *LSCM_GREYED_OUT_REASONS.items()):
        assert control_id in HELP
        assert reason.format(working_distance_mm=16.0).strip()


def test_thick_specimen_note_names_transmitted_light_not_fluorescence():
    """B23: the note under Illumination for thick specimens explains why *transmitted light* is off;
    it must not read as if fluorescence ignored the scattering in the sample."""
    from microscope_sim.didactic_help import GREYED_OUT_REASONS

    note = GREYED_OUT_REASONS["illumination"]
    assert note.startswith("Transmitted light (brightfield, phase contrast, DIC)")
    assert "Fluorescence only" not in note


def test_immersion_is_greyed_out_exactly_when_no_drop_reaches_the_lens():
    """The app greys out the immersion medium when the working distance exceeds what a drop can
    bridge; that must be the same rule the physics uses (aberrations.medium_at_lens)."""
    from microscope_sim.aberrations import medium_at_lens
    from microscope_sim.presets import AIR, IMMERSION_MEDIA, MAX_IMMERSION_BRIDGE_MM, OBJECTIVES

    for objective in OBJECTIVES.values():
        greyed = objective.working_distance_mm > MAX_IMMERSION_BRIDGE_MM
        ignores_drop = all(medium_at_lens(objective, m) == AIR for m in IMMERSION_MEDIA.values())
        assert greyed == ignores_drop, objective.name


def test_panel_notes_fill_in_with_the_real_camera():
    from microscope_sim.didactic_help import CAMERA_FACTS, CAMERA_SHOW_ALL_NOTE, HIDDEN_SETTING_NOTE
    from dataclasses import replace

    from microscope_sim.presets import SCMOS_CAMERA as cam

    curve = replace(cam, name="QE-curve camera", qe_curve=((400.0, 0.5), (550.0, 0.8), (700.0, 0.6)))
    for kind, camera in (("one_qe", cam), ("qe_curve", curve), ("one_qe", cam.in_mode("12-bit high gain"))):
        facts = CAMERA_FACTS[kind].format(
            name=camera.name, pixel_um=camera.pixel_size_um, bits=camera.bit_depth, max_adu=camera.max_adu,
            qe_percent=100 * camera.quantum_efficiency, read_noise_e=camera.read_noise_e, gain=camera.gain_e_per_adu,
            mode=camera.gain_mode, offset=camera.offset_adu,
            range_e=(camera.max_adu - camera.offset_adu) * camera.gain_e_per_adu)
        assert f"{camera.max_adu:,}" in facts and f"{100 * camera.quantum_efficiency:.0f} %" in facts
    assert "12-bit high gain" in facts and "100-level offset" in facts and "~999 e" in facts  # (4095 - 100) x 0.25 e
    assert "2 x 2" in HIDDEN_SETTING_NOTE.format(label=HELP["binning"].label, value="2 x 2")
    assert "Show all" in CAMERA_SHOW_ALL_NOTE


def test_no_excitation_notes_fill_in():
    from microscope_sim.didactic_help import NO_EXCITATION_NOTES

    values = dict(lines="561 nm", cube="GFP", bands="470-500 nm", suggestion="the 488 nm line")
    notes = {kind: NO_EXCITATION_NOTES[kind].format(**values) for kind in ("blocked", "no_laser")}
    assert all("488 nm" in note and "read noise" in note for note in notes.values())
    assert "561 nm" in notes["blocked"] and "470-500 nm" in notes["blocked"]


def test_specimen_notes_belong_to_specimens_and_stay_short():
    from microscope_sim.didactic_help import SPECIMEN_NOTES
    from microscope_sim.microscope import SPECIMEN_FACTORIES

    for name, note in SPECIMEN_NOTES.items():
        assert name in SPECIMEN_FACTORIES
        assert 0 < len(note) < 700


def test_immersion_notes_name_the_objectives_own_liquid():
    """B12: a water lens in air must ask for water, not oil; every immersion lens has its words."""
    from microscope_sim.didactic_help import IMMERSION_LIQUIDS, IMMERSION_WARNINGS
    from microscope_sim.presets import AIR, OBJECTIVES

    for objective in OBJECTIVES.values():
        if objective.immersion != AIR:
            assert objective.immersion.name in IMMERSION_LIQUIDS, objective.name
    for status in ("missing", "wrong_liquid"):
        liquid, lens = IMMERSION_LIQUIDS["Water"]
        text = IMMERSION_WARNINGS[status].format(liquid=liquid, lens=lens, na_eff=1.0, rms_waves=19.0)
        assert "water" in text and "oil" not in text, text
    for medium, other in (("Water", "oil"), ("Immersion oil", "water")):  # P9: names the drop applied
        text = IMMERSION_WARNINGS["liquid_on_dry_lens"].format(liquid=IMMERSION_LIQUIDS[medium][0], rms_waves=2.0)
        assert IMMERSION_LIQUIDS[medium][0] in text and other not in text, text


def test_download_buttons_have_short_labels_and_list_the_contents_in_the_tooltip():
    """G2 (#110): the long contents list made the buttons untidy; it lives in the tooltip."""
    for key in ("snapshot_download", "zstack_download"):
        entry = HELP[key]
        assert entry.label.endswith("(.zip)") and len(entry.label) <= 25, entry.label
        assert "TIFF" in entry.physics and "metadata.csv" in entry.physics


def test_the_focus_tooltip_says_the_readout_is_travel_not_depth():
    """G3 (#117): the same reading shows different depths with a dry, water or oil lens."""
    physics = HELP["focus_drive"].physics
    assert "travel, not depth" in physics
    assert all(number in physics for number in ("1.46", "1.0", "0.74"))


def test_the_photobleaching_switch_says_it_does_not_stop_light_damage():
    """Issue #151: light damage of live cells is always simulated; the switch's help and the warnings say so."""
    from microscope_sim.didactic_help import PHOTOTOXICITY_WARNINGS
    assert "Light damage to live cells is simulated even when off" in HELP["photobleaching"].trade_offs
    assert "light damage is simulated anyway" in PHOTOTOXICITY_WARNINGS["bleaching_off"]
