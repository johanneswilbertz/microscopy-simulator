"""F1: the problem report and its GitHub link (src/microscope_sim/problem_report.py)."""

from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from microscope_sim import problem_report as pr
from microscope_sim.microscope import AcquisitionSettings

ROOT = Path(__file__).resolve().parents[1]


def _settings(**changes) -> AcquisitionSettings:
    base = dict(specimen_name="Fixed cells (DAPI, EGFP, mCherry)", objective_name="63x / 1.40 Oil", focus_um=1.5,
                laser_power_mw=(0.05,), exposure_ms=100.0, stage_xy_um=(14.3, -25.1))
    return AcquisitionSettings(**{**base, **changes})


def test_settings_lines_name_the_sample_the_lens_and_every_frame():
    acquisitions = {"DAPI": _settings(filter_cube_name="DAPI (405 / 450-50)", lasers_on_nm=(405.0,)),
                    "GFP": _settings(laser_power_mw=(0.2,))}
    lines = pr.settings_lines("Teaching microscope", acquisitions, {"shutter": "Open (live)"})
    text = "\n".join(lines)
    for expected in ("microscope: Teaching microscope", "specimen: Fixed cells", "objective: 63x / 1.40 Oil",
                     "focus: +1.50 µm", "stage: +14.3, -25.1 µm", "frame DAPI: DAPI (405 / 450-50); 405 nm at 0.05 mW",
                     "frame GFP: GFP (488 / 525-50); 488 nm at 0.2 mW; 100 ms", "shutter: Open (live)"):
        assert expected in text, expected
    assert all(": " in line for line in lines)  # short key: value lines


def test_transmitted_light_and_leds_are_described_by_their_own_light():
    lamp = pr.settings_lines("Teaching microscope", {"Camera": _settings(
        illumination="Transmitted light", lasers_on_nm=(), condenser="DIC", lamp_percent=30.0)})
    assert any("condenser: DIC" in line for line in lamp) and any("lamp 30 %" in line for line in lamp)
    leds = pr.settings_lines("LED widefield microscope", {"GFP": _settings(lasers_on_nm=(), leds_on_nm=(470.0,),
                                                                led_intensity_percent=(12.0,))})
    assert any("LED 470 nm at 12 %" in line for line in leds)


def test_a_long_error_keeps_its_end():
    traceback = "Traceback (most recent call last):\n" + "\n".join(f'  File "x.py", line {i}' for i in range(200))
    short = pr.short_error(traceback + "\nKeyError: 'missing'")
    assert short.endswith("KeyError: 'missing'") and len(short) <= pr.ERROR_CHARS
    assert len(short.splitlines()) <= pr.ERROR_LINES


def test_the_report_says_when_no_error_was_seen():
    report = pr.compose_report("specimen: Beads", "0.1.0 (abc1234)", "Edge 131", "")
    assert report.startswith("version: 0.1.0 (abc1234)\nbrowser: Edge 131")
    assert "specimen: Beads" in report and report.endswith("last Python error:\nnone seen")


def test_the_link_opens_the_issue_form_with_the_report_filled_in():
    url = pr.issue_url("specimen: Beads\nfocus: +1.50 µm")
    parts = urlsplit(url)
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == pr.REPOSITORY_URL + "/issues/new"
    query = parse_qs(parts.query)
    assert query["template"] == [pr.ISSUE_FORM] and query["labels"] == [pr.ISSUE_LABEL]
    assert query[pr.REPORT_FIELD] == ["specimen: Beads\nfocus: +1.50 µm"]


def test_a_report_too_long_for_a_link_is_shortened():
    url = pr.issue_url("x" * 20_000)
    assert len(url) <= pr.MAX_URL_CHARS
    assert parse_qs(urlsplit(url).query)[pr.REPORT_FIELD][0].endswith("(shortened)")


def test_the_issue_form_has_the_field_the_link_fills_in():
    form = (ROOT / ".github" / "ISSUE_TEMPLATE" / pr.ISSUE_FORM).read_text(encoding="utf-8")
    assert f"id: {pr.REPORT_FIELD}\n" in form and f'labels: ["{pr.ISSUE_LABEL}"]' in form
    assert "This report is public" in form
