"""F1 "Report a problem": the text of a problem report and the GitHub link that carries it.

The simulator is a static web page, so it cannot file a GitHub issue by itself: GitHub's API
needs an access token, and anything in the page can be read by anyone. Instead the app opens
GitHub's *New issue* page with the report already filled in by the link (an issue form,
`.github/ISSUE_TEMPLATE/bug_from_app.yml`), or copies the same report for an e-mail to the
teacher. The person sees exactly what is posted and submits it themselves.

Python knows the settings; only the browser knows its own name, the build (build-info.json)
and the last Python error printed to its console. So the app sends `settings_text` and
`issue_url_base` to the page, and the page's button completes the report in the layout of
`compose_report` and appends it to the link, as `issue_url` does.
"""

from urllib.parse import quote, urlencode

from .microscope import AcquisitionSettings

REPOSITORY_URL = "https://github.com/johanneswilbertz/microscopy-simulator"
ISSUE_FORM = "bug_from_app.yml"  # .github/ISSUE_TEMPLATE/
ISSUE_LABEL = "bug"
ISSUE_TITLE = "Problem in the simulator"
REPORT_FIELD = "report"  # id of the issue-form field that the link fills in
MAX_URL_CHARS = 7500  # links much longer than ~8,000 characters are refused
ERROR_LINES, ERROR_CHARS = 15, 1500  # a traceback's end says where it failed


def _number(value: float) -> str:
    return f"{value:g}"


def _light(settings: AcquisitionSettings) -> str:
    """The light of one frame: lasers in mW, LEDs in %, or the lamp."""
    if settings.transmitted:
        return f"lamp {_number(settings.lamp_percent)} %"
    if settings.leds_on_nm:
        values = settings.led_intensity_percent
        values = values if isinstance(values, tuple) else (values,) * len(settings.leds_on_nm)
        return ", ".join(f"LED {nm:.0f} nm at {_number(v)} %" for nm, v in zip(settings.leds_on_nm, values))
    powers = settings.laser_power_mw
    powers = powers if isinstance(powers, tuple) else (powers,) * len(settings.lasers_on_nm)
    return ", ".join(f"{nm:.0f} nm at {_number(p)} mW" for nm, p in zip(settings.lasers_on_nm, powers)) or "no light"


def settings_lines(microscope_name: str, acquisitions: dict[str, AcquisitionSettings],
                   extras: dict[str, str] | None = None) -> list[str]:
    """The settings as short `key: value` lines: what the microscope and sample were, then one
    line per recorded frame ("Camera" in single-channel mode, else one per channel)."""
    first = next(iter(acquisitions.values()))
    lines = [
        f"microscope: {microscope_name}",
        f"specimen: {first.specimen_name}",
        f"objective: {first.objective_name}",
        f"immersion: {first.immersion_name or 'the objective’s own'}",
        f"illumination: {first.illumination}",
        f"focus: {first.focus_um:+.2f} µm",
        f"stage: {first.stage_xy_um[0]:+.1f}, {first.stage_xy_um[1]:+.1f} µm",
        f"binning: {first.binning} x {first.binning}",
    ]
    if first.point_scan:
        scan = first.scan
        pinhole = "open" if scan.pinhole_au is None else f"{_number(scan.pinhole_au)} AU"
        detection = ("photon counting" if scan.photon_counting
                     else f"{_number(scan.gain_v)} V, offset {_number(scan.offset_percent)} %")
        lines.append(f"scan: pinhole {pinhole}, dwell {_number(scan.pixel_dwell_us)} µs, {scan.averaging}x averaging, "
                     f"zoom {_number(scan.zoom)}, {'bidirectional' if scan.bidirectional else 'unidirectional'}, "
                     f"{scan.detector_name} {detection}, {scan.bits} bit")
    if first.transmitted:
        lines.append(f"condenser: {first.condenser}, NA {first.condenser_na:.2f}, DIC bias "
                     f"{_number(first.dic_bias_nm)} nm")
    for name, settings in acquisitions.items():
        lines.append(f"frame {name}: {settings.filter_cube_name}; {_light(settings)}; "
                     f"{_number(settings.exposure_ms)} ms")
    lines += [f"{key}: {value}" for key, value in (extras or {}).items()]
    return lines


def short_error(text: str) -> str:
    """The end of an error message (a traceback ends with where and why it failed)."""
    lines = [line for line in text.strip().splitlines() if line.strip()]
    kept = "\n".join(lines[-ERROR_LINES:])
    return kept[-ERROR_CHARS:]


def compose_report(settings_text: str, version: str, browser: str, error: str) -> str:
    """The report as posted: build, browser, the settings, and the last error (if any)."""
    error_text = short_error(error) if error.strip() else "none seen"
    return (f"version: {version}\nbrowser: {browser}\n\n{settings_text}\n\n"
            f"last Python error:\n{error_text}")


def issue_url_base(title: str = ISSUE_TITLE) -> str:
    """GitHub's New issue page for the app's issue form, with title and label filled in."""
    query = urlencode({"template": ISSUE_FORM, "labels": ISSUE_LABEL, "title": title}, quote_via=quote)
    return f"{REPOSITORY_URL}/issues/new?{query}"


def issue_url(report: str, title: str = ISSUE_TITLE) -> str:
    """The link that opens a filled-in issue; a report too long for a link is cut at its end."""
    base = f"{issue_url_base(title)}&{REPORT_FIELD}="
    while len(base + quote(report, safe="")) > MAX_URL_CHARS:
        report = report[: int(len(report) * 0.9)].rstrip() + "\n(shortened)"
    return base + quote(report, safe="")
