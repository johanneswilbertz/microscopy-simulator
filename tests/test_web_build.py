"""Checks of the browser-build pieces that pytest can verify without a browser."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_boot_screen_disappears_when_the_app_is_ready():
    """The startup screen waits for a text the app shows once ready; both must match."""
    boot = (ROOT / "scripts" / "boot_screen.html").read_text(encoding="utf-8")
    ready_text = re.search(r'READY_TEXT = "([^"]+)"', boot).group(1)
    assert ready_text in (ROOT / "app" / "microscope_app.py").read_text(encoding="utf-8")


def test_app_declares_its_browser_packages():
    """marimo installs only packages listed in the notebook header in the browser."""
    app = (ROOT / "app" / "microscope_app.py").read_text(encoding="utf-8")
    header = app.split("# ///", 2)[1]
    for package in ("anywidget", "numpy", "pillow", "scipy"):
        assert f'"{package}' in header
