"""Checks of the browser-build pieces that pytest can verify without a browser."""

import importlib.util
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _build_web():
    spec = importlib.util.spec_from_file_location("build_web", ROOT / "scripts" / "build_web.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def test_build_info_reads_pyodide_and_browser_package_versions():
    build_web = _build_web()
    js = ['x="https://cdn.jsdelivr.net/pyodide/v0.27.7/full/"', "pyodide/v0.27.7/full/pyodide.js", "no version"]
    assert build_web.pyodide_versions(js) == ["0.27.7"]
    index = (r'notebookCode: "# dependencies = [\\"anywidget==0.11.0\\", \\"numpy==2.4.3\\", '
             r'\\"microscope_sim @ ../public/wheels/microscope_sim-0.0.0-py3-none-any.whl\\"]\\n"')
    assert build_web.browser_packages(index) == {"anywidget": "0.11.0", "numpy": "2.4.3"}
    assert build_web.browser_packages("no header") == {}


def test_lock_file_pins_every_runtime_package():
    """uv.lock exists and pins the packages the app needs (CI installs from it with --locked)."""
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = {package["name"]: package["version"] for package in lock["package"] if "version" in package}
    runtime = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    for name in runtime:
        assert re.match(r"[A-Za-z0-9_-]+", name).group(0).lower() in locked
