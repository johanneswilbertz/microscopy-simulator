"""Fixtures of the end-to-end browser tests: build (or reuse) site/, serve it on a free
local port, start one headless browser for the whole run and open the app once."""

import functools
import http.server
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from app_driver import App
from cdp import Browser, find_browser

ROOT = Path(__file__).resolve().parents[2]
SCREENSHOTS = ROOT / "e2e-screenshots"


@pytest.fixture(scope="session")
def site_dir(request) -> Path:
    """The browser build: --site DIR, or built now with scripts/build_web.py."""
    given = request.config.getoption("--site")
    if given:
        site = Path(given).resolve()
    else:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "build_web.py")], check=True, cwd=ROOT)
        site = ROOT / "site"
    assert (site / "index.html").exists(), f"no browser build in {site}"
    return site


@pytest.fixture(scope="session")
def site_url(site_dir):
    """Serve the site like GitHub Pages does (static files) on a free local port."""
    handler = functools.partial(_QuietHandler, directory=str(site_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/"
    server.shutdown()


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture(scope="session")
def browser():
    executable = find_browser()
    if executable is None:
        pytest.fail("no Edge or Chrome found: install one or set BROWSER_PATH")
    browser = Browser(executable)
    yield browser
    browser.close()


@pytest.fixture(scope="session")
def app(browser, site_url) -> App:
    app = App(browser)
    app.open(site_url)
    # The display starts in Auto contrast (B8): each new frame is stretched on its own, so a flat
    # (failed or empty) image shows as flat. Tests that switch photobleaching on switch it off again.
    return app


@pytest.fixture(autouse=True)
def no_browser_errors(request, browser):
    """Every test fails if Python or JavaScript in the browser reported an error meanwhile;
    on any failure, a screenshot goes to e2e-screenshots/."""
    start = len(browser.errors)
    yield
    new = browser.errors[start:]
    failed = getattr(request.node, "rep_call", None) is not None and request.node.rep_call.failed
    if new or failed:
        SCREENSHOTS.mkdir(exist_ok=True)
        name = "".join(c if c.isalnum() else "_" for c in request.node.name)[:120]
        browser.screenshot(SCREENSHOTS / f"{name}.png")
    if not failed:  # a failed test already reports the errors it saw
        assert not new, "errors in the browser:\n\n" + "\n\n".join(new)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if report.when == "call":
        item.rep_call = report
    return report
