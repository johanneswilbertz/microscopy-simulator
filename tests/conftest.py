"""Shared pytest options.

The end-to-end browser tests (tests/browser/) load the real browser version of
the app in a headless Edge or Chrome and take 10-20 minutes, so they only run
when asked for:

    .venv\\Scripts\\python -m pytest tests/browser --browser            (builds site/ first)
    .venv\\Scripts\\python -m pytest tests/browser --browser --site site  (uses an existing build)
"""

import pytest


def pytest_addoption(parser):
    parser.addoption("--browser", action="store_true", help="run the end-to-end browser tests (slow)")
    parser.addoption("--site", default=None, help="use this already built site/ folder instead of building one")


def pytest_configure(config):
    config.addinivalue_line("markers", "browser: end-to-end test in a headless browser (needs --browser)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--browser"):
        return
    skip = pytest.mark.skip(reason="end-to-end browser test: run with --browser")
    for item in items:
        if "browser" in item.keywords:
            item.add_marker(skip)
