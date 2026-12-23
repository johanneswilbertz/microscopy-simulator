"""A small headless-browser driver for the end-to-end tests (no extra package).

It starts Edge or Chrome with its DevTools remote-control port, and talks to it
over one websocket (the `websockets` library already comes with marimo). A
background thread reads every message, so browser events never pile up. The
page and each of its web workers (marimo runs Python in a worker) are attached
in "flat" mode, so console errors and uncaught exceptions from Python in the
browser are collected in `Browser.errors`.
"""

import base64
import html
import itertools
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

from websockets.sync.client import connect

# Where Edge and Chrome usually live; BROWSER_PATH overrides the search.
_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]
_STDERR_STYLE = "color:red; padding:2px 0; border-radius:2px; font-weight:bold"
_NAMES = ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge", "msedge"]

# Helpers injected into every page call: search through marimo's shadow DOMs.
_DEEP_JS = """
function deepAll(sel, root=document) { let out = [...root.querySelectorAll(sel)];
  for (const el of root.querySelectorAll('*')) if (el.shadowRoot) out = out.concat(deepAll(sel, el.shadowRoot));
  return out; }
function deepText() { let t = (document.body && document.body.innerText) || '';  // also the text inside nested widgets
  for (const el of deepAll('*')) if (el.shadowRoot)
    t += '\\n' + [...el.shadowRoot.children].map(c => c.innerText || '').join('\\n');
  return t; }
"""


def _readable(text: str) -> str:
    """marimo reports a Python exception as JSON with an HTML traceback: make it plain text."""
    start = text.find('{"type"')
    if start < 0:
        return text.replace("%c", "").replace(_STDERR_STYLE, "").strip()
    try:
        report = json.loads(text[start:])
    except ValueError:
        return text[start:]
    traceback = html.unescape(re.sub(r"<[^>]+>", "", report.get("traceback", "")))
    return f"{report.get('exception_type')}: {report.get('msg')}\n{traceback}".strip()


def _ci_flags() -> list[str]:
    """On Linux CI runners Chrome's sandbox may be unavailable (no user namespaces)."""
    return ["--no-sandbox"] if os.environ.get("CI") and os.name == "posix" else []


def find_browser() -> str | None:
    """Path of an installed Edge or Chrome, or None."""
    if os.environ.get("BROWSER_PATH"):
        return os.environ["BROWSER_PATH"]
    for path in _CANDIDATES:
        if Path(path).exists():
            return path
    return next(filter(None, map(shutil.which, _NAMES)), None)


class Browser:
    """One headless browser with one page; `js` evaluates JavaScript in the page."""

    def __init__(self, executable: str, width_px: int = 1400, height_px: int = 1000):
        self._profile = tempfile.TemporaryDirectory(prefix="e2e-browser-", ignore_cleanup_errors=True)
        self._process = subprocess.Popen(
            [executable, "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={self._profile.name}",
             f"--window-size={width_px},{height_px}", "--no-first-run", "--no-default-browser-check",
             "--disable-extensions", "--disable-gpu", *_ci_flags(), "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self._ws = connect(self._browser_url(), max_size=None, ping_interval=None).__enter__()  # closed in close()
        self._ids = itertools.count(1)
        self._replies: dict[int, dict] = {}
        self._lock = threading.Condition()
        self.errors: list[str] = []
        self.workers: list[str] = []  # sessions of the page's web workers, newest last (Python runs in one)
        threading.Thread(target=self._read, daemon=True).start()
        target = self.call("Target.createTarget", session=None, url="about:blank")["targetId"]
        self.session = self.call("Target.attachToTarget", session=None, targetId=target, flatten=True)["sessionId"]
        self._watch(self.session)

    def _browser_url(self, timeout_s: float = 30.0) -> str:
        """The browser writes its chosen port to DevToolsActivePort in the profile."""
        port_file = Path(self._profile.name) / "DevToolsActivePort"
        deadline = time.monotonic() + timeout_s
        while not port_file.exists() or not port_file.read_text().strip():
            if time.monotonic() > deadline:
                raise RuntimeError("the browser did not open its DevTools port")
            time.sleep(0.1)
        port = port_file.read_text().split()[0]
        return json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version"))["webSocketDebuggerUrl"]

    def _watch(self, session: str) -> None:
        """Collect console errors and exceptions of a page or worker; attach its workers too."""
        self.call("Runtime.enable", session=session, wait=False)
        self.call("Target.setAutoAttach", session=session, wait=False,
                  autoAttach=True, waitForDebuggerOnStart=False, flatten=True)

    def _read(self) -> None:
        """Background reader: replies go to `call`, events are handled at once."""
        try:
            for raw in self._ws:
                message = json.loads(raw)
                if "id" in message:
                    with self._lock:
                        self._replies[message["id"]] = message
                        self._lock.notify_all()
                else:
                    self._event(message)
        except Exception:  # connection closed at the end of the run
            pass

    def _event(self, message: dict) -> None:
        method, params = message.get("method"), message.get("params", {})
        if method == "Target.attachedToTarget":
            if "worker" in params.get("targetInfo", {}).get("type", ""):
                self.workers.append(params["sessionId"])
            self._watch(params["sessionId"])
        elif method == "Runtime.exceptionThrown":
            details = params["exceptionDetails"]
            self.errors.append(details.get("exception", {}).get("description") or details.get("text", ""))
        elif method == "Runtime.consoleAPICalled":
            text = " ".join(str(a.get("value", a.get("description", ""))) for a in params["args"])
            if params.get("type") == "error" or "[STDERR]" in text:  # marimo relays Python's stderr as a log
                self.errors.append(_readable(text))

    def call(self, method: str, session: str | None = "page", wait: bool = True, timeout_s: float = 60.0, **params):
        """Send one DevTools command to the page (default), a worker session, or the browser
        itself (session=None); return its result (or None if `wait` is False)."""
        message_id = next(self._ids)
        message = {"id": message_id, "method": method, "params": params}
        if session is not None:
            message["sessionId"] = self.session if session == "page" else session
        self._ws.send(json.dumps(message))
        if not wait:
            return None
        with self._lock:
            if not self._lock.wait_for(lambda: message_id in self._replies, timeout_s):
                raise TimeoutError(f"no reply to {method}")
            reply = self._replies.pop(message_id)
        if "error" in reply:
            raise RuntimeError(f"{method}: {reply['error']}")
        return reply["result"]

    def js(self, expression: str):
        """Evaluate JavaScript in the page (with deepAll/deepText available) and return its value."""
        result = self.call("Runtime.evaluate", expression=_DEEP_JS + expression, returnByValue=True,
                           awaitPromise=True)
        if "exceptionDetails" in result:
            details = result["exceptionDetails"]
            raise RuntimeError(details.get("exception", {}).get("description") or details.get("text", "JavaScript error"))
        return result["result"].get("value")

    def screenshot(self, path: Path) -> None:
        path.write_bytes(base64.b64decode(self.call("Page.captureScreenshot", format="png")["data"]))

    def close(self) -> None:
        try:
            self.call("Browser.close", session=None, wait=False)
        except Exception:
            pass
        self._ws.close()
        try:
            self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._process.kill()
        self._profile.cleanup()
