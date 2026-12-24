"""Drive the microscope app like a student: pick from dropdowns, click tabs, radios and
buttons by their visible labels, press the arrow keys, and read the live image."""

import base64
import io
import json
import time

import numpy as np
from PIL import Image

from cdp import Browser

READY_TEXT = "Drag the image to move the stage"  # shown by the app once ready (see boot_screen.html)
PREVIEW_TEXT = "Preview:"  # shown while the exact optics are still being computed

# Finds a visible marimo control by the label text it starts with (controls live in shadow DOMs).
_CONTROL_JS = """
function visible(el) { return el && el.getClientRects().length > 0; }
function control(label, selector) {
  for (const host of deepAll('marimo-ui-element')) {
    const el = host.firstElementChild, root = el && el.shadowRoot;
    if (!root || !(root.textContent || '').trim().startsWith(label)) continue;
    const found = deepAll(selector, root).filter(visible);
    if (found.length) return found;
  }
  return [];
}
"""


class App:
    def __init__(self, browser: Browser):
        self.browser = browser

    # --- waiting and reading -------------------------------------------------------
    def js(self, expression: str):
        return self.browser.js(_CONTROL_JS + expression)

    def python(self, code: str, timeout_s: float = 120.0):
        """Run Python in the browser's worker (Pyodide) and return the value of its last line."""
        reply = self.browser.call("Runtime.evaluate", session=self.browser.workers[-1], timeout_s=timeout_s,
                                  returnByValue=True, expression=f"globalThis.pyodide.runPython({json.dumps(code)})")
        if "exceptionDetails" in reply:
            raise RuntimeError(reply["exceptionDetails"].get("exception", {}).get("description", "Python failed"))
        return reply["result"].get("value")

    def text(self) -> str:
        return self.js("deepText()") or ""

    def wait(self, condition, timeout_s: float, what: str, poll_s: float = 0.5):
        """Poll until `condition()` is true; fail with `what` (and any browser errors) after the timeout."""
        deadline, errors_before, last_problem = time.monotonic() + timeout_s, len(self.browser.errors), None
        while time.monotonic() < deadline:
            if len(self.browser.errors) > errors_before:  # Python failed: no need to wait any longer
                raise AssertionError(f"error in the browser while waiting for {what}:\n\n"
                                     + "\n\n".join(self.browser.errors[errors_before:]))
            try:
                if condition():
                    return
            except RuntimeError as problem:  # e.g. the page is still loading: not ready yet
                last_problem = problem
            time.sleep(poll_s)
        raise AssertionError(f"timed out after {timeout_s:.0f} s waiting for {what}"
                             + (f" (last JavaScript error: {last_problem})" if last_problem else ""))

    def open(self, url: str, timeout_s: float = 600.0) -> None:
        """Load the page and wait until Python in the browser has drawn the first image."""
        self.browser.call("Page.enable")
        self.browser.call("Page.navigate", url=url)
        self.wait(lambda: READY_TEXT in self.text() and self.image_signature(), timeout_s, "the app to start")

    def image_signature(self) -> str:
        """A short fingerprint of the images shown (it changes whenever a new frame is shown)."""
        return self.js("deepAll('img').filter(i=>i.src.startsWith('data:image/png') && visible(i))"
                       ".map(i=>i.src.length + ':' + i.src.slice(-48)).join('|')") or ""

    def image(self) -> np.ndarray:
        """The main image as the student sees it (grey levels or RGB): the largest one shown, not a
        channel thumbnail."""
        src = self.js("deepAll('img').filter(i=>i.src.startsWith('data:image/png') && visible(i))"
                      ".sort((a,b)=>b.getBoundingClientRect().width-a.getBoundingClientRect().width)[0].src")
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(src.split(",", 1)[1]))))

    def settle(self, before: str | None, timeout_s: float, what: str) -> None:
        """After a change: wait for a new image (unless `before` is None), then for the exact one."""
        if before is not None:
            self.wait(lambda: self.image_signature() not in ("", before), timeout_s, f"a new image ({what})")
        self.wait(lambda: PREVIEW_TEXT not in self.text(), timeout_s, f"the exact image ({what})")

    # --- acting ----------------------------------------------------------------------
    def _click_at(self, finder: str, what: str, block: str = "center") -> None:
        """Real mouse click (press and release) in the middle of the element `finder` returns.
        The mouse first leaves the page, so no help card (shown on hover) covers the target.
        `block="end"` scrolls the target to the bottom of the window: below the pinned image."""
        self.browser.call("Input.dispatchMouseEvent", type="mouseMoved", x=1, y=1)
        time.sleep(0.4)
        box = self.js(f"(()=>{{const e={finder}; if(!e) return null; e.scrollIntoView({{block:'{block}'}});"
                      "const r=e.getBoundingClientRect(); return [r.x + r.width/2, r.y + r.height/2]})()")
        assert box, f"could not find {what}"
        for kind in ("mousePressed", "mouseReleased"):
            self.browser.call("Input.dispatchMouseEvent", type=kind, x=box[0], y=box[1], button="left", clickCount=1)

    def tab(self, name: str) -> None:
        """Open a tab of the control panel or of the image (Live / Results). "Results" also finds
        "Results (3)": the tab shows how many acquisitions it holds."""
        finder = (f"deepAll('[role=tab]').filter(visible).find(t=>t.innerText.trim()==={json.dumps(name)}"
                  f" || t.innerText.trim().startsWith({json.dumps(name + ' (')}))")
        self._click_at(finder, f"the tab {name!r}")
        self.wait(lambda: self.js(f"{finder}.getAttribute('aria-selected')") == "true", 10, f"tab {name!r}")

    def open_tabs(self) -> list[str]:
        """Names of the tabs shown as open (the image's Live / Results and the control panel's)."""
        return self.js("deepAll('[role=tab]').filter(visible)"
                       ".filter(t=>t.getAttribute('aria-selected')==='true').map(t=>t.innerText.trim())") or []

    def _control(self, label: str, selector: str) -> str:
        """JavaScript for the control; waits until it is shown (a new tab renders a moment later)."""
        found = f"control({json.dumps(label)}, {json.dumps(selector)})"
        self.wait(lambda: self.js(f"{found}.length > 0"), 15, f"the control {label!r}")
        return found

    def options(self, label: str) -> list[str]:
        self._control(label, "select")
        return self.js(f"[...control({json.dumps(label)}, 'select')[0].options].map(o=>o.text)")

    def selected(self, label: str) -> str:
        self._control(label, "select")
        return self.js(f"(()=>{{const s=control({json.dumps(label)}, 'select')[0]; return s.options[s.selectedIndex].text}})()")

    def select(self, label: str, option: str) -> None:
        """Choose `option` in the dropdown labelled `label`."""
        self._control(label, "select")
        done = self.js(f"""(()=>{{const s=control({json.dumps(label)}, 'select')[0]; if(!s) return 'no dropdown';
            const o=[...s.options].find(o=>o.text==={json.dumps(option)}); if(!o) return 'no option';
            s.value=o.value; s.dispatchEvent(new Event('change',{{bubbles:true}})); return 'ok'}})()""")
        assert done == "ok", f"{label!r} -> {option!r}: {done}"

    def slider_value(self, label: str) -> str:
        """The value a slider labelled `label` shows on its thumb (aria-valuetext, else aria-valuenow)."""
        finder = f"control({json.dumps(label)}, '[role=slider]')[0]"
        self._control(label, "[role=slider]")
        return self.js(f"(()=>{{const s={finder}; return s.getAttribute('aria-valuetext') || s.getAttribute('aria-valuenow')}})()")

    def slider_keys(self, label: str, steps: int) -> None:
        """Move a slider by `steps` positions with the arrow keys on its focused thumb (as a student can)."""
        self._control(label, "[role=slider]")
        self.js(f"control({json.dumps(label)}, '[role=slider]')[0].focus()")
        key = ("ArrowRight", 39) if steps > 0 else ("ArrowLeft", 37)
        for _ in range(abs(steps)):
            for kind in ("keyDown", "keyUp"):
                self.browser.call("Input.dispatchKeyEvent", type=kind, key=key[0], code=key[0],
                                  windowsVirtualKeyCode=key[1])
            time.sleep(0.2)
        self.js("document.activeElement && document.activeElement.blur()")

    def radio(self, label: str, option: str) -> None:
        self._control(label, "[role=radio]")
        finder = (f"control({json.dumps(label)}, '[role=radio]')"
                  f".find(r=>(r.getAttribute('aria-label')||r.value||r.parentElement.innerText).trim()==={json.dumps(option)})")
        self._click_at(finder, f"{option!r} in {label!r}")
        self.wait(lambda: self.js(f"{finder}.getAttribute('aria-checked')") == "true", 10, f"{label!r} = {option!r}")

    _TOGGLE = "input[type=checkbox], [role=checkbox], [role=switch]"

    def is_checked(self, label: str) -> bool:
        """State of the checkbox or switch labelled `label`."""
        finder = f"control({json.dumps(label)}, {json.dumps(self._TOGGLE)})[0]"
        self._control(label, self._TOGGLE)
        return bool(self.js(f"(()=>{{const c={finder}; return c.checked === true || "
                            f"c.getAttribute('aria-checked') === 'true'}})()"))

    def checkbox(self, label: str, checked: bool) -> None:
        """Tick (or untick) the checkbox or switch labelled `label`; nothing happens if it is already so."""
        finder = f"control({json.dumps(label)}, {json.dumps(self._TOGGLE)})[0]"
        self._control(label, self._TOGGLE)
        state = f"(()=>{{const c={finder}; return c.checked === true || c.getAttribute('aria-checked') === 'true'}})()"
        if bool(self.js(state)) != checked:
            self._click_at(finder, f"the checkbox {label!r}")
            self.wait(lambda: bool(self.js(state)) == checked, 10, f"{label!r} = {checked}")

    def button(self, label: str) -> None:
        self._control(label, "button")
        self._click_at(f"control({json.dumps(label)}, 'button')[0]", f"the button {label!r}")

    def drag_stage(self, dx_px: int, dy_px: int, steps: int = 8) -> None:
        """Drag the live image with the mouse by (dx_px, dy_px), like a student moving the stage."""
        center = self.js("(()=>{const i=deepAll('img').filter(i=>i.src.startsWith('data:image/png') && visible(i))"
                         ".sort((a,b)=>b.width-a.width)[0]; if(!i) return null; const r=i.getBoundingClientRect();"
                         " return [r.x + r.width/2, r.y + r.height/2]})()")
        assert center, "could not find the live image"
        x, y = center
        self.browser.call("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
        self.browser.call("Input.dispatchMouseEvent", type="mousePressed", x=x, y=y, button="left", clickCount=1)
        for i in range(1, steps + 1):
            self.browser.call("Input.dispatchMouseEvent", type="mouseMoved", x=x + dx_px * i / steps,
                              y=y + dy_px * i / steps, button="left", buttons=1)
            time.sleep(0.1)
        self.browser.call("Input.dispatchMouseEvent", type="mouseReleased", x=x + dx_px, y=y + dy_px,
                          button="left", clickCount=1)

    def thumbnails(self) -> list[dict]:
        """The visible channel thumbnails (B4): name, width in px, whether shown alone."""
        return self.js("deepAll('button[data-channel]').filter(visible).map(b=>({name: b.dataset.channel,"
                       " width: b.getBoundingClientRect().width, top: b.getBoundingClientRect().top,"
                       " solo: b.getAttribute('aria-pressed') === 'true'}))") or []

    def click_thumbnail(self, name: str) -> None:
        """Click a channel thumbnail: shows that channel alone, or the merge again."""
        self._click_at(f"deepAll('button[data-channel]').filter(visible).find(b=>b.dataset.channel==={json.dumps(name)})",
                       f"the {name} thumbnail", block="end")

    def box(self, selector: str) -> dict | None:
        """Position and size of the first visible element matching `selector` (in any shadow DOM)."""
        return self.js(f"(()=>{{const e=deepAll({json.dumps(selector)}).filter(visible)[0]; if(!e) return null;"
                       " const r=e.getBoundingClientRect(); return {x: r.x, y: r.y, width: r.width, height: r.height,"
                       " position: getComputedStyle(e).position}})()")

    _ACQUIRE = "button:not([role=switch])"  # the Acquire button, not the "Acquire as Z-stack" switch

    def acquire(self) -> None:
        """Click Acquire (above the control tabs)."""
        self._control("Acquire", self._ACQUIRE)
        self._click_at(f"control('Acquire', {json.dumps(self._ACQUIRE)})[0]", "the Acquire button")

    def results_count(self) -> int:
        """How many acquisitions the Results tab holds (its label "Results (3)"; 0 without a number)."""
        label = self.js("(deepAll('[role=tab]').filter(visible).map(t=>t.innerText.trim())"
                        ".find(t=>t.startsWith('Results')) || '')")
        return int(label.split("(")[1].rstrip(")")) if "(" in label else 0

    def click_text(self, text: str) -> None:
        """Click a visible button or link whose text starts with `text` (e.g. a download button)."""
        self._click_at(f"deepAll('button, a').filter(visible).find(e=>(e.innerText||'').trim().startsWith({json.dumps(text)}))",
                       f"a button {text!r}")

    def has_text_button(self, text: str) -> bool:
        return bool(self.js(f"deepAll('button, a').filter(visible).some(e=>(e.innerText||'').trim().startsWith({json.dumps(text)}))"))

    def focus_um(self) -> float:
        """The focus position the focus drive shows (e.g. "+1.50 µm")."""
        shown = self.js("(()=>{const m=deepText().match(/([+-−]?\\d+\\.\\d+)\\s*µm\\s*focus position/); return m ? m[1] : null})()")
        return float(shown.replace("−", "-"))

    def fine_focus(self, steps: int, coarse: bool = False) -> None:
        """Right / left arrow keys: fine focus up / down by one step each (the app's own shortcut);
        with Shift (`coarse`) the coarse focus."""
        self.js("document.activeElement && document.activeElement.blur()")
        key = ("ArrowRight", 39) if steps > 0 else ("ArrowLeft", 37)
        for _ in range(abs(steps)):
            for kind in ("keyDown", "keyUp"):
                self.browser.call("Input.dispatchKeyEvent", type=kind, key=key[0], code=key[0],
                                  windowsVirtualKeyCode=key[1], modifiers=8 if coarse else 0)
            time.sleep(0.2)

    # --- responsiveness ----------------------------------------------------------------
    def watch_stalls(self) -> None:
        """Start a 50 ms timer in Python's worker. Timers cannot fire while Python runs, so each gap
        between two ticks is how long a click at that moment would have waited."""
        self.browser.call("Runtime.evaluate", session=self.browser.workers[-1], expression=(
            "globalThis.__stalls = {last: performance.now(), gaps: []};"
            "clearInterval(globalThis.__stallTimer);"
            "globalThis.__stallTimer = setInterval(() => { const now = performance.now();"
            " const gap = now - __stalls.last; __stalls.last = now; if (gap > 250) __stalls.gaps.push(gap); }, 50)"))

    def stalls_ms(self) -> list[float]:
        """The gaps over 250 ms since `watch_stalls` (ms), and stop watching."""
        reply = self.browser.call("Runtime.evaluate", session=self.browser.workers[-1], returnByValue=True,
                                  expression="clearInterval(globalThis.__stallTimer); __stalls.gaps")
        return list(reply["result"].get("value") or [])
