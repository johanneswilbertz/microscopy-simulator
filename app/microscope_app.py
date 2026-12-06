# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "anywidget==0.11.0",
#     "numpy",
#     "pillow",
#     "scipy",
# ]
# ///
"""Interactive widefield fluorescence microscope (marimo app).

Run locally from the repository root:

    .venv\\Scripts\\marimo run app\\microscope_app.py --no-sandbox

This file only wires UI controls to the physics engine (src/microscope_sim)
and displays the result. All physics lives in the engine; all tooltip texts
live in microscope_sim/didactic_help.py.

In the browser (WebAssembly build, see scripts/build_web.py) marimo installs
the packages listed in the header above, plus our own engine, which the
export bundles from src/ ([tool.marimo.runtime] pythonpath in pyproject.toml).
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="Widefield Microscope Simulator")


@app.cell
def _():
    import sys

    in_browser = sys.platform == "emscripten"  # True in the WebAssembly build
    return (in_browser,)


@app.cell
def _():
    import base64
    import html
    import io

    import anywidget
    import marimo as mo
    import numpy as np
    import traitlets
    from PIL import Image

    from microscope_sim import presets
    from microscope_sim.camera import is_saturated
    from microscope_sim.didactic_help import HELP, IMMERSION_WARNINGS, WAIT_MESSAGES
    from microscope_sim.display import auto_contrast_limits, full_range_limits, to_display_rgb
    from microscope_sim.microscope import (
        SPECIMEN_FACTORIES, AcquisitionSettings, VirtualMicroscope, snap_stage_um,
    )
    from microscope_sim.optics import field_of_view_um, pixel_size_at_sample_nm

    return (
        AcquisitionSettings, HELP, IMMERSION_WARNINGS, Image, SPECIMEN_FACTORIES, VirtualMicroscope,
        WAIT_MESSAGES, anywidget,
        auto_contrast_limits, base64, field_of_view_um, full_range_limits, html, io,
        is_saturated, mo, np, pixel_size_at_sample_nm, presets, snap_stage_um,
        to_display_rgb, traitlets,
    )


@app.cell
def _(VirtualMicroscope, in_browser):
    # Browser tabs have less memory: keep fewer objectives/stage positions cached.
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0 if in_browser else 800.0)
    return (microscope,)


@app.cell
def _(anywidget, traitlets):
    class StageView(anywidget.AnyWidget):
        """Camera image that can be dragged with the mouse to move the stage.

        While dragging, the current picture slides along at once and the
        newest stage position is sent to Python whenever the previous frame
        has arrived. Only one request is ever in flight, so the image keeps
        refreshing during a long drag without a backlog of stale positions.
        """

        _esm = r"""
        function render({ model, el }) {
          const size = model.get("display_px");
          const box = document.createElement("div");
          box.style.cssText = `width:${size}px;height:${size}px;overflow:hidden;position:relative;` +
            "background:#111;cursor:grab;touch-action:none;user-select:none;border-radius:4px";
          const img = document.createElement("img");
          img.draggable = false;
          img.style.cssText = `width:${size}px;height:${size}px;display:block;image-rendering:pixelated`;
          const note = document.createElement("div");
          note.textContent = "Moving stage...";
          note.style.cssText = "position:absolute;left:8px;top:8px;display:none;color:#fff;" +
            "font:12px sans-serif;background:rgba(0,0,0,.6);padding:2px 6px;border-radius:3px";
          box.append(img, note);
          el.append(box);

          let shown = model.get("stage_um");  // stage position of the picture on screen
          let target = null;                  // stage position under the pointer while dragging
          let dragFrom = null;                // [pointer x, pointer y, stage x, stage y] at drag start
          let waiting = false, waitTimer = null;
          const umPerPx = () => model.get("um_per_display_px");
          const differs = (a, b) => Math.abs(a[0] - b[0]) >= umPerPx() || Math.abs(a[1] - b[1]) >= umPerPx();
          const place = () => {  // slide the picture so its content sits under the pointer
            const t = target || shown;
            img.style.transform = `translate(${(shown[0] - t[0]) / umPerPx()}px,${(shown[1] - t[1]) / umPerPx()}px)`;
          };
          const request = () => {  // ask Python for the newest position, one request at a time
            if (waiting || !target || !differs(target, model.get("stage_um"))) return;
            waiting = true;
            note.style.display = "block";
            clearTimeout(waitTimer);
            waitTimer = setTimeout(() => { waiting = false; request(); }, 15000);  // never get stuck
            model.set("stage_um", target);
            model.save_changes();
          };
          model.on("change:image_src", () => {
            img.src = model.get("image_src");
            shown = model.get("stage_um");
            waiting = false;
            clearTimeout(waitTimer);
            if (!dragFrom && !differs(target || shown, shown)) target = null;
            place();
            if (target) request(); else note.style.display = "none";
          });
          img.src = model.get("image_src");

          box.addEventListener("pointerdown", (e) => {
            const [x, y] = target || model.get("stage_um");
            dragFrom = [e.clientX, e.clientY, x, y];
            box.setPointerCapture(e.pointerId);
            box.style.cursor = "grabbing";
          });
          const follow = (e) => {  // stage position under the pointer
            const limit = model.get("stage_limit_um");
            const clamp = (v) => Math.max(-limit, Math.min(limit, v));
            target = [clamp(dragFrom[2] - (e.clientX - dragFrom[0]) * umPerPx()),
                      clamp(dragFrom[3] - (e.clientY - dragFrom[1]) * umPerPx())];
          };
          box.addEventListener("pointermove", (e) => {
            if (!dragFrom) return;
            follow(e);
            place();
            request();
          });
          const release = (e) => {
            if (!dragFrom) return;
            if (e.type === "pointerup") { follow(e); place(); }  // a busy browser may skip the last move
            dragFrom = null;
            box.style.cursor = "grab";
            if (!target || !differs(target, model.get("stage_um"))) {  // a click, or no real movement
              if (!waiting) { target = null; place(); }
              return;
            }
            request();
          };
          box.addEventListener("pointerup", release);
          box.addEventListener("pointercancel", release);
        }
        export default { render };
        """
        image_src = traitlets.Unicode("").tag(sync=True)
        display_px = traitlets.Int(512).tag(sync=True)
        um_per_display_px = traitlets.Float(0.1).tag(sync=True)
        stage_limit_um = traitlets.Float(200.0).tag(sync=True)
        stage_um = traitlets.List([0.0, 0.0]).tag(sync=True)

    return (StageView,)


@app.cell
def _(HELP, SPECIMEN_FACTORIES, StageView, mo, presets):
    # Every student control lives in this dictionary; its key must have an entry
    # in HELP. mo.ui.dictionary (not a plain dict) is required: marimo only
    # re-runs dependent cells for controls it can track.
    raw_range_label = "Raw 16-bit (0 - 65,535)"
    controls = mo.ui.dictionary({
        "specimen": mo.ui.dropdown(
            options=list(SPECIMEN_FACTORIES), value=list(SPECIMEN_FACTORIES)[0],
            label=HELP["specimen"].label,
        ),
        "objective": mo.ui.dropdown(
            options=list(presets.OBJECTIVES), value="40x / 0.75 Dry", label=HELP["objective"].label,
        ),
        "immersion": mo.ui.dropdown(
            options={"None (air)": "Air", "Water": "Water", "Immersion oil": "Immersion oil"},
            value="None (air)", label=HELP["immersion"].label,
        ),
        "focus_um": mo.ui.slider(
            start=presets.FOCUS_RANGE_UM[0], stop=presets.FOCUS_RANGE_UM[1], step=presets.FOCUS_STEP_UM,
            value=1.5, show_value=True, full_width=True, label=HELP["focus_um"].label,
        ),
        "laser_power_mw": mo.ui.slider(
            steps=list(presets.LASER_POWER_STEPS_MW), value=0.1, show_value=True, full_width=True,
            label=HELP["laser_power_mw"].label,
        ),
        "exposure_ms": mo.ui.slider(
            steps=list(presets.EXPOSURE_STEPS_MS), value=100, show_value=True, full_width=True,
            label=HELP["exposure_ms"].label,
        ),
        "binning": mo.ui.dropdown(
            options={f"{b} x {b}": b for b in presets.BINNING_OPTIONS}, value="1 x 1",
            label=HELP["binning"].label,
        ),
        "display_range": mo.ui.dropdown(
            options=["Auto contrast", raw_range_label], value="Auto contrast",
            label=HELP["display_range"].label,
        ),
        "hilo_lut": mo.ui.switch(value=False, label=HELP["hilo_lut"].label),
        "didactic_hints": mo.ui.switch(value=True, label=HELP["didactic_hints"].label),
    })
    # The camera image doubles as the XY stage control (drag to move).
    stage_view = mo.ui.anywidget(StageView(stage_limit_um=presets.STAGE_LIMIT_UM))
    # Not a student control: an invisible timer that lets the app precompute
    # focus positions while the student is idle (browsers have no threads here).
    idle_timer = mo.ui.refresh(options=["1s"], default_interval="1s")
    return controls, idle_timer, raw_range_label, stage_view


@app.cell
def _(AcquisitionSettings, controls, stage_view):
    settings = AcquisitionSettings(
        specimen_name=controls["specimen"].value,
        objective_name=controls["objective"].value,
        focus_um=float(controls["focus_um"].value),
        laser_power_mw=float(controls["laser_power_mw"].value),
        exposure_ms=float(controls["exposure_ms"].value),
        binning=int(controls["binning"].value),
        stage_xy_um=tuple(float(v) for v in stage_view.widget.stage_um),
        immersion_name=controls["immersion"].value,
    )
    return (settings,)


@app.cell
def _(WAIT_MESSAGES, microscope, mo, settings):
    # Explain slow steps (startup, first use of an objective, new specimen or
    # stage position); fast updates show no message.
    _reason = microscope.pending_preparation(settings)
    if _reason is None:
        frame_adu = microscope.acquire(settings)
    else:
        _title, _explanation = WAIT_MESSAGES[_reason]
        _names = {"objective": settings.objective_name, "specimen": settings.specimen_name}
        with mo.status.spinner(title=_title.format(**_names), subtitle=_explanation.format(**_names)):
            frame_adu = microscope.acquire(settings)
    return (frame_adu,)


@app.cell
def _(
    Image, auto_contrast_limits, base64, controls, frame_adu, full_range_limits, io,
    microscope, pixel_size_at_sample_nm, presets, raw_range_label, settings, stage_view,
    to_display_rgb,
):
    camera = microscope.camera
    if controls["display_range"].value == raw_range_label:
        black_adu, white_adu = full_range_limits(camera)
    else:
        black_adu, white_adu = auto_contrast_limits(frame_adu)
    _rgb = to_display_rgb(frame_adu, black_adu, white_adu, camera, hilo=controls["hilo_lut"].value)
    _png = io.BytesIO()
    Image.fromarray(_rgb).save(_png, format="PNG", compress_level=1)
    _magnification = presets.OBJECTIVES[settings.objective_name].magnification
    _sample_pixel_um = pixel_size_at_sample_nm(camera.pixel_size_um, _magnification) / 1000.0
    stage_view.widget.um_per_display_px = _sample_pixel_um * presets.IMAGE_SIZE_PX / stage_view.widget.display_px
    stage_view.widget.image_src = "data:image/png;base64," + base64.b64encode(_png.getvalue()).decode()
    return black_adu, white_adu


@app.cell
def _(
    black_adu, field_of_view_um, frame_adu, is_saturated, microscope, mo, np,
    pixel_size_at_sample_nm, presets, settings, snap_stage_um, white_adu,
):
    _camera = microscope.camera
    _objective = presets.OBJECTIVES[settings.objective_name]
    _saturated_percent = 100.0 * np.mean(is_saturated(frame_adu, _camera))
    _pixel_nm = pixel_size_at_sample_nm(_camera.pixel_size_um, _objective.magnification)
    _fov_um = field_of_view_um(presets.IMAGE_SIZE_PX, _camera.pixel_size_um, _objective.magnification)
    _x_um, _y_um = snap_stage_um(settings.stage_xy_um, _pixel_nm / 1000.0)
    readout = mo.md(
        f"""
| Measurement | Value |
|---|---|
| Brightest pixel | **{int(frame_adu.max()):,} ADU** of {_camera.max_adu:,} |
| Saturated pixels | **{_saturated_percent:.2f} %** |
| Camera offset (no light) | {_camera.offset_adu} ADU |
| Display black / white | {black_adu:,.0f} / {white_adu:,.0f} ADU |
| Irradiance at sample | {microscope.irradiance_w_per_cm2(settings):.2g} W/cm² |
| Photons per fluorophore | {microscope.photons_per_fluorophore(settings):.3g} per exposure |
| Field of view | {_fov_um:.0f} x {_fov_um:.0f} µm |
| Pixel size at sample | {_pixel_nm * settings.binning:.0f} nm |
| Usable NA (objective NA) | {microscope.effective_numerical_aperture(settings):.2f} ({_objective.numerical_aperture:.2f}) |
| Spherical aberration | {microscope.rms_aberration_waves(settings):.1f} waves rms |
| Stage position (x, y) | {_x_um:+.1f}, {_y_um:+.1f} µm |
"""
    )
    return (readout,)


@app.cell
def _(HELP, controls, html, mo):
    # Compact hover cards: appear after a short pause over a control, never
    # block clicks (pointer-events: none) and use a small font.
    help_css = """<style>
    .ms-help { position: relative; }
    .ms-card { visibility: hidden; opacity: 0; position: absolute; left: 0; top: 100%; z-index: 100;
      width: 300px; margin-top: 4px; padding: 7px 9px; font-size: 11.5px; line-height: 1.35;
      color: #1f2937; background: #fffdf5; border: 1px solid #e5d9a8; border-radius: 6px;
      box-shadow: 0 4px 12px rgba(0,0,0,.12); pointer-events: none;
      transition: opacity .1s, visibility 0s .1s; }
    .ms-help:hover > .ms-card { visibility: visible; opacity: 1; transition-delay: .5s; }
    .ms-card b { color: #92400e; }
    </style>"""

    def with_help(control_id, element, hints_on):
        """Wrap a control (or any output) in a hover card built from its help entry."""
        if not hints_on:
            return element
        entry = HELP[control_id]
        card = (
            f"<b>What it does:</b> {html.escape(entry.physics)}<br>"
            f"<b>In the image:</b> {html.escape(entry.image)}<br>"
            f"<b>Watch out:</b> {html.escape(entry.trade_offs)}"
        )
        return mo.Html(f'<div class="ms-help">{element.text}<div class="ms-card">{card}</div></div>')

    hints_on = controls["didactic_hints"].value
    panel = mo.vstack([with_help(key, element, hints_on) for key, element in controls.items()], gap=1.1)
    return help_css, hints_on, panel, with_help


@app.cell
def _(
    IMMERSION_WARNINGS, help_css, hints_on, microscope, mo, panel, readout, settings,
    stage_view, with_help,
):
    _drag_hint = with_help("stage_view", mo.md("*Drag the image to move the stage.*"), hints_on)
    # Warnings follow the didactic-hints switch: with hints off, students must
    # recognize a missing immersion medium from the image alone.
    _status = microscope.immersion_status(settings)
    _warning = "" if _status == "ok" or not hints_on else mo.callout(
        mo.md(IMMERSION_WARNINGS[_status].format(
            na_eff=microscope.effective_numerical_aperture(settings),
            rms_waves=microscope.rms_aberration_waves(settings),
        )),
        kind="warn",
    ).text
    mo.Html(
        help_css
        + '<div style="font-size:1.7em;font-weight:600;margin:0 0 14px 0">Widefield fluorescence microscope</div>'
        + '<div style="display:flex;flex-wrap:wrap;gap:28px;align-items:flex-start">'
        + f'<div style="flex:0 0 320px;max-width:320px">{panel.text}</div>'
        + f'<div style="flex:0 0 auto;max-width:512px">{_warning}{_drag_hint.text}{stage_view.text}{readout.text}</div>'
        + "</div>"
    )
    return


@app.cell
def _(idle_timer, mo):
    mo.Html(f'<div style="display:none">{idle_timer.text}</div>')
    return


@app.cell
def _(black_adu, idle_timer, microscope, settings):
    # Runs after each new frame is sent to the screen (black_adu comes from
    # that cell) and on every idle tick: precompute nearby focus positions.
    idle_timer.value, black_adu  # dependencies only
    microscope.prefetch(settings, time_budget_ms=150.0)
    return


if __name__ == "__main__":
    app.run()
