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
    import time

    import anywidget
    import marimo as mo
    import numpy as np
    import traitlets
    from PIL import Image

    from microscope_sim import presets
    from microscope_sim.camera import is_saturated
    from microscope_sim.channels import (
        EXCITATION_MODES, ChannelSetting, acquisition_time_s, channel_acquisitions, illumination_schedule,
        illumination_time_s,
    )
    from microscope_sim.didactic_help import (
        FOCUS_WARNINGS, HELP, IMMERSION_WARNINGS, PHOTOTOXICITY_WARNING_LEAD_S, PHOTOTOXICITY_WARNINGS, PREVIEW_NOTE,
        SHUTTER_CLOSED_NOTE, WAIT_MESSAGES,
    )
    from microscope_sim.focus import contact_focus_position_um
    from microscope_sim.histogram import ChannelHistogram, adu_counts, axis_upper_adu, histogram_svg
    from microscope_sim.display import (
        auto_contrast_limits, false_color_overlay, manual_range_steps_adu,
        scale_bar_label, scale_bar_length_um, snap_range_to_steps, to_display_rgb,
    )
    from microscope_sim.microscope import (
        SPECIMEN_FACTORIES, AcquisitionSettings, VirtualMicroscope, snap_stage_um,
    )
    from microscope_sim.optics import field_of_view_um, pixel_size_at_sample_nm

    return (
        AcquisitionSettings, ChannelHistogram, ChannelSetting, EXCITATION_MODES, FOCUS_WARNINGS, HELP, IMMERSION_WARNINGS, Image,
        PHOTOTOXICITY_WARNING_LEAD_S, PHOTOTOXICITY_WARNINGS, PREVIEW_NOTE, SHUTTER_CLOSED_NOTE,
        SPECIMEN_FACTORIES, VirtualMicroscope, WAIT_MESSAGES, acquisition_time_s, anywidget,
        adu_counts, auto_contrast_limits, axis_upper_adu, base64, channel_acquisitions, contact_focus_position_um, false_color_overlay,
        field_of_view_um, histogram_svg, html, illumination_schedule, illumination_time_s, io,
        is_saturated, manual_range_steps_adu, mo, np, pixel_size_at_sample_nm, presets, scale_bar_label,
        scale_bar_length_um, snap_range_to_steps, snap_stage_um, time, to_display_rgb, traitlets,
    )


@app.cell
def _(VirtualMicroscope, in_browser, mo):
    # Browser tabs have less memory: keep fewer objectives/stage positions cached.
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0 if in_browser else 800.0)
    # Bumped when exact optics finish in the background: the image is then recomputed.
    get_optics_version, set_optics_version = mo.state(0)
    # Bumped when live light has visibly changed the sample (bleaching, phototoxic damage): the image is re-recorded.
    get_bleach_version, set_bleach_version = mo.state(0)
    # Wall-clock bookkeeping of the live light dose (not a UI value): time of the
    # last dose update, and the remaining fluorescence shown in the last image.
    live_clock = {"t": None, "shown": {}}
    # Manual display levels (black, white ADU) per frame: "Camera" in single-channel
    # mode, one per channel in multi-channel mode. They are replaced, and the
    # sliders rebuilt, only by "Set from image" or by switching to Manual; dragging
    # a slider does not go through this state. `shown_frames` keeps the last
    # frames so those two actions can measure their auto-contrast levels.
    get_manual_levels, set_manual_levels = mo.state({})
    shown_frames = {"adu": {}}
    # Photobleaching switch position set by choosing a specimen: on for live cells
    # (a real live experiment always bleaches), off (practice mode) otherwise.
    # The student can flip it afterwards; it is reset only by a specimen change.
    get_bleaching_default, set_bleaching_default = mo.state(False)
    return (
        get_bleach_version, get_bleaching_default, get_manual_levels, get_optics_version, live_clock, microscope,
        set_bleach_version, set_bleaching_default, set_manual_levels, set_optics_version, shown_frames,
    )


@app.cell
def _(anywidget, traitlets):
    class StageView(anywidget.AnyWidget):
        """Camera image that can be dragged with the mouse to move the stage.

        While dragging, the current picture slides along at once and the
        newest stage position is sent to Python whenever the previous frame
        has arrived. Only one request is ever in flight, so the image keeps
        refreshing during a long drag without a backlog of stale positions.

        Every frame arrives with the stage position and scale it was recorded
        at (`frame`), and is drawn where that position lies relative to the
        pointer. Frames recorded for an older position (e.g. the exact optics
        finishing, or a live-bleaching refresh while the stage request is
        still queued) therefore never make the picture jump back.

        `dragging` tells Python that the mouse button is still down: it then
        records quick preview frames (about 3x faster), and the exact frame
        once the stage is released. Position and drag state travel together,
        so a release costs exactly one exact frame.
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
          // Scale bar: drawn over the image (not into it), so it stays sharp at any
          // binning and stays in place while the picture slides during a drag.
          const bar = document.createElement("div");
          bar.style.cssText = "position:absolute;right:12px;bottom:12px;display:none;pointer-events:none;" +
            "text-align:center;color:#fff;font:600 13px sans-serif;text-shadow:0 0 3px #000,0 0 2px #000";
          const barLabel = document.createElement("div");
          const barLine = document.createElement("div");
          barLine.style.cssText = "height:5px;margin-top:3px;background:#fff;box-shadow:0 0 0 1px rgba(0,0,0,.7)";
          bar.append(barLabel, barLine);
          box.append(img, note, bar);
          el.append(box);
          const drawBar = () => {
            const length_um = model.get("scale_bar_um");
            bar.style.display = length_um > 0 ? "block" : "none";
            barLine.style.width = `${length_um / model.get("um_per_display_px")}px`;
            barLabel.textContent = model.get("scale_bar_label");
          };
          model.on("change:scale_bar_um", drawBar);
          model.on("change:scale_bar_label", drawBar);
          model.on("change:um_per_display_px", drawBar);
          drawBar();

          let frame = model.get("frame");      // picture on screen: {src, stage_um, um_per_px}
          let target = null;                  // stage position under the pointer while dragging
          let dragFrom = null;                // [pointer x, pointer y, stage x, stage y] at drag start
          let waiting = false, waitTimer = null;
          const umPerPx = () => model.get("um_per_display_px");
          const differs = (a, b) => Math.abs(a[0] - b[0]) >= umPerPx() || Math.abs(a[1] - b[1]) >= umPerPx();
          const place = () => {  // slide the picture so its content sits under the pointer
            const shown = frame.stage_um, t = target || shown, scale = frame.um_per_px || umPerPx();
            img.style.transform = `translate(${(shown[0] - t[0]) / scale}px,${(shown[1] - t[1]) / scale}px)`;
          };
          const request = () => {  // send the newest position and drag state, one request at a time
            if (waiting) return;
            const move = target && differs(target, model.get("stage_um"));
            const dragging = dragFrom !== null;
            const dragEnded = !dragging && model.get("dragging");  // Python still records previews
            if (!move && !dragEnded) return;
            waiting = true;
            note.style.display = "block";
            clearTimeout(waitTimer);
            waitTimer = setTimeout(() => { waiting = false; request(); }, 15000);  // never get stuck
            if (move) model.set("stage_um", target);
            model.set("dragging", dragging);
            model.save_changes();
          };
          model.on("change:frame", () => {
            frame = model.get("frame");
            img.src = frame.src;
            if (waiting && !differs(frame.stage_um, model.get("stage_um"))) {  // the requested frame is here
              waiting = false;
              clearTimeout(waitTimer);
            }
            if (!dragFrom && target && !differs(target, frame.stage_um)) target = null;
            place();
            request();  // the newest position, or the end of the drag, if not sent yet
            note.style.display = waiting || target ? "block" : "none";
          });
          img.src = frame.src;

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
            }
            request();  // the end of the drag: Python records the exact frame
          };
          box.addEventListener("pointerup", release);
          box.addEventListener("pointercancel", release);
        }
        export default { render };
        """
        frame = traitlets.Dict({"src": "", "stage_um": [0.0, 0.0], "um_per_px": 0.1}).tag(sync=True)
        display_px = traitlets.Int(512).tag(sync=True)
        um_per_display_px = traitlets.Float(0.1).tag(sync=True)
        stage_limit_um = traitlets.Float(200.0).tag(sync=True)
        stage_um = traitlets.List([0.0, 0.0]).tag(sync=True)
        dragging = traitlets.Bool(False).tag(sync=True)
        scale_bar_um = traitlets.Float(0.0).tag(sync=True)  # 0 = hidden
        scale_bar_label = traitlets.Unicode("").tag(sync=True)

    return (StageView,)


@app.cell
def _(anywidget, traitlets):
    class FocusDrive(anywidget.AnyWidget):
        """Coarse and fine focus knobs turning one shared focus drive.

        Like on a real stand, both knobs move the same position, so the fine
        knob never runs out of travel. Turn a knob by dragging up/down, with
        the mouse wheel or the arrow keys. The newest position is sent to
        Python whenever the previous frame is done (`ack`), so fast turning
        never builds up a backlog. The drive stops at `limit_um`, where the
        objective touches the coverslip.
        """

        _esm = r"""
        function render({ model, el }) {
          let position = model.get("position_um");
          let waiting = false, timer = null;
          const turns = [];
          const wrap = document.createElement("div");
          wrap.style.cssText = "display:flex;align-items:center;gap:16px;user-select:none;font:13px sans-serif";
          const readout = document.createElement("div");
          readout.style.cssText = "min-width:96px;font-variant-numeric:tabular-nums;line-height:1.4";
          const show = () => {
            readout.innerHTML = `<b>${position >= 0 ? "+" : ""}${position.toFixed(2)} µm</b>` +
              '<br><span style="color:#6b7280">focus position</span>';
            turns.forEach((turn) => turn());
          };
          const send = () => {  // one request in flight; always the newest position
            if (waiting || position === model.get("position_um")) return;
            waiting = true;
            clearTimeout(timer);
            timer = setTimeout(() => { waiting = false; send(); }, 10000);  // never get stuck
            model.set("position_um", position);
            model.save_changes();
          };
          const move = (delta_um) => {
            const [low, high] = model.get("travel_um");
            const top = Math.min(high, model.get("limit_um"));  // the lens touches the coverslip
            position = Math.round(Math.max(low, Math.min(top, position + delta_um)) * 100) / 100;
            show();
            send();
          };
          const knob = (label, size_px, [um_per_px, um_per_step], um_per_turn) => {
            const box = document.createElement("div");
            box.style.cssText = "display:flex;flex-direction:column;align-items:center;gap:3px";
            const dial = document.createElement("div");
            dial.tabIndex = 0;
            dial.title = `${label}: drag up/down, scroll, or arrow keys`;
            dial.style.cssText = `width:${size_px}px;height:${size_px}px;border-radius:50%;position:relative;` +
              "cursor:ns-resize;touch-action:none;border:2px solid #4b5563;" +
              "background:repeating-conic-gradient(#9ca3af 0 6deg,#d1d5db 6deg 12deg)";
            const mark = document.createElement("div");
            mark.style.cssText = `position:absolute;left:50%;top:2px;width:4px;height:${size_px / 2 - 2}px;` +
              "margin-left:-2px;background:#dc2626;border-radius:2px;transform-origin:50% 100%";
            dial.append(mark);
            const caption = document.createElement("div");
            caption.textContent = label;
            caption.style.color = "#374151";
            box.append(dial, caption);
            turns.push(() => { mark.style.transform = `rotate(${(position / um_per_turn) * 360}deg)`; });
            let last_y = null;
            dial.addEventListener("pointerdown", (e) => {
              last_y = e.clientY;
              dial.setPointerCapture(e.pointerId);
              dial.focus();
            });
            dial.addEventListener("pointermove", (e) => {
              if (last_y === null) return;
              move((last_y - e.clientY) * um_per_px);  // drag up = objective toward the sample
              last_y = e.clientY;
            });
            const end = () => { last_y = null; };
            dial.addEventListener("pointerup", end);
            dial.addEventListener("pointercancel", end);
            dial.addEventListener("wheel", (e) => {
              e.preventDefault();
              const notches = e.deltaMode === 1 ? e.deltaY / 3 : e.deltaY / 100;
              move(-notches * um_per_step);
            }, { passive: false });
            dial.addEventListener("keydown", (e) => {
              const direction = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1 }[e.key];
              if (direction) { e.preventDefault(); move(direction * um_per_step); }
            });
            return box;
          };
          wrap.append(
            knob("Coarse", 58, model.get("coarse_um"), 200),
            knob("Fine", 42, model.get("fine_um"), 20),
            readout,
          );
          el.append(wrap);
          show();
          model.on("change:ack", () => { waiting = false; clearTimeout(timer); send(); });
          model.on("change:limit_um", () => {  // e.g. switched to a lens with a shorter working distance
            if (position > model.get("limit_um")) { position = model.get("limit_um"); show(); send(); }
          });
        }
        export default { render };
        """
        position_um = traitlets.Float(1.5).tag(sync=True)
        limit_um = traitlets.Float(1.0e9).tag(sync=True)
        travel_um = traitlets.List([-1000.0, 1000.0]).tag(sync=True)
        coarse_um = traitlets.List([2.0, 20.0]).tag(sync=True)  # (um per px dragged, um per notch/key)
        fine_um = traitlets.List([0.05, 0.25]).tag(sync=True)
        ack = traitlets.Int(0).tag(sync=True)

    return (FocusDrive,)


@app.cell
def _(anywidget, mo, traitlets):
    class LiveHtml(anywidget.AnyWidget):
        """Display-only HTML that is replaced in place when `html` changes.

        Notes, channel strip and readout change with every frame (e.g. once a
        second while live bleaching fades the image). Updating them this way
        leaves the rest of the page alone, so the controls next to them never
        re-render and clicks on them are never lost.
        """

        _esm = r"""
        function render({ model, el }) {
          const show = () => {
            // Keep collapsible sections (<details data-key=...>) open across updates.
            const open = new Set([...el.querySelectorAll("details[data-key]")]
              .filter((d) => d.open).map((d) => d.dataset.key));
            el.innerHTML = model.get("html");
            el.querySelectorAll("details[data-key]").forEach((d) => { if (open.has(d.dataset.key)) d.open = true; });
          };
          show();
          model.on("change:html", show);
        }
        export default { render };
        """
        html = traitlets.Unicode("").tag(sync=True)

    # Not student controls: the parts of the page that change with every frame.
    live_notes = mo.ui.anywidget(LiveHtml())
    live_details = mo.ui.anywidget(LiveHtml())
    live_readout = mo.ui.anywidget(LiveHtml())
    return live_details, live_notes, live_readout


@app.cell
def _(
    EXCITATION_MODES, FocusDrive, HELP, SPECIMEN_FACTORIES, StageView, auto_contrast_limits, microscope, mo, presets,
    set_bleaching_default, set_manual_levels, shown_frames,
):
    # Student controls live in two dictionaries; every key must have an entry in
    # HELP. mo.ui.dictionary (not a plain dict) is required: marimo only re-runs
    # dependent cells for controls it can track. `controls` changes what the
    # camera records; `display_controls` only changes how a recorded frame is
    # shown, so the frame cell never depends on it (tests/test_app_wiring.py).
    manual_range_label = "Manual"

    def levels_from_image():
        """Manual levels with each frame on screen set to its own auto-contrast levels."""
        shown = {name: auto_contrast_limits(adu) for name, adu in shown_frames["adu"].items()}
        return lambda levels: {**levels, **shown}  # keeps the levels of channels not on screen

    def _on_display_range(choice):
        if choice == manual_range_label:  # start Manual from what the student was looking at
            set_manual_levels(levels_from_image())
    controls = mo.ui.dictionary({
        "specimen": mo.ui.dropdown(
            options=list(SPECIMEN_FACTORIES), value=list(SPECIMEN_FACTORIES)[0],
            label=HELP["specimen"].label,
            on_change=lambda name: set_bleaching_default(bool(microscope.specimen(name).living_cells)),
        ),
        "objective": mo.ui.dropdown(
            options=list(presets.OBJECTIVES), value="40x / 0.75 Dry", label=HELP["objective"].label,
        ),
        "immersion": mo.ui.dropdown(
            options={"None (air)": "Air", "Water": "Water", "Immersion oil": "Immersion oil"},
            value="None (air)", label=HELP["immersion"].label,
        ),
        "acquisition_mode": mo.ui.radio(
            options=["Single channel", "Multi-channel"], value="Single channel", inline=True,
            label=HELP["acquisition_mode"].label,
        ),
        "excitation_mode": mo.ui.dropdown(
            options=list(EXCITATION_MODES), value=EXCITATION_MODES[0], label=HELP["excitation_mode"].label,
        ),
        # One row per channel: on/off, laser power and exposure (presets.CHANNELS).
        "channels": mo.ui.dictionary({
            channel.name: mo.ui.dictionary({
                "on": mo.ui.checkbox(
                    value=channel.name != "Cy5",
                    label=HELP["channel_on"].label.format(channel=channel.name, laser_nm=channel.laser_nm),
                ),
                "laser_power_mw": mo.ui.slider(
                    steps=list(presets.LASER_POWER_STEPS_MW), value=presets.DEFAULT_LASER_POWER_MW, show_value=True, full_width=True,
                    label=HELP["channel_laser_power_mw"].label,
                ),
                "exposure_ms": mo.ui.slider(
                    steps=list(presets.EXPOSURE_STEPS_MS), value=100, show_value=True, full_width=True,
                    label=HELP["channel_exposure_ms"].label,
                ),
            })
            for channel in presets.CHANNELS.values()
        }),
        "filter_cube": mo.ui.dropdown(
            options=list(presets.FILTER_CUBES), value="GFP (488 / 525-50)", label=HELP["filter_cube"].label,
        ),
        "laser_lines": mo.ui.multiselect(
            options={f"{nm:.0f} nm": nm for nm in presets.LASER_LINES_NM}, value=["488 nm"],
            label=HELP["laser_lines"].label,
        ),
        # Single-channel mode: every laser line has its own power slider.
        "laser_power_mw": mo.ui.dictionary({
            f"{nm:.0f} nm": mo.ui.slider(
                steps=list(presets.LASER_POWER_STEPS_MW), value=presets.DEFAULT_LASER_POWER_MW, show_value=True, full_width=True,
                label=f"{HELP['laser_power_mw'].label}, {nm:.0f} nm",
            )
            for nm in presets.LASER_LINES_NM
        }),
        "exposure_ms": mo.ui.slider(
            steps=list(presets.EXPOSURE_STEPS_MS), value=100, show_value=True, full_width=True,
            label=HELP["exposure_ms"].label,
        ),
        "shutter": mo.ui.radio(
            options=["Open (live)", "Closed"], value="Open (live)", inline=True, label=HELP["shutter"].label,
        ),
        "binning": mo.ui.dropdown(
            options={f"{b} x {b}": b for b in presets.BINNING_OPTIONS}, value="1 x 1",
            label=HELP["binning"].label,
        ),
    })
    display_controls = mo.ui.dictionary({
        "display_range": mo.ui.dropdown(
            options=["Auto contrast", manual_range_label], value=manual_range_label,
            label=HELP["display_range"].label, on_change=_on_display_range,
        ),
        "hilo_lut": mo.ui.switch(value=False, label=HELP["hilo_lut"].label),
        "didactic_hints": mo.ui.switch(value=True, label=HELP["didactic_hints"].label),
    })
    # The camera image doubles as the XY stage control (drag to move).
    stage_view = mo.ui.anywidget(StageView(stage_limit_um=presets.STAGE_LIMIT_UM))
    # Coarse and fine knobs on one focus drive (a pair of sliders cannot share one value).
    focus_drive = mo.ui.anywidget(FocusDrive(
        position_um=1.5, travel_um=list(presets.FOCUS_TRAVEL_UM),
        coarse_um=list(presets.COARSE_FOCUS_SENSITIVITY_UM), fine_um=list(presets.FINE_FOCUS_SENSITIVITY_UM),
    ))
    # Not a student control: an invisible timer that lets the app precompute
    # focus positions while the student is idle (browsers have no threads here).
    idle_timer = mo.ui.refresh(options=["0.5s"], default_interval="0.5s")
    return (
        controls, display_controls, focus_drive, idle_timer, levels_from_image, manual_range_label, stage_view,
    )


@app.cell
def _(HELP, get_manual_levels, manual_range_steps_adu, microscope, mo, presets, snap_range_to_steps):
    # Manual black / white levels, one slider per frame ("Camera" in single-channel
    # mode, each channel in multi-channel mode, so dim and bright channels can be
    # balanced). Rebuilt only when the levels are *set* (button, switching to
    # Manual), so dragging a slider never redraws the control panel.
    _steps = manual_range_steps_adu(microscope.camera.max_adu)
    _levels = get_manual_levels()
    manual_display_range = mo.ui.dictionary({
        name: mo.ui.range_slider(
            steps=_steps, value=list(snap_range_to_steps(*_levels.get(name, (90, 400)), _steps)),
            label=f"{HELP['manual_display_range'].label}{'' if name == 'Camera' else ', ' + name}",
            show_value=True, full_width=True,
        )
        for name in ["Camera", *presets.CHANNELS]
    })
    return (manual_display_range,)


@app.cell
def _(HELP, get_bleaching_default, mo):
    # Its own cell, rebuilt only when a specimen change sets the default: off for
    # fixed samples (a practice mode to learn exposure and power without losing
    # the sample), on for live cells (realistic: every live experiment bleaches).
    photobleaching = mo.ui.switch(value=get_bleaching_default(), label=HELP["photobleaching"].label)
    return (photobleaching,)


@app.cell
def _(HELP, levels_from_image, mo, set_manual_levels):
    # Its own cell: marimo never re-runs the cell whose callback set the state,
    # so the button must not live in the cell that rebuilds the slider.
    manual_display_from_image = mo.ui.button(
        label=HELP["manual_display_from_image"].label,
        on_click=lambda _: set_manual_levels(levels_from_image()),
    )
    return (manual_display_from_image,)


@app.cell
def _(AcquisitionSettings, ChannelSetting, channel_acquisitions, controls, focus_drive, photobleaching, stage_view):
    # One AcquisitionSettings per camera frame: a single one ("Camera") in
    # single-channel mode, one per switched-on channel in multi-channel mode.
    multi_channel = controls["acquisition_mode"].value == "Multi-channel"
    excitation_mode = controls["excitation_mode"].value
    _lasers_nm = tuple(sorted(float(nm) for nm in controls["laser_lines"].value))
    settings = AcquisitionSettings(
        specimen_name=controls["specimen"].value,
        objective_name=controls["objective"].value,
        focus_um=float(focus_drive.widget.position_um),
        laser_power_mw=tuple(float(controls["laser_power_mw"].value[f"{nm:.0f} nm"]) for nm in _lasers_nm),
        exposure_ms=float(controls["exposure_ms"].value),
        binning=int(controls["binning"].value),
        stage_xy_um=tuple(float(v) for v in stage_view.widget.stage_um),
        immersion_name=controls["immersion"].value,
        filter_cube_name=controls["filter_cube"].value,
        lasers_on_nm=_lasers_nm,
    )
    channel_settings = [
        ChannelSetting(name, float(row["laser_power_mw"]), float(row["exposure_ms"]))
        for name, row in controls["channels"].value.items() if row["on"]
    ]
    if multi_channel:
        acquisitions = channel_acquisitions(settings, channel_settings, excitation_mode)
        settings = next(iter(acquisitions.values()), settings)  # for readouts shared by all frames
        # Live multi-channel: the camera cycles through the channels; which light is on, how long.
        light_schedule = illumination_schedule(acquisitions, channel_settings, excitation_mode)
    else:
        acquisitions = {"Camera": settings}
        light_schedule = [(settings, 1.0)]  # live single channel: the lasers stay on
    shutter_open = controls["shutter"].value == "Open (live)"
    bleaching_on = photobleaching.value
    return (
        acquisitions, bleaching_on, channel_settings, excitation_mode, light_schedule, multi_channel, settings,
        shutter_open,
    )


@app.cell
def _(
    WAIT_MESSAGES, acquisitions, get_bleach_version, get_optics_version, live_clock, microscope, mo, settings,
    shutter_open, stage_view,
):
    get_optics_version()  # re-run when the exact optics of a preview are done
    get_bleach_version()  # re-run when live light has visibly bleached the sample
    microscope.set_view(list(acquisitions.values()))  # keep all channels' optics cached together
    # Frames whose exact optics are not computed yet are shown as a quick
    # preview; a background cell computes the optics in short slices.
    preview_reasons = {
        name: microscope.pending_preparation(s) or "objective"
        for name, s in acquisitions.items() if not microscope.optics_ready(s)
    }

    # While the stage is dragged, quick preview frames keep the image moving
    # (~3x faster); the exact frame follows when the mouse is released.
    stage_dragging = bool(stage_view.widget.dragging)

    def _record():
        if not shutter_open:  # no light on the sample: the camera records only its dark noise
            return {name: microscope.dark_frame(s) for name, s in acquisitions.items()}
        return {name: microscope.acquire(s, preview=stage_dragging or name in preview_reasons)
                for name, s in acquisitions.items()}

    # Rendering the specimen at a new stage position takes a moment: explain it.
    _reason = next(filter(None, (microscope.pending_preparation(s) for name, s in acquisitions.items()
                                 if name not in preview_reasons)), None)
    if _reason is None or stage_dragging:
        frames_adu = _record()
    else:
        _title, _explanation = WAIT_MESSAGES[_reason]
        _names = {"objective": settings.objective_name, "specimen": settings.specimen_name}
        with mo.status.spinner(title=_title.format(**_names), subtitle=_explanation.format(**_names)):
            frames_adu = _record()
    live_clock["shown"] = {name: microscope.fluorescence_remaining(s) for name, s in acquisitions.items()}
    return frames_adu, preview_reasons, stage_dragging


@app.cell
def _(
    Image, auto_contrast_limits, base64, contact_focus_position_um, display_controls, false_color_overlay,
    field_of_view_um, focus_drive, frames_adu, get_manual_levels, io, manual_display_range, manual_range_label, microscope, mo,
    multi_channel, np, pixel_size_at_sample_nm, presets, scale_bar_label, scale_bar_length_um,
    set_manual_levels, settings, shown_frames, stage_view, to_display_rgb,
):
    camera = microscope.camera
    _hilo = display_controls["hilo_lut"].value

    # Manual (the default) starts each frame ("Camera" or a channel) from its own
    # auto-contrast levels the first time it is shown; after that the levels stay
    # put, so brighter or dimmer data (power, exposure, bleaching) stay visible.
    _first_levels = {name: auto_contrast_limits(adu) for name, adu in frames_adu.items()
                     if name not in get_manual_levels()}
    if _first_levels:
        set_manual_levels(lambda levels: {**_first_levels, **levels})

    def _limits(name, adu):
        if display_controls["display_range"].value == manual_range_label and name not in _first_levels:
            return tuple(float(v) for v in manual_display_range.value[name])
        return auto_contrast_limits(adu)

    def _png_src(rgb, size_px=None):
        # Grey pictures (no colored Hi/Lo pixels) are sent as 1-channel PNGs: 3x less to encode.
        gray = np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 0], rgb[..., 2])
        image = Image.fromarray(rgb[..., 0] if gray else rgb)
        if size_px:
            image = image.resize((size_px, size_px), Image.Resampling.BOX)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", compress_level=1)
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    # Display limits of every frame (each channel is stretched on its own).
    display_limits = {name: _limits(name, adu) for name, adu in frames_adu.items()}
    shown_frames["adu"] = frames_adu
    channel_strip = mo.Html("")
    if not multi_channel:
        _rgb = to_display_rgb(frames_adu["Camera"], *display_limits["Camera"], camera, hilo=_hilo)
    elif not frames_adu:  # no channel switched on: a dark field
        _rgb = np.zeros((presets.IMAGE_SIZE_PX, presets.IMAGE_SIZE_PX, 3), dtype=np.uint8)
    else:
        _names = list(frames_adu)
        _rgb = false_color_overlay(
            [frames_adu[n] for n in _names], [display_limits[n] for n in _names],
            [presets.CHANNELS[n].color_rgb for n in _names],
        )
        _thumb_px = 122
        _tiles = []
        for _name in _names:
            _gray = to_display_rgb(frames_adu[_name], *display_limits[_name], camera, hilo=_hilo)
            _r, _g, _b = (int(255 * c) for c in presets.CHANNELS[_name].color_rgb)
            _tiles.append(
                f'<div style="text-align:center;font:12px sans-serif">'
                f'<img src="{_png_src(_gray, _thumb_px)}" width="{_thumb_px}" height="{_thumb_px}" '
                f'style="display:block;border-radius:3px;image-rendering:pixelated">'
                f'<span style="color:rgb({_r},{_g},{_b});font-weight:600">&#9632;</span> {_name}</div>'
            )
        channel_strip = mo.Html(
            '<div style="display:flex;gap:8px;margin:8px 0 4px 0">' + "".join(_tiles) + "</div>"
        )
    _magnification = presets.OBJECTIVES[settings.objective_name].magnification
    _sample_pixel_um = pixel_size_at_sample_nm(camera.pixel_size_um, _magnification) / 1000.0
    _um_per_display_px = _sample_pixel_um * presets.IMAGE_SIZE_PX / stage_view.widget.display_px
    stage_view.widget.um_per_display_px = _um_per_display_px
    # Scale bar from the field of view (binning changes pixel size, not the field).
    _bar_um = scale_bar_length_um(field_of_view_um(presets.IMAGE_SIZE_PX, camera.pixel_size_um, _magnification))
    stage_view.widget.scale_bar_um = _bar_um
    stage_view.widget.scale_bar_label = scale_bar_label(_bar_um)
    # The frame carries the stage position it was recorded at (see StageView).
    stage_view.widget.frame = {
        "src": _png_src(_rgb), "stage_um": list(settings.stage_xy_um), "um_per_px": _um_per_display_px,
    }
    # The focus knobs stop where this objective touches the coverslip; `ack` tells
    # them the frame is done, so they may send the next focus position.
    focus_drive.widget.limit_um = contact_focus_position_um(presets.OBJECTIVES[settings.objective_name])
    focus_drive.widget.ack = focus_drive.widget.ack + 1
    return channel_strip, display_limits


@app.cell
def _(
    ChannelHistogram, adu_counts, axis_upper_adu, display_controls, display_limits, frames_adu, histogram_svg,
    is_saturated, microscope, mo, multi_channel, np, presets,
):
    # Overlaid pixel-intensity histograms of all channels, with the key exposure numbers.
    _camera = microscope.camera
    _channels, _summary = [], []
    if frames_adu:
        _brightest = max(int(adu.max()) for adu in frames_adu.values())
        _whites = [white for _, white in display_limits.values()]
        _upper = axis_upper_adu(max([_brightest] + _whites), _camera.max_adu)
        for _name, _adu in frames_adu.items():
            _color = presets.CHANNELS[_name].color_rgb if multi_channel else (0.3, 0.3, 0.3)
            _saturated_pct = 100.0 * float(np.mean(is_saturated(_adu, _camera)))
            _channels.append(ChannelHistogram(
                _name, _color, adu_counts(_adu, _upper), *display_limits[_name], _saturated_pct > 0.0,
            ))
            _r, _g, _b = (int(255 * c) for c in _color)
            _label = f'<span style="color:rgb({_r},{_g},{_b})">&#9632;</span> {_name}: ' if multi_channel else ""
            _summary.append(f"{_label}brightest <b>{int(_adu.max()):,}</b> ADU of {_camera.max_adu:,}"
                            f" · saturated <b>{_saturated_pct:.2f} %</b>")
        _axis_note = ("" if _upper > _camera.max_adu else
                      f"<br>Axis zoomed to 0 - {_upper:,} ADU (camera range 0 - {_camera.max_adu:,})")
        histogram_view = mo.Html(
            '<div style="margin:8px 0 2px 0">'
            + histogram_svg(_channels, _upper, next(iter(frames_adu.values())).size)
            + '<div style="font:12px sans-serif;color:#374151;line-height:1.5">'
            + "<br>".join(_summary)
            + f'<span style="color:#6b7280">{_axis_note}</span></div></div>'
        )
    else:
        histogram_view = mo.Html("")
    return (histogram_view,)


@app.cell
def _(
    acquisition_time_s, acquisitions, channel_settings, display_limits, excitation_mode, field_of_view_um,
    frames_adu, illumination_time_s, is_saturated, light_schedule, microscope, mo, multi_channel, np,
    pixel_size_at_sample_nm, presets, settings, shutter_open, snap_stage_um,
):
    _camera = microscope.camera
    _objective = presets.OBJECTIVES[settings.objective_name]
    _pixel_nm = pixel_size_at_sample_nm(_camera.pixel_size_um, _objective.magnification)
    _fov_um = field_of_view_um(presets.IMAGE_SIZE_PX, _camera.pixel_size_um, _objective.magnification)
    _x_um, _y_um = snap_stage_um(settings.stage_xy_um, _pixel_nm / 1000.0)

    def _photon_text(n):
        # Show small but real signals (e.g. DAPI at 10x, ~0.002) as numbers; only
        # values the simulator ignores as invisible (< 1e-4) are summarized.
        if n == 0:
            return "0"
        return "<0.0001" if n < 1e-4 else (f"{n:.2g}" if n < 0.01 else f"{n:.3g}")

    def _photons(s):
        return " · ".join(f"{dye} {_photon_text(n)}" for dye, n in microscope.dye_photons(s).items())

    def _saturated_percent(adu):
        return 100.0 * np.mean(is_saturated(adu, _camera))

    _irradiance = {}
    for _s in acquisitions.values():
        _irradiance.update(microscope.irradiance_w_per_cm2(_s))
    _irradiance_text = " · ".join(f"{nm:.0f} nm {w:.2g}" for nm, w in sorted(_irradiance.items())) or "all lasers off"
    if multi_channel:
        _rows = "\n".join(
            f"| {name} | {int(adu.max()):,} | {_saturated_percent(adu):.2f} % | {_photons(acquisitions[name])} |"
            for name, adu in frames_adu.items()
        )
        _on_s = illumination_time_s(channel_settings, excitation_mode)
        _per_frame = f"""
| Channel | Brightest pixel (ADU) | Saturated | Photons per molecule |
|---|---|---|---|
{_rows}

| Measurement | Value |
|---|---|
| Time per multi-channel image | {acquisition_time_s(channel_settings, excitation_mode):.2f} s |
| Laser on per image | {" · ".join(f"{name} {s:.2f} s" for name, s in _on_s.items()) or "-"} |
"""
    else:
        _frame = frames_adu["Camera"]
        _black, _white = display_limits["Camera"]
        _per_frame = f"""
| Measurement | Value |
|---|---|
| Brightest pixel | **{int(_frame.max()):,} ADU** of {_camera.max_adu:,} |
| Saturated pixels | **{_saturated_percent(_frame):.2f} %** |
| Display black / white | {_black:,.0f} / {_white:,.0f} ADU |
| Photons per molecule | {_photons(settings)} |
"""
    _remaining = {}
    for _s in acquisitions.values():
        _remaining.update(microscope.fluorescence_remaining(_s))
    _remaining_text = " · ".join(f"{dye} {100 * r:.0f} %" for dye, r in _remaining.items()) or "-"
    # Live cells: light dose and damage of the cells in view (phototoxicity.py).
    phototox_status = microscope.phototoxicity_status(light_schedule) if light_schedule else None
    _phototox_rows = "" if phototox_status is None else (
        f"| Light dose rate, most exposed cell in view | {phototox_status.dose_rate_j_per_cm2_s:.3g} J/cm²/s "
        f"(488 nm equivalent; live view) |\n"
        f"| Light dose received, most exposed cell in view | {phototox_status.max_dose_j_per_cm2:,.1f} J/cm² "
        f"(mitochondria fragment above 60, blebbing above 600) |\n"
        f"| Stressed cells in view | {phototox_status.fragmenting_cells} fragmenting · "
        f"{phototox_status.blebbing_cells} blebbing (of {phototox_status.cells_in_view}) |\n"
    )
    readout = mo.md(
        _per_frame
        + f"""| Light on sample | {"Live (shutter open)" if shutter_open else "None (shutter closed)"} |
| Fluorescence remaining in view | {_remaining_text} |
{_phototox_rows}| Camera offset (no light) | {_camera.offset_adu} ADU |
| Irradiance per laser line | {_irradiance_text} W/cm² |
| Field of view | {_fov_um:.0f} x {_fov_um:.0f} µm |
| Pixel size at sample | {_pixel_nm * settings.binning:.0f} nm |
| Usable NA (objective NA) | {microscope.effective_numerical_aperture(settings):.2f} ({_objective.numerical_aperture:.2f}) |
| Spherical aberration | {microscope.rms_aberration_waves(settings):.1f} waves rms |
| Lens-coverslip gap | {microscope.lens_gap_um(settings):,.1f} µm (working distance {_objective.working_distance_mm:g} mm) |
| Stage position (x, y) | {_x_um:+.1f}, {_y_um:+.1f} µm |
"""
    )
    return phototox_status, readout


@app.cell
def _(
    HELP, controls, display_controls, focus_drive, html, manual_display_from_image, manual_display_range, manual_range_label, mo,
    photobleaching, presets,
):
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

    hints_on = display_controls["didactic_hints"].value

    def _item(key):
        return with_help(key, controls[key] if key in controls else display_controls[key], hints_on)

    def _channel_card(name):
        """One channel row: on/off, laser power, exposure, framed in the channel's false color."""
        row = controls["channels"][name]
        r, g, b = (int(255 * c) for c in presets.CHANNELS[name].color_rgb)
        parts = mo.vstack([
            with_help("channel_on", row["on"], hints_on),
            with_help("channel_laser_power_mw", row["laser_power_mw"], hints_on),
            with_help("channel_exposure_ms", row["exposure_ms"], hints_on),
        ], gap=0.4)
        return mo.Html(f'<div style="border-left:4px solid rgb({r},{g},{b});padding:2px 0 2px 10px">{parts.text}</div>')

    def _level_slider(name):
        """Black / white slider of one frame; a channel's is framed in its false color."""
        slider = with_help("manual_display_range", manual_display_range[name], hints_on)
        if name == "Camera":
            return slider
        r, g, b = (int(255 * c) for c in presets.CHANNELS[name].color_rgb)
        return mo.Html(f'<div style="border-left:4px solid rgb({r},{g},{b});padding-left:10px">{slider.text}</div>')

    _multi = controls["acquisition_mode"].value == "Multi-channel"
    _frame_names = [n for n, row in controls["channels"].value.items() if row["on"]] if _multi else ["Camera"]
    _items = [_item("specimen"), _item("objective"), _item("immersion"),
              with_help("focus_drive", focus_drive, hints_on), _item("acquisition_mode")]
    if _multi:
        _items += [_item("excitation_mode")] + [_channel_card(name) for name in presets.CHANNELS]
    else:
        _items += [_item("filter_cube"), _item("laser_lines")]
        # A power slider for each laser line that is switched on.
        _on = {f"{float(nm):.0f} nm" for nm in controls["laser_lines"].value}
        _items += [with_help("laser_power_mw", controls["laser_power_mw"][label], hints_on)
                   for label in controls["laser_power_mw"] if label in _on]
        _items += [_item("exposure_ms")]
    _items += [_item("shutter"), with_help("photobleaching", photobleaching, hints_on)]
    _items += [_item(key) for key in ("binning", "didactic_hints")]
    panel = mo.vstack(_items, gap=1.1)
    # Display controls sit under the image, next to the histogram they act on
    # (like Brightness/Contrast in Fiji): they change only how the data are shown.
    _shown = [_item("display_range")]
    if display_controls["display_range"].value == manual_range_label:
        _shown += [_level_slider(name) for name in _frame_names]
        _shown += [with_help("manual_display_from_image", manual_display_from_image, hints_on)]
    _shown += [_item("hilo_lut")]
    display_panel = mo.vstack(_shown, gap=0.8)
    return display_panel, help_css, hints_on, panel, with_help


@app.cell
def _(
    FOCUS_WARNINGS, IMMERSION_WARNINGS, PHOTOTOXICITY_WARNING_LEAD_S, PHOTOTOXICITY_WARNINGS, PREVIEW_NOTE,
    SHUTTER_CLOSED_NOTE, WAIT_MESSAGES, channel_strip, frames_adu, help_css, hints_on, histogram_view, live_details,
    live_notes, live_readout, microscope, mo, multi_channel, phototox_status, preview_reasons, presets, readout, settings,
    shutter_open, with_help,
):
    # Everything that changes with each frame, shown in place (LiveHtml), below
    # the image: nothing above the image may change height, or it would move.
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
    # A lens hitting the coverslip is always reported: on a real microscope you feel and hear it.
    if microscope.lens_touching(settings):
        _objective = presets.OBJECTIVES[settings.objective_name]
        _warning = mo.callout(mo.md(FOCUS_WARNINGS["lens_touching"].format(
            objective=_objective.name, working_distance_mm=_objective.working_distance_mm,
        )), kind="danger").text + _warning
    if multi_channel and not frames_adu:
        _warning += mo.callout(mo.md("Switch on at least one channel."), kind="info").text
    # Live cells (hints only: with hints off, students must spot damaged cells in the image).
    _tox = phototox_status if hints_on else None
    if _tox is not None and _tox.fragmenting_cells:
        _blebbing = PHOTOTOXICITY_WARNINGS["blebbing"].format(blebbing=_tox.blebbing_cells) if _tox.blebbing_cells else ""
        _warning += mo.callout(mo.md(PHOTOTOXICITY_WARNINGS["damaged"].format(
            fragmenting=_tox.fragmenting_cells, cells=_tox.cells_in_view, blebbing=_blebbing,
            dose=_tox.max_dose_j_per_cm2,
        )), kind="danger").text
    elif (_tox is not None and shutter_open and _tox.seconds_to_damage is not None
          and _tox.seconds_to_damage < PHOTOTOXICITY_WARNING_LEAD_S):
        _warning += mo.callout(mo.md(PHOTOTOXICITY_WARNINGS["soon"].format(seconds=_tox.seconds_to_damage)),
                               kind="warn").text
    if not shutter_open:  # always shown: it explains the black image
        _warning += mo.callout(mo.md(SHUTTER_CLOSED_NOTE), kind="info").text
    elif preview_reasons:  # always shown: it explains why the image looks simplified
        _title, _explanation = WAIT_MESSAGES[next(iter(preview_reasons.values()))]
        _names = {"objective": settings.objective_name, "specimen": settings.specimen_name}
        _warning += mo.callout(mo.md(PREVIEW_NOTE.format(
            title=_title.format(**_names), explanation=_explanation.format(**_names),
        )), kind="info").text
    live_notes.widget.html = help_css + _warning
    live_details.widget.html = help_css + channel_strip.text + with_help("histogram", histogram_view, hints_on).text
    live_readout.widget.html = (
        '<details data-key="details" style="margin-top:10px"><summary style="cursor:pointer;'
        'font:600 13px sans-serif;color:#374151">Details (all numbers)</summary>' + readout.text + "</details>"
    )
    return


@app.cell
def _(display_panel, help_css, hints_on, live_details, live_notes, live_readout, mo, panel, stage_view, with_help):
    # The page layout: built once (and when a control panel changes), never per frame.
    # Image column: a fixed one-line hint, the image and its notes stay pinned to
    # the top of the window (position: sticky), so the image stays in view while
    # the student scrolls the controls on the left. The column stretches to the
    # full page height, so the pin holds all the way down. Below the image scroll
    # the histogram, the display controls and the numbers. In narrow windows,
    # where the columns stack, the image comes first and is not pinned.
    _drag_hint = with_help("stage_view", mo.md("*Drag the image to move the stage.*"), hints_on)
    _css = """<style>
    .output-area:has(.ms-layout) { overflow: visible !important; max-height: none !important; }
    .ms-pinned { position: sticky; top: 0; z-index: 5; background: #fff; padding-bottom: 4px; }
    .ms-display { margin-top: 12px; padding-top: 10px; border-top: 1px solid #e5e7eb; }
    @media (max-width: 880px) { .ms-image-column { order: -1; } .ms-pinned { position: static; } }
    </style>"""
    mo.Html(
        help_css + _css
        + '<div style="font-size:1.7em;font-weight:600;margin:0 0 14px 0">Widefield fluorescence microscope</div>'
        + '<div class="ms-layout" style="display:flex;flex-wrap:wrap;gap:28px;align-items:stretch">'
        + f'<div style="flex:0 0 320px;max-width:320px;align-self:flex-start">{panel.text}</div>'
        + '<div class="ms-image-column" style="flex:0 0 auto;max-width:512px">'
        + f'<div class="ms-pinned">{_drag_hint.text}{stage_view.text}{live_notes.text}</div>'
        + live_details.text
        + '<div class="ms-display"><div style="font:600 13px sans-serif;color:#374151;margin-bottom:6px">'
        + 'Display (changes only how the data are shown)</div>' + display_panel.text + "</div>"
        + live_readout.text + "</div>"
        + "</div>"
    )
    return


@app.cell
def _(idle_timer, mo):
    mo.Html(f'<div style="display:none">{idle_timer.text}</div>')
    return


@app.cell
def _(
    acquisitions, bleaching_on, display_limits, idle_timer, light_schedule, live_clock, microscope,
    preview_reasons, set_bleach_version, set_optics_version, settings, shutter_open, stage_dragging, time,
):
    _SLICE_MS = 400.0  # per 0.5 s timer tick: a click waits at most ~0.4 s
    # Runs after each new frame is sent to the screen (display_limits comes
    # from that cell) and on every timer tick (twice a second). Each run is a
    # short slice of background work (most of the half second between ticks),
    # so the student's own changes get through between ticks:
    # - live light dose: with the shutter open, the real time that passed
    #   doses living cells (phototoxicity, always on) and, with photobleaching
    #   on, bleaches the sample; once bleaching is visible (0.5 %), the image is
    #   re-recorded. The sample's clock also runs with the shutter closed, so
    #   light damage keeps developing in the dark; when its signs advance, the
    #   image is re-recorded;
    # - while a preview is shown: compute the exact optics; as soon as one
    #   channel is ready, the image cell re-runs and shows it exactly;
    # - otherwise: generate the cell textures of the specimen (once), finish
    #   the remaining optics and precompute nearby focus positions for every channel.
    # While the stage is being dragged, only the light dose is kept: optics
    # for positions the stage is just passing through would be wasted work
    # that delays the next frame.
    idle_timer.value, display_limits  # dependencies only
    _now_s = time.monotonic()
    _elapsed_s = 0.0 if live_clock["t"] is None else _now_s - live_clock["t"]
    live_clock["t"] = _now_s
    if shutter_open and light_schedule:
        microscope.illuminate(light_schedule, _elapsed_s, bleach=bleaching_on)
        _visible = bleaching_on and any(
            abs(remaining - live_clock["shown"].get(name, {}).get(dye, 1.0)) > 0.005
            for name, s in acquisitions.items()
            for dye, remaining in microscope.fluorescence_remaining(s).items()
        )
        if _visible:
            set_bleach_version(lambda v: v + 1)
    else:
        microscope.let_time_pass(_elapsed_s)
    if microscope.update_stress(settings.specimen_name):
        set_bleach_version(lambda v: v + 1)
    if stage_dragging:
        pass
    elif preview_reasons:
        _waiting = [acquisitions[name] for name in preview_reasons]
        microscope.build_optics(_waiting, time_budget_ms=_SLICE_MS)
        if any(microscope.frame_ready(_s) for _s in _waiting):
            set_optics_version(lambda v: v + 1)
    else:
        # Cell textures first get half of each slice (once per specimen, a few seconds).
        _textures_done = microscope.prepare_textures(settings.specimen_name, time_budget_ms=_SLICE_MS / 2)
        _budget_ms = _SLICE_MS / (1 if _textures_done else 2)
        for _s in acquisitions.values():
            if not microscope.prefetch(_s, time_budget_ms=_budget_ms / len(acquisitions)):
                break
    return


if __name__ == "__main__":
    app.run()
