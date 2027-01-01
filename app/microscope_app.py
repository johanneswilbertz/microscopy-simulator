# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "anywidget==0.11.0",
#     "numpy",
#     "pillow",
#     "scipy",
# ]
# ///
"""Interactive widefield microscope: fluorescence and transmitted light (marimo app).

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
def _(in_browser):
    _links = {}

    def download_link(data, mimetype):
        """What a lazy mo.download returns. In the browser: a blob: link to the bytes, made in one
        copy; returned bytes would cross to the page as base64 text, ~0.35 s per MB (a 128 MB
        Z-stack took ~45 s). The previous link is released, so at most one file stays in memory."""
        if not in_browser:
            return data
        import js
        from pyodide.ffi import to_js

        if "url" in _links:
            js.URL.revokeObjectURL(_links["url"])
        options = to_js({"type": mimetype}, dict_converter=js.Object.fromEntries)
        blob = js.Blob.new(js.Array.of(to_js(memoryview(data))), options)
        _links["url"] = js.URL.createObjectURL(blob)
        return _links["url"]

    return (download_link,)


@app.cell
def _(in_browser, np):
    # Raw live frames to the page past marimo's messages (#153 step 4). marimo sends widget data as
    # JSON text, so 16-bit channels travel as base64: ~0.25 s per 3-channel frame in the browser,
    # most of it handing the text from Python to the page. A BroadcastChannel copies the bytes
    # themselves (~5 ms); its name is private to this tab, so two open tabs never mix frames.
    # Natively (marimo run) there is no channel: the data go in the widgets' state instead.
    import secrets

    _port = {}
    frame_channel_name = f"microscope-frames-{secrets.token_hex(8)}" if in_browser else ""

    def post_frame(frame_id, full_adu, small_adu):
        """Browser: post a frame's raw channels (`full`) and thumbnails (`small`) as little-endian
        16-bit bytes, keyed by `frame_id`, and return True. Natively: False (nothing sent)."""
        if not in_browser:
            return False
        import js
        from pyodide.ffi import to_js

        if "port" not in _port:
            _port["port"] = js.BroadcastChannel.new(frame_channel_name)
        buffers = {key: [to_js(memoryview(np.ascontiguousarray(adu, dtype="<u2")).cast("B")).buffer for adu in arrays]
                   for key, arrays in (("full", full_adu), ("small", small_adu))}
        message = to_js({"id": frame_id, **buffers}, dict_converter=js.Object.fromEntries)
        _port["port"].postMessage(message, to_js(buffers["full"] + buffers["small"]))  # moved, not copied again
        return True

    return frame_channel_name, post_frame


@app.cell
def _():
    import base64
    import datetime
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
        EXCITATION_MODES, LED_SEQUENTIAL, SCAN_MODES, ChannelSetting, acquisition_time_s, channel_acquisitions,
        illumination_schedule, illumination_time_s,
    )
    from microscope_sim.didactic_help import (
        FOCUS_WARNINGS, HELP, IMMERSION_LIQUIDS, IMMERSION_WARNINGS, PHOTOTOXICITY_WARNING_LEAD_S, PHOTOTOXICITY_WARNINGS, PREVIEW_BADGE, PREVIEW_NOTE,
        DISPLAY_BLEACHING_NOTE, DISPLAY_CLIPPED_NOTE, DISPLAY_CLIPPED_SIDES, RESULTS_EMPTY_NOTE, RESULTS_NOTE, SHUTTER_CLOSED_NOTE, MEMORY_HEAVY_NOTE,
        RESULTS_MEMORY_NOTE, RESULTS_FRAME_NOTE, ACQUIRE_PLAN,
        TRANSMITTED_PROJECTION_NOTE, WAIT_MESSAGES, ZSTACK_WARNINGS, CAMERA_FACTS, CAMERA_SHOW_ALL_NOTE,
        GREYED_OUT_REASONS, HIDDEN_SETTING_NOTE, NO_EXCITATION_NOTES, SPECIMEN_NOTES, FIXED_CUBE_NOTE,
        LED_SEQUENTIAL_NOTE, DISK_GREYED_OUT_REASONS, PINHOLE_READOUT,
        DETECTOR_FACTS, FRAME_TIME_READOUT, LSCM_GREYED_OUT_REASONS, SATURATION_NOTE, SATURATION_NOTE_FRACTION,
        SCAN_PINHOLE_READOUT, COUNTING_FACTS, SCAN_DIRECTIONS, SCAN_PIXEL_READOUT, SCAN_SAMPLING,
        RESULTS_TIMELAPSE_NOTE, TIMELAPSE_SLOWER_NOTE, TIMELAPSE_WARNINGS, TRACKS_MERGE_NOTE, TRACKS_NONE_NOTE,
        TRACKS_NOTE, ZSTACK_COMPUTE_ROW, ZSTEP_VERDICTS, PIXEL_SAMPLING,
    )
    from microscope_sim.tracking import find_tracks
    from microscope_sim import point_detector, scan
    from microscope_sim.spectra import excitation_band_edges_nm
    from microscope_sim.focus import contact_focus_position_um
    from microscope_sim.histogram import ChannelHistogram, adu_counts, axis_upper_adu, histogram_svg
    from microscope_sim.display import (
        auto_contrast_limits, display_clipping, false_color_overlay, manual_range_steps_adu,
        scale_bar_label, scale_bar_length_um, snap_range_to_steps, thumbnail_adu, to_display_rgb,
        TIME_COLOURS_RGB, draw_tracks, HILO_OFF, HILO_OPTIONS, hilo_colors,
    )
    from microscope_sim.microscope import (
        ILLUMINATIONS, SPECIMEN_FACTORIES, AcquisitionSettings, ScanSettings, VirtualMicroscope, default_channels,
        default_light, browser_heap_mb, disk_pinhole_au, scan_pinhole_um, scan_sampling, snap_stage_um,
    )
    from microscope_sim.optics import field_of_view_um, pixel_size_at_sample_nm
    from microscope_sim.snapshot import (
        SnapshotContext, StackContext, png_with_scale_bar, snapshot_filename, snapshot_metadata, snapshot_zip,
        timelapse_metadata, timelapse_zip, with_display, zstack_metadata, zstack_zip,
    )
    from microscope_sim.timelapse import (
        TimeLapsePlan, TimeLapseRecorder, kymograph, kymograph_rows_per_frame, timelapse_cost,
    )
    TRACKS_VIEW = "Tracks (max over time)"  # a time-lapse's projection: coloured by time (T1c)
    from microscope_sim.zstack import (
        ZStackPlan, ZStackRecorder, brightest_row_px, frame_plan, max_intensity_projection, record_frame, stack_cost,
        stacks_to_keep, xz_aspect_ratio, xz_section,
    )

    return (
        AcquisitionSettings, ChannelHistogram, ChannelSetting, DISPLAY_BLEACHING_NOTE, DISPLAY_CLIPPED_NOTE,
        DISPLAY_CLIPPED_SIDES,
        EXCITATION_MODES, FOCUS_WARNINGS, HELP, ILLUMINATIONS,
        IMMERSION_LIQUIDS, IMMERSION_WARNINGS, Image,
        PHOTOTOXICITY_WARNING_LEAD_S, PHOTOTOXICITY_WARNINGS, PREVIEW_BADGE, PREVIEW_NOTE, SHUTTER_CLOSED_NOTE,
        MEMORY_HEAVY_NOTE, SPECIMEN_FACTORIES, VirtualMicroscope, WAIT_MESSAGES, acquisition_time_s, anywidget, browser_heap_mb,
        default_channels, default_light,
        adu_counts, auto_contrast_limits, axis_upper_adu, display_clipping, base64, channel_acquisitions, contact_focus_position_um, false_color_overlay,
        field_of_view_um, histogram_svg, html, illumination_schedule, illumination_time_s, io,
        is_saturated, manual_range_steps_adu, mo, np, pixel_size_at_sample_nm, presets, scale_bar_label,
        scale_bar_length_um, snap_range_to_steps, snap_stage_um, thumbnail_adu, time, to_display_rgb, traitlets,
        RESULTS_EMPTY_NOTE, RESULTS_NOTE, TRANSMITTED_PROJECTION_NOTE, ZSTACK_WARNINGS, ZStackPlan, brightest_row_px,
        CAMERA_FACTS, CAMERA_SHOW_ALL_NOTE, GREYED_OUT_REASONS, HIDDEN_SETTING_NOTE, NO_EXCITATION_NOTES, SPECIMEN_NOTES,
        excitation_band_edges_nm, max_intensity_projection, ZStackRecorder, stack_cost, xz_aspect_ratio, xz_section,
        RESULTS_MEMORY_NOTE, stacks_to_keep,
        FIXED_CUBE_NOTE, LED_SEQUENTIAL, LED_SEQUENTIAL_NOTE,
        SnapshotContext, datetime, png_with_scale_bar, snapshot_filename, snapshot_metadata, snapshot_zip,
        StackContext, zstack_metadata, zstack_zip,
        ACQUIRE_PLAN, RESULTS_FRAME_NOTE, frame_plan, record_frame, with_display,
        DISK_GREYED_OUT_REASONS, PINHOLE_READOUT, disk_pinhole_au,
        DETECTOR_FACTS, FRAME_TIME_READOUT, LSCM_GREYED_OUT_REASONS, SATURATION_NOTE, SATURATION_NOTE_FRACTION,
        SCAN_MODES, SCAN_PINHOLE_READOUT, ScanSettings, point_detector, scan, scan_pinhole_um,
        COUNTING_FACTS, SCAN_DIRECTIONS, SCAN_PIXEL_READOUT, SCAN_SAMPLING, scan_sampling,
        RESULTS_TIMELAPSE_NOTE, TIMELAPSE_SLOWER_NOTE, TIMELAPSE_WARNINGS, TimeLapsePlan, TimeLapseRecorder,
        kymograph, kymograph_rows_per_frame, timelapse_cost, timelapse_metadata, timelapse_zip,
        TIME_COLOURS_RGB, TRACKS_VIEW, draw_tracks, find_tracks, TRACKS_MERGE_NOTE, TRACKS_NONE_NOTE, TRACKS_NOTE,
        ZSTACK_COMPUTE_ROW, ZSTEP_VERDICTS, PIXEL_SAMPLING, HILO_OFF, HILO_OPTIONS, hilo_colors,
    )


@app.cell
def _():
    def duration_text(seconds):
        """A duration as students read it: '0.25 s', '45 s', '2.5 min', '1 h 5 min'."""
        if seconds < 10:
            return f"{seconds:.2g} s" if seconds < 1 else f"{seconds:.1f} s"
        if seconds < 60:
            return f"{seconds:.0f} s"
        if seconds < 3600:
            return f"{seconds / 60:.1f} min".replace(".0 min", " min")
        return f"{int(seconds // 3600)} h {round(seconds % 3600 / 60)} min"

    def interval_text(seconds):
        """A time-lapse interval choice: 'As fast as possible' (0), '0.5 s', '30 s', '2 min'."""
        if seconds == 0:
            return "As fast as possible"
        return f"{seconds:g} s" if seconds < 60 else f"{seconds / 60:g} min"

    return duration_text, interval_text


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
    live_clock = {"t": None, "shown": {}, "tick": None}
    # Manual display levels (black, white ADU) per frame: "Camera" in single-channel
    # mode, one per channel in multi-channel mode. They are replaced, and the
    # sliders rebuilt, only by "Set from image" or by switching to Manual; dragging
    # a slider does not go through this state. `shown_frames` keeps the last
    # frames so those two actions can measure their auto-contrast levels.
    get_manual_levels, set_manual_levels = mo.state({})
    shown_frames = {"adu": {}}
    # Photobleaching switch position: off for every specimen (a specimen change
    # turns it off again). The student can flip it afterwards.
    get_bleaching_default, set_bleaching_default = mo.state(False)
    # Display range of the live view: Auto contrast by default, Manual while
    # photobleaching is on (fixed levels show the fading). Set by the photobleaching
    # switch and a specimen change; the student can still choose either by hand.
    get_display_range, set_display_range = mo.state("Auto contrast")
    # Immersion drop on the coverslip (dropdown label). A new specimen is a new slide: the
    # drop goes with the old one ("None (air)"). An objective change keeps it (it stays on the glass).
    get_immersion, set_immersion = mo.state("None (air)")
    # Z-stacks: the stored bottom and top focus positions (None until set), the
    # acquisitions (frames and stacks) shown in the Results tab (oldest first, each
    # with the settings it was acquired with), and a counter that closes the shutter
    # after each stack (live view stops, as in acquisition software).
    get_z_bottom, set_z_bottom = mo.state(None)
    get_z_top, set_z_top = mo.state(None)
    get_results, set_results = mo.state([])
    # The shutter's start value: ("closed" after a stack or time-lapse, "open" after a microscope change
    # (#155), a count), so every event rebuilds the shutter control, even with the same kind.
    get_shutter_event, set_shutter_event = mo.state(("open", 0))
    # Acquire clicks handled (each acquires once), frames and stacks so far (their numbers in Results).
    acquire_clicks = {"handled": 0, "frames": 0, "stacks": 0, "timelapses": 0}
    # The line under Acquire: what a click records now ("plan") and the outcome of the last click.
    acquire_status = {"plan": "", "feedback": "", "sticky": False}
    # The Z-stack or time-lapse being recorded in slices (zstack.ZStackRecorder, timelapse.TimeLapseRecorder;
    # None when idle), the setup as of its click, and the Cancel clicks seen when it started (a later click
    # cancels it).
    acquire_job = {"recorder": None, "job": None, "cancels": 0}
    # The open tab (Live / Results), kept across page rebuilds; bumping
    # tab_switch rebuilds the page with the tab in `view_tab` open.
    view_tab = {"tab": "Live"}
    get_tab_switch, set_tab_switch = mo.state(0)
    return (
        acquire_clicks, acquire_job, acquire_status,
        get_bleach_version, get_bleaching_default, get_display_range, get_immersion, get_shutter_event, get_manual_levels,
        get_optics_version, get_results, get_tab_switch, get_z_bottom, get_z_top, live_clock, microscope,
        set_bleach_version, set_bleaching_default, set_display_range, set_immersion, set_shutter_event, set_manual_levels,
        set_optics_version, set_results, set_tab_switch, set_z_bottom, set_z_top, shown_frames, view_tab,
    )


@app.cell
def _():
    # Painting raw camera data on the page (#153 step 4), shared by the live image (StageView) and
    # its channel thumbnails (ChannelThumbs). Python sends each channel's 16-bit grey levels once
    # per frame; the page maps them to screen pixels with the same arithmetic as
    # display.to_display_rgb (grey, Hi/Lo) and display.false_color_overlay (color merge): float32
    # steps (Math.fround) and truncation to 0-255. A contrast, Hi/Lo or channel choice then sends
    # only a few numbers, and Python no longer builds and compresses RGB pictures for every frame.
    PAINT_JS = r"""
    function u16(view) {  // ArrayBuffer or DataView of little-endian 16-bit values -> Uint16Array
      if (view instanceof ArrayBuffer) return new Uint16Array(view);
      if (view.byteOffset % 2 === 0) return new Uint16Array(view.buffer, view.byteOffset, view.byteLength >> 1);
      return new Uint16Array(view.buffer.slice(view.byteOffset, view.byteOffset + view.byteLength));
    }
    function frameStore(model, onData) {
      // Raw frames Python posts on this tab's BroadcastChannel (`channel`; browser only), by frame
      // id: {id, full: [one buffer per channel], small: [thumbnails]}. The last three are kept,
      // because a frame's data and its description (`frame`, `tiles`) arrive in either order.
      // One store per page, shared by every view: marimo may draw a widget anew (e.g. after a
      // window resize), and the new view must find the frame already on screen.
      const name = model.get("channel");
      if (!name) return { frames: new Map(), close: () => {} };
      const stores = (globalThis.__microscopeFrames ||= {});
      if (!stores[name]) {
        const store = (stores[name] = { frames: new Map(), listeners: new Set() });
        new BroadcastChannel(name).onmessage = (e) => {
          store.frames.set(e.data.id, e.data);
          for (const id of store.frames.keys()) if (id < e.data.id - 2) store.frames.delete(id);
          for (const listener of store.listeners) listener();
        };
      }
      const store = stores[name];
      store.listeners.add(onData);
      return { frames: store.frames, close: () => store.listeners.delete(onData) };
    }
    function paintPixels(canvas, w, h, layers, hilo, satAdu, loAdu) {
      // layers: [{adu, black, white, color}]: one without a color = grey (with Hi/Lo), else a merge.
      if (canvas.width !== w) canvas.width = w;
      if (canvas.height !== h) canvas.height = h;
      const ctx = canvas.getContext("2d"), image = ctx.createImageData(w, h), px = image.data, n = w * h;
      const f = Math.fround;
      if (layers.length === 1 && !layers[0].color) {
        const { adu, black, white } = layers[0], b = f(black), scale = f(255 / Math.max(white - black, 1e-9));
        const lut = new Uint8Array(65536);
        for (let a = 0; a < 65536; a++) lut[a] = Math.min(Math.max(f(f(a - b) * scale), 0), 255);
        for (let i = 0, j = 0; i < n; i++, j += 4) {
          const a = adu[i];
          // hilo: [[saturated rgb], [no-signal rgb]] (display.hilo_colors) or null
          if (hilo && a <= loAdu) { [px[j], px[j + 1], px[j + 2]] = hilo[1]; }
          else if (hilo && a >= satAdu) { [px[j], px[j + 1], px[j + 2]] = hilo[0]; }
          else { px[j] = px[j + 1] = px[j + 2] = lut[a]; }
          px[j + 3] = 255;
        }
      } else {
        const sum = new Float32Array(3 * n);
        for (const { adu, black, white, color } of layers) {
          const b = f(black), range = f(Math.max(white - black, 1e-9)), c = color.map(f);
          const lut = new Float32Array(65536);
          for (let a = 0; a < 65536; a++) lut[a] = Math.min(Math.max(f(f(a - b) / range), 0), 1);
          for (let i = 0, j = 0; i < n; i++, j += 3) {
            const v = lut[adu[i]];
            sum[j] += f(v * c[0]); sum[j + 1] += f(v * c[1]); sum[j + 2] += f(v * c[2]);
          }
        }
        for (let i = 0, j = 0, k = 0; i < n; i++, j += 4, k += 3) {
          // "| 0" truncates like numpy's astype(uint8); the page's pixel array would round
          px[j] = f(Math.min(sum[k], 1) * 255) | 0; px[j + 1] = f(Math.min(sum[k + 1], 1) * 255) | 0;
          px[j + 2] = f(Math.min(sum[k + 2], 1) * 255) | 0; px[j + 3] = 255;
        }
      }
      ctx.putImageData(image, 0, 0);
    }
    """
    return (PAINT_JS,)


@app.cell
def _(PAINT_JS, anywidget, traitlets):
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

        The picture is a canvas painted on the page (#153 step 4): `frame` describes the raw 16-bit
        channels, `look` how to show them (black/white levels, colors, Hi/Lo). Python sets both at
        once (hold_sync) and sends `frame` only when the data are new. In the browser the data
        themselves come on the tab's frame channel (post_frame), natively in `frame["data"]`.
        """

        _esm = PAINT_JS + r"""
        function render({ model, el }) {
          // Shown size (B6): the column's width, at most 800 px, and (while the image is pinned)
          // small enough to leave room below it for the controls (B1). Python works in units of
          // `display_px` (512, the simulation grid); `k` converts to the pixels on screen.
          const base = model.get("display_px");
          let size = base;
          const k = () => base / size;
          const box = document.createElement("div");
          box.style.cssText = "overflow:hidden;position:relative;" +
            "background:#111;cursor:grab;touch-action:none;user-select:none;border-radius:4px";
          const img = document.createElement("canvas");  // the picture, painted from `frame` and `look`
          img.dataset.live = "image";
          img.style.cssText = "display:block;image-rendering:pixelated";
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
          // Preview badge (U15): tells that the exact image at this focus is still coming.
          const badge = document.createElement("div");
          badge.style.cssText = "position:absolute;right:8px;top:8px;display:none;color:#fff;" +
            "font:12px sans-serif;background:rgba(180,83,9,.85);padding:2px 6px;border-radius:3px";
          const drawBadge = () => {
            const [text, tip] = model.get("badge");
            badge.textContent = text || "";
            badge.title = tip || "";
            badge.style.display = text ? "block" : "none";
          };
          model.on("change:badge", drawBadge);
          drawBadge();
          box.append(img, note, bar, badge);
          el.append(box);
          const drawBar = () => {
            const length_um = model.get("scale_bar_um");
            bar.style.display = length_um > 0 ? "block" : "none";
            barLine.style.width = `${length_um / (model.get("um_per_display_px") * k())}px`;
            barLabel.textContent = model.get("scale_bar_label");
          };
          model.on("change:scale_bar_um", drawBar);
          model.on("change:scale_bar_label", drawBar);
          model.on("change:um_per_display_px", drawBar);
          drawBar();

          let frame = model.get("frame");      // picture on screen: {names, shape, data, stage_um, um_per_px}
          const paint = () => {
            const f = model.get("frame"), look = model.get("look");
            const raw = f.data.length ? f.data : (store.frames.get(f.id) || {}).full;
            if (f.names.length && !raw) return;  // its data are still on the way: painted when they arrive
            const data = Object.fromEntries(f.names.map((name, i) => [name, u16(raw[i])]));
            const layers = look.layers.filter((l) => data[l.name])
              .map((l) => ({ adu: data[l.name], black: l.black, white: l.white, color: l.color }));
            paintPixels(img, f.shape[1], f.shape[0], layers, look.hilo, look.sat_adu, look.lo_adu);
          };
          let queued = false;  // `frame` and `look` arrive together: paint once, after both
          const schedulePaint = () => {
            if (queued) return;
            queued = true;
            queueMicrotask(() => { queued = false; paint(); });
          };
          model.on("change:look", schedulePaint);
          const store = frameStore(model, schedulePaint);
          let target = null;                  // stage position under the pointer while dragging
          let dragFrom = null;                // [pointer x, pointer y, stage x, stage y] at drag start
          let waiting = false, waitTimer = null;
          const umPerPx = () => model.get("um_per_display_px") * k();  // micrometers per pixel on screen
          const differs = (a, b) => Math.abs(a[0] - b[0]) >= umPerPx() || Math.abs(a[1] - b[1]) >= umPerPx();
          const place = () => {  // slide the picture so its content sits under the pointer
            const shown = frame.stage_um, t = target || shown, scale = (frame.um_per_px || model.get("um_per_display_px")) * k();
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
            schedulePaint();
            if (waiting && !differs(frame.stage_um, model.get("stage_um"))) {  // the requested frame is here
              waiting = false;
              clearTimeout(waitTimer);
            }
            if (!dragFrom && target && !differs(target, frame.stage_um)) target = null;
            place();
            request();  // the newest position, or the end of the drag, if not sent yet
            note.style.display = waiting || target ? "block" : "none";
          });
          paint();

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
          const resize = () => {  // same rules as the media queries of the page layout (L1, B1)
            const pinned = window.matchMedia("(min-height: 760px) and (min-width: 881px)").matches;
            const beside = window.matchMedia("(min-width: 1280px)").matches;  // review column right of the image
            // Pinned with the review column beside it: the window height minus the hint and the notes.
            // Pinned with the review column below: a row of thumbnails must fit under the image.
            const room = window.innerHeight - (pinned ? (beside ? 170 : 400) : 140);
            const width = el.getBoundingClientRect().width || base;
            const next = Math.round(Math.max(320, Math.min(width, 800, room)));
            if (next === size && box.style.width) return;
            size = next;
            for (const e of [box, img]) { e.style.width = `${size}px`; e.style.height = `${size}px`; }
            drawBar();
            place();
          };
          el.style.display = "block";
          new ResizeObserver(resize).observe(el);
          window.addEventListener("resize", resize);
          resize();
          return () => store.close();
        }
        export default { render };
        """
        channel = traitlets.Unicode("").tag(sync=True)  # this tab's frame channel (post_frame); "" natively
        frame = traitlets.Dict({"id": 0, "names": [], "shape": [512, 512], "data": [],
                                "stage_um": [0.0, 0.0], "um_per_px": 0.1}).tag(sync=True)
        look = traitlets.Dict({"layers": [], "hilo": False, "sat_adu": 65535, "lo_adu": 0}).tag(sync=True)
        display_px = traitlets.Int(512).tag(sync=True)
        um_per_display_px = traitlets.Float(0.1).tag(sync=True)
        stage_limit_um = traitlets.Float(200.0).tag(sync=True)
        stage_um = traitlets.List([0.0, 0.0]).tag(sync=True)
        dragging = traitlets.Bool(False).tag(sync=True)
        scale_bar_um = traitlets.Float(0.0).tag(sync=True)  # 0 = hidden
        scale_bar_label = traitlets.Unicode("").tag(sync=True)
        badge = traitlets.List(["", ""]).tag(sync=True)  # (text, tooltip) over the image; "" = hidden

    return (StageView,)


@app.cell
def _(anywidget, traitlets):
    class FocusDrive(anywidget.AnyWidget):
        """Coarse and fine focus knobs turning one shared focus drive.

        Like on a real stand, both knobs move the same position, so the fine
        knob never runs out of travel. Turn a knob by dragging up/down, with
        the mouse wheel or the arrow keys; Left / Right arrow anywhere on the
        page turn the fine knob (Shift: coarse) unless another control uses
        the arrows itself. The newest position is sent to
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
            // A screen reader announces the knob as a slider with the focus position (U10).
            dial.setAttribute("role", "slider");
            dial.setAttribute("aria-label", `${label} focus`);
            dial.setAttribute("aria-orientation", "vertical");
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
            turns.push(() => {
              mark.style.transform = `rotate(${(position / um_per_turn) * 360}deg)`;
              const [low, high] = model.get("travel_um");
              dial.setAttribute("aria-valuemin", String(low));
              dial.setAttribute("aria-valuemax", String(Math.min(high, model.get("limit_um"))));
              dial.setAttribute("aria-valuenow", String(position));
              dial.setAttribute("aria-valuetext", `${position.toFixed(2)} µm`);
            });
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
          // Anywhere on the page: Left / Right arrow = fine focus, with Shift = coarse; unless a
          // control that uses the arrow keys itself has the keyboard focus. One listener per page.
          const ARROW_CONTROLS = "input, textarea, select, [contenteditable], [role=slider], [role=radio], " +
            "[role=radiogroup], [role=combobox], [role=listbox], [role=option], [role=tab], [role=menuitem]";
          const onKey = (e) => {
            const direction = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
            if (!direction || e.defaultPrevented || e.ctrlKey || e.altKey || e.metaKey || !el.isConnected) return;
            const origin = e.composedPath()[0];  // the real element, also inside shadow roots
            if (origin instanceof Element && origin.closest(ARROW_CONTROLS)) return;
            e.preventDefault();
            move(direction * (e.shiftKey ? model.get("coarse_um") : model.get("fine_um"))[1]);
          };
          if (window.__focusArrowKeys) document.removeEventListener("keydown", window.__focusArrowKeys);
          window.__focusArrowKeys = onKey;
          document.addEventListener("keydown", onKey);
          // A tab clicked with the mouse gives up the keyboard focus, so the arrow keys focus the sample
          // again instead of switching tabs (keyboard users who reach the tabs with Tab keep them).
          const onClick = (e) => {
            const tab = e.detail > 0 && e.composedPath()[0] instanceof Element && e.composedPath()[0].closest("[role=tab]");
            if (tab) setTimeout(() => tab.blur(), 0);
          };
          if (window.__focusTabClicks) document.removeEventListener("click", window.__focusTabClicks);
          window.__focusTabClicks = onClick;
          document.addEventListener("click", onClick);
          model.on("change:ack", () => { waiting = false; clearTimeout(timer); send(); });
          model.on("change:home", () => { position = model.get("position_um"); show(); });  // a new slide
          model.on("change:limit_um", () => {  // e.g. switched to a lens with a shorter working distance
            if (position > model.get("limit_um")) { position = model.get("limit_um"); send(); }
            show();  // also the knobs' aria-valuemax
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
        home = traitlets.Int(0).tag(sync=True)  # Python moved the drive (a new specimen): take position_um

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
        // Hover cards (help_css) open below their control; where the window has no room below,
        // open them above it (class ms-up). U10: a card also opens while its control has the
        // keyboard focus (ms-key), the touch-screen (i) button pins it (ms-pin), and Esc closes it
        // (ms-shut, until the pointer or focus leaves). Installed once per page, by the first LiveHtml.
        function flipCards() {
          if (window.__msCardFlip) return;
          window.__msCardFlip = true;
          const helpOf = (event) => event.composedPath().find((n) => n.classList && n.classList.contains("ms-help"));
          const cardOf = (help) => help && [...help.children].find((c) => c.classList.contains("ms-card"));
          const place = (help) => {
            const card = cardOf(help);
            if (!card) return;
            const box = help.getBoundingClientRect(), need = card.offsetHeight + 8;
            help.classList.toggle("ms-up", box.bottom + need > window.innerHeight && box.top > need);
          };
          const unpin = (except) => document.querySelectorAll(".ms-help.ms-pin").forEach((h) => {
            if (h === except) return;
            h.classList.remove("ms-pin");
            h.querySelector(":scope > .ms-info")?.setAttribute("aria-expanded", "false");
          });
          let keyboard = false;  // focus from the keyboard (Tab), not from a click
          document.addEventListener("keydown", (e) => {
            if (e.key === "Tab") keyboard = true;
            if (e.key !== "Escape") return;
            unpin(null);
            document.querySelectorAll(".ms-help.ms-key, .ms-help:hover").forEach((h) => h.classList.add("ms-shut"));
          }, true);
          document.addEventListener("pointerdown", (event) => {
            keyboard = false;
            const info = event.composedPath().find((n) => n.classList && n.classList.contains("ms-info"));
            unpin(info ? info.parentElement : null);  // a tap elsewhere closes pinned cards
          }, true);
          document.addEventListener("click", (event) => {
            const info = event.composedPath().find((n) => n.classList && n.classList.contains("ms-info"));
            if (!info) return;
            const help = info.parentElement, on = !help.classList.contains("ms-pin");
            help.classList.toggle("ms-pin", on);
            info.setAttribute("aria-expanded", String(on));
            if (on) place(help);
          }, true);
          document.addEventListener("mouseover", (event) => place(helpOf(event)), true);
          document.addEventListener("mouseout", (event) => {
            const help = helpOf(event);
            if (help && !help.contains(event.relatedTarget)) help.classList.remove("ms-shut");
          }, true);
          document.addEventListener("focusin", (event) => {
            const help = helpOf(event);
            if (!help || !keyboard) return;
            help.classList.add("ms-key");
            place(help);
          }, true);
          document.addEventListener("focusout", (event) => {
            const help = helpOf(event);
            if (help) help.classList.remove("ms-key", "ms-shut");
          }, true);
        }
        function render({ model, el }) {
          flipCards();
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
    live_lens = mo.ui.anywidget(LiveHtml())  # U7: the objective and microscope, above the image
    live_details = mo.ui.anywidget(LiveHtml())
    live_readout = mo.ui.anywidget(LiveHtml())
    live_zstack = mo.ui.anywidget(LiveHtml())  # Z-stack cost table and warnings
    live_timelapse = mo.ui.anywidget(LiveHtml())  # time-lapse cost table and warnings
    live_results = mo.ui.anywidget(LiveHtml())  # Results tab: picture, histogram, metadata
    live_acquire = mo.ui.anywidget(LiveHtml())  # under Acquire: what a click records now, or why not
    live_results_info = mo.ui.anywidget(LiveHtml())  # Results tab: histogram, notes, settings table
    return (
        live_acquire, live_details, live_lens, live_notes, live_readout, live_results, live_results_info,
        live_timelapse, live_zstack,
    )


@app.cell
def _(PAINT_JS, anywidget, frame_channel_name, mo, traitlets):
    class ChannelThumbs(anywidget.AnyWidget):
        """Grey thumbnails of every channel, two per row under the image (B4). Grey on black is the
        best way to judge one channel's levels. A click shows that channel alone in the image
        (`solo`). While one channel is shown alone, a color "Merged" tile comes first (name ""):
        a click on it, or on the outlined channel again, goes back to the merged image. Python sets
        `tiles` ([{name, src, color}]); the widget is made once, so a click is never lost. Live
        tiles carry raw data instead of `src` (#153 step 4: `shape`, `black`, `white`, `rgb`,
        `hilo`, `sat_adu`, and `data`, or in the browser `frame` and `index` on the frame channel)
        and are painted on the page; the "Merged" tile then has `merge: true` and is painted from
        the channel tiles."""

        _esm = PAINT_JS + r"""
        function paintTile(canvas, t, tiles, pixels) {
          const channels = tiles.filter((c) => c.shape);
          const layer = (c, color) => ({ adu: pixels(c), black: c.black, white: c.white, color });
          const layers = t.merge ? channels.map((c) => layer(c, c.rgb)) : [layer(t, null)];
          if (!layers.length || layers.some((l) => !l.adu)) return;  // data still on the way
          const ref = t.merge ? channels[0] : t;
          paintPixels(canvas, ref.shape[1], ref.shape[0], layers, ref.hilo, ref.sat_adu, ref.lo_adu);
        }
        function render({ model, el }) {
          const pixels = (c) => {
            if (c.data) return u16(c.data);
            const sent = store.frames.get(c.frame);
            return sent ? u16(sent.small[c.index]) : null;
          };
          const draw = () => {
            const tiles = model.get("tiles"), solo = model.get("solo");
            el.replaceChildren();
            if (!tiles.length) return;
            const grid = document.createElement("div");
            grid.style.cssText = "display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;" +
              "max-width:430px;margin:10px 0 4px 0";
            for (const t of tiles) {
              const on = t.name === solo;
              const tile = document.createElement("button");
              tile.type = "button";
              tile.dataset.channel = t.name;
              tile.setAttribute("aria-pressed", on ? "true" : "false");
              tile.style.cssText = "all:unset;box-sizing:border-box;cursor:pointer;display:block;text-align:center;" +
                "font:12px sans-serif;padding:3px;border-radius:5px;" +
                (on ? "outline:3px solid #2563eb" : "outline:1px solid #e5e7eb");
              const img = document.createElement(t.src ? "img" : "canvas");
              if (t.src) img.src = t.src; else paintTile(img, t, tiles, pixels);
              img.style.cssText = "display:block;width:100%;aspect-ratio:1;border-radius:3px;image-rendering:pixelated";
              const label = document.createElement("div");
              const mark = document.createElement("span");
              mark.textContent = t.name ? "\u25A0 " : "";
              mark.style.cssText = `color:${t.color};font-weight:600`;
              label.append(mark, t.name ? t.name + (on ? " (shown alone)" : "") : "Merged (all channels)");
              tile.append(img, label);
              tile.addEventListener("click", () => { model.set("solo", on ? "" : t.name); model.save_changes(); });
              grid.append(tile);
            }
            const hint = document.createElement("div");
            hint.textContent = solo ? "Click Merged to see all channels together again."
              : "Click a channel to see it alone, in grey, in the image.";
            hint.style.cssText = "font:12px sans-serif;color:#6b7280;margin-bottom:4px";
            el.append(grid, hint);
          };
          const store = frameStore(model, draw);
          draw();
          model.on("change:tiles", draw);
          model.on("change:solo", draw);
          return () => store.close();
        }
        export default { render };
        """
        tiles = traitlets.List([]).tag(sync=True)
        solo = traitlets.Unicode("").tag(sync=True)  # channel shown alone; "" = merged image
        channel = traitlets.Unicode("").tag(sync=True)  # this tab's frame channel (post_frame); "" natively

    live_thumbnails = mo.ui.anywidget(ChannelThumbs(channel=frame_channel_name))
    results_thumbnails = mo.ui.anywidget(ChannelThumbs())
    # For the cells that only place them on the page: naming a widget re-runs a cell on every click.
    thumbnails_box = {"live": live_thumbnails, "results": results_thumbnails}
    return live_thumbnails, results_thumbnails, thumbnails_box


@app.cell
def _(anywidget, mo, traitlets):
    from microscope_sim import __version__ as app_version
    from microscope_sim.problem_report import (
        ERROR_CHARS, ERROR_LINES, MAX_URL_CHARS, REPORT_FIELD, issue_url_base, settings_lines as report_settings_lines,
    )

    class ReportProblem(anywidget.AnyWidget):
        """F1: "Report a problem" in the page header. A click opens a small panel: open GitHub's
        New issue page with the report filled in by the link, or copy the report (for an e-mail).
        Python keeps `settings_text` current; the page adds what only it knows: the build
        (build-info.json), the browser and the last Python error. In the published app Python
        errors appear nowhere on the page, only as "[STDERR]" lines in the browser console, so
        the widget listens there. Same layout as problem_report.compose_report / issue_url."""

        _esm = r"""
        function listen() {  // once per page: remember the last error printed by Python
          if (window.__msProblems) return window.__msProblems;
          const state = { error: "" };
          const remember = (text) => { if (/Traceback|Error|Exception/.test(text)) state.error = text; };
          for (const kind of ["log", "warn", "error"]) {
            const original = console[kind];
            console[kind] = function (...args) {
              try {
                if (typeof args[0] === "string" && args[0].includes("[STDERR]")) {
                  const text = args.filter((a, i) => !(i === 1 && /color:/.test(String(a))))
                    .map(String).join(" ").replace("%c[STDERR]", "").trim();
                  // marimo prints a traceback, then the same error as JSON: keep the traceback
                  if (!(text.includes('{"type":"exception"') && state.error.includes("Traceback"))) remember(text);
                }
              } catch (e) { /* never break the console */ }
              return original.apply(this, args);
            };
          }
          window.addEventListener("error", (e) => remember(`JavaScript error: ${e.message}`));
          window.addEventListener("unhandledrejection", (e) => remember(`JavaScript error: ${e.reason}`));
          window.__msProblems = state;
          return state;
        }

        function browserName() {
          const data = navigator.userAgentData;
          if (data && data.brands) {
            const brands = data.brands.filter((b) => !/Not/.test(b.brand)).map((b) => `${b.brand} ${b.version}`);
            return `${brands.join(", ")} on ${data.platform || "?"}`;
          }
          return navigator.userAgent;
        }

        function render({ model, el }) {
          const state = listen();
          let version = model.get("app_version");
          fetch("build-info.json").then((r) => r.json())
            .then((info) => { version = `${info.app_version} (commit ${info.git_commit})`; }).catch(() => {});
          const shortError = (text) => {
            const lines = text.trim().split("\n").filter((l) => l.trim());
            return lines.slice(-model.get("error_lines")).join("\n").slice(-model.get("error_chars"));
          };
          const report = () => `version: ${version}\nbrowser: ${browserName()}\n\n${model.get("settings_text")}` +
            `\n\nlast Python error:\n${state.error.trim() ? shortError(state.error) : "none seen"}`;
          const link = (text) => {
            const base = `${model.get("url_base")}&${model.get("field")}=`;
            while ((base + encodeURIComponent(text)).length > model.get("max_url") && text.length > 20) {
              text = text.slice(0, Math.floor(text.length * 0.9)).trimEnd() + "\n(shortened)";
            }
            return base + encodeURIComponent(text);
          };

          el.style.cssText = "position:relative;display:inline-block;font:13px sans-serif";
          const button = document.createElement("button");
          button.type = "button";
          button.textContent = "Report a problem";
          button.style.cssText = "all:unset;cursor:pointer;color:#374151;border:1px solid #d1d5db;" +
            "border-radius:6px;padding:5px 11px;background:#fff";
          const panel = document.createElement("div");
          panel.dataset.reportPanel = "";
          panel.style.cssText = "display:none;position:absolute;right:0;top:calc(100% + 6px);z-index:200;" +
            "width:350px;background:#fff;border:1px solid #d1d5db;border-radius:8px;" +
            "box-shadow:0 6px 20px rgba(0,0,0,.15);padding:12px 14px;color:#1f2937;line-height:1.45";
          panel.innerHTML =
            "<div style='font-weight:600;margin-bottom:6px'>Report a problem</div>" +
            "<div>Opens GitHub's <i>New issue</i> page with the settings and the last error filled in. " +
            "Describe what happened, then submit (needs a GitHub account). No account: copy the report " +
            "and e-mail it to your teacher.</div>" +
            "<div style='margin:8px 0;color:#92400e'><b>The report is public:</b> do not add names or e-mail addresses.</div>" +
            "<div style='display:flex;gap:8px;align-items:center;flex-wrap:wrap'>" +
            "<a data-open target='_blank' rel='noopener' style='background:#2563eb;color:#fff;text-decoration:none;" +
            "border-radius:6px;padding:5px 11px'>Open on GitHub</a>" +
            "<button type='button' data-copy style='all:unset;cursor:pointer;border:1px solid #d1d5db;" +
            "border-radius:6px;padding:4px 10px'>Copy report</button>" +
            "<span data-status style='color:#059669'></span></div>" +
            "<details style='margin-top:8px'><summary style='cursor:pointer;color:#4b5563'>What is sent</summary>" +
            "<pre data-report style='white-space:pre-wrap;font:11px monospace;max-height:220px;overflow:auto;" +
            "background:#f9fafb;padding:6px;margin:6px 0 0 0'></pre></details>" +
            "<button type='button' data-close aria-label='Close' style='all:unset;cursor:pointer;position:absolute;" +
            "top:6px;right:10px;font-size:18px;color:#6b7280'>&times;</button>";
          const open = panel.querySelector("[data-open]"), status = panel.querySelector("[data-status]");
          const refresh = () => {
            const text = report();
            open.href = link(text);
            panel.querySelector("[data-report]").textContent = text;
            return text;
          };
          button.addEventListener("click", () => {
            const show = panel.style.display === "none";
            if (show) { refresh(); status.textContent = ""; }
            panel.style.display = show ? "block" : "none";
          });
          open.addEventListener("mousedown", refresh);  // the latest settings and error
          open.addEventListener("focus", refresh);
          panel.querySelector("[data-close]").addEventListener("click", () => { panel.style.display = "none"; });
          panel.querySelector("[data-copy]").addEventListener("click", () => {
            const text = refresh();
            const done = () => { status.textContent = "Copied"; };
            const fallback = () => {  // older browsers, or no clipboard permission
              const area = document.createElement("textarea");
              area.value = text;
              el.append(area);
              area.select();
              document.execCommand("copy");
              area.remove();
              done();
            };
            if (navigator.clipboard) navigator.clipboard.writeText(text).then(done, fallback); else fallback();
          });
          model.on("change:settings_text", () => { if (panel.style.display !== "none") refresh(); });
          el.append(button, panel);
        }
        export default { render };
        """
        settings_text = traitlets.Unicode("").tag(sync=True)
        url_base = traitlets.Unicode("").tag(sync=True)
        field = traitlets.Unicode("").tag(sync=True)
        max_url = traitlets.Int(7500).tag(sync=True)
        error_lines = traitlets.Int(15).tag(sync=True)
        error_chars = traitlets.Int(1500).tag(sync=True)
        app_version = traitlets.Unicode("").tag(sync=True)

    report_problem = mo.ui.anywidget(ReportProblem(
        url_base=issue_url_base(), field=REPORT_FIELD, max_url=MAX_URL_CHARS, error_lines=ERROR_LINES,
        error_chars=ERROR_CHARS, app_version=app_version,
    ))
    return report_problem, report_settings_lines


@app.cell
def _(anywidget, mo, traitlets):
    class TabBar(anywidget.AnyWidget):
        """The control panel's tab bar, made once and never rebuilt. A marimo tab widget had to be
        rebuilt when the microscope changed (the point scan calls its camera tab "Detector"); a tab
        clicked while Python was busy then reached Python, but the page drew the new bar with the
        old tab open: the bar showed one tab and the panel another. Here Python only renames tabs
        (`labels`, [[page, label]]); `value` is the open page, set by a click or the arrow keys."""

        _esm = r"""
        function render({ model, el }) {
          const bar = document.createElement("div");
          bar.setAttribute("role", "tablist");
          bar.dataset.msControls = "yes";  // the control panel's bar (the browser tests wait for its page)
          bar.style.cssText = "display:inline-flex;gap:0;padding:4px;border-radius:8px;background:#f1f5f9;"
            + "font:14px sans-serif;flex-wrap:wrap";  // one line in the 360 px panel, as marimo's tabs
          const choose = (page) => { if (model.get("value") !== page) { model.set("value", page); model.save_changes(); } };
          const draw = () => {
            const open = model.get("value");
            bar.replaceChildren(...model.get("labels").map(([page, label], i, all) => {
              const tab = document.createElement("button");
              const on = page === open;
              tab.type = "button";
              tab.textContent = label;
              tab.setAttribute("role", "tab");
              tab.setAttribute("aria-selected", on ? "true" : "false");
              tab.tabIndex = on ? 0 : -1;
              tab.style.cssText = "border:0;border-radius:6px;padding:6px 10px;cursor:pointer;font:inherit;"
                + (on ? "background:#fff;color:#111827;box-shadow:0 1px 2px rgba(0,0,0,.12)"
                      : "background:transparent;color:#6b7280");
              tab.addEventListener("click", () => choose(page));
              tab.addEventListener("keydown", (e) => {  // Left / Right move between tabs (WAI-ARIA tabs)
                const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
                if (!step) return;
                e.preventDefault();
                choose(all[(i + step + all.length) % all.length][0]);
                setTimeout(() => bar.querySelector("[aria-selected=true]")?.focus(), 0);
              });
              return tab;
            }));
          };
          draw();
          model.on("change:labels", draw);
          model.on("change:value", draw);
          el.appendChild(bar);
        }
        export default { render };
        """
        labels = traitlets.List([]).tag(sync=True)
        value = traitlets.Unicode("Settings").tag(sync=True)

    # The pages; the point-scanning confocal calls its camera page "Detector" (C1a). Six tabs did not fit.
    CONTROL_TABS = ("Settings", "Objective", "Light", "Camera", "Z & time")
    control_tabs = mo.ui.anywidget(TabBar(labels=[[name, name] for name in CONTROL_TABS], value=CONTROL_TABS[0]))
    return CONTROL_TABS, control_tabs


@app.cell
def _(CONTROL_TABS, control_tabs, microscope_menu, presets):
    # The tab labels follow the microscope; the tab bar itself is never rebuilt (TabBar).
    _point_scan = presets.MICROSCOPES[microscope_menu.value].scan_head is not None
    control_tab_labels = {name: "Detector" if name == "Camera" and _point_scan else name for name in CONTROL_TABS}
    control_tabs.widget.labels = [[name, label] for name, label in control_tab_labels.items()]
    return (control_tab_labels,)


@app.cell
def _(
    FocusDrive, HELP, HILO_OFF, HILO_OPTIONS, SPECIMEN_FACTORIES, StageView, auto_contrast_limits, frame_channel_name, microscope, mo, presets,
    shown_frames,
):
    # Controls that stay when the microscope changes (B9): stage, focus and display.
    # `display_controls` only changes how a recorded frame is shown, so the frame
    # cell never depends on it (tests/test_app_wiring.py).
    manual_range_label = "Manual"

    def levels_from_image():
        """Manual levels with each frame on screen set to its own auto-contrast levels."""
        shown = {name: auto_contrast_limits(adu) for name, adu in shown_frames["adu"].items()}
        return lambda levels: {**levels, **shown}  # keeps the levels of channels not on screen

    display_controls = mo.ui.dictionary({
        "hilo_lut": mo.ui.dropdown(options=list(HILO_OPTIONS), value=HILO_OFF, label=HELP["hilo_lut"].label),
    })
    # U6: the hints switch sits in the page header, apart from the image display: switching it
    # redraws the page with or without help cards, never the image.
    didactic_hints = mo.ui.switch(value=True, label=HELP["didactic_hints"].label)
    # The camera image doubles as the XY stage control (drag to move).
    stage_view = mo.ui.anywidget(StageView(stage_limit_um=microscope.stage_limit_um(list(SPECIMEN_FACTORIES)[0]),
                                           channel=frame_channel_name))
    # The same widget in a plain container, for cells that only place or clamp it (B20): marimo
    # re-runs every cell that names a control when the control changes, so a cell that named
    # `stage_view` re-ran on every drag. The menus cell did, rebuilt the microscope menu, and that
    # rebuilt the imaging controls with their default lens (63x jumped back to 40x Dry).
    stage_box = {"view": stage_view}
    # Coarse and fine knobs on one focus drive (a pair of sliders cannot share one value).
    focus_drive = mo.ui.anywidget(FocusDrive(
        position_um=presets.START_FOCUS_UM, travel_um=list(presets.FOCUS_TRAVEL_UM),
        coarse_um=list(presets.COARSE_FOCUS_SENSITIVITY_UM), fine_um=list(presets.FINE_FOCUS_SENSITIVITY_UM),
    ))
    stage_box["focus"] = focus_drive  # the menus cell resets it for a new specimen (U16 step 2)
    def current_focus_um():
        """Focus position now (read when a button is pressed, without re-running its cell)."""
        return float(focus_drive.widget.position_um)

    # Not a student control: an invisible timer that lets the app precompute
    # focus positions while the student is idle (browsers have no threads here).
    idle_timer = mo.ui.refresh(options=["0.5s"], default_interval="0.5s")
    # A faster one for samples that move by themselves (single mRNAs): each tick asks for a new live
    # frame. It is on the page (and ticks) only while such a sample is shown with the shutter open.
    live_timer = mo.ui.refresh(options=[0.25], default_interval=0.25)
    return (
        current_focus_um, didactic_hints, display_controls, focus_drive, idle_timer, levels_from_image, live_timer,
        manual_range_label, stage_box, stage_view,
    )


@app.cell
def _(
    HELP, SPECIMEN_FACTORIES, microscope, mo, presets, set_bleaching_default, set_display_range, set_immersion,
    set_manual_levels, stage_box, set_shutter_event,
):
    # Specimen and microscope menus in their own cell. Choosing a microscope rebuilds
    # the imaging controls (next cells) with that microscope's defaults, while these
    # menus, the objective, the stage and the focus stay, so the student compares the
    # same spot with the same lens (B9, S1). A new specimen starts with the focus just above the
    # coverslip (U16 step 2), not at the depth the last slide was left at.
    def _on_specimen(name):
        set_bleaching_default(False)  # photobleaching starts off for every specimen ...
        set_display_range("Auto contrast")  # ... so the display starts in Auto (no stale manual levels)
        set_immersion("None (air)")  # a new slide: the immersion drop stayed on the old one
        # ... and the focus starts at its surface. Through the box: a cell naming focus_drive would re-run
        # on every focus step and rebuild these menus (the specimen jumped back to fixed cells).
        focus = stage_box["focus"].widget
        focus.position_um = presets.START_FOCUS_UM
        focus.home = focus.home + 1
        # Each specimen has its own stage travel (a 1 mm worm needs more than a cell culture).
        limit_um, stage = microscope.stage_limit_um(name), stage_box["view"].widget
        stage.stage_limit_um = limit_um
        stage.stage_um = [max(-limit_um, min(limit_um, float(v))) for v in stage.stage_um]

    def _on_microscope(_):
        set_immersion("None (air)")  # another stand: the immersion drop starts again from none
        set_manual_levels({})  # another light source: manual levels start again from its first image
        set_shutter_event(lambda e: ("open", e[1] + 1))  # another stand: the live view starts again (#155)

    specimen_menu = mo.ui.dropdown(
        options=list(SPECIMEN_FACTORIES), value=list(SPECIMEN_FACTORIES)[0],
        label=HELP["specimen"].label, full_width=True,  # long names stay inside the 360 px panel
        on_change=lambda name: _on_specimen(name),
    )
    microscope_menu = mo.ui.dropdown(
        options=list(presets.MICROSCOPES), value=presets.TEACHING_MICROSCOPE, label=HELP["microscope"].label,
        on_change=_on_microscope,
    )
    return microscope_menu, specimen_menu


@app.cell
def _(HELP, mo, presets):
    # The objective turret: every microscope carries the same lenses (S1), so it sits in a cell of
    # its own that never re-runs, and the lens stays when the microscope changes. Its cached optics
    # are shared by all microscopes, so switching microscope needs no new optics.
    objective_menu = mo.ui.dropdown(
        options=list(presets.OBJECTIVES), value=presets.MICROSCOPES[presets.TEACHING_MICROSCOPE].default_objective,
        label=HELP["objective"].label,
    )
    return (objective_menu,)


@app.cell
def _(HELP, default_channels, default_light, microscope_menu, mo, presets, specimen_menu):
    # The multi-channel cards in a cell of their own (G1): it reads the specimen and microscope menus,
    # so a new specimen switches on the channels its labels need (the cytoskeleton's microtubules sit
    # in Cy5), and a new microscope starts from its defaults (B9), while every other control stays.
    _on = default_channels(specimen_menu.value)
    _laser_mw, _led_percent = default_light(specimen_menu.value, presets.MICROSCOPES[microscope_menu.value])  # P10
    _laser_steps = list(presets.MICROSCOPES[microscope_menu.value].laser_power_steps_mw)
    channel_controls = mo.ui.dictionary({
        # One row per channel: on/off, laser power and exposure (presets.CHANNELS).
        "channels": mo.ui.dictionary({
            channel.name: mo.ui.dictionary({
                "on": mo.ui.checkbox(
                    value=channel.name in _on,
                    label=HELP["channel_on"].label.format(channel=channel.name, laser_nm=channel.laser_nm),
                ),
                "laser_power_mw": mo.ui.slider(
                    steps=_laser_steps, value=_laser_mw, show_value=True, full_width=True,
                    label=HELP["channel_laser_power_mw"].label,
                ),
                "exposure_ms": mo.ui.slider(
                    steps=list(presets.EXPOSURE_STEPS_MS), value=100, show_value=True, full_width=True,
                    label=HELP["channel_exposure_ms"].label,
                ),
            })
            for channel in presets.CHANNELS.values()
        }),
        # The same rows for the LED microscope: each channel's LED behind its one multiband cube.
        "led_channels": mo.ui.dictionary({
            channel.name: mo.ui.dictionary({
                "on": mo.ui.checkbox(
                    value=channel.name in _on,
                    label=HELP["led_channel_on"].label.format(channel=channel.name, led_nm=channel.led_nm),
                ),
                "led_intensity_percent": mo.ui.slider(
                    steps=list(presets.LED_INTENSITY_STEPS_PERCENT), value=_led_percent,
                    show_value=True, full_width=True, label=HELP["channel_led_intensity_percent"].label,
                ),
                "exposure_ms": mo.ui.slider(
                    steps=list(presets.EXPOSURE_STEPS_MS), value=100, show_value=True, full_width=True,
                    label=HELP["channel_exposure_ms"].label,
                ),
            })
            for channel in presets.CHANNELS.values()
        }),
    })
    return (channel_controls,)


@app.cell
def _(HELP, default_light, microscope_menu, mo, presets, specimen_menu):
    # Single-channel light (P10): one power slider per laser line, one intensity slider per LED. A cell of
    # their own that reads the specimen and microscope menus: a fixed sample starts clearly visible, a living
    # one with the gentle default, and a specimen change resets only these (every other control stays).
    _model = presets.MICROSCOPES[microscope_menu.value]
    _laser_mw, _led_percent = default_light(specimen_menu.value, _model)
    light_controls = mo.ui.dictionary({
        "laser_power_mw": mo.ui.dictionary({
            f"{nm:.0f} nm": mo.ui.slider(
                steps=list(_model.laser_power_steps_mw), value=_laser_mw, show_value=True, full_width=True,
                label=f"{HELP['laser_power_mw'].label}, {nm:.0f} nm",
            )
            for nm in presets.LASER_LINES_NM
        }),
        "led_intensity_percent": mo.ui.dictionary({
            f"{nm:.0f} nm": mo.ui.slider(
                steps=list(presets.LED_INTENSITY_STEPS_PERCENT), value=_led_percent,
                show_value=True, full_width=True, label=f"{HELP['led_intensity_percent'].label}, {nm:.0f} nm",
            )
            for nm in presets.COLIBRI_7.lines_nm
        }),
    })
    return (light_controls,)


@app.cell
def _(EXCITATION_MODES, HELP, ILLUMINATIONS, SCAN_MODES, microscope_menu, mo, point_detector, presets, scan,
      set_manual_levels):
    # Imaging controls; every key must have an entry in HELP. mo.ui.dictionary (not a
    # plain dict) is required: marimo only re-runs dependent cells for controls it can
    # track. `controls` changes what the camera records. This cell reads the microscope
    # menu, so choosing a microscope rebuilds every control here with its defaults (B9).
    _model = presets.MICROSCOPES[microscope_menu.value]
    controls = mo.ui.dictionary({
        "illumination": mo.ui.radio(
            options=list(ILLUMINATIONS), value=ILLUMINATIONS[0], inline=True, label=HELP["illumination"].label,
            # Lamp and fluorescence images differ ~100x in brightness: start again from auto levels.
            on_change=lambda _: set_manual_levels({}),
        ),
        "lamp_percent": mo.ui.slider(
            start=1, stop=100, step=1, value=_model.lamp_default_percent, show_value=True, full_width=True,
            label=HELP["lamp_percent"].label,
        ),
        "condenser": mo.ui.dropdown(
            options=list(presets.CONDENSER_POSITIONS), value=presets.CONDENSER_POSITIONS[0],
            label=HELP["condenser"].label,
            # Phase annuli pass ~1 % of the open condenser's light: start again from auto levels.
            on_change=lambda _: set_manual_levels({}),
        ),
        "condenser_na": mo.ui.slider(
            start=0.05, stop=presets.CONDENSER_MAX_NA, step=0.05, value=presets.CONDENSER_DEFAULT_NA,
            show_value=True, full_width=True, label=HELP["condenser_na"].label,
        ),
        "dic_bias_nm": mo.ui.slider(
            start=-presets.DIC_BIAS_LIMIT_NM, stop=presets.DIC_BIAS_LIMIT_NM, step=presets.DIC_BIAS_STEP_NM,
            value=presets.DIC_DEFAULT_BIAS_NM, show_value=True, full_width=True, label=HELP["dic_bias_nm"].label,
        ),
        "acquisition_mode": mo.ui.radio(
            options=["Single channel", "Multi-channel"], value="Single channel", inline=True,
            label=HELP["acquisition_mode"].label,
        ),
        "excitation_mode": mo.ui.dropdown(
            options=list(SCAN_MODES if _model.scan_head else EXCITATION_MODES),
            value=(SCAN_MODES if _model.scan_head else EXCITATION_MODES)[0], label=HELP["excitation_mode"].label,
        ),
        # Multi-channel: a transmitted-light frame (lamp, turret, aperture and bias are the controls
        # of transmitted-light mode, shown in its card).
        "transmitted_channel": mo.ui.dictionary({
            "on": mo.ui.checkbox(value=False, label=HELP["transmitted_channel_on"].label),
            "exposure_ms": mo.ui.slider(
                steps=list(presets.EXPOSURE_STEPS_MS), value=100, show_value=True, full_width=True,
                label=HELP["transmitted_channel_exposure_ms"].label,
            ),
        }),
        "filter_cube": mo.ui.dropdown(
            options=list(presets.FILTER_CUBES), value="GFP (488 / 525-50)", label=HELP["filter_cube"].label,
        ),
        "laser_lines": mo.ui.multiselect(
            options={f"{nm:.0f} nm": nm for nm in presets.LASER_LINES_NM}, value=["488 nm"],
            label=HELP["laser_lines"].label,
        ),
        # Single-channel laser powers and LED intensities: light_controls (P10, they follow the specimen).
        # LED microscope, single channel: the LEDs and one intensity slider per LED.
        "leds": mo.ui.multiselect(
            options={f"{nm:.0f} nm": nm for nm in presets.COLIBRI_7.lines_nm}, value=["470 nm"],
            label=HELP["leds"].label,
        ),
        "exposure_ms": mo.ui.slider(
            steps=list(presets.EXPOSURE_STEPS_MS), value=100, show_value=True, full_width=True,
            label=HELP["exposure_ms"].label,
        ),
        "binning": mo.ui.dropdown(
            options={f"{b} x {b}": b for b in presets.BINNING_OPTIONS}, value="1 x 1",
            label=HELP["binning"].label,
        ),
        "camera_gain_mode": mo.ui.dropdown(
            options=list(presets.CAMERA_GAIN_MODES), value=presets.DEFAULT_CAMERA_GAIN_MODE,
            label=HELP["camera_gain_mode"].label,
        ),
        # Point-scanning confocal (C1a): detection window, pinhole, scan and detector (Detector tab).
        "scan_window": mo.ui.dropdown(
            options=[path.name for path in presets.SCAN_WINDOW_PATHS.values()],
            value=presets.SCAN_WINDOW_PATHS["GFP"].name, label=HELP["scan_window"].label,
        ),
        "pinhole_au": mo.ui.dropdown(
            options={("open" if au is None else f"{au:g} AU"): au for au in presets.PINHOLE_STEPS_AU},
            value="1 AU", label=HELP["pinhole_au"].label,
        ),
        "pixel_dwell_us": mo.ui.slider(
            steps=list(scan.PIXEL_DWELL_STEPS_US), value=scan.DEFAULT_PIXEL_DWELL_US, show_value=True,
            full_width=True, label=HELP["pixel_dwell_us"].label,
        ),
        "scan_averaging": mo.ui.dropdown(
            options={f"{n}x": n for n in scan.SCAN_AVERAGING_STEPS}, value="1x", label=HELP["scan_averaging"].label,
        ),
        "detector": mo.ui.dropdown(
            options=[d.name for d in presets.LSM_SCAN_HEAD.detectors], value=presets.GAASP_DETECTOR.name,
            label=HELP["detector"].label,
        ),
        "detector_gain_v": mo.ui.slider(
            start=point_detector.GAIN_RANGE_V[0], stop=point_detector.GAIN_RANGE_V[1], step=25,
            value=point_detector.DEFAULT_GAIN_V, show_value=True, full_width=True, label=HELP["detector_gain_v"].label,
        ),
        "detector_offset_percent": mo.ui.slider(
            start=0.0, stop=5.0, step=0.25, value=point_detector.DEFAULT_OFFSET_PERCENT, show_value=True,
            full_width=True, label=HELP["detector_offset_percent"].label,
        ),
        "detector_bits": mo.ui.radio(
            options={f"{b} bit": b for b in point_detector.BIT_DEPTHS}, value=f"{point_detector.DEFAULT_BIT_DEPTH} bit",
            inline=True, label=HELP["detector_bits"].label,
        ),
        # C1b, behind Show all: scan zoom, scan direction, photon counting.
        "scan_zoom": mo.ui.dropdown(
            options={f"{z:g}x": z for z in scan.ZOOM_STEPS}, value="1x", label=HELP["scan_zoom"].label,
        ),
        "scan_direction": mo.ui.radio(
            options={"One way": False, "Both ways": True}, value="One way", inline=True,
            label=HELP["scan_direction"].label,
        ),
        "photon_counting": mo.ui.radio(
            options={"Analog": False, "Photon counting": True}, value="Analog", inline=True,
            label=HELP["photon_counting"].label,
        ),
    })
    return (controls,)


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
        for name in ["Camera", *presets.CHANNELS, presets.TRANSMITTED_CHANNEL]
    })
    return (manual_display_range,)


@app.cell
def _(HELP, get_bleaching_default, levels_from_image, manual_range_label, mo, set_display_range, set_manual_levels):
    # Its own cell, rebuilt only when a specimen change turns it off. Off by default:
    # a practice mode to learn exposure and power without losing the sample.
    # Switching it on sets the display to Manual, levels taken once from the
    # image, so the fading stays visible (Auto contrast would re-brighten it);
    # switching it off returns to Auto contrast.
    def _on_photobleaching(on):
        if on:
            set_manual_levels(levels_from_image())
        set_display_range(manual_range_label if on else "Auto contrast")

    photobleaching = mo.ui.switch(
        value=get_bleaching_default(), label=HELP["photobleaching"].label, on_change=_on_photobleaching,
    )
    return (photobleaching,)


@app.cell
def _(HELP, get_immersion, mo, set_immersion):
    # Immersion medium in its own cell, rebuilt (cleared to "None (air)") by a specimen change:
    # a dropdown cannot be changed from code. The choice is remembered in the state, so a
    # rebuild for any other reason keeps it.
    _options = {"None (air)": "Air", "Water": "Water", "Immersion oil": "Immersion oil"}
    _labels = {value: label for label, value in _options.items()}
    immersion = mo.ui.dropdown(
        options=_options, value=get_immersion(), label=HELP["immersion"].label,
        on_change=lambda value: set_immersion(_labels[value]),
    )
    return (immersion,)


@app.cell
def _(HELP, get_display_range, levels_from_image, manual_range_label, mo, set_display_range, set_manual_levels):
    # Live display range in its own cell: a dropdown cannot be changed from code,
    # only rebuilt with a new value (when the photobleaching switch or a specimen
    # change sets it), and rebuilding it here leaves the other display controls alone.
    def _on_display_range(choice):
        if choice == manual_range_label:  # start Manual from what the student was looking at
            set_manual_levels(levels_from_image())
        set_display_range(choice)  # remembered; does not rebuild this cell (no self-loop)

    display_range = mo.ui.dropdown(
        options=["Auto contrast", manual_range_label], value=get_display_range(),
        label=HELP["display_range"].label, on_change=_on_display_range,
    )
    return (display_range,)


@app.cell
def _(HELP, mo):
    # Show all: beginner / expert view of the control panel (like "Show All" in ZEN). Its own
    # control, so switching it rebuilds only the control panel, never the image.
    show_all = mo.ui.switch(value=False, label=HELP["show_all"].label)
    return (show_all,)


@app.cell
def _(HELP, get_shutter_event, mo):
    # Its own cell: rebuilt closed after each Z-stack or time-lapse (live view stops, so the sample gets
    # no light while the student looks at the result), and open after a microscope change (#155).
    shutter = mo.ui.radio(
        options=["Open (live)", "Closed"], value="Closed" if get_shutter_event()[0] == "closed" else "Open (live)",
        inline=True,
        label=HELP["shutter"].label,
    )
    return (shutter,)


@app.cell
def _(HELP, current_focus_um, mo, presets, set_z_bottom, set_z_top):
    # Z-stack controls. The buttons store the focus position at the moment they are pressed.
    zstack_set_bottom = mo.ui.button(
        label=HELP["zstack_set_bottom"].label, on_click=lambda _: set_z_bottom(current_focus_um()),
    )
    zstack_set_top = mo.ui.button(label=HELP["zstack_set_top"].label, on_click=lambda _: set_z_top(current_focus_um()))
    zstack_step_um = mo.ui.slider(
        steps=list(presets.Z_STEP_OPTIONS_UM), value=0.5, show_value=True, full_width=True,
        label=HELP["zstack_step_um"].label,
    )
    # Whether Acquire records the stack (on) or one frame (off), like ZEN's Z-Stack checkbox.
    zstack_mode = mo.ui.switch(value=False, label=HELP["zstack_mode"].label)
    return zstack_mode, zstack_set_bottom, zstack_set_top, zstack_step_um


@app.cell
def _(HELP, interval_text, mo, presets):
    # Time-lapse controls (T1): whether Acquire records a time-lapse, the interval and the frame count.
    timelapse_interval_s = mo.ui.dropdown(
        options={interval_text(s): s for s in presets.TIMELAPSE_INTERVAL_STEPS_S}, value=interval_text(1.0),
        label=HELP["timelapse_interval_s"].label,
    )
    timelapse_frames = mo.ui.slider(
        steps=list(presets.TIMELAPSE_FRAME_STEPS), value=20, show_value=True, full_width=True,
        label=HELP["timelapse_frames"].label,
    )
    timelapse_mode = mo.ui.switch(value=False, label=HELP["timelapse_mode"].label)
    return timelapse_frames, timelapse_interval_s, timelapse_mode


@app.cell
def _(HELP, mo):
    # The one Acquire button, made once and never rebuilt (a rebuilt widget loses clicks that come
    # while Python is busy, see the control tab bar). A click counter, not a run button: the
    # acquiring cell sets state, which re-runs cells while a run button would still read True.
    acquire_button = mo.ui.button(
        label=HELP["acquire"].label, value=0, on_click=lambda clicks: clicks + 1, kind="success", full_width=True,
    )
    return (acquire_button,)


@app.cell
def _(HELP, anywidget, mo, traitlets):
    class CancelButton(anywidget.AnyWidget):
        """A button shown only while `shown` (Cancel under Acquire while a Z-stack is recorded); it counts
        its clicks. Made once and never rebuilt, like Acquire; hidden, it takes no space."""

        _esm = r"""
        function render({ model, el }) {
          const button = document.createElement("button");
          button.textContent = model.get("label");
          button.style.cssText = "width:100%;margin-top:6px;padding:5px 10px;border-radius:6px;cursor:pointer;"
            + "border:1px solid #dc2626;background:#fef2f2;color:#b91c1c;font-weight:600;font-size:13px";
          button.addEventListener("click", () => { model.set("clicks", model.get("clicks") + 1); model.save_changes(); });
          const show = () => { el.style.display = model.get("shown") ? "block" : "none"; };
          show();
          model.on("change:shown", show);
          el.appendChild(button);
        }
        export default { render };
        """
        label = traitlets.Unicode("Cancel").tag(sync=True)
        shown = traitlets.Bool(False).tag(sync=True)
        clicks = traitlets.Int(0).tag(sync=True)

    acquire_cancel = mo.ui.anywidget(CancelButton(label=HELP["acquire_cancel"].label))
    return (acquire_cancel,)


@app.cell
def _(HELP, TRACKS_VIEW, get_results, mo):
    # Results tab: which acquisition (frames and stacks, newest first), and how to view a stack.
    _titles = [record["title"] for record in reversed(get_results())] or ["(none yet)"]
    results_item = mo.ui.dropdown(options=_titles, value=_titles[0], label=HELP["results_item"].label, full_width=True)
    results_view = mo.ui.radio(
        options=["Single plane", "Max intensity projection", "XZ side view"], value="Single plane", inline=True,
        label=HELP["results_view"].label,
    )
    results_series_view = mo.ui.radio(  # the same for a time-lapse (T1)
        options=["Single frame", TRACKS_VIEW, "Kymograph"], value="Single frame", inline=True,
        label=HELP["results_series_view"].label,
    )
    # The tracks over the single frame (T1d): stepping through the frames shows each spot on its track.
    results_show_tracks = mo.ui.switch(value=False, label=HELP["results_show_tracks"].label)
    return results_item, results_series_view, results_show_tracks, results_view


@app.cell
def _(HELP, HILO_OFF, HILO_OPTIONS, mo):
    # Results display: its own contrast, separate from live (a projection is
    # brighter than any plane). Manual by default, like live.
    results_display = mo.ui.dictionary({
        "display_range": mo.ui.dropdown(
            options=["Auto contrast", "Manual"], value="Manual", label=HELP["display_range"].label,
        ),
        "hilo_lut": mo.ui.dropdown(options=list(HILO_OPTIONS), value=HILO_OFF, label=HELP["hilo_lut"].label),
    })
    return (results_display,)


@app.cell
def _(
    HELP, auto_contrast_limits, brightest_row_px, get_results, manual_range_steps_adu, max_intensity_projection,
    microscope, mo, results_item, results_view, snap_range_to_steps, results_series_view, TRACKS_VIEW,
):
    # The chosen acquisition, its plane slider (stacks: starting in the middle, the
    # ends are usually blur) and manual levels. The levels start from the auto
    # contrast of the view (projection, or the middle plane) and stay fixed while
    # the student browses the planes, so bleaching between planes stays visible.
    # A frame is a one-plane stack: no plane slider, projection or side view. A time-lapse (T1) has a
    # frame slider starting at the first frame, a projection over time and a kymograph.
    selected_result = next((r for r in get_results() if r["title"] == results_item.value), None)
    _series = selected_result is not None and selected_result["kind"] == "timelapse"
    _n = (1 if selected_result is None else len(selected_result["stack"].times_s) if _series
          else len(selected_result["stack"].planes_um))
    _first_shown = 1 if _series else (_n + 1) // 2
    results_plane = mo.ui.slider(
        steps=list(range(1, _n + 1)), value=_first_shown, show_value=True, full_width=True,
        label=HELP["timelapse_frame"].label if _series else HELP["zstack_plane"].label,
    )
    _steps = manual_range_steps_adu(microscope.camera.max_adu)
    _reference, _rows, _start_row = {}, 1, 0
    if selected_result is not None:
        _is_stack = selected_result["kind"] != "frame"
        if _is_stack and "mip" not in selected_result:  # computed once per stack or time-lapse
            selected_result["mip"] = {n: max_intensity_projection(f) for n, f in selected_result["stack"].frames_adu.items()}
            selected_result["xz_row"] = brightest_row_px(sum(f.astype(float) for f in selected_result["mip"].values())[None])
        _rows = next(iter(selected_result["stack"].frames_adu.values())).shape[1]
        _start_row = selected_result.get("xz_row", 0)
        _mip = (results_series_view.value == TRACKS_VIEW if _series else
                _is_stack and results_view.value == "Max intensity projection")
        _reference = {n: selected_result["mip"][n] if _mip else f[_first_shown - 1]
                      for n, f in selected_result["stack"].frames_adu.items()}
    # The side view's or kymograph's row (1 = top row of the picture), starting where the signal is.
    results_xz_row = mo.ui.slider(
        steps=list(range(1, _rows + 1)), value=_start_row + 1, show_value=True, full_width=True,
        label=HELP["results_kymograph_row"].label if _series else HELP["results_xz_row"].label,
    )
    results_levels = mo.ui.dictionary({
        name: mo.ui.range_slider(
            steps=_steps, value=list(snap_range_to_steps(*auto_contrast_limits(adu), _steps)),
            label=f"{HELP['manual_display_range'].label}{'' if name == 'Camera' else ', ' + name}",
            show_value=True, full_width=True,
        )
        for name, adu in _reference.items()
    })
    return results_levels, results_plane, results_xz_row, selected_result


@app.cell
def _(
    HELP, StackContext, datetime, download_link, microscope, mo, png_with_scale_bar, selected_result,
    shown_frames, snapshot_filename, snapshot_zip, with_display, zstack_metadata, zstack_zip,
    timelapse_metadata, timelapse_zip,
):
    # Download of the chosen acquisition: built only on click, with the Results picture shown at that
    # moment. The only place to download: what to keep is decided here, on acquired data.
    _frame = selected_result is not None and selected_result["kind"] == "frame"
    _series = selected_result is not None and selected_result["kind"] == "timelapse"

    def _now():
        return datetime.datetime.now().isoformat(timespec="seconds")

    def _frame_zip():
        record, picture = selected_result, shown_frames["results_picture"]
        metadata = with_display(record["metadata"], picture["limits"], picture["hilo_lut"], picture["view"])
        png = png_with_scale_bar(picture["rgb"], picture["bar_um"], picture["fov_um"], picture["label"])
        frames = {name: planes[0] for name, planes in record["stack"].frames_adu.items()}
        return download_link(snapshot_zip(png, frames, metadata), "application/zip")

    def _zip():
        if _frame:
            return _frame_zip()
        record, picture = selected_result, shown_frames["results_picture"]
        context = StackContext(
            created=_now(), multi_channel=record["multi_channel"], excitation_mode=record["excitation_mode"],
            photobleaching_on=record["bleaching_on"], fluorescence_remaining_after=record["remaining_after"],
            view=picture["view"], hilo_lut=picture["hilo_lut"],
        )
        make_metadata, make_zip = (timelapse_metadata, timelapse_zip) if _series else (zstack_metadata, zstack_zip)
        metadata = make_metadata(microscope, record["acquisitions"], record["stack"], record["cost"], context)
        png = png_with_scale_bar(picture["rgb"], picture["bar_um"], picture["fov_um"], picture["label"])
        return download_link(make_zip(png, record["stack"], metadata), "application/zip")

    def _name():
        specimen = next(iter(selected_result["acquisitions"].values())).specimen_name
        return snapshot_filename(specimen, _now(), "snapshot" if _frame else "timelapse" if _series else "zstack")

    download_help = "snapshot_download" if _frame else "timelapse_download" if _series else "zstack_download"
    results_download = mo.download(
        data=_zip, filename=_name, mimetype="application/zip",
        label=(HELP["snapshot_download"].label if _frame else HELP["timelapse_download"].label if _series
               else HELP["zstack_download"].label),
        disabled=selected_result is None,
    )
    return download_help, results_download


@app.cell
def _(HELP, get_results, mo, results_item):
    # Which channels the merged Results picture shows (multi-channel acquisitions only).
    _record = next((r for r in get_results() if r["title"] == results_item.value), None)
    _names = list(_record["stack"].frames_adu) if _record is not None and _record["multi_channel"] else []
    results_channels = mo.ui.dictionary({
        name: mo.ui.checkbox(value=True, label=HELP["results_channel_on"].label.format(channel=name))
        for name in _names
    })
    return (results_channels,)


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
def _(
    AcquisitionSettings, ChannelSetting, LED_SEQUENTIAL, ScanSettings, acquisition_time_s, channel_acquisitions,
    channel_controls, controls, light_controls,
    focus_drive, immersion, microscope, microscope_menu, objective_menu, photobleaching, shutter, specimen_menu,
    stage_view,
):
    # One AcquisitionSettings per camera frame: a single one ("Camera") in
    # single-channel mode, one per switched-on channel in multi-channel mode.
    # Specimens without a transmitted-light model (thick tissues, gel block): the transmitted-light
    # controls are greyed out and ignored here, even if they were set for an earlier specimen.
    # The spinning disk has no transmitted-light path in the simulator: greyed out there too.
    _model = presets.MICROSCOPES[microscope_menu.value]
    _lamp_possible = _model.has_transmitted_light and microscope.has_transmitted_light_model(specimen_menu.value)
    transmitted = controls["illumination"].value == "Transmitted light" and _lamp_possible
    # Transmitted light shows one image (multi-channel is fluorescence only, for now).
    multi_channel = controls["acquisition_mode"].value == "Multi-channel" and not transmitted
    # The LED widefield microscope has no lasers and one cube; its channels switch LEDs.
    _led = _model.led_source is not None
    excitation_mode = LED_SEQUENTIAL if _led else controls["excitation_mode"].value
    _lasers_nm = () if _led else tuple(sorted(float(nm) for nm in controls["laser_lines"].value))
    _leds_nm = tuple(sorted(float(nm) for nm in controls["leds"].value)) if _led else ()
    _point_scan = _model.scan_head is not None
    _cube = controls["scan_window"].value if _point_scan else controls["filter_cube"].value
    # Point scan: pinhole, dwell, averaging and detector (ignored by the other microscopes); its frame
    # time replaces the exposure (microscope.AcquisitionSettings), also for every channel.
    _scan = ScanSettings(
        pinhole_au=controls["pinhole_au"].value, pixel_dwell_us=float(controls["pixel_dwell_us"].value),
        averaging=int(controls["scan_averaging"].value), detector_name=controls["detector"].value,
        gain_v=float(controls["detector_gain_v"].value),
        offset_percent=float(controls["detector_offset_percent"].value),
        bits=int(controls["detector_bits"].value), zoom=float(controls["scan_zoom"].value),
        bidirectional=bool(controls["scan_direction"].value), photon_counting=bool(controls["photon_counting"].value),
    )
    settings = AcquisitionSettings(
        specimen_name=specimen_menu.value,
        objective_name=objective_menu.value,
        focus_um=float(focus_drive.widget.position_um),
        laser_power_mw=tuple(float(light_controls["laser_power_mw"].value[f"{nm:.0f} nm"]) for nm in _lasers_nm),
        exposure_ms=float(controls["exposure_ms"].value),
        binning=int(controls["binning"].value),
        camera_gain_mode=controls["camera_gain_mode"].value,
        stage_xy_um=tuple(float(v) for v in stage_view.widget.stage_um),
        immersion_name=immersion.value,
        filter_cube_name=_cube if _cube in _model.filter_cube_names else _model.filter_cube_names[0],
        lasers_on_nm=_lasers_nm,
        leds_on_nm=_leds_nm,
        led_intensity_percent=tuple(float(light_controls["led_intensity_percent"].value[f"{nm:.0f} nm"]) for nm in _leds_nm),
        illumination="Transmitted light" if transmitted else "Fluorescence",
        lamp_percent=float(controls["lamp_percent"].value),
        condenser_na=round(float(controls["condenser_na"].value), 2),
        condenser=controls["condenser"].value,
        dic_bias_nm=float(controls["dic_bias_nm"].value),
        microscope_name=microscope_menu.value,
        scan=_scan,
    )
    channel_settings = [
        ChannelSetting(name, 0.0, float(row["exposure_ms"]), float(row["led_intensity_percent"])) if _led
        else ChannelSetting(name, float(row["laser_power_mw"]),
                            settings.exposure_ms if _point_scan else float(row["exposure_ms"]))
        for name, row in channel_controls["led_channels" if _led else "channels"].value.items() if row["on"]
    ]
    if controls["transmitted_channel"].value["on"] and _lamp_possible:
        channel_settings.append(ChannelSetting(
            presets.TRANSMITTED_CHANNEL, 0.0, float(controls["transmitted_channel"].value["exposure_ms"])))
    if multi_channel:
        acquisitions = channel_acquisitions(settings, channel_settings, excitation_mode)
        settings = next(iter(acquisitions.values()), settings)  # for readouts shared by all frames
        # Live multi-channel: the camera cycles through the channels; which light is on, how long.
        light_schedule = illumination_schedule(acquisitions, channel_settings, excitation_mode, settings.condenser)
    else:
        acquisitions = {"Camera": settings}
        light_schedule = [(settings, 1.0)]  # live single channel: the lasers stay on
    shutter_open = shutter.value == "Open (live)"
    bleaching_on = photobleaching.value
    # What a Z-stack would record now (the live settings), also kept with a recorded stack.
    live_setup = {
        "acquisitions": acquisitions, "schedule": light_schedule, "multi_channel": multi_channel,
        "channel_settings": channel_settings, "excitation_mode": excitation_mode, "focus_um": settings.focus_um,
        "cycle_s": (acquisition_time_s(channel_settings, excitation_mode, settings.condenser) if multi_channel
                    else settings.exposure_ms / 1000),
    }
    return (
        acquisitions, bleaching_on, channel_settings, excitation_mode, light_schedule, live_setup, multi_channel,
        settings, shutter_open,
    )


@app.cell
def _(
    acquisitions, bleaching_on, excitation_mode, microscope_menu, multi_channel, report_problem,
    report_settings_lines, shutter_open,
):
    # F1: the settings part of a problem report, kept current (the page adds build, browser, error).
    _extras = {
        "acquisition": f"multi-channel, {excitation_mode}" if multi_channel else "single channel",
        "shutter": "open (live)" if shutter_open else "closed",
        "photobleaching": "on" if bleaching_on else "off",
    }
    report_problem.widget.settings_text = "\n".join(
        report_settings_lines(microscope_menu.value, acquisitions, _extras))
    return


@app.cell
def _(
    WAIT_MESSAGES, acquisitions, get_bleach_version, get_optics_version, live_clock, microscope, mo, settings,
    shutter_open, stage_view, acquire_job,
):
    get_optics_version()  # re-run when the exact optics of a preview are done
    get_bleach_version()  # re-run when live light has visibly bleached the sample, or its mRNAs moved
    microscope.set_view(list(acquisitions.values()))  # keep all channels' optics cached together
    # Frames whose exact optics are not computed yet are shown as a quick
    # preview; a background cell computes the optics in short slices.
    preview_reasons = {
        name: microscope.pending_preparation(s) or "objective"
        for name, s in acquisitions.items() if microscope.needs_preview(s)
    }

    # While the stage is dragged, quick preview frames keep the image moving
    # (~3x faster); the exact frame follows when the mouse is released.
    stage_dragging = bool(stage_view.widget.dragging)

    def _record():
        # While a time-lapse is recorded, the live image shows its newest frame (not a new exposure).
        _recorder = acquire_job["recorder"]
        _latest = _recorder.latest_frames() if hasattr(_recorder, "latest_frames") else {}
        if _latest and set(_latest) == set(acquisitions):
            return dict(_latest)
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
    live_clock["live_frame"] = live_clock.pop("live_request", False)  # asked by the live timer, or by the student
    return frames_adu, preview_reasons, stage_dragging


@app.cell
def _(
    auto_contrast_limits, contact_focus_position_um, display_controls, display_range, field_of_view_um,
    focus_drive, frames_adu, get_manual_levels, live_look, manual_display_range, manual_range_label, microscope, mo,
    multi_channel, live_thumbnails, pixel_size_at_sample_nm, post_frame, presets, raw_bytes, scale_bar_label,
    scale_bar_length_um, set_manual_levels, settings, shown_frames, stage_view, thumbnail_adu, PREVIEW_BADGE,
    preview_reasons,
):
    camera = microscope.camera_for(settings)  # each microscope has its own camera
    _hilo = display_controls["hilo_lut"].value

    # Manual (set by the photobleaching switch, or chosen by hand) starts each frame
    # ("Camera" or a channel) from its own auto-contrast levels the first time it is
    # shown; after that the levels stay put, so brighter or dimmer data (power,
    # exposure, bleaching) stay visible.
    _first_levels = {name: auto_contrast_limits(adu) for name, adu in frames_adu.items()
                     if name not in get_manual_levels()}
    if _first_levels:
        set_manual_levels(lambda levels: {**_first_levels, **levels})

    def _limits(name, adu):
        if display_range.value == manual_range_label and name not in _first_levels:
            return tuple(float(v) for v in manual_display_range.value[name])
        return auto_contrast_limits(adu)

    # Display limits of every frame (each channel is stretched on its own).
    display_limits = {name: _limits(name, adu) for name, adu in frames_adu.items()}
    shown_frames["adu"] = frames_adu
    # A thumbnail click (live_thumbnails) re-runs only this cell: the display, never a new frame.
    _look, _tiles = live_look(
        frames_adu, display_limits, multi_channel, _hilo, camera, live_thumbnails.widget.solo)
    _magnification = presets.OBJECTIVES[settings.objective_name].magnification
    _sample_pixel_um = pixel_size_at_sample_nm(camera.pixel_size_um, _magnification) / 1000.0
    _um_per_display_px = _sample_pixel_um * presets.IMAGE_SIZE_PX / stage_view.widget.display_px
    stage_view.widget.um_per_display_px = _um_per_display_px
    # Scale bar from the field of view (binning changes pixel size, not the field).
    _bar_um = scale_bar_length_um(field_of_view_um(presets.IMAGE_SIZE_PX, camera.pixel_size_um, _magnification))
    stage_view.widget.scale_bar_um = _bar_um
    stage_view.widget.scale_bar_label = scale_bar_label(_bar_um)
    # The frame carries the stage position it was recorded at (see StageView). The page paints the
    # raw channels (#153 step 4): new data go only with a new frame (in the browser on the frame
    # channel, post_frame); a contrast, Hi/Lo or thumbnail choice sends just `look`. hold_sync sends
    # `frame` and `look` in one message, so they never mismatch.
    _view = stage_view.widget
    _small = [thumbnail_adu(adu) for adu in frames_adu.values()] if multi_channel else []
    with _view.hold_sync():
        if getattr(_view, "sent_adu", None) is not frames_adu:
            _view.sent_adu = frames_adu
            _id = _view.frame["id"] + 1
            _aside = post_frame(_id, list(frames_adu.values()), _small)
            _shape = next(iter(frames_adu.values())).shape if frames_adu else (presets.IMAGE_SIZE_PX,) * 2
            _view.frame = {
                "id": _id, "names": list(frames_adu), "shape": list(_shape),
                "data": [] if _aside else [raw_bytes(adu) for adu in frames_adu.values()],
                "stage_um": list(settings.stage_xy_um), "um_per_px": _um_per_display_px,
            }
        _view.look = _look
    # After the image, so the thumbnails never show a newer frame than it.
    _sent_aside = not _view.frame["data"] and bool(frames_adu)
    live_thumbnails.widget.tiles = [tile if tile.get("merge") else {
        **tile, "shape": list(_small[tile["index"]].shape), "frame": _view.frame["id"],
        **({} if _sent_aside else {"data": raw_bytes(_small[tile["index"]])})} for tile in _tiles]
    stage_view.widget.badge = list(PREVIEW_BADGE) if preview_reasons else ["", ""]  # with its frame (U15)
    # The focus knobs stop where this objective touches the coverslip; `ack` tells
    # them the frame is done, so they may send the next focus position.
    focus_drive.widget.limit_um = contact_focus_position_um(presets.OBJECTIVES[settings.objective_name])
    focus_drive.widget.ack = focus_drive.widget.ack + 1
    return (display_limits,)


@app.cell
def _(display_limits, frames_adu, histogram_html, microscope, mo, multi_channel, settings):
    # Overlaid pixel-intensity histograms of all channels, with the key exposure numbers.
    histogram_view = mo.Html(histogram_html(frames_adu, display_limits, multi_channel, microscope.camera_for(settings)))
    return (histogram_view,)


@app.cell
def _(
    ChannelHistogram, Image, adu_counts, axis_upper_adu, base64, false_color_overlay, hilo_colors, histogram_svg, io,
    is_saturated, microscope, np, presets, to_display_rgb,
):
    # Picture helpers shared by the Live and Results tabs.
    def png_src(rgb, size_px=None):
        """PNG data URL; grey pictures (no colored Hi/Lo pixels) as 1-channel PNGs: 3x less to encode."""
        gray = np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 0], rgb[..., 2])
        image = Image.fromarray(rgb[..., 0] if gray else rgb)
        if size_px:
            image = image.resize((size_px, size_px), Image.Resampling.BOX)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", compress_level=1)
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    def compose_image(frames_adu, limits, multi_channel, hilo, camera, solo="", merged=None):
        """(RGB picture, channel thumbnails [{name, src, color}]): one grey frame, or a false-color
        overlay with a grey thumbnail per channel (`camera`: the one that recorded the frames, for its
        saturation level). `merged`: the channels in the overlay (default: all). `solo`: a channel to
        show alone, in grey (B4); unknown names are ignored. While one is shown alone, a color tile of
        the merge comes first (name ""), so the way back to the merge is in plain sight."""
        if not multi_channel:
            return to_display_rgb(frames_adu["Camera"], *limits["Camera"], camera, hilo=hilo), []
        if not frames_adu:  # no channel switched on: a dark field
            return np.zeros((presets.IMAGE_SIZE_PX, presets.IMAGE_SIZE_PX, 3), dtype=np.uint8), []
        names, grays, tiles = list(frames_adu), {}, []
        for name in names:
            grays[name] = to_display_rgb(frames_adu[name], *limits[name], camera, hilo=hilo)
            r, g, b = (int(255 * c) for c in presets.channel_color_rgb(name))
            tiles.append({"name": name, "src": png_src(grays[name], 256), "color": f"rgb({r},{g},{b})"})
        shown = [n for n in names if merged is None or n in merged]
        rgb = (false_color_overlay([frames_adu[n] for n in shown], [limits[n] for n in shown],
                                   [presets.channel_color_rgb(n) for n in shown]) if shown
               else np.zeros_like(grays[names[0]]))
        if solo in grays:
            return grays[solo], [{"name": "", "src": png_src(rgb, 256), "color": "#111827"}] + tiles
        return rgb, tiles

    def raw_bytes(adu):
        """A frame's little-endian 16-bit grey levels, as the page reads them (PAINT_JS)."""
        return np.ascontiguousarray(adu, dtype="<u2").tobytes()

    def _layer(name, limits, color=None):
        black, white = limits[name]
        return {"name": name, "black": float(black), "white": float(white), "color": color}

    def live_look(frames_adu, limits, multi_channel, hilo, camera, solo=""):
        """(look, tiles) of the live canvas and its thumbnails (#153 step 4): compose_image's choices
        as data, painted on the page from the raw channels. A layer without a color is grey (Hi/Lo
        applies); the merge has every channel in its color. Tile `index` is the channel's place in
        `frames_adu` (the caller adds its data); while one is shown alone, a "Merged" tile comes first."""
        colors = hilo_colors(hilo)  # [[saturated rgb], [no-signal rgb]] or None
        base = {"hilo": [list(c) for c in colors] if colors else None,
                "sat_adu": int(camera.saturated_from_adu), "lo_adu": int(camera.offset_adu)}
        if not multi_channel:
            return {**base, "layers": [_layer("Camera", limits)]}, []
        tiles = []
        for index, name in enumerate(frames_adu):
            rgb = [float(c) for c in presets.channel_color_rgb(name)]
            r, g, b = (int(255 * c) for c in rgb)
            tiles.append({**_layer(name, limits), **base, "rgb": rgb, "color": f"rgb({r},{g},{b})", "index": index})
        if solo in frames_adu:
            return {**base, "layers": [_layer(solo, limits)]}, [{"name": "", "color": "#111827", "merge": True}] + tiles
        return {**base, "layers": [_layer(t["name"], limits, t["rgb"]) for t in tiles]}, tiles

    def histogram_html(frames_adu, limits, multi_channel, camera):
        """Overlaid histograms of all frames with brightest value and saturated fraction (`camera`: the one
        that recorded them)."""
        if not frames_adu:
            return ""
        channels, summary = [], []
        brightest = max(int(adu.max()) for adu in frames_adu.values())
        upper = axis_upper_adu(max([brightest] + [white for _, white in limits.values()]), camera.max_adu)
        for name, adu in frames_adu.items():
            color = presets.channel_color_rgb(name) if multi_channel else (0.3, 0.3, 0.3)
            saturated_pct = 100.0 * float(np.mean(is_saturated(adu, camera)))
            channels.append(ChannelHistogram(name, color, adu_counts(adu, upper), *limits[name], saturated_pct > 0.0))
            r, g, b = (int(255 * c) for c in color)
            label = f'<span style="color:rgb({r},{g},{b})">&#9632;</span> {name}: ' if multi_channel else ""
            summary.append(f"{label}brightest <b>{int(adu.max()):,}</b> ADU of {camera.max_adu:,}"
                           f" · saturated <b>{saturated_pct:.2f} %</b>")
        note = "" if upper > camera.max_adu else f"<br>Axis zoomed to 0 - {upper:,} ADU (camera range 0 - {camera.max_adu:,})"
        return ('<div style="margin:8px 0 2px 0">' + histogram_svg(channels, upper, next(iter(frames_adu.values())).size)
                + '<div style="font:12px sans-serif;color:#374151;line-height:1.5">' + "<br>".join(summary)
                + f'<span style="color:#6b7280">{note}</span></div></div>')

    return compose_image, histogram_html, live_look, png_src, raw_bytes


@app.cell
def _():
    def resolution_rows(microscope, acquisitions, verdicts):
        """Details rows (U8): Rayleigh resolution, in-focus depth and pixel against Nyquist, one entry
        per recorded dye (microscope.resolution_facts); no depth row on the confocals."""
        facts = {}
        for s in acquisitions:
            facts.update(microscope.resolution_facts(s))
        if not facts:
            return ""

        def _verdict(f):
            ratio = f.pixel_nm / f.nyquist_pixel_nm if f.verdict == "under" else f.nyquist_pixel_nm / f.pixel_nm
            return verdicts[f.verdict].format(ratio=ratio)

        def each(text):
            return " · ".join(text(name, f) for name, f in facts.items())

        pixel_nm = next(iter(facts.values())).pixel_nm
        rows = ("| Resolution (Rayleigh, 0.61 λ/NA) | "
                + each(lambda n, f: f"{n} {f.resolution_nm / 1000:.2f} µm ({f.wavelength_nm:.0f} nm, NA {f.numerical_aperture:.2f})")
                + " |\n")
        if all(f.in_focus_depth_um is not None for f in facts.values()):
            rows += "| In-focus depth (widefield) | " + each(lambda n, f: f"{n} {f.in_focus_depth_um:.2f} µm") + " |\n"
        rows += (f"| Pixel against Nyquist (λ/4NA) | {pixel_nm:.0f} nm: "
                 + each(lambda n, f: f"{n} needs ≤ {f.nyquist_pixel_nm:.0f} nm, {_verdict(f)}") + " |\n")
        return rows

    return (resolution_rows,)


@app.cell
def _(
    PIXEL_SAMPLING, acquisition_time_s, acquisitions, channel_settings, display_limits, excitation_mode,
    field_of_view_um, frames_adu, illumination_time_s, is_saturated, light_schedule, microscope, mo, multi_channel,
    np, pixel_size_at_sample_nm, presets, resolution_rows, settings, shutter_open, snap_stage_um,
):
    _camera = microscope.camera_for(settings)
    _objective = presets.OBJECTIVES[settings.objective_name]
    _pixel_nm = pixel_size_at_sample_nm(_camera.pixel_size_um, _objective.magnification)
    _fov_um = field_of_view_um(presets.IMAGE_SIZE_PX, _camera.pixel_size_um, _objective.magnification)
    _x_um, _y_um = snap_stage_um(settings.stage_xy_um, _pixel_nm / 1000.0, microscope.stage_limit_um(settings.specimen_name))

    def _photon_text(n):
        # Show small but real signals (e.g. DAPI at 10x, ~0.002) as numbers; tiny
        # values (< 1e-4) are summarized.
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
    _led = settings.model.led_source is not None
    _irradiance_text = (" · ".join(f"{nm:.0f} nm {w:.2g}" for nm, w in sorted(_irradiance.items()))
                        or ("no LED light passes the cube" if _led else "all lasers off"))
    if multi_channel:
        _rows = "\n".join(
            f"| {name} | {int(adu.max()):,} | {_saturated_percent(adu):.2f} % | {_photons(acquisitions[name])} |"
            for name, adu in frames_adu.items()
        )
        _on_s = illumination_time_s(channel_settings, excitation_mode, settings.condenser)
        _per_frame = f"""
| Channel | Brightest pixel (ADU) | Saturated | Photons per molecule |
|---|---|---|---|
{_rows}

| Measurement | Value |
|---|---|
| Time per multi-channel image | {acquisition_time_s(channel_settings, excitation_mode, settings.condenser):.2f} s |
| {"LED" if _led else "Laser"} on per image | {" · ".join(f"{name} {s:.2f} s" for name, s in _on_s.items()) or "-"} |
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
    _mito = phototox_status is None or phototox_status.mitochondria_labelled  # else: mRNA cells, no label
    _phototox_rows = "" if phototox_status is None else (
        f"| Light dose rate, most exposed cell in view | {phototox_status.dose_rate_j_per_cm2_s:.3g} J/cm²/s "
        f"(488 nm equivalent; live view) |\n"
        f"| Light dose received, most exposed cell in view | {phototox_status.max_dose_j_per_cm2:,.1f} J/cm² "
        f"({'mitochondria fragment' if _mito else 'damage'} above 60, blebbing above 600) |\n"
        f"| Stressed cells in view | {phototox_status.fragmenting_cells} {'fragmenting' if _mito else 'damaged'} · "
        f"{phototox_status.blebbing_cells} blebbing (of {phototox_status.cells_in_view}) |\n"
    )
    # Spinning disk: the pinhole in Airy units that each recorded dye's PSF uses (its detected color).
    _disk = settings.model.disk_unit
    _disk_rows = ""
    if _disk is not None and not settings.transmitted:
        _sizes = {}
        for _s in acquisitions.values():
            _sizes.update({dye: microscope.pinhole_au(_s, dye) for dye in microscope.visible_dyes(_s)})
        _disk_rows = (
            f"| Pinhole {_disk.disk.pinhole_um:g} µm (disk), per dye | "
            f"{' · '.join(f'{dye} {au:.2f} AU' for dye, au in _sizes.items()) or '-'} |\n"
            f"| Pinhole pitch, fill factor | {_disk.disk.pitch_um:g} µm (typical value), "
            f"{100 * _disk.disk.fill_factor:.2f} % of the disk |\n")
    # Point scan: the pinhole each channel used, the scan's timing and the excitation at the spot centre.
    _scan_rows = ""
    if settings.point_scan:
        _scan = settings.scan
        def _pinhole_text(s):
            if microscope.pinhole_um(s) is None:
                return "open"
            sizes = ", ".join(f"{dye} {microscope.pinhole_au(s, dye):.2f} AU" for dye in microscope.visible_dyes(s))
            return f"{microscope.pinhole_um(s):.1f} µm, {sizes}"
        _pinholes = " · ".join(f"{name}: {_pinhole_text(s)}" for name, s in acquisitions.items())
        # Excited fraction k tau / (1 + k tau) at the spot centre and the signal saturation leaves (C1b).
        _excited = {}
        for _s in acquisitions.values():
            for _dye, _k in microscope.peak_excited_fraction(_s).items():
                _excited[_dye] = (100 * _k / (1 + _k), 100 * microscope.saturation_fraction(_s, _dye))
        _excited_text = " · ".join(f"{dye} {e:.2g} % (signal {sig:.0f} % of linear)"
                                   for dye, (e, sig) in _excited.items()) or "-"
        _scan_rows = (
            f"| Pinhole per frame (µm in the image plane, AU per dye) | {_pinholes} |\n"
            f"| Frame time | {_scan.frame_time_ms / 1000:.2f} s ({_scan.pixel_dwell_us:g} µs per pixel, "
            f"{_scan.averaging}x averaging, {'bidirectional' if _scan.bidirectional else 'unidirectional'}, "
            f"zoom {_scan.zoom:g}x{', photon counting' if _scan.photon_counting else ''}) |\n"
            f"| Molecules excited at the spot centre | {_excited_text} |\n")
    _resolution_rows = resolution_rows(microscope, acquisitions.values(), PIXEL_SAMPLING)
    _offset_label = "Detector" if settings.point_scan else "Camera"
    _wd_note = (", typical value" if "working_distance_mm" in presets.OBJECTIVE_TYPICAL_VALUES.get(_objective.name, ())
                else "")
    readout = mo.md(
        _per_frame
        + f"""| Light on sample | {"Live (shutter open)" if shutter_open else "None (shutter closed)"} |
| Fluorescence remaining in view | {_remaining_text} |
{_phototox_rows}{_disk_rows}{_scan_rows}| {_offset_label} offset (no light) | {_camera.offset_adu} ADU |
| {"Irradiance per LED (part passing the cube)" if _led else "Irradiance per laser line"} | {_irradiance_text} W/cm² |
| Field of view | {_fov_um:.0f} x {_fov_um:.0f} µm |
| Pixel size at sample | {_pixel_nm * settings.binning:.0f} nm |
| Usable NA (objective NA) | {microscope.effective_numerical_aperture(settings):.2f} ({_objective.numerical_aperture:.2f}) |
{_resolution_rows}| Spherical aberration | {microscope.rms_aberration_waves(settings):.1f} waves rms |
| Lens-coverslip gap | {microscope.lens_gap_um(settings):,.1f} µm (working distance {_objective.working_distance_mm:g} mm{_wd_note}) |
| Focal plane in the sample | {microscope.focal_plane_um(settings):+.1f} µm above the coverslip ({microscope.axial_scale(settings):.2f} µm per µm of lens travel) |
| Stage position (x, y) | {_x_um:+.1f}, {_y_um:+.1f} µm |
"""
    )
    return phototox_status, readout


@app.cell
def _(
    CAMERA_FACTS, CAMERA_SHOW_ALL_NOTE, EXCITATION_MODES, FIXED_CUBE_NOTE, GREYED_OUT_REASONS, HELP,
    DISK_GREYED_OUT_REASONS, PINHOLE_READOUT, disk_pinhole_au,
    DETECTOR_FACTS, FRAME_TIME_READOUT, LSCM_GREYED_OUT_REASONS, SCAN_MODES, SCAN_PINHOLE_READOUT, point_detector, scan,
    scan_pinhole_um, COUNTING_FACTS, SCAN_DIRECTIONS, SCAN_PIXEL_READOUT, SCAN_SAMPLING, scan_sampling,
    HIDDEN_SETTING_NOTE, LED_SEQUENTIAL_NOTE, SPECIMEN_NOTES, channel_controls, controls, light_controls, immersion, microscope_menu,
    objective_menu,
    specimen_menu,
    DISPLAY_BLEACHING_NOTE, acquire_button, acquire_cancel, display_controls, display_range, focus_drive, html, live_acquire,
    live_zstack, manual_display_from_image, manual_display_range, manual_range_label, microscope,
    mo, photobleaching, presets, shutter, show_all, zstack_mode, zstack_set_bottom, zstack_set_top,
    zstack_step_um, live_timelapse, timelapse_frames, timelapse_interval_s, timelapse_mode,
):
    # Hover cards: appear after a short pause over a control and never block
    # clicks (pointer-events: none); 13 px text in three spaced parts, no wider than the window.
    # U10: a card also opens while its control has the keyboard focus (ms-key, set by LiveHtml's
    # script), and on touch screens (no hover) a small (i) button pins it open (ms-pin); Esc closes.
    help_css = """<style>
    .ms-help { position: relative; }
    .ms-card { visibility: hidden; opacity: 0; position: absolute; left: 0; top: 100%; z-index: 100;
      width: 340px; max-width: calc(100vw - 32px); box-sizing: border-box; margin-top: 4px; padding: 8px 10px;
      font-size: 13px; line-height: 1.4;
      color: #1f2937; background: #fffdf5; border: 1px solid #e5d9a8; border-radius: 6px;
      box-shadow: 0 4px 12px rgba(0,0,0,.12); pointer-events: none;
      transition: opacity .1s, visibility 0s .1s; }
    .ms-help:hover > .ms-card, .ms-help.ms-key > .ms-card { visibility: visible; opacity: 1; transition-delay: .5s; }
    .ms-help.ms-pin > .ms-card { visibility: visible; opacity: 1; transition-delay: 0s; }
    .ms-help.ms-shut > .ms-card { visibility: hidden; opacity: 0; }  /* closed with Esc */
    .ms-info { display: none; }
    @media (hover: none) {
      .ms-help { padding-right: 24px; }
      .ms-info { display: block; position: absolute; top: 0; right: 0; width: 20px; height: 20px; padding: 0;
        border: 1px solid #d1b45a; border-radius: 50%; background: #fffdf5; color: #92400e;
        font: 600 12px/18px serif; text-align: center; cursor: pointer; }
    }
    .ms-card b { color: #92400e; }
    .ms-card-part + .ms-card-part { margin-top: 5px; }
    .ms-up > .ms-card { top: auto; bottom: 100%; margin: 0 0 4px 0; }  /* set where no room below */
    </style>"""

    def with_help(control_id, element, hints_on):
        """Wrap a control (or any output) in a hover card built from its help entry."""
        if not hints_on:
            return element
        entry = HELP[control_id]
        card = (
            f'<div class="ms-card-part"><b>What it does:</b> {html.escape(entry.physics)}</div>'
            f'<div class="ms-card-part"><b>In the image:</b> {html.escape(entry.image)}</div>'
            f'<div class="ms-card-part"><b>Watch out:</b> {html.escape(entry.trade_offs)}</div>'
        )
        info = (f'<button type="button" class="ms-info" aria-label="Help: {html.escape(entry.label)}" '
                'aria-expanded="false">i</button>')
        return mo.Html(f'<div class="ms-help">{element.text}{info}<div class="ms-card">{card}</div></div>')

    hints_on = didactic_hints.value

    def _item(key):
        return with_help(key, controls[key] if key in controls else display_controls[key], hints_on)

    def _shown(element, visible):
        """Hide without removing: the panel structure stays the same (see the layout note below)."""
        return mo.Html(f'<div style="display:{"block" if visible else "none"}">{element.text}</div>')

    def _greyed(element, usable, reason):
        """Grey out a control that cannot be used now, with its physical reason underneath. The
        structure stays the same whether usable or not (marimo's own `disabled` would rebuild the
        control, which the frontend handles badly; marimo drops the `inert` attribute). The style
        blocks the mouse; a keyboard change is harmless, because the physics ignores it here."""
        lock = "" if usable else ' style="opacity:.45;pointer-events:none"'
        return mo.Html(
            f"<div><div{lock}>{element.text}</div>"
            f'<div style="display:{"none" if usable else "block"};font-size:12px;line-height:1.35;color:#6b7280;'
            f'margin-top:3px">{html.escape(reason)}</div></div>')

    def _advanced(key, default, shown_value):
        """A setting shown only with Show all. Hidden, it still applies: if it differs from its default,
        a note says so (shown_value: the value as the student saw it)."""
        changed = controls[key].value != default
        note = mo.md(HIDDEN_SETTING_NOTE.format(label=HELP[key].label, value=shown_value))
        return mo.vstack([_shown(_item(key), show_all.value), _shown(note, changed and not show_all.value)], gap=0)

    def _channel_card(name, led, point_scan=False):
        """One channel row: on/off, laser power (or LED intensity), exposure, framed in the channel's false color.
        On the point scan the exposure is greyed out: every channel takes one frame time."""
        row = channel_controls["led_channels" if led else "channels"][name]
        r, g, b = (int(255 * c) for c in presets.channel_color_rgb(name))
        light = ("channel_led_intensity_percent", row["led_intensity_percent"]) if led else (
            "channel_laser_power_mw", row["laser_power_mw"])
        parts = mo.vstack([
            with_help("led_channel_on" if led else "channel_on", row["on"], hints_on),
            with_help(*light, hints_on),
            _greyed(with_help("channel_exposure_ms", row["exposure_ms"], hints_on), not point_scan,
                    LSCM_GREYED_OUT_REASONS["channel_exposure_ms"]),
        ], gap=0.4)
        return mo.Html(f'<div style="border-left:4px solid rgb({r},{g},{b});padding:2px 0 2px 10px">{parts.text}</div>')

    def _dic_bias():
        """The DIC bias slider, greyed out outside the DIC turret position (it needs the prisms)."""
        return _greyed(_item("dic_bias_nm"), controls["condenser"].value == presets.DIC_POSITION,
                       GREYED_OUT_REASONS["dic_bias_nm"])

    def _transmitted_card(framed):
        """Lamp, turret, aperture and bias, shared by transmitted-light mode and the multi-channel
        transmitted frame. As a frame (framed=True) it adds on/off and its own exposure and is framed
        in grey; otherwise those two are only hidden, so the panel structure stays the same."""
        row = controls["transmitted_channel"]
        r, g, b = (int(255 * c) for c in presets.TRANSMITTED_CHANNEL_COLOR_RGB)
        parts = mo.vstack([
            _shown(with_help("transmitted_channel_on", row["on"], hints_on), framed),
            _item("lamp_percent"), _item("condenser"),
            _advanced("condenser_na", presets.CONDENSER_DEFAULT_NA, f'NA {controls["condenser_na"].value:g}'),
            _dic_bias(),
            _shown(with_help("transmitted_channel_exposure_ms", row["exposure_ms"], hints_on), framed),
        ], gap=0.4 if framed else 1.1)
        frame = f"border-left:4px solid rgb({r},{g},{b});padding:2px 0 2px 10px" if framed else ""
        return mo.Html(f'<div style="{frame}">{parts.text}</div>')

    def _level_slider(name):
        """Black / white slider of one frame; a channel's is framed in its false color."""
        slider = with_help("manual_display_range", manual_display_range[name], hints_on)
        if name == "Camera":
            return slider
        r, g, b = (int(255 * c) for c in presets.channel_color_rgb(name))
        return mo.Html(f'<div style="border-left:4px solid rgb({r},{g},{b});padding-left:10px">{slider.text}</div>')

    # Thick tissues and the gel block have no transmitted-light model, the spinning disk no lamp path:
    # its controls are greyed out, with the reason that applies.
    _chosen_model = presets.MICROSCOPES[microscope_menu.value]
    _camera = _chosen_model.camera.in_mode(controls["camera_gain_mode"].value)  # the Camera tab's facts (G1)
    _lamp_possible = (_chosen_model.has_transmitted_light
                      and microscope.has_transmitted_light_model(specimen_menu.value))
    _lamp_reasons = {"widefield": GREYED_OUT_REASONS, "spinning_disk": DISK_GREYED_OUT_REASONS,
                     "point_scan": LSCM_GREYED_OUT_REASONS}[_chosen_model.modality]
    _lamp_reason = _lamp_reasons["illumination"]
    _scan = _chosen_model.scan_head is not None
    _transmitted = controls["illumination"].value == "Transmitted light" and _lamp_possible
    _multi = controls["acquisition_mode"].value == "Multi-channel" and not _transmitted
    _led = _chosen_model.led_source is not None
    _frame_names = ([n for n, row in channel_controls["led_channels" if _led else "channels"].value.items() if row["on"]]
                    + ([presets.TRANSMITTED_CHANNEL]
                       if controls["transmitted_channel"].value["on"] and _lamp_possible else [])
                    if _multi else ["Camera"])

    # Layout (GUI research, docs/PROJECT.md §2): an always-visible strip (focus, shutter, light path) above
    # workflow tabs (Settings / Objective / Light / Camera / Z & time), like the Locate / Acquisition tabs of ZEN.
    # The panel structure never changes: every control is always rendered and controls of the other
    # mode are only hidden. Inserting or removing a control makes the marimo frontend wire sliders to
    # their neighbours (dragging one moves both) or render them blank.
    _objective = presets.OBJECTIVES[objective_menu.value]
    _turrets = with_help("objective", objective_menu, hints_on)
    # Laser and LED controls are both always rendered; only the chosen microscope's are shown.
    _on = {f"{float(nm):.0f} nm" for nm in controls["laser_lines"].value}
    _leds_on = {f"{float(nm):.0f} nm" for nm in controls["leds"].value}
    _fixed_cube = mo.md(FIXED_CUBE_NOTE.format(cube=_chosen_model.filter_cube_names[0]))
    _single_fluorescence = mo.vstack([
        _shown(_item("filter_cube"), not _led and not _scan), _shown(_item("scan_window"), _scan),
        _shown(_fixed_cube, _led),
        _shown(_item("laser_lines"), not _led), _shown(_item("leds"), _led)] + [
        _shown(with_help("laser_power_mw", light_controls["laser_power_mw"][label], hints_on), label in _on and not _led)
        for label in light_controls["laser_power_mw"]] + [
        _shown(with_help("led_intensity_percent", light_controls["led_intensity_percent"][label], hints_on),
               label in _leds_on and _led)
        for label in light_controls["led_intensity_percent"]], gap=1.1)
    _multi_fluorescence = mo.vstack(
        [_shown(_advanced("excitation_mode", (SCAN_MODES if _scan else EXCITATION_MODES)[0],
                          controls["excitation_mode"].value), not _led),
         _shown(mo.md(LED_SEQUENTIAL_NOTE), _led)]
        + [_shown(_channel_card(name, led=False, point_scan=_scan), not _led) for name in presets.CHANNELS]
        + [_shown(_channel_card(name, led=True), _led) for name in presets.CHANNELS], gap=1.1)
    # Spinning disk: its fixed pinhole in Airy units for this lens and the colors the camera records.
    _disk = _chosen_model.disk_unit
    _readout_cubes = ([presets.CHANNELS[n].cube_name for n in _frame_names if n in presets.CHANNELS] if _multi
                      else [controls["filter_cube"].value])
    _pinhole_sizes = disk_pinhole_au(_chosen_model, objective_menu.value, _readout_cubes)
    _pinhole_readout = mo.md(PINHOLE_READOUT.format(
        pinhole_um=_disk.disk.pinhole_um if _disk else 0.0, objective=objective_menu.value,
        sizes=" · ".join(f"{au:.1f} AU at {nm:.0f} nm" for nm, au in _pinhole_sizes.items()) or "-"))
    # Point scan: the student's pinhole, as a physical size at each recorded channel's window.
    _windows = ([presets.SCAN_WINDOW_PATHS[n] for n in _frame_names if n in presets.CHANNELS] if _multi
                else [presets.LIGHT_PATHS[controls["scan_window"].value]])
    _scan_sizes = []
    for _path in _windows:
        _um = scan_pinhole_um(objective_menu.value, _path.name, controls["pinhole_au"].value)
        _channel = _path.name.split(" window")[0].removeprefix("Confocal ")
        _scan_sizes.append(f"{'open' if _um is None else f'{_um:.0f} µm'} ({_channel})")
    _au = controls["pinhole_au"].value
    _scan_pinhole_readout = mo.md(SCAN_PINHOLE_READOUT.format(
        pinhole="open" if _au is None else f"{_au:g} AU", sizes=" · ".join(_scan_sizes) or "-",
        objective=objective_menu.value))
    _light_tab = mo.vstack([
        _shown(with_help("pinhole_readout", _pinhole_readout, hints_on), _disk is not None),
        _shown(mo.vstack([_item("pinhole_au"), with_help("pinhole_au", _scan_pinhole_readout, hints_on)], gap=0.4),
               _scan),
        _shown(_item("acquisition_mode"), not _transmitted),
        _shown(_single_fluorescence, not _transmitted and not _multi),
        _shown(_multi_fluorescence, _multi),
        _shown(_greyed(_transmitted_card(framed=_multi), _lamp_possible or not _multi, _lamp_reason),
               _transmitted or _multi),
        _shown(_greyed(_item("exposure_ms"), not _scan, LSCM_GREYED_OUT_REASONS["exposure_ms"]), not _multi),
    ], gap=1.1)
    # Detector page of the point scan: what the detector is, its settings, the scan and its frame time.
    _detector = presets.LSM_SCAN_HEAD.detector(controls["detector"].value)
    _bits = int(controls["detector_bits"].value)
    _dwell_us, _averaging = float(controls["pixel_dwell_us"].value), int(controls["scan_averaging"].value)
    _zoom, _both_ways = float(controls["scan_zoom"].value), bool(controls["scan_direction"].value)
    _counting = bool(controls["photon_counting"].value)
    _frame_ms = scan.frame_time_ms(_dwell_us, _averaging, bidirectional=_both_ways)
    _facts = (COUNTING_FACTS.format(
        name=_detector.name, qe_percent=100 * _detector.quantum_efficiency, bits=_bits, max_adu=2**_bits - 1,
        dead_ns=_detector.dead_time_ns, dwell_us=_dwell_us, max_counts=_dwell_us * 1000.0 / _detector.dead_time_ns)
        if _counting else DETECTOR_FACTS.format(
        name=_detector.name, qe_percent=100 * _detector.quantum_efficiency, bits=_bits, max_adu=2**_bits - 1,
        adu_per_e=point_detector.adu_per_photoelectron(float(controls["detector_gain_v"].value), _bits)))
    # Scan zoom against the Nyquist pixel at the first channel's detection window (microscope.scan_sampling).
    _sampling = scan_sampling(objective_menu.value, controls["scan_window"].value, _zoom)
    _pixel_readout = mo.md(SCAN_PIXEL_READOUT.format(
        pixel_nm=_sampling.pixel_nm, field_um=_sampling.field_um, zoom=_zoom, objective=objective_menu.value,
        nyquist_nm=_sampling.nyquist_nm, window_nm=_sampling.window_nm, verdict=SCAN_SAMPLING[_sampling.verdict]))
    _detector_page = mo.vstack([
        mo.md(_facts),
        _item("detector"),
        _greyed(_item("detector_gain_v"), not _counting, LSCM_GREYED_OUT_REASONS["detector_gain_v"]),
        _greyed(_item("detector_offset_percent"), not _counting, LSCM_GREYED_OUT_REASONS["detector_offset_percent"]),
        _item("detector_bits"), _item("pixel_dwell_us"), _item("scan_averaging"),
        _advanced("photon_counting", False, "Photon counting"),
        _advanced("scan_direction", False, "Both ways"),
        _advanced("scan_zoom", 1.0, f"{_zoom:g}x"),
        with_help("scan_zoom", _pixel_readout, hints_on),
        with_help("frame_time", mo.md(FRAME_TIME_READOUT.format(
            frame_s=_frame_ms / 1000.0, fps=1000.0 / _frame_ms, dwell_us=_dwell_us, averaging=_averaging,
            direction=SCAN_DIRECTIONS[_both_ways],
            duty_percent=100 * scan.scan_duty(_dwell_us, bidirectional=_both_ways))), hints_on),
        _greyed(_item("binning"), False, LSCM_GREYED_OUT_REASONS["binning"]),
    ], gap=1.1)
    # A specimen's own explanation (live worm, autofluorescence), shown with the hints.
    _note = SPECIMEN_NOTES.get(specimen_menu.value) if hints_on else None
    _specimen_note = [mo.callout(mo.md(_note), kind="info")] if _note else []
    _tab_contents = {
        # Settings: what the sample is and how the simulator behaves (practice switches).
        "Settings": mo.vstack([with_help("specimen", specimen_menu, hints_on), *_specimen_note, with_help("microscope", microscope_menu, hints_on), with_help("photobleaching", photobleaching, hints_on),
                               with_help("show_all", show_all, hints_on)], gap=1.1),
        # A drop bridges only a short gap (aberrations.medium_at_lens): a long-distance lens works in air.
        "Objective": mo.vstack([_turrets, _greyed(
            with_help("immersion", immersion, hints_on), _objective.working_distance_mm <= presets.MAX_IMMERSION_BRIDGE_MM,
            GREYED_OUT_REASONS["immersion"].format(working_distance_mm=_objective.working_distance_mm))], gap=1.1),
        "Light": _light_tab,
        "Camera": mo.vstack([_shown(_detector_page, _scan), _shown(mo.vstack([
            mo.md(CAMERA_FACTS["qe_curve" if _camera.qe_curve else "one_qe"].format(
                name=_camera.name, pixel_um=_camera.pixel_size_um, bits=_camera.bit_depth,
                max_adu=_camera.max_adu, qe_percent=100 * _camera.quantum_efficiency,
                read_noise_e=_camera.read_noise_e, gain=_camera.gain_e_per_adu, mode=_camera.gain_mode,
                offset=_camera.offset_adu, range_e=(_camera.max_adu - _camera.offset_adu) * _camera.gain_e_per_adu)),
            _advanced("camera_gain_mode", presets.DEFAULT_CAMERA_GAIN_MODE, controls["camera_gain_mode"].value),
            _advanced("binning", 1, f'{controls["binning"].value} x {controls["binning"].value}'),
            _shown(mo.md(CAMERA_SHOW_ALL_NOTE), not show_all.value and controls["binning"].value == 1
                   and controls["camera_gain_mode"].value == presets.DEFAULT_CAMERA_GAIN_MODE),
        ], gap=1.1), not _scan)], gap=0),
        # Whether Acquire records a stack, range from two focus positions, step, cost table (live_zstack).
        # The two ways Acquire can record a series, each with its switch and cost table: a Z-stack (range
        # from two focus positions, step; live_zstack) and a time-lapse (interval, frames; live_timelapse).
        "Z & time": mo.vstack([
            mo.md("**Z-stack**"),
            with_help("zstack_mode", zstack_mode, hints_on),
            mo.hstack([with_help("zstack_set_bottom", zstack_set_bottom, hints_on),
                       with_help("zstack_set_top", zstack_set_top, hints_on)], justify="start", gap=0.6),
            with_help("zstack_step_um", zstack_step_um, hints_on), live_zstack,
            mo.Html('<div style="border-top:1px solid #e5e7eb;padding-top:10px">'
                    + mo.md("**Time-lapse**").text + "</div>"),
            with_help("timelapse_mode", timelapse_mode, hints_on),
            with_help("timelapse_interval_s", timelapse_interval_s, hints_on),
            with_help("timelapse_frames", timelapse_frames, hints_on), live_timelapse,
        ], gap=1.1),
    }
    # The pages of the control tabs; the tab bar itself (control_tabs) is never rebuilt, see its cell.
    panel_pages = {name: mo.Html(help_css + content.text) for name, content in _tab_contents.items()}
    # Acquire sits in the strip, visible whatever tab is open; the line under it says what it records.
    _acquire = mo.Html('<div style="border-top:1px solid #e5e7eb;padding-top:8px">'
                       + with_help("acquire", acquire_button, hints_on).text
                       + with_help("acquire_cancel", acquire_cancel, hints_on).text
                       + f'<div style="font-size:12px;line-height:1.35;margin-top:4px">{live_acquire.text}</div></div>')
    _strip = mo.vstack([with_help("focus_drive", focus_drive, hints_on), with_help("shutter", shutter, hints_on),
                        _greyed(_item("illumination"), _lamp_possible, _lamp_reason), _acquire],
                       gap=0.8)
    panel_strip = mo.Html('<div style="border:1px solid #e5e7eb;border-radius:8px;padding:10px 12px;'
                          'background:#f9fafb">' + _strip.text + "</div>")
    # Display controls sit under the image, next to the histogram they act on
    # (like Brightness/Contrast in Fiji): they change only how the data are shown.
    _shown = [with_help("display_range", display_range, hints_on)]
    if photobleaching.value and display_range.value == manual_range_label:  # always shown: says why Manual
        _shown += [mo.md(DISPLAY_BLEACHING_NOTE)]
    if display_range.value == manual_range_label:
        _shown += [_level_slider(name) for name in _frame_names]
        _shown += [with_help("manual_display_from_image", manual_display_from_image, hints_on)]
    _shown += [_item("hilo_lut")]
    display_panel = mo.vstack(_shown, gap=0.8)
    return display_panel, help_css, hints_on, panel_pages, panel_strip, with_help


@app.cell
def _(CONTROL_TABS, control_tabs, html, mo, panel_pages, panel_strip):
    # The open control tab's page below the tab bar (re-runs when a tab is clicked).
    if set(panel_pages) != set(CONTROL_TABS):
        raise ValueError(f"control tab pages {sorted(panel_pages)} do not match the tab bar {CONTROL_TABS}")
    _page = control_tabs.widget.value if control_tabs.widget.value in CONTROL_TABS else CONTROL_TABS[0]
    # The tab bar answers a click at once, the page when Python is free: the label on the page says
    # which tab it belongs to (the browser tests wait for it).
    _label = dict(map(tuple, control_tabs.widget.labels)).get(_page, _page)
    _shown_page = mo.Html(f'<div data-ms-page="{html.escape(_label)}">{panel_pages[_page].text}</div>')
    panel = mo.vstack([panel_strip, control_tabs, _shown_page], gap=0.6)
    return (panel,)


@app.cell
def _(
    DISPLAY_CLIPPED_NOTE, DISPLAY_CLIPPED_SIDES, FOCUS_WARNINGS, IMMERSION_LIQUIDS, IMMERSION_WARNINGS, MEMORY_HEAVY_NOTE,
    NO_EXCITATION_NOTES, browser_heap_mb, PHOTOTOXICITY_WARNING_LEAD_S, SATURATION_NOTE, SATURATION_NOTE_FRACTION,
    excitation_band_edges_nm,
    PHOTOTOXICITY_WARNINGS, PREVIEW_NOTE, SHUTTER_CLOSED_NOTE, WAIT_MESSAGES, display_clipping,
    acquisitions, display_limits, display_range, frames_adu, manual_range_label, help_css, hints_on, histogram_view, live_details,
    live_lens, live_notes, live_readout, microscope, mo, multi_channel, phototox_status, preview_reasons, presets, readout,
    settings, shutter_open, with_help, bleaching_on, html,
):
    # Everything that changes with each frame, shown in place (LiveHtml), below
    # the image: nothing above the image may change height, or it would move.
    # Warnings follow the didactic-hints switch: with hints off, students must
    # recognize a missing immersion medium from the image alone.
    _status = microscope.immersion_status(settings)
    _named_medium = presets.OBJECTIVES[settings.objective_name].immersion  # the liquid the warning names
    if _status == "liquid_on_dry_lens":
        _named_medium = microscope.lens_medium(settings)  # the drop on the dry lens
    _liquid, _lens = IMMERSION_LIQUIDS.get(_named_medium.name, ("", ""))
    _warning = "" if _status == "ok" or not hints_on else mo.callout(
        mo.md(IMMERSION_WARNINGS[_status].format(
            liquid=_liquid, lens=_lens, na_eff=microscope.effective_numerical_aperture(settings),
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
    _suffix = "" if _tox is None or _tox.mitochondria_labelled else "_unlabelled"
    _off = "" if bleaching_on else PHOTOTOXICITY_WARNINGS["bleaching_off"]  # the switch does not stop damage (#151)
    if _tox is not None and _tox.fragmenting_cells:
        _blebbing = PHOTOTOXICITY_WARNINGS["blebbing"].format(blebbing=_tox.blebbing_cells) if _tox.blebbing_cells else ""
        _warning += mo.callout(mo.md(PHOTOTOXICITY_WARNINGS["damaged"].format(
            fragmenting=_tox.fragmenting_cells, cells=_tox.cells_in_view, blebbing=_blebbing, sign=PHOTOTOXICITY_WARNINGS['sign' + _suffix],
            dose=_tox.max_dose_j_per_cm2,
        ) + _off), kind="danger").text
    elif (_tox is not None and shutter_open and _tox.seconds_to_damage is not None
          and _tox.seconds_to_damage < PHOTOTOXICITY_WARNING_LEAD_S):
        _warning += mo.callout(mo.md(PHOTOTOXICITY_WARNINGS["soon"].format(seconds=_tox.seconds_to_damage,
                                                                       onset=PHOTOTOXICITY_WARNINGS["onset" + _suffix])
                                     + _off), kind="warn").text
    # Always shown: the browser tab may crash. In the browser its real memory decides (Phase 1 step 2).
    if microscope.memory_heavy(list(acquisitions.values()), browser_heap_mb()):
        _warning += mo.callout(mo.md(MEMORY_HEAVY_NOTE), kind="warn").text
    _depth_note = microscope.depth_detail_note(list(acquisitions.values()))
    if _depth_note:  # always shown: the simulation simplified what the image shows (DESIGN §2.2 B22d)
        _warning += mo.callout(mo.md(_depth_note), kind="info").text
    # Point scan: a spot so intense that the dye saturates (always shown: it explains the sub-linear signal
    # and the wider spot; DESIGN §3.9 check 5, modelled since C1b).
    _excited = {}
    for _s in acquisitions.values():
        for _dye, _fraction in microscope.peak_excited_fraction(_s).items():
            if _dye in microscope.visible_dyes(_s):
                _excited[_dye] = max(_fraction, _excited.get(_dye, 0.0))
    _dye, _fraction = max(_excited.items(), key=lambda item: item[1], default=(None, 0.0))
    if shutter_open and _fraction > SATURATION_NOTE_FRACTION:
        _percent = 100 * _fraction / (1 + _fraction)  # excited fraction k tau / (1 + k tau)
        _warning += mo.callout(mo.md(SATURATION_NOTE.format(dye=_dye, percent=_percent)), kind="warn").text
    if not shutter_open:  # always shown: it explains the black image
        _warning += mo.callout(mo.md(SHUTTER_CLOSED_NOTE), kind="info").text
    elif not multi_channel and not microscope.excitation_reaches_sample(settings):  # always shown: explains the grain
        _cube = presets.LIGHT_PATHS[settings.filter_cube_name]
        _matching = " or ".join(f"{nm:.0f} nm" for nm in microscope.matching_laser_lines_nm(settings))
        _led = settings.model.led_source is not None
        _lines_on = settings.leds_on_nm if _led else settings.lasers_on_nm
        _kind = ("blocked" if _lines_on else "no_laser") + ("_led" if _led and _lines_on else "")
        _kind = "no_led" if _led and not _lines_on else _kind
        _warning += mo.callout(mo.md(NO_EXCITATION_NOTES[_kind].format(
            lines=" and ".join(f"{nm:.0f} nm" for nm in _lines_on), cube=_cube.name.split(" (")[0],
            bands=", ".join(f"{low:.0f}-{high:.0f} nm" for low, high in excitation_band_edges_nm(_cube)),
            suggestion=f"the {_matching} {'LED' if _led else 'line'}",
        )), kind="warn").text
    elif display_range.value == manual_range_label:  # always shown: explains a flat image
        for _frame, _adu in frames_adu.items():
            _color = display_clipping(_adu, *display_limits[_frame])
            if _color is not None:
                _warning += mo.callout(mo.md(DISPLAY_CLIPPED_NOTE.format(
                    frame="Image" if _frame == "Camera" else f"{_frame} channel", color=_color,
                    side=DISPLAY_CLIPPED_SIDES[_color],
                )), kind="info").text
    elif preview_reasons:  # always shown: it explains why the image looks simplified
        _title, _explanation = WAIT_MESSAGES[next(iter(preview_reasons.values()))]
        _names = {"objective": settings.objective_name, "specimen": settings.specimen_name}
        _warning += mo.callout(mo.md(PREVIEW_NOTE.format(
            title=_title.format(**_names), explanation=_explanation.format(**_names),
        )), kind="info").text
    live_notes.widget.html = help_css + _warning
    # U7: which lens made this image, as on the nosepiece; one line, so the image never moves.
    live_lens.widget.html = (
        '<div style="font:13px sans-serif;color:#374151;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">'
        f'<b>{html.escape(settings.objective_name)}</b> · {html.escape(settings.microscope_name)}</div>'
    )
    live_details.widget.html = help_css + with_help("histogram", histogram_view, hints_on).text
    live_readout.widget.html = (
        '<details data-key="details" style="margin-top:10px"><summary style="cursor:pointer;'
        'font:600 13px sans-serif;color:#374151">Details (all numbers)</summary>' + readout.text + "</details>"
    )
    return


@app.cell
def _(
    download_help, hints_on, live_results, live_results_info, mo, presets, results_channels, results_display,
    results_download, results_item, results_levels, results_plane, results_view, results_xz_row,
    selected_result, thumbnails_box, with_help, results_series_view, TRACKS_VIEW, results_show_tracks,
):
    # Results tab controls around the picture (live_results). Stacks get the view choice, plane
    # and side-view sliders; a frame is shown as it is. Downloads happen only here.
    # L1: what is shown (acquisition, view, picture) on the left, review and download on the right.
    _items = [with_help("results_item", results_item, hints_on)]
    if selected_result is not None and selected_result["kind"] == "zstack":
        _items.append(with_help("results_view", results_view, hints_on))
        if results_view.value != "Max intensity projection":
            _items.append(with_help("zstack_plane", results_plane, hints_on))
        if results_view.value == "XZ side view":
            _items.append(with_help("results_xz_row", results_xz_row, hints_on))
    elif selected_result is not None and selected_result["kind"] == "timelapse":
        _items.append(with_help("results_series_view", results_series_view, hints_on))
        if results_series_view.value != TRACKS_VIEW:
            _items.append(with_help("timelapse_frame", results_plane, hints_on))
        if results_series_view.value == "Single frame":
            _items.append(with_help("results_show_tracks", results_show_tracks, hints_on))
        if results_series_view.value == "Kymograph":
            _items.append(with_help("results_kymograph_row", results_xz_row, hints_on))
    _items.append(live_results)
    _review = [with_help("results_thumbnails", thumbnails_box["results"], hints_on), live_results_info]
    if selected_result is not None:
        _review.append(with_help(download_help, results_download, hints_on))
        _boxes = []
        for _name in results_channels:
            _r, _g, _b = (int(255 * c) for c in presets.channel_color_rgb(_name))
            _box = with_help("results_channel_on", results_channels[_name], hints_on)
            _boxes.append(mo.Html(f'<div style="border-left:4px solid rgb({_r},{_g},{_b});padding-left:8px">'
                                  f"{_box.text}</div>"))
        _shown = [mo.hstack(_boxes, justify="start", gap=1.2)] if _boxes else []
        _shown.append(with_help("display_range", results_display["display_range"], hints_on))
        if results_display["display_range"].value == "Manual":
            for _name in results_levels:
                _slider = with_help("manual_display_range", results_levels[_name], hints_on)
                if _name != "Camera":
                    _r, _g, _b = (int(255 * c) for c in presets.channel_color_rgb(_name))
                    _slider = mo.Html(f'<div style="border-left:4px solid rgb({_r},{_g},{_b});padding-left:10px">'
                                      f"{_slider.text}</div>")
                _shown.append(_slider)
        _shown.append(with_help("hilo_lut", results_display["hilo_lut"], hints_on))
        _review.append(mo.Html(
            '<div class="ms-display"><div style="font:600 13px sans-serif;color:#374151;margin-bottom:6px">'
            "Display (changes only how the data are shown)</div>" + mo.vstack(_shown, gap=0.8).text + "</div>"
        ))
    results_panel = mo.Html(
        f'<div class="ms-tab-row"><div class="ms-image-part">{mo.vstack(_items, gap=0.8).text}</div>'
        f'<div class="ms-review">{mo.vstack(_review, gap=0.8).text}</div></div>'
    )
    return (results_panel,)


@app.cell
def _(
    RESULTS_EMPTY_NOTE, RESULTS_FRAME_NOTE, RESULTS_MEMORY_NOTE, RESULTS_NOTE, TRANSMITTED_PROJECTION_NOTE,
    auto_contrast_limits, compose_image, field_of_view_um, histogram_html, np,
    live_results, live_results_info, microscope, mo, png_src, presets, results_channels, results_display,
    results_levels, results_thumbnails,
    results_metadata, results_plane, results_xz_row,
    results_view, scale_bar_label, scale_bar_length_um, selected_result, shown_frames, side_view_html,
    RESULTS_TIMELAPSE_NOTE, TIMELAPSE_SLOWER_NOTE, duration_text, interval_text, kymograph, kymograph_html,
    results_series_view, TRACKS_VIEW, time_colour_bar_html, draw_tracks, find_tracks, to_display_rgb,
    TRACKS_MERGE_NOTE, TRACKS_NONE_NOTE, TRACKS_NOTE, results_show_tracks,
):
    # The Results picture: a frame, one plane or the projection, with its own contrast,
    # a scale bar, the histogram and what it was acquired with. A plain
    # picture: acquired data cannot be dragged like the live stage.
    if selected_result is None:
        live_results.widget.html = mo.md(RESULTS_EMPTY_NOTE).text
        live_results_info.widget.html = ""
        results_thumbnails.widget.tiles = []
    else:
        _stack, _first = selected_result["stack"], next(iter(selected_result["acquisitions"].values()))
        _is_stack, _series = selected_result["kind"] == "zstack", selected_result["kind"] == "timelapse"
        _view = results_series_view.value if _series else results_view.value
        _mip = _view == TRACKS_VIEW if _series else _is_stack and _view == "Max intensity projection"
        _k = results_plane.value - 1
        _frames = selected_result["mip"] if _mip else {n: f[_k] for n, f in _stack.frames_adu.items()}
        _manual = results_display["display_range"].value == "Manual"
        _limits = {n: tuple(float(v) for v in results_levels.value[n]) if _manual else auto_contrast_limits(a)
                   for n, a in _frames.items()}
        _hilo, _multi = results_display["hilo_lut"].value, selected_result["multi_channel"]
        _camera = microscope.camera_for(_first)  # the camera that recorded the stack
        _solo = results_thumbnails.widget.solo if results_thumbnails.widget.solo in _frames else ""
        _merged = [n for n in _frames if results_channels.value.get(n, True)]
        # Merged picture of the chosen channels, or one channel alone in grey (B4); image.png saves what is
        # shown. A thumbnail for every channel, and the merge's while one is alone.
        _rgb, results_thumbnails.widget.tiles = compose_image(_frames, _limits, _multi, _hilo, _camera, _solo, _merged)
        # Approximate tracks of one channel (alone, or the only one), each step in the colour of its frame's
        # time: on the dimmed max projection (Tracks view, T1c), or half transparent over the frame shown
        # (Show tracks, T1d), where stepping through the frames shows each spot on its track. Found once
        # per channel and kept. A multi-channel merge keeps the channel colours, without tracks.
        _overlay = _series and _view == "Single frame" and results_show_tracks.value
        _timed = (_solo or ("Camera" if not _multi else "")) if _series and (_mip or _overlay) else ""
        if _timed:
            _found = selected_result.setdefault("tracks", {})
            if _timed not in _found:
                _found[_timed] = find_tracks(_stack.frames_adu[_timed], _stack.pixel_size_um)
            if _overlay:
                _rgb = draw_tracks(_rgb, _found[_timed], _stack.times_s, presets.TRACK_OVERLAY_OPACITY)
            else:
                _base = to_display_rgb(_frames[_timed], *_limits[_timed], _camera) * presets.TRACK_BACKGROUND_DIM
                _rgb = draw_tracks(_base.astype(np.uint8), _found[_timed], _stack.times_s)
        _objective = presets.OBJECTIVES[_first.objective_name]
        _fov_um = field_of_view_um(presets.IMAGE_SIZE_PX, microscope.camera.pixel_size_um, _objective.magnification)
        _bar_um = scale_bar_length_um(_fov_um)
        _picture = (  # the column's width (B6, at most 800 px); scale bar in percent of the picture
            '<div style="position:relative;width:100%;max-width:800px;aspect-ratio:1">'
            f'<img src="{png_src(_rgb)}" style="display:block;width:100%;height:100%;border-radius:4px;'
            'image-rendering:pixelated">'
            '<div style="position:absolute;right:12px;bottom:12px;color:#fff;font:600 13px sans-serif;'
            'text-align:center;text-shadow:0 0 3px #000">'
            f'{scale_bar_label(_bar_um)}<div style="width:{100 * _bar_um / _fov_um:.2f}cqw;height:5px;'
            'background:#fff;box-shadow:0 0 3px #000;margin-top:2px"></div></div></div>'
        )
        _picture = '<div style="container-type:inline-size;max-width:800px">' + _picture + "</div>"
        if _series:
            _times = _stack.times_s
            _caption = ((f"{len(_found[_timed])} tracks in {len(_times)} frames (0 to {duration_text(_times[-1])}), "
                         "coloured by time" if _timed else
                         f"Brightest value of {len(_times)} frames (0 to {duration_text(_times[-1])})") if _mip else f"Frame {_k + 1} of {len(_times)} · t = "
                        + (duration_text(float(_times[_k])) if _k else "0 s")
                        + (f" · {len(_found[_timed])} tracks" if _overlay and _timed else ""))
        else:
            _planes = _stack.planes_um
            _caption = (f"Maximum intensity projection of {len(_planes)} planes ({_planes[0]:+.2f} to {_planes[-1]:+.2f} µm)"
                        if _mip else f"Plane {_k + 1} of {len(_planes)} · focus {_planes[_k]:+.2f} µm" if _is_stack
                        else f"{selected_result['title'].split(' · ')[0]} · focus {_planes[0]:+.2f} µm")
        _caption += f" · {_solo} alone" if _solo else ""
        _caption_html = f'<div style="font:600 13px sans-serif;color:#374151;margin:6px 0">{_caption}</div>'
        if _timed:
            _now = float(_stack.times_s[_k]) / max(float(_stack.times_s[-1]), 1e-9) if _overlay else None
            _caption_html += time_colour_bar_html(duration_text(float(_stack.times_s[-1])), _now)
            _tracks_note = (TRACKS_NOTE if _found[_timed] else TRACKS_NONE_NOTE).format(
                max_jump_um=presets.TRACK_MAX_JUMP_UM, min_frames=presets.TRACK_MIN_FRAMES)
        else:
            _tracks_note = TRACKS_MERGE_NOTE if _series and (_mip or _overlay) else ""
        if _tracks_note:  # under the picture, where it is read with the tracks
            _caption_html += f'<div style="font-size:12px;color:#374151;max-width:800px">{mo.md(_tracks_note).text}</div>'
        shown_frames["results_picture"] = {  # for the download button
            "rgb": _rgb, "bar_um": _bar_um, "fov_um": _fov_um, "label": scale_bar_label(_bar_um), "view": _caption,
            "hilo_lut": _hilo, "limits": _limits, "solo": _solo,
        }
        if (_is_stack and _view == "XZ side view") or (_series and _view == "Kymograph"):
            _row = results_xz_row.value - 1
            _rows = next(iter(_frames.values())).shape[0]
            _line_top_pct = 100 * (_row + 0.5) / _rows
            _picture = (  # the cut line, inside the picture's box
                _picture[: -len("</div></div>")] + f'<div style="position:absolute;left:0;right:0;top:{_line_top_pct:.2f}%;'
                'height:2px;margin-top:-1px;background:#facc15;box-shadow:0 0 2px #000"></div></div></div>'
            )
            _side = {n: (kymograph if _series else xz_section)(f, _row) for n, f in _stack.frames_adu.items()
                     if results_channels.value.get(n, True)}
            _caption_html += (kymograph_html if _series else side_view_html)(
                _side, _limits, _hilo, _multi, _stack, _k, _row, _fov_um, _bar_um, _camera)
        if _series:
            _slower = _stack.wall_s > 1.05 * _stack.duration_s + 0.5
            _note = mo.md(RESULTS_TIMELAPSE_NOTE.format(
                frames=len(_stack.times_s), duration=duration_text(_stack.duration_s),
                interval=(interval_text(_stack.interval_s) if _stack.interval_s >= 1 else f"{_stack.interval_s:.2g} s"),
                wall=duration_text(_stack.wall_s), slower=TIMELAPSE_SLOWER_NOTE if _slower else "")).text
        else:
            _note = ""
        _note = _note or mo.md(
            RESULTS_NOTE.format(duration_s=_stack.duration_s, compute_s=selected_result["compute_s"]) if _is_stack
            else RESULTS_FRAME_NOTE.format(duration_s=_stack.duration_s, focus_um=float(_planes[0]),
                                           time=selected_result["time"])).text
        if selected_result.get("dropped_for_memory"):
            _note += mo.md(RESULTS_MEMORY_NOTE.format(count=selected_result["dropped_for_memory"],
                                                      kept=presets.RESULTS_KEPT,
                                                      budget_mb=presets.RESULTS_MEMORY_MB)).text
        if _mip and any(s.transmitted for s in selected_result["acquisitions"].values()):
            _note = mo.md(TRANSMITTED_PROJECTION_NOTE).text + _note
        _meta = results_metadata(selected_result)
        live_results.widget.html = _picture + _caption_html
        live_results_info.widget.html = (  # below the thumbnails (results_thumbnails)
            histogram_html(_frames, _limits, selected_result["multi_channel"], _camera)
            + f'<div style="font-size:12px;color:#374151">{_note}</div>' + _meta
        )
    return


@app.cell
def _(TIME_COLOURS_RGB, compose_image, duration_text, kymograph_rows_per_frame, np, png_src, scale_bar_label):
    def kymograph_html(rows_adu, limits, hilo, multi_channel, series, frame_index, row_px, fov_um, bar_um, camera):
        """Kymograph: one image row through time, time downwards (first frame at the top). Each frame is a
        band of a few display rows (timelapse.kymograph_rows_per_frame), so short series stay readable."""
        n_frames, width_px = len(series.times_s), series.frames_adu[next(iter(series.frames_adu))].shape[2]
        band = kymograph_rows_per_frame(n_frames, width_px)
        if rows_adu:
            rgb = compose_image({n: np.repeat(a, band, axis=0) for n, a in rows_adu.items()}, limits, multi_channel,
                                hilo, camera)[0]
        else:  # no channel shown
            rgb = np.zeros((n_frames * band, width_px, 3), dtype=np.uint8)
        small = "font:12px sans-serif;color:#374151"
        tick = (f"position:absolute;top:{100 * (frame_index + 0.5) / n_frames:.2f}%;margin-top:-1px;width:12px;"
                "height:3px;background:#f59e0b;box-shadow:0 0 2px #000")
        return (
            '<div style="container-type:inline-size;max-width:800px">'
            f'<div style="font:600 13px sans-serif;color:#374151;margin:12px 0 2px 0">Kymograph along the yellow '
            f"line (row {row_px + 1}) · time downwards</div>"
            f'<div style="{small}">t = 0 s</div>'
            f'<div style="position:relative;width:100%;max-width:800px;aspect-ratio:{width_px}/{n_frames * band};flex:none">'
            f'<img src="{png_src(rgb)}" style="display:block;width:100%;height:100%;'
            'border-radius:2px;image-rendering:pixelated">'
            f'<div style="{tick};left:0"></div><div style="{tick};right:0"></div></div>'
            f'<div style="display:flex;justify-content:space-between;align-items:center;max-width:800px;{small}">'
            f'<span>t = {duration_text(float(series.times_s[-1]))} · <span style="color:#b45309;font-weight:600">'
            f"orange ticks: frame {frame_index + 1}</span></span>"
            f'<span style="text-align:center;font-weight:600">{scale_bar_label(bar_um)}<div style="width:'
            f'{100 * bar_um / fov_um:.2f}cqw;height:4px;background:#374151;margin-top:2px"></div></span></div>'
            f'<div style="font:12px sans-serif;color:#6b7280;margin-top:4px">{n_frames} frames across '
            f"{fov_um:.0f} µm: a still spot draws a vertical line, a moving one a slanted or wandering line.</div></div>"
        )

    def time_colour_bar_html(end_text, now_fraction=None):
        """The colour bar of the tracks coloured by time (T1c): blue at t = 0, yellow at the last frame;
        with `now_fraction`, a marker at the time of the frame shown (T1d)."""
        stops = ", ".join(f"rgb({r * 255:.0f},{g * 255:.0f},{b * 255:.0f})" for r, g, b in TIME_COLOURS_RGB)
        small = "font:12px sans-serif;color:#374151"
        marker = ("" if now_fraction is None else
                  f'<div style="position:absolute;left:{100 * now_fraction:.2f}%;top:-3px;width:3px;height:18px;'
                  'margin-left:-1.5px;background:#111827;border-radius:1px"></div>')
        return (
            f'<div style="max-width:800px;margin:4px 0 6px 0"><div style="position:relative;height:12px;'
            f'border-radius:2px;background:linear-gradient(to right, {stops})">{marker}</div><div style="display:flex;'
            f'justify-content:space-between;{small}"><span>t = 0 s</span><span>time of the frame</span>'
            f"<span>t = {end_text}</span></div></div>"
        )

    return kymograph_html, time_colour_bar_html


@app.cell
def _(compose_image, np, png_src, scale_bar_label, xz_aspect_ratio):
    def side_view_html(sections_adu, limits, hilo, multi_channel, stack, plane_index, row_px, fov_um, bar_um, camera):
        """XZ side view: Z upwards, true um proportions (stretched only if too flat or too tall to see).

        Every plane is drawn as one band as thick as the Z step (no interpolation),
        so coarse sampling shows. A marker on the right points at the plane above.
        """
        n_planes, width_px = len(stack.planes_um), stack.frames_adu[next(iter(stack.frames_adu))].shape[2]
        true_px = 512 * xz_aspect_ratio(n_planes, stack.z_step_um, width_px, stack.pixel_size_um)
        height_px = int(round(min(max(true_px, 32.0), 512.0)))
        if sections_adu:
            rgb = compose_image({n: a[::-1] for n, a in sections_adu.items()}, limits, multi_channel, hilo, camera)[0]
        else:  # no channel shown
            rgb = np.zeros((n_planes, width_px, 3), dtype=np.uint8)
        marker_px = height_px * (1 - (plane_index + 0.5) / n_planes)
        small = "font:12px sans-serif;color:#374151"
        if abs(height_px - true_px) < 0.5:
            scale = "true proportions"
        else:
            scale = f"Z shown {height_px / true_px:.1f}x {'stretched' if height_px > true_px else 'compressed'}"
        tick = (f"position:absolute;top:{100 * marker_px / height_px:.2f}%;margin-top:-1px;width:12px;height:3px;background:#f59e0b;"
                "box-shadow:0 0 2px #000")
        return (  # its own size container: the scale bar is given in percent of this width (cqw)
            '<div style="container-type:inline-size;max-width:800px">'
            f'<div style="font:600 13px sans-serif;color:#374151;margin:12px 0 2px 0">XZ side view along the yellow '
            f"line (row {row_px + 1}) · Z upwards, {scale}</div>"
            f'<div style="{small}">top: {stack.planes_um[-1]:+.2f} µm</div>'
            f'<div style="position:relative;width:100%;max-width:800px;aspect-ratio:512/{height_px};flex:none">'
            f'<img src="{png_src(rgb)}" style="display:block;width:100%;height:100%;'
            'border-radius:2px;image-rendering:pixelated">'
            f'<div style="{tick};left:0"></div><div style="{tick};right:0"></div></div>'
            f'<div style="display:flex;justify-content:space-between;align-items:center;max-width:800px;{small}">'
            f'<span>bottom: {stack.planes_um[0]:+.2f} µm · <span style="color:#b45309;font-weight:600">'
            f"orange ticks: plane {plane_index + 1}</span></span>"
            f'<span style="text-align:center;font-weight:600">{scale_bar_label(bar_um)}<div style="width:'
            f'{100 * bar_um / fov_um:.2f}cqw;height:4px;background:#374151;margin-top:2px"></div></span></div>'
            f'<div style="font:12px sans-serif;color:#6b7280;margin-top:4px">{n_planes} planes, '
            f"{stack.z_step_um:g} µm apart ({n_planes * stack.z_step_um:.1f} µm deep, focus positions) across "
            f"{fov_um:.0f} µm.</div></div>"
        )

    return (side_view_html,)


@app.cell
def _(duration_text, interval_text, mo):
    def transmitted_light_summary(settings):
        """Lamp, turret position, aperture and (DIC) bias, e.g. 'Lamp 30 % · DIC, bias +70 nm · aperture NA 0.4'."""
        turret = settings.condenser + (f", bias {settings.dic_bias_nm:+g} nm" if settings.condenser == "DIC" else "")
        return f"Lamp {settings.lamp_percent:g} % · {turret} · aperture NA {settings.condenser_na:g}"

    def results_metadata(record):
        """Collapsible table of what an acquired frame or stack was acquired with."""
        stack, cost = record["stack"], record["cost"]
        first = next(iter(record["acquisitions"].values()))
        def channel_text(c):
            if record["acquisitions"][c.channel_name].transmitted:
                return f"{c.channel_name} ({transmitted_light_summary(record['acquisitions'][c.channel_name])}), {c.exposure_ms:g} ms"
            if record["acquisitions"][c.channel_name].leds_on_nm:
                return f"{c.channel_name} LED {c.led_intensity_percent:g} %, {c.exposure_ms:g} ms"
            return f"{c.channel_name} {c.laser_power_mw:g} mW, {c.exposure_ms:g} ms"

        if record["multi_channel"]:
            light = f"{record['excitation_mode']}: " + " · ".join(map(channel_text, record["channel_settings"]))
        elif first.transmitted:
            light = transmitted_light_summary(first) + f" · {first.exposure_ms:g} ms"
        elif first.leds_on_nm:
            percent = (first.led_intensity_percent if isinstance(first.led_intensity_percent, tuple)
                       else (first.led_intensity_percent,))
            leds = " · ".join(f"{nm:.0f} nm" for nm in first.leds_on_nm)
            light = (f"{first.filter_cube_name} · LEDs {leds} at {' / '.join(f'{p:g}' for p in percent)} % · "
                     f"{first.exposure_ms:g} ms")
        else:
            lasers = " · ".join(f"{nm:.0f} nm" for nm in first.lasers_on_nm) or "none"
            power = first.laser_power_mw if isinstance(first.laser_power_mw, tuple) else (first.laser_power_mw,)
            light = (f"{first.filter_cube_name} · lasers {lasers} at {' / '.join(f'{p:g}' for p in power)} mW · "
                     f"{first.exposure_ms:g} ms")
        left = " · ".join(f"{dye} {100 * f:.0f} %" for dye, f in record["remaining_after"].items()) or "-"
        lamp_only = all(s.transmitted for s in record["acquisitions"].values())
        if record["kind"] == "zstack":
            where = ("Z range", f"{stack.planes_um[0]:+.2f} to {stack.planes_um[-1]:+.2f} µm · step {stack.z_step_um:g} "
                                f"µm · {len(stack.planes_um)} planes (Nyquist step {cost.nyquist_step_um:.2f} µm)")
        elif record["kind"] == "timelapse":
            interval = interval_text(stack.interval_s) if stack.interval_s >= 1 else f"{stack.interval_s:.2g} s"
            where = ("Time-lapse", f"{len(stack.times_s)} frames, one every {interval} · focus {stack.focus_um:+.2f} µm "
                                   f"· recorded in {duration_text(stack.wall_s)}")
        else:
            where = ("Focus", f"{stack.planes_um[0]:+.2f} µm")
        rows = [
            ("Specimen", first.specimen_name),
            ("Objective", f"{first.objective_name} · immersion {first.immersion_name or 'as designed'}"),
            ("Light and exposure", light),
            ("Camera", f"binning {first.binning} x {first.binning} · pixel {1000 * stack.pixel_size_um:.0f} nm at the sample"),
            where,
            ("Acquisition time", f"{stack.duration_s:.2f} s (light on {cost.light_on_s:.2f} s)"),
            ("Shutter", "open" if stack.shutter_open else "closed (dark frames: camera noise only)"),
            ("Fluorescence left after", "unchanged (lamp light does not bleach)" if lamp_only
             else left + ("" if record["bleaching_on"] else " (photobleaching off)")),
        ]
        if cost.dose_j_per_cm2 is not None and not lamp_only:
            rows.append(("Light dose, most exposed live cell", f"{cost.dose_j_per_cm2:.1f} J/cm²"))
        table = "| Setting | Value |\n|---|---|\n" + "".join(f"| {a} | {b} |\n" for a, b in rows)
        return ('<details data-key="results-meta" open style="margin-top:8px"><summary style="cursor:pointer;'
                'font:600 13px sans-serif;color:#374151">Recorded with</summary>' + mo.md(table).text + "</details>")

    return results_metadata, transmitted_light_summary


@app.cell
def _(
    didactic_hints, display_panel, get_results, get_tab_switch, help_css, hints_on, live_details, live_lens, live_notes,
    live_readout, mo, panel, report_problem, results_panel, stage_box, thumbnails_box, view_tab, with_help,
):
    # The page layout: built once (and when a control panel changes), never per frame.
    # Three parts, left to right (L1): set up and acquire (the 360 px panel), the image, and
    # review (thumbnails, histogram, display settings, numbers, in Results also the download).
    # Image (B6): the width left next to the panel and the review column, at most 800 px; the
    # live image sizes itself to it (StageView). In windows narrower than 1280 px the review
    # column goes under the image. Pinned only in windows at least 760 px tall (B1): in lower
    # windows a pinned image would cover the controls below it. The notes area has a fixed
    # height with its own scroll bar (B5), so a note appearing never moves what is below.
    # A fixed one-line hint, the image and its notes stay pinned to the top of the window
    # (position: sticky), so the image stays in view while the student scrolls the controls
    # on the left. In narrow windows, where the columns stack, the image comes first and is
    # not pinned.
    _drag_hint = with_help("stage_view", mo.md("*Drag the image to move the stage.*"), hints_on)
    get_tab_switch()  # re-run to open the Results tab after recording
    _css = """<style>
    .output-area:has(.ms-layout) { overflow: visible !important; max-height: none !important; }
    .ms-pinned { position: sticky; top: 0; z-index: 5; background: #fff; padding-bottom: 4px; }
    .ms-display { margin-top: 12px; padding-top: 10px; border-top: 1px solid #e5e7eb; }
    .ms-notes { height: 96px; overflow-y: auto; margin-top: 4px; }
    .ms-image-column svg { max-width: 100%; height: auto; }
    .ms-header { display: flex; align-items: center; justify-content: space-between; gap: 16px;
      flex-wrap: wrap; margin: 0 0 14px 0; max-width: 1630px; }
    .ms-tools { display: flex; align-items: center; gap: 22px; flex-wrap: wrap; }
    .ms-tools .ms-card { left: auto; right: 0; }  /* the header's right edge: open the cards to the left */
    .ms-image-top { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; }
    .ms-image-top > * { min-width: 0; }
    .ms-tab-row { display: flex; flex-direction: column; gap: 12px; }
    .ms-image-part, .ms-review { width: 100%; max-width: 800px; min-width: 0; }
    @media (min-width: 1280px) {
      .ms-tab-row { flex-direction: row; align-items: stretch; gap: 22px; }
      .ms-image-part { flex: 1 1 520px; min-width: 320px; }
      /* In medium windows the review column gives up width first, so the image stays large. */
      .ms-review { flex: 0 6 380px; min-width: 300px; max-width: 420px; }
    }
    @media (max-width: 880px) { .ms-image-column { order: -1; } .ms-pinned { position: static; } }
    @media (max-height: 759px) { .ms-pinned { position: static; } }
    </style>"""
    # Live: the microscope as it is now. Results: acquired frames and stacks, never changed by the
    # controls, and the only place to download them.
    # Each tab carries the page styles: tab contents are rendered apart from the page (shadow DOM).
    _live = mo.Html(
        help_css + _css + '<div class="ms-tab-row"><div class="ms-image-part">'
        + f'<div class="ms-pinned"><div class="ms-image-top">{_drag_hint.text}{live_lens.text}</div>'
        + f'{stage_box["view"].text}<div class="ms-notes">{live_notes.text}</div></div>'
        + '</div><div class="ms-review">'
        + with_help("live_thumbnails", thumbnails_box["live"], hints_on).text
        + live_details.text
        + '<div class="ms-display"><div style="font:600 13px sans-serif;color:#374151;margin-bottom:6px">'
        + "Display (changes only how the data are shown)</div>" + display_panel.text + "</div>"
        + live_readout.text
        + "</div></div>"
    )
    _count = len(get_results())
    _results_tab = f"Results ({_count})" if _count else "Results"  # the tab says how many acquisitions it holds
    view_tabs = mo.ui.tabs(
        {"Live": _live, _results_tab: mo.Html(help_css + _css + results_panel.text)},
        value="Live" if view_tab["tab"] == "Live" else _results_tab,
        on_change=lambda tab: view_tab.update(tab=tab.split(" (")[0]),
    )
    mo.Html(
        help_css + _css
        + '<div class="ms-header"><div style="font-size:1.7em;font-weight:600">Microscopy simulator</div>'
        + f'<div class="ms-tools">{with_help("didactic_hints", didactic_hints, hints_on).text}'
        + f'{with_help("report_problem", report_problem, hints_on).text}</div></div>'
        + '<div class="ms-layout" style="display:flex;flex-wrap:wrap;gap:28px;align-items:stretch">'
        + f'<div style="flex:0 0 360px;max-width:360px;align-self:flex-start">{panel.text}</div>'
        + '<div class="ms-image-column" style="flex:1 1 520px;min-width:320px;max-width:1242px">'
        + view_tabs.text + "</div>"
        + "</div>"
    )
    return (view_tabs,)


@app.cell
def _(
    ACQUIRE_PLAN, TIMELAPSE_WARNINGS, TimeLapsePlan, bleaching_on, duration_text, hints_on, interval_text,
    live_setup, live_timelapse, microscope, mo, presets, shutter_open, timelapse_cost, timelapse_frames,
    timelapse_interval_s, timelapse_mode,
):
    # The cost of the planned time-lapse, shown before recording (T1): frames, interval, real-time duration,
    # light, bleaching and dose. `timelapse_blocker`: why Acquire cannot record it (None: it can).
    _acquisitions = live_setup["acquisitions"]
    timelapse_plan = TimeLapsePlan(int(timelapse_frames.value), float(timelapse_interval_s.value))
    planned_timelapse_cost, _rows, _warnings = None, "", []
    _frames = timelapse_plan.n_frames * len(_acquisitions)
    if not _acquisitions:
        _warnings.append(("info", TIMELAPSE_WARNINGS["no_channel"]))
    else:
        _c = planned_timelapse_cost = timelapse_cost(microscope, timelapse_plan, live_setup["schedule"],
                                                     live_setup["cycle_s"], bleach=bleaching_on,
                                                     shutter_open=shutter_open)
        _lamp_only = all(s.transmitted for s in _acquisitions.values())
        _left = " · ".join(f"{dye} {100 * f:.0f} %" for dye, f in _c.fluorescence_remaining.items()) or "-"
        _left += "" if bleaching_on else " (photobleaching off)"
        _left = "unchanged (lamp light does not bleach)" if _lamp_only else _left
        _left = _left if shutter_open else "unchanged (shutter closed: no light on the sample)"
        _rows = (
            f"| Frames | **{_c.n_frames}** x {len(_acquisitions)} channel{'s' if len(_acquisitions) > 1 else ''} |\n"
            f"| Interval | {interval_text(timelapse_plan.interval_s)}"
            + (f" (one image every {_c.interval_s:.2f} s)" if _c.interval_s > timelapse_plan.interval_s else "")
            + f" |\n| Duration | **{duration_text(_c.duration_s)}** in real time (light on {_c.light_on_s:.1f} s) |\n"
            f"| Fluorescence left after | {_left} |\n"
            + ("" if _c.dose_j_per_cm2 is None or _lamp_only else
               f"| Light dose, most exposed live cell | **{_c.dose_j_per_cm2:.1f} J/cm²** |\n")
        )
        if not shutter_open:  # always: otherwise the student records a series of noise by mistake
            _warnings.append(("warn", TIMELAPSE_WARNINGS["shutter_closed"]))
        if _frames > presets.ZSTACK_FRAME_LIMIT:  # always: such a series is not recorded
            _warnings.append(("danger", TIMELAPSE_WARNINGS["frame_limit"].format(
                frames=_frames, limit=presets.ZSTACK_FRAME_LIMIT)))
        elif _frames > presets.ZSTACK_FRAME_WARNING:  # always: browser memory
            _warnings.append(("warn", TIMELAPSE_WARNINGS["too_many_frames"].format(
                frames=_frames, limit=presets.ZSTACK_FRAME_WARNING)))
        if _c.duration_s > 600.0:  # always: the page must stay open that long
            _warnings.append(("warn", TIMELAPSE_WARNINGS["long"].format(duration=duration_text(_c.duration_s))))
        if hints_on and _c.interval_s > timelapse_plan.interval_s:
            _warnings.append(("info", TIMELAPSE_WARNINGS["streaming"].format(cycle_s=_c.interval_s)))
        if hints_on and _c.n_frames > 1 and _c.interval_s < 0.5:
            _warnings.append(("info", TIMELAPSE_WARNINGS["slower"]))
    if not timelapse_mode.value:  # always: otherwise the student gets a frame by mistake
        _warnings.insert(0, ("info", TIMELAPSE_WARNINGS["mode_off"]))
    _table = mo.md("| Planned time-lapse | |\n|---|---|\n" + _rows).text if _rows else ""
    live_timelapse.widget.html = '<div style="font-size:12px">' + _table + "".join(
        mo.callout(mo.md(text), kind=kind).text for kind, text in _warnings) + "</div>"
    timelapse_blocker = ACQUIRE_PLAN["timelapse_refused"] if _frames > presets.ZSTACK_FRAME_LIMIT else None
    return planned_timelapse_cost, timelapse_blocker, timelapse_plan


@app.cell
def _(
    ACQUIRE_PLAN, ZSTACK_COMPUTE_ROW, ZSTACK_WARNINGS, ZSTEP_VERDICTS, ZStackPlan, acquire_status, bleaching_on, get_z_bottom, get_z_top, hints_on,
    live_acquire, live_setup, live_zstack, microscope, mo, presets, shutter_open, stack_cost, zstack_mode,
    zstack_step_um, duration_text, interval_text, planned_timelapse_cost, timelapse_blocker, timelapse_mode,
    timelapse_plan,
):
    # The cost of the planned stack, shown before recording (PROJECT.md §2: time and light dose).
    _bottom_um, _top_um = get_z_bottom(), get_z_top()
    zstack_plan, zstack_cost, _rows, _warnings = None, None, "", []
    if _bottom_um is None or _top_um is None:
        _warnings.append(("info", ZSTACK_WARNINGS["not_set"]))
    elif not live_setup["acquisitions"]:
        _warnings.append(("info", ZSTACK_WARNINGS["no_channel"]))
    else:  # bottom and top in either order
        zstack_plan = ZStackPlan(min(_bottom_um, _top_um), max(_bottom_um, _top_um), float(zstack_step_um.value))
        zstack_cost = stack_cost(microscope, zstack_plan, live_setup["acquisitions"], live_setup["schedule"],
                                 live_setup["cycle_s"], bleach=bleaching_on, shutter_open=shutter_open)
        _c, _frames = zstack_cost, zstack_plan.n_planes * len(live_setup["acquisitions"])
        _left = " · ".join(f"{dye} {100 * f:.0f} %" for dye, f in _c.fluorescence_remaining.items()) or "-"
        _left += "" if bleaching_on else " (photobleaching off)"
        _lamp_only = all(s.transmitted for s in live_setup["acquisitions"].values())
        _left = "unchanged (lamp light does not bleach)" if _lamp_only else _left
        _left = _left if shutter_open else "unchanged (shutter closed: no light on the sample)"
        if not shutter_open:  # always: otherwise the student records a stack of noise by mistake
            _warnings.append(("warn", ZSTACK_WARNINGS["shutter_closed"]))
        # Step and Nyquist step are focus travel; with an index mismatch the sample moves axial_scale x as far.
        _scale = microscope.axial_scale(next(iter(live_setup["acquisitions"].values())))
        _in_sample = "" if abs(_scale - 1.0) < 0.005 else (
            f" (step {zstack_plan.z_step_um * _scale:.2f} and Nyquist {_c.nyquist_step_um * _scale:.2f} µm in the sample)")
        _ratio = zstack_plan.z_step_um / _c.nyquist_step_um  # #152: the chosen step next to the Nyquist step
        _oversampled = _ratio * presets.ZSTACK_OVERSAMPLING_FACTOR < 1.0
        _verdict = (ZSTEP_VERDICTS["coarse"].format(ratio=_ratio) if _c.undersampled else
                    ZSTEP_VERDICTS["fine"].format(ratio=1.0 / _ratio) if _oversampled else ZSTEP_VERDICTS["ok"])
        _rows = (
            f"| Range | {zstack_plan.bottom_um:+.2f} to {zstack_plan.top_um:+.2f} µm, **{_c.n_planes} planes** |\n"
            f"| Time | **{_c.duration_s:.1f} s** (light on {_c.light_on_s:.1f} s) |\n"
            # The recorder (cell below) works ~0.4 s of each 0.5 s timer tick: the wait is ~1.25 x the computing.
            + ("" if _c.compute_s is None else
               ZSTACK_COMPUTE_ROW.format(duration=duration_text(_c.compute_s * 0.5 / 0.4)) + "\n")
            + f"| Fluorescence left after | {_left} |\n"
            + ("" if _c.dose_j_per_cm2 is None or _lamp_only else
               f"| Light dose, most exposed live cell | **{_c.dose_j_per_cm2:.1f} J/cm²** |\n")
            + f"| Z step | **{zstack_plan.z_step_um:.2f} µm**, {_verdict} |\n"
            + f"| Axial Nyquist step | {_c.nyquist_step_um:.2f} µm of focus travel{_in_sample} |\n"
        )
        if _c.lens_touches_coverslip:  # always: it would damage the microscope
            _warnings.append(("danger", ZSTACK_WARNINGS["lens_contact"]))
        if _frames > presets.ZSTACK_FRAME_LIMIT:  # always: such a stack is not recorded
            _warnings.append(("danger", ZSTACK_WARNINGS["frame_limit"].format(
                frames=_frames, limit=presets.ZSTACK_FRAME_LIMIT)))
        elif _frames > presets.ZSTACK_FRAME_WARNING:  # always: it decides how long the student waits
            _warnings.append(("warn", ZSTACK_WARNINGS["too_many_frames"].format(
                frames=_frames, limit=presets.ZSTACK_FRAME_WARNING)))
        if hints_on and _c.undersampled:
            _warnings.append(("warn", ZSTACK_WARNINGS["undersampled"].format(
                step_um=zstack_plan.z_step_um, nyquist_um=_c.nyquist_step_um)))
        elif hints_on and _oversampled:
            _warnings.append(("info", ZSTACK_WARNINGS["oversampled"].format(
                step_um=zstack_plan.z_step_um, nyquist_um=_c.nyquist_step_um)))
    if zstack_plan is not None and not zstack_mode.value:  # always: otherwise the student gets a frame by mistake
        _warnings.insert(0, ("info", ZSTACK_WARNINGS["mode_off"]))
    _set = " · ".join(f"{name}: **{'not set' if z is None else f'{z:+.2f} µm'}**"
                      for name, z in (("Bottom", _bottom_um), ("Top", _top_um)))
    _table = mo.md(_set).text + (mo.md("| Planned stack | |\n|---|---|\n" + _rows).text if _rows else "")
    live_zstack.widget.html = '<div style="font-size:12px">' + _table + "".join(
        mo.callout(mo.md(text), kind=kind).text for kind, text in _warnings) + "</div>"

    # The line under Acquire (always shown): what a click records now, or why it cannot (acquire_blocker).
    _acquisitions = live_setup["acquisitions"]
    _n_channels = len(_acquisitions)
    acquire_blocker = None
    if not _acquisitions:
        acquire_blocker = ACQUIRE_PLAN["no_channel"]
    elif zstack_mode.value and timelapse_mode.value:
        acquire_blocker = ACQUIRE_PLAN["both_modes"]
    elif timelapse_mode.value:
        acquire_blocker = timelapse_blocker
    elif zstack_mode.value and zstack_plan is None:
        acquire_blocker = ACQUIRE_PLAN["zstack_not_set"]
    elif zstack_mode.value and (zstack_cost.lens_touches_coverslip
                                or zstack_plan.n_planes * _n_channels > presets.ZSTACK_FRAME_LIMIT):
        acquire_blocker = ACQUIRE_PLAN["zstack_refused"]
    if acquire_blocker is not None:
        _plan = acquire_blocker
    elif timelapse_mode.value:
        _plan = ACQUIRE_PLAN["timelapse"].format(
            frames=timelapse_plan.n_frames, channels=f"{_n_channels} channel{'s' if _n_channels > 1 else ''}",
            interval=(interval_text(timelapse_plan.interval_s)
                      if timelapse_plan.interval_s >= planned_timelapse_cost.interval_s
                      else f"{planned_timelapse_cost.interval_s:.2f} s (as fast as possible)"),
            duration=duration_text(planned_timelapse_cost.duration_s))
    elif zstack_mode.value:
        _plan = ACQUIRE_PLAN["zstack"].format(planes=zstack_plan.n_planes, time_s=zstack_cost.duration_s,
                                              channels=f"{_n_channels} channel{'s' if _n_channels > 1 else ''}")
    else:
        _first = next(iter(_acquisitions.values()))
        _channels = (" · ".join(_acquisitions) if live_setup["multi_channel"] else
                     "transmitted light" if _first.transmitted else _first.filter_cube_name.split(" (")[0])
        _plan = ACQUIRE_PLAN["frame"].format(channels=_channels, time_s=live_setup["cycle_s"])
    if acquire_blocker is None and not shutter_open:
        _plan += ACQUIRE_PLAN["dark"]
    _plan_html = mo.md(_plan).text
    if _plan_html != acquire_status["plan"]:  # the setup changed: the last click's outcome is old news,
        # unless the change came with it (a cancelled stack closes the shutter: the note must stay)
        acquire_status.update(plan=_plan_html, feedback=acquire_status["feedback"] if acquire_status["sticky"] else "",
                              sticky=False)
    live_acquire.widget.html = acquire_status["plan"] + acquire_status["feedback"]
    return acquire_blocker, zstack_cost, zstack_plan


@app.cell
def _(
    ACQUIRE_PLAN, SnapshotContext, acquire_clicks, acquire_status, auto_contrast_limits, datetime, live_acquire,
    live_clock, microscope, mo, presets, set_shutter_event, set_results, set_tab_switch, snapshot_metadata,
    stacks_to_keep, time, view_tab, interval_text,
):
    def save_acquisition(stack, job):
        """Put a finished frame, stack or time-lapse in the Results tab (the newest that fit its limits).
        After a stack or time-lapse live view stops and the Results tab opens; after a frame live view goes
        on and the line under Acquire says where the frame went. `job`: the setup as of the click (acquire
        cell); `stack`: a zstack.ZStack (a frame is a one-plane stack) or a timelapse.TimeLapse."""
        setup, kind, plan = job["setup"], job["kind"], job["plan"]
        is_stack = kind != "frame"  # a stack or a time-lapse: live view stops afterwards
        acquisitions = setup["acquisitions"]
        first = next(iter(acquisitions.values()))
        counter = {"frame": "frames", "zstack": "stacks", "timelapse": "timelapses"}[kind]
        acquire_clicks[counter] += 1
        number = acquire_clicks[counter]
        detail = (f" · {plan.n_planes} planes" if kind == "zstack" else
                  f" · {len(stack.times_s)} frames every {interval_text(stack.interval_s) if stack.interval_s >= 1 else f'{stack.interval_s:.2g} s'}"
                  if kind == "timelapse" else "")
        channels = ("/".join(acquisitions) if setup["multi_channel"]
                    else "Transmitted" if first.transmitted else first.filter_cube_name.split(" (")[0])
        now = datetime.datetime.now()
        record = {
            **setup, "kind": kind, "stack": stack,
            "compute_s": time.perf_counter() - job["t0"], "cost": job["cost"],
            "bleaching_on": job["bleaching_on"], "time": now.strftime("%H:%M:%S"),
            "remaining_after": {k: v for s in acquisitions.values()
                                for k, v in microscope.fluorescence_remaining(s).items()},
            "title": (f"{ {'frame': 'Frame', 'zstack': 'Z-stack', 'timelapse': 'Time-lapse'}[kind]} {number} · "
                      f"{first.specimen_name.split(' (')[0]} · {first.objective_name.split(' /')[0]} · {channels}"
                      + detail
                      + ("" if job["shutter_open"] else " · shutter closed (dark frames)")),
        }
        if not is_stack:  # a frame's settings and readouts as of now (dye left, photons, dose), for its download
            frames = {name: planes[0] for name, planes in stack.frames_adu.items()}
            context = SnapshotContext(
                created=now.isoformat(timespec="seconds"), multi_channel=setup["multi_channel"],
                excitation_mode=setup["excitation_mode"], time_per_image_s=setup["cycle_s"],
                shutter_open=job["shutter_open"], photobleaching_on=job["bleaching_on"],
                phototoxicity=(microscope.phototoxicity_status(setup["schedule"])
                               if job["shutter_open"] and setup["schedule"] else None),
            )
            record["metadata"] = snapshot_metadata(
                microscope, acquisitions, frames, {n: auto_contrast_limits(f) for n, f in frames.items()}, context)

        def keep_newest(results):
            """The newest acquisitions that fit the Results tab's count and memory limits (zstack.stacks_to_keep)."""
            results = results + [record]
            kept = stacks_to_keep([r["stack"] for r in results], presets.RESULTS_KEPT, presets.RESULTS_MEMORY_MB)
            record["dropped_for_memory"] = len(results) - kept
            return results[-kept:]
        set_results(keep_newest)
        if is_stack:
            set_shutter_event(lambda e: ("closed", e[1] + 1))  # closes the shutter: live view stops
            view_tab["tab"] = "Results"
            set_tab_switch(lambda n: n + 1)  # rebuild the page with the Results tab open
        else:  # live view goes on; the line under Acquire says where the frame went
            acquire_status["feedback"] = mo.callout(
                mo.md(ACQUIRE_PLAN["saved_frame"].format(number=number)), kind="success").text
            live_acquire.widget.html = acquire_status["plan"] + acquire_status["feedback"]
        live_clock["t"] = time.monotonic()  # the acquisition's sample time was already counted by the recorder
    return (save_acquisition,)


@app.cell
def _(
    ACQUIRE_PLAN, ZStackRecorder, acquire_blocker, acquire_button, acquire_cancel, acquire_clicks, acquire_job,
    acquire_status, bleaching_on, frame_plan, live_acquire, live_clock, live_setup, microscope, mo, record_frame,
    save_acquisition, shutter_open, stack_cost, time, zstack_cost, zstack_mode, zstack_plan,
    TimeLapseRecorder, planned_timelapse_cost, timelapse_mode, timelapse_plan,
):
    # Acquires once per click of Acquire (the counter is ahead of the clicks handled): one frame of
    # every active channel, or the planned stack with "Acquire as Z-stack" on. Every acquisition goes
    # to the Results tab. Nothing is acquired when the line under the button gives a reason
    # (acquire_blocker: no channel on, no stack range, lens contact, too many frames), or while a
    # stack is still being recorded. A frame is recorded at once; a stack only starts here and is
    # recorded in slices by the cell below (Phase 1 step 3), so Cancel and the page stay responsive.
    _clicked = acquire_button.value > acquire_clicks["handled"]
    acquire_clicks["handled"] = acquire_button.value
    _refusal = (ACQUIRE_PLAN["busy"] if acquire_job["recorder"] is not None
                else ACQUIRE_PLAN["refused"] if acquire_blocker is not None else None)
    if _clicked and _refusal is not None:
        acquire_status["feedback"] = mo.callout(mo.md(_refusal), kind="warn").text
        live_acquire.widget.html = acquire_status["plan"] + acquire_status["feedback"]
    elif _clicked:
        _acquisitions = live_setup["acquisitions"]
        _kind = "timelapse" if timelapse_mode.value else "zstack" if zstack_mode.value else "frame"
        _plan = {"zstack": zstack_plan, "timelapse": timelapse_plan}.get(_kind) or frame_plan(
            next(iter(_acquisitions.values())).focus_um)
        _cost = {"zstack": zstack_cost, "timelapse": planned_timelapse_cost}.get(_kind) or stack_cost(
            microscope, _plan, _acquisitions, live_setup["schedule"], live_setup["cycle_s"],
            bleach=bleaching_on, shutter_open=shutter_open)
        _job = {"setup": live_setup, "kind": _kind, "plan": _plan, "cost": _cost,
                "bleaching_on": bleaching_on, "shutter_open": shutter_open, "t0": time.perf_counter()}
        if _kind == "timelapse":  # recorded in real time by the cell below
            acquire_job.update(job=_job, cancels=acquire_cancel.widget.clicks, recorder=TimeLapseRecorder(
                microscope, _plan, _acquisitions, live_setup["schedule"], live_setup["cycle_s"],
                bleach=bleaching_on, shutter_open=shutter_open), shown=0)
            acquire_cancel.widget.shown = True
            acquire_status["feedback"] = mo.md(ACQUIRE_PLAN["recording_timelapse"].format(
                done=0, total=_plan.n_frames, next="", left="")).text
            live_acquire.widget.html = acquire_status["plan"] + acquire_status["feedback"]
            live_clock["t"] = time.monotonic()
        elif _kind == "zstack":
            acquire_job.update(job=_job, cancels=acquire_cancel.widget.clicks, recorder=ZStackRecorder(
                microscope, _plan, _acquisitions, live_setup["schedule"], live_setup["cycle_s"],
                bleach=bleaching_on, shutter_open=shutter_open))
            acquire_cancel.widget.shown = True
            acquire_status["feedback"] = mo.md(ACQUIRE_PLAN["recording"].format(
                done=0, total=_plan.n_planes, left="")).text
            live_acquire.widget.html = acquire_status["plan"] + acquire_status["feedback"]
            live_clock["t"] = time.monotonic()
        else:
            with mo.status.spinner(title="Acquiring frame"):
                _stack = record_frame(microscope, _acquisitions, live_setup["schedule"], live_setup["cycle_s"],
                                      bleach=bleaching_on, shutter_open=shutter_open)
            save_acquisition(_stack, _job)
    return


@app.cell
def _(
    ACQUIRE_PLAN, acquire_cancel, acquire_job, acquire_status, idle_timer, live_acquire, live_clock, mo,
    save_acquisition, set_shutter_event, time, duration_text, set_bleach_version,
):
    # Records the running Z-stack or time-lapse in slices: one of ~0.4 s per timer tick (twice a second),
    # so clicks (Cancel, tabs, controls) get through between slices; the line under Acquire shows the
    # progress. Cancel drops a stack (nothing goes to Results); a time-lapse keeps the frames recorded so
    # far. The light already given stays, and the shutter closes as after a finished acquisition. Re-runs
    # on a Cancel click too, which then acts at once. A time-lapse waits for each frame's real time
    # (timelapse.TimeLapseRecorder); each new frame is shown in the live image (the image cell).
    idle_timer.value  # dependency only
    _recorder = acquire_job["recorder"]
    _series = _recorder is not None and hasattr(_recorder, "frames_done")
    if _series and acquire_cancel.widget.clicks <= acquire_job["cancels"]:
        _finished = _recorder.step(time_budget_ms=400.0)
        if _recorder.frames_done > acquire_job.get("shown", 0) and not _finished:
            acquire_job["shown"] = _recorder.frames_done
            set_bleach_version(lambda v: v + 1)  # the live image shows the new frame
        if _finished:
            _job = acquire_job["job"]
            acquire_job.update(recorder=None, job=None)
            acquire_cancel.widget.shown = False
            acquire_status["feedback"] = ""
            save_acquisition(_recorder.result(), _job)
        else:
            _total, _due_s, _left_s = _recorder.plan.n_frames, _recorder.due_in_s(), _recorder.seconds_left()
            acquire_status["feedback"] = mo.md(ACQUIRE_PLAN["recording_timelapse"].format(
                done=_recorder.frames_done, total=_total,
                next=ACQUIRE_PLAN["next_frame"].format(time_s=_due_s) if _due_s >= 1.0 else "",
                left="" if _left_s is None else ACQUIRE_PLAN["time_left_long"].format(
                    duration=duration_text(_left_s)))).text
            live_acquire.widget.html = acquire_status["plan"] + acquire_status["feedback"]
        live_clock["t"] = time.monotonic()  # the recorder runs the sample's clock itself
    elif _series:  # stopped: the frames so far go to Results
        _job, _done, _total = acquire_job["job"], _recorder.frames_done, _recorder.plan.n_frames
        acquire_job.update(recorder=None, job=None)
        acquire_cancel.widget.shown = False
        if _done:
            save_acquisition(_recorder.result(stopped=True), _job)
            _text = ACQUIRE_PLAN["stopped"].format(done=_done, total=_total)
        else:
            set_shutter_event(lambda e: ("closed", e[1] + 1))
            _text = ACQUIRE_PLAN["stopped_empty"]
        acquire_status["feedback"] = mo.callout(mo.md(_text), kind="warn").text
        acquire_status["sticky"] = True  # survives the plan change of the closing shutter
        live_acquire.widget.html = acquire_status["plan"] + acquire_status["feedback"]
        live_clock["t"] = time.monotonic()
    elif _recorder is not None:
        _total = _recorder.plan.n_planes
        if acquire_cancel.widget.clicks > acquire_job["cancels"]:
            _recorder.cancel()  # frees the images summed for the stack
            acquire_job.update(recorder=None, job=None)
            acquire_cancel.widget.shown = False
            acquire_status["feedback"] = mo.callout(mo.md(ACQUIRE_PLAN["cancelled"].format(
                done=_recorder.planes_done, total=_total)), kind="warn").text
            acquire_status["sticky"] = True  # survives the plan change of the closing shutter
            live_acquire.widget.html = acquire_status["plan"] + acquire_status["feedback"]
            set_shutter_event(lambda e: ("closed", e[1] + 1))
        elif _recorder.step(time_budget_ms=400.0):
            _job = acquire_job["job"]
            acquire_job.update(recorder=None, job=None)
            acquire_cancel.widget.shown = False
            acquire_status["feedback"] = ""
            save_acquisition(_recorder.result(), _job)
        else:
            _left_s = _recorder.seconds_left()
            _left = "" if _left_s is None else ACQUIRE_PLAN["time_left"].format(time_s=_left_s)
            acquire_status["feedback"] = mo.md(
                ACQUIRE_PLAN["computing"].format(first=_recorder.summing_planes[0], last=_recorder.summing_planes[1],
                                                 total=_total, percent=100.0 * _recorder.fraction_done(), left=_left)
                if _recorder.computing else
                ACQUIRE_PLAN["recording"].format(done=_recorder.planes_done, total=_total, left=_left)).text
            live_acquire.widget.html = acquire_status["plan"] + acquire_status["feedback"]
        live_clock["t"] = time.monotonic()  # the recorder runs the sample's clock itself
    return


@app.cell
def _(idle_timer, mo):
    mo.Html(f'<div style="display:none">{idle_timer.text}</div>')
    return


@app.cell
def _(live_timer, microscope, mo, settings, shutter_open):
    _moving = shutter_open and microscope.mrna_simulation(settings.specimen_name) is not None
    mo.Html(f'<div style="display:none">{live_timer.text if _moving else ""}</div>')
    return


@app.cell
def _(acquire_job, live_clock, live_timer, microscope, set_bleach_version, settings, shutter_open, stage_view, time):
    # A sample that moves by itself (single mRNAs, N1) gets a new live frame on every tick of the live
    # timer (4 per s) while the shutter is open: the spots move on the sample's clock. Not while the
    # stage is dragged (its own frames) or a Z-stack is recorded. Marimo merges ticks that arrive while
    # Python is busy, so a slow computer gets fewer frames, not a queue of them. Right after a frame the
    # student asked for (a focus step, a slider), one tick is left out: a tick that waited behind that
    # frame would start the next one at once, and the student's next click would wait for both (~1 s).
    _tick = live_clock.setdefault("live_tick", live_timer.value) != live_timer.value
    live_clock["live_tick"] = live_timer.value
    _moving = shutter_open and microscope.mrna_simulation(settings.specimen_name) is not None
    _after_click = (not live_clock.get("live_frame", True)
                    and time.monotonic() - live_clock.get("frame_done", 0.0) < 0.25)
    if (_tick and _moving and not _after_click and not stage_view.widget.dragging
            and acquire_job["recorder"] is None):
        live_clock["live_request"] = True
        set_bleach_version(lambda v: v + 1)  # a new live frame: the mRNAs have moved
    return


@app.cell
def _(
    acquire_job, acquisitions, bleaching_on, display_limits, idle_timer, light_schedule, live_clock, microscope,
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
    #   the remaining optics and precompute nearby focus positions for every channel;
    #   then the diffraction integrals of the lenses the student may pick next (U12),
    #   then the coverslip optics of the next thick specimen in the menu.
    # Optics and prefetch run on timer ticks only: a run after a new frame (a focus step, a slider)
    # does only the light dose, so the next click is not queued behind a 0.4 s slice (a deep focus
    # walk blocked ~1 s per key press, 0.4 s of it this slice); the next tick comes <= 0.5 s later.
    # While the stage is being dragged, only the light dose is kept: optics
    # for positions the stage is just passing through would be wasted work
    # that delays the next frame. While a Z-stack is recorded (the cell above), nothing here runs:
    # the recorder gives the light and runs the sample's clock, and it gets the whole slice.
    # A sample that moves by itself (single mRNAs, N1) gets its live frames from the live timer (the cell
    # above). Then the focus prefetch waits (it would delay those frames by its slice); the exact optics
    # behind a preview are still built.
    idle_timer.value, display_limits  # dependencies only
    _now_s = time.monotonic()
    _elapsed_s = 0.0 if live_clock["t"] is None else _now_s - live_clock["t"]
    live_clock["t"] = _now_s
    _recording = acquire_job["recorder"] is not None
    _tick = idle_timer.value != live_clock["tick"]
    live_clock["tick"] = idle_timer.value
    if not _tick:
        live_clock["frame_done"] = _now_s  # this run follows a new frame (or a change)
    if _recording:
        pass
    elif shutter_open and light_schedule:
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
    if not _recording and microscope.update_stress(settings.specimen_name):
        set_bleach_version(lambda v: v + 1)
    _moving = shutter_open and microscope.mrna_simulation(settings.specimen_name) is not None
    if stage_dragging or _recording or not _tick:
        pass
    elif preview_reasons:
        _waiting = [acquisitions[name] for name in preview_reasons]
        microscope.build_optics(_waiting, time_budget_ms=_SLICE_MS)
        if any(microscope.frame_ready(_s) for _s in _waiting):
            set_optics_version(lambda v: v + 1)
    elif _moving:
        pass
    else:
        # Cell textures first get half of each slice (once per specimen, a few seconds).
        _textures_done = microscope.prepare_textures(settings.specimen_name, time_budget_ms=_SLICE_MS / 2)
        _budget_ms = _SLICE_MS / (1 if _textures_done else 2)
        _start_s = time.monotonic()
        _view_done = True
        for _s in acquisitions.values():
            if not microscope.prefetch(_s, time_budget_ms=_budget_ms / len(acquisitions)):
                _view_done = False
                break
        _left_ms = _budget_ms - (time.monotonic() - _start_s) * 1000.0
        if _view_done and _textures_done and _left_ms > 20.0:
            _first = next(iter(acquisitions.values()))
            _start_s = time.monotonic()
            if microscope.prefetch_optics(_first, time_budget_ms=_left_ms):
                # Then the coverslip optics of the next thick specimen in the menu.
                _left_ms -= (time.monotonic() - _start_s) * 1000.0
                if _left_ms > 20.0:
                    microscope.prefetch_thick_optics(_first, time_budget_ms=_left_ms)
    return


if __name__ == "__main__":
    app.run()
