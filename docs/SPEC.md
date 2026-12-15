# Project Specification: Educational Widefield Light Microscopy Simulator

## 1. Mission & Educational Philosophy
Build an interactive, browser-based widefield light microscopy simulator in Python for beginners learning optical microscopy. Students often treat a microscope like a simple digital camera. This simulator teaches them the **physical trade-offs, hardware limits, and real-world imaging consequences** of light and lenses through hands-on experimentation.

## 2. Core Microscope Controls & Optical Physics to Simulate
Implement a modular Python physics engine (`src/microscope_sim/`) that generates synthetic 3D specimens and accurately models:

1. **Focus ($Z$-Position) & Widefield Out-of-Focus Blur:**
   - Coarse and fine focus sliders (`z_position_um`).
   - Realistic widefield Point Spread Function (PSF) convolution where thick 3D samples exhibit strong out-of-focus haze above and below the focal plane.
   - Depth of field (DOF) scaling dynamically with objective Numerical Aperture (NA).

2. **Objectives, Magnification & Hardware Constraints:**
   - Multiple selectable objectives (e.g., 10x/0.3 NA dry, 40x/0.75 NA dry, 63x/1.4 NA oil immersion) with dynamic field-of-view (FOV) scaling and live $\mu\text{m}$ scale bars.
   - Link each objective to real optical resolution ($d = 0.61\lambda / \text{NA}$) and epi-fluorescence light-gathering efficiency ($\propto \text{NA}^4$).
   - **Immersion Media:** High-NA oil/water objectives require applying the matching immersion medium; forgetting to apply oil must simulate severe spherical aberration, dimness, and loss of resolution.
   - **Parfocality & Working Distance:** Approximate parfocality when switching objectives, plus warnings/limits if coarse focusing drives a short-working-distance lens into the coverslip.

3. **Illumination & Contrast Modes:**
   - **Transmitted Light:** Brightfield plus Phase Contrast or DIC so students can locate transparent, unstained specimens before turning on fluorescence, along with a condenser aperture control showing the contrast-vs.-resolution trade-off.
   - **Fluorescence Excitation:** Multiple selectable laser/LED lines (e.g., 405 nm, 488 nm, 561 nm, 640 nm) matched to specific fluorophore excitation/emission spectra.

4. **Single & Multi-Channel Acquisition:**
   - Support single-channel and multi-channel imaging with realistic false-color overlays.
   - Model **spectral bleed-through (crosstalk)** when excitation power is excessive or emission filters overlap, contrasting simultaneous vs. sequential channel acquisition.

5. **Illumination Power, Exposure Time & Camera Detector Physics:**
   - Independent sliders for laser/LED power (`laser_power_mw`) and camera exposure (`exposure_ms`).
   - **Noise & SNR:** Model Poisson photon shot noise and camera read noise so low-signal images appear grainy.
   - **Photobleaching & Phototoxicity:** High light doses must visibly decay fluorophore intensity over repeated exposures/$Z$-stacks and trigger stress phenotypes in live samples (mitochondrial fragmentation, then membrane blebbing), with damage depending on light dose and wavelength (violet/blue far more harmful than red).
   - **Detector Controls & Display:** Include 1x1 vs. 2x2 binning, raw 16-bit intensity vs. display contrast stretching, and a **Hi/Lo saturation LUT** highlighting clipped pixels in red.

6. **$Z$-Stack Acquisition:**
   - Automated volumetric stepping across a user-defined $Z$-range and step size (`z_step_um`), reflecting cumulative photobleaching and Nyquist $Z$-sampling considerations.
   - Show the cost of a stack before recording it: acquisition time and light dose (bleaching, and phototoxicity in live cells).
   - One **Acquire** button records either a single (multi-channel) frame or, with "Acquire as Z-stack" on, the planned stack; a line under it says what it will record or why it cannot.
   - Inspect recorded stacks with a plane browser, a **maximum intensity projection (MIP)**, and an **XZ side view** that reveals the elongated widefield PSF and out-of-focus blur.

7. **Synthetic Specimens, Navigation & Guided Pedagogy:**
   - Library of procedural 3D specimens (e.g., mammalian cultured cells, *C. elegans*, zebrafish embryos, *Arabidopsis*) with realistic stainings (e.g., DAPI, GFP/Alexa 488, mCherry/Alexa 568, MitoTracker) and tissue autofluorescence (e.g., gut granules, yolk, chlorophyll).
   - XY stage navigation paired with a low-magnification **slide mini-map** so students do not get lost at high magnification.
   - Guided challenge presets (e.g., *"Image a 3-color sample without bleed-through or saturation"*, *"Find the mitotic spindle without bleaching it"*).

8. **Planned extensions (proposed 2026-12-15, see [IDEAS_2026-12.md](IDEAS_2026-12.md)):**
   - Time-lapse acquisition, needed to show motion, bleaching and phototoxicity over time.
   - A live-cell specimen with single MS2-labelled mRNAs (MCP-GFP): diffusion in 3D, a bursting transcription site, nuclear background; teaches motion blur vs. exposure and signal vs. background.
   - A laser-scanning confocal (pinhole in Airy units, PMT / GaAsP detectors, scan time, pinhole light loss) and a spinning-disk confocal (fixed pinholes, crosstalk, camera speed), so students compare optical sectioning with widefield on the same specimens.
   - A microscope choice when the app starts (one app with lazy-loaded microscopes).
   - A **Report a problem** button that prepares a GitHub issue (or a copyable report) with the app version, settings and last error; no access token in the page.

## 3. Ease of Use, Didactic UI & Zero-Friction Student Deployment
- **Didactic Hover Info Windows (Rich Tooltips):**
  - Every button, slider, dropdown, and toggle in the UI must display a clean, readable **didactic hover info card/tooltip** when the student hovers their mouse over it.
  - Each tooltip should concisely explain: **(1) What this control does physically**, **(2) How it alters image appearance**, and **(3) Key trade-offs or common beginner pitfalls** (e.g., hovering over *Exposure Time* explains photon accumulation vs. photobleaching and saturation; hovering over *63x Oil* explains NA light-gathering vs. shallow depth of field and immersion oil requirement).
  - Store all tooltip copy in a centralized, easy-to-edit dictionary/module (e.g., `src/microscope_sim/didactic_help.py`) so educators can refine explanations without touching UI layout code.
  - Include a **"Didactic Hints: On / Off"** toggle (in the Settings tab) so instructors can disable explanatory hover hints during practical assessments or quizzes.
- **Control Layout (progressive disclosure, like ZEN's workflow tabs and "Show All"):**
  - An always-visible strip (focus, shutter, light path) above workflow tabs: **Settings** (specimen, photobleaching, hints, Show all), **Objective**, **Light**, **Camera**, **$Z$-stack**. The image, histogram and time/dose readouts stay in view next to them.
  - A **"Show all"** switch (off by default) reveals advanced settings (excitation mode, condenser aperture, binning). A hidden setting that was changed still applies and is named in a note.
  - Controls of the inactive mode are hidden; a control that cannot be used for a physical reason is greyed out with that reason underneath (e.g. immersion medium for a long-working-distance lens).
- **Zero Installation for Students:** Students must be able to open the simulator via a simple web URL on any laptop without installing Python, Conda, or dependencies.
- **Architecture for WebAssembly / Static Hosting:** Build the UI using **Marimo** (`html-wasm` exportable) and keep dependencies strictly Pyodide/WebAssembly-compatible (`numpy`, `scipy`, `pillow`, `marimo`) so the entire app can run client-side in the browser on GitHub Pages with zero server bottlenecks during class.
- **Fast Real-Time Interaction:** Precompute/cache 3D specimen ground-truth volumes (`512 x 512` XY grid) when a sample is selected; compute 2D focal slices, PSF blur, and detector noise on the fly so slider updates feel instantaneous (< 100 ms).
- **Lab Submission Export:** Every acquisition (frame or $Z$-stack) goes to the **Results** tab, where students inspect it and choose what to download: PNG as shown, raw 16-bit TIFFs and the exact microscope settings (JSON and CSV), for LMS (Canvas/Moodle) lab assignments. There is no download in the live view.

## 4. Execution Instructions for Claude Code
1. First, ensure `CLAUDE.md` and `README.md` reflect these specifications and architectural rules (strict separation between `src/microscope_sim/` physics engine, `didactic_help.py` educational text, and UI; explicit physical units in variable names; typed dataclasses; deterministic RNG seeds; and `pytest` invariants).
2. Propose a phased implementation plan broken into small, testable milestones.
3. Wait for my approval before writing code, and build one feature branch at a time with `pytest` verification at every step.
