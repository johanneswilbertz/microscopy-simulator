# Widefield Light Microscopy Simulator

An interactive, browser-based simulator of a modern widefield light microscope, built for teaching. Students open it from a web link and need to install nothing.

**Try it:** https://johanneswilbertz.github.io/microscopy-simulator/ (the first start takes about half a minute while Python loads into the browser).

> **Status:** early development. The features below are the planned scope; see the [Roadmap](#project-roadmap) for progress. The full specification is in [docs/SPEC.md](docs/SPEC.md).

---

## Project Overview & Educational Goals

Beginners often treat a microscope like a simple digital camera. This simulator produces physically grounded synthetic images of 3D specimens, so students can learn by experimenting, safely and without booking time on a real instrument. Every choice they make has a visible consequence in the image.

The simulator aims to teach:

- **Physical principles:** diffraction, the point spread function (PSF), numerical aperture, resolution, and why widefield images of thick samples contain out-of-focus haze.
- **Practical settings:** focusing, choosing an objective and immersion medium, locating cells in transmitted light, selecting excitation lines and filters, and setting light power and exposure time.
- **Optical trade-offs:** resolution vs. field of view, signal vs. photobleaching and phototoxicity, speed vs. signal-to-noise ratio, and sequential vs. simultaneous multi-channel imaging.

**Built-in teaching aids:**

- Every control has a hover info card explaining what it does physically, how it changes the image, and common beginner pitfalls.
- Instructors can switch these hints off for practical assessments with a **"Didactic Hints: On / Off"** toggle.
- **Guided challenges** set concrete goals, such as *"Image a 3-color sample without bleed-through or saturation"* or *"Find the mitotic spindle without bleaching it"*.

---

## Simulated Microscope Parameters

### Focus ($Z$-position) & Out-of-Focus Blur

- Coarse and fine focus controls (`z_position_um`) move the focal plane through the specimen.
- A realistic widefield 3D PSF blurs light from above and below the focal plane into the image, so thick samples look hazy.
  - The PSF uses scalar Debye diffraction theory, which stays accurate at high NA without the low-NA (paraxial) shortcut.
  - It ignores polarization (it is not a vectorial model), so at NA 1.4 the focal spot comes out roughly 5–10% narrower than real.
  - Light is conserved exactly at every focus position, and each camera pixel collects all the light falling on its area.
- An optional **deconvolution / clearing** toggle compares raw and processed widefield data.
- The depth of field scales with the objective's NA, the wavelength, and the immersion medium.

### Objectives, Magnification & Hardware Constraints

| Objective | Immersion | Typical NA |
|-----------|-----------|------------|
| 10x       | Dry (air, $n = 1.00$)   | 0.30 |
| 40x       | Dry (air, $n = 1.00$)   | 0.75 |
| 63x       | Oil ($n \approx 1.518$) | 1.40 |
| 100x      | Oil ($n \approx 1.518$) | 1.40–1.45 |

Each objective is linked to:

- **Numerical aperture (NA):** $\text{NA} = n \sin\theta$.
- **Lateral resolution limit (Rayleigh criterion):** $d = 0.61\lambda / \text{NA}$.
- **Light-gathering efficiency:** epifluorescence brightness scales as $\text{NA}^4$ (more precisely $\text{NA}^4 / M^2$ per image area).
- **Field of view** that shrinks with magnification, with a live µm scale bar.
- **Immersion media:** forgetting the oil on an oil objective produces severe spherical aberration, a dim image, and lost resolution.
- **Parfocality & working distance:** focus is approximately kept when switching objectives, and the simulator warns you before a short-working-distance lens hits the coverslip.

### Illumination & Contrast Modes

- **Transmitted light:** brightfield, phase contrast, and DIC for finding transparent, unstained specimens before switching on fluorescence. A **condenser aperture** control shows the contrast-vs.-resolution trade-off.
- **Fluorescence excitation:** laser/LED lines at **405, 488, 561, and 640 nm**, matched to fluorophore excitation and emission spectra and to filter sets.

### Single & Multi-Channel Acquisition

- Single-channel and multi-channel imaging with false-color overlays.
- **Sequential** acquisition (one line at a time) compared with **simultaneous** acquisition (all lines at once).
- Realistic **spectral bleed-through (crosstalk)** from overlapping emission filters or excessive excitation power.

### Illumination Power, Exposure Time & Camera Physics

- Independent controls for light source power (`laser_power_mw`) and camera exposure (`exposure_ms`).
- **Noise & SNR:** Poisson photon shot noise and camera read noise make low-signal images look grainy.
- **Photobleaching & phototoxicity:** fluorescence fades with cumulative light dose across exposures and $Z$-stacks, and live samples show stress phenotypes such as cell rounding and blebbing.
- **Detector controls:** 1x1 vs. 2x2 binning, raw 16-bit intensities vs. display contrast stretching, and a **Hi/Lo saturation LUT** that marks clipped pixels in red.

### $Z$-Stack Acquisition

- Automated volumetric stepping over a user-defined $Z$-range and step size (`z_step_um`).
- Cumulative photobleaching through the stack, with guidance on Nyquist sampling in $Z$.

### Stage Navigation & Export

- XY stage navigation with a low-magnification **slide mini-map**, so students don't get lost at high magnification.
- A **Download Snapshot + Metadata (PNG/JSON)** button exports the image together with the exact microscope settings for lab assignments on an LMS (Canvas, Moodle).

---

## Model Organisms & Stainings

### Planned procedural 3D specimens

- **Mammalian cultured cells:** flat adherent cells of varied size and orientation at about 50% confluency, so every field of view contains many cells. Each cell has a nucleus, cytoplasm, and vesicles; mitochondria and cytoskeleton are planned.
- ***C. elegans*:** a thin, transparent whole organism with autofluorescent gut granules.
- **Zebrafish embryos:** thick tissue with autofluorescent yolk, where out-of-focus blur dominates.
- ***Arabidopsis*:** plant tissue (e.g. root tip or leaf) with cell walls and chlorophyll autofluorescence.

Animal and plant tissue specimens fully cover the field of view at every magnification, as they would on a real slide.

### Planned labels

| Label | Target | Excitation line |
|-------|--------|-----------------|
| DAPI / Hoechst        | DNA (nuclei)  | 405 nm |
| GFP / Alexa Fluor 488 | Proteins / antibodies | 488 nm |
| mCherry / Alexa Fluor 568 | Proteins / antibodies | 561 nm |
| MitoTracker (red / deep red variants) | Mitochondria | 561 / 640 nm |

---

## Architecture & Tech Stack

The project is split into three layers. Lower layers never depend on higher ones:

```
            UI  (app/, Marimo → WebAssembly → GitHub Pages)
            controls, image display, tooltips; no physics
                 │                          │
                 ▼                          ▼
  Physics engine                  Educational text
  (src/microscope_sim/)           (src/microscope_sim/didactic_help.py)
  NumPy / SciPy, no UI imports    tooltip & hint copy as plain data
  • presets.py
  • optics, 3D PSF, image formation
  • procedural 3D specimens
  • detector, noise, photobleaching
  • export (PNG + JSON metadata)
```

- **Runtime packages:** only `numpy`, `scipy`, `pillow`, `marimo`, and `anywidget` (mouse interaction), all of which run in the browser through Pyodide/WebAssembly.
- **Zero-install deployment:** the Marimo app is exported as static HTML/WebAssembly and hosted on GitHub Pages, so no server is involved and the whole class can use it at once.
- **Performance:** a `512 × 512` XY grid. The 3D specimen is computed once when the sample changes. Focal slices, blur, and noise are computed on each slider move, with a target of < 100 ms.
- **Code conventions:** physical units in variable names (`wavelength_nm`, `z_um`), typed dataclasses for hardware and settings, and seeded random number generators so results are reproducible.
- **Verification:**
  - **pytest** unit tests check physical invariants, such as resolution scaling, intensity linearity, shot-noise statistics, and photobleaching decay.
  - **Playwright** end-to-end tests exercise the web UI in a real browser.

---

## Project Roadmap

- [x] Project setup: package structure, dependencies, pytest
- [x] Presets & optical formulas: objectives, resolution, depth of field, brightness, field of view
- [x] Core 3D widefield PSF engine
- [x] Image formation: first specimen, focal slices with out-of-focus blur
- [x] Camera & detector physics: photon budget, shot/read noise, 16-bit, binning, Hi/Lo LUT
- [x] First interactive Marimo UI with didactic tooltips
- [x] Browser deployment to GitHub Pages (WebAssembly)
- [ ] Immersion media, aberrations, parfocality & working distance
- [ ] Fluorescence channels, spectra, multi-channel & bleed-through
- [ ] Photobleaching & phototoxicity
- [ ] $Z$-stacks & deconvolution
- [ ] Transmitted light: brightfield, phase contrast, DIC, condenser aperture
- [ ] Specimen library: *C. elegans*, zebrafish, *Arabidopsis* (tissue fully covering the field of view), mitochondria and cytoskeleton for cultured cells
- [ ] Stage navigation & slide mini-map
- [ ] Snapshot + metadata export
- [ ] Guided challenges
- [ ] End-to-end browser tests (Playwright)

---

## Development Setup

Requires Python 3.13 on Windows. On other systems, use the equivalent `python3` / `bin` paths.

```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
```

Start the interactive microscope locally (opens in your web browser):

```
.venv\Scripts\marimo run app\microscope_app.py --no-sandbox
```

Build and preview the browser (WebAssembly) version that students use:

```
.venv\Scripts\python scripts\build_web.py
.venv\Scripts\python -m http.server --bind 127.0.0.1 -d site 8000
```

Then open http://127.0.0.1:8000. GitHub Actions runs the tests and this build for every pull request; publishing to GitHub Pages is switched on with the repository variable `DEPLOY_PAGES = true`.

---

## Contributing (project rules)

- Work on a feature branch (e.g. `feat/psf-engine`). Never push directly to `main`.
- Open a pull request for every change.
- Add pytest tests for every new optical or detector feature.
- See [CLAUDE.md](CLAUDE.md) for the full project rules.
