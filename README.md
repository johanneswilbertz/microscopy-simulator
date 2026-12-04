# Widefield Light Microscopy Simulator

An interactive, Python-based simulator of a modern widefield light microscope, built for teaching.

> **Status:** early development. The features below are the planned scope; see the [Roadmap](#project-roadmap) for progress.

---

## Project Overview & Educational Goals

Real microscope time is limited, and beginners often learn by trial and error on shared instruments. This project produces synthetic images of 3D specimens so that students can explore a microscope safely, without bleaching samples or booking time on an instrument.

The simulator aims to teach:

- **Physical principles:** diffraction, the point spread function (PSF), numerical aperture, resolution, and why widefield images of thick samples contain out-of-focus blur.
- **Practical settings:** focusing, choosing an objective, selecting illumination and filters, and setting light power and exposure time.
- **Optical trade-offs:** resolution vs. field of view, signal vs. photobleaching, speed vs. signal-to-noise ratio, and sequential vs. simultaneous multi-channel imaging.

Every control changes the simulated image in a way grounded in real optical physics, so learners can build intuition they can take to a real instrument.

---

## Simulated Microscope Parameters

### Focus ($Z$-position)

- Coarse and fine focus controls move the focal plane through the specimen.
- The depth of field depends on the objective's NA, the wavelength, and the immersion medium. High-NA objectives have a thin focal plane; low-NA objectives are more forgiving.

### Magnification & Objectives

| Objective | Immersion | Typical NA |
|-----------|-----------|------------|
| 10x       | Dry (air, $n = 1.00$)   | 0.30 |
| 40x       | Dry (air, $n = 1.00$)   | 0.75 |
| 63x       | Oil ($n \approx 1.518$) | 1.40 |
| 100x      | Oil ($n \approx 1.518$) | 1.40–1.45 |

Each objective is linked to:

- **Numerical aperture (NA):** $\text{NA} = n \sin\theta$.
- **Lateral resolution limit (Rayleigh criterion):** $d = 0.61\lambda / \text{NA}$.
- **Light-gathering efficiency:** in epifluorescence, image brightness scales roughly as $\text{NA}^4 / M^2$.
- **Immersion medium requirements:** an oil objective used without oil gives a degraded, dim image.

### Illumination Modes

- **Transmitted light:** brightfield, phase contrast, and differential interference contrast (DIC).
- **Fluorescence excitation:** laser/LED lines at **405 nm, 488 nm, 561 nm, and 640 nm**, with matching excitation and emission filter sets.

### Acquisition Modes

- **Single-channel** acquisition.
- **Multi-channel** acquisition, comparing:
  - **Sequential** imaging (one excitation line at a time): slower, with minimal crosstalk.
  - **Simultaneous** imaging (all lines at once): faster, but prone to **spectral bleed-through** between channels.

### Illumination Power & Exposure Time

Interactive control over light source power and camera exposure time, modeling:

- **Signal-to-noise ratio (SNR):** photon shot noise, camera read noise, and background.
- **Pixel saturation:** a **Hi/Lo LUT** highlights clipped (saturated) and zero-valued pixels.
- **Photobleaching and phototoxicity:** fluorescence fades with cumulative light dose, showing the cost of too much power or too long an exposure.

### $Z$-Stack Acquisition

- Steps the focal plane through thick specimens to acquire a 3D volume.
- Each plane includes realistic widefield **out-of-focus blur** from the 3D PSF, showing why widefield images of thick samples look hazy.
- Configurable step size, with guidance on Nyquist sampling in $Z$.

---

## Model Organisms & Stainings

### Planned synthetic 3D specimens

- **Mammalian cultured cells:** flat adherent cells with nuclei, mitochondria, and cytoskeleton.
- ***C. elegans*:** a thin, transparent whole organism.
- **Zebrafish embryos:** thick, scattering tissue where out-of-focus blur dominates.
- ***Arabidopsis*:** plant tissue (e.g. root tip) with cell walls and autofluorescence.

### Planned fluorescent and histological labels

| Label | Target | Excitation line |
|-------|--------|-----------------|
| DAPI / Hoechst        | DNA (nuclei)  | 405 nm |
| GFP / Alexa Fluor 488 | Proteins / antibodies | 488 nm |
| mCherry / Alexa Fluor 568 | Proteins / antibodies | 561 nm |
| MitoTracker (red / deep red variants) | Mitochondria | 561 / 640 nm |

---

## Planned Architecture & Tech Stack

The project keeps the physics separate from the user interface:

```
┌──────────────────────────────┐
│  Web UI (Marimo / WebAssembly)│  Browser-accessible controls & image display
└──────────────┬───────────────┘
               │
┌──────────────▼───────────────┐
│  Optical simulation engine   │  NumPy / SciPy
│  • 3D PSF models             │
│  • Objectives & NA physics   │
│  • Illumination & filters    │
│  • Camera & noise model      │
│  • Photobleaching            │
└──────────────┬───────────────┘
               │
┌──────────────▼───────────────┐
│  Synthetic specimen library  │  3D fluorophore distributions
└──────────────────────────────┘
```

- **Simulation engine:** pure Python with **NumPy** and **SciPy**, with no UI dependencies, so it can be tested and reused on its own.
- **Web UI:** **Marimo** reactive notebooks, deployable to the browser through **WebAssembly** (Pyodide), so students need no local installation.
- **Performance:** images are kept at **512×512 pixels** so the simulator stays responsive in the browser.
- **Verification:**
  - **pytest** tests check the optical formulas (resolution, NA, depth of field, PSF properties) against known analytical values.
  - **Playwright** end-to-end tests exercise the web UI in a real browser.

---

## Project Roadmap

- [ ] **Core 3D PSF engine:** widefield 3D PSF generation and convolution with specimens
- [ ] **Objective / NA physics:** objective library, resolution, depth of field, brightness, immersion media
- [ ] **Multi-channel & $Z$-stack controls:** channel configuration, bleed-through, sequential vs. simultaneous, volumetric acquisition
- [ ] **Specimen library:** synthetic cells, *C. elegans*, zebrafish, *Arabidopsis*, with standard labels
- [ ] **Web deployment:** Marimo/WebAssembly app with Playwright end-to-end tests

---

## Contributing (project rules)

- Work on a feature branch (e.g. `feature/psf-engine`). Never push directly to `main`.
- Open a pull request for every change.
- Add pytest tests for every new optical formula.
- See [CLAUDE.md](CLAUDE.md) for the full project rules.
