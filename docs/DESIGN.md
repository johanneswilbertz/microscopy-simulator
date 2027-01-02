# Design notes: physics models, architecture and measurements

The reference behind the code: **how** things are modelled and **why**, the assumptions, and the
numbers measured when each part was built. Status, plans and decisions are in
[PROJECT.md](PROJECT.md); what the app does, for users, in the [README](../README.md).

Code comments cite this file by section (e.g. "DESIGN §3.9 check 5"). Sections:

1. Architecture and working notes
2. Widefield image formation and the depth engine
3. Confocal microscopes (spinning disk and point scan)
4. Measured memory and time
5. Design notes for larger features (built and planned)
6. Verified behaviour (regression list)

---

## 1. Architecture and working notes

### 1.1 Layers and rules

- **Three layers** (CLAUDE.md): physics in `src/microscope_sim/` (no UI imports); all help text in
  `didactic_help.py` (plain data; tooltips at most 500 characters, specimen notes < 700, tested); UI in `app/` (marimo,
  no physics). Unit suffixes, dataclasses, functions < 40 lines, `np.random.default_rng(seed)`.
- **Runs in the browser** (Pyodide, `marimo export html-wasm`, GitHub Pages). Runtime packages: numpy,
  scipy, pillow, marimo, anywidget; ask before adding anything. The browser is **32-bit**: index
  arrays must be `np.intp` (e.g. `np.repeat` counts), or numpy fails silently on the page.
- **Memory:** imagers are cached within a 400 MB budget (other views are evicted); the memory note
  follows the tab's real heap (`microscope.browser_heap_mb`, above 3 GB of Pyodide's 4 GiB; the heap
  never shrinks), outside the browser the predicted peak (`microscope.predicted_browser_peak_mb`).
  Measured peaks (headless Edge): start-up 406 MB, heaviest views 1.2-1.6 GB.
- **Specimen primitives** (`specimens.py`): `SphereSet`, `LensSet` (oblate spheroids), `TubeLayer`,
  dense `TissueLayer`s with exact Z intervals per pixel column. Dataclasses holding arrays need
  `eq=False`. Patterns conserve dye totals and fade below the drawing grid (no moiré).
- **Spectra** are smooth approximations (two-sided Gaussian plus a red shoulder); autofluorescence is
  modelled as broad effective "dyes" (gut, yolk, chlorophyll, cell wall). Bleaching half-lives are
  approximations. Refractive indices (Schürmann 2016): cytoplasm 1.360, nucleus 1.355, nucleoli
  1.385, mitochondria/vesicles 1.40; PBS 1.334, medium 1.337, water 1.333, mountant 1.46.

### 1.2 marimo patterns and pitfalls

- **State pattern (B8, B9, B13):** a control's value cannot be set from code, only rebuilt with a new
  value. Such a control lives in its own cell, built from a `mo.state`; its `on_change` stores the
  student's choice. A handler never rebuilds its own cell. A state-driven rebuild reaches the page
  just *after* the new image: browser tests must `app.wait(...)` for it.
- **Naming a control makes a cell re-run (B20):** a cell that rebuilds student controls must never
  name a control that changes often (stage, focus); reach such widgets through a plain container
  (`stage_box`, `thumbnails_box`). `tests/test_app_wiring.py` checks nothing a student sets is
  downstream of `stage_view`.
- **Widgets that get clicked must not be rebuilt (PR #97):** a click on its way to a replaced widget is
  lost. The control tab bar (`TabBar`, an anywidget) is made once and never rebuilt: a microscope
  change only renames its tabs (`labels`; "Detector" on the point scan), and the open page is its
  `value`. A marimo tab bar rebuilt with the microscope lost the race with a tab clicked meanwhile:
  Python got the click, but the page drew the new bar with the old tab open (bar on Settings, page
  on Objective; ~1 switch in 5 in a stress test, 2026-12-31). The bar answers a click at once and the
  page follows when Python is free: each page carries `data-ms-page` (its tab's label), which the
  browser driver's `tab()` waits for. The Acquire button is
  made once; its status is a LiveHtml line updated in place.
- **Header and lens line (U6, U7):** the `didactic_hints` switch is its own control in the page header
  (`.ms-tools`, cards open to the left); the line above the live image is a LiveHtml (`live_lens`) set
  with each frame, one line high with an ellipsis, so the image never moves.
- **Live image size (B6):** Python renders on the 512 px grid; the StageView widget scales in the
  browser. Never read the shown size back into Python (it would re-run the frame cell).
- **Live image painted on the page (#153 step 4):** the live image and its thumbnails are canvases.
  Python sends raw 16-bit channels; `PAINT_JS` maps them with the arithmetic of
  `display.to_display_rgb` / `false_color_overlay` (float32, truncation), checked pixel by pixel by a
  browser test. A contrast, Hi/Lo or thumbnail choice sends only `look`. marimo carries widget bytes
  as base64 JSON text (~0.25 s per 3-channel frame to hand to the page), so in the browser the data go
  on a BroadcastChannel private to the tab (`post_frame`, ~5 ms), keyed by frame id; natively in the
  widget state. Results, side views and kymographs stay PNG pictures (made once, also downloaded).
- **Help cards (tooltips):** `help_css` and `with_help` in the app; 13 px text, 340 px wide (never wider
  than the window), `pointer-events: none`. A card opens below its control; where the window has no
  room below, it opens above (class `ms-up`), set by one page-wide mouseover listener that the
  LiveHtml widget's script installs once. U10: the same script opens a card while its control has the
  keyboard focus from Tab (`ms-key`; not after a mouse click, so cards do not stay over the panel), Esc
  closes it (`ms-shut`), and on touch screens (`@media (hover: none)`) a small (i) button in each card's
  wrapper pins it open (`ms-pin`, `aria-expanded`); a tap elsewhere closes it. The focus knobs are
  `role=slider` with `aria-valuenow`/`aria-valuetext` in µm and the travel as min/max. Tooltip texts: short sentences, one idea per field, a
  trade-off starting with an action, each piece of advice at the control where it is decided.
- **Quirks:** changing `disabled` recreates a control (use CSS grey-out); `inert` is stripped (use
  opacity + `pointer-events: none`); a control that moves up after a hidden one can render blank (keep
  controls in place, hide content); `run_button` can re-fire after state changes.

### 1.3 Testing and environment

- **Browser tests** (`tests/browser/`): build `site/` and drive headless Edge or Chrome over the
  DevTools protocol with `websockets` (`cdp.py`, `app_driver.py`); every test fails on any Python
  error in the page. Extend `app_driver.py` for new checks. Tests share one page: each test that
  changes the lens, slide or tab must leave the app in a state the next can start from (PR #115:
  a 63x oil lens left in air made the next tests time out). Bypass the proxy for localhost.
- **Commands:** native `.venv\Scripts\python -m pytest -q` (~10-25 min); browser
  `... -m pytest tests\browser --browser [--site site]`. Run full suites before commits, targeted
  tests while coding.
- **Time limits:** write them as `time_limit_s(reference_s)` (fixture in `tests/conftest.py`): seconds on
  computer B (Dec 2026), times this computer's slow factor (a 75 ms benchmark of FFTs, a matrix product,
  a Python loop and a sort; clamped to 1-3, so fast computers keep B's limits and a real slowdown still
  fails). In the browser, `App.watch_stalls` / `stalls_ms` time how long Python blocks the worker.
- **Metadata schema:** adding, removing or renaming a metadata key means raising
  `snapshot.METADATA_SCHEMA_VERSION` and rewriting `tests/metadata_schema.json`
  (`.venv\Scripts\python tests/test_metadata_schema.py`); the test lists the keys that changed.
- **Environment:** `uv sync --locked --extra dev --extra validation` (without `validation` it removes
  matplotlib). Files mix CRLF and LF: scripted edits keep each file's endings. Never commit `site/`,
  screenshots or scratch files.
- **Plan table:** after changing optics, PSF, confocal or plan code, or adding a lens, dye, medium or
  specimen, run `scripts/make_slab_plans.py` (`tests/test_slab_plans.py` fails on a stale or incomplete
  table).
- **Benchmarks (browser, computer A):** thick specimens one colour 215-330 MB, heap peak ~1.0 GB;
  three colours at 10x ~530 MB (warning shown); fine focus steps 25-130 ms; preparation steps ≤ ~1 s.

## 2. Widefield image formation and the depth engine

### 2.1 Image formation

- Incoherent fluorescence is linear and shift-invariant in 3D: `I(z_f) = Σ_j F_j ⊛ h(z_j − z_f)`
  (`imaging.py`). Scalar Debye PSF; one table `H(r/λ, z/λ)` per lens and medium serves every dye
  (`psf.ScaledProfiles`), except with a wrong immersion medium, whose gap aberration scales as 1/λ: such
  tables hold one wavelength (audit fix A1).
- Each dye is imaged at its detected wavelength; faint bleed-through borrows its best cube's optics
  (P3). OTFs are stored once per |dz| (M1). A dye is imaged when its expected peak signal reaches the
  read noise (P4; the dye-density scan costs ~1.2 s per new specimen).
- Light collection uses the specimen's index (P1a); focal shift n_sample/n_lens × travel (P1b),
  refined by B22 to best focus.
- **Camera gain modes (G1, `presets.CAMERA_GAIN_MODES`, `Camera.in_mode`):** the sCMOS reads out in
  16-bit high dynamic range (0.45 e⁻/ADU, 1.6 e⁻; today's camera, default), 12-bit high gain
  (0.25 e⁻/ADU, 1.1 e⁻; above the 100-ADU offset (4095 − 100) × 0.25 = 998.75 e⁻ fit, not 4095 × 0.25)
  or 12-bit low gain (7.5 e⁻/ADU, 1.6 e⁻; 29,962 e⁻, about the full well). Rounding to grey levels is
  explicit (`camera._digitize`): its noise is Δ²/12 (2.17 e⁻ rms in low gain, more than the read noise)
  once the signal's own noise spans a level; below that the read noise and faint detail round away (a
  low-gain dark frame is one value). Measured SNR = S / √(S + σ_read² + Δ²/12) within 1 % from 20 e⁻:
  at 500 e⁻ the modes agree within 1 % (shot noise rules), at 20 e⁻ high gain 4.3, 16-bit 4.2, low
  gain 3.8. Binning sums into the same range, so 2 × 2 pixels of 300 e⁻ saturate in high gain (an
  assumption; cameras differ). The real 16-bit mode merges a high- and a low-gain reading of each
  pixel, so its dark read noise is near high gain's; here it keeps today's 1.6 e⁻ so that images stay
  unchanged. Typical values, flagged in the metadata (`camera.gain_mode`, `camera.typical_values`;
  schema 4). Only noise and digitization change, so a switch is instant. Behind *Show all*; a
  microscope change resets it (B9).
- **Start light per specimen (P10, `microscope.default_light`):** fixed samples start clearly visible:
  fixed cells and the bead block 0.5 mW per laser (~1,000 e⁻ in the brightest pixels at 40x, < 0.05 %
  saturated at 63x), the cytoskeleton 0.1 mW, beads 2 mW; 50 mW on the spinning disk; LED 100 % (the
  cytoskeleton 50 %). Living specimens keep each microscope's gentle default (0.02 mW, LED 10 %),
  which the phototoxicity calibration assumes; the point-scanning confocal keeps its tuned 5 µW. The
  light sliders live in a cell of their own, so a specimen change resets only them.
- **LED irradiance estimate (P10, `presets.LED_IRRADIANCE_ESTIMATE_FACTOR` = 4):** 6-20 W/cm² per
  LED at NA 1.4, i.e. ~3.7 mW at the sample at 40x/0.75 for the 470 nm LED at 100 %, ~3 % of its
  110 mW nominal output (to verify; replace with a measurement at the sample when one exists).
- **Hi/Lo (P7):** blue marks pixels at or below the camera offset (100 ADU), where the signal is
  zero; 0 ADU itself is never reached. U10: a menu (Off / Red / blue / Magenta / cyan, color-blind
  safe); `display.hilo_colors` gives the pair for Python, the live canvas (`look.hilo`) and the
  metadata text. Red reads as dark grey to red-weak eyes; magenta stays dark against white and cyan
  bright against black.
- **Dye colors (D3):** DAPI blue, GFP green, mCherry and Cy5 magenta (user, 2026-12-31): no red next
  to green; no specimen labels mCherry and Cy5 together (tested).
- **Resolution readouts (U8, `microscope.resolution_facts`):** per recorded dye, at its imaging wavelength
  and the NA its PSF uses (`ImagingSetup.usable_numerical_aperture`: an oil lens into the cells' PBS
  1.31, in air 1.0): Rayleigh 0.61 λ/NA (user's choice over Abbe λ/2NA); the widefield depth of field
  (`optics.depth_of_field_um`, the lens medium's index, the binned pixel; not on the confocals, whose
  pinhole sets the section); the binned pixel at the sample (point scan: / zoom) against λ/(4 NA), with
  the verdict rule of the scan readout (too coarse above it, finer than needed below half of it).
  Transmitted light: the 550 nm lamp light. Shown in Details only (user, 2026-12-30).
- **Far defocus (P5):** beyond the focus range the edge image gets a geometric blur with the NA the
  medium under the lens passes (`focus.geometric_blur_sigma_um`): an oil lens in air 1.0, a disk
  ~2.7x narrower than with the design 1.40.
- **Wrong immersion medium (P8, user, 2026-12-30):** its focus shift (~100 µm for an oil lens in air)
  stays left out (`aberrations.py` item 3); the immersion warnings say so.
- **Haze hand-over below deep windows (P11, checked 2026-12-30):** where a depth step's exact rows
  hand over to its haze nodes, the haze OTF steps 7-9 % per plane against 6-9 % for neighbouring planes
  (63x oil at 30 µm, 40x at 41.5 µm). Replacing the edge planes' OTFs by their neighbours' mean changes
  the zebrafish image at 40x, 41.5 µm by 0.001 % rms (0.008 % at most); at 63x the edges lie outside
  the tissue. Not visible: left as it is.

### 2.2 Depth engine for thick specimens

- Thick specimens (> 20 µm) use an exact **near slab** plus a coarse, light-conserving **far haze**
  (`slab_imaging.py`, `imager_cache.py`); the exact engine is kept while it needs ≤ 150 MB per dye
  (`EXACT_CHEAP_MB`). Haze spectra are built in 32-plane float32 blocks cropped to the optical band.
  A thin dye in a thick specimen is sized by the whole focus range (`engine_depth_um`).
- **Haze table speed (#153 step 3):** the coverslip haze nodes still in the diffraction regime are
  computed 16 at a time through one Debye integral (`_diffraction_transfers`; each PSF ends at its own
  reach; < 1e-5 from one by one). The geometric OTF is set to 0 beyond f |dz| where only the pupil
  edge's ringing is left, below `GEOMETRIC_RINGING` 1e-5 (bound from the asymptotic J1 tail,
  `_ringing_limit`); its integral grew with f |dz|. Together: one dye's coverslip optics 13.1 -> 1.7 s
  native (63x oil), tables within 1.7e-5 of the peak.
- **B22 depth aberration:** Gibson-Lanni pupil phase minus best focus when the lens medium differs
  from the sample; usable NA ≤ 0.98 n_sample; exact PSFs at depth steps of equal aberration growth
  (~17 steps for 63x oil in water), blended between steps, attached to one imager per dye; best-focus
  focal shift (63x oil into water 0.74).
- **Scattering:** emission loss exp(−z/ℓ(λ)) plus a wide glow (σ = depth), a phenomenological rule
  (`imaging.glow_weights`), not radiative transfer. Scattering lengths at 520 nm are assumptions
  (PROJECT §5): no direct measurement exists for the four samples (K2 literature search: the leaf's air
  spaces dominate; one *C. elegans* fit gives ~12 µm mean free path with g ≈ 0.83, not the image-loss
  length).
- **B22d near windows:** each depth step gets its own signed near window that holds the shifted focus
  and the caustic (63x oil widefield at 20/60/100 µm: [−10.5, +5.7], [−30.3, +11.6], [−38.4, +17.3]
  µm); near planes are stored only out to the band their OTFs reach (`BAND_CONTRAST` 1e-3); the dyes on
  screen share `DEPTH_DETAIL_TOTAL_MB` (600 MB). A window that does not fit is shortened at its weaker
  end and **the app says so** (`depth_detail_note`). The geometric halo beyond the exact core uses rings
  0.05 µm wide near it and 0.2 % of their radius farther out, with J0 averaged exactly over each ring
  (`halo_transfer_steps`; at most `HALO_MAX_BINS` 8192 rings: a 40x water lens in air once asked for 7.8 GB).
- **Thick tissue frames** are blended from the 2 nearest focus images (`slab_imaging.focus_weights`);
  specimens with beads or point clouds keep the cubic blend of 4 (a point near focus changes steeply).
- **One-pass Z-stacks (#153, `stack_sums.py`):** a stack sums the same terms as the live view in another
  order: one pass over the plane chunks (each drawn once, at the widest band any focus needs), each plane
  added to every focus of the stack; per plane one blended transfer function (focus weights x depth-step
  weights x near weights), the depth steps' radial OTFs summed before they are spread over the band. The
  images go to the imager (`keep_stack_images`), then light, bleaching and noise follow plane by plane.
  Blocks of 32 planes bound the memory (per dye ~50 MB of running sums, 32 MB of images). A plane keeps the
  widest band of its blended terms (the live view cuts each lattice image at its own band): tissue agrees
  to ~1e-5 of the peak, the bead block to 0.2 % (both invisible; `tests/test_stack_parity.py`).
- **Band spreading speed (#153 step 5, `depth_slab.BandExpander`):** spreading a radial OTF over the
  2D half band was the inner loop of thick-specimen sums (55 % of a deep stack in the browser). Each
  aliased copy is a box of lookups (weight 0 outside its reach) added as one block instead of point by
  point; the result is symmetric in row and column, so the top half of each square is computed and the
  rest mirrored (recursively, down to 128 px); the two nodes around each frequency are read as one 8-byte
  pair. Same values to 2e-7 of the peak, up to 25 % less lookup memory. Chosen over a compiled C kernel
  (similar gain expected, but a clang build step and a second code path).
- **Stack computing estimate (#153 2b, `stack_compute_s`):** measured where the simulator runs, so it is
  the student's own speed. Per thick-specimen dye: planes x 0.75 x the median sums time of its recent live
  focus images (`ONE_PASS_SUMS_PER_IMAGE`) + the chunks of the live window and the stack's span x their
  median drawing time; plus planes x channels x the median recording time of recent live frames (new focus
  images left out). The app shows it x 1.25 (the recorder works ~0.4 s per 0.5 s timer tick) from 5 s on.
  Not counted: optics of depths not visited yet.
- **Lesson (#153):** `build_optics` and `_finish_optics` drop the depth-step optics of frames they are not
  given, finished ones too; a stack builds all planes of a block together, and a frame whose image was
  summed needs no optics (`_has_stack_image`): otherwise each later plane rebuilt its steps.
- **Lesson:** anything that takes frames without `build_optics` (Z-stacks, figure scripts) relies on
  `_finish_optics` releasing the depth steps it passed (`ImagerCache.drop_step_builders`); before that
  fix a deep 63x stack thrashed for 7.5 h.
- **Memory measurement (M1):** build `frames` for the DAPI, GFP and mCherry cubes, `set_view(frames)`,
  loop `build_optics(frames, time_budget_ms=400)` until True, then `view_memory_mb(frames)`.

## 3. Confocal microscopes

Agreed 2026-12-16 (PROJECT §6). Phases: C0b/C0c engine, C2a spinning disk, C1a point scan, C1b scan
details; C2b and C1c optional/later.

### 3.1 Key fact and why it is cheap

- A confocal or spinning-disk image is still linear and shift-invariant in 3D; only the PSF `h`
  changes. Rasterization, per-|dz| OTF tables, focus-image cache, slab engine and previews stay.
  Confocal = **new PSF tables plus new photon and detector bookkeeping**, not a new renderer.
- One Debye integral per lens and medium serves widefield, disk and point scan; the plane spectra of
  the specimen are keyed by the grid and shared across modalities (and across pinhole steps). Every
  pinhole step still needs its own OTF tables (20-125 MB each, evicted by the 400 MB budget).
- The fluorescence tables of the two widefield microscopes are *not* shared (set 90 HE's bands give
  other detected wavelengths).

### 3.2 Point-scan PSF (C0b, `confocal.py`)

- `h_c = h_exc(λ_laser) · [h_em ⊗ P](λ_det)`; P = pinhole disk projected into the sample. The disk
  convolution is one fixed ring-overlap matrix K(r, r'; a), the same for every z (one BLAS product per
  block of planes; float32, not kept).
- **Normalization:** `h_exc` has plane integral 1; `[h_em ⊗ P]` is the fraction of the emission spot
  through the pinhole. The in-focus plane sums to the pinhole transmission, defocused planes to less:
  **that shortfall is the optical sectioning**.
- **Airy units:** 1 AU = 1.22 λ_det / NA at the sample, with the NA the lens can use in the sample
  (`usable_numerical_aperture`); readouts show the lens's own NA, as microscope software does.
- Results (63x/1.40, 488 → 520 nm, converged < 0.2 %): in-focus light 0.07 / 0.34 / 0.68 / 0.84 / 0.94
  at 0.2 / 0.5 / 1 / 2 / 5 AU; axial narrowing 1.29x at 1 AU, 1.44x closed; lateral FWHM clearly
  narrower only near 0.2 AU (191 → 134 nm, barely visible on 103 nm pixels).
- **Audit fixes:** A1 mismatched-medium tables at one wavelength (also a widefield bug: 2.7x too much
  light within 3 µm); A2 the laser spot gets its own table at its own travel at depth steps (else 7 %
  peak error at 60 µm); A3 the laser is its own `ProfileRequest`, tables must reach the largest pixel
  radius; A4 pinhole and PSF use the usable NA; A5 depth losses ballistic exp(−z/ℓ_exc − z/ℓ_em), the
  scattered glow rejected by the pinhole, scattered excitation not modelled.
- **Quick preview** (`gaussian_confocal`): plane light within 7 % beyond 1 µm, up to 30 % high in focus
  (previews only); defocus spread from the geometric spot's ∫I² (0.74 z at NA 1.40).

### 3.3 Confocal in thick specimens (C0c)

- Far haze with the plane light g(dz) (`far_confocal_transfer`): far from focus the pinhole passes π a²
  of the emission spot, g ∝ 1/dz², g ≤ 1; nearer, the exact point-scan PSF, Hankel-transformed. Open
  pinhole: widefield haze, g = 1. A pinhole below `SMALL_PINHOLE` of the spot holds the share π a² I
  (error ~(a/spot)²; 63x bead block 48 → 12.6 s).
- The slab plan searches the confocal OTF: the near slab is never wider than widefield (63x: 2.3 →
  1.5 µm).

### 3.4 Spinning disk (C2a, `spinning_disk.py`)

- Microlens focus at each pinhole centre, averaged over the disk's motion:
  `h_sd = h_em / E_em · S`, `S = Σ_M [P ⊗ h_exc / E_exc](q − M)` over the pinhole lattice. M = 0 is the
  point scan (excitation and detection swapped); M ≠ 0 is **pinhole crosstalk**, tending to the fill
  factor F (π·25²/500² = 0.79 %) × widefield far from focus (from ~6 µm at 63x). S by Poisson
  summation over reciprocal shells, angle-averaged (assumption), with a piecewise-linear Hankel
  transform integrated exactly against each Bessel function (the midpoint rule put S 1.5 % high).
- The M = 0 plane light equals the point scan's at every defocus and pinhole size (≤ 0.2 %); the disk
  FWHM equals widefield (191 nm) against 178 nm for the point scan at 1.75 AU.
- **Point focus vs filled pinhole** (the microlens spot's extremes): same section depth (≤ 3 %) and
  haze; the filled pinhole gives 21-26 % less in-focus light. The model's point focus is the optimistic
  bound of in-focus-to-haze contrast.
- **Fixed 50 µm pinhole:** 1.1 AU at 100x/1.45, 1.7 at 63x/1.40, 2.3 at 10x and 40x/1.20 W (525 nm):
  the disk sections well only with high-magnification lenses (the lesson an adjustable pinhole hides).
- **Light budget:** the unit spreads the laser over its lit field (17 x 16 mm on the disk, an even
  disc), of which the camera field gets 4.1 %; excitation throughput 50 %, emission 75 % (to verify).
  At the same power the disk lights the camera field 49x less than widefield, so its default is 1 mW
  (the widefield default's dose). Glow: F·(1 − b_exc b_em); scattered excitation = F × glow.
- `NipkowDisk` holds disk-plane sizes; pinhole and pitch scale together into the sample. Scope:
  semi-quantitative, scalar Debye, not vectorial, not Monte Carlo.

### 3.5 Photon budget and light dose

- Mean irradiance over the lit field = P_sample / A_field; dose time = frame time (point scan) or
  exposure (disk).
- **Point scan** (`scan.py`): line = pixels × dwell + flyback (laser blanked), or + turn-round when
  bidirectional; frame = lines × line × averaging; calibrated so 512² at 0.2 µs runs at 13 fps
  bidirectionally (6.5 one way). Light per frame = power × dwell × pixels × averaging over the scanned
  square (`illumination.ScanField`, exact cell overlap in the bleach map).
- **Bleaching and phototoxicity:** the 2D dose maps stay valid. In one-photon scanning every plane gets
  the same integrated light, so a confocal bleaches above and below focus as widefield does (a
  misconception to teach). Per *detected* photon the pinhole and QE need more dose, hence more
  bleaching.

### 3.6 Point-scan instrument (C1a)

- `point_detector.py`: Poisson photoelectrons and dark counts, gamma-distributed gain (variance × ENF:
  more gain = brighter, not better SNR), gain ~V⁷ over 400-1000 V, amplifier noise, offset (% of range),
  8/16-bit clipping, line averaging (mean of N scans before clipping; a pixel saturated in some scans
  reads a little low). `equivalent_camera` describes the chain for display, histogram and metadata.
- `ScanSettings` on `AcquisitionSettings`: the frame time becomes `exposure_ms`, binning 1, so
  channels, Z-stacks, live view and dose time it unchanged. The student's AU become a physical pinhole
  at the channel window; each dye's PSF gets it with the NA it reaches in the sample.
- **Detection windows** behind a quad main beam splitter: DAPI 415-480, GFP 495-550, mCherry 570-630,
  Cy5 650-730 nm; one detector of the chosen type per channel. Sequential (one laser per frame, 10 ms)
  or simultaneous (all lasers, cross-excitation and bleed-through as on the real instrument, no
  unmixing).
- With several lasers on, a dye's excitation PSF uses the line that excites it most (P λ ε).
- Piezo Z steps settle in 10 ms. The point scan reuses the camera grid (same field and pixels at
  zoom 1, so it compares directly with widefield).

### 3.7 Dye saturation and the linear regime (technical check 5)

- C0, C2 and C1a were linear (k_exc ≪ 1/τ). `peak_excited_fraction` gives s = k τ at the centre of the
  ideal in-focus spot (lifetimes in `presets.py`).
- **C1b model** (point scan only; the disk and widefield spread the light): a two-level dye emits as
  k τ / (1 + k τ), so each point of the spot excites as h / (1 + s h) (h = 1 at the peak). The core
  flattens, the wings do not: the spot widens and the signal grows sub-linearly from s ~ 0.1 (63x:
  ~0.03 mW). The spot's light falls to η(s) (0.96 at 0.1, 0.72 at 1, 0.33 at 10).
- Tables are built at steps s_q (`SATURATION_STEPS`, ×1.6 from 0.1; linear below 0.07); the photons
  are scaled by the in-focus pinhole signal at s over that at s_q (`pinhole_signal_fraction`: 0.67
  at 1 AU, s = 1, against η = 0.72), bleaching by η(s).
- **Assumptions:** the in-focus peak follows the power smoothly; the total of thick samples (mostly
  out-of-focus light, which saturates less) jumps by up to ~4 % where the power crosses a step
  (invisible under shot noise and auto display); no triplet state; the Gaussian preview and far haze
  stay linear; bleaching uses the in-focus η; phototoxicity follows the light, not the excitation.
- The app's note above s = 0.1 shows the excited fraction s / (1 + s).

### 3.8 Scan details (C1b)

- **Zoom** (`ScanSettings.zoom`, steps 1-1.5-2-3-4-6-8): the same 512² pixels over field / zoom
  (`sensor_pixel_um`); irradiance, k_exc and bleaching × zoom², only the scanned square bleaches; frame
  time unchanged; the peak spot (so saturation) does not depend on zoom.
- **Bidirectional:** no flyback (13 instead of 6.5 fps at 0.2 µs), same light per frame; the phase is
  assumed calibrated (no zipper).
- **Photon counting:** Poisson photoelectrons and dark counts, no gain noise; non-paralyzable counter
  m = n / (1 + n τd / T) per scan (τd = 10 ns, to verify); counts summed over averaging; clipped at
  2^bits − 1; gain and offset do not apply. Whole counts hide the dead time at a few counts per pixel.
- **Line integration** (`imaging.to_camera_pixels`): a scan pixel sums its sub-pixels along x on the
  central row(s) in y, × sub; a camera pixel sums its whole area. Even fields give the same value.
- **Sampling readout** (`microscope.scan_sampling`): the pixel at the sample against the Nyquist pixel
  λ / (4 NA) at the detection window (`optics.lateral_nyquist_pixel_nm`; the incoherent cutoff 2 NA / λ,
  which a ~1 AU confocal barely exceeds): "too coarse" above it, "finer than needed" below half of it.
  GFP window: 63x/1.40 103 nm vs 93 nm at zoom 1 (zoom 1.5 is enough), 10x/0.30 650 vs 435 nm, 100x/1.45
  65 vs 90 nm (fine at zoom 1).

### 3.9 Technical checks (user, 2026-12-16; all tested)

1. **Open-pinhole limit:** as the pinhole opens, h_c → h_exc (not h_exc · h_em): plane light
   independent of z, in-focus signal monotonic in pinhole size, every plane ≤ 1, axial width grows; a
   disk with F → 1 loses sectioning.
2. **g(z) bounded and continuous:** g ≤ 1; exact and haze plane light agree across the hand-over
   (criterion 2 %, measured ≤ 0.1 %); a uniform slab shows no step > 0.5 % in Z-stacks and XZ views.
3. **Simultaneous two-channel detection:** bleed-through > 0 when simultaneous, close to widefield
   sequential values when sequential; windows do not overlap.
4. **Water and oil, working distance, focal shift:** switching 40x W ↔ 63x oil ↔ 100x oil keeps the
   drop (B13) and reports mismatches; air gaps where a drop cannot bridge; working-distance clamp;
   focal-shift scale (water into water ≈ 1.00, oil into water ≈ 0.88); `focal_plane_um` consistent.
5. **Linear regime and saturation:** onset at k τ ≈ 0.1-1, signal sub-linear above it, resolution
   loss at high power (§3.7); detector clipping at 0 and 2^bits − 1, the offset keeps the noise floor
   above 0.

### 3.10 UI, help and metadata

- Controls stay in place (always rendered, shown or hidden per microscope). Help keys for every
  control (physics / image / trade-offs). Greyed reasons for exposure, binning and transmitted light
  on the confocals.
- **Misconceptions the hints address:** "confocal = higher resolution" (mainly axial and contrast);
  "the smallest pinhole is best"; "confocal spares the planes above and below from bleaching"; "more
  PMT gain = more signal"; "one pinhole setting means the same for every lens"; "a spinning disk is a
  weaker LSCM".
- **Metadata** (`snapshot.py`): a `modality` block per microscope (disk: pinhole µm/AU, pitch, fill
  factor, throughputs; point scan: pinhole, dwell, frame time, averaging, direction, zoom, detection
  mode, detector, gain, offset, dead time, bits; placeholders flagged), per-frame pinhole AU, peak
  excited fraction and saturated signal fraction. `metadata.csv` follows.

## 4. Measured memory and time

**Confocal in thick specimens** (C0c; EGFP, 1 AU vs widefield, native):

| Specimen, lens | Widefield | Confocal |
|---|---|---|
| bead block 10x | 135 MB, 2.0 s | 100 MB, 2.9 s |
| bead block 63x | 86 MB, 4.6 s | 56 MB, 3.9 s |
| worm 10x / 63x | 99 MB, 2.1 s / 68 MB, 4.5 s | 63 MB, 3.6 s / 52 MB, 3.9 s |
| zebrafish 10x / 63x | 109 MB, 2.0 s / 27 MB, 4.5 s | 54 MB, 3.3 s / 16 MB, 3.7 s |

**B22d budget** (native; peak = predicted browser peak, warning 3000 MB; main → B22d):

| View | Memory, one dye | Setup, one dye | Memory, all channels | Peak | Detail lost |
|---|---|---|---|---|---|
| zebrafish 10x, z 100 | 290 → 272 MB | 6.1 → 8.0 s | 612 → 557 MB | 2217 MB | 0 |
| zebrafish 40x/0.75, z 100 | 432 → 234 MB | 6.4 → 8.8 s | 754 → 358 MB | 2018 MB | 0 |
| zebrafish 63x oil, z 10 | 181 → 126 MB | 11 → 15 s | 379 → 255 MB | 1915 MB | 0 |
| zebrafish 63x oil, z 100 | 239 → 482 MB | 13 → 37 s | 463 → 815 MB | 2475 MB | 0.016 |
| worm 63x oil, z 50 | 253 → 418 MB | 13 → 46 s | 341 → 542 MB | 2202 MB | 0 |
| bead block 63x oil, z 60 | 121 → 224 MB | 5.1 → 14 s | 326 → 625 MB | 2285 MB | 0.006 |

**Spinning disk vs widefield** (C2a; first exact frame, native; widefield 0.02 mW, disk 1 mW):

| Specimen, lens | Widefield | Spinning disk |
|---|---|---|
| fixed cells 63x / 10x | 2.5 s, 361 MB / 1.8 s, 218 MB | 5.5 s, 396 MB / 3.3 s, 235 MB |
| bead block 63x / 10x | 6.7 s, 309 MB / 3.8 s, 368 MB | 12.6 s, 271 MB / 8.2 s, 309 MB |
| zebrafish 63x / 10x | 13.8 s, 506 MB / 9.2 s, 465 MB | 27.0 s, 438 MB / 16.3 s, 302 MB |

Zebrafish 10x at 40 µm: contrast 17 widefield, 374 disk; at 150 µm the disk shows the widefield haze
× ~0.9 % (crosstalk).

**Phase 1 measurements** (2026-12-20/22, computer B; browser = headless Edge, the worker's Pyodide heap
`HEAPU8.buffer.byteLength`, fresh page per view; predicted = the app's own `predicted_browser_peak_mb`).

| Browser view (63x oil, all channels) | Real heap | Predicted peak | Exact image after |
|---|---|---|---|
| start-up (fixed cells) | 406 MB | 410 MB | — |
| zebrafish, focus 101.5 µm | 1514 MB | 2537 MB | ~24 min |
| worm, focus 41.5 µm | 1199 MB | 2155 MB | ~11 min |
| bead block, focus 61.5 µm | 1406 MB | 2362 MB | ~12 min |

- A 600-frame stack (fixed cells, 3 × 200 planes) recorded in 30 s: heap 584 → 956 MB; its download (zip
  315 MB) → 1606 MB, i.e. ~2x the zip size on top, which the prediction does not count.
- So the prediction is ~1 GB too high, and even view + stack + download (~2.5 GB) stays far below 4.3 GB.
- Native, zebrafish 63x, GFP + mCherry: stack 0-100 µm in 2 µm steps 985 s (depth-step optics 466 s,
  frames 516 s). Focusing to 100 µm in 2 µm steps: 24 of 50 moves need a preview (5-22 s of optics
  each); an exact image below 60 µm takes ~16 s even with the optics ready. 2 s pauses (background
  prefetch) did not help.
- Point scan 63x, native: each new zoom step costs 7-17 s of optics (returning to zoom 1 rebuilt it,
  14 s); each new saturation step 14-21 s (from ~0.03 mW; the default 5 µW stays linear).
- **Plane chunks** (`slab_imaging.SlabImager._chunk`): a chunk is redrawn whenever a nearer focus needs a
  wider band of its spectra; at 60-80 µm 90 chunks were drawn 964 times (58 % of the time). A widened
  chunk is now drawn `CHUNK_BAND_GROWTH` = 2x wider: 206 draws; 60-80 µm stack 237 → 132 s; full stack
  985 → 711 s; exact image below 60 µm 16.3 → 8.9 s (median); memory +4 % (684 → 712 MB); images
  bit-identical.
- **Long browser session** (the whole browser suite in one page, heap after each test): 406 MB at start,
  1.6 GB after all specimens, lenses and cubes, 2.85 GB after the immersion test (the engines then hold
  only ~200 MB: the heap keeps every brief peak), 4.08 GB by the point-scan tests; then 500 MB requests
  failed. The same on the build before #136. `rasterize` drew in float64 and copied to float32
  (500 + 250 MB at once for 40 planes of 1280²); drawn in float32 without the copy: 2.63 / 3.09 GB at
  the same points, no allocation failure, but the heap still reached 4.29 GB at the LED-microscope step.
- 40x/1.20 W in air, fixed cells (native): exact engine + 2 depth steps, 718 MB, 78 s, brief peak 1.55 GB;
  in water the slab engine, 151 MB, 13 s. The grid was sampled for the design NA 1.20 (1280 px, 0.17 um
  planes) although no light beyond NA 1.0 crosses the air gap. Now `sampling_numerical_aperture` (the NA
  the medium under the lens passes; the sample's own limit is not used, so matched lenses and thick
  specimens are unchanged): 640 px, 0.29 um, 829 -> 161 MB, 23 -> 16 s for two focus positions; 63x oil
  in air 276 -> 137 MB. Images: total light equal, differences <= 0.8 % of the peak except a pixel
  checkerboard of <= 1.9 photons (peak 140, shot noise ~5.5) from the dropped 2x2 sub-pixels.
- Rejected: counting depth steps from the lens's own aberration (2-19 waves rms in a wrong medium) gave
  1 step instead of 3-4, but the images changed visibly (6-57 % rms of the contrast): the depth and gap
  aberrations are both spherical and add up, so a few tenths of a wave still reshape the spot.
- **Real heap** (step 2): Python reads it as `pyodide_js._module.HEAPU8.buffer.byteLength`
  (`microscope.browser_heap_mb`; equal to the worker's own value, 406 MB at start). The note shows above
  `BROWSER_MEMORY_WARNING_MB` (3 GB, ~1.3 GB below the limit). With the fixes above the whole browser
  suite in one page peaks at ~1.8 GB, so a student sees it only after a very long session.
- **Sliced Z-stacks** (step 3): `ZStackRecorder.step` records planes for ~0.4 s per 0.5 s timer tick,
  building a plane's missing optics in short steps first (`build_optics`), so a click waits <= ~0.4 s.
  Same images bit for bit as recording at once (fixed cells 7 planes, zebrafish 63x 20-30 um); native
  zebrafish 6 planes x 2 colors 105 -> 114 s in 300 ms slices (+8 %), fixed cells unchanged; in the
  browser up to ~20 % more on top (the idle ~0.1 s of each tick; estimate, not measured). The time left is the pace so far x planes
  left.
- **Step 4 speed-ups** (2026-12-23; zebrafish 63x oil, GFP + mCherry): (A) one Bessel matrix per batch of
  depth-step profiles instead of one per 16 (identical to 4e-16); (B) the best-focus fit remembered
  (identical); (C) 2 focus images per frame in tissue (< 0.04 % rms; with linear blending the bead block's
  in-focus peaks were up to 2.9 % low, so beads and point clouds keep 4); (D) the halo in rings widening
  with radius (58 000 fixed bins took 87 % of a deep stack in the browser: no optimized BLAS in Pyodide;
  against rings 10x finer <= 7.3e-4 of a plane's light, 1.1e-3 for the 40x water lens in air).
  - Real Pyodide (headless Edge, stack 40-50 µm, 6 planes x 2): main 301-349 s, branch **35 s**; first view
    at 40 µm 318 -> 55 s; heap peak 1063 -> 893 MB. Native: the same stack 38 -> 25 s with A-C only.
    The native estimate for the full 0-100 µm stack (711 -> ~440 s with A-C) did not hold in the browser
    (A-C alone: -12 %); with D the browser was 10x faster on this stack.
  - Images against main: <= 0.06 % rms (0.68 % at most, 10x) for widefield, disk, point scan, the water
    lens in air and the bead block; a 0.05 µm focus sweep is as smooth. No seam where planes pass from the
    near window to the haze nodes (the switch step as on main: confocal ~1, widefield 1.1-8, i.e. a kink
    below deep widefield windows that main has too, D slightly smaller).
  - U11, native focus walk: smaller chunks (4 instead of 8 planes) cost +30 % total time for -50 ms
    on the longest slice: rejected. Browser slices after A-D: median 446 ms, p95 ~800 ms, max ~1.2 s. Longest
    pieces: `plan_slab` once per new lens and dye (2.1 s native, 3.3 s browser, not sliced) and one
    diffraction-integral block of a depth step's haze table (0.3 s native, 0.9 s browser).
- **U11** (2026-12-24): a plan search costs ~4x its last defocus (cost ~ d^2), 0.5-0.7 s per dye in
  widefield and 2.7-3.6 s on the spinning disk (native); batching its defocus values was slower (714 vs
  659 s over 598 setups). So the plans of every microscope x lens x medium x specimen x channel at default
  settings are precomputed (`scripts/make_slab_plans.py`, 1954 plans, 20 min on 8 cores) into
  `slab_plans.py` (a module: marimo's wheel left out a JSON file); other setups are searched live.
  Browser, disk, zebrafish, 2 colours: the first slice after a lens change 20.4 / 5.2 / 4.7 s (63x / 40x W
  / 10x) -> 0.5 s. `psf._radial_psf_blocks` caps radii x pupil samples x (planes + 16) at 1.5e8: the
  longest depth-step piece 0.29 -> 0.13 s native, 0.93 -> 0.28 s browser. Browser focus walk 40-50 um:
  slices median 452 ms, p95 718 ms, max 786 ms (were 456 / 777 / 1194 ms).
- **Worker stalls** (step 5, 2026-12-24): a 50 ms timer in the worker measures how long a click would wait
  (timers cannot fire while Python runs). Zebrafish 40x, 3 x (one 20 um coarse step + 4 fine steps) from
  1.5 um: the background slices alone block 0.4-0.5 s, but each focus key blocked ~1 s (1.3-2.1 s when keys
  queue; 3.4 s at most). A profile: of 9.1 s in 9 focus messages, 5.4 s were the background cell's 0.4 s
  slice, which also ran after every new frame (it reads the frame's display limits). Optics and prefetch
  now run on timer ticks only (the light dose on every run): longest 1.7 s (once, the first 20 um step),
  then 0.6-0.8 s per key; exact images after 22 / 11 / 10 s (were 21 / 14 / 12 s).
- **One-pass Z-stacks (#153, 2026-12-28, computer B):** zebrafish, 63x oil, EGFP + mCherry, 19 planes
  83.25-92.25 um, 0.5 um steps, live view ready first. Headless Edge: main **196 s**, one pass **86 s**,
  longest slice 0.80 / 0.74 s. Native: 118.5 -> 47.0 s; one dye with its optics ready 29.1 -> 10.0 s
  (planes at most 1.8e-5 of the peak apart). After the sums, the 19 planes are recorded in ~2 s.
- **Stack computing estimate (#153 2b, 2026-12-28, computer B):** zebrafish, 40x dry, GFP, focus walked to
  61.5 um, 16 planes 61.5-69 um. Headless Edge: shown ~23 s, Acquire to Results 26 s (sums 19 s, recording
  3-4 s, timer pauses ~4 s); runs differ by ~30 % with the live images timed. Native: 63x oil, 2 colours,
  19 planes: 46.3 s estimated vs 43.1 s; 40x W 29.7 vs 30.9 s; worm 63x 36.8 vs 39.6 s.
- **Optics building (#153 step 3, 2026-12-28, computer B, headless Edge):** zebrafish, 40x dry, then
  63x oil (GFP), focus walked 1.5 -> 81.5 um in 20 um steps. Coverslip optics in all 30 -> 7.6 s;
  waits for the exact image 1 / 45 / 25 / 33 s -> 21 / 18 / 25 / 34 s (sum 104 -> 98 s; where the
  work lands varies between runs). Depth-step optics now dominate (~11-17 s per 20 um, ~0.9 s native
  per step): their integral needs the samples of hundreds of waves of aberration, and scipy's J0 is
  already faster than its asymptotic form in numpy (0.21 vs 0.67 s on a 931 x 6704 matrix). Ready-made
  tables were dropped: ~2 GB for the teaching microscope alone (user, 2026-12-28).
- **Live display (#153 step 4, 2026-12-28, computer B, headless Edge):** fixed cells, 3 channels, 40x;
  key press to picture on screen, timed in the page. Before, Python made the picture: grey and merged
  RGB, 3 thumbnails and PNGs (~270 ms in the browser: merge 78, merged PNG 120, grey 52, thumbnails 23).
  A focus step 778 -> ~510 ms; a thumbnail click 776-847 -> 558-574 ms (both including ~0.4 s of the
  test's mouse moves). Sending the raw data through marimo instead cost ~235 ms (JSON text), hence
  the frame channel.
- **Band spreading (#153 step 5, 2026-12-29, computer B, headless Edge):** the one-pass stack above
  (zebrafish 63x oil, 2 dyes, 19 planes): **91 -> 66 s**, longest slice 0.80 -> 0.68 s, live view ready
  53 -> 51.5 s. Timed parts before: spreading 39.6 s, adding planes 12.7 s (the loops a C kernel would
  replace: 55 %), drawing chunks 19.0 s, depth-step optics 11.6 s; after: spreading 15.6 s. Native
  per call 1.53 -> 0.78 ms (bands mostly 200-321 px).
- **Thick views at 40x dry (U16 step 1, 2026-12-29, computer B):** a single view's wait is not the
  optics there but drawing the specimen: a tissue's column intervals (`TissueLayer.columns`) depend on X
  and Y only, yet were computed for every chunk of planes (worm 20 um step, native: 4.9 of 9 s, the
  muscle shell 0.45 s per chunk). Now kept per layer and grid (`specimens._layer_columns`, LRU within
  `COLUMN_CACHE_MB` 128; one worm view at 40x needs ~70 MB). Images bit for bit as before. Native:
  worm first view / +20 / +40 um 9.8 / 10.4 / 2.6 -> 6.3 / 3.9 / 1.6 s; zebrafish 4.4 / 3.8 / 6.3 ->
  4.1 / 3.0 / 4.8 s; Arabidopsis 4.7 / 3.8 / 4.2 -> 4.6 / 3.4 / 3.6 s; bead block (no tissue layers;
  its time is the sums themselves) unchanged at ~2.8 s. Headless Edge, exact image: worm 14.5 / 11.9 /
  4.6 -> 11.8 / 6.6 / 3.0 s; zebrafish first view 22.4 -> 21.1 s, steps to 20 / 40 / 60 um 7.1 / 6.6 /
  6.6 -> 5.5 / 6.5 / 6.5 s. The zebrafish's first view takes ~5x its native time: step 2.
- **U16 step 2 (2026-12-29, computer B, headless Edge):** the zebrafish's 21 s first view in the session
  was a deep view: a specimen change kept the focus, and the worm before it had been left 20-40 um deep.
  Run in the page's Pyodide directly, the cold view at the surface takes 9.8 s (app: 12 s, the engine busy
  88 %); at 41.5 um 19.9 s: image sums 8.0 s (drawing chunks 2.1, their FFTs 2.4, adding 1.9), depth-step
  optics 5.4 s, coverslip optics 4.7 s (not shared between specimens). Now a specimen change returns the
  focus to `presets.START_FOCUS_UM` (+1.5 um; user, 2026-12-29): the zebrafish after the worm 21.1 ->
  12.6 s. Lesson: the menus cell reaches the focus drive through `stage_box`; naming it made marimo
  re-run the menus on every focus step, which reset the specimen to fixed cells.
- **Coverslip optics (U16 step 3, 2026-12-29, computer B, headless Edge):** a thick specimen's depth-0
  optics (`SlabOptics`: exact near OTFs + haze table, 30-45 MB and 1-1.9 s native per dye at 40x) were
  built per specimen. (1) Shared: the near OTFs depend on setup and plan only, and the haze nodes are one
  geometric series from the near window's edge, so the table of a larger offset holds a smaller one's rows
  exactly (`ImagerCache._shared_slab_optics`): the zebrafish's EGFP table serves Arabidopsis and the bead
  block, bit for bit. (2) While idle, after the view and the U12 lens integrals,
  `VirtualMicroscope.prefetch_thick_optics` builds the tables of the next thick specimen in the menu
  (`next_thick_settings`), kept by `build_optics`, at most `THICK_PREFETCH_MB` 100 and never past the
  cache budget (after a worm view at 40x the cache holds ~330 of 400 MB). (3) Choosing its exact dyes
  rasterized each dye for its peak density (Arabidopsis 1.7 s native, one unsliced block); the thick
  specimens' values are now precomputed (`peak_densities.py`, scripts/make_peak_densities.py; a test
  fails on a stale table). Native: zebrafish after the worm 4.9 -> 1.9 s, longest idle slice 318 ms.
  App session, 60 s idle before each choice, choice to exact image: worm 12.2 -> 11.1 s, zebrafish
  11.6 -> 6.6 s, Arabidopsis 10.1 -> 7.1 s; idle stalls max 687 -> 670 ms. What is left of a first
  thick view is drawing the specimen.
- **Band-only chunk FFTs (tried and dropped, 2026-12-30, computer B, native):** a deep chunk keeps only
  its band of the 2D spectrum, so a two-pass transform (rows, then only the band's columns) would skip
  work. Same images, but slower: the bands are mostly wide (108-302 of 321 columns at 40x), and per chunk
  band 108 15.9 -> 12.6 ms, 220 18.3 -> 18.6, 300 19.5 -> 21.9 ms. Zebrafish 40x at 41.5 um: the 47 chunks'
  transforms 0.72 -> 0.93 s, while drawing them takes 1.53 s; drawing is the target if this matters.
- **Lens prefetch (U12, 2026-12-29, computer B, headless Edge):** a lens's first view waited for its
  diffraction integral (`ProfileBuilder`, 1-5 MB per lens, medium and colour; 63x under air 6.4 s of
  7.9 s in Pyodide). When the view's own work is done, the idle cell now runs
  `VirtualMicroscope.prefetch_optics`: it computes only these shared integrals (never imagers, so the
  view's tables stay) for `likely_next_settings` - the right medium for this lens, then the other
  turret lenses nearest first (phase-contrast twins share their lens's integral; slab-planned views
  have none). The integrals are kept within `ImagerCache.PROFILE_CACHE_MB` 64 (all lenses under air
  ~45 MB); the prefetch stops at 80 % of it and never evicts, so it cannot thrash, and drops integrals
  no longer wanted. All lenses take ~18 s natively. App session, 60 s idle before each click, click to
  exact image: 63x oil under air 8.6 -> 1.5 s, oil added 5.1 -> 2.5 s, 100x 4.5 -> 2.5 s, back to 40x
  4.0 -> 1.5 s; idle stalls max 772 -> 620 ms. Found on the way: the view prefetch also built the
  imagers of light dyes (drawn by the preview engine), which evicted the view's exact imager, so it
  never reported done; it now loops over the exact dyes only.
- **Full browser speed test** (after Phase 1 and 2, 2026-12-24, computer B, headless Edge): zebrafish,
  63x oil, EGFP + mCherry.
  - Z-stack 0-100 um, 2 um steps (51 planes x 2 colours): **641 s (10.7 min)**; first view 35.5 s; planes
    10 / 20 / 30 / 40 / 50 done after 71 / 167 / 282 / 449 / 619 s (deeper planes cost more); slices median
    452 ms, p95 661 ms, max 829 ms. Optics cache 842 MB, worker heap afterwards 2160 MB.
  - Deep views (fresh page, coarse focus, both colours), exact image counted from page open: zebrafish
    101.5 um ~223 s (was ~24 min before Phase 1), worm 41.5 um ~184 s (was ~11 min), bead block 61.5 um
    ~152 s (was ~12 min); 50-80 s of that after the focus reaches the depth. Heap 1636 / 1145 / 1329 MB
    (were 1514 / 1199 / 1406). The cache passes its 400 MB budget (~1 GB for the zebrafish) because one
    deep view needs that much; it did before Phase 1 too.
- **Stack checks** (U14 step 1, 2027-01-01, computer B, headless Edge, the same stack as above): **2131 s**
  on main (after #153's block engine), 3.3x the 2026-12-24 time. Each 0.4 s slice calls `build_optics`
  with all 64 frames of a block (32 planes x 2 colours; it must, or finished depth-step tables are
  dropped), and one pass of its checks cost 210 ms natively: `PHOTON_CACHE_SIZE` (64) was smaller than a
  block plus the view, so the photon, imager-key and dye lists were recomputed on every pass; natively
  the stack stalled at plane 21 for 50 min. Caches of 1024 entries and remembered `_imager_key`,
  `exact_dyes` (cleared by `set_view`) and `_needed_steps`: native 103.5 s; browser **249 s**, first
  view 8.1 s, slices median 444 ms, max 694 ms. All are pure functions of the settings: images identical.
- **Tissue band cut and coarse near planes** (U14 step 2, 2027-01-01, computer B). A deep zebrafish view
  (63x oil, 101.5 um) spent ~50 % natively drawing near-window chunks, ~26 % on depth-step optics and
  ~20 % on the near sums. At `BAND_CONTRAST` 1e-3 almost every deep chunk needs the full band, so a
  coarse grid alone gained nothing (4 of 127 chunks narrow enough). Tissue without beads or clouds now
  uses `TISSUE_BAND_CONTRAST` 1e-2, and a chunk whose band fits in `NEAR_COARSE_BAND_FRACTION` 0.25 of a
  coarser grid is drawn there. 1e-2 for every specimen lost ~25 % of a faint bead (visible), so beads and
  clouds keep 1e-3. Native deep views: zebrafish 20.5 -> 14.0 s, worm 13.3 -> 10.7 s, bead block
  unchanged; largest difference 0.21 % of the peak. Stack vs live view: up to 1.2e-3 (leaf 40x water),
  test tolerance 2e-3 for tissue. Browser (exact image after the focus arrives): zebrafish 63.3 -> 58.3 s,
  worm 28.1 -> 25.1 s, bead block 45.2 -> 43.2 s; 0-100 um zebrafish stack 249 -> 201 s (slices median
  438 ms, max 666 ms). The browser gain is much smaller than natively: another part dominates there.
- **Browser profile of a deep view** (U14 step 3, 2027-01-01, computer B): the zebrafish 63x oil view at
  101.5 um profiled inside the app's Pyodide worker takes 42.9 s of engine time (native 14-16 s; the app
  adds ~15 s). `_transfer_pieces` took 7.5 s (native 0.29 s, 26x) and `halo_transfer_steps` 2.2 s: both
  are NumPy `@`, which has no BLAS in Pyodide. SciPy's `dgemm` on the transposed (Fortran) views needs no
  copy: 16 x 3000 x 2000 630 -> 40 ms in the browser, equal natively; `sgemm` gains nothing there.
  `psf.matrix_product` now serves the transfer pieces, the halo, the Hankel rows, the Gaussian-preview
  OTFs and the PSF integral (natively 431 -> 265 ms for one 63x call; in the browser its BLAS work stays
  ~7 s). Engine time 42.9 -> 33.1 s; images identical (0.000 %). In the app, exact image after the
  focus arrives: zebrafish 58.3 -> 49.2 s, worm 25.1 -> 22.1 s, bead block 43.2 -> 38.2 s; 0-100 um
  zebrafish stack 201 -> 166 s (slices median 447 ms, max 644 ms). Left in the browser profile: the PSF
  integral ~10 s (BLAS and J0, 2-4x native), plane FFTs 4.8 s (pocketfft, ~3x native), specimen
  depositing ~5.7 s, chunk bookkeeping ~2.3 s.
- **The app's deep view** (U14 step 4, 2027-01-02, computer B): `build_optics` wrapped inside the running
  app: slices of ~470 ms with ~13 ms gaps (4-5 s in all), so the app adds little. Its zebrafish starts
  with DAPI, GFP and mCherry (`default_channels`), which the engine profiles above left out: 3 channels
  take 49 s in the browser (natively 21-23 s), 4 deep engines: EGFP 522, mCherry 612 and the yolk twice
  (455 nm in DAPI, where its broad emission also counts as an own channel, and 525 nm). Every dye now
  takes its home cube's wavelength in all single-band cubes (`spectra.imaging_wavelength_nm`; only the
  yolk changes): natively deep 21.1 -> 14.9 s, at 11.5 um 7.2 -> 4.8 s; DAPI yolk within 0.13 % of its
  peak (0.025 % at 11.5 um); EGFP deep within 0.59 % (3 engines share the detail budget instead of 4).
  In the app, exact image after the focus arrives: 33.2 and 35.2 s (before 49-58 s, one run 32 s);
  heap 1.1 GB (was 1.2-1.3). `slab_plans.py` regenerated (the yolk's 455 nm plans are gone). Worm and bead block unchanged. Tried and rejected: depth steps twice
  as coarse (`FIRST_STEP_RMS_WAVES` 0.2): no gain natively, single beads up to 19 % of the peak off.

## 5. Design notes for larger features (built and planned; the status is in each heading)

### 5.1 N1: live cell with single mRNAs (MS2 / MCP-GFP) — built (#146, #148)

- **Teaches:** motion blur vs exposure (D = 0.1 µm²/s moves 0.14 µm in 50 ms, 0.45 µm in 500 ms); few
  photons per spot (~33 MCP-GFP per mRNA, 24 MS2 sites); signal vs background (free nuclear MCP-GFP);
  spots leaving the ~0.6 µm depth of field within ~1 s; step-wise bleaching of single spots.
- **Numbers to verify in the full texts:** cytoplasm 0.10, nucleus 0.02 µm²/s (RNA 2020); β-actin
  0.35 (Wu, Chao & Singer 2012; the abstract's "mm²/s" is likely µm²/s); an immobile fraction (ER
  translation, Voigt 2017); bursting transcription sites (one or two per nucleus). Typical values: PROJECT §5.
- **Built in N1a (`mrna.py`):** U2OS-like cells at 40 % confluency; free MCP-NLS-GFP as a nuclear glow
  (cytoplasm ×0.1). Each cell has one or two transcription sites (40 % two), switching on and off
  (telegraph model) and starting RNAs at a rate set by the cell's expression (log-normal). Nascent RNAs
  stay ~60 s at the site, then walk in the nucleus; a step across the envelope exports with 5 %. In the
  cytoplasm they bind and unbind immobile sites and decay (1 h). Walks are confined by rejection (with a
  sideways retry: the lamella is thin) against the cell's shape sampled on a 0.25 µm grid. GFPs per
  mRNA are binomial; bleaching is per GFP with the local light (spots bleach in steps).
- **Only cells near the view are simulated**, each with its own seeded generator (the same story
  whichever cells were looked at before), created in steady state when first seen. After a pause a
  cell jumps (decay, new mRNAs, nuclear turnover), walks the last 20 s in 1 s steps and the last 5 s in
  fine steps (0.1 s at 63x; up to 1 s for coarse pixels, half a pixel per step). The clock is the
  phototoxicity tracker's.
- **Motion blur:** each frame walks every spot back from its present position over the exposure, with
  enough samples (≤ 12) that it moves ≤ 0.08 µm (or half a pixel) between them. A point scan records
  each spot once, at its line's time.
- **Spot layer (`point_sources.py`):** the image is linear, so the spots are drawn on top of the cached
  static image (light ×illumination, not the static survival map). Per specimen plane and focus key a
  stamp is kept: a sharp core (PSF × a cos² taper, 33×33 internal pixels, at quarter-pixel phases,
  binned to camera pixels) plus a coarse halo (the rest, 4×4 blocks, FFT-convolved, interpolated onto
  the camera). Focus blending and depth steps are those of the static image, so spots match beads of
  the specimen within 1 % of the peak (tests). Quick previews use the nearest pixel and linear focus
  weights (the coarse grid would ring, cubic weights cut dark holes). Works with both imagers.
- **Cost (native, B):** ~80 ms per frame at 63x, ~120 ms at 40x and 10x (half walking, half drawing).
- **In the app (N1b):** with the shutter open a moving specimen gets a new live frame on every tick of
  its own 0.25 s live timer (on the page only then; marimo merges ticks that arrive while Python is
  busy, so a slow computer gets fewer frames, not a queue); the focus prefetch waits meanwhile. Browser,
  computer B, 63x: 3.3-3.6 frames per s at the start light, 4 at 2 mW / 20 ms on the disk (was 2 with
  the 0.5 s idle tick). Python is then busy ~0.25-0.4 s per frame, so a click waits one frame at most
  (≤ 0.4 s), once ~1.2 s just after a microscope change (the spots' PSF pieces for its optics). Of a
  frame, the image itself is ~25 ms and camera noise ~25 ms; the rest is marimo running ~9 cells and
  sending ~90 messages (a profile in the browser; the readout table's Markdown is only ~2.5 ms native).
- **Light (N1b):** at the usual start light (~0.7 W/cm²) an in-focus spot has ~7 photons at its peak
  (SNR ~2.6 at 100 ms); ~1 mW / 50 ms on the teaching microscope (36 W/cm²) gives ~280 (SNR ~15). The
  disk's large field needs tens of mW: at 10 mW only ~7 W/cm² (SNR ~5.5), hence its 20 and 50 mW steps.
- **Later (option C):** heterogeneity, track export for TrackMate.
- **Sources:** Horvathova et al., *Mol Cell* 2017 (pubmed 29056324); Voigt et al., *Cell Rep* 2017
  (pubmed 29281824); Wilbertz et al., *Mol Cell* 2019 (bioRxiv 332502); Wu, Chao & Singer, *Biophys J*
  2012 (PMC3379624); split-GFP MS2, *RNA* 26:101 (2020); MS2/MCP reviews (PMC8950302).

### 5.2 T1: time-lapse — built (T1a-T1d, #149-#158)

Acquire records N frames every Δt into Results, with a frame slider, a time readout and a multi-page
TIFF with the interval; cost shown first as for stacks; an "Acquire as time-lapse" switch next to
"Acquire as Z-stack" (both = 4D, later). Reuses the stack recording, viewer and export.

- **Engine (T1a, `timelapse.py`):** a `TimeLapsePlan` (frames, interval; 0 = as fast as possible, the
  interval is never shorter than one image cycle). Per frame: every channel, that frame's light
  (`illuminate` for one cycle), then the dark gap on the sample's clock (`let_time_pass`): the light is
  on only during the exposures, so the same frames bleach the same at any interval, while living cells
  and moving mRNAs get the real time in between.
- **Real time:** the recorder records frame i once i × interval of wall-clock time has passed since the
  first, never earlier; between frames `step` does nothing (the browser is free). If a frame takes
  longer than the interval to compute, the next one follows at once: the sample times stay exact and
  the recording is slower than real time (`TimeLapse.wall_s` > `duration_s`). `record_timelapse` skips
  the waiting for tests and scripts.
- **Cost:** duration, light-on time (frames × cycle), bleaching estimate and dose as for stacks
  (`zstack.remaining_after`). Frames × channels share `ZSTACK_FRAME_LIMIT`.
- **Kymograph:** one image row through time (`xz_section` along time); a still spot draws a vertical
  line, a moving one a slanted or wandering line, a bleaching one fades, a single molecule in one step.
- **Export:** one multi-page TIFF per channel with `frames`, `finterval` (s) and the pixel size, so
  Fiji opens it as a calibrated time series; metadata (schema 3) with the frame times and the
  recording's wall-clock time.
- **App (T1b):** the *Z & time* tab holds both acquisition modes (both on is refused). The recording
  cell steps the recorder on the 0.5 s idle tick with a 0.4 s slice; between due frames a step does
  nothing, so the page stays responsive. Each new frame is shown live (the image cell shows the
  recorder's latest frames instead of a new exposure). Cancel keeps the frames so far
  (`result(stopped=True)`). Results: frame slider, max projection over time, kymograph (each frame a
  band of `kymograph_rows_per_frame` display rows). Browser, computer B: 30 frames at 0.5 s took 15 s
  (real time); 5 frames at 1 s ~4 s.
- **Approximate tracks (T1c, `tracking.py`),** drawn on the max projection over time dimmed to 40 %:
  - Detection per frame: band pass (Gaussian σ 1 px minus a σ ≈ 6 px background made of two box
    filters); local maxima (5 × 5) above 5 × the local noise (1.4826 × MAD in 32 px blocks, so the
    noisier MCP-NLS nucleus gives no false spots); 3 × 3 centroid.
  - Linking: greedy nearest pairs between consecutive frames within `TRACK_MAX_JUMP_UM` = 1 µm, each
    spot once; no gap closing; tracks under 3 frames dropped. Cytoplasmic mRNAs (D = 0.1 µm²/s) move
    √(4DΔt) ≈ 0.2 µm in 0.1 s, 0.9 µm in 2 s: at 2 s the links mix up (visible as a tangle), the lesson.
  - Colour: the step from frame k to k + 1 has frame k's time on one scale for the series, blue
    (0.15, 0.45, 1.0) through grey-blue to yellow (1.0, 0.84, 0.12): colour-blind safe, no dark stop.
  - One channel only (alone or the only one); a merge shows the max projection in channel colours.
    The note under the picture says the tracks are approximate (TrackMate does better).
  - Cost: ~20 ms per frame natively; browser, computer B: 50 frames shown 2.4 s after choosing the view
    (once per channel, then kept), so ~25 s for 600 frames.
  - Replay: the frame slider keeps the keyboard focus, so ← / → steps frames, not the focus drive;
    ~0.5 s per step, fast presses are merged.
  - *Show tracks* (T1d, after trying it: drawn tracks alone give no feedback to the data): the tracks
    half transparent (`TRACK_OVERLAY_OPACITY` 0.5) over the single frame, with a marker on the colour bar
    at the frame's time, so stepping through the frames shows each spot moving along its track; off by
    default. Browser, computer B, 63x, 1 mW, 50 frames: ~170-180 tracks, shown 1.9 s after switching on.

### 5.3 C3: microscope choice at start-up — planned, not built

Measured 2026-12-15: the browser build is 25 MB, almost all marimo's own JavaScript; the simulator's
package is 0.2 MB; Pyodide, numpy and scipy come from a CDN and are cached. Separate builds per
microscope would barely shrink the download; memory and start-up work are already spent only on what
is in view. Recommended: one app with a start-up chooser (lazy engines), optionally a teacher link
`?microscope=...`; separate builds only if R7 measurements demand it.

### 5.4 C2b (planned, optional) and C1c (built, #159)

- C2b: stripes when the exposure is shorter than ~2 disk sweeps; a disk bypass (widefield) switch.
- **C1c (line time skew, built 2026-12-28; the user chose the stage shear):** each line is scanned at its
  own time, top line first (`scan.line_times_s`). The mRNAs already got their line's time in N1a, but a
  spot spans 3-5 lines scanned within milliseconds (it moves ~0.01-0.05 µm meanwhile): invisible. What
  shows it is the stage moved during a slow scan.
  - Model: a scan clock advances with `let_time_pass` (the live view passes the wall time); each
    point-scan view keeps its stage path, the positions of its live frames within one frame time (at
    most 64) with clean pictures for at most 8 (the newest and older ones spread over the move). The
    stage moves in straight lines between them; line r reads, bilinearly, the newest picture that
    covers its view (`scan.scanned_while_moving`; two pictures cover a straight move). Detector noise is
    added afterwards, as for any frame. A still stage returns the frame unchanged.
  - Not modelled: skew along a line (pixels microseconds apart), the bidirectional scan's alternating
    direction, the extra time of line averaging within a line (all inside the line's time).
  - Seen (native, cytoskeleton, 40x, 8 µs: 2.2 s per frame, frames every 0.3 s): a 20 µm/s drag leans the
    cells by ~44 µm across the field (x) or squeezes them (y); 5 µm/s gives a slight lean (11 µm).
    Cost: ~24 ms per frame natively while the stage moves (8 pictures), nothing when it is still.

### 5.5 Guided challenges — designed 2027-01-02, not built (for the user to work through)

Criteria (user, 2027-01-01, PROJECT §3.2): each challenge teaches an essential microscope component or a
general concept (magnification vs resolution, the trade-offs of imaging) for one of three groups; it is
designed from what a microscopist must understand, also where the simulator falls short (marked, not
dropped). The user works through them as a real-world test; what is missing becomes roadmap items.

**How to read a challenge.** *Start*: the settings a teacher link or the challenge would set. *Task*: what
the student is told. *Pass*: a check on what the student saved to Results (its metadata, or its raw TIFF);
thresholds are first guesses, to tune when tested. *Learns*: the point, in one line. *Simulator*: ✓ it can be
done and checked today; ◐ it can be done, but the check needs a missing tool (for the user's test now: Fiji
on the downloaded TIFF); ✗ the physics is missing (the challenge says what would be needed).

**Testing them now, by hand:** set the *Start* yourself, do the task, save to Results, and check *Pass* in
Results → Details and the metadata JSON (or Fiji). Note anything that felt wrong, missing or unclear.

#### Beginner: the microscope's parts and the image as data

- **B1 Find the sample and focus it** (focus drive, objectives, parfocality, depth of field)
  - Start: fixed cells, 10x, focus +60 µm above the cells, shutter closed.
  - Task: find the cells at 10x with the coarse knob, then switch to 40x and 63x oil and refocus with the fine knob.
  - Pass: a 63x image in Results whose focus is within ±0.3 µm of the cells' best focus.
  - Learns: start low and wide; a higher NA has a much thinner in-focus depth (10x ~6 µm, 63x oil ~0.4 µm; Details show it); oil goes on before the 63x.
  - Simulator: ✓ (parfocal offsets and the immersion drop are modelled).
- **B2 Magnification is not resolution** (objective NA, the Rayleigh limit)
  - Start: sub-resolution multi-colour beads, 10x.
  - Task: make two touching beads appear as two. Try the display zoom, then 40x/0.75, then 63x/1.40 and 100x/1.45.
  - Pass: a saved image where the pair is resolved (a dip of >= 20 % between the peaks), and the student names what made the difference (NA, not magnification).
  - Learns: resolution is 0.61 λ/NA; 100x/1.45 resolves barely better than 63x/1.40 (empty magnification); enlarging the display adds no detail.
  - Simulator: ◐ no known bead pair at a set spacing, and no line profile to see the dip. Needed: bead pairs at 0.2-0.5 µm (or a resolution target), and a line-profile tool.
- **B3 Fill the camera, do not clip it** (exposure, laser power, camera dynamic range, histogram)
  - Start: fixed cells, 40x, GFP only, exposure 5 ms.
  - Task: get the brightest structures to half or more of the camera's range without saturating a pixel.
  - Pass: `saturated_percent` 0.000 and `brightest_pixel_adu` >= 50 % of `saturated_from_adu`.
  - Learns: the histogram and Hi/Lo show clipping that a pretty display hides; clipped pixels lose their value for good.
  - Simulator: ✓.
- **B4 The display is not the data** (display range, auto contrast, raw TIFF vs PNG)
  - Start: fixed cells, 40x, a dim GFP image (low power).
  - Task: make the image look bright on screen without changing the acquisition; then save it and compare the raw TIFF with the PNG.
  - Pass: two Results items with identical acquisition settings and different `display_black_white_adu`; the student says which file keeps the measured values.
  - Learns: contrast stretching changes only the view; measure on raw data; auto contrast makes a noisy empty image look like signal.
  - Simulator: ✓.
- **B5 Where is the noise from?** (shot noise, read noise, exposure vs power vs binning)
  - Start: live cells, 40x, GFP 0.02 mW, 20 ms.
  - Task: reach a signal-to-noise ratio of 10 in the mitochondria in three ways (longer exposure, more power, 2x2 binning) and compare what each costs.
  - Pass: three images with SNR >= 10 in a marked region; the student names the cost of each (time, light dose, resolution).
  - Learns: photons set the SNR (√N); binning buys SNR with pixel size; more power also costs bleaching and damage.
  - Simulator: ◐ no region measurement in the app. Needed: an ROI tool (mean, standard deviation, SNR).
- **B6 Light only when needed** (shutter, photobleaching)
  - Start: fixed cells, 63x oil, photobleaching on, focus 10 µm off.
  - Task: focus and take a three-colour image while keeping most of the fluorescence.
  - Pass: every dye's `fluorescence_remaining_percent` >= 90 after the saved image.
  - Learns: every second of light bleaches; focus at low power or in transmitted light, close the shutter while thinking.
  - Simulator: ✓.
- **B7 Three colours, each in its own channel** (filter cubes, excitation, emission, bleed-through)
  - Start: fixed cells (DAPI, EGFP, mCherry), 40x, one channel.
  - Task: make a three-colour image in which no dye shows up in another dye's channel and no channel saturates.
  - Pass: sequential channels with the matching cubes; bleed-through into each channel <= 2 % of its own dye's signal; no saturation.
  - Learns: a cube is excitation filter + dichroic + emission filter; spectra overlap; sequential acquisition avoids cross-excitation.
  - Simulator: ◐ bleed-through is simulated, but no readout gives it. Needed: a per-channel "other dyes' share" in Details, or single-dye control slides.
- **B8 See unstained cells** (transmitted light, condenser, phase contrast, DIC)
  - Start: fixed cells, transmitted light, brightfield, condenser aperture fully open.
  - Task: make the unstained cell edges clearly visible at 40x.
  - Pass: phase contrast with the ring that matches the objective (Ph2 with 40x Ph2), or DIC; the student explains why closing the aperture raises contrast but costs resolution.
  - Learns: transparent cells change phase, not brightness; the condenser ring must match the objective's phase plate.
  - Simulator: ◐ phase, DIC and the condenser aperture are modelled; Köhler illumination (field diaphragm, condenser height and centring) is not. Needed for the full lesson: a Köhler alignment step.
- **B9 Pixels small enough** (camera pixel, magnification, Nyquist sampling, binning)
  - Start: beads, 63x oil, binning 2x2.
  - Task: decide whether the pixels sample the resolution, and fix it; then say whether 2x2 binning is fine at 10x.
  - Pass: a 63x image with pixel <= the Nyquist pixel shown in Details; the right answer for 10x (no: there even 1x1 slightly undersamples, a 0.65 µm pixel against a ~0.46 µm Nyquist pixel).
  - Learns: the pixel at the sample is sensor pixel / magnification; resolving needs about two pixels per resolution element.
  - Simulator: ✓ (Details show the pixel against Nyquist).

#### Experienced: trade-offs in real experiments

- **E1 Keep the cells alive** (phototoxicity, wavelength, dose, time-lapse)
  - Start: live cells (Hoechst, EGFP, mito-mCherry), 63x oil, all channels at high power.
  - Task: record a 5-minute time-lapse of the mitochondria, one frame every 10 s, in which the cells stay healthy, with a usable image.
  - Pass: no fragmenting or blebbing cells at the end (`phototoxicity`); SNR >= 5 in the mitochondria.
  - Learns: damage follows dose × wavelength (405 nm ~40x worse than 488 nm); skip the channels you do not need; longer intervals and lower power save the cells.
  - Simulator: ✓ for the damage; ◐ for the SNR (ROI tool).
- **E2 A Z-stack that is sampled, not oversampled** (axial resolution, Nyquist in z, bleaching)
  - Start: fixed cells, 63x oil, photobleaching on.
  - Task: record the whole cell in 3D with the right step and range, and keep 80 % of the fluorescence.
  - Pass: step <= the axial Nyquist step and >= half of it; the range starts and ends outside the cell; `fluorescence_remaining_percent` >= 80.
  - Learns: too fine a step wastes light and time, too coarse misses detail; the XZ view shows the elongated PSF.
  - Simulator: ✓.
- **E3 The refractive index matters** (immersion, mounting medium, spherical aberration, focal shift)
  - Start: 3 µm microspheres in water, 63x oil.
  - Task: compare the spheres in water and in mountant with the 63x oil and the 40x/1.20 water lens; explain the shapes in the XZ view and the measured vs real depth.
  - Pass: an XZ view of each case; the student picks the water lens for the aqueous sample and states the focal shift (oil lens into water ~0.88).
  - Learns: a mismatch stretches and blurs the PSF with depth, and the focus moves less in the sample than the stage says.
  - Simulator: ✓ (the 3 µm spheres and the medium mismatch are modelled). Not modelled: coverslip thickness and the correction collar (needed for the "#1.5 coverslip" lesson).
- **E4 Haze in thick tissue** (optical sectioning: widefield vs spinning disk vs point scan)
  - Start: *C. elegans*, 40x/1.20 water, 30 µm deep, teaching microscope.
  - Task: get a crisp image of the muscle at that depth and compare the three microscope types at equal light dose.
  - Pass: an image whose background haze is <= 20 % of the muscle signal; the student ranks speed, dose and sectioning of the three.
  - Learns: widefield collects out-of-focus light; a pinhole rejects it at the price of signal and speed; the spinning disk sits in between (pinhole crosstalk in thick samples).
  - Simulator: ◐ all three are modelled; the haze ratio needs the ROI tool.
- **E5 How big should the pinhole be?** (pinhole, Airy units, signal vs sectioning)
  - Start: thick bead block, point-scanning confocal, 63x oil, pinhole open.
  - Task: find the pinhole that gives the best sectioning for acceptable signal, then repeat at 10x.
  - Pass: an image at 0.8-1.2 AU at 63x; the student explains why a fixed pinhole in µm means a different AU per lens and colour.
  - Learns: below ~1 AU the signal drops fast for little gain; the smallest pinhole is not the best.
  - Simulator: ✓.
- **E6 Fast enough for the movement** (exposure, motion blur, temporal sampling, tracking)
  - Start: live cells with single mRNAs, 63x oil, 500 ms exposure.
  - Task: record a time-lapse in which single mRNAs can be followed.
  - Pass: >= 30 tracks found (T1d) with exposure <= 50 ms and an interval <= 0.2 s.
  - Learns: a spot moving 0.45 µm during a 500 ms exposure smears; short exposures need more photons per frame; sample in time faster than the motion.
  - Simulator: ✓.
- **E7 Comparable images** (reproducibility: fixed settings, metadata)
  - Start: a Results item saved by the teacher (its metadata JSON given).
  - Task: take an image that can be compared quantitatively with the teacher's: same microscope, lens, light, exposure, camera mode and display-independent data.
  - Pass: all acquisition settings in the metadata equal to the reference.
  - Learns: quantitative comparison needs identical acquisition; never auto-scale data you want to compare; the metadata is the lab notebook.
  - Simulator: ✓ (needs a "compare with reference" check to be automatic).
- **E8 Even illumination** (flat field, background, dark frame)
  - Start: fixed cells, 10x, the laser widefield.
  - Task: measure how uneven the illumination is and correct an image for it.
  - Pass: a dark frame (shutter closed) and a flat reference in Results; a corrected image whose corners are within 10 % of the centre.
  - Learns: laser fields are brighter in the centre; the camera offset must be subtracted; a flat-field reference corrects both.
  - Simulator: ◐ the uneven field and the dark frame are modelled; no uniform fluorescent slide to take a flat reference, and no way to correct in the app (post-processing is out of scope, so the correction is done in Fiji).

#### Advanced: instruments at their limits

- **A1 Set up the point detector** (PMT gain, offset, dwell, averaging, photon counting)
  - Start: point-scanning confocal, fixed cells, gain 800 V, offset 0 %.
  - Task: get the best image in 2 s per frame, without clipped pixels at 0 or at the top.
  - Pass: no pixels at 0 and none at 2^bits - 1; frame time <= 2 s; the student explains why more gain does not improve the SNR.
  - Learns: the gain amplifies signal and noise alike (excess noise); the offset keeps the noise floor visible; only photons (power, dwell, averaging) raise the SNR.
  - Simulator: ✓ for clipping; ◐ for the SNR (ROI tool).
- **A2 Measure your resolution** (PSF, FWHM, theory vs practice)
  - Start: sub-resolution beads, 63x oil and 100x oil.
  - Task: measure the lateral and axial FWHM of a bead and compare them with 0.51 λ/NA and the axial formula; then with a mismatched medium.
  - Pass: FWHM within 15 % of theory with matched immersion; the student explains the mismatch.
  - Learns: the PSF is a measurement, not a number on the lens; sampling and noise limit how well it can be measured.
  - Simulator: ◐ the PSF is exact; the measurement needs a line-profile or Gaussian-fit tool (Fiji now).
- **A3 Image 100 µm deep in a zebrafish** (scattering, depth aberration, lens choice, sectioning)
  - Start: zebrafish, 63x oil, 100 µm deep.
  - Task: get the best image of the muscle at 100 µm with any microscope, lens and settings.
  - Pass: the water lens or a confocal chosen; contrast better than the 63x oil widefield at equal dose (ROI ratio).
  - Learns: oil into water loses NA and focus with depth, scattering removes ballistic light, sectioning removes haze; each choice has a cost.
  - Simulator: ◐ scattering and depth aberration are modelled; contrast needs the ROI tool. Not modelled: two-photon (the real answer for deeper imaging; out of scope?).
- **A4 More laser is not more signal** (fluorophore saturation, the linear regime)
  - Start: point-scanning confocal, beads, 63x oil, low laser power.
  - Task: find the laser power above which the signal stops rising linearly, and say what is lost there.
  - Pass: an image below the saturation onset (`saturated_signal_fraction` <= 0.1) with the best SNR; the student names the resolution loss above it.
  - Learns: at k_exc · τ ~ 0.1-1 the dye saturates; more power then only bleaches and blurs.
  - Simulator: ✓.
- **A5 Zoom, pixel size and dose on the scanner** (scan zoom, Nyquist, dose per area)
  - Start: point-scanning confocal, fixed cells, 63x oil, zoom 1.
  - Task: sample a small structure at Nyquist by zoom and explain what happens to the dose.
  - Pass: pixel <= the Nyquist pixel; the student states that the same power on a smaller field is more dose per area and more bleaching.
  - Learns: on a scanner, zoom sets the pixel (no camera pixel); oversampling by zoom costs dose.
  - Simulator: ✓.
- **A6 Simultaneous or sequential?** (speed vs crosstalk on the confocal)
  - Start: point-scanning confocal, live cells, EGFP and mCherry, both lasers on.
  - Task: record both colours as fast as possible with crosstalk below 5 %.
  - Pass: frame switching (sequential) or a detector split that keeps crosstalk <= 5 %, at the shortest cycle time.
  - Learns: simultaneous detection halves the time but lets 488 nm excite mCherry and EGFP's tail reach the red detector.
  - Simulator: ◐ sequential and simultaneous modes exist; crosstalk needs the per-channel share readout (as B7).

#### Missing pieces found while designing (candidates, the user decides)

- **Measurement tools** (most ◐): an ROI readout (mean, standard deviation, SNR, ratio of two regions) and a line profile; later a Gaussian fit for FWHM. They measure, they do not process the image, so they fit "acquisition only".
- **A bleed-through readout** per channel (the share of other dyes), or single-dye control slides.
- **Known test targets:** bead pairs at set spacings (or a resolution target), a uniform fluorescent slide for flat fields.
- **Challenge machinery:** a start state per challenge (teacher link), pass checks on Results items, a reference-metadata comparison (E7), hints that respect the Didactic-hints switch.
- **Physics not modelled:** Köhler alignment (field diaphragm, condenser centring and height), coverslip thickness and correction collar, chromatic shift between channels, stage drift, two-photon excitation.

#### Coverage

| Component or concept | Challenges |
|---|---|
| Objective (NA, immersion, magnification) | B1, B2, B9, E3, A2, A3 |
| Light source and dose | B5, B6, E1, A4 |
| Filters (cubes, dichroics, emission) | B7, A6 |
| Condenser and transmitted light | B8 |
| Camera (exposure, dynamic range, noise, pixels, binning) | B3, B5, B9, E8 |
| Point detector and scanner | A1, A5, A6 |
| Pinhole and sectioning | E4, E5, A3 |
| Magnification vs resolution | B2, B9, A2 |
| Sampling (xy, z, time) | B9, E2, E6, A5 |
| Signal vs noise vs speed vs dose | B5, E1, E6, A1 |
| Bleaching and phototoxicity | B6, E1, E2 |
| Display vs data, reproducibility | B4, E7, E8 |
| Thick samples (index, scattering, depth) | E3, E4, A3 |

## 6. Verified behaviour (regression list, bug hunt 2026-12-14)

Usable NA never above the design NA or the index under the lens; matched immersion gives no
aberration; the lens stops at the coverslip; parfocal offsets −0.8 to +3 µm; bleach maps move with the
stage and are kept when photobleaching is off; live-cell dose rises with bleaching off and stays
constant in the dark; transmitted light neither bleaches nor doses; no jumps at the slab / far-haze
hand-over (≤ 5 % between neighbouring focus steps); MIP equals the per-pixel maximum; raw TIFFs equal
the camera ADU (offset kept), calibrated correctly with 2x2 binning and in Z; snapshot metadata
matches the settings.
