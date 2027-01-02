# Project: status, plan and decisions

**This is the one place to look** for where the project stands, what comes next, what is open and
what the user has decided. Physics and engineering background (models, assumptions, measurements)
is in [DESIGN.md](DESIGN.md); the coding rules are in [CLAUDE.md](../CLAUDE.md); what the app does is
in the [README](../README.md).

- **Keep it short.** One line per finished item in §8; details go into the pull request.
- **IDs are stable** (C1b, U14, Q5, ...): use them in branch names, commits and PRs.
- **Update §1 before leaving a computer**, and tick items in §3 as their PRs are merged.
- Older planning files (AUDIT, HANDOFF, CONFOCAL_PLAN, IDEAS, SPEC, TWO_MACHINE_WORKFLOW) were merged
  into this file and DESIGN.md on 2026-12-20; their full text is in git history.

---

## 1. Status

*Last updated: 2027-01-02 on computer B.*

- **`main`:** everything up to PR #187 merged (confocal engines, spinning disk, point-scanning confocal
  C1a, C1b parts 1 and 2, the docs cleanup, G4, Phase 1, Phase 2, the full browser speed test, N1,
  the water-lens crash fix, T1a, T1b, the time-lapse browser-test fix, T1c, the issue plans §3.1b, T1d: T1 done, C1c, issues #151, #155, #152 and #153 (PRs #162-#167), G1, P7, P10, U16 steps 1-3, U12, the P5-P11 cleanup, U17, U8, U10 with D3, the tab-race fix, U6 + U7, the Specimen menu width, the guided-challenge criteria, U14/U15).
- **Open branch:** `docs/guided-challenges` (the challenge designs, DESIGN §5.5).
- **Next:** the user works through the challenges by hand; then decide which missing pieces (DESIGN §5.5)
  to build and how the challenges run in the app.
- **Tests:** native 1042 passed, 5 skipped (~17-20 min); browser 52 (~13 min on B). On computer B all timing tests pass since Phase 1 (time limits scale with a slow factor, §4).

## 2. Goals (the product)

An interactive, browser-based light microscopy simulator for beginners, who often treat a
microscope like a digital camera. **Every feature teaches a physical trade-off, hardware limit or
real imaging consequence**, visible in the image. (This replaces the original SPEC.md.)

**What students control** (✓ built):
- ✓ Focus with out-of-focus blur from a 3D PSF; depth of field with NA.
- ✓ Objectives on one nosepiece (10x/0.30, 40x/0.75, 40x/1.20 W, 63x/1.40 oil, 100x/1.45 oil, phase
  versions): field of view, resolution (0.61 λ/NA), brightness, scale bar; immersion media and the
  aberration of a wrong or missing medium; parfocality and working distance.
- ✓ Transmitted light: brightfield, phase contrast, DIC, condenser aperture.
- ✓ Fluorescence: 405/488/561/640 nm lines or LEDs, dye spectra, cubes, single and multi-channel,
  bleed-through, sequential vs simultaneous.
- ✓ Light power, exposure, camera noise (shot, read), binning, 16 bit, display stretch, Hi/Lo LUT.
- ✓ Photobleaching and phototoxicity (mitochondrial fragmentation, then blebbing; dose × wavelength).
- ✓ Z-stacks with cost shown first, Nyquist guidance, plane browser, MIP, XZ side view.
- ✓ Specimens: cultured cells (fixed, live, cytoskeleton), beads, bead block, *C. elegans*, zebrafish,
  *Arabidopsis*, with autofluorescence.
- ✓ Four microscopes: teaching widefield (lasers), LED widefield, spinning disk, point-scanning confocal.
- ☐ Guided challenges ("image 3 colours without bleed-through or saturation"), slide mini-map.

**How it must feel:**
- Zero install: runs in the student's browser (marimo `html-wasm` on GitHub Pages).
- A didactic tooltip on every control (physics, effect on the image, pitfalls), editable in
  `didactic_help.py`, with a *Didactic hints* on/off switch for tests.
- Workflow tabs (Settings, Objective, Light, Camera/Detector, Z-stack), an always-visible strip, *Show
  all* for advanced settings, greyed-out controls with their physical reason.
- Slider updates < 100 ms; one Acquire button; downloads (PNG, raw TIFF, JSON/CSV metadata) only from
  Results.

**Out of scope:** deconvolution and other post-processing (the simulator teaches acquisition).

## 3. Roadmap

### 3.1 Now: Phase 1 (speed and memory, done) and Phase 2 (physics validity)

Phase 3 (education, guided challenges) comes last.

- [x] **Phase 2** (`feat/phase2-validity`): placeholder values are called *typical values* in the app, help,
  README and metadata (each metadata section lists its `typical_values`, replacing the `*_verified` flags);
  the 40x/1.20 W working distance and parfocal error are flagged (`presets.OBJECTIVE_TYPICAL_VALUES`, kept
  out of `Objective` so the plan table keys stay); the specimen help no longer says depth aberrations are
  not simulated; metadata `schema_version` 2 (was `format_version` 1), pinned by
  `tests/test_metadata_schema.py` and `tests/metadata_schema.json`.

- [x] **Step 1: measure** (DESIGN §4, Phase 1): browser heap vs prediction, deep stacks, focusing, zoom
  and saturation steps. Time at depth is the problem, not memory.
- [x] **Plane chunks drawn wider when widened** (`perf/u14-plane-cache`): deep exact images ~2x faster.
- [x] **Single-precision drawing** (`feat/u15-updating-badge`): `rasterize` draws in float32 without a
  copy; a long browser session no longer fails with "Unable to allocate 500 MiB" (browser suite on B:
  10 failed → 2 timeouts).
- [x] **Wrong-medium lenses sampled for the NA they pass** (`perf/engine-choice-depth-steps`): a water lens
  in air (NA 1.20 -> 1.0) gets a 640 px grid and 0.29 um planes: 829 -> 161 MB, images identical but a
  sub-photon pixel checkerboard. Fewer depth steps were tried first and rejected: visible (6-57 % rms).
- [x] **Step 2: real memory** (`feat/real-heap-check`): in the browser the "Browser memory nearly full"
  note follows the tab's real heap (above 3 GB) and asks to download results and reload; the predicted
  peak only stands in outside the browser. Nothing is blocked.
- [x] **Step 3: sliced, cancellable Z-stacks** (`feat/sliced-acquisitions`): `zstack.ZStackRecorder`
  records ~0.4 s per timer tick; the line under Acquire shows plane n of N and the time left; *Cancel*
  discards the stack (the light given stays) and closes the shutter. Images identical; single frames
  are still recorded at once.
- [x] **U15 badge** (`feat/u15-updating-badge`): "Preview – exact image coming…" on the image while it is
  a preview; the preview keeps following the focus (user, 2026-12-22).
- [x] **Step 4: U14 / U15** (`perf/step4-proposals`): Bessel matrix reused, best-focus fit remembered,
  2 focus images per frame in tissue, the halo in widening rings. Browser stack (zebrafish 63x, 6 planes
  x 2) 349 -> 35 s, first deep view 318 -> 55 s, heap peak -170 MB; images within 0.06 % rms (DESIGN §4).
- [x] **U11** (`perf/u11-short-pieces`): thick-specimen plans precomputed for the default settings
  (`slab_plans.py`, 1954 plans; disk lens change in the browser 20 s -> 0.5 s); diffraction-integral
  blocks capped by their work (0.9 -> 0.28 s). Browser slices now <= ~0.8 s (were 1.2 s); smaller
  chunks were measured and rejected (DESIGN §4).
- [x] **Step 5: test budgets** (`test/step5-test-budgets`): time limits are written for computer B and widened
  by a computer's slow factor (benchmark, 1-3x, shown in pytest's header). A browser test times how long the
  worker blocks while focusing deep in the zebrafish. It found ~1.5 s per focus key (3.4 s at most): each new
  frame also ran a 0.4 s background slice. Background optics now run on timer ticks only: 0.6-0.8 s per
  key, 1.7 s at most, exact images as fast.
- Out of scope: generation keys (single-threaded Pyodide), package restructure, physics changes.

### 3.1b GitHub issues from *Report a problem* (2026-12-27; ask the user which first)

- [x] **#155** (PR #160) Shutter stays closed after a microscope change. *Valid*: the shutter cell starts "Closed"
  once a stack or time-lapse has closed it (`get_live_stops() > 0`); `_on_microscope` does not touch it,
  and B9 (§6) does not name the shutter.
  - Check: browser test: acquire a stack, change the microscope, expect "Open (live)" (today: closed).
  - Fix (small): a shutter state set to "Closed" by a finished stack or time-lapse and to "Open (live)"
    by a microscope change; the shutter cell reads it. Add the shutter to B9.
  - Decided (user, 2026-12-28): on a microscope change only (not on a specimen change).
- [x] **#152** (PR #161) Show the chosen Z step next to the Nyquist step. *Valid in part*: the step is only the
  slider's small value label ("0,5" in a German-locale browser); the planned-stack table lists range,
  planes and the Nyquist step, not the step.
  - Fix (small, part of U8): a row "Step | 0.50 µm (Nyquist 0.28 µm: 1.8x too coarse)", and the step in
    the undersampled / oversampled warnings. Test: the table shows the step and the ratio.
  - Done: a row "Z step | 0.50 µm, 1.8x coarser than the Nyquist step" (or "finer than needed", "within"),
    texts in `ZSTEP_VERDICTS`; the step in both warnings; a browser assertion.
- [x] **#151** (PR #160) Light-damage warning with photobleaching off. *By design, but confusing*: light damage is
  always simulated for live cells (§6, phototoxicity 2026-12-08: no toggle), the photobleaching switch
  starts off for every specimen (B8), and no text links the two.
  - Check: mRNA cells, spinning disk, 100x, 50 mW, photobleaching off: the warning appears (from the
    code: `illuminate` always adds the dose; the warning depends only on the hints switch).
  - Options: (a) say it: the warning and the photobleaching help add "light damage is simulated even with
    photobleaching off: living cells always receive the dose" (smallest, keeps the lesson); (b) start
    photobleaching on for live specimens (the 2026-12-08 plan, later replaced by B8); (c) one switch for
    both (loses the always-on damage lesson). Decided (user, 2026-12-28): (a), say it in the text.
- [x] **#153** (closed by PR #167, plan and results in §3.1b) A small deep Z-stack took minutes (zebrafish, 63x oil, ~88 µm, 19 planes x 2). *Valid,
  known* (U14 / U15, §3.4): at 80-100 µm a 63x oil plane of 2 colours costs ~15-17 s in the browser, so
  19 planes take ~5 min (a real microscope: ~4 s). Oil into water needs a deep exact near window
  ([−30, +12] µm at 60 µm) summed for every frame.
  - Plan (user's prototype and handoff, 2026-12-28; one branch and PR per step, wait for the user between):
    1. [x] **Parity and dose tests** (PR #162): a stack's noise-free planes equal single
       frames within 1e-4 of the peak (every thick specimen; 10x, 40x W, 63x oil; widefield, disk, point
       scan); bleaching and dose after a stack equal the light alone. Never compare noisy frames.
    2. [x] **A. One-pass engine** (PR #163; `stack_sums.py`, `zstack.py`): loop once over the specimen chunks and add
       each plane to every focus image that needs it; blend the transfer functions (focus interpolation x
       depth steps), not finished images; draw each chunk once at the widest band; slices of ~0.4 s,
       progress by chunk, cancel between chunks. Unbleached dye images first, then light, bleaching and
       noise plane by plane as now. Built: in blocks of 32 planes (browser memory); browser, the reported
       stack 196 -> 86 s (DESIGN §4).
    2b. [x] **Estimated compute time before Acquire** (PR #164; user, 2026-12-28): a "Computing" row in
       the Z-stack table from 5 s on, from the live view's measured sums per focus image x planes x 0.75,
       chunk drawings, frame recording, x 1.25 for the app's timer (DESIGN §4: browser ~23 vs 26 s).
    3. [x] **B. Faster optics building** (PR #165), instead of ready-made tables (~2 GB for the
       teaching microscope alone, Pages allows 1 GB; user, 2026-12-28): widefield haze nodes batched,
       geometric ringing below 1e-5 skipped; coverslip optics ~4x faster in the browser (DESIGN §2.2, §4).
       Depth-step optics stay (the slowest part of deep views now).
    4. [x] **Display** (PR #166): raw 16-bit channels painted on the page (canvas; contrast, merge,
       Hi/Lo, thumbnails there), sent past marimo's JSON on a per-tab BroadcastChannel; 3-channel
       focus step in the browser 778 -> ~510 ms (DESIGN §1.2, §4). Results stay PNG.
    5. [x] **Faster filter spreading, numpy only** (PR #167; instead of the compiled kernel C, user
       2026-12-29): the kernel's loops were 55 % of the deep stack; spreading each plane's radial OTF
       over the 2D band (`BandExpander`) now works in boxes, computes the symmetric half and reads node
       pairs: 2.5x faster in the browser; deep stack 91 -> 66 s (DESIGN §2.2, §4). No C, no build step.
  - Decided (user, 2026-12-28): keep the 200 MB near-window limit per dye and `BAND_CONTRAST` 1e-3.
    The questions were: lift the 200 MB near-window limit per dye (deep GFP up to 0.3 % of the peak
    more exact), and a finer `BAND_CONTRAST` for beads (today's 1e-3 makes the bead block differ by ~1.1 %
    of the peak between the two orders of sums; at 1e-6 they agree to 2e-5). Measured on this branch at
    10 µm: bead block 63x oil at most 0.22 % of the peak, 40x water 0.004 %.
  - Prototype numbers (Pyodide under Node, 19 planes, 79-88 µm, 0.5 µm): 213 s -> 45 s with A + B + C;
    natively on computer B, one dye with optics ready: 26.7 s -> 10.8 s with A, 1.2e-5 of the peak apart.
    Measure again in the browser on computer B before quoting numbers (DESIGN §4).
  - Decided (user, 2026-12-28): a speed-up goes into the thick-specimen engine (`SlabImager`), so it serves every
    thick specimen (worm, bead block, zebrafish), not only the zebrafish; measure on more than one.
  - Not available: threads (single-threaded Pyodide).

### 3.2 Next candidates (ask the user which)

- [ ] **C2b** (optional) — spinning-disk stripes at exposures shorter than ~2 disk sweeps; a disk bypass
  switch behind *Show all* (ask then).
- [x] **C1c** — line-time skew of moving samples (#159): the stage moved during a slow point scan shears
  the picture (user's choice, 2026-12-28; DESIGN §5.4).
- [x] **G1** — camera gain modes (PR #168; user, 2026-12-29: three modes, typical values to verify,
  reset on a microscope change): 16-bit high dynamic range (default), 12-bit high gain, 12-bit low gain
  on the Camera tab behind *Show all*; saturation, Hi/Lo, histogram and metadata follow (DESIGN §2.1).
- [ ] **C3** — microscope choice at start-up (one app with a chooser; later than the menu, user
  2026-12-18). Design notes: DESIGN §5.3.
- [x] **N1** — live U2OS cells with single MS2-labelled mRNAs (MCP-GFP), DESIGN §5.1 (#146, #148).
- [x] **T1** — time-lapse acquisition, DESIGN §5.2: N frames every Δt into Results, frame slider, max
  projection over time, kymograph, TIFF with the interval. T1a engine (#149), T1b app (#150, #154);
  T1c (#156): replay with the frame slider; T1d (#158): approximate tracks coloured by frame time, also over the single frame. Prerequisite for C1c. (S-M)
- [ ] **Guided challenges** — preset goals with pass checks. *Only once everything else is fine* (user).
  Design criteria (user, 2027-01-01), the main criteria, next to the ideas above:
  - Each challenge teaches the **essential microscope components** needed for high-quality,
    reproducible images, and **general concepts**: magnification vs resolution, the trade-offs made
    while imaging (light vs bleaching and damage, speed vs noise, sectioning vs signal, sampling vs
    dose, ...) and more.
  - Three user groups: **beginner, experienced, advanced**.
  - Design for what a microscopist must understand, **even where the simulator does not yet cover it
    properly**; a challenge the simulator cannot support yet is kept and marked, not dropped.
  - Designed (2027-01-02, DESIGN §5.5): 9 beginner, 8 experienced, 6 advanced challenges with pass checks
    and a coverage table; 12 can be done and checked today, the rest need a measurement tool (ROI, line
    profile, bleed-through readout) or physics not modelled (Köhler, coverslip, chromatic shift). Next:
    the user's test run.
  - Process: Claude designs the challenges; the user works through them as a real-world test of the
    simulator. What is missing or wrong becomes new roadmap items.
- [ ] **Slide mini-map** — *paused* (user, 2026-12-13), together with **U4** (stage travel per specimen:
  cells and beads still use ±200 µm, so 10x can show empty black) and **U5** (focus-depth gauge,
  "return to coverslip focus").

### 3.3 Backlog: UI and accessibility

- [x] **U6** The Didactic-hints switch is in the page header, next to *Report a problem*; Settings keeps
  specimen, microscope, photobleaching and *Show all* (the confocal controls stay grouped on their tabs).
- [x] **U7** The objective and the microscope are named above the live image (user, 2027-01-01).
- [x] **U8** Details show the Rayleigh resolution, the in-focus depth and the pixel against Nyquist per dye
  (user, 2026-12-30: Rayleigh 0.61 λ/NA, Details only; DESIGN §2.1).
- [x] **U17** Shorter tooltips (user, 2026-12-30): every help entry at most 500 characters, short sentences,
  one idea per field, advice only where it is decided; 13 px cards that open upward where the window has
  no room below (DESIGN §1.2).
- [x] **U10** Accessible tooltips: cards open on keyboard focus (Tab), Esc closes, an (i) button pins
  them on touch screens; focus knobs with aria values; a color-blind-safe Hi/Lo choice (magenta /
  cyan) next to red / blue (user, 2026-12-31; DESIGN §1.2).
- [x] **D3** Cy5 is magenta like mCherry, no more red next to green (user, 2026-12-31).

### 3.4 Backlog: speed (measure in the browser first)

- [ ] **U11b** (optional) Browser slices still reach ~0.8 s: a piece of 64 image planes (0.44 s) or one
  `imager()` (0.34 s) can start just before the deadline. Smaller pieces or a fit check, if clicks feel slow.
- [x] **U12** First-use lens waits: while idle, the diffraction integrals of the other turret lenses and of
  the right immersion medium are computed (DESIGN §4): in the browser 63x oil 8.6 -> 1.5 s, oil added
  5.1 -> 2.5 s, 100x 4.5 -> 2.5 s. Also fixed: the idle view prefetch never finished with a light dye.
- [x] **U14 / U15** Deep stacks and focusing (closed 2027-01-02: the user tested the zebrafish, "acceptable
  now, but not perfect"): re-measured after Phase 1 (DESIGN §4, full browser speed
  test): the 0-100 µm zebrafish stack takes 10.7 min (deep planes ~17 s each); a deep view's exact image
  arrives 50-80 s after the focus gets there (was 11-24 min). Issue #153 (closed, §3.1b) sped both up;
  this 0-100 µm stack is not re-measured since.
  - [x] Step 1 (`perf/u14-stack-checks`, 2027-01-01): re-measured, the stack took 35.5 min in the browser:
    every 0.4 s slice re-checked the optics of all 64 frames of a block, and the per-frame caches (64
    entries) evicted what the next check needed. Bigger caches and remembered keys and depth steps:
    **35.5 -> 4.1 min** (10.7 min on 2026-12-24), images unchanged (DESIGN §4).
  - [x] Step 2 (`perf/u14-far-planes`, 2027-01-01): tissue (worm, zebrafish, leaf) cuts its plane
    spectra at 1 % contrast instead of 0.1 % and draws narrow-band near planes on a coarse grid (user:
    compromises allowed for thick samples, §6); beads and clouds unchanged. Browser deep views zebrafish
    63 -> 58 s, worm 28 -> 25 s, 0-100 µm stack 249 -> 201 s; at most 0.2 % of the peak (DESIGN §4).
  - [x] Step 3 (`perf/u14-browser-profile`, 2027-01-01): profiled in the browser: NumPy's `@` has no BLAS
    in Pyodide (~13x slower than SciPy's), so the thick optics' matrix products took ~10 s of a deep
    view. `psf.matrix_product` (SciPy BLAS, no copies): zebrafish 58 -> 49 s, worm 25 -> 22 s, bead block
    43 -> 38 s, 0-100 µm stack 201 -> 166 s; images identical (DESIGN §4).
  - [x] Step 4 (`perf/u14-step4`, 2027-01-02): profiled in the app: it adds only ~4 s of gaps; the
    zebrafish starts with 3 channels, and 2 of its 4 deep engines served the yolk autofluorescence
    (455 nm in DAPI, 525 nm elsewhere). Every dye now has one wavelength in all single-band channels
    (user: accepted compromise): zebrafish deep view in the app ~49-58 -> 33-35 s (slab plan table regenerated); DAPI yolk within
    0.13 % of its peak. Rejected after measuring: coarser depth steps (no gain, beads -19 %), `sgemm`.
- [ ] **U16** Thick-specimen views at the default 40x (student session 2026-12-29: worm and zebrafish
  ~17 s first view, ~11 s per 20 µm focus step in the browser).
  - [x] Step 1: tissue column intervals kept between chunks of planes (DESIGN §4): worm 20 µm step
    11.9 -> 6.6 s in the browser, other tissues less.
  - [x] Step 2: the session's 21 s zebrafish view was deep (the focus stayed from the worm); a new
    specimen now starts at +1.5 µm (user, option C): 21.1 -> 12.6 s (DESIGN §4).
  - [x] Step 3: coverslip optics shared between specimens and built while idle for the next thick
    specimen in the menu (user, 2026-12-29); thick peak dye densities precomputed (DESIGN §4):
    zebrafish after the worm 11.6 -> 6.6 s, Arabidopsis after it 10.1 -> 7.1 s in the browser.
  - [x] Dropped: smaller deep-chunk FFTs (tried 2026-12-30, slower; DESIGN §4).
  - [ ] Later, if wanted: faster drawing of deep chunks (the larger cost); the bead block's sums.
- [x] **P11** The haze OTF step below deep widefield windows: checked, not visible (0.001 % rms of the
  image; DESIGN §2.1); left as it is.

### 3.5 Backlog: physics and text cleanup (one branch, any time)

- [x] **P5** Far-defocus blur uses the NA the medium passes (was the design NA, 2.7x too wide for an oil
  lens in air).
- [x] **P7** The Hi/Lo "Lo" colour is unreachable (offset 100 ADU); mark pixels at the offset.
- [x] **P8** The wrong-medium focus shift stays left out (user, 2026-12-30); the immersion warnings say so.
- [x] **P9** Text fixes: the dry-lens warning names the drop applied (was always "oil"); `FOCUS_RANGE_UM`
  comment; misplaced immersion-warnings comment.
- [x] **P10** Retune default laser power and exposure after P1a (ask; dry lenses became ~2x dimmer).

### 3.6 Paper readiness

This is a separate repository now which I use for paper drafting, do not put related text/findings here.

### 3.7 Checks by hand

- [ ] Layout on a 1366 x 768 laptop, a full-HD screen and a tablet.
- [ ] `metadata.csv` in French Excel ("." decimals may open as text).

## 4. Known problems and open issues

- **GitHub issues:** none open (2026-12-29); #151 and #155 fixed in PR #160, #152 in PR #161, #153 in PRs #162-#167. New reports
  arrive through *Report a problem* (F1); put "Closes #nnn" in the PR.
- **Timing tests:** limits are for computer B (student-class) and widen on slower computers
  (`tests/conftest.py`, `MICROSCOPE_SIM_SLOW_FACTOR` overrides); all pass on B since Phase 1, nothing deselected.
- **Memory in the full native run** (computer A): the zebrafish conservation test can run out of
  memory late in the suite (passes alone).
- **Slow case:** 40x/1.20 W water lens in air on the spinning disk, ~70 s for the first exact frame.
- Small, unscheduled: the leaf's first 10x view has one ~1.5 s step in the browser; a faint dark ring
  (~1 %) around sharp beads in the thick-specimen quick preview; P4's dye-density scan delays the first
  image of a new specimen by ~1.2 s (could scan ±400 µm for uniform slides).

## 5. Typical values (shown as such until the user gives the lab's figures)

| Value | Typical value | Where |
|---|---|---|
| 40x/1.20 W working distance, parfocal error | 0.28 mm | `presets.OBJECTIVES` (Q5) |
| CSU-W1 pinhole pitch | 500 µm (fill factor 0.79 %) | `CSU_W1_DISK` |
| Disk excitation throughput / emission transmission | 50 % / 75 % | `CsuDisk` |
| PMT / GaAsP peak QE | 25 % / 45 % | `PointDetector` |
| Excess noise factor; dark counts | 1.3; 50 / 200 per s | `PointDetector` |
| PMT gain scale | 1 grey level per photoelectron at 700 V, 8 bit, ~V⁷ | `point_detector.py` |
| Shortest dwell at 13 fps bidirectional | 0.2 µs | `scan.py` |
| Scan-head detection-path transmission | 60 % | `LSM_SCAN_HEAD` |
| Photon counter dead time | 10 ns | `PointDetector.dead_time_ns` |
| Scattering lengths at 520 nm (agarose, worm, zebrafish, leaf) | 1.5 mm, 200, 150, 50 µm | `presets.py` (K2: kept as assumptions) |
| Bleaching half-lives, Colibri 7 irradiance, LED switch time | see Q7 | `presets.py` |
| mRNA diffusion: nucleus / cytoplasm / bound | 0.02 / 0.1 / 0.001 µm²/s | `mrna.py` (N1) |
| Bursting: on / off / initiation; nascent RNA residence | 1/300 s, 1/60 s, 0.2/s; 60 s | `mrna.py` |
| Immobile fraction (30 s); export per try; mRNA lifetime | 20 %; 5 %; 1 h | `mrna.py` |
| MCP-GFP per mRNA; free MCP-GFP in the nucleus / cytoplasm | 24 loops x 2 x 70 % = 34; 30 / 3 per µm³ | `mrna.py` |
| Spinning disk: highest laser power at the sample | 50 mW (steps 20, 50 above 10) | `DISK_EXTRA_LASER_STEPS_MW` |

## 6. Decisions the user has made (do not re-ask)

**Microscopes and hardware**
- Four microscopes on one shared nosepiece and one sCMOS camera (2026-12-16): the teaching widefield
  microscope (lasers, single-band cubes); the **LED widefield microscope** (was the AxioObserver: same
  lenses and camera, Colibri 7 LEDs, set 90 HE, LED switching); the **spinning disk** (CSU-W1 type,
  sCMOS, no EMCCD); the **point-scanning confocal** inspired by the lab's LSM 990 (no spectral array,
  Airyscan, Lightfield 4D, AI Sample Finder, Definite Focus, incubation).
- Confocal order S1 → B23 → B22 → C0b → C0c → C2a → C2b → C1a → C1b; C2b optional and unscheduled.
- The microscope menu stays; the start-up chooser (C3) comes later (2026-12-18).
- Disk: scattered excitation counts as fill factor × glow; CSU-W1 data are placeholders.
- Point scan: the camera tab is called **Detector** there only (2026-12-19). Big phases are split into
  part 1 (physics) and part 2 (app). LSCM power is the power at the sample (default 5 µW); fixed
  detection windows; sequential frame switching 10 ms; line averaging; 8-bit default.
- Datasheet values stay "to verify" until the user gives figures (§5).

**Behaviour**
- **Display:** Auto contrast by default; Manual (levels from the image) only while photobleaching is
  on; photobleaching starts off for every specimen; Results keep Manual levels (B8).
- **Microscope change** resets imaging settings to that microscope's defaults; specimen, stage, focus
  and objective stay; the immersion drop and manual levels are cleared; the shutter opens (B9, #155;
  a specimen change leaves the shutter as it is).
- **Specimen change** (new slide) clears the immersion drop; an objective change keeps it (B13). It
  returns the focus to +1.5 µm, just above the coverslip (U16 step 2; user, 2026-12-29); a microscope or
  objective change keeps the focus.
- **Closed shutter** records dark frames (no bleaching, no dose) in live view, frames and stacks; no
  auto-shutter (B10).
- Specimens without a transmitted-light model (worm, zebrafish, leaf, bead block) grey out transmitted
  light with a physical reason (B7, B23).
- Each microscope's lamp default fills ~50 % of the camera range with its default lens (B14).
- Memory note only above 3 GB of the tab's real memory (Pyodide limit 4 GiB; outside the browser the
  predicted peak), generic wording without MB numbers; it asks to download results and reload (B15,
  Phase 1 step 2).
- Focus readout is objective travel, not depth; no permanent depth readout next to the image (G3).
- Start light (P10, 2026-12-29): per specimen on all four microscopes; fixed samples clearly visible,
  living cells keep 0.02 mW; the point-scanning confocal stays as tuned; LED irradiance estimate ×4
  until the user measures the power at the sample.
- Photobleaching: toggle default off, live shutter doses in real time, no reset button.
- Phototoxicity: live EGFP / mito-mCherry / Hoechst cells; dose × wavelength; mitochondrial
  fragmentation, then blebbing; ~1 min onset.
- N1 (2026-12-24): before T1 and the guided challenges (a sample for the spinning disk); an MS2
  reporter in U2OS cells, MCP-GFP only (one colour); bleaching and phototoxicity both on. Light damage
  keeps the existing signs (faint blebs here): no stress granules or transcription shut-down.
- N1b (2026-12-25): the mRNA cells start from each microscope's usual light; the specimen note says single
  molecules need far more (finding it is the lesson). The spinning disk gets 20 and 50 mW steps.
  After trying it (2026-12-26): 2 frames/s is too slow, hence a 0.25 s live timer (~3-4 frames/s, the
  note says so); the light-damage notes of cells without a mitochondrial label do not mention mitochondria.
- T1 (2026-12-27): real time (a 10 min time-lapse takes 10 min); intervals the browser cannot keep
  still show each frame at its own sample time, the recording runs slower and says so. Light only during
  the exposures, never between frames. Controls: an interval slider (as fast as possible, 0.1 s to
  5 min) and a frame count, sharing the Z-stack frame limit. Results: frame slider with the time, max
  projection over time (tracks), kymograph. Z-stack and time-lapse share one control tab, *Z & time*
  (six tabs did not fit the panel); Cancel keeps a time-lapse's frames so far (a stack's are dropped).
  After trying it (2026-12-28): the view is called *Tracks (max over time)*; approximate tracks (spots per
  frame, nearest-neighbour links, no gap closing) coloured by the time of the frame, blue to yellow
  (colour-blind safe), with a colour bar and a note that the tracks are approximate; one channel at a
  time. Replay = the frame slider by mouse or ← / → (no movie player).

**Acquisition, layout, export**
- One Acquire button above the tabs; "Acquire as Z-stack" decides frame or stack; live view goes on
  after a frame and stops after a stack; downloads only in Results (20 acquisitions within 300 MB) (W1).
- Z-stacks: range from Set top / Set bottom; warning at 200 frames, limit 600; stacks always dose live
  cells.
- Layout: image up to ~800 px; thumbnails two per row with a "Merged" tile; notes area of fixed height;
  review column right of the image from 1280 px; a solo-view snapshot saves the solo picture.
- `metadata.csv` (`sep=;`) next to `metadata.json`, not instead of it (B2).
- *Report a problem* sits in the header; *Copy report* to the clipboard only, no e-mail stored (F1).
- Transmitted light: separate phase objectives (Ph1-Ph3), condenser turret, positive phase contrast,
  DIC with a bias slider, motorised analyzer swap (+0.5 s) in multi-channel.

**Speed in thick specimens (2027-01-01)**
- For Z-stacks and fast focusing through thick samples, some loss of physical accuracy is acceptable if
  it speeds things up significantly; it must work for every thick specimen. Regressions are fixed first
  without any loss; approximations are proposed with the speed gain and the image difference, and the
  user decides.

**Phase 1 (2026-12-20)**
- A cancelled Z-stack is discarded: nothing goes to Results; the light dose already given stays.
- Memory: keep the 3 GB warning, now on the real heap, and ask for a reload; nothing is blocked (step 2
  reworked after the measurements, 2026-12-22).
- Placeholder hardware values are labelled as "typical values" (datasheet or literature) in the app,
  README and metadata; Phase 2's "replace placeholders" item is closed.
- U14/U15 options are chosen after measuring: Claude proposes one each, with numbers.
- Speed work changes code only where students would notice it; small speed-ups that add up count.
- U15: while the exact image is computed, the preview stays (it follows the focus knob at once) with a
  badge on the image; the last exact image is not kept (2026-12-22).

**Project and paper**
- Licence: BSD-3-Clause for code, CC BY 4.0 for text, help copy and figures; copyright line "Copyright
  (c) 2026 Johannes Wilbertz, IGBMC (CNRS UMR 7104, Inserm U1258, Université de Strasbourg)".
- Paper options (2026-12-11): the recommended option everywhere, but no GitHub-Zenodo connection.
  matplotlib for development only (`validation` extra).
- Guided challenges (2027-01-01): designed from what a microscopist must understand (components,
  concepts, trade-offs), not from what the simulator can do; three groups (beginner, experienced,
  advanced); the user tests them to find the simulator's missing pieces (§3.2). They are designed
  towards the end, once the most critical roadmap items are done.
- Roadmap order (Dec 2026): browser tests first (done), guided challenges when all else is fine,
  mini-map paused. Z-stacks before deconvolution; deconvolution is out of scope.

## 7. Open questions for the user

- C3: is one app with a chooser acceptable (DESIGN §5.3)?
- Specimen refractive indices: cells in medium 1.36? bead slide in mountant 1.52 or water 1.33?
- The LED power at the sample: a measurement would replace the ×4 estimate (P10).

## 8. Done (one line each, newest first)

Details are in each pull request (`gh pr view NNN`) and in git history.

- **Specimen menu width** (2027-01-01, #182): the menu takes the panel's width (long names reached under the image).
- **U6 + U7** (2027-01-01, #181): hints switch in the header; objective and microscope named above the image.
- **Tab-race fix** (2026-12-31, #180): the control tab bar is made once (TabBar); a tab clicked during a microscope change stays open.
- **U10 accessibility + D3** (2026-12-31, #179): keyboard and touch help cards, knob aria values, safe Hi/Lo, Cy5 magenta.
- **U8 resolution readouts** (2026-12-30, #178): Details rows for resolution, in-focus depth and Nyquist.
- **U17 shorter tooltips** (2026-12-30, #177): every help entry at most 500 characters (was < 700), easier cards.
- **P5-P11 cleanup** (2026-12-30, #176): far-defocus blur with the usable NA; immersion texts; P11 not visible.
- **Water-lens crash fix** (2026-12-25): damaged live cells under the 40x/1.20 W lens are imaged (the
  thick-specimen engine adds the stress signs, ~2-4 s per damage step natively).
- **P7 + P10 first image** (2026-12-29): Hi/Lo marks the camera offset blue; each specimen starts with
  its own light (fixed samples clearly visible, living cells gentle), LED irradiance estimate ×4.
- **N1a mRNA engine** (#146, 2026-12-25): live U2OS cells with single MS2/MCP-GFP mRNAs; moving spots
  drawn on the cached image.
- **U15 preview badge + single-precision drawing** (2026-12-22): the live image says when it is a
  preview; a long browser session no longer runs out of memory at 500 MB requests.
- **Phase 1 step 1 + chunk widening** (#136, 2026-12-22): measurements (DESIGN §4); deep exact images ~2x faster.
- **C1b part 2** (#135, 2026-12-20): scan zoom, direction and photon counting in the app, Nyquist readout.
- **C1b part 1** (#132, 2026-12-20): zoom, bidirectional scan, photon counting, dye saturation, line
  integration in the engine; metadata and problem report.
- **Docs cleanup** (#133, 2026-12-20): six planning files merged into PROJECT.md and DESIGN.md.
- **G4** (#134, 2026-12-20): how to reproduce the README figures (closes #119; not a bug).
- **C1a** (#130, #131, 2026-12-19): point-scanning confocal: PMT/GaAsP chain, scan timing, pinhole in
  AU, two-detector channels, Detector tab, saturation note.
- **C2a** (#128, #129, 2026-12-18/19): spinning disk with pinhole crosstalk, light budget, AU readout,
  bounded depth-engine halo.
- **C0b, C0c, B22d** (#124-#127, 2026-12-18): point-scan PSF engine, its thick-specimen version, depth
  steps' near window following the aberrated focus; audit fixes A1-A5.
- **G1-G3, K1-K3** (#118-#123, 2026-12-17/18): cytoskeleton default channels, short download labels,
  focus tooltip (travel vs depth); scattering lengths labelled, figure 8 layout, B22 speed findings.
- **B22** (#114, #115, 2026-12-17): depth-dependent aberration, best-focus focal shift, emission
  scattering with glow; README example gallery (D2).
- **S1, B23** (2026-12-16/17): one shared nosepiece and camera; LED widefield microscope; transmitted
  light note wording.
- **F1, D1, L1, B21** (2026-12-15): *Report a problem*; README figures to publication conventions;
  review column; Merged thumbnail.
- **W1, B20, B1/B4-B6** (#100-#103, 2026-12-15): Acquire/Results workflow; stage drag keeps the lens;
  layout group.
- **README figures** (#98), **lost tab clicks** (#97), **zebrafish crash** (#96) (2026-12-15).
- **Browser-test findings** (#81-#90 and follow-ups, 2026-12-14): B2, B3, B7-B18.
- **End-to-end browser tests** (#78, 2026-12-14).
- **Specimen realism** (#74-#77); **snapshot and Z-stack export** (#71, #73); **R4 lock file** (#72);
  code review batches (#68-#70); **R2** citation (#67); **H1-H3** LED microscope and lab presets
  (#63-#66, later simplified by S1).
- **P3, M1, P4, U3** (#56-#62): per-dye detected wavelength, OTFs per |dz|, read-noise visibility rule,
  no-light note. **R1** licence (#54), **P1b** focal shift (#53), thick-specimen speed-ups (#52).
- **Specimen library** (#45-#51), depth engine for thick specimens (#46, #48), validation scripts R5
  (#47).
- Earlier: transmitted light (T1-T5), Z-stacks with MIP/XZ, workflow tabs and *Show all*, arrow-key
  focus, scale bar, photon budget, photobleaching, phototoxicity.

## 9. Working on two computers

GitHub is the only source of truth: push everything before leaving a computer, pull on arrival.

- **Computer A** (i5-12500H, faster) has no `gh`: Claude pushes a branch and gives the compare link
  `https://github.com/johanneswilbertz/microscopy-simulator/compare/main...<branch>?expand=1` with a
  ready title and description. **Computer B** (slower, like student laptops) has `gh` logged in: Claude
  opens the PR itself. Every commit, push, PR and merge needs the user's OK; merges are the user's.
- **Leaving:** `git status` → tests → `git add <files>` → `git commit` → `git push` → `git status` (clean
  and up to date). Mid-feature: a WIP commit and push, never a stash. Update §1 of this file.
- **Arriving:**

  ```powershell
  git status; git switch main; git pull; git fetch --prune
  git branch --merged main          # local branches listed here can be deleted
  .venv\Scripts\uv sync --locked --extra dev --extra validation
  .venv\Scripts\python -m pytest -q
  ```

  Then tell Claude: *"Read CLAUDE.md and docs/PROJECT.md, check git status and the tests, and propose
  the next step."*
- **New computer:** clone into a plain folder (not OneDrive), `py -3.13 -m venv .venv`,
  `.venv\Scripts\python -m pip install -e ".[dev]"`, then the `uv sync` line above. `.venv`, `site/`,
  outputs and Claude's memory are not synced; a copy of Claude's memory is in the private paper repo
  (`claude-memory/`, restore steps in its README).
- `.claude/settings.json` (committed) blocks pushes to `main` and force pushes for Claude on both
  computers; GitHub branch protection is the real safety net.
