# Handoff: project status and working notes

Read this at the start of a session on another computer. Claude's memory and chat history stay
on the computer where they were made; this file carries the context that matters.
The step-by-step sync routine is in [TWO_MACHINE_WORKFLOW.md](TWO_MACHINE_WORKFLOW.md), the work
queue in [AUDIT_2026-12.md](AUDIT_2026-12.md), the product spec in [SPEC.md](SPEC.md), the rules in
[CLAUDE.md](../CLAUDE.md).

*Last updated: 2026-12-20 on computer B: everything up to PR #131 merged (C1a part 2, the
point-scanning confocal in the app). G4 (issue #119, figure settings) on `fix/g4-figure-settings`.
Next: **C1b** (user, 2026-12-20), in two parts like C1a: physics, then the app (§3). Claude's memory notes are
copied to the private paper repo (`claude-memory/`, with restore steps).*

---

## 1. Repository and branch state

| Branch | State |
|---|---|
| `main` (82b460b) | Everything up to PR #131 merged (C1a part 2, the point scan in the app): the confocal engines (C0b #124-#125, C0c #126), B22d (#127), the spinning disk (C2a #128-#129), the point scan's physics (C1a part 1 #130); G1-G3 (#123); K1-K3 and audit docs (#118-#122). |
| `fix/g4-figure-settings` | G4 (#119): how to reproduce the README figures. |
| Remote branches | Only `main` (merged leftovers deleted 2026-12-20). |

Tests on computer A (2026-12-19, `feat/c1-lscm-ui`): see the PR description for the latest counts
(C1a part 1 on `main`: native **859 passed, 38 skipped**; browser **33 passed** in 8.7 min).

Which computer is which: **computer A** has the i5-12500H and no `gh` CLI; **computer B** has `gh`
and is slower.

Pull requests depend on the computer. **Computer B** has the `gh` CLI, logged in: once the user
approves, Claude opens the PR itself (`gh pr create --body-file ...`) and merges it only when the user
says so. **Computer A** has no `gh` CLI: Claude pushes a branch, then gives the compare link
`https://github.com/johanneswilbertz/microscopy-simulator/compare/main...<branch>?expand=1`
with a ready-to-paste title and description, and the user opens and merges it in the browser.
On both, every commit, push, PR and merge still needs the user's approval. After a merge, check with
`git fetch` before building on it.

## 2. Done (most recent first)

Details of every item are in [AUDIT_2026-12.md](AUDIT_2026-12.md) §1; this list says what each gave.

- **C1a part 2** (`feat/c1-lscm-ui`, 2026-12-19): the point-scanning confocal ("Point-scanning confocal
  (LSM type)") on the microscope menu. Light tab: pinhole in fixed AU steps with its size in µm per
  window, detection windows instead of cubes, exposure greyed. The camera tab is called **Detector**
  on this stand only (user, 2026-12-19): detector, gain (V), offset, bit depth, pixel dwell, line
  averaging, frame-time readout; binning greyed. Sequential / simultaneous (one detector per channel)
  modes; a saturation note above 10 % excited molecules; piezo Z-steps (10 ms); the page title is now
  "Microscopy simulator". Default 5 µW at the sample.
- **C1a part 1** (#130, 2026-12-19): `point_detector.py` (PMT / GaAsP noise chain), `scan.py` (dwell,
  flyback, 13 fps calibration), `ScanSettings`, pinhole in AU -> physical pinhole, the scanned square
  lit evenly, two-detector channel modes, metadata. Placeholders marked unverified.
- **C2a** (#128-#129, 2026-12-18/19): the spinning disk (CSU-W1 type) with pinhole crosstalk, its light
  budget (49x dimmer per mW than widefield; default 1 mW), the AU readout; engine speed-ups and the
  bounded halo of the depth engine (a 40x water lens in air had asked for 7.8 GB in the browser).
- **C0b, C0c, B22d** (#124-#127, 2026-12-18): the point-scan confocal PSF engine, its thick-specimen
  version, and the near window of deep depth steps that follows the aberrated focus.
- **G1-G3, K1-K3** (#118-#123, 2026-12-17/18): GitHub issues (cytoskeleton channels, short download
  labels, focus tooltip), scattering lengths labelled as assumptions, figure 8 layout, speed findings.

- **CI browser-test fix** (#115, 2026-12-17): after #114 the CI job `browser-tests` failed and the
  deploy was skipped. The screenshot artifact showed the cause: the stage-drag test chose the 63x oil
  lens and then changed the slide, which clears the oil drop, so the next tests ran a 63x oil lens in
  air (with B22 the slowest case) and timed out. The test now selects the default lens again at its
  end. Lesson: browser tests share one page; each test that changes the lens, slide or tab should leave
  the app in a state the next test can start from.
- **D2 README example gallery** (#114, 2026-12-17, details in AUDIT): one
  gallery section with message titles and a "these are simulations" note; the grey notes inside the
  figures removed; all eight figures regenerated with B22's physics.
- **B22 depth in the sample** (#114, merged 2026-12-17, details in AUDIT):
  spherical aberration growing with focus travel when the lens medium differs from the sample (all
  specimens), exact PSFs at depth steps of equal aberration growth (`depth.py`), blended between steps
  and attached to one imager per dye; best-focus focal shift (63x oil into water 0.74); light scattered
  out of the image as a wide glow (assumed scattering lengths in `presets.py`, K2). Tests:
  `test_depth_aberration.py`, `test_depth_steps.py`, `test_sample_losses.py`.
- **F1 Report a problem** (`feat/f1-report-problem`, 2026-12-15, details in AUDIT): header button,
  panel with *Open on GitHub* (issue form `bug_from_app.yml`, report in the link) and *Copy report*.
  The widget remembers the last Python error from the console (`[STDERR]` lines): in the published
  app errors appear nowhere else. The issue form only works once it is on `main`.
- **D1 README figures** (`docs/d1-readme-figures`, on top of L1, 2026-12-15, details in AUDIT):
  figure 1 redone with the cytoskeleton cells (2 x 2, nucleus centered, color key); all figures with
  larger text, at most three panels wide, a note on light and display levels, color-blind safe merges.
- **L1 review column** (`feat/l1-review-column`, 2026-12-15, details in AUDIT): controls left, image
  in the middle, everything for reviewing and downloading in a column right of it (thumbnails on top,
  histogram, Display, numbers; in Results also "Recorded with" and Download), in both tabs; under the
  image in windows narrower than 1280 px.
- **B21 Merged tile** (`fix/merged-thumbnail`, 2026-12-15): while one channel is shown alone, a
  "Merged" thumbnail comes first and brings the merge back. The same branch records the user's
  real-world findings B22 (no degradation with depth in thick samples; design first), B23 (note
  wording), L1 and D1 (redo the README figures to publication conventions).
- **PRs #99-#104** (2026-12-15): handoff update (#99), W1 Acquire / Results workflow (#100), ideas and B20 (#101), B20
  stage drag kept the objective (#102), layout group B1/B4/B5/B6 (#103), idea F1 "Report a problem"
  (#104).
- **W1 Acquire / Results workflow** (`feat/acquire-results-workflow`, 2026-12-15, details in AUDIT §W1):
  one green **Acquire** button above the control tabs takes a frame of every active channel, or the
  planned stack with **Acquire as Z-stack** on (Z-stack tab); a line under it says what a click
  records or why not. Every acquisition goes to **Results** ("Results (n)", newest first, 20 kept within
  300 MB); downloads only there ("Download frame" / "Download Z-stack"). The Live tab's "Download
  snapshot" and the Z-stack tab's "Record Z-stack" are gone.
- **README figures** (PR #98, 2026-12-15): eight figures in the README's first part, each with a
  "What is shown" / "What it means" caption: magnifications, immersion mistakes, low light,
  bleed-through, photobleaching, transmitted light, the three thick samples at 10x/63x, zebrafish
  depth effects (haze, side views at 10x/40x/63x, the 63x reach limit). All made by
  `scripts/make_readme_figures.py` (fixed seeds; `... make_readme_figures.py 3 5` for single
  figures; figure 8 takes ~10 min on computer B). The user asked for cells centered in every panel,
  above all at high magnification.
- **Lost control-tab clicks** (PR #97): the random `browser-tests` failures since the B9/B14 merges
  (and the skipped deploys of main) came from the app, not the tests. The control tab widget was
  rebuilt on every control change, and a click that came while Python was busy went to the replaced
  widget and was lost. The tab bar is now made once and never rebuilt (see §5). New browser test
  `test_a_tab_clicked_while_the_app_is_busy_stays_open` (failed before the fix).
- **Zebrafish crash** (PR #96): the 63x lens over the lower half of the yolk (stage ~ -810, +150 um)
  raised an IndexError in `zebrafish._muscle_intervals` (muscle layer outside the window); fixed,
  with a regression test.
- **Browser test findings, small items** (computer B, 2026-12-14, one branch and PR each): **B17**
  `image_png_lut` in snapshot and Z-stack metadata; **B16** the Nyquist step uses the liquid under the
  lens and is labelled as focus travel, plus `nyquist_step_in_sample_um` (table shows both in the sample
  on a mismatch); **B18** README crosstalk figures measured and pinned by tests (simultaneous ~9 %,
  sequential < 0.001 %; 470 nm LED per molecule mCherry ~1.6 %, DAPI ~0.06 %); **B15** the "Large
  setup" warning now uses a predicted browser peak and shows above 3 GB of the 4 GiB limit (see §4).
- **Browser test findings, first round** (PRs #81-#90, 2026-12-14), details in AUDIT §"Browser test
  findings": **B7** crash of the transmitted frame on the LED microscope fixed, transmitted light
  greyed out for specimens without a transmitted-light model (worm, zebrafish, Arabidopsis, bead
  block); **B10** a Z-stack with the shutter closed records dark frames; **B8** Auto contrast by
  default, Manual while photobleaching is on, photobleaching starts off; **B11-B13** the immersion
  note names the lens's own liquid, a new specimen clears the drop; **B9** a microscope change resets
  the imaging settings (specimen, stage, focus stay); **B14** per-microscope default lamp setting
  (AxioObserver 2 %); **B2** `metadata.csv` next to `metadata.json`; **B3** tips on the start-up
  screen (`didactic_help.STARTUP_TIPS`). Also PR #79 (this file) and #80 (build_web docstring).
- **End-to-end browser tests** (PR #78): `tests/browser/` opens the built site in headless Edge or
  Chrome over the DevTools protocol (`websockets`, comes with marimo; no new package) and uses it
  like a student: start-up, all 10 specimens, every objective, cube and condenser position,
  multi-channel, arrow-key focus, a Z-stack with MIP/XZ, the snapshot download. Every test fails on
  any Python error in the browser. Skipped unless `pytest tests\browser --browser [--site site]`.
  CI runs them on every PR after the build; deploy waits for them.
- **Specimen realism** (PRs #74-#77): worm (striated diamond muscle cells, textured nuclei, varied
  gut granules; flattened under the coverslip, oval cross-section 0.7, same area), zebrafish
  (fast-muscle fibres with nuclei, hollow vessels with endothelial cells), Arabidopsis
  (kidney-shaped guard-cell pairs, uneven jigsaw lobes, textured nuclei). Patterns conserve dye
  totals exactly and fade below the drawing grid (no moiré).
- **Z-stack export** (PR #73) and **snapshot export** (PR #71): `snapshot.py`; ZIP with PNG as
  shown, raw 16-bit TIFF per channel (ImageJ-calibrated; stacks calibrated in X, Y, Z) and
  `metadata.json`. Built only on click; browser downloads via a `blob:` link (128 MB stack 45 s -> 2 s).
- **R4 lock file** (PR #72): `uv.lock` (61 packages), CI installs with `uv sync --locked`; each web
  build writes `site/build-info.json`. The browser runs Pyodide's own numpy/scipy/pillow
  (2.4.3 / 1.17.1 / 12.2.0), older than the tested versions; the browser tests cover this.
- **Code review batches 1-3** (PRs #68-#70): cached per-frame dye bookkeeping (28 -> 3.4 ms),
  bounded browser memory for previews (100 MB) and recorded Z-stacks (300 MB, newest kept),
  README hardware section, shutter help note, pixel-size guard test.
- **R2 CITATION.cff** (PR #67): version 0.1.0 until R3, no ORCID or DOI; README "How to Cite".
- **H1-H3 and H4 started** (PRs #63-#66): "Microscope" choice (teaching set or Zeiss AxioObserver
  Z1, starting at 10x/0.45); Colibri 7 LEDs through set 90 HE, sequential LED switching only;
  ORCA-Flash4.0 LT camera (datasheet plus assumed gain/offset/QE curve) and
  `scripts/photon_transfer.py`.
- **P3, M1, P4, U3 and follow-ups** (PRs #56-#62), details in AUDIT: each dye imaged at its
  detected wavelength (faint bleed-through borrows its best cube's optics); widefield OTFs stored
  once per |dz| (63x three colors 562 -> 413 MB); a dye is shown when its peak signal reaches the
  read noise; a note when no excitation light reaches the sample; faint off-screen bleed-through
  uses the light preview engine; quick preview without dotted crosses or dark pixels.
- **R1 licence** (PR #54): BSD-3-Clause for code (`LICENSE`), CC BY 4.0 for help texts, docs and
  figures (`LICENSE-docs.md`). Copyright line chosen by the user:
  "Copyright (c) 2026 Johannes Wilbertz, IGBMC (CNRS UMR 7104, Inserm U1258, Université de Strasbourg)"
  (IGBMC is not a legal entity, so all parent institutions are named).
- **P1b focal shift** (PR #53): focus inside the sample moves n_sample / n_lens per objective travel
  (paraxial; dry into water 1.33, oil into water 0.88); knob readout and Z-stacks report travel;
  "Details" shows the focal plane in the sample. The user accepts the few-percent high-NA error.
- **Thick-specimen speed-ups** (PR #52): leaf cell maps in tiles (`arabidopsis.MapTiles`), worm map
  pre-pass, heavy specimen step starts in a fresh time slice, timing tests use CPU time.
- **Specimen library complete** (PRs #45-#51): cytoskeleton (Alexa 488 actin, Alexa 647 tubulin),
  thick bead block, live *C. elegans*, zebrafish embryo (48 hpf), *Arabidopsis* cotyledon.
- **Depth engine for thick specimens** (PRs #46, #48), validation scripts (R5, PR #47).
- Earlier: transmitted light (brightfield, phase contrast, DIC, T1-T5), Z-stacks (engine,
  recording, MIP/XZ viewer), GUI reorganisation (workflow tabs, Show all, grey-outs), arrow-key
  focus, scale bar, display/acquisition split, photon budget, photobleaching, phototoxicity.

## 3. Open tasks (in agreed order)

**Agreed order** (user, 2026-12-16; details in [CONFOCAL_PLAN.md](CONFOCAL_PLAN.md)):
S1 -> B23 -> B22 -> C0b -> C0c -> C2a -> C2b -> C1a -> C1b. Done through C1a (part 2 in its PR).
- **Next: C1b** (user, 2026-12-20): scan details behind *Show all* (zoom, bidirectional scan, photon
  counting, dye saturation, pixel integration along the line), in two parts like C1a: physics
  (`feat/c1b-scan-physics`), then the app. The optional **C2b** (disk stripes at very short exposures;
  the disk bypass is the user's call) stays unscheduled.
- **Values to verify** (placeholders, AUDIT §1.2): CSU-W1 pitch and throughputs; PMT / GaAsP QE curves,
  excess noise factor, dark counts, gain scale; shortest dwell at 13 fps; scan-head transmission;
  40x / 1.20 W working distance. Ask the user for the lab's figures when convenient.
- **Known slow case:** the 40x / 1.20 W water lens in air on the spinning disk takes ~70 s natively for
  its first exact frame (preview meanwhile).
- **B22 lesson for later work:** depth-step optics are attached per imager; anything that takes frames
  without `build_optics` (Z-stacks, figures) relies on `_finish_optics` releasing the steps it passed
  (`ImagerCache.drop_step_builders`). Before that fix a deep 63x stack piled them up, the memory budget
  then evicted the imagers on every plane, and the figure script thrashed for 7.5 h.
- **Memory in the full test run:** with B22, the zebrafish conservation test can run out of memory late in
  the full native suite on computer A (passes alone); watch for it, free caches between tests if it recurs.
- **Possible follow-up from D1** (not yet asked): the app shows Cy5 in red next to green GFP, which is
  not color-blind safe (the README figures use magenta / grey). Ask the user whether to change it.
- **Still to check by hand** after L1: the layout on a 1366 x 768 laptop, a full-HD screen and a
  tablet (Claude checked 800-1920 px wide in headless Edge; at 1400 px the image is ~450 px, the
  thumbnails ~150 px, two per row).

**Earlier: the rest of the browser test findings** (AUDIT §"Browser test findings"; B2, B3 and
B7-B18 are done):
- **B20 done** (2026-12-15): dragging the stage re-ran the menus cell (it named `stage_view`) and
  reset the lens to 40x Dry. Lesson in §5 (a cell that names a control re-runs when it changes).
- **Layout group B1/B4/B5/B6 done** (2026-12-15, `feat/layout-group`): image column up to 800 px and
  sized to the window, pinned only in windows >= 760 px tall, notes area of fixed height, clickable grey
  channel thumbnails (solo view, saved as shown). Still to check by hand: a 1366 x 768 laptop, a
  full-HD screen, a tablet. All browser test findings are now closed: next are the decisions and
  tasks below, then the guided challenges.
- **Waiting for the user:** open one `metadata.csv` in the lab's French Excel (B2): numbers with a
  "." decimal mark may open as text there.

1. **Decisions waiting for the user** (ask once, then record in §4):
   - AUDIT tier-2 questions: specimen refractive indices (cells in medium 1.36? bead slide in
     mountant 1.52 or water 1.33?) and whether to retune default power and exposure after P1a.
2. **H4: paste the E3 camera measurements** (gain, read noise, offset, full well from
   `scripts/photon_transfer.py`). *Changed 2026-12-16:* the ORCA preset leaves the app with S1, so the
   measurements would go into the one shared camera; ask the user when they exist.
3. **Paper readiness, still open:** R3 tagged release (v1.0.0 at submission, built `site/` as an
   offline copy, no Zenodo), R6 one-page teacher guide (`docs/TEACHERS.md`, linked from the README),
   R7 load and update times on student laptops (timing readout in "Details" plus a short protocol).
4. **Roadmap:** guided challenges only once everything else is fine; the slide mini-map is
   *paused* (user, 2026-12-13). Mini-map with U4 (stage travel per specimen and objective) and U5 (focus-depth
   gauge, "return to coverslip focus"); guided challenges (specified in SPEC; the end-to-end browser
   tests they were waiting for now exist).
5. **Ideas for later** (user, 2026-12-15; not scheduled, order to be confirmed): T1 time-lapse,
   N1 single-mRNA live cell (MS2 / MCP-GFP), C0/C1 laser-scanning confocal, C2 spinning disk, C3
   microscope choice at start-up, F1 "Report a problem" (prepares a GitHub issue; small, best before
   the first class test). Proposals, options, evaluation, sources and six open questions in
   [IDEAS_2026-12.md](IDEAS_2026-12.md) §8 (ask them before starting).
6. **Later:** U6/U7 remaining grouping and readouts, U8 readouts, U10 accessibility, U11/U12
   responsiveness, U13 pinned image on small screens, cleanup P5, P7-P9 (all in AUDIT).

Notes from finished work that are still useful:
- **Memory measurement (M1):** build `frames` for the DAPI, GFP and mCherry cubes,
  `set_view(frames)`, loop `build_optics(frames, time_budget_ms=400)` until True, then
  `view_memory_mb(frames)`.
- **P4 browser cost:** the dye-density estimate scans the camera's reachable area once per specimen
  and dye, so the first image of a newly chosen specimen comes ~1.1-1.4 s later for live cells and
  the cytoskeleton. *Possible follow-up* if the user finds it annoying: scan only +/- 400 um for the
  statistically uniform slides (cell cultures, beads: same result, ~3x faster); keep the full scan
  for structured specimens (zebrafish yolk would be 0.35x too low).
- **Local environment:** `uv sync` keeps only the extras it is given, so use
  `.venv\Scripts\uv sync --locked --extra dev --extra validation` (without `validation` it removes
  matplotlib).

**Computer B is slower than computer A** (user, 2026-12-12), and student laptops may be in the same
speed class, so slow steps there are a real signal for R7 and U11/U12, not just test noise. Do not
compare its timings with numbers from computer A. Two timing tests fail or are borderline on
computer B: `test_thick_specimen.py::test_preparation_runs_in_short_steps_and_the_preview_is_close`
(first step of the thick bead block at 63x 1.7-1.9 s CPU, limit 1.0 s) and
`test_zebrafish.py::test_thick_engine_fits_the_browser_budget` (~1.5 s, limit 1.5 s); also
`test_slab_imaging.py::test_thick_block_is_fast_and_small` (2026-12-14: setup 10-13 s, limit 8 s, about
one run in three, the same on the code before PRs #79-#90). On computer A
the first one also failed once in the full suite (1.08 s, 2026-12-14) and passed 3 of 3 times alone:
load-dependent, not a regression.

Possible follow-ups noted but not scheduled: the first 10x view of the leaf has one ~1.5 s
preparation step in the browser;
in the quick preview of thick specimens (slab engine), a sharp in-focus bead has a faint dark ring
(~1 % of its peak, from the band-cropped Gaussian near OTFs; `fix/preview-bead-streaks` fixed the
widefield preview's crosses and dark pixels only).

## 4. Decisions the user has made (do not re-ask)

- **Microscopes and confocals (2026-12-16, [CONFOCAL_PLAN.md](CONFOCAL_PLAN.md) §1):**
  - The teaching microscope stays. The AxioObserver becomes the "LED widefield microscope": the same
    lenses and camera, only the LED light source differs (multiband cube and LED switching kept).
  - One shared nosepiece with a new 40x/1.20 W lens; the teaching sCMOS camera only.
  - The LSCM is inspired by the lab's LSM 990 (no spectral array, Airyscan or Lightfield 4D). The
    spinning disk is a CSU-W1 type with the sCMOS camera (no EMCCD).
  - Order: after B23 and B22, the spinning disk before the LSCM.
  - Datasheet values stay marked "to verify" until the user gives figures.
- **Confocal choices (2026-12-18/19):** C3 start-up chooser later, the menu stays; the disk's scattered
  excitation = fill factor x glow; CSU-W1 data as placeholders. On the point scan the camera tab is
  called "Detector" (only there; "Camera" on the other stands). C1a was split into part 1 (physics)
  and part 2 (UI), like C2a.
- **Claude's memory** (2026-12-19): copied to the private paper repo, folder `claude-memory/` (snapshot;
  restore steps in its README). Refresh the copy before switching computers if it matters.

- **F1 Report a problem (2026-12-15):** the button sits in the page header; students without a GitHub
  account use *Copy report* (clipboard only, no e-mail address stored in the app).
- **Scope:** the simulator teaches acquisition; deconvolution and other post-processing are out.
- **Display:** *changed 2026-12-14 (B8, built):* Auto contrast by default; Manual only while
  photobleaching is on (so fading stays visible); photobleaching starts off for every specimen.
  The Results tab keeps Manual (levels from the stack). A note explains clipping.
- **Browser test findings (2026-12-14):** B7 grey out transmitted light for specimens without its
  model; B10 a closed shutter records dark frames (no auto-shutter); B9 a microscope change keeps
  specimen, stage and focus and resets everything else; B13 a specimen change clears the immersion
  drop, an objective change keeps it (Claude's proposal, not contradicted); B2 CSV next to JSON,
  not instead of it.
- **Acquire / Results (W1, 2026-12-15):** one Acquire button in the always-visible strip; an
  "Acquire as Z-stack" switch decides frame or stack; after a frame live view goes on, after a stack it
  stops and Results opens; downloads only in Results. A closed shutter records dark frames for both.
- **Layout (2026-12-15):** image up to ~800 px on wide screens; Results/channel thumbnails under the
  image, 2 per row; notes area of fixed height with its own scroll; a snapshot in solo view saves the
  solo picture as image.png.
- **Memory warning:** generic wording without MB numbers ("Large setup: ..."). *Changed 2026-12-14
  (B15):* warn only close to where the browser really runs out of memory, with reserve to back off:
  predicted peak (`microscope.predicted_browser_peak_mb`) above 3 GB of Pyodide's 4 GiB
  (`presets.BROWSER_MEMORY_WARNING_MB`). The 400 MB cache budget is unchanged (it only decides
  which other views stay cached). Measured peaks (headless Edge): start-up 406 MB, heaviest views
  1.22-1.62 GB; Pyodide's heap never shrinks (read it in the worker as
  `pyodide._module.HEAPU8.buffer.byteLength`).
- **Z-stacks:** range from "Set top / Set bottom"; warning at 200 frames, hard limit 600; stacks
  always dose live cells; live view stops after a stack.
- **Transmitted light:** separate phase objectives (Ph1/Ph2/Ph3) and a condenser turret; positive
  phase contrast; DIC with a continuous bias slider; transmitted channel in multi-channel mode with a
  motorised analyzer swap (+0.5 s). Refractive indices (Schürmann 2016): cytoplasm 1.360,
  nucleus 1.355, nucleoli 1.385, mitochondria/vesicles 1.40; PBS 1.334, culture medium 1.337,
  water 1.333, mountant 1.46.
- **GUI:** workflow tabs Settings / Objective / Light / Camera / Z-stack, an always-visible strip
  (focus, shutter, illumination), "Show all" off by default, grey-outs with a short physical reason.
- **Paper:** the Journal of Microscopy draft lives in a **private** repository
  repository; never put draft text in this public repo.
  `validation/make_figures.py [folder]` writes figures outside the repo. matplotlib is approved for
  development only (`.[validation]` extra). No GitHub–Zenodo connection; no archived copy for now.
  Phase objectives in the AxioObserver set: 10x and 20x only.

## 5. Architecture and internal notes

- **Three layers** (CLAUDE.md): physics in `src/microscope_sim/` (no UI imports), all help text in
  `didactic_help.py` (plain data; tooltips and notes < 700 characters, a test checks this), UI in
  `app/` (marimo, no physics). Unit suffixes on physical quantities; dataclasses; functions < 40
  lines; `np.random.default_rng(seed)`.
- **Runs in the browser** (Pyodide/WebAssembly, `marimo export html-wasm`, GitHub Pages). Allowed
  runtime packages: numpy, scipy, pillow, marimo, anywidget. Ask before adding anything.
- **Depth engine** (`slab_imaging.py`, `imager_cache.py`): thick specimens (> 20 µm) use an exact
  near slab plus a coarse, light-conserving far haze; the exact engine is kept while it needs
  ≤ 150 MB per dye (`EXACT_CHEAP_MB`). A thin dye inside a thick specimen is sized by the whole
  focus range (`engine_depth_um`). Coarse haze spectra are built in 32-plane float32 blocks and
  cropped to the optical band. Memory counts only built imagers (`view_memory_mb`; the 400 MB cache
  budget evicts other views; `memory_heavy` uses the predicted browser peak, B15).
- **Specimen primitives** (`specimens.py`): `SphereSet`, `LensSet` (oblate spheroids,
  chloroplasts), `TubeLayer` (vessels), dense `TissueLayer`s that return exact Z intervals per pixel
  column. Specimen dataclasses holding arrays need `eq=False`.
- **Spectra** are smooth approximations (two-sided Gaussian + red shoulder); autofluorescence is
  modelled as broad effective "dyes" (gut, yolk, chlorophyll, cell wall) in `presets.py`.
  Photostability values (bleaching half-lives) are marked as approximations.
- **marimo state pattern (B8, B9, B13):** a control's value cannot be set from code, only rebuilt
  with a new value. Such a control lives in its own cell, built from a `mo.state` (display range,
  immersion medium); its `on_change` stores the student's choice in that state. A handler never
  rebuilds its own cell (no self-loops), so the specimen and microscope menus sit in a cell of
  their own and the imaging controls cell reads `microscope_menu` (rebuilt on every microscope
  change). A state-driven rebuild reaches the page just *after* the new image: browser tests must
  `app.wait(...)` for it, not assert at once.
- **Live image size (B6):** Python renders and reasons on the 512 px grid (`display_px`); the
  StageView widget picks the shown size in the browser and scales drag distances and the scale bar by
  `display_px / shown size`. Never read the shown size back into Python: that would re-run the frame
  cell (a new noise realization) on every window resize.
- **Naming a control makes a cell re-run (B20):** marimo re-runs every cell that names a UI element
  (as a parameter) whenever its value changes, even if the cell only places or configures it. A cell
  that rebuilds student controls must never name a control that changes often (the stage, the focus);
  reach such widgets through a plain container (`stage_box`, `thumbnails_box`), which is not reactive.
  `tests/test_app_wiring.py` checks that nothing a student sets is downstream of `stage_view`.
- **Widgets that get clicked must not be rebuilt (PR #97):** a marimo UI element rebuilt while a
  click is on its way loses the click (the click goes to the replaced element, `on_change` never
  runs), and a `mo.state` does not help. Keep such widgets (the control tab bar) in a cell that
  never re-runs and show the changing content beside them. Exception (C1a): the control tab bar is
  rebuilt when the microscope changes, to call its camera tab "Detector" on the point scan; the open
  page survives in a plain dict (`open_control_page`), and `tests/test_app_wiring.py` checks that no
  other control rebuilds it. The Live/Results tabs are still rebuilt
  (they must be switched from code after a Z-stack). The Acquire button (W1) is made once in a cell
  of its own; what it will record is a LiveHtml line updated in place, never the button's label.
- **marimo quirks:** changing `disabled` recreates a control (use CSS grey-out instead); the
  `inert` attribute is stripped (use opacity + `pointer-events: none`); a control that moves up
  after a hidden one can render blank (keep controls in place, hide content); `run_button` can
  re-fire after state changes (test clicks in a real browser).
- **Browser testing:** before asking the user to test, run the end-to-end tests
  (`.venv\Scripts\python -m pytest tests\browser --browser`, which builds `site\` first; add
  `--site site` to reuse a build; a few minutes). They drive headless Edge or Chrome over the
  DevTools protocol with `websockets` (`tests/browser/cdp.py`, `app_driver.py`); set `BROWSER_PATH`
  if the browser is installed somewhere unusual. For a new check, extend `app_driver.py` rather
  than writing scratch scripts. Bypass the corporate proxy for localhost (`ProxyHandler({})`,
  `proxy=None`). marimo widgets live in shadow DOMs. The browser runs 32-bit Python, where some
  numpy calls fail silently on the page (e.g. `np.repeat` counts must be `np.intp`).
- **Benchmarks (browser, computer A, i5-12500H):** thick specimens at one color 215-330 MB, heap
  peak ~1.0-1.07 GB; three colors at 10x ~530 MB (warning shown); fine focus steps 25-130 ms;
  preparation steps ≤ ~1 s (leaf first view at 10x ~1.5 s).
- **Windows notes:** files mix CRLF and LF; scripted edits should keep each file's line endings.
  Run Python through `.venv\Scripts\python`. Never commit `site/`, screenshots or scratch files.

## 6. Start on another computer

```powershell
cd C:\Users\<you>\code\microscopy-simulator
git status                                   # must be clean before pulling
git switch main
git pull
git fetch --prune
git branch -a                                # remote: only main (merged branches are deleted)
git branch --merged main                     # local branches listed here can be deleted (git branch -d)
.venv\Scripts\uv sync --locked --extra dev --extra validation   # exact versions of uv.lock
.venv\Scripts\python -m pytest -q            # expect ~880 passed, 38 skipped (counts in the latest PR)
```

On a computer whose `.venv` has no `uv` yet: `.venv\Scripts\python -m pip install -e ".[dev]"` once,
then the `uv sync` line above.

Optional browser check: `.venv\Scripts\python scripts\build_web.py`, then
`.venv\Scripts\python -m http.server --bind 127.0.0.1 -d site 8000` and open
<http://127.0.0.1:8000>.

Claude's memory: copy the notes from the private paper repo (`claude-memory/README.md` has the
PowerShell lines), or start without them; this file and the AUDIT carry the project state.
