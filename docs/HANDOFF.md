# Handoff: project status and working notes

Read this at the start of a session on another computer. Claude's memory and chat history stay
on the computer where they were made; this file carries the context that matters.
The step-by-step sync routine is in [TWO_MACHINE_WORKFLOW.md](TWO_MACHINE_WORKFLOW.md), the work
queue in [AUDIT_2026-12.md](AUDIT_2026-12.md), the product spec in [SPEC.md](SPEC.md), the rules in
[CLAUDE.md](../CLAUDE.md).

*Last updated: 2026-12-11 (computer A, before a weekend on computer B).*

---

## 1. Repository and branch state

| Branch | State |
|---|---|
| `main` (a977b67) | Everything up to PR #54 merged, plus the corrected copyright name in LICENSE files. Tests: **549 passed, 4 skipped**. |
| `fix/bleed-through-wavelength` (afe3c27) | **P3**, pushed, **not ready: do not open/merge the PR yet** (see §3, item 1). Tests: 551 passed, 4 skipped. |
| `docs/handoff` | This file. Merge it so `main` carries the notes. |
| `docs/audit-backlog` (local only, computer A) and `origin/docs/audit-zstack-done` | Old versions of the audit list, superseded by `docs/AUDIT_2026-12.md` on main. Do not merge; can be deleted. |
| Other remote branches (`feat/...`, `fix/...`) | Already merged; can be deleted on GitHub. |

Pull requests: the user opens and merges them in the browser (no `gh` CLI). Claude pushes a branch,
then gives the compare link
`https://github.com/johanneswilbertz/microscopy-simulator/compare/main...<branch>?expand=1`
with a ready-to-paste title and description. After "merged", check with `git fetch` before building on it.

## 2. Done (most recent first)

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

1. **P3 (`fix/bleed-through-wavelength`, afe3c27): DO NOT MERGE YET.** All tests pass, but a cost
   check on computer A found a real problem. Imaging each dye at its detected wavelength gives
   bleed-through its own optics (fixed cells, three channels at 63x: DAPI 452 nm, EGFP-through-DAPI
   462 nm, EGFP 522 nm, mCherry 612 nm = 4 optics builders, ~527 MB). That exceeds the 400 MB
   budget, and `build_optics` then **never finishes** (old code: 2.8 s, 174 MB). At 10x it finishes
   but needs 372 MB instead of 256 MB. To do: find why the builders do not share the diffraction
   integral (`_optics_group` / `psf.ScaledProfiles`) or why they cost so much at 63x; options are
   sharing one profile set across wavelengths, snapping detected wavelengths to a few shared values
   (e.g. 10 nm steps, or reusing the dye's own-channel optics when the PSF width differs by < ~5 %),
   and making sure preparation can never loop forever when a view exceeds the budget (that guard is
   worth adding in any case). Add a test: three-channel fixed cells at 63x prepare within the budget.
   Measurement recipe: build `frames` for the DAPI, GFP and mCherry cubes, loop
   `microscope.build_optics(frames, time_budget_ms=400)` until True, then `view_memory_mb(frames)`;
   old behaviour = patch `microscope.detected_wavelength_nm` to return the emission peak.
2. **P4 `fix/visible-dyes-threshold`**: `visible_dyes` drops dyes by per-molecule ratio
   (`MIN_RELATIVE_SIGNAL = 1e-3`), ignoring how much dye there is; threshold on expected peak
   photons per pixel vs read noise instead.
3. **U3 `fix/no-light-warning`**: when no excitation reaches any dye, say so instead of letting
   auto contrast stretch read noise into "grain".
4. **Paper readiness** (no deadline; options already chosen, see AUDIT §Paper readiness):
   H1-H4 (AxioObserver objectives, Colibri 7 LEDs, filter set 90 HE, measured ORCA camera),
   R2 CITATION.cff, R3 tagged release (no Zenodo), R4 lock file (`uv lock`), R6 teacher guide,
   R7 load/update timing on student laptops.
5. **Roadmap:** slide mini-map (with U4 stage travel per specimen, U5 focus-depth gauge);
   snapshot + metadata export.
6. **Later:** U8 readouts, U10 accessibility, U11/U12 responsiveness, cleanup P5, P7-P9.
7. **Postponed until all of the above exist:** guided challenges and end-to-end browser tests
   (do not start earlier; `pytest-playwright` would need approval).

Possible follow-ups noted but not scheduled: the first 10x view of the leaf has one ~1.5 s
preparation step in the browser; depth-dependent spherical aberration (oil lens into water).

## 4. Decisions the user has made (do not re-ask)

- **Scope:** the simulator teaches acquisition; deconvolution and other post-processing are out.
- **Display:** "Manual" display range stays the default everywhere, also for thick specimens
  (with Auto contrast, photobleaching would not be visible). A note explains clipping.
- **Memory warning:** generic wording without MB numbers ("Large setup: ..."); browser budget 400 MB.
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
  cropped to the optical band. Memory counts only built imagers (`memory_heavy`, 400 MB budget).
- **Specimen primitives** (`specimens.py`): `SphereSet`, `LensSet` (oblate spheroids,
  chloroplasts), `TubeLayer` (vessels), dense `TissueLayer`s that return exact Z intervals per pixel
  column. Specimen dataclasses holding arrays need `eq=False`.
- **Spectra** are smooth approximations (two-sided Gaussian + red shoulder); autofluorescence is
  modelled as broad effective "dyes" (gut, yolk, chlorophyll, cell wall) in `presets.py`.
  Photostability values (bleaching half-lives) are marked as approximations.
- **marimo quirks:** changing `disabled` recreates a control (use CSS grey-out instead); the
  `inert` attribute is stripped (use opacity + `pointer-events: none`); a control that moves up
  after a hidden one can render blank (keep controls in place, hide content); `run_button` can
  re-fire after state changes (test clicks in a real browser).
- **Browser testing:** before asking the user to test, build the site
  (`.venv\Scripts\python scripts\build_web.py`), serve it
  (`.venv\Scripts\python -m http.server --bind 127.0.0.1 -d site 8000`) and drive headless Edge
  over the DevTools protocol (`msedge --headless=new --remote-debugging-port=9333
  --user-data-dir=<temp folder>`) with Python + `websockets` (a marimo dependency). Bypass the
  corporate proxy for localhost (`ProxyHandler({})`, `proxy=None`). marimo widgets live in shadow
  DOMs. Close only that Edge instance afterwards. The helper scripts were scratch files on
  computer A and are not in the repo; rewrite small ones as needed.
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
git branch -a                                # fix/bleed-through-wavelength should be listed
.venv\Scripts\python -m pip install -e ".[dev]"   # pyproject changed (licence metadata)
.venv\Scripts\python -m pytest -q            # expect 549 passed, 4 skipped on main
git switch fix/bleed-through-wavelength       # to continue with P3
.venv\Scripts\python -m pytest -q            # expect 551 passed, 4 skipped
```

Optional browser check: `.venv\Scripts\python scripts\build_web.py`, then
`.venv\Scripts\python -m http.server --bind 127.0.0.1 -d site 8000` and open
<http://127.0.0.1:8000>.
