# Handoff: project status and working notes

Read this at the start of a session on another computer. Claude's memory and chat history stay
on the computer where they were made; this file carries the context that matters.
The step-by-step sync routine is in [TWO_MACHINE_WORKFLOW.md](TWO_MACHINE_WORKFLOW.md), the work
queue in [AUDIT_2026-12.md](AUDIT_2026-12.md), the product spec in [SPEC.md](SPEC.md), the rules in
[CLAUDE.md](../CLAUDE.md).

*Last updated: 2026-12-12 (computer B: P3 merged, M1 OTF mirror symmetry).*

---

## 1. Repository and branch state

| Branch | State |
|---|---|
| `main` (a977b67) | Everything up to PR #54 merged, plus the corrected copyright name in LICENSE files. Tests: **549 passed, 4 skipped**. |
| `fix/bleed-through-wavelength` | **P3**, merged (PR #56). |
| `docs/handoff` | This file. Merge it so `main` carries the notes. |
| `docs/audit-backlog` (local only, computer A) and `origin/docs/audit-zstack-done` | Old versions of the audit list, superseded by `docs/AUDIT_2026-12.md` on main. Do not merge; can be deleted. |
| Other remote branches (`feat/...`, `fix/...`) | Already merged; can be deleted on GitHub. |

Pull requests depend on the computer. **Computer B** has the `gh` CLI, logged in: once the user
approves, Claude opens the PR itself (`gh pr create --body-file ...`) and merges it only when the user
says so. **Computer A** has no `gh` CLI: Claude pushes a branch, then gives the compare link
`https://github.com/johanneswilbertz/microscopy-simulator/compare/main...<branch>?expand=1`
with a ready-to-paste title and description, and the user opens and merges it in the browser.
On both, every commit, push, PR and merge still needs the user's approval. After a merge, check with
`git fetch` before building on it.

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

1. **P3 (`fix/bleed-through-wavelength`): fixed on computer B (2026-12-12), PR to merge.** Findings:
   the endless preparation was an older bug, not P3's: it also happened before P3 whenever several
   frames were prepared without `set_view` (`build_optics` evicted one frame's imager to make room
   for the next and rebuilt it forever); `build_optics` now keeps every imager of the frames it
   prepares. Sharing the diffraction integral saves time, not memory (OTFs are per wavelength).
   Fix chosen by the user: a dye is imaged at its detected wavelength in its own channels (the cube
   passes >= half of what its best single-band cube passes); faint bleed-through borrows that best
   cube's wavelength and optics (`spectra.imaging_wavelength_nm`). Fixed cells, DAPI/GFP/mCherry
   channels at 63x: 3 optics sets, 562 MB (P3 before the fix: 4 sets, 771 MB; before P3: 565 MB).
2. **M1 memory reduction (`feat/otf-mirror-symmetry`, 2026-12-12).** Done: with the right
   immersion the PSF at -dz equals the one at +dz, so widefield OTFs are stored once per |dz|
   (`imaging.psf_mirror_symmetric`, `otf_table_defocus_um`); with a mismatch every signed defocus is
   kept. Exact (no approximation); image time unchanged, OTFs ~25 % faster to compute. Fixed cells,
   three channels: 63x 562 -> 413 MB, 10x 256 -> 201 MB. 63x is still just above the 400 MB budget
   ("Large setup" shows): the rest is the specimen spectra (~75 MB per dye). Rejected, measured:
   float16 OTFs (each image 2x slower), cropping OTFs to the optical band (at 63x the band fills
   the grid; even 8 um out of focus no plane is negligible). Open: the user decides whether ~413 MB
   is acceptable or the warning threshold should change.
   Measurement: build `frames` for the DAPI, GFP and mCherry cubes, `set_view(frames)`, loop
   `build_optics(frames, time_budget_ms=400)` until True, then `view_memory_mb(frames)`.
3. **P4 `fix/visible-dyes-threshold` (2026-12-12).** Done: a dye is imaged when its expected peak
   signal per pixel reaches 1x the read noise (`VISIBLE_MULTIPLE_OF_READ_NOISE`; peak dye amount per
   um^2 from `specimens.peak_column_density_per_um2`, cached per specimen and dye). Chosen by the
   user over 0.1x, which imaged dyes too faint to see at ~2x memory and focus time in thick
   specimens. Own-channel test uses excitation x emission (`spectra.channel_brightness`), so
   bleed-through reuses the dye's own optics. Arabidopsis 63x GFP channel: 4 dyes, ~447 MB.
   Browser cost: the estimate scans the whole stage travel once per specimen and dye, so the first
   image of a newly chosen specimen comes ~1.1-1.4 s later for live cells (0.9 -> 2.0 s) and the
   cytoskeleton (1.6 -> 3.0 s); other specimens unchanged. *Possible follow-up* (if the user finds
   the delay annoying): scan only +/- 400 um for the statistically uniform slides (cell cultures,
   beads: same result, ~3x faster); keep the full scan for structured specimens (zebrafish yolk
   would be 0.35x too low in +/- 400 um).
   *Fixed after merge (`fix/bleed-through-light-imager`):* P4 made a single GFP channel at 63x/100x
   image DAPI and mCherry bleed-through with full engines (413/467 MB, "Large setup"). Faint
   bleed-through (<= 2 % of the frame's brightest own-channel dye) whose own channel is not on
   screen now uses the light preview engine (`VirtualMicroscope.light_dyes`): 178/200 MB, image
   differs < 0.1 % of the peak. In multi-channel views it still shares the full engines.
4. **U3 `fix/no-light-warning` (2026-12-12).** Done: when no laser line is on, or none that is on
   passes the cube's excitation filter (single-channel mode only; channel presets always match),
   a note under the image (always shown, chosen by the user) names the blocked lines, the cube's
   band and the line to switch on (`VirtualMicroscope.excitation_reaches_sample`,
   `didactic_help.NO_EXCITATION_NOTES`). The image stays physical (read noise). No note when the
   light passes but excites no dye (e.g. Cy5 cube on fixed cells): a real result to learn to read.
5. **Paper readiness** (no deadline; options already chosen, see AUDIT §Paper readiness):
   H1 done (2026-12-12, "Microscope" choice, AxioObserver starts at 10x/0.45 (user); its 20x/0.8
   needs ~285 MB per color, three colors ~800 MB, accepted with "Large setup"; `presets.MicroscopeModel` gets the light source, cubes
   and camera in H2-H4; light maps and the dye-density scan now cover the 5x field). H2+H3 done
   (2026-12-12): Colibri 7 LEDs through set 90 HE, sequential LED switching only (AUDIT). H4 started (ORCA-Flash4.0 LT preset from the
   datasheet plus assumed gain/offset/QE curve; `scripts/photon_transfer.py` for the E3
   measurement); open: paste the E3 results into presets.py. R2 CITATION.cff done
   (2026-12-13, no ORCID yet). Next R3 tagged release (no Zenodo), R4 lock file (`uv lock`), R6 teacher guide,
   R7 load/update timing on student laptops.
6. **Roadmap:** slide mini-map (with U4 stage travel per specimen, U5 focus-depth gauge);
   snapshot + metadata export.
7. **Later:** U8 readouts, U10 accessibility, U11/U12 responsiveness, cleanup P5, P7-P9.
8. **Postponed until all of the above exist:** guided challenges and end-to-end browser tests
   (do not start earlier; `pytest-playwright` would need approval).

**Computer B is slower than computer A** (user, 2026-12-12), and student laptops may be in the same
speed class, so slow steps there are a real signal for R7 and U11/U12, not just test noise. Do not
compare its timings with numbers from computer A. Two timing tests fail or are borderline there,
also on `main`: `test_thick_specimen.py::test_preparation_runs_in_short_steps_and_the_preview_is_close`
(first step of the thick bead block at 63x 1.7-1.9 s CPU, limit 1.0 s) and
`test_zebrafish.py::test_thick_engine_fits_the_browser_budget` (~1.5 s, limit 1.5 s). Full suite on
computer B with P3: 552 passed, 2 failed (these two), 4 skipped.

Possible follow-ups noted but not scheduled: the first 10x view of the leaf has one ~1.5 s
preparation step in the browser; depth-dependent spherical aberration (oil lens into water);
in the quick preview of thick specimens (slab engine), a sharp in-focus bead has a faint dark ring
(~1 % of its peak, from the band-cropped Gaussian near OTFs; `fix/preview-bead-streaks` fixed the
widefield preview's crosses and dark pixels only).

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
