# Project Rules & Coding Standards (`CLAUDE.md`)

Project status, goals, roadmap and the user's decisions live in [docs/PROJECT.md](docs/PROJECT.md); physics models, architecture notes and measurements in [docs/DESIGN.md](docs/DESIGN.md). Read PROJECT.md at the start of a session and before planning any feature; these rules describe *how* to build it. Keep PROJECT.md short and current (status in §1, one line per finished item); there are no other planning files.

## Mission
Students often treat a microscope like a simple digital camera. Every feature must teach a **physical trade-off, hardware limit, or real-world imaging consequence**. Prefer physically grounded models over cosmetic effects, and make the consequences of student choices clearly visible in the image.

## Role & Communication Style
- The user is a domain expert in microscopy/biology who is a beginner in Python software engineering and Git.
- Always explain architectural decisions in plain, concise English.
- Work in small, incremental steps: implement one feature at a time, verify it passes tests, and wait for user confirmation before starting the next feature.
- Ask before adding any new third-party Python packages (keep dependencies minimal and Pyodide/WebAssembly-compatible).

## Architecture & Code Readability
- **Strict separation of concerns:** there are three layers, and nothing in a lower layer may import from a higher one.
  1. **Physics engine (`src/microscope_sim/`):** all optical physics, synthetic 3D specimen generation, detector noise, photobleaching, and image export. Never import UI libraries (e.g. `marimo`) inside `src/microscope_sim/`.
  2. **Educational text (`src/microscope_sim/didactic_help.py`):** all tooltip and hint copy, stored as plain data (no logic, no UI code), so educators can edit explanations without touching layout code.
  3. **UI (`app/`):** the Marimo app. It only wires controls to engine functions and displays results; it contains no physics.
- **Explicit units in variable names:** Always suffix physical quantities with their units (e.g., `z_um`, `wavelength_nm`, `exposure_ms`, `pixel_size_nm`, `laser_power_mw`, `z_step_um`).
- **Typed dataclasses:** Represent microscope hardware, objectives, fluorophores, and acquisition settings using `@dataclass` structures with type hints.
- **Short, documented functions:** Keep functions modular (< 40 lines) with clear docstrings stating the physical model or formula used.
- **Reproducibility:** Use `np.random.default_rng(seed)` for all stochastic noise and procedural specimen generation.

## Didactic UI Rules
- Every button, slider, dropdown, and toggle must have a tooltip entry in `didactic_help.py` covering: (1) what the control does physically, (2) how it changes the image, and (3) key trade-offs or common beginner pitfalls.
- Tooltips must respect the global **"Didactic Hints: On / Off"** toggle.
- Add a test that fails if a UI control has no matching help entry.

## Deployment & Dependencies
- The app must run entirely in the student's browser (Marimo `html-wasm` export hosted on GitHub Pages). Students install nothing.
- Allowed runtime packages: `numpy`, `scipy`, `pillow`, `marimo`, `anywidget` (approved for mouse-drag stage panning). Anything else must be Pyodide-compatible and approved by the user first.
- Development-only tools (e.g. `pytest`, `playwright`) do not ship to the browser, but still require user approval before they are added.

## Performance & Simulation Standards
- Default simulation grid: `512 x 512` pixels in XY for responsive real-time slider updates.
- Cache/precompute 3D ground-truth specimen volumes when the sample changes; compute 2D focal slices and camera noise on the fly when sliders move.
- Target < 100 ms per slider update in the browser. Avoid recomputing anything that has not changed.
- Keep all hardware presets, fluorophore spectra, and physical constants in `src/microscope_sim/presets.py`.

## Testing & Git Workflow
- Never commit or push directly to `main`. Always create a descriptive feature branch (`feat/...`, `fix/...`, `docs/...`).
- Write `pytest` unit tests in `tests/` for every new optical or detector feature to verify physical invariants (e.g., Rayleigh resolution scaling, intensity linearity, photobleaching decay).
- Run `pytest` and show a clean `git diff` summary before committing.
- Run Python through the project environment: `.venv\Scripts\python -m pytest`.
