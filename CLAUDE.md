# Project Rules & Coding Standards (`CLAUDE.md`)

## Role & Communication Style
- The user is a domain expert in microscopy/biology who is a beginner in Python software engineering and Git.
- Always explain architectural decisions in plain, concise English.
- Work in small, incremental steps: implement one feature at a time, verify it passes tests, and wait for user confirmation before starting the next feature.
- Ask before adding any new third-party Python packages (keep dependencies minimal and Pyodide/WebAssembly-compatible).

## Architecture & Code Readability
- **Strict separation of concerns:** Put all optical physics, synthetic 3D specimen generation, and detector noise simulation in `src/microscope_sim/`. Never import UI libraries inside `src/microscope_sim/`.
- **Explicit units in variable names:** Always suffix physical quantities with their units (e.g., `z_um`, `wavelength_nm`, `exposure_ms`, `pixel_size_nm`).
- **Typed dataclasses:** Represent microscope hardware, objectives, fluorophores, and acquisition settings using `@dataclass` structures with type hints.
- **Short, documented functions:** Keep functions modular (< 40 lines) with clear docstrings stating the physical model or formula used.
- **Reproducibility:** Use `np.random.default_rng(seed)` for all stochastic noise and procedural specimen generation.

## Performance & Simulation Standards
- Default simulation grid: `512 x 512` pixels in XY for responsive real-time slider updates.
- Cache/precompute 3D ground-truth specimen volumes when the sample changes; compute 2D focal slices and camera noise on the fly when sliders move.
- Keep all hardware presets, fluorophore spectra, and physical constants in `src/microscope_sim/presets.py`.

## Testing & Git Workflow
- Never commit or push directly to `main`. Always create a descriptive feature branch (`feat/...`, `fix/...`, `docs/...`).
- Write `pytest` unit tests in `tests/` for every new optical or detector feature to verify physical invariants (e.g., Rayleigh resolution scaling, intensity linearity, photobleaching decay).
- Run `pytest` and show a clean `git diff` summary before committing.
