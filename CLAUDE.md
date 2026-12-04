# Microscopy Simulator

A Python widefield fluorescence microscopy simulator.

## Rules

### Git workflow
- Always work on a feature branch (e.g. `feature/psf-model`, `fix/noise-scaling`). Create it from an up-to-date `main` before making changes.
- Never push directly to `main`. All changes reach `main` through a pull request.

### Performance
- Keep image arrays at 512x512 pixels for speed. Don't increase the default image size; if a larger array seems necessary, ask first.

### Testing
- Write pytest tests for every optical formula (e.g. Abbe/Rayleigh resolution limits, PSF models, numerical aperture, magnification and pixel-size relations, depth of field).
- Check results against known analytical values with an explicit tolerance (`pytest.approx` or `numpy.testing.assert_allclose`).
- Put tests in `tests/` and run them with `pytest`.
