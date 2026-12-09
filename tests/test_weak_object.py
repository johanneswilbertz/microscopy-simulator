"""Transmitted light, T1: weak-object transfer functions (brightfield core)."""

import numpy as np
import pytest

from microscope_sim.weak_object import (
    TransmittedOptics, cross_coefficient, exact_thin_layer_image, transfer_functions, weak_object_image,
)

PIXEL_UM, SIZE = 0.1, 128
DRY_40X = TransmittedOptics(objective_na=0.75, condenser_na=0.4, wavelength_nm=550.0, medium_index=1.334)


def _optics(condenser_na):
    return TransmittedOptics(0.75, condenser_na, 550.0, 1.334)


def _bump(peak, sigma_um=0.4):
    """A small round phase (or absorption) bump in the middle of the field."""
    y, x = (np.mgrid[:SIZE, :SIZE] - SIZE // 2) * PIXEL_UM
    return peak * np.exp(-(x**2 + y**2) / (2 * sigma_um**2))


def _image(phase, loss, defocus_um, optics=DRY_40X):
    """One slab at height 0, focus at `defocus_um` above it."""
    return weak_object_image(phase[None], loss[None], [0.0], defocus_um, optics, PIXEL_UM)


def test_transfer_is_normalized_to_the_clear_background():
    """C(0) = 1, so a uniform weak absorber dims the image to 1 - 2 alpha (~ exp(-2 alpha))."""
    assert cross_coefficient(np.array([0.0]), DRY_40X, 0.0)[0] == pytest.approx(1.0)
    image = _image(np.zeros((SIZE, SIZE)), np.full((SIZE, SIZE), 0.01), 0.0)
    assert image.mean() == pytest.approx(0.98, abs=1e-4)


@pytest.mark.parametrize("condenser_na", [0.1, 0.4, 0.7])
def test_transparent_object_is_invisible_in_focus(condenser_na):
    """In focus the pupil is real: no phase transfer, at any condenser setting (incl. nearly wide open)."""
    h_phase, _ = transfer_functions(_optics(condenser_na), 0.0, PIXEL_UM, (SIZE, SIZE))
    assert np.abs(h_phase).max() < 1e-6
    contrast = _image(_bump(0.1), np.zeros((SIZE, SIZE)), 0.0, _optics(condenser_na)) - 1.0
    assert np.abs(contrast).max() < 1e-5
    # The exact (non-linear) image of the same weak object is nearly flat as well.
    exact = exact_thin_layer_image(_bump(0.1), np.zeros((SIZE, SIZE)), 0.0, _optics(condenser_na), PIXEL_UM)
    defocused = _image(_bump(0.1), np.zeros((SIZE, SIZE)), 1.0, _optics(condenser_na)) - 1.0
    assert np.abs(exact - 1.0).max() < 0.1 * np.abs(defocused).max()


def test_defocus_reveals_phase_and_contrast_reverses_through_focus():
    """Transport of intensity: a positive phase bump (a weak converging lens) is bright with the focus
    above it and dark with the focus below it."""
    phase, none = _bump(0.1), np.zeros((SIZE, SIZE))
    above, below = _image(phase, none, 1.0), _image(phase, none, -1.0)
    center = (SIZE // 2, SIZE // 2)
    assert above[center] > 1.01 and below[center] < 0.99
    assert (above - 1.0) == pytest.approx(-(below - 1.0), abs=1e-6)


def test_cutoff_is_objective_plus_condenser_na():
    """The finest transmitted detail is (NA_o + NA_c) / lambda: opening the condenser raises resolution."""
    f = np.array([1.0, 0.95, 1.05])  # fractions of the cut-off
    for condenser_na in (0.0, 0.3, 0.6):
        optics = _optics(condenser_na)
        c = cross_coefficient(f * optics.cutoff_per_um, optics, 0.0)
        assert abs(c[1]) > 1e-3 and c[2] == 0.0
    assert _optics(0.6).cutoff_per_um > _optics(0.3).cutoff_per_um > _optics(0.0).cutoff_per_um


@pytest.mark.parametrize("condenser_na, defocus_um", [(0.2, 1.0), (0.5, -0.7), (0.0, 0.5)])
def test_weak_object_model_matches_the_exact_image_for_weak_objects(condenser_na, defocus_um):
    """For 0.05 rad of phase and 2 % absorption, the linear model agrees with the full Abbe sum."""
    phase, loss = _bump(0.05), _bump(0.01, sigma_um=0.6)
    optics = _optics(condenser_na)
    linear = _image(phase, loss, defocus_um, optics) - 1.0
    exact = exact_thin_layer_image(phase, loss, defocus_um, optics, PIXEL_UM) - 1.0
    assert np.abs(linear - exact).max() < 0.08 * np.abs(exact).max()


def test_strong_phase_is_only_approximate():
    """Documented limit: at ~1.5 rad (a cell nucleus) the linear model is off by tens of percent."""
    phase, none = _bump(1.5, sigma_um=0.8), np.zeros((SIZE, SIZE))
    linear = _image(phase, none, 1.0) - 1.0
    exact = exact_thin_layer_image(phase, none, 1.0, DRY_40X, PIXEL_UM) - 1.0
    assert np.abs(linear - exact).max() > 0.1 * np.abs(exact).max()
