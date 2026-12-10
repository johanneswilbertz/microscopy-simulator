"""DIC / Nomarski (T4): sheared, biased beams; relief along the shear; bias sign; exact sphere patches."""

import math

import numpy as np
import pytest

from microscope_sim import brightfield as bf
from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope
from microscope_sim.presets import (
    DIC_EXTINCTION_LEAK, DIC_POLARIZER_TRANSMISSION, DIC_POSITION, DIC_SHEAR_FRACTION, OBJECTIVES, WATER,
)
from microscope_sim.specimens import Ellipsoid, Specimen
from microscope_sim.weak_object import DicPrism, TransmittedOptics, exact_thin_layer_image, weak_object_image

PIXEL_UM = 0.08
SHEAR_UM = DIC_SHEAR_FRACTION * 0.55 / 0.75  # 40x / 0.75


def _optics(condenser_na: float = 0.5) -> TransmittedOptics:
    return TransmittedOptics(0.75, condenser_na, 550.0, WATER.refractive_index)


def _prism(bias_nm: float, angle_deg: float = 45.0) -> DicPrism:
    return DicPrism(SHEAR_UM, math.radians(angle_deg), 2 * math.pi * bias_nm / 550.0)


def _weak_phase(n: int = 128) -> np.ndarray:
    """A few faint blobs (< 0.3 rad): inside the weak-object range."""
    y, x = (np.mgrid[:n, :n] - n / 2) * PIXEL_UM
    return (0.25 * np.exp(-((x - 1) ** 2 + y**2) / (2 * 0.6**2))
            + 0.15 * np.exp(-((x + 2) ** 2 + (y + 1.5) ** 2) / (2 * 0.3**2))
            + 0.3 * np.exp(-(x**2 + (y - 2.5) ** 2) / (2 * 1.5**2)))


def _fast(phase, defocus_um, prism):
    return weak_object_image(phase[None], np.zeros_like(phase)[None], [0.0], defocus_um, _optics(), PIXEL_UM,
                             prism=prism)


@pytest.mark.parametrize("bias_nm", [0.0, 25.0, 70.0, -70.0, 135.0])
@pytest.mark.parametrize("defocus_um", [0.0, 1.0])
def test_fast_dic_matches_the_exact_abbe_image_of_a_weak_object(bias_nm, defocus_um):
    phase = _weak_phase()
    exact = exact_thin_layer_image(phase, np.zeros_like(phase), defocus_um, _optics(), PIXEL_UM, prism=_prism(bias_nm))
    fast = _fast(phase, defocus_um, _prism(bias_nm))
    error = np.sqrt(np.mean((fast - exact) ** 2)) / np.sqrt(np.mean((exact - exact.mean()) ** 2))
    assert error < (0.3 if bias_nm == 0.0 and defocus_um else 0.06)  # zero bias + defocus: 2nd order only


@pytest.mark.parametrize("bias_nm", [0.0, 40.0, 137.5])
def test_background_is_sin2_of_half_the_bias(bias_nm):
    """Empty field: the two beams differ only by the bias; the analyzer passes sin^2(b/2)."""
    flat = _fast(np.zeros((64, 64)), 0.0, _prism(bias_nm))
    assert np.allclose(flat, math.sin(math.pi * bias_nm / 550.0) ** 2, atol=1e-6)


def test_bias_sign_swaps_lit_and_shadowed_sides():
    phase = _weak_phase()
    plus = _fast(phase, 0.0, _prism(70.0))
    minus = _fast(phase, 0.0, _prism(-70.0))
    background = math.sin(math.pi * 70.0 / 550.0) ** 2
    assert np.corrcoef((plus - background).ravel(), (minus - background).ravel())[0, 1] < -0.95


def test_relief_is_shading_along_the_shear():
    """A round bump is bright on one side and dark on the other, along the shear diagonal."""
    n = 128
    y, x = (np.mgrid[:n, :n] - n / 2) * PIXEL_UM
    image = _fast(0.3 * np.exp(-(x**2 + y**2) / (2 * 0.8**2)), 0.0, _prism(70.0)) - math.sin(math.pi * 70 / 550) ** 2
    c, step = n // 2, 10
    along = image[c + step, c + step] - image[c - step, c - step]  # the two sides along the 45 degree shear
    across = image[c + step, c - step] - image[c - step, c + step]  # the two sides across it
    assert abs(along) > 0.02
    assert abs(across) < 0.05 * abs(along)


def test_detail_without_gradient_along_the_shear_is_invisible():
    """Stripes running parallel to the shear have no phase change along it: DIC cannot see them."""
    n = 128
    y, x = (np.mgrid[:n, :n]) * PIXEL_UM
    period_um = n * PIXEL_UM / 8
    parallel = 0.2 * np.cos(2 * np.pi * (x - y) / period_um)  # changes only across the shear direction
    across = 0.2 * np.cos(2 * np.pi * (x + y) / period_um)  # changes along it
    hidden = _fast(parallel, 0.0, _prism(70.0))
    seen = _fast(across, 0.0, _prism(70.0))
    assert np.ptp(hidden) < 0.02 * np.ptp(seen)


def test_zero_bias_dark_background_with_both_edges_bright():
    n = 128
    y, x = (np.mgrid[:n, :n] - n / 2) * PIXEL_UM
    image = _fast(0.3 * np.exp(-(x**2 + y**2) / (2 * 0.8**2)), 0.0, _prism(0.0))
    c, step = n // 2, 10
    assert image[0, 0] < 1e-6
    lit = image[c + step, c + step], image[c - step, c - step]
    assert min(lit) > 1e-4 and abs(lit[0] - lit[1]) < 0.1 * max(lit)  # symmetric: no relief direction


def test_cell_layers_dic_equals_the_reference_sum():
    """The app's fast slab sum (CellLayers.dic_terms) agrees with weak_object_image on one thin object."""
    blob = Ellipsoid((0.0, 0.0, 2.0), (1.5, 1.5, 0.5), 1.0, label="nucleus")
    cells = bf.CellLayers(Specimen("t", ellipsoids=(blob,), medium=WATER), 0.1625, 128, padding_px=64)
    plain = bf.relative_image(cells, (), _optics(), 2.0)
    dic = bf.relative_image(cells, (), _optics(), 2.0, _prism(70.0))
    background = math.sin(math.pi * 70 / 550) ** 2 + DIC_EXTINCTION_LEAK
    assert np.median(dic) == pytest.approx(background, rel=0.02)
    assert np.ptp(dic) / background > 5 * np.ptp(plain)  # in focus: DIC shows what brightfield cannot


def test_sphere_patch_matches_dense_sampling(monkeypatch):
    """The fast sphere patch (few directions, mirror symmetry) agrees with a dense direction sum."""
    optics, prism = _optics(0.4), _prism(70.0)
    fast, grid_um = bf.sphere_dic_patch(1.5, "polystyrene", optics, 1.5, 0.08, prism)
    bf.sphere_dic_patch.cache_clear()
    monkeypatch.setattr(bf, "_dic_sampling", lambda o, d: (16, 16))
    dense, dense_grid_um = bf.sphere_dic_patch(1.5, "polystyrene", optics, 1.5, 0.08, prism)
    bf.sphere_dic_patch.cache_clear()
    assert grid_um == dense_grid_um
    assert np.sqrt(np.mean((fast - dense) ** 2)) < 0.05 * np.sqrt(np.mean(dense**2))


def test_sphere_patch_mirror_needs_a_diagonal_shear():
    with pytest.raises(ValueError):
        bf.sphere_dic_patch(1.5, "silica", _optics(0.4), 0.0, 0.16, _prism(70.0, angle_deg=0.0))


def _settings(**kwargs) -> AcquisitionSettings:
    base = dict(specimen_name="Microspheres 3 µm (in water)", objective_name="40x / 0.75 Dry", focus_um=1.5,
                laser_power_mw=1.0, exposure_ms=50.0, illumination="Transmitted light")
    return AcquisitionSettings(**{**base, **kwargs})


def test_microscope_dic_prism_follows_the_turret_and_objective():
    scope = VirtualMicroscope()
    assert scope.dic_prism(_settings()) is None
    prism = scope.dic_prism(_settings(condenser=DIC_POSITION, dic_bias_nm=55.0))
    assert prism.shear_um == pytest.approx(DIC_SHEAR_FRACTION * 0.55 / OBJECTIVES["40x / 0.75 Dry"].numerical_aperture)
    assert prism.bias_rad == pytest.approx(2 * math.pi * 55.0 / 550.0)
    # DIC lights the sample through the open aperture, like brightfield
    assert scope.transmitted_optics(_settings(condenser=DIC_POSITION)) == scope.transmitted_optics(_settings())


def test_dic_is_dimmer_than_brightfield_by_polarizers_and_bias():
    scope = VirtualMicroscope()
    bright = np.median(scope.brightfield_image(_settings(focus_um=60.0)))  # far above the beads: clear field
    dic = np.median(scope.brightfield_image(_settings(focus_um=60.0, condenser=DIC_POSITION, dic_bias_nm=70.0)))
    expected = DIC_POLARIZER_TRANSMISSION * (math.sin(math.pi * 70.0 / 550.0) ** 2 + DIC_EXTINCTION_LEAK)
    assert dic / bright == pytest.approx(expected, rel=0.02)
