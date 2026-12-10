"""Zernike phase contrast (T3): condenser annulus + objective phase ring, halos, shade-off, mismatch."""

import numpy as np
import pytest

from microscope_sim import brightfield as bf
from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope
from microscope_sim.photon_budget import phase_ring_transmission, photons_per_molecule
from microscope_sim.presets import (
    CONDENSER_POSITIONS, EGFP, LIGHT_PATHS, OBJECTIVES, PHASE_RINGS, SCMOS_CAMERA, WATER,
)
from microscope_sim.specimens import Ellipsoid, Specimen
from microscope_sim.weak_object import (
    RADIAL_SAMPLES, TransmittedOptics, cross_coefficient, direct_light_na2, radial_transfer,
)

PIXEL_UM = 0.1625  # 40x
SIZE_PX = 256


def _optics(annulus: str = "Ph2", ring: str | None = "Ph2", objective_na: float = 0.75) -> TransmittedOptics:
    inner, outer = PHASE_RINGS[annulus].annulus_na
    extra = {}
    if ring is not None:
        r = PHASE_RINGS[ring]
        extra = dict(ring_na=r.ring_na, ring_amplitude=r.ring_amplitude, ring_phase_rad=r.ring_phase_rad)
    return TransmittedOptics(objective_na, outer, 550.0, WATER.refractive_index, condenser_inner_na=inner, **extra)


def _brightfield(condenser_na: float = 0.4) -> TransmittedOptics:
    return TransmittedOptics(0.75, condenser_na, 550.0, WATER.refractive_index)


def _cells(semi_axes_um, z_um: float = 2.0) -> bf.CellLayers:
    """One object of nucleus-like index (weak phase) in water at the field center."""
    blob = Ellipsoid((0.0, 0.0, z_um), semi_axes_um, 1.0, label="nucleus")
    return bf.CellLayers(Specimen("test", ellipsoids=(blob,), medium=WATER), PIXEL_UM, SIZE_PX, padding_px=64)


def _radial_mean(image, r_um):
    """Mean of the image on a thin ring of radius r_um around the center."""
    x = (np.arange(image.shape[0]) - image.shape[0] // 2) * PIXEL_UM
    r = np.hypot(x[None, :], x[:, None])
    return float(image[np.abs(r - r_um) < PIXEL_UM].mean())


def test_turret_offers_brightfield_and_every_annulus():
    assert CONDENSER_POSITIONS == ("Brightfield", "Ph1", "Ph2", "Ph3", "DIC")
    ph = {o.phase_ring for o in OBJECTIVES.values() if o.phase_ring}
    assert ph == set(PHASE_RINGS)


def test_fast_tables_equal_the_direct_sum_with_annulus_and_ring():
    optics = _optics()
    f = np.linspace(0.0, optics.cutoff_per_um, RADIAL_SAMPLES)
    for defocus_um in (0.0, 1.0, -2.0):
        c = cross_coefficient(f, optics, defocus_um)
        h_phase, h_abs = radial_transfer(optics, defocus_um)
        assert np.allclose(h_phase, -2 * c.imag, atol=1e-5)
        assert np.allclose(h_abs, -2 * c.real, atol=1e-5)


def test_dense_object_is_dark_in_focus_positive_phase_contrast():
    """In brightfield a transparent object vanishes in focus; with a matched annulus and ring it is dark."""
    cells = _cells((1.5, 1.5, 1.0))
    phase = cells.contrast(_optics(), 2.0)
    brightfield = cells.contrast(_brightfield(), 2.0)
    center = SIZE_PX // 2
    assert phase[center, center] < -0.3
    assert abs(brightfield[center, center]) < 0.2 * abs(phase[center, center])


def test_bright_halo_surrounds_a_dense_object():
    cells = _cells((3.0, 3.0, 1.0))
    image = cells.contrast(_optics(), 2.0)
    assert _radial_mean(image, 0.0) < 0.0  # dark object
    assert max(_radial_mean(image, r) for r in (3.5, 4.0, 4.5, 5.0)) > 0.05  # bright halo just outside


def test_shade_off_large_flat_objects_lose_contrast_towards_their_middle():
    cells = _cells((12.0, 12.0, 0.4))
    image = cells.contrast(_optics(), 2.0)
    near_edge = min(_radial_mean(image, r) for r in (10.0, 10.5, 11.0))
    middle = _radial_mean(image, 0.0)
    assert near_edge < 0.0 and abs(middle) < 0.5 * abs(near_edge)


def test_wrong_annulus_for_the_objective_loses_the_phase_effect():
    """Ph1 annulus under a Ph2 objective: the direct light misses the ring."""
    cells = _cells((1.5, 1.5, 1.0))
    matched = np.abs(cells.contrast(_optics("Ph2", "Ph2"), 2.0)).max()
    mismatched = np.abs(cells.contrast(_optics("Ph1", "Ph2"), 2.0)).max()
    assert mismatched < 0.25 * matched


def test_annulus_outside_the_objective_na_lets_no_direct_light_through():
    """Ph3 annulus (NA 0.43-0.50) under a 10x / 0.30: darkfield, the background is black."""
    optics = _optics("Ph3", "Ph1", objective_na=0.30)
    assert direct_light_na2(optics) == 0.0
    assert bf.background_photons_per_pixel(100.0, optics, 10.0, 100.0, 6.5) == 0.0


def test_phase_annulus_and_ring_dim_the_background():
    """Lit annulus area x ring intensity transmission, relative to the open condenser."""
    ring = PHASE_RINGS["Ph2"]
    phase = bf.background_photons_per_pixel(100.0, _optics(), 40.0, 100.0, 6.5)
    open_disk = bf.background_photons_per_pixel(100.0, _brightfield(0.75), 40.0, 100.0, 6.5)
    annulus_area = ring.annulus_na[1] ** 2 - ring.annulus_na[0] ** 2
    expected = annulus_area / 0.75**2 * ring.ring_amplitude**2
    assert phase / open_disk == pytest.approx(expected, rel=0.02)


def test_phase_ring_costs_some_fluorescence_light():
    plain, ph = OBJECTIVES["40x / 0.75 Dry"], OBJECTIVES["40x / 0.75 Dry Ph2"]
    assert phase_ring_transmission(plain) == 1.0
    assert 0.9 < phase_ring_transmission(ph) < 0.99
    cube = LIGHT_PATHS["GFP (488 / 525-50)"]
    def photons(objective):
        return photons_per_molecule(EGFP, objective, cube, (488.0,), 10.0, 100.0, SCMOS_CAMERA.pixel_size_um, 512)
    assert photons(ph) / photons(plain) == pytest.approx(phase_ring_transmission(ph))


def test_microscope_builds_phase_optics_from_turret_and_objective():
    microscope = VirtualMicroscope(seed=0)
    settings = AcquisitionSettings("Fixed cells (DAPI, EGFP, mCherry)", "40x / 0.75 Dry Ph2", 1.5, 10.0, 100.0,
                                   illumination="Transmitted light", condenser="Ph2", lamp_percent=100.0)
    optics = microscope.transmitted_optics(settings)
    assert (optics.condenser_inner_na, optics.condenser_na) == PHASE_RINGS["Ph2"].annulus_na
    assert optics.ring_na == PHASE_RINGS["Ph2"].ring_na
    frame = microscope.acquire(settings)
    assert frame.shape == (512, 512) and frame.std() > 0


def test_a_closed_aperture_diaphragm_cuts_off_the_phase_annulus():
    """Phase contrast needs the diaphragm open: partly closed it clips the annulus, closed further it blocks it."""
    microscope = VirtualMicroscope(seed=0)
    def background(condenser_na):
        settings = AcquisitionSettings("Fixed cells (DAPI, EGFP, mCherry)", "40x / 0.75 Dry Ph2", 1.5, 10.0, 100.0,
                                       illumination="Transmitted light", condenser="Ph2", condenser_na=condenser_na)
        optics = microscope.transmitted_optics(settings)
        return bf.background_photons_per_pixel(100.0, optics, 40.0, 100.0, 6.5)
    open_, clipped, closed = background(0.9), background(0.235), background(0.15)
    assert open_ > 0 and clipped == pytest.approx(open_ * (0.235**2 - 0.21**2) / (0.26**2 - 0.21**2), rel=0.05)
    assert closed == 0.0
