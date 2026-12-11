"""Brightfield transmitted light (T2): lamp and condenser, cells (weak-object slabs), beads (exact spheres)."""

import math

import numpy as np
import pytest

from microscope_sim import brightfield as bf
from microscope_sim.microscope import SPECIMEN_FACTORIES, AcquisitionSettings, VirtualMicroscope
from microscope_sim.presets import CONDENSER_MAX_NA, MOUNTANT, WATER
from microscope_sim.specimens import Ellipsoid, Specimen
from microscope_sim.weak_object import (
    RADIAL_SAMPLES, TransmittedOptics, condenser_source, cross_coefficient, defocused_pupil, radial_transfer,
)

PIXEL_UM = 0.1625  # 40x with a 6.5 um camera pixel
WATER_SPHERES = "Microspheres 3 µm (in water)"
MOUNTANT_SPHERES = "Microspheres 3 µm (in mountant)"


def _blob_matter(z_um: float = 5.0) -> Specimen:
    """One small round nucleus-like object (n = 1.355) in water, at the field center: a weak phase object."""
    blob = Ellipsoid((0.0, 0.0, z_um), (0.6, 0.6, 0.6), 1.0, label="nucleus")
    return Specimen("test matter", ellipsoids=(blob,), medium=WATER)


def _optics(condenser_na: float = 0.4, objective_na: float = 0.75) -> TransmittedOptics:
    return TransmittedOptics(objective_na, condenser_na, 550.0, WATER.refractive_index)


# --- Lamp and condenser -------------------------------------------------------

def test_background_scales_with_condenser_aperture_squared_until_the_objective_na():
    def photons(na_c):
        return bf.background_photons_per_pixel(30.0, _optics(na_c), 40.0, 100.0, 6.5)
    assert photons(0.4) / photons(0.2) == pytest.approx(4.0)
    assert photons(0.9) == pytest.approx(photons(0.75))  # light beyond the objective NA is not collected


def test_background_scales_with_lamp_exposure_and_inverse_magnification_squared():
    optics = _optics(0.4)
    base = bf.background_photons_per_pixel(30.0, optics, 40.0, 100.0, 6.5)
    assert bf.background_photons_per_pixel(60.0, optics, 40.0, 100.0, 6.5) == pytest.approx(2 * base)
    assert bf.background_photons_per_pixel(30.0, optics, 40.0, 50.0, 6.5) == pytest.approx(base / 2)
    assert bf.background_photons_per_pixel(30.0, optics, 10.0, 100.0, 6.5) == pytest.approx(16 * base)


def test_fast_radial_transfer_equals_the_direct_condenser_sum():
    for optics in (_optics(0.4), _optics(0.9, 0.3), _optics(0.0)):
        f = np.linspace(0.0, optics.cutoff_per_um, RADIAL_SAMPLES)
        for defocus_um in (0.0, 1.3, -4.0):
            c = cross_coefficient(f, optics, defocus_um)
            h_phase, h_abs = radial_transfer(optics, defocus_um)
            assert np.allclose(h_phase, -2 * c.imag, atol=1e-5)
            assert np.allclose(h_abs, -2 * c.real, atol=1e-5)


def test_closing_the_condenser_lowers_the_resolution_limit():
    """Finest transferred detail: (NA_o + NA_c) / lambda (seen in the in-focus absorption transfer)."""
    f_um = (0.75 + 0.5) / 0.55  # between the cut-offs of NA_c 0.2 and NA_c 0.9
    for na_c, transferred in ((0.9, True), (0.2, False)):
        optics = _optics(na_c)
        _, h_abs = radial_transfer(optics, 0.0)
        value = np.interp(f_um, np.linspace(0.0, optics.cutoff_per_um, RADIAL_SAMPLES), h_abs, right=0.0)
        assert (abs(value) > 1e-3) == transferred


# --- Cells: weak-object slabs ---------------------------------------------------

def test_transparent_object_is_invisible_in_focus_and_appears_with_defocus():
    cells = bf.CellLayers(_blob_matter(), PIXEL_UM, 128, padding_px=16)
    in_focus = cells.contrast(_optics(), 5.0)
    defocused = cells.contrast(_optics(), 3.5)
    assert np.abs(in_focus).max() < 0.2 * np.abs(defocused).max()


def test_light_travels_down_so_a_dense_object_is_bright_with_the_focus_below_it():
    """Inverted microscope: past the object (below it), its lens effect concentrates the light."""
    cells = bf.CellLayers(_blob_matter(z_um=5.0), PIXEL_UM, 128, padding_px=16)
    center = 64
    assert cells.contrast(_optics(), 3.5)[center, center] > 0.05
    assert cells.contrast(_optics(), 6.5)[center, center] < -0.05


def test_closing_the_condenser_raises_contrast_and_depth_of_field():
    cells = bf.CellLayers(_blob_matter(), PIXEL_UM, 128, padding_px=16)
    def contrast(na_c, focus_um):
        return np.abs(cells.contrast(_optics(na_c), focus_um)).max()
    assert contrast(0.1, 4.0) > 1.5 * contrast(0.7, 4.0)  # more contrast near focus
    assert contrast(0.1, 1.0) > 2.0 * contrast(0.7, 1.0)  # still visible far from focus: deeper field


def test_empty_matter_gives_no_contrast():
    cells = bf.CellLayers(None, PIXEL_UM, 64)
    assert not cells.contrast(_optics(), 0.0).any()


# --- Beads: exact spheres -----------------------------------------------------------

def _full_abbe_profile(radius_um, optics, defocus_um, pixel_um):
    """Reference: Abbe sum over every condenser point (no ring symmetry), then the same averaging."""
    size = bf._patch_size(radius_um, defocus_um, optics)
    delta_n = 1.59 - optics.medium_index
    spectrum = bf._exit_spectrum(radius_um, delta_n, optics.wavelength_nm, optics.medium_index, size)
    f = np.fft.fftfreq(size, d=bf.SPHERE_GRID_UM)
    image, background = np.zeros((size, size)), 0.0
    for sx, sy, w in zip(*condenser_source(optics, n_radial=12, n_angular=24)):
        pupil = defocused_pupil(f[None, :] + sx, f[:, None] + sy, optics, defocus_um)
        image += w * np.abs(np.fft.ifft2(spectrum * pupil)) ** 2
        background += w * abs(complex(defocused_pupil(sx, sy, optics, defocus_um))) ** 2
    box = np.sinc(f * pixel_um)
    contrast = np.fft.ifft2(np.fft.fft2(image / background - 1.0) * box[None, :] * box[:, None]).real
    return bf._rotational_average(contrast)


@pytest.mark.parametrize("defocus_um", [0.0, 2.0])
def test_ring_symmetric_sphere_profile_matches_a_full_abbe_sum(defocus_um):
    optics = _optics(0.4, 0.5)
    r_um, ring = bf.sphere_profile(1.0, "polystyrene", optics, defocus_um, PIXEL_UM)
    _, full = _full_abbe_profile(1.0, optics, defocus_um, PIXEL_UM)
    near = r_um < 4.0
    assert np.abs(ring[near] - full[near]).max() < 0.05 * np.abs(full[near]).max()


def test_sphere_matching_the_medium_index_is_invisible():
    """Silica (n 1.46) in a glycerol mountant (n 1.46): no index step, no contrast."""
    optics = TransmittedOptics(0.75, 0.4, 550.0, MOUNTANT.refractive_index)
    _, contrast = bf.sphere_profile(1.5, "silica", optics, 1.0, PIXEL_UM)
    assert np.abs(contrast).max() < 1e-4


def test_strong_sphere_focuses_light_below_it():
    """A polystyrene bead in water is a microlens: a bright spot past it, along the light."""
    _, contrast = bf.sphere_profile(1.5, "polystyrene", _optics(), 1.5, PIXEL_UM)
    assert contrast[0] > 2.0


# --- The microscope in brightfield ------------------------------------------------

def _settings(name, illumination="Transmitted light", **changes):
    base = dict(specimen_name=name, objective_name="40x / 0.75 Dry", focus_um=1.0, laser_power_mw=10.0,
                exposure_ms=100.0, illumination=illumination)
    return AcquisitionSettings(**(base | changes))


def test_microsphere_slides_are_registered():
    assert WATER_SPHERES in SPECIMEN_FACTORIES and MOUNTANT_SPHERES in SPECIMEN_FACTORIES


def test_brightfield_background_matches_the_lamp_model_and_fluorescence_is_off():
    microscope = VirtualMicroscope(seed=0)
    settings = _settings("Fixed cells (DAPI, EGFP, mCherry)", stage_xy_um=(400.0, 400.0))
    assert microscope.visible_dyes(settings) == []
    expected = bf.background_photons_per_pixel(settings.lamp_percent, microscope.transmitted_optics(settings), 40.0,
                                                settings.exposure_ms, microscope.camera.pixel_size_um)
    image = microscope.mean_photon_image(settings)
    assert np.median(image) == pytest.approx(expected, rel=0.01)


def test_beads_in_mountant_lose_contrast_as_the_index_mismatch_shrinks():
    microscope = VirtualMicroscope(seed=0)
    def spread(name):  # focused 2 um deep in both samples (the knob travel differs: focal shift)
        image = microscope.mean_photon_image(_settings(name, focus_um=2.0 / microscope.axial_scale(_settings(name))))
        return np.std(image / np.median(image))
    assert spread(WATER_SPHERES) > 1.5 * spread(MOUNTANT_SPHERES) > 0.0


def test_lamp_light_does_not_bleach_or_harm():
    microscope = VirtualMicroscope(seed=0)
    settings = _settings("Live cells (Hoechst, EGFP, mito-mCherry)", lamp_percent=100.0)
    assert all(rate == 0.0 for rate in microscope.bleach_rates_per_s(settings).values())
    assert microscope.phototoxic_dose_rate(settings) == 0.0


def test_brightfield_frame_is_a_camera_image():
    microscope = VirtualMicroscope(seed=0)
    frame = microscope.acquire(_settings(WATER_SPHERES, lamp_percent=10.0))
    assert frame.dtype == np.uint16 and frame.shape == (512, 512) and frame.std() > 0


def test_full_condenser_constant_is_the_reference_aperture():
    full = TransmittedOptics(1.4, CONDENSER_MAX_NA, 550.0, 1.334)
    assert bf.background_photons_per_pixel(100.0, full, 1.0, 1.0, 1.0) == pytest.approx(
        bf.LAMP_PHOTONS_PER_UM2_PER_MS * bf.OPTICS_TRANSMISSION)
    assert math.isfinite(bf.LAMP_PHOTONS_PER_UM2_PER_MS)


def test_slab_thickness_follows_the_depth_of_field():
    assert bf.layer_step_um(1.33, 1.334, 550.0) == pytest.approx(0.125)
    assert bf.layer_step_um(0.75, 1.334, 550.0) == pytest.approx(0.25)
    assert bf.layer_step_um(0.30, 1.334, 550.0) == pytest.approx(bf.MAX_LAYER_STEP_UM)


def test_thick_slabs_with_moment_correction_match_thin_slabs():
    """A smooth dome (no contour rings): 0.25 um slabs agree with 0.0625 um slabs."""
    dome = Ellipsoid((0.0, 0.0, 2.0), (6.0, 6.0, 2.0), 1.0, label="cytoplasm")
    matter = Specimen("dome", ellipsoids=(dome,), medium=WATER)
    optics = TransmittedOptics(1.3, 0.4, 550.0, 1.334)
    thin = bf.CellLayers(matter, 0.1, 192, padding_px=32, step_um=0.0625).contrast(optics, 1.0)
    thick = bf.CellLayers(matter, 0.1, 192, padding_px=32, step_um=0.25).contrast(optics, 1.0)
    assert np.std(thick - thin) < 0.05 * np.std(thin)


def test_wrong_immersion_aberrates_transmitted_light():
    """Oil or water under a dry lens adds spherical aberration to transmitted light too: phase-contrast
    beads lose their sharp contrast. The right medium (or none on a dry lens) adds nothing."""
    from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope

    scope = VirtualMicroscope()

    def settings(immersion):
        return AcquisitionSettings(
            specimen_name="Microspheres 3 µm (in water)", objective_name="40x / 0.75 Dry Ph2", focus_um=0.8,
            laser_power_mw=1.0, exposure_ms=20.0, illumination="Transmitted light", condenser="Ph2",
            condenser_na=0.3, immersion_name=immersion)

    assert scope.transmitted_optics(settings(None)).aberration_rad == ()
    assert scope.transmitted_optics(settings("Air")).aberration_rad == ()
    oily = scope.transmitted_optics(settings("Immersion oil")).aberration_rad
    assert len(oily) > 0 and np.ptp(oily) > 2 * np.pi  # several waves across the pupil

    def contrast(immersion):
        image = scope.brightfield_image(settings(immersion))
        return float(image.std() / image.mean())

    assert contrast("Immersion oil") < 0.5 * contrast(None)
