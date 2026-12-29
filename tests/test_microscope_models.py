"""Microscope choice (PROJECT.md H1, S1): the teaching microscope and the LED widefield microscope share
one nosepiece and one camera and differ only in their fluorescence light (lasers vs LEDs)."""

from dataclasses import fields, replace

import numpy as np
import pytest

from microscope_sim import presets
from microscope_sim.aberrations import best_focus_scale
from microscope_sim.focus import contact_focus_position_um
from microscope_sim.microscope import FIXED_CELLS, AcquisitionSettings, VirtualMicroscope, default_light
from microscope_sim.optics import lateral_resolution_nm, pixel_size_at_sample_nm
from microscope_sim.presets import (
    AIR, LED_MICROSCOPE, MICROSCOPES, OBJECTIVES, OIL, PHASE_RINGS, SCMOS_CAMERA, SPINNING_DISK_MICROSCOPE,
    TEACHING_MICROSCOPE, WATER, MicroscopeModel,
)

CELLS = "Fixed cells (DAPI, EGFP, mCherry)"
LIVE_CELLS = "Live cells (Hoechst, EGFP, mito-mCherry)"
# The shared nosepiece (S1): magnification, NA, immersion, phase ring.
NOSEPIECE = {
    (10.0, 0.30, AIR, None), (10.0, 0.30, AIR, "Ph1"), (40.0, 0.75, AIR, None), (40.0, 0.75, AIR, "Ph2"),
    (40.0, 1.20, WATER, None), (63.0, 1.40, OIL, None), (63.0, 1.40, OIL, "Ph3"), (100.0, 1.45, OIL, None),
}
WATER_40X, OIL_63X, OIL_100X = "40x / 1.20 Water", "63x / 1.40 Oil", "100x / 1.45 Oil"


def _settings(objective_name, immersion_name, specimen=CELLS, microscope_name=TEACHING_MICROSCOPE, focus_um=1.5):
    """The teaching microscope's default laser path, or the LED microscope's 470 nm LED through set 90 HE."""
    settings = AcquisitionSettings(specimen, objective_name, focus_um, 1.0, 100.0, immersion_name=immersion_name,
                                   microscope_name=microscope_name)
    if microscope_name == LED_MICROSCOPE:
        return replace(settings, filter_cube_name=presets.SET_90_HE.name, lasers_on_nm=(), leds_on_nm=(470.0,))
    return settings


def test_every_microscope_camera_has_the_simulated_pixel_size():
    """The engine sizes images, optics caches and stage steps with one camera pixel (6.5 um)."""
    for model in MICROSCOPES.values():
        assert model.camera.pixel_size_um == presets.CAMERA_PIXEL_SIZE_UM, model.name


def test_both_widefield_microscopes_share_lenses_and_camera_and_differ_only_in_the_light():
    teaching, led = MICROSCOPES[TEACHING_MICROSCOPE], MICROSCOPES[LED_MICROSCOPE]
    assert set(MICROSCOPES) == {TEACHING_MICROSCOPE, LED_MICROSCOPE, SPINNING_DISK_MICROSCOPE, presets.LSCM_MICROSCOPE}
    assert teaching.objective_names == led.objective_names == tuple(OBJECTIVES)
    differing = {f.name for f in fields(MicroscopeModel) if getattr(teaching, f.name) != getattr(led, f.name)}
    assert differing == {"name", "led_source", "filter_cube_names"}
    assert teaching.led_source is None and led.led_source is presets.COLIBRI_7
    assert teaching.default_objective == led.default_objective == "40x / 0.75 Dry"  # the app's start view
    assert teaching.camera is led.camera is SCMOS_CAMERA
    with pytest.raises(ValueError):
        MicroscopeModel("Broken", default_objective="20x / 0.80 Dry")  # not on the nosepiece


def test_the_spinning_disk_is_the_teaching_microscope_with_a_disk_unit():
    """C2a: the same lenses, camera, lasers and cubes as the teaching microscope; only the disk unit, its
    default laser power, its stronger top power steps (N1b) and the missing transmitted-light path differ."""
    teaching, disk = MICROSCOPES[TEACHING_MICROSCOPE], MICROSCOPES[SPINNING_DISK_MICROSCOPE]
    differing = {f.name for f in fields(MicroscopeModel) if getattr(teaching, f.name) != getattr(disk, f.name)}
    assert differing == {"name", "disk_unit", "laser_default_mw", "extra_laser_steps_mw"}
    assert (teaching.modality, disk.modality) == ("widefield", "spinning_disk")
    assert teaching.has_transmitted_light and not disk.has_transmitted_light
    assert disk.disk_unit is presets.CSU_W1 and disk.disk_unit.disk is presets.CSU_W1_DISK
    with pytest.raises(ValueError):  # the disk is lit by the lasers
        MicroscopeModel("Broken", led_source=presets.COLIBRI_7, disk_unit=presets.CSU_W1)


def test_the_point_scanner_has_the_teaching_lasers_and_its_own_detection_windows():
    """C1a: the same lenses and lasers as the teaching microscope; a scan head, detection windows instead
    of cubes, a lower default power (at the sample) and no transmitted-light path."""
    teaching, lscm = MICROSCOPES[TEACHING_MICROSCOPE], MICROSCOPES[presets.LSCM_MICROSCOPE]
    differing = {f.name for f in fields(MicroscopeModel) if getattr(teaching, f.name) != getattr(lscm, f.name)}
    assert differing == {"name", "scan_head", "filter_cube_names", "laser_default_mw"}
    assert lscm.modality == "point_scan" and not lscm.has_transmitted_light
    assert lscm.default_laser_power_mw == presets.LSCM_DEFAULT_LASER_POWER_MW
    with pytest.raises(ValueError):
        MicroscopeModel("Broken", disk_unit=presets.CSU_W1, scan_head=presets.LSM_SCAN_HEAD)


def test_the_shared_nosepiece():
    lenses = {(o.magnification, o.numerical_aperture, o.immersion, o.phase_ring) for o in OBJECTIVES.values()}
    assert lenses == NOSEPIECE and len(OBJECTIVES) == len(NOSEPIECE)
    for objective in OBJECTIVES.values():  # a phase ring must sit inside the lens's aperture
        assert objective.phase_ring is None or PHASE_RINGS[objective.phase_ring].ring_na[1] < objective.numerical_aperture


def test_the_10x_and_the_water_lens_are_undersampled_by_the_camera():
    """Nyquist: a pixel at the sample must be at most half the resolution. With 6.5 um camera pixels
    the 10x/0.30 (1.06 um vs 0.65 um pixels) and the 40x/1.20 W (0.26 um vs 0.16 um) are too coarse;
    the 63x and 100x lenses are sampled finely enough."""
    def pixels_per_resolution(name):
        objective = OBJECTIVES[name]
        pixel_nm = pixel_size_at_sample_nm(SCMOS_CAMERA.pixel_size_um, objective.magnification)
        return lateral_resolution_nm(520.0, objective.numerical_aperture) / pixel_nm
    assert pixels_per_resolution("10x / 0.30 Dry") < 2.0
    assert pixels_per_resolution(WATER_40X) < 2.0
    assert pixels_per_resolution(OIL_63X) > 2.0 and pixels_per_resolution(OIL_100X) > 2.0


@pytest.mark.parametrize("microscope_name", list(MICROSCOPES))
def test_water_and_oil_lenses_on_the_same_spot(microscope_name):
    """Technical check 4 (DESIGN.md §3): switch 40x W <-> 63x oil <-> 100x oil at one stage position.
    The drop stays on the coverslip when the lens changes (B13): each lens reports its own medium as
    right and the other liquid as a mismatch; in watery samples the water lens moves the focus one to
    one, the oil lenses ~0.74 um per um (best focus at high NA, B22); a dry gap is wrong for all three."""
    microscope = VirtualMicroscope(seed=0)
    for drop in ("Water", "Immersion oil", "Air"):
        for name in (WATER_40X, OIL_63X, OIL_100X, WATER_40X):
            settings = _settings(name, drop, LIVE_CELLS, microscope_name)
            right = {WATER: "Water", OIL: "Immersion oil"}[OBJECTIVES[name].immersion]
            assert (microscope.immersion_status(settings) == "ok") == (drop == right), (name, drop)
            if drop == right:
                n_sample = microscope.specimen(LIVE_CELLS).medium.refractive_index
                expected = 1.0 if right == "Water" else best_focus_scale(OBJECTIVES[name], OIL, n_sample)
                assert microscope.axial_scale(settings) == pytest.approx(expected, abs=0.01)
                assert microscope.effective_numerical_aperture(settings) == OBJECTIVES[name].numerical_aperture
            else:
                assert microscope.effective_numerical_aperture(settings) <= OBJECTIVES[name].numerical_aperture


@pytest.mark.parametrize("name", [WATER_40X, OIL_63X, OIL_100X])
def test_each_lens_stops_at_the_coverslip_and_the_focal_plane_follows_the_scale(name):
    """Working distance: the focus drive stops when the lens touches the coverslip, and the focal
    plane in the sample is the lens travel times n_sample / n_lens (focus.py)."""
    microscope = VirtualMicroscope(seed=0)
    objective = OBJECTIVES[name]
    right = {WATER: "Water", OIL: "Immersion oil"}[objective.immersion]
    contact_um = contact_focus_position_um(objective)
    far = _settings(name, right, LIVE_CELLS, focus_um=contact_um + 500.0)
    assert microscope.lens_touching(far) and microscope.focus_position_um(far) == pytest.approx(contact_um)
    inside = _settings(name, right, LIVE_CELLS, focus_um=10.0)
    assert not microscope.lens_touching(inside)
    travel_um = 10.0 + objective.parfocal_error_um
    assert microscope.focal_plane_um(inside) == pytest.approx(microscope.axial_scale(inside) * travel_um, rel=1e-6)
    assert contact_um == pytest.approx(objective.working_distance_mm * 1000.0 - objective.parfocal_error_um, rel=0.05)


def test_transmitted_light_is_the_same_on_both_microscopes():
    """Same lenses, condenser, lamp and camera: a brightfield frame does not depend on the
    fluorescence light source, and its optics are computed once for both microscopes."""
    microscope = VirtualMicroscope(seed=0)
    teaching = AcquisitionSettings(CELLS, "40x / 0.75 Dry", 1.5, (), 100.0, illumination="Transmitted light")
    led = replace(teaching, microscope_name=LED_MICROSCOPE)
    np.testing.assert_array_equal(microscope.mean_photon_image(teaching), microscope.mean_photon_image(led))
    assert microscope.transmitted_optics(teaching) == microscope.transmitted_optics(led)


@pytest.mark.parametrize("name", [WATER_40X, OIL_63X, OIL_100X])
def test_led_frames_record_an_image_with_every_immersion_lens(name):
    microscope = VirtualMicroscope(seed=0)
    right = {WATER: "Water", OIL: "Immersion oil"}[OBJECTIVES[name].immersion]
    frame = microscope.acquire(_settings(name, right, microscope_name=LED_MICROSCOPE)).astype(float)
    assert np.isfinite(frame).all() and frame.max() > microscope.camera.offset_adu + 50


def test_led_63x_and_100x_fit_the_browser_budget():
    """One-dye LED channels fit the browser budget. The 470 nm LED also shows DAPI and mCherry
    clearly through set 90's other emission bands (multiband crosstalk): three full engines,
    no more than the teaching quad cube needs at 63x."""
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    quad = AcquisitionSettings(CELLS, OIL_63X, 1.5, 1.0, 100.0,
                               filter_cube_name="Quad band (405/488/561/640)", lasers_on_nm=(488.0,))
    for name in (OIL_63X, OIL_100X):
        green = _settings(name, "Immersion oil", microscope_name=LED_MICROSCOPE)
        assert microscope.view_memory_mb([green]) <= microscope.view_memory_mb([quad])
        settings = replace(green, leds_on_nm=(567.0,))
        microscope.acquire(settings)
        assert microscope.view_memory_mb([settings]) < 400.0
        assert microscope.view_memory_mb([replace(settings, focus_um=4.0)]) < 400.0


@pytest.mark.parametrize("model_name", [name for name, model in MICROSCOPES.items() if model.has_transmitted_light])
def test_transmitted_light_starts_at_half_the_camera_range(model_name):
    """B14: the default lens with the default lamp and exposure fills ~half the range, not the full well."""
    model = MICROSCOPES[model_name]
    microscope = VirtualMicroscope(seed=0)
    settings = AcquisitionSettings(CELLS, model.default_objective, 1.5, (), 100.0, illumination="Transmitted light",
                                   lamp_percent=model.lamp_default_percent, microscope_name=model_name)
    frame = microscope.acquire(settings)
    camera = microscope.camera_for(settings)
    fill = (np.median(frame) - camera.offset_adu) / (camera.max_adu - camera.offset_adu)
    assert 0.3 < fill < 0.7


@pytest.mark.parametrize("specimen", [FIXED_CELLS, "Live cells (Hoechst, EGFP, mito-mCherry)"])
def test_both_microscopes_start_with_a_similar_fluorescence_image(specimen):
    """The start view (40x, the specimen's start light, 100 ms; P10) is visible and unsaturated on both
    microscopes, and the LED start excites EGFP about as strongly as the laser start (measured: fixed
    cells 0.46x at 100 % LED, live cells 1.15x at 10 %), so switching microscope keeps the image usable."""
    microscope = VirtualMicroscope(seed=0)
    laser_mw, _ = default_light(specimen, presets.MICROSCOPES[presets.TEACHING_MICROSCOPE])
    _, led_percent = default_light(specimen, presets.MICROSCOPES[LED_MICROSCOPE])
    laser = replace(_settings("40x / 0.75 Dry", None), specimen_name=specimen, laser_power_mw=laser_mw)
    led = replace(_settings("40x / 0.75 Dry", None, microscope_name=LED_MICROSCOPE), specimen_name=specimen,
                  led_intensity_percent=led_percent)
    read_noise_adu = SCMOS_CAMERA.read_noise_e / SCMOS_CAMERA.gain_e_per_adu
    for settings in (laser, led):
        frame = microscope.acquire(settings)
        assert frame.max() < SCMOS_CAMERA.max_adu
        assert np.percentile(frame, 99) > SCMOS_CAMERA.offset_adu + 3 * read_noise_adu
    ratio = microscope.dye_photons(led)["EGFP"] / microscope.dye_photons(laser)["EGFP"]
    assert 0.3 < ratio < 3.0
