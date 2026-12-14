"""Microscope choice (AUDIT H1): the teaching set and the Zeiss AxioObserver Z1 set of the lab comparison."""

from dataclasses import replace

import numpy as np
import pytest

from microscope_sim import presets
from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope
from microscope_sim.optics import lateral_resolution_nm, pixel_size_at_sample_nm
from microscope_sim.presets import (
    AIR, MICROSCOPES, OBJECTIVES, OIL, PHASE_RINGS, SCMOS_CAMERA, TEACHING_MICROSCOPE, WATER, MicroscopeModel,
)

AXIO = MICROSCOPES["Zeiss AxioObserver Z1"]
CELLS = "Fixed cells (DAPI, EGFP, mCherry)"
LIVE_CELLS = "Live cells (Hoechst, EGFP, mito-mCherry)"
# The lab's lenses (AUDIT H1): magnification, NA, immersion, working distance (mm), phase ring.
AXIO_LENSES = {
    (5.0, 0.16, AIR, 18.5, None), (10.0, 0.45, AIR, 1.4, None), (10.0, 0.45, AIR, 1.4, "Ph1"),
    (20.0, 0.80, AIR, 0.55, None), (20.0, 0.80, AIR, 0.55, "Ph2"), (63.0, 1.40, OIL, 0.19, None),
    (63.0, 1.20, WATER, 0.28, None), (100.0, 1.40, OIL, 0.17, None),
}


def _settings(objective_name, immersion_name, specimen=CELLS):
    """The teaching microscope's default laser path, or the AxioObserver's 470 nm LED through set 90 HE."""
    settings = AcquisitionSettings(specimen, objective_name, 1.5, 1.0, 100.0, immersion_name=immersion_name)
    if objective_name in AXIO.objective_names:
        return replace(settings, filter_cube_name=AXIO.filter_cube_names[0], leds_on_nm=(470.0,))
    return settings


def test_every_microscope_camera_has_the_simulated_pixel_size():
    """The engine sizes images, optics caches and stage steps with one camera pixel (6.5 um); a
    camera with other pixels (e.g. a 13 or 16 um EMCCD) would need that generalized first."""
    from microscope_sim.presets import CAMERA_PIXEL_SIZE_UM

    for model in MICROSCOPES.values():
        assert model.camera.pixel_size_um == CAMERA_PIXEL_SIZE_UM, model.name


def test_every_objective_sits_on_exactly_one_microscope():
    turrets = [name for model in MICROSCOPES.values() for name in model.objective_names]
    assert sorted(turrets) == sorted(OBJECTIVES)
    assert all(model.default_objective in model.objective_names for model in MICROSCOPES.values())
    assert MICROSCOPES[TEACHING_MICROSCOPE].default_objective == "40x / 0.75 Dry"  # the app's start view
    assert AXIO.default_objective == "10x / 0.45 Dry, WD 1.4 mm"  # light and quick (20x/0.8: ~285 MB per color)
    with pytest.raises(ValueError):
        MicroscopeModel("Broken", ("10x / 0.30 Dry",), "40x / 0.75 Dry")


def test_the_axioobserver_carries_the_lab_lenses():
    lenses = {(o.magnification, o.numerical_aperture, o.immersion, o.working_distance_mm, o.phase_ring)
              for o in (OBJECTIVES[name] for name in AXIO.objective_names)}
    assert lenses == AXIO_LENSES
    for name in AXIO.objective_names:  # a phase ring must sit inside the lens's aperture
        ring = OBJECTIVES[name].phase_ring
        assert ring is None or PHASE_RINGS[ring].ring_na[1] < OBJECTIVES[name].numerical_aperture


def test_the_5x_lens_is_undersampled_by_the_camera():
    """Nyquist: a pixel at the sample must be at most half the resolution. The 5x/0.16 lens
    resolves ~2 um but its pixels are 1.3 um (the 20x/0.8 too: 0.40 um vs 0.33 um pixels);
    with 6.5 um camera pixels only the 63x and 100x lenses are sampled finely enough."""
    def pixels_per_resolution(name):
        objective = OBJECTIVES[name]
        pixel_nm = pixel_size_at_sample_nm(SCMOS_CAMERA.pixel_size_um, objective.magnification)
        return lateral_resolution_nm(520.0, objective.numerical_aperture) / pixel_nm
    assert pixels_per_resolution("5x / 0.16 Dry, WD 18.5 mm") < 2.0
    assert pixels_per_resolution("20x / 0.80 Dry, WD 0.55 mm") < 2.0
    assert pixels_per_resolution("63x / 1.40 Oil, WD 0.19 mm") > 2.0


def test_the_water_lens_needs_water_and_moves_the_focus_one_to_one_in_watery_samples():
    microscope = VirtualMicroscope(seed=0)
    water_lens = "63x / 1.20 Water Corr, WD 0.28 mm"
    assert microscope.immersion_status(_settings(water_lens, "Water")) == "ok"
    assert microscope.immersion_status(_settings(water_lens, "Air")) != "ok"
    in_water = microscope.axial_scale(_settings(water_lens, "Water", LIVE_CELLS))
    with_oil = microscope.axial_scale(_settings("63x / 1.40 Oil, WD 0.19 mm", "Immersion oil", LIVE_CELLS))
    assert in_water == pytest.approx(1.0, abs=0.01) and with_oil == pytest.approx(0.88, abs=0.01)


@pytest.mark.parametrize("name", ["5x / 0.16 Dry, WD 18.5 mm", "20x / 0.80 Dry Ph2, WD 0.55 mm",
                                  "63x / 1.20 Water Corr, WD 0.28 mm"])
def test_axioobserver_lenses_record_an_image(name):
    microscope = VirtualMicroscope(seed=0)
    immersion = {AIR: "Air", WATER: "Water", OIL: "Immersion oil"}[OBJECTIVES[name].immersion]
    # 1 s: LED light ~ NA^2 makes the 5x / 0.16 dim, (0.16 / 1.4)^2 ~ 1/77 of the oil lens' irradiance
    frame = microscope.acquire(replace(_settings(name, immersion), exposure_ms=1000.0)).astype(float)
    assert np.isfinite(frame).all() and frame.max() > microscope.camera.offset_adu + 50


def test_axioobserver_63x_and_100x_fit_the_browser_budget():
    """One-dye LED channels fit the browser budget. The 470 nm LED also shows DAPI and mCherry
    clearly through set 90's other emission bands (multiband crosstalk): three full engines,
    no more than the teaching quad cube needs at 63x."""
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    quad = AcquisitionSettings(CELLS, "63x / 1.40 Oil", 1.5, 1.0, 100.0,
                               filter_cube_name="Quad band (405/488/561/640)", lasers_on_nm=(488.0,))
    for name in ("63x / 1.40 Oil, WD 0.19 mm", "100x / 1.40 Oil, WD 0.17 mm"):
        green = _settings(name, "Immersion oil")
        assert microscope.view_memory_mb([green]) <= microscope.view_memory_mb([quad])
        settings = replace(green, leds_on_nm=(567.0,))
        microscope.acquire(settings)
        assert microscope.view_memory_mb([settings]) < 400.0
        assert microscope.view_memory_mb([replace(settings, focus_um=4.0)]) < 400.0


@pytest.mark.parametrize("model_name", list(presets.MICROSCOPES))
def test_transmitted_light_starts_at_half_the_camera_range(model_name):
    """B14: the default lens with the default lamp and exposure fills ~half the range, not the full well."""
    model = presets.MICROSCOPES[model_name]
    microscope = VirtualMicroscope(seed=0)
    settings = AcquisitionSettings("Fixed cells (DAPI, EGFP, mCherry)", model.default_objective, 1.5, (), 100.0,
                                   illumination="Transmitted light", lamp_percent=model.lamp_default_percent)
    frame = microscope.acquire(settings)
    camera = microscope.camera_for(settings)
    fill = (np.median(frame) - camera.offset_adu) / (camera.max_adu - camera.offset_adu)
    assert 0.3 < fill < 0.7
