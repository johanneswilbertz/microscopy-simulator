"""Tests that hardware presets are physically valid."""

import dataclasses

import pytest

from microscope_sim.presets import AIR, MICROSCOPES, OBJECTIVES, OIL, WATER, ImmersionMedium, Objective


@pytest.mark.parametrize("objective", OBJECTIVES.values(), ids=lambda o: o.name)
def test_preset_na_is_below_immersion_index(objective):
    assert objective.numerical_aperture < objective.immersion.refractive_index


def test_high_na_presets_use_an_immersion_liquid():
    """NA = n sin(theta) > 1 needs a liquid with n > NA between lens and coverslip (oil or water)."""
    for objective in OBJECTIVES.values():
        if objective.numerical_aperture > 1.0:
            assert objective.immersion in (OIL, WATER)
            assert objective.numerical_aperture < objective.immersion.refractive_index


def test_working_distance_shrinks_with_magnification():
    """On each microscope: every higher-magnification lens works closer to the coverslip."""
    for model in MICROSCOPES.values():
        objectives = [OBJECTIVES[name] for name in model.objective_names]
        for low in objectives:
            for high in objectives:
                if high.magnification > low.magnification:
                    assert high.working_distance_mm < low.working_distance_mm, (model.name, high.name)


def test_dry_objective_cannot_exceed_na_1():
    with pytest.raises(ValueError, match="NA"):
        Objective("bad", 63.0, 1.4, AIR, working_distance_mm=0.2)


def test_invalid_refractive_index_rejected():
    with pytest.raises(ValueError):
        ImmersionMedium("vacuum-ish", 0.9)


def test_presets_are_immutable():
    objective = next(iter(OBJECTIVES.values()))
    with pytest.raises(dataclasses.FrozenInstanceError):
        objective.numerical_aperture = 2.0


def test_camera_preset_is_physical():
    from microscope_sim.presets import SCMOS_CAMERA as cam
    assert cam.max_adu == 65535
    # The full well maps above the 16-bit range, so saturated pixels read exactly 65,535.
    assert cam.full_well_e / cam.gain_e_per_adu + cam.offset_adu > cam.max_adu
    assert 0 < cam.quantum_efficiency <= 1 and cam.read_noise_e > 0


def test_camera_rejects_invalid_values():
    from dataclasses import replace

    from microscope_sim.presets import SCMOS_CAMERA
    with pytest.raises(ValueError):
        replace(SCMOS_CAMERA, quantum_efficiency=1.5)
    with pytest.raises(ValueError):
        replace(SCMOS_CAMERA, gain_e_per_adu=0.0)


def test_default_laser_power_is_one_of_the_slider_steps():
    from microscope_sim.presets import DEFAULT_LASER_POWER_MW, LASER_POWER_STEPS_MW, MICROSCOPES
    assert DEFAULT_LASER_POWER_MW in LASER_POWER_STEPS_MW
    for model in MICROSCOPES.values():
        steps = model.laser_power_steps_mw
        assert model.default_laser_power_mw in steps and list(steps) == sorted(set(steps))


def test_the_spinning_disk_reaches_single_molecule_light():
    """N1b: its large lit field needs tens of mW for single mRNAs (~40 W/cm^2); the others keep 10 mW."""
    from microscope_sim.presets import MICROSCOPES, SPINNING_DISK_MICROSCOPE, TEACHING_MICROSCOPE
    assert max(MICROSCOPES[SPINNING_DISK_MICROSCOPE].laser_power_steps_mw) == 50.0
    assert max(MICROSCOPES[TEACHING_MICROSCOPE].laser_power_steps_mw) == 10.0


def test_hoechst_is_a_blue_dna_stain_excited_at_405():
    """Hoechst 33342 sits with DAPI in the blue channel (UV-absorbing, blue-emitting)."""
    from microscope_sim.presets import FLUOROPHORES
    hoechst, dapi = FLUOROPHORES["Hoechst"], FLUOROPHORES["DAPI"]
    assert abs(hoechst.emission_wavelength_nm - dapi.emission_wavelength_nm) < 10
    assert hoechst.excitation_wavelength_nm < 405 < hoechst.emission_wavelength_nm
