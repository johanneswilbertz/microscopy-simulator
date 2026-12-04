"""Tests that hardware presets are physically valid."""

import dataclasses

import pytest

from microscope_sim.presets import AIR, OBJECTIVES, OIL, ImmersionMedium, Objective


@pytest.mark.parametrize("objective", OBJECTIVES.values(), ids=lambda o: o.name)
def test_preset_na_is_below_immersion_index(objective):
    assert objective.numerical_aperture < objective.immersion.refractive_index


def test_high_na_presets_use_oil():
    for objective in OBJECTIVES.values():
        if objective.numerical_aperture > 1.0:
            assert objective.immersion == OIL


def test_working_distance_shrinks_with_magnification():
    objectives = sorted(OBJECTIVES.values(), key=lambda o: o.magnification)
    distances_mm = [o.working_distance_mm for o in objectives]
    assert distances_mm == sorted(distances_mm, reverse=True)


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
