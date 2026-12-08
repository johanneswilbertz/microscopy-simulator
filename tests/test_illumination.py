"""Widefield laser illumination: Gaussian beam overfilling the camera field."""

import numpy as np
import pytest

from microscope_sim.illumination import beam_radius_um, field_mean, irradiance_profile
from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope

FIELD_UM, SIZE_PX = 83.2, 512


def test_profile_keeps_the_mean_irradiance_of_the_field():
    """Laser power and irradiance elsewhere are means over the field: the profile must not change them."""
    profile = irradiance_profile(SIZE_PX, FIELD_UM / SIZE_PX, beam_radius_um(FIELD_UM))
    assert profile.mean() == pytest.approx(1.0, rel=1e-3)


def test_corners_are_dimmer_than_the_center():
    """A beam overfilling the camera: corners get roughly 60 % of the center irradiance."""
    profile = irradiance_profile(SIZE_PX, FIELD_UM / SIZE_PX, beam_radius_um(FIELD_UM))
    corner_to_center = profile[0, 0] / profile[SIZE_PX // 2, SIZE_PX // 2]
    assert 0.5 < corner_to_center < 0.7
    assert np.allclose(profile, profile.T) and np.allclose(profile, profile[::-1, ::-1])  # centered, round


def test_beam_scales_with_the_field_so_magnification_concentrates_light():
    assert beam_radius_um(2 * FIELD_UM) == pytest.approx(2 * beam_radius_um(FIELD_UM))
    assert field_mean(FIELD_UM, beam_radius_um(FIELD_UM)) == pytest.approx(field_mean(33.0, beam_radius_um(33.0)))


def test_flat_sample_shows_the_uneven_illumination():
    """The same fluorophores image brighter in the middle of the field than in the corners."""
    microscope = VirtualMicroscope(seed=0)
    settings = AcquisitionSettings("Cultured cells (DAPI, EGFP, mCherry)", "40x / 0.75 Dry", 1.5, 1.0, 100.0)
    profile = microscope.illumination(settings)
    assert profile.max() > 1.0 > profile.min()
