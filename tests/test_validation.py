"""The paper's physics checks (validation/checks.py, V1, V3, V4) as tests, so every pull
request confirms the numbers quoted in the paper. Figures: validation/make_figures.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
import checks  # noqa: E402

from microscope_sim.presets import AIR, OIL, WATER  # noqa: E402


@pytest.mark.parametrize("name", checks.PSF_OBJECTIVES)
def test_psf_matches_closed_form_theory(name):
    """V1: lateral profile = Airy pattern, axial profile = exact on-axis integral."""
    row = checks.psf_widths(name)
    assert row["lat_fwhm_sim_nm"] == pytest.approx(row["lat_fwhm_airy_nm"], rel=1e-4)
    assert row["ax_fwhm_sim_nm"] == pytest.approx(row["ax_fwhm_exact_nm"], rel=5e-4)
    assert row["lat_max_dev"] < 1e-4  # of the peak
    assert row["ax_max_dev"] < 5e-4


@pytest.mark.parametrize("name", ["63x / 1.40 Oil", "100x / 1.45 Oil"])
def test_paraxial_formula_overestimates_axial_width_of_oil_lenses(name):
    """The paper's point that the full model matters at high NA: paraxial is > 35 % too wide."""
    row = checks.psf_widths(name)
    assert row["ax_fwhm_paraxial_nm"] > 1.35 * row["ax_fwhm_exact_nm"]


def test_oil_lens_without_oil_loses_its_peak():
    """V3: perfect with oil; with water or air the peak falls below 1 % of oil and most light
    lies far from the centre."""
    oil, water, air = (checks.immersion_mismatch(medium) for medium in (OIL, WATER, AIR))
    assert oil["strehl"] == pytest.approx(1.0, abs=1e-3) and oil["rms_waves"] == pytest.approx(0.0, abs=1e-6)
    assert water["na_eff"] == pytest.approx(WATER.refractive_index) and air["na_eff"] == pytest.approx(1.0)
    for row in (water, air):
        assert row["rms_waves"] > 5.0
        assert row["peak_rel_oil"] < 0.01
        assert row["light_within_radius"] < 0.5  # half of the light is > 8 um from the centre
    assert air["peak_rel_oil"] < water["peak_rel_oil"]


def test_photon_transfer_curve_recovers_the_camera():
    """V4: gain and read noise measured from simulated flat fields match the camera's settings;
    the brightest frames clip at the 16-bit limit."""
    result = checks.photon_transfer()
    assert result["gain_fit"] == pytest.approx(result["gain_set"], rel=0.01)
    assert result["read_noise_dark_e"] == pytest.approx(result["read_noise_set_e"], rel=0.03)
    assert result["saturation_mean_adu"] == pytest.approx(result["max_adu_above_offset"], abs=1.0)
