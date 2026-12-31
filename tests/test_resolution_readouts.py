"""U8: the Details readouts of resolution (Rayleigh), in-focus depth and pixel against Nyquist."""

from dataclasses import replace

import pytest

from microscope_sim.microscope import (
    FIXED_CELLS, AcquisitionSettings, ScanSettings, VirtualMicroscope, sampling_verdict,
)
from microscope_sim.optics import lateral_nyquist_pixel_nm, lateral_resolution_nm
from microscope_sim.presets import (
    LSCM_MICROSCOPE, SCAN_WINDOW_PATHS, SPINNING_DISK_MICROSCOPE, TRANSMITTED_WAVELENGTH_NM,
)


@pytest.fixture(scope="module")
def microscope():
    return VirtualMicroscope(seed=0)


def _egfp(microscope, objective, **changes):
    settings = AcquisitionSettings(FIXED_CELLS, objective, 3.0, 50.0, 0.5, **changes)
    return microscope.resolution_facts(settings)["EGFP"]


def test_rayleigh_and_nyquist_follow_lambda_over_na(microscope):
    """d = 0.61 lambda / NA and p = lambda / (4 NA) at the dye's imaging wavelength and the PSF's NA."""
    low, high = _egfp(microscope, "10x / 0.30 Dry"), _egfp(microscope, "63x / 1.40 Oil")
    for f in (low, high):
        assert f.resolution_nm == pytest.approx(lateral_resolution_nm(f.wavelength_nm, f.numerical_aperture))
        assert f.nyquist_pixel_nm == pytest.approx(lateral_nyquist_pixel_nm(f.wavelength_nm, f.numerical_aperture))
    assert low.resolution_nm / high.resolution_nm == pytest.approx(high.numerical_aperture / low.numerical_aperture)
    assert high.numerical_aperture == pytest.approx(1.31, abs=0.02)  # an oil lens into the cells' watery medium
    assert low.in_focus_depth_um > 10 * high.in_focus_depth_um  # ~8 um against ~0.6 um


def test_a_missing_immersion_oil_costs_resolution(microscope):
    """The oil lens in air passes NA 1.0: the resolution gets ~1.3x worse."""
    oiled, dry = _egfp(microscope, "63x / 1.40 Oil"), _egfp(microscope, "63x / 1.40 Oil", immersion_name="Air")
    assert dry.numerical_aperture == pytest.approx(1.0)
    assert dry.resolution_nm / oiled.resolution_nm == pytest.approx(oiled.numerical_aperture, rel=1e-3)


def test_pixel_verdicts_and_binning(microscope):
    """10x pixels are too coarse, 40x/0.75 fine; 2 x 2 binning doubles the pixel and loses detail."""
    assert _egfp(microscope, "10x / 0.30 Dry").verdict == "under"
    fine, binned = _egfp(microscope, "40x / 0.75 Dry"), _egfp(microscope, "40x / 0.75 Dry", binning=2)
    assert fine.verdict == "good" and binned.verdict == "under"
    assert binned.pixel_nm == pytest.approx(2 * fine.pixel_nm)
    assert binned.in_focus_depth_um > fine.in_focus_depth_um  # the geometric term grows with the pixel
    assert [sampling_verdict(p, 100.0) for p in (101.0, 100.0, 50.0, 49.0)] == ["under", "good", "good", "over"]


def test_transmitted_light_uses_the_lamp_light(microscope):
    settings = AcquisitionSettings(FIXED_CELLS, "40x / 0.75 Dry", 3.0, 50.0, 20.0, illumination="Transmitted light")
    facts = microscope.resolution_facts(settings)
    assert list(facts) == ["Lamp light"] and facts["Lamp light"].wavelength_nm == TRANSMITTED_WAVELENGTH_NM


def test_confocals_have_no_widefield_depth_and_zoom_shrinks_the_scan_pixel(microscope):
    scan = AcquisitionSettings(FIXED_CELLS, "40x / 0.75 Dry", 3.0, (0.02,), 100.0, lasers_on_nm=(488.0,),
                               filter_cube_name=SCAN_WINDOW_PATHS["GFP"].name, microscope_name=LSCM_MICROSCOPE,
                               scan=ScanSettings())
    plain = microscope.resolution_facts(scan)
    zoomed = microscope.resolution_facts(replace(scan, scan=ScanSettings(zoom=2.0)))
    assert plain and all(f.in_focus_depth_um is None for f in plain.values())
    label = next(iter(plain))
    assert zoomed[label].pixel_nm == pytest.approx(plain[label].pixel_nm / 2)
    disk = AcquisitionSettings(FIXED_CELLS, "40x / 0.75 Dry", 3.0, 50.0, 100.0, microscope_name=SPINNING_DISK_MICROSCOPE)
    assert all(f.in_focus_depth_um is None for f in microscope.resolution_facts(disk).values())
