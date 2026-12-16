"""B22a: spherical aberration growing with depth when the sample's index differs from the medium
under the lens (aberrations.py items 4 and 5), and the sample index in the PSF."""

import numpy as np
import pytest

from microscope_sim.aberrations import (
    MAX_SAMPLE_SINE, best_focus_scale, depth_pupil_phase, usable_numerical_aperture,
)
from microscope_sim.imaging import ImagingSetup, OtfBuilder, ProfileBuilder, psf_mirror_symmetric
from microscope_sim.presets import AIR, OBJECTIVES, OIL, WATER
from microscope_sim.psf import radial_psf

OIL_63X = OBJECTIVES["63x / 1.40 Oil"]
WATER_40X = OBJECTIVES["40x / 1.20 Water"]
N_WATER = WATER.refractive_index


def _rms_waves(phase_rad) -> float:
    rho = (np.arange(4096) + 0.5) / 4096
    return float(np.sqrt(np.average(phase_rad(rho) ** 2, weights=rho)) / (2 * np.pi))


def _peak(travel_um: float, objective=OIL_63X, lens_medium=OIL, n_sample=N_WATER) -> float:
    """Brightest on-axis value near best focus, relative to the unaberrated peak (Strehl-like)."""
    na = usable_numerical_aperture(objective, lens_medium, n_sample)
    phase, cycles = depth_pupil_phase(objective, lens_medium, n_sample, travel_um, 520.0)
    z_um = np.linspace(-1.5, 1.5, 61)
    return float(radial_psf([0.0], z_um, 520.0, na, n_sample, pupil_phase_rad=phase, aberration_cycles=cycles).max())


def test_no_depth_aberration_when_the_gap_medium_matches_the_sample():
    """A water lens in water, or an oil lens over a sample of oil's index: moving the focus is a pure defocus."""
    assert depth_pupil_phase(WATER_40X, WATER, N_WATER, 50.0, 520.0) == (None, 0.0)
    assert depth_pupil_phase(OIL_63X, OIL, OIL.refractive_index, 50.0, 520.0) == (None, 0.0)
    assert best_focus_scale(WATER_40X, WATER, N_WATER) == 1.0
    assert _peak(50.0, WATER_40X, WATER) == pytest.approx(1.0, abs=1e-3)


def test_best_focus_scale_is_paraxial_at_low_na_and_smaller_for_an_oil_lens_at_high_na():
    """z / t -> n_s / n_l for a 10x lens; an oil lens into water focuses less deep than the paraxial 0.88
    (steep rays refract more), a dry lens deeper than 1.33."""
    assert best_focus_scale(OBJECTIVES["10x / 0.30 Dry"], AIR, N_WATER) == pytest.approx(N_WATER, rel=0.02)
    oil_scale = best_focus_scale(OIL_63X, OIL, N_WATER)
    assert 0.65 < oil_scale < 0.80 < N_WATER / OIL.refractive_index
    assert best_focus_scale(OBJECTIVES["40x / 0.75 Dry"], AIR, N_WATER) > N_WATER


def test_depth_aberration_grows_in_proportion_to_the_objective_travel():
    rms = [_rms_waves(depth_pupil_phase(OIL_63X, OIL, N_WATER, t, 520.0)[0]) for t in (2.0, 4.0, 8.0)]
    assert rms[1] == pytest.approx(2 * rms[0], rel=1e-6)
    assert rms[2] == pytest.approx(4 * rms[0], rel=1e-6)
    assert 0.03 < rms[0] / 2.0 < 0.06  # waves per um of travel at 520 nm


def test_an_oil_lens_dims_with_depth_in_water():
    """Peak brightness at best focus for 63x / 1.40 oil into water: about half at 5 um of travel,
    a third at 10 um (Hell et al. 1993 report the same order), falling steadily."""
    peaks = [_peak(t) for t in (0.0, 2.0, 5.0, 10.0, 20.0)]
    assert peaks[0] == pytest.approx(1.0, abs=1e-3)
    assert all(a > b for a, b in zip(peaks, peaks[1:]))
    assert 0.4 < peaks[2] < 0.7
    assert 0.25 < peaks[3] < 0.5


def test_the_aberration_only_redistributes_light():
    """A pure pupil phase conserves the plane's light (Parseval): same integral at 0 and 10 um."""
    na = usable_numerical_aperture(OIL_63X, OIL, N_WATER)
    r_nm = np.arange(0, 40_000, 10.0)
    phase, cycles = depth_pupil_phase(OIL_63X, OIL, N_WATER, 10.0, 520.0)
    flat = radial_psf(r_nm, [0.0], 520.0, na, N_WATER)[0]
    aberrated = radial_psf(r_nm, [0.0], 520.0, na, N_WATER, pupil_phase_rad=phase, aberration_cycles=cycles)[0]
    assert (aberrated * r_nm).sum() == pytest.approx((flat * r_nm).sum(), rel=0.02)


def test_usable_na_is_limited_by_the_sample_index():
    """Without a sample index every lens keeps its NA; an oil lens imaging water uses <= 0.98 x 1.333."""
    for objective in OBJECTIVES.values():
        assert usable_numerical_aperture(objective, objective.immersion) == objective.numerical_aperture
    assert usable_numerical_aperture(OIL_63X, OIL, N_WATER) == pytest.approx(MAX_SAMPLE_SINE * N_WATER)
    assert usable_numerical_aperture(WATER_40X, WATER, N_WATER) == WATER_40X.numerical_aperture


def _small(objective, wavelength_nm=520.0, **kw) -> ImagingSetup:
    return ImagingSetup(objective, wavelength_nm, image_size_px=64, padding_px=16, **kw)


def test_a_depth_step_breaks_the_up_down_symmetry_of_the_psf():
    """Spherical aberration makes the PSF differ above and below focus, so the OTF table keeps signed
    defocus values; without depth (or with a water lens) it stays symmetric."""
    deep = _small(OIL_63X, sample_index=N_WATER, depth_travel_waves=20.0)
    assert not psf_mirror_symmetric(deep)
    assert psf_mirror_symmetric(_small(OIL_63X, sample_index=N_WATER))
    assert psf_mirror_symmetric(_small(WATER_40X, sample_index=N_WATER, depth_travel_waves=20.0))
    dz_um = np.array([-0.6, 0.0, 0.6])
    builder = OtfBuilder(deep, dz_um)
    builder.advance()
    below, above = builder.otfs[0], builder.otfs[2]
    assert np.abs(below - above).max() > 0.01
    # Light on this small (10 um) grid: the aberrated PSF spreads, part of it lands beyond the grid
    # (on the full 63x grid: < 0.2 % at 10 um of travel, ~11 % at 100 um).
    assert np.all((0.8 < builder.otfs[:, 0, 0]) & (builder.otfs[:, 0, 0] <= 1.0 + 1e-3))


def test_dyes_share_one_profile_table_per_depth_step_in_wavelengths():
    """In wavelength units one table serves every dye of the same depth step; mixing steps is refused."""
    dz_um = np.array([0.0, 0.3])
    green = _small(OIL_63X, 520.0, sample_index=N_WATER, depth_travel_waves=10.0)
    red = _small(OIL_63X, 610.0, sample_index=N_WATER, depth_travel_waves=10.0)
    ProfileBuilder([(green, dz_um), (red, dz_um * 610 / 520)])
    with pytest.raises(ValueError):
        ProfileBuilder([(green, dz_um), (_small(OIL_63X, 610.0, sample_index=N_WATER), dz_um)])
