"""C0b: the point-scan confocal in the imaging pipeline, and the audit fixes A1-A5 (AUDIT_2026-12)."""

from dataclasses import replace

import numpy as np
import pytest

from microscope_sim.aberrations import depth_pupil_phase, pupil_phase, usable_numerical_aperture
from microscope_sim.confocal import ConfocalOptics, confocal_profiles, confocal_rows
from microscope_sim.imaging import ImagingSetup, OtfBuilder, ProfileBuilder, WidefieldImager, gaussian_otfs
from microscope_sim.presets import OBJECTIVES, OIL, WATER
from microscope_sim.psf import ProfileRequest, max_grid_radius_nm, radial_psf, scaled_profile_steps
from microscope_sim.slab_imaging import SlabOptics
from microscope_sim.specimens import Bead, Specimen

OIL_63X = OBJECTIVES["63x / 1.40 Oil"]
N_WATER = WATER.refractive_index
EXC_NM, DET_NM = 488.0, 520.0
SMALL = ImagingSetup(OIL_63X, DET_NM, image_size_px=64, padding_px=16)
CONFOCAL_1AU = ConfocalOptics(EXC_NM, 1.0)


def _table(objective, lens_medium, requests, **kwargs):
    return [p for p in scaled_profile_steps(objective, lens_medium, requests, **kwargs) if p is not None][0]


def _plane_integrals(rows, r_nm):
    return np.trapezoid(rows * 2.0 * np.pi * r_nm, r_nm, axis=-1)


# --- A1: a wrong immersion medium's aberration is tied to the wavelength -------------------------

@pytest.mark.parametrize("wavelength_nm", [461.0, 610.0])
def test_a_mismatched_table_holds_the_gap_aberration_of_its_own_wavelength(wavelength_nm):
    """The gap is a fixed length, so its phase in waves grows as 1 / lambda: the table must match the
    direct integral at the dye's wavelength. Before A1 the table used 1000 nm: ~2x too little
    aberration, 70-90 % of the peak off and 2.7x too much light within 3 um.

    The light within 3 um must agree to 3 %. The profile itself only to 20 % of its peak: with ~80
    waves of aberration the speckle-like core needs more than psf.SAMPLES_PER_CYCLE_ABERRATED pupil
    samples per wave to converge (5-15 % at the peak; the light distribution, all that shows in
    such a blurred image, is right to < 1 %). The reference takes 128 per wave."""
    na = usable_numerical_aperture(OIL_63X, WATER)
    table = _table(OIL_63X, WATER, [ProfileRequest(wavelength_nm, 103.0, 512, (0.0, 1.0))])  # app-sized grid
    r_nm = np.arange(0.0, 3000.0, 25.0)
    grid = np.arange(table.values.shape[1]) * table.radial_step * wavelength_nm
    phase, cycles = pupil_phase(OIL_63X, WATER, wavelength_nm)
    direct = radial_psf(r_nm, [0.0, 1.0], wavelength_nm, na, OIL.refractive_index, 128, phase, cycles)
    rows = table.values[table.rows(np.array([0.0, 1.0]), wavelength_nm)]
    from_table = np.stack([np.interp(r_nm, grid, row) for row in rows])
    np.testing.assert_allclose(_plane_integrals(from_table, r_nm), _plane_integrals(direct, r_nm), rtol=0.03)
    np.testing.assert_allclose(from_table, direct, atol=0.2 * direct.max())


def test_a_mismatched_medium_refuses_to_mix_wavelengths_but_the_builder_splits_them():
    with pytest.raises(ValueError):
        _table(OIL_63X, WATER, [ProfileRequest(461.0, 50.0, 64, (0.0,)), ProfileRequest(520.0, 50.0, 64, (0.0,))])
    _table(OIL_63X, OIL, [ProfileRequest(461.0, 50.0, 64, (0.0,)), ProfileRequest(520.0, 50.0, 64, (0.0,))])
    dz_um = np.array([0.0, 0.4])
    setups = [replace(SMALL, emission_wavelength_nm=nm, lens_medium=WATER) for nm in (461.0, 520.0)]
    shared = ProfileBuilder([(s, dz_um) for s in setups])
    for setup in setups:
        alone, together = OtfBuilder(setup, dz_um), OtfBuilder(setup, dz_um, shared)
        alone.advance(), together.advance()
        np.testing.assert_allclose(together.otfs, alone.otfs, atol=1e-6)


# --- A2: the excitation spot of a depth step has the laser's own travel ---------------------------

def test_at_a_depth_step_the_laser_spot_has_its_own_depth_aberration():
    """A depth step counts travel in emission wavelengths; the laser travelled the same distance, more
    of its own wavelengths. Its table must be the direct integral at that physical travel, and differ
    from the emission's table read at the laser wavelength (7 % in the confocal peak at 60 um)."""
    travel_waves = 100.0  # 52 um of travel at 520 nm
    setup = replace(SMALL, sample_index=N_WATER, depth_travel_waves=travel_waves, confocal=CONFOCAL_1AU)
    dz_um = np.array([0.0, 2.0])
    profiles = ProfileBuilder([(setup, dz_um)])
    profiles.advance()
    na = setup.usable_numerical_aperture
    phase, cycles = depth_pupil_phase(OIL_63X, OIL, N_WATER, setup.depth_travel_um, EXC_NM)
    r_nm = np.arange(0.0, 3000.0, 25.0)
    direct = radial_psf(r_nm, dz_um, EXC_NM, na, N_WATER, 64, phase, cycles)

    def read(table):
        grid = np.arange(table.values.shape[1]) * table.radial_step * EXC_NM
        return np.stack([np.interp(r_nm, grid, row) for row in table.values[table.rows(dz_um, EXC_NM)]])

    np.testing.assert_allclose(read(profiles.table(setup, EXC_NM)), direct, atol=0.01 * direct.max())
    short_phase, short_cycles = depth_pupil_phase(OIL_63X, OIL, N_WATER, setup.depth_travel_um * EXC_NM / DET_NM,
                                                  EXC_NM)  # the emission's travel waves, read at the laser
    shared = radial_psf(r_nm, dz_um, EXC_NM, na, N_WATER, 64, short_phase, short_cycles)
    assert np.abs(shared - direct).max() > 0.05 * direct.max()
    builder = OtfBuilder(setup, dz_um, profiles, mirrored=False)
    builder.advance()
    assert np.all((builder.otfs[:, 0, 0] > 0.0) & (builder.otfs[:, 0, 0] < 1.0))


# --- A3: the excitation table reaches every pixel -------------------------------------------------

def test_the_excitation_table_must_reach_the_pixels_largest_radius():
    """A table asked for the emission only stops short of the grid corner at the (shorter) laser
    wavelength: the confocal table refuses it instead of cutting the excitation to zero there."""
    pixel_nm, size_px, z_um = 50.0, 128, (0.0, 2.0)
    corner_nm = max_grid_radius_nm(size_px, pixel_nm, 2)
    emission_only = _table(OIL_63X, None, [ProfileRequest(DET_NM, pixel_nm, size_px, z_um)])
    with pytest.raises(ValueError):
        confocal_profiles(emission_only, emission_only, np.array([0.0]), EXC_NM, DET_NM, 1.4, 1.0, corner_nm)
    both = _table(OIL_63X, None, [ProfileRequest(DET_NM, pixel_nm, size_px, z_um),
                                  ProfileRequest(EXC_NM, pixel_nm, size_px, z_um)])
    confocal_profiles(both, both, np.array([0.0]), EXC_NM, DET_NM, 1.4, 1.0, corner_nm)


# --- A4 and the pipeline: OtfBuilder makes confocal OTFs with the usable NA -----------------------

def _builder_light(setup, dz_um):
    builder = OtfBuilder(setup, dz_um, mirrored=False)
    builder.advance()
    return builder.otfs[:, 0, 0]  # zero frequency: the light of each PSF plane on the grid


def test_confocal_otfs_hold_the_confocal_plane_light_with_the_usable_aperture():
    """63x oil focused into water at the coverslip: no aberration, but only NA ~1.3 is usable. The
    pinhole is sized and the PSF computed with that NA (AUDIT A4): the OTFs' plane light equals the
    direct confocal integral with the usable NA, not the nominal 1.40."""
    setup = replace(SMALL, sample_index=N_WATER, confocal=CONFOCAL_1AU)
    na = setup.usable_numerical_aperture
    assert na < 1.4
    dz_um = np.array([0.0, 0.5, 1.0])
    r_nm = np.arange(0.0, 8000.0, 5.0)

    def direct(numerical_aperture):
        exc = radial_psf(r_nm, dz_um, EXC_NM, numerical_aperture, N_WATER)
        det = radial_psf(r_nm, dz_um, DET_NM, numerical_aperture, N_WATER)
        return _plane_integrals(confocal_rows(exc, det, 5.0, EXC_NM, DET_NM, numerical_aperture, 1.0), r_nm)

    np.testing.assert_allclose(_builder_light(setup, dz_um), direct(na), rtol=0.03)


def test_an_open_pinhole_gives_widefield_plane_light_and_a_small_one_sections():
    dz_um = np.array([0.0, 1.0, 2.0])
    widefield = _builder_light(SMALL, dz_um)
    open_pinhole = _builder_light(replace(SMALL, confocal=ConfocalOptics(EXC_NM, None)), dz_um)
    one_au = _builder_light(replace(SMALL, confocal=CONFOCAL_1AU), dz_um)
    np.testing.assert_allclose(open_pinhole, widefield, rtol=0.02)
    assert one_au[0] == pytest.approx(0.68, abs=0.03)
    assert one_au[2] < 0.25 * one_au[0]


def test_widefield_setups_are_unchanged_and_confocal_ones_are_new_cache_keys():
    assert ImagingSetup(OIL_63X, DET_NM) == ImagingSetup(OIL_63X, DET_NM, confocal=None)
    keys = {SMALL, replace(SMALL, confocal=CONFOCAL_1AU), replace(SMALL, confocal=ConfocalOptics(EXC_NM, 0.5))}
    assert len(keys) == 3


# --- A5: depth losses of a confocal ----------------------------------------------------------------

def _deep_bead(setup, scattering_length_um, z_um=20.0):
    specimen = Specimen("bead", beads=(Bead((0.0, 0.0, z_um), 2000.0),), medium=WATER,
                        scattering_length_um=scattering_length_um)
    imager = WidefieldImager(setup, specimen, (z_um - 2.0, z_um + 2.0))
    return imager, imager.image_at(z_um)


def test_a_confocal_loses_excitation_and_emission_in_scattering_tissue_and_rejects_the_glow():
    """Excitation and emission both decay (exp(-z/l_exc - z/l_em), the laser's l being shorter), and
    the scattered glow does not pass the pinhole: the light a deep point gives is only its ballistic part."""
    setup = ImagingSetup(OBJECTIVES["40x / 1.20 Water"], DET_NM, image_size_px=128, padding_px=32,
                         lens_medium=WATER, sample_index=N_WATER, confocal=CONFOCAL_1AU)
    clear_imager, clear = _deep_bead(setup, None)
    hazy_imager, hazy = _deep_bead(setup, 20.0)
    from microscope_sim.depth import ballistic_fraction
    expected = ballistic_fraction([20.0], 20.0, DET_NM)[0] * ballistic_fraction([20.0], 20.0, EXC_NM)[0]
    assert hazy.max() / clear.max() == pytest.approx(expected, rel=0.02)
    assert hazy_imager._glow is None
    k = int(round(20.0 / setup.z_step_um))
    total = [abs(im._spectrum_at_lattice(k)[0, 0]) for im in (clear_imager, hazy_imager)]
    assert total[1] == pytest.approx(expected * total[0], rel=0.02)


def test_thick_specimens_refuse_confocal_until_c0c():
    with pytest.raises(NotImplementedError):
        SlabOptics(replace(SMALL, confocal=CONFOCAL_1AU), None, 0)


# --- Quick preview -----------------------------------------------------------------------------------

def test_the_confocal_preview_sections_like_the_exact_engine_away_from_focus():
    """The Gaussian preview's plane light (its documented accuracy): within 7 % of the exact OTFs
    from 1 um of focus on, up to ~30 % too bright in focus (it has no Airy rings)."""
    setup = replace(SMALL, confocal=CONFOCAL_1AU)
    dz_um = np.array([0.0, 1.0, 2.0])
    exact = _builder_light(setup, dz_um)
    preview = gaussian_otfs(setup, dz_um)[:, 0, 0]
    assert 1.0 < preview[0] / exact[0] < 1.35
    np.testing.assert_allclose(preview[1:], exact[1:], rtol=0.07)


def test_the_preview_of_an_open_pinhole_keeps_all_light_like_widefield():
    dz_um = np.array([0.0, 3.0])
    open_preview = gaussian_otfs(replace(SMALL, confocal=ConfocalOptics(EXC_NM, None)), dz_um)
    np.testing.assert_allclose(open_preview[:, 0, 0], 1.0, rtol=1e-5)
    np.testing.assert_allclose(gaussian_otfs(SMALL, dz_um)[:, 0, 0], 1.0, rtol=1e-5)


# --- Memory: pinhole steps share the specimen; the budget holds ---------------------------------------

def _beads(scattering_length_um=None):
    beads = tuple(Bead((x, y, 0.5), 1000.0) for x, y in ((0.0, 0.0), (1.5, -1.0), (-2.0, 2.0)))
    return Specimen("beads", beads=beads, medium=WATER, scattering_length_um=scattering_length_um)


def test_pinhole_steps_share_one_copy_of_the_specimen_and_widefield_too_in_a_clear_sample():
    from microscope_sim.imager_cache import ImagerCache
    cache, specimen, focus = ImagerCache(), _beads(), (-1.0, 2.0)
    setups = [SMALL] + [replace(SMALL, confocal=ConfocalOptics(EXC_NM, au)) for au in (0.5, 1.0, 2.0)]
    imagers = [cache.get(s, specimen, focus, keep_recent=4) for s in setups]
    assert len({im.spectra_memory()[0] for im in imagers}) == 1
    spectra_mb = imagers[0].spectra_memory()[1] / 1e6
    otfs_mb = sum(im.otfs.nbytes for im in imagers) / 1e6
    assert cache.memory_mb == pytest.approx(spectra_mb + otfs_mb + sum(im.image_memory_mb for im in imagers)
                                            + sum(b.nbytes for b in cache._profiles.values()) / 1e6, rel=1e-6)
    # sections differently from the same spectra: less light far from focus with a smaller pinhole
    far = [im.image_at(2.0).sum() for im in imagers[1:]]
    assert far[0] < far[1] < far[2]


def test_in_a_scattering_sample_widefield_and_confocal_keep_their_own_spectra():
    from microscope_sim.imager_cache import ImagerCache
    cache, specimen, focus = ImagerCache(), _beads(scattering_length_um=30.0), (-1.0, 2.0)
    wide = cache.get(SMALL, specimen, focus, keep_recent=3)
    a = cache.get(replace(SMALL, confocal=ConfocalOptics(EXC_NM, 1.0)), specimen, focus, keep_recent=3)
    b = cache.get(replace(SMALL, confocal=ConfocalOptics(EXC_NM, 2.0)), specimen, focus, keep_recent=3)
    assert a.spectra_memory()[0] == b.spectra_memory()[0] != wide.spectra_memory()[0]


def test_changes_to_shared_spectra_stay_with_their_imager():
    """Material added on one imager (stress signs) is copied on write, never added to its sharers."""
    from microscope_sim.imager_cache import ImagerCache
    from microscope_sim.specimens import PointCloud
    cache, specimen, focus = ImagerCache(), _beads(), (-1.0, 2.0)
    a = cache.get(replace(SMALL, confocal=ConfocalOptics(EXC_NM, 1.0)), specimen, focus, keep_recent=2)
    b = cache.get(replace(SMALL, confocal=ConfocalOptics(EXC_NM, 2.0)), specimen, focus, keep_recent=2)
    before = b.image_at(0.5).copy()
    a.set_changes(PointCloud(np.array([[0.5, 0.5, 0.5]]), np.array([5000.0]), "EGFP"))
    assert a.spectra_memory()[0] != b.spectra_memory()[0]
    np.testing.assert_array_equal(b.image_at(0.5), before)
    assert a.image_at(0.5).sum() > before.sum() * 0.5


def test_switching_pinholes_back_and_forth_stays_within_the_memory_budget():
    from microscope_sim.imager_cache import ImagerCache
    specimen, focus = _beads(), (-1.0, 2.0)
    one = ImagerCache()
    one.get(replace(SMALL, confocal=CONFOCAL_1AU), specimen, focus)
    budget_mb = 2.5 * one.memory_mb  # room for about two pinhole steps
    cache = ImagerCache(memory_budget_mb=budget_mb)
    for au in (0.5, 1.0, 2.0, 0.5, 5.0, 1.0):
        cache.get(replace(SMALL, confocal=ConfocalOptics(EXC_NM, au)), specimen, focus)
        assert cache.memory_mb <= budget_mb
