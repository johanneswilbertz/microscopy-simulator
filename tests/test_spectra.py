"""Spectra, filter cubes and multi-dye imaging: excitation, emission and bleed-through."""

from dataclasses import replace

import numpy as np
import pytest

from microscope_sim.microscope import SPECIMEN_FACTORIES, AcquisitionSettings, VirtualMicroscope
from microscope_sim.photon_budget import photons_per_molecule
from microscope_sim.presets import (
    DAPI, EGFP, FILTER_CUBES, FILTER_PASSBAND_TRANSMISSION, FLUOROPHORES, LASER_LINES_NM, MCHERRY, OBJECTIVES,
)
from microscope_sim.spectra import (
    detected_wavelength_nm, emission_fraction, emission_spectrum, excitation_band_edges_nm, home_cube,
    imaging_wavelength_nm, is_own_channel, relative_excitation, usable_laser_lines_nm,
)

CELLS, LIVE_CELLS, BEADS = (
    "Fixed cells (DAPI, EGFP, mCherry)", "Live cells (Hoechst, EGFP, mito-mCherry)", "Multi-color beads (sub-resolution)",
)
assert {CELLS, LIVE_CELLS, BEADS} <= set(SPECIMEN_FACTORIES)
DAPI_CUBE, GFP_CUBE, RED_CUBE, CY5_CUBE, QUAD_CUBE = (FILTER_CUBES[name] for name in FILTER_CUBES)
OBJ_40X = OBJECTIVES["40x / 0.75 Dry"]


@pytest.mark.parametrize("dye", list(FLUOROPHORES.values()), ids=list(FLUOROPHORES))
def test_spectra_peak_at_the_published_maxima(dye):
    assert relative_excitation(dye, dye.excitation_wavelength_nm) == pytest.approx(1.0)
    grid_nm = np.arange(dye.emission_wavelength_nm - 50, dye.emission_wavelength_nm + 50, 0.1)
    assert grid_nm[np.argmax(emission_spectrum(dye, grid_nm))] == pytest.approx(dye.emission_wavelength_nm, abs=1)
    assert all(0.0 <= relative_excitation(dye, nm) <= 1.0 for nm in LASER_LINES_NM)


def test_cross_excitation_at_the_laser_lines_matches_published_spectra():
    assert 0.2 < relative_excitation(DAPI, 405) < 0.4  # DAPI is excited off-peak at 405 nm
    assert 0.05 < relative_excitation(EGFP, 405) < 0.2
    assert 0.05 < relative_excitation(MCHERRY, 488) < 0.15  # the classic 488 -> mCherry crosstalk
    assert relative_excitation(EGFP, 561) < 1e-3 and relative_excitation(DAPI, 488) < 1e-3


def test_matched_filters_collect_most_light_and_bleed_through_is_a_few_percent():
    for dye, cube in ((DAPI, DAPI_CUBE), (EGFP, GFP_CUBE), (MCHERRY, RED_CUBE)):
        assert 0.3 < emission_fraction(dye, cube) <= FILTER_PASSBAND_TRANSMISSION
    egfp_into_red = emission_fraction(EGFP, RED_CUBE) / emission_fraction(EGFP, GFP_CUBE)
    assert 0.03 < egfp_into_red < 0.2  # EGFP's red tail
    assert emission_fraction(MCHERRY, GFP_CUBE) < 0.01  # emission tails point to the red only


def test_disjoint_bands_never_pass_more_than_all_light():
    for dye in FLUOROPHORES.values():
        total = sum(emission_fraction(dye, cube) for cube in (DAPI_CUBE, GFP_CUBE, RED_CUBE, CY5_CUBE))
        assert total <= FILTER_PASSBAND_TRANSMISSION + 1e-9


def test_cubes_pass_only_their_own_laser_lines():
    assert usable_laser_lines_nm(GFP_CUBE, LASER_LINES_NM) == (488.0,)
    assert usable_laser_lines_nm(GFP_CUBE, (405.0, 561.0)) == ()
    assert usable_laser_lines_nm(QUAD_CUBE, LASER_LINES_NM) == LASER_LINES_NM


def _photons(dye, cube, lasers, power_mw=1.0):
    return photons_per_molecule(dye, OBJ_40X, cube, lasers, power_mw, 100.0, 6.5, 512)


def test_blocked_laser_gives_no_signal_and_lines_add_linearly():
    assert _photons(EGFP, GFP_CUBE, (561.0,)) == 0.0
    assert _photons(EGFP, GFP_CUBE, (488.0,), 2.0) == pytest.approx(2 * _photons(EGFP, GFP_CUBE, (488.0,)))
    both = _photons(MCHERRY, QUAD_CUBE, (488.0, 561.0))
    assert both == pytest.approx(_photons(MCHERRY, QUAD_CUBE, (488.0,)) + _photons(MCHERRY, QUAD_CUBE, (561.0,)))


@pytest.fixture(scope="module")
def microscope():
    return VirtualMicroscope(seed=0)


def _settings(cube, lasers, specimen=CELLS, power_mw=1.0):
    return AcquisitionSettings(specimen, "40x / 0.75 Dry", 1.5, power_mw, 100.0,
                               filter_cube_name=cube.name, lasers_on_nm=lasers)


def test_each_cube_is_dominated_by_its_own_dye(microscope):
    for cube, laser_nm, dye in ((DAPI_CUBE, 405.0, "DAPI"), (GFP_CUBE, 488.0, "EGFP"), (RED_CUBE, 561.0, "mCherry")):
        photons = microscope.dye_photons(_settings(cube, (laser_nm,)))
        assert max(photons, key=photons.get) == dye
        assert dye in microscope.visible_dyes(_settings(cube, (laser_nm,)))


def test_abundant_bleed_through_is_visible(microscope):
    """A dye is imaged when its expected peak signal per pixel reaches the read noise: few photons
    per molecule from a dense stain still add up (DAPI in the GFP channel, ~4x the read noise;
    mCherry there, ~0.7x, joins at higher power and exposure)."""
    assert microscope.visible_dyes(_settings(GFP_CUBE, (488.0,))) == ["DAPI", "EGFP"]
    bright = replace(_settings(GFP_CUBE, (488.0,), power_mw=10.0), exposure_ms=1000.0)
    assert microscope.visible_dyes(bright) == ["DAPI", "EGFP", "mCherry"]


def test_dyes_far_below_the_read_noise_stay_hidden(microscope):
    """EGFP's tail through the mCherry filter is ~10^4 x below the read noise: not imaged."""
    settings = _settings(RED_CUBE, (561.0,))
    assert microscope.visible_dyes(settings) == ["mCherry"]
    threshold_e = microscope.camera.read_noise_e
    egfp_e = microscope.peak_signal_e(settings, "EGFP", microscope.dye_photons(settings)["EGFP"])
    assert 0.0 < egfp_e < 1e-3 * threshold_e


def test_peak_signal_scales_with_photons_and_pixel_area(microscope):
    """Signal = photons/molecule x molecules/um^2 x pixel area x QE: linear in each factor."""
    settings = _settings(GFP_CUBE, (488.0,))
    one_e = microscope.peak_signal_e(settings, "EGFP", 1.0)
    assert microscope.peak_signal_e(settings, "EGFP", 2.0) == pytest.approx(2 * one_e)
    binned = replace(settings, binning=2)
    assert microscope.peak_signal_e(binned, "EGFP", 1.0) == pytest.approx(4 * one_e)


def test_a_blocked_or_missing_laser_line_lights_nothing(microscope):
    """561 nm cannot pass the GFP cube's excitation filter: no dye is excited, the frame is read
    noise only (the app then says so). Any line inside the band, alone or with others, lights the sample."""
    blocked = _settings(GFP_CUBE, (561.0,))
    assert not microscope.excitation_reaches_sample(blocked)
    assert set(microscope.dye_photons(blocked).values()) == {0.0} and microscope.visible_dyes(blocked) == []
    assert not microscope.excitation_reaches_sample(_settings(GFP_CUBE, ()))
    assert microscope.excitation_reaches_sample(_settings(GFP_CUBE, (488.0,)))
    assert microscope.excitation_reaches_sample(_settings(GFP_CUBE, (488.0, 561.0)))
    assert microscope.excitation_reaches_sample(replace(blocked, illumination="Transmitted light"))


def test_every_cube_suggests_laser_lines_inside_its_band(microscope):
    for cube in FILTER_CUBES.values():
        matching_nm = microscope.matching_laser_lines_nm(_settings(cube, ()))
        assert matching_nm
        assert all(any(low <= nm <= high for low, high in excitation_band_edges_nm(cube)) for nm in matching_nm)
    assert microscope.matching_laser_lines_nm(_settings(GFP_CUBE, ())) == (488.0,)


def test_empty_cube_gives_a_dark_frame(microscope):
    """No far-red dye in the sample: the Cy5 cube records only camera offset and noise."""
    frame = microscope.acquire(_settings(CY5_CUBE, (640.0,))).astype(float)
    assert abs(frame.mean() - microscope.camera.offset_adu) < 2


def test_quad_cube_with_all_lasers_mixes_all_dyes(microscope):
    assert microscope.visible_dyes(_settings(QUAD_CUBE, LASER_LINES_NM)) == ["DAPI", "EGFP", "mCherry"]


def test_red_dye_has_a_wider_psf_than_blue(microscope):
    """Resolution ~ lambda / NA: the same bead looks larger in red light than in blue."""
    def bead_width_px(cube, laser_nm, dye):
        settings = _settings(cube, (laser_nm,), specimen=BEADS)
        image = microscope.imager(settings, dye).image_at(0.0)
        y, x = np.unravel_index(np.argmax(image), image.shape)
        patch = image[y - 8:y + 9, x - 8:x + 9]
        return patch.sum() / patch.max()  # effective area in pixels
    assert bead_width_px(RED_CUBE, 561.0, "mCherry") > 1.3 * bead_width_px(DAPI_CUBE, 405.0, "DAPI")


def test_detected_wavelength_is_the_mean_of_the_light_passing_the_filter():
    """lambda_det = integral(lambda S T) / integral(S T): near the peak in the dye's own channel
    (shifted by the filter edges), far into the tail for bleed-through."""
    assert detected_wavelength_nm(EGFP, GFP_CUBE) == pytest.approx(522.0, abs=2.0)
    assert detected_wavelength_nm(EGFP, RED_CUBE) == pytest.approx(596.0, abs=2.0)  # peak 507 nm
    assert detected_wavelength_nm(DAPI, RED_CUBE) == pytest.approx(600.0, abs=3.0)  # peak 461 nm
    for dye in (DAPI, EGFP, MCHERRY):
        for cube in FILTER_CUBES.values():
            band_nm = [(c - w / 2, c + w / 2) for c, w in cube.emission_bands_nm]
            low_nm, high_nm = min(b[0] for b in band_nm), max(b[1] for b in band_nm)
            assert low_nm <= detected_wavelength_nm(dye, cube) <= high_nm  # always inside the filter


def test_bleed_through_shares_the_optics_of_the_dye_s_own_channel(microscope):
    """EGFP's faint red tail through the mCherry filter is imaged with EGFP's own (GFP channel)
    optics: the same bead has the same shape in both channels (saves a whole optics set)."""
    def bead_area_px(cube, laser_nm):
        image = microscope.imager(_settings(cube, (laser_nm,), specimen=BEADS), "EGFP").image_at(0.0)
        y, x = np.unravel_index(np.argmax(image), image.shape)
        patch = image[y - 8:y + 9, x - 8:x + 9]
        return patch.sum() / patch.max()
    assert bead_area_px(RED_CUBE, 561.0) == pytest.approx(bead_area_px(GFP_CUBE, 488.0), rel=0.02)


def test_all_dye_imagers_of_a_frame_stay_cached_within_a_small_budget():
    """Several dyes per frame must not push each other out of the cache (that would recompute every frame)."""
    small = VirtualMicroscope(seed=0, memory_budget_mb=1.0)
    settings = AcquisitionSettings(CELLS, "10x / 0.30 Dry", 1.5, 1.0, 100.0,
                                   filter_cube_name=QUAD_CUBE.name, lasers_on_nm=LASER_LINES_NM)
    small.acquire(settings)
    first = [small.imager(settings, dye) for dye in small.visible_dyes(settings)]
    small.acquire(settings)
    assert [small.imager(settings, dye) for dye in small.visible_dyes(settings)] == first
    assert small.pending_preparation(settings) is None


def test_bleed_through_is_imaged_at_the_dye_s_own_channel_wavelength():
    """A dye in its own channel is imaged at its detected wavelength there; faint bleed-through
    borrows the wavelength of the dye's best channel (and so its optics, see spectra.py)."""
    assert imaging_wavelength_nm(EGFP, GFP_CUBE) == detected_wavelength_nm(EGFP, GFP_CUBE)
    assert imaging_wavelength_nm(EGFP, DAPI_CUBE) == detected_wavelength_nm(EGFP, GFP_CUBE)  # not 462 nm
    assert imaging_wavelength_nm(EGFP, RED_CUBE) == detected_wavelength_nm(EGFP, GFP_CUBE)  # not 596 nm
    assert imaging_wavelength_nm(MCHERRY, RED_CUBE) == detected_wavelength_nm(MCHERRY, RED_CUBE)
    # DAPI's tail passes the GFP filter well, but 488 nm barely excites it: bleed-through, own optics
    assert imaging_wavelength_nm(DAPI, GFP_CUBE) == detected_wavelength_nm(DAPI, DAPI_CUBE)
    assert imaging_wavelength_nm(MCHERRY, GFP_CUBE) == detected_wavelength_nm(MCHERRY, RED_CUBE)
    assert imaging_wavelength_nm(EGFP, QUAD_CUBE) == detected_wavelength_nm(EGFP, QUAD_CUBE)


def test_a_dye_has_one_imaging_wavelength_in_every_single_band_channel():
    """U14 step 4: also a dye bright in two single-band channels (the broad yolk autofluorescence, own
    in DAPI and GFP) is imaged at its home cube's wavelength in both, so one set of deep optics serves it."""
    singles = [c for c in FILTER_CUBES.values() if len(c.emission_bands_nm) == 1]
    for dye in FLUOROPHORES.values():
        home = detected_wavelength_nm(dye, home_cube(dye))
        assert {imaging_wavelength_nm(dye, cube) for cube in singles} == {home}, dye.name
    yolk = FLUOROPHORES["Yolk autofluorescence"]
    assert is_own_channel(yolk, DAPI_CUBE) and is_own_channel(yolk, GFP_CUBE)


def test_three_channel_fixed_cells_at_63x_need_one_optics_set_per_dye(microscope):
    """DAPI, GFP and mCherry channels at 63x: EGFP bleeding into the DAPI channel shares
    EGFP's own optics, so the view needs 3 optics sets (~565 MB), not 4 (~770 MB)."""
    frames = [replace(_settings(cube, (laser_nm,)), objective_name="63x / 1.40 Oil")
              for cube, laser_nm in ((DAPI_CUBE, 405.0), (GFP_CUBE, 488.0), (RED_CUBE, 561.0))]
    assert microscope.visible_dyes(frames[0]) == ["DAPI", "EGFP"]
    assert microscope.visible_dyes(frames[1]) == ["DAPI", "EGFP", "mCherry"]  # bleed-through reuses optics
    keys = {microscope._optics_key(s, dye) for s in frames for dye in microscope.visible_dyes(s)}
    assert len(keys) == 3
    assert microscope._optics_key(frames[0], "EGFP") == microscope._optics_key(frames[1], "EGFP")


def test_three_channel_fixed_cells_at_63x_stay_near_the_browser_budget():
    """DAPI, GFP and mCherry channels at 63x: OTFs stored once per |dz| (imaging.psf_mirror_symmetric)
    bring the view from ~562 MB to ~413 MB (budget 400 MB; the specimen spectra are the rest)."""
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    frames = [replace(_settings(cube, (laser_nm,)), objective_name="63x / 1.40 Oil")
              for cube, laser_nm in ((DAPI_CUBE, 405.0), (GFP_CUBE, 488.0), (RED_CUBE, 561.0))]
    microscope.set_view(frames)
    calls = 1
    while not microscope.build_optics(frames, time_budget_ms=400.0):
        calls += 1
        assert calls < 200, "preparation never finishes"
    assert microscope.view_memory_mb(frames) < 450.0


def test_faint_bleed_through_alone_uses_the_light_engine():
    """One GFP channel at 63x: DAPI and mCherry bleed through (visible), but at < 2 % of EGFP's
    peak and without their own channels on screen they use the light preview engine, so the
    view stays well under the 400 MB budget (all exact: 413 MB)."""
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    settings = replace(_settings(GFP_CUBE, (488.0,)), objective_name="63x / 1.40 Oil")
    microscope.set_view([settings])
    microscope.acquire(settings)
    assert microscope.exact_dyes(settings) == ["EGFP"]
    assert microscope.light_dyes(settings) == ["DAPI", "mCherry"]
    assert microscope.view_memory_mb([settings]) < 250.0 and not microscope.memory_heavy([settings])


def test_bleed_through_shares_full_engines_when_its_channel_is_on_screen(microscope):
    frames = [_settings(cube, (laser_nm,)) for cube, laser_nm in ((DAPI_CUBE, 405.0), (GFP_CUBE, 488.0), (RED_CUBE, 561.0))]
    microscope.set_view(frames)
    assert all(microscope.light_dyes(frame) == [] for frame in frames)
    microscope.set_view([frames[1]])
    assert microscope.light_dyes(frames[1]) == ["DAPI"]
    microscope.set_view([])  # the module's microscope is shared: leave no view behind


def test_a_frame_without_its_own_dye_is_imaged_exactly(microscope):
    """Cy5 cube on DAPI/EGFP/mCherry cells: only mCherry bleed-through is there, and auto contrast
    stretches it to full scale, so it gets the exact engine."""
    settings = replace(_settings(CY5_CUBE, (640.0,), power_mw=10.0), exposure_ms=1000.0)
    microscope.set_view([settings])
    assert microscope.visible_dyes(settings) == ["mCherry"] and microscope.light_dyes(settings) == []
    microscope.set_view([])


def test_the_light_engine_looks_like_the_exact_one():
    """Same frame with faint bleed-through imaged light vs exact: < 0.1 % of the peak apart."""
    microscope = VirtualMicroscope(seed=0)
    settings = replace(_settings(GFP_CUBE, (488.0,), power_mw=10.0), exposure_ms=1000.0)
    microscope.set_view([settings])
    assert microscope.light_dyes(settings) == ["DAPI", "mCherry"]
    light = microscope.mean_photon_image(settings)
    own_channels = [_settings(DAPI_CUBE, (405.0,)), _settings(RED_CUBE, (561.0,))]
    microscope.set_view([settings, *own_channels])
    exact = microscope.mean_photon_image(settings)
    assert np.abs(light - exact).max() < 1e-3 * exact.max()


def test_preparing_several_frames_over_the_budget_finishes():
    """build_optics keeps every imager of the frames it prepares: dropping one to make room
    for the next frame would rebuild it on the next call, forever (seen with a full budget)."""
    small = VirtualMicroscope(seed=0, memory_budget_mb=1.0)
    frames = [AcquisitionSettings(CELLS, "10x / 0.30 Dry", 1.5, 1.0, 100.0,
                                  filter_cube_name=cube.name, lasers_on_nm=(laser_nm,))
              for cube, laser_nm in ((DAPI_CUBE, 405.0), (GFP_CUBE, 488.0), (RED_CUBE, 561.0))]
    calls = 1
    while not small.build_optics(frames, time_budget_ms=400.0):  # no set_view: the budget alone decides
        calls += 1
        assert calls < 100, "preparation never finishes"
    assert small.build_optics(frames, time_budget_ms=400.0)  # all still cached: done at once
