"""DESIGN §2.2 B22d: the near window of a thick specimen's depth step follows the shifted, aberrated focus
(depth_slab.py), and the focal shift and axial smear of an oil lens deep in water reach the images."""

from dataclasses import replace

import numpy as np
import pytest

import microscope_sim.depth_slab as depth_slab
from microscope_sim.aberrations import best_focus_scale, depth_pupil_phase
from microscope_sim.confocal import ConfocalOptics
from microscope_sim.depth import step_travel_waves
from microscope_sim.depth_slab import SlabStepOptics, caustic_range_um, radial_transfers
from microscope_sim.imaging import ImagingSetup, OtfBuilder
from microscope_sim.presets import AIR, OBJECTIVES, OIL, WATER
from microscope_sim.psf import radial_psf
from microscope_sim.slab_imaging import OUT_OF_BAND_CONTRAST, SlabImager, band_rows, haze_max_offset, plan_slab
from microscope_sim.specimens import Bead, Specimen

OIL_63X = "63x / 1.40 Oil"
EM_NM, EXC_NM = 520.0, 488.0
N_WATER = WATER.refractive_index


def _setup(lens=OIL_63X, confocal=False, size_px=256, lens_medium=OIL):
    """`confocal`: False (widefield), True (point scan, 1 AU) or "disk" (spinning disk, 1.6 AU, pitch 10)."""
    optics = (None if not confocal else ConfocalOptics(EXC_NM, 1.6, 10.0) if confocal == "disk"
              else ConfocalOptics(EXC_NM, 1.0))
    return ImagingSetup(OBJECTIVES[lens], EM_NM, image_size_px=size_px, padding_px=32, lens_medium=lens_medium,
                        sample_index=N_WATER, confocal=optics)


def _step(setup, travel_um, thickness_um=100.0):
    plan = plan_slab(setup, thickness_um, exact_limit_mb=0.0)
    optics = SlabStepOptics(replace(setup, depth_travel_waves=travel_um / (EM_NM / 1000.0)), plan,
                            int(thickness_um / setup.z_step_um))
    optics.advance()
    return plan, optics


# --- Near OTFs and window --------------------------------------------------------------------------------

@pytest.mark.parametrize("confocal", [False, True], ids=["widefield", "confocal"])
def test_radial_near_otfs_match_the_exact_2d_otfs(confocal):
    """The radial OTFs spread over the grid with its aliased copies (BandExpander) against the exact 2D
    OTFs (OtfBuilder) of the same aberrated step: measured <= 0.005 widefield, <= 0.0063 confocal."""
    setup = _setup(confocal=confocal)
    _, optics = _step(setup, 4.0)
    offsets = np.array([0, 3, -3]) + int(round(np.mean(caustic_range_um(optics.setup)) / setup.z_step_um))
    offsets = offsets[(offsets >= optics.first_offset) & (offsets < optics.first_offset + optics.weights.size)]
    exact = OtfBuilder(optics.setup, offsets * setup.z_step_um, mirrored=False, half_rows=True)
    exact.advance()
    top = band_rows(setup)
    for i, offset in enumerate(offsets):
        assert np.abs(optics.near_half_otf(int(offset), top) - exact.otfs[i, :top, :top]).max() < 0.008


@pytest.mark.parametrize("top, size_px, pixel_um", [(321, 640, 0.0465), (257, 512, 0.065), (40, 128, 0.2)])
def test_fast_band_spreading_equals_the_sum_over_aliased_copies(top, size_px, pixel_um):
    """#153: BandExpander computes in boxes, mirrors the symmetric half and reads node pairs; it must still
    equal the plain definition, sum over copies k of H(|f + k / pixel|) sinc sinc, at every band width."""
    expander = depth_slab.BandExpander(top, size_px, pixel_um)
    radial = np.cumsum(np.random.default_rng(1).random(expander.f_nodes.size))[::-1].astype(np.float32)
    f = np.arange(top) / (size_px * pixel_um)
    fy, fx = np.meshgrid(f, f, indexing="ij")
    reference = np.zeros((top, top))
    for ky in (-1, 0, 1):
        for kx in (-1, 0, 1):
            gx, gy = fx + kx / pixel_um, fy + ky / pixel_um
            g = np.hypot(gx, gy)
            reach = g < expander.f_nodes[-2] if (kx or ky) else np.ones(g.shape, dtype=bool)
            h = np.interp(np.minimum(g, expander.f_nodes[-1]), expander.f_nodes, radial)
            reference += np.where(reach, h * np.sinc(gx * pixel_um) * np.sinc(gy * pixel_um), 0.0)
    for band in (1, 17, top // 2, top - 1, top):
        spread = expander.expand(radial, band)
        assert spread.shape == (band, band) and spread.dtype == np.float32
        np.testing.assert_allclose(spread, reference[:band, :band], atol=1e-6 * np.abs(reference).max())


def test_widefield_plane_light_is_kept_however_far_the_halo_lands():
    """All of a plane's light reaches the image (the halo of a deep oil focus lands far beyond the grid)."""
    setup = _setup()
    _, optics = _step(setup, 60.0)
    light = radial_transfers(optics.setup, np.zeros(1), np.array([-30.0, 0.0, 6.5, 40.0]))[:, 0]
    np.testing.assert_allclose(light, 1.0, atol=1e-3)


@pytest.mark.parametrize("confocal", [False, "disk"], ids=["widefield", "disk"])
def test_a_halo_millimetres_wide_keeps_its_light_in_bounded_memory(confocal, monkeypatch):
    """C2a browser bug: the 40x water lens in air throws rays millimetres wide; its halo asked for 1387 planes x
    700 000 bins (7.8 GB; the browser has 4). Now at most HALO_MAX_BINS rings, HALO_BLOCK_VALUES at a time, and
    a widefield plane still keeps all its light (a disk's: at most that)."""
    import microscope_sim.depth_slab as depth_slab
    sizes, density = [], depth_slab._ray_density
    def recorded(setup, wavelength_nm, defocus_um, edges_um):
        sizes.append((defocus_um.size, edges_um.size - 1))
        return density(setup, wavelength_nm, defocus_um, edges_um)
    monkeypatch.setattr(depth_slab, "_ray_density", recorded)
    setup = replace(_setup("40x / 1.20 Water", confocal=confocal, lens_medium=AIR), depth_travel_waves=6.0 / 0.52)
    light = radial_transfers(setup, np.zeros(1), np.linspace(-120.0, 120.0, 400))[:, 0]
    assert sizes and max(n_bins for _, n_bins in sizes) <= depth_slab.HALO_MAX_BINS + 2
    assert max(planes * n_bins for planes, n_bins in sizes) <= depth_slab.HALO_BLOCK_VALUES + depth_slab.HALO_MAX_BINS
    if confocal:
        assert np.all(light <= 1.0 + 1e-3)
    else:
        np.testing.assert_allclose(light, 1.0, atol=2e-3)


@pytest.mark.parametrize("confocal", [False, True], ids=["widefield", "confocal"])
def test_the_window_follows_the_shifted_focus(confocal):
    """63x oil after 60 um in water: the on-axis PSF peak lies ~6.5 um beyond the nominal focus; the window
    holds it and the caustic, so it is asymmetric. A confocal's window never reaches below the focal slab (-W): the pinhole
    rejects the paraxial side of the caustic."""
    setup = _setup(confocal=confocal)
    plan, optics = _step(setup, 60.0)
    d_um = np.arange(-20.0, 20.0, 0.05)
    phase, cycles = depth_pupil_phase(setup.objective, OIL, N_WATER, 60.0, EM_NM)
    peak_um = d_um[radial_psf(np.zeros(1), d_um, EM_NM, setup.usable_numerical_aperture, N_WATER, 8,
                              phase, cycles)[:, 0].argmax()]
    assert peak_um > 4.0
    assert optics.lo_um <= peak_um <= optics.hi_um
    assert abs(optics.hi_um + optics.lo_um) > 2.0  # asymmetric: the caustic reaches further on its paraxial side
    if confocal:
        assert optics.lo_um == pytest.approx(-plan.half_width_um)


def test_a_tight_budget_shortens_the_window_and_reports_it():
    """Option 3 is never silent: a window cut to fit memory stays outside [-W, W], keeps the field of view
    (same grid) and reports the fine-detail contrast it gave to the haze."""
    setup = _setup()
    plan, optics = _step(setup, 60.0)
    full, tight = optics.trim(1e6), optics.trim(2.0)
    assert full.detail_lost == 0.0
    assert tight.hi_um - tight.lo_um < full.hi_um - full.lo_um
    assert tight.lo_um <= -plan.half_width_um and tight.hi_um >= plan.half_width_um
    assert tight.detail_lost > OUT_OF_BAND_CONTRAST


@pytest.mark.parametrize("confocal", [False, True, "disk"], ids=["widefield", "confocal", "disk"])
def test_near_and_haze_light_agree_at_the_window_edges(confocal):
    """Technical check 2 for depth steps: just beyond the window the haze (interpolated between its nodes)
    gives a plane the light the exact radial OTF gives it, within 2 % (measured <= 0.4 %, one 1.9 %)."""
    setup = _setup(confocal=confocal)
    _, optics = _step(setup, 60.0)
    first, last = optics.first_offset, optics.first_offset + optics.weights.size - 1
    outside = np.array([first - 1, first - 3, last + 1, last + 3])
    haze = optics.haze_otfs(outside)[:, 0, 0]
    exact = radial_transfers(optics.setup, np.zeros(1), outside * setup.z_step_um)[:, 0] * optics._inner_lookup[2][0, 0]
    np.testing.assert_allclose(haze, exact, rtol=0.02)


# --- Z-stacks: focal shift and axial smear -----------------------------------------------------------------

def _bead_profile(lens, lens_medium, z_bead_um=50.0, thickness_um=100.0):
    """(focus positions, centre pixel) of a Z-stack through one bead in a water block, with the depth steps
    the microscope attaches (microscope._depth)."""
    setup = _setup(lens, lens_medium=lens_medium)
    specimen = Specimen("bead", beads=(Bead((0.0, 0.0, z_bead_um), 2000.0),), medium=WATER)
    focus_range = (0.0, thickness_um)
    plan = plan_slab(setup, thickness_um, exact_limit_mb=0.0)
    imager = SlabImager(setup, specimen, plan, focus_range_um=focus_range)
    um_per_wave = best_focus_scale(setup.objective, lens_medium, N_WATER) * EM_NM / 1000.0
    steps = step_travel_waves(setup.objective, lens_medium, N_WATER, thickness_um / um_per_wave)
    max_offset = haze_max_offset(setup, specimen, focus_range)

    def provide(step):
        optics = SlabStepOptics(replace(setup, depth_travel_waves=float(steps[step])), plan, max_offset)
        optics.advance()
        return (optics,)

    if steps.size > 1:
        imager.set_depth(steps, um_per_wave)
        imager.step_provider = provide
    centre = setup.image_size_px // 2
    focus_um = np.arange(z_bead_um - 20.0, z_bead_um + 20.0, setup.z_step_um)
    return focus_um, np.array([imager.image_at(z)[centre, centre] for z in focus_um]), um_per_wave


def _fwhm_um(focus_um, profile):
    return np.count_nonzero(profile >= profile.max() / 2) * (focus_um[1] - focus_um[0])


@pytest.fixture(scope="module")
def bead_stacks():
    return _bead_profile(OIL_63X, OIL), _bead_profile("40x / 1.20 Water", WATER)


def test_an_oil_lens_deep_in_water_shifts_the_bead_as_the_exact_psf_predicts(bead_stacks):
    """The bead at 50 um is brightest at the focus z where the on-axis peak of the exact aberrated PSF
    (objective travel z / scale) lies at 50 - z (measured: z = 43.7 um, 43.7 + 6.3 = 50.0)."""
    (focus_um, profile, um_per_wave), _ = bead_stacks
    z_um = focus_um[profile.argmax()]
    assert 3.0 < 50.0 - z_um < 10.0
    d_um = np.arange(0.0, 15.0, 0.02)
    travel_um = z_um / um_per_wave * EM_NM / 1000.0
    setup = _setup()
    phase, cycles = depth_pupil_phase(setup.objective, OIL, N_WATER, travel_um, EM_NM)
    on_axis = radial_psf(np.zeros(1), d_um, EM_NM, setup.usable_numerical_aperture, N_WATER, 8, phase, cycles)[:, 0]
    assert z_um + d_um[on_axis.argmax()] == pytest.approx(50.0, abs=0.3)


def test_a_water_lens_keeps_the_bead_in_place_and_the_oil_lens_smears_it(bead_stacks):
    """XZ view: a water lens in water has no depth aberration; the oil lens's axial FWHM is > 2x wider
    (measured 2.4 um vs 0.7 um)."""
    (oil_focus, oil_profile, _), (water_focus, water_profile, _) = bead_stacks
    assert water_focus[water_profile.argmax()] == pytest.approx(50.0, abs=0.3)
    assert _fwhm_um(oil_focus, oil_profile) > 2.0 * _fwhm_um(water_focus, water_profile)


def test_one_bessel_matrix_for_all_profiles_gives_the_same_transfers(monkeypatch):
    """The Bessel matrix built once for every profile (a speed-up) gives what one per piece of 16 gives."""
    setup = replace(_setup(), depth_travel_waves=20.0 / (EM_NM / 1000.0))
    f_per_um, defocus_um = np.linspace(0.0, 3.0, 200), np.linspace(-15.0, 6.0, 40)
    shared = radial_transfers(setup, f_per_um, defocus_um)
    monkeypatch.setattr(depth_slab, "HANKEL_MATRIX_MAX_MB", 0.0)
    np.testing.assert_allclose(radial_transfers(setup, f_per_um, defocus_um), shared, rtol=0, atol=1e-12)
