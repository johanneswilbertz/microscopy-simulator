"""Tests of widefield image formation against exact PSFs and physical invariants."""

import time

import numpy as np
import pytest

from microscope_sim.imager_cache import ImagerCache
from microscope_sim.imaging import EXACT_BEAD_LIMIT, ImagingSetup, WidefieldImager
from microscope_sim.presets import OBJECTIVES, WATER
from microscope_sim.psf import psf_3d, psf_plane_energy_nm2, radial_psf
from microscope_sim.specimens import Bead, Ellipsoid, PointCloud, Specimen, bead_slide
from microscope_sim.cells import cell_culture, cultured_cell

WAVELENGTH_NM = 520.0
OIL_63X = OBJECTIVES["63x / 1.40 Oil"]
DRY_10X = OBJECTIVES["10x / 0.30 Dry"]
SMALL = ImagingSetup(OIL_63X, WAVELENGTH_NM, image_size_px=32, padding_px=16)
SMALL_10X = ImagingSetup(DRY_10X, WAVELENGTH_NM, image_size_px=32, padding_px=16)


def _single_bead(x_um=0.0, z_um=0.0, fluorophores=1.0):
    return Specimen("bead", beads=(Bead((x_um, 0.0, z_um), fluorophores),))


def _exact_bead_image(setup, shift_px, defocus_um, sub=15):
    """Brute-force reference: the PSF centered shift_px pixels right of the
    image center, integrated over each pixel with sub x sub samples."""
    n, px = setup.image_size_px, setup.pixel_size_nm
    na, ri = setup.objective.numerical_aperture, setup.objective.immersion.refractive_index
    offsets = (np.arange(sub) - (sub - 1) / 2) / sub
    coords_nm = ((np.arange(n) - n // 2)[:, None] + offsets).ravel() * px
    x_nm, y_nm = np.meshgrid(coords_nm - shift_px * px, coords_nm)
    r_nm = np.hypot(x_nm, y_nm)
    r_fine_nm = np.linspace(0.0, r_nm.max() + px, 20_000)
    profile = radial_psf(r_fine_nm, [defocus_um], WAVELENGTH_NM, na, ri)[0]
    pixel_means = np.interp(r_nm, r_fine_nm, profile).reshape(n, sub, n, sub).mean(axis=(1, 3))
    return pixel_means * px**2 / psf_plane_energy_nm2(WAVELENGTH_NM, na)


# --- Agreement with the exact PSF -----------------------------------------

@pytest.mark.parametrize("lattice_steps", [0, 1, 3, 8])
def test_bead_on_plane_with_focus_on_plane_equals_psf(lattice_steps):
    imager = WidefieldImager(SMALL, _single_bead(), focus_range_um=(-0.5, 1.5))
    z_focus_um = lattice_steps * SMALL.z_step_um
    psf = psf_3d(OIL_63X, WAVELENGTH_NM, SMALL.pixel_size_nm, [-z_focus_um], size_px=SMALL.internal_padded_size_px)[0]
    expected = psf[16:48, 16:48]
    in_focus_peak = _exact_bead_image(SMALL, 0.0, 0.0).max()
    np.testing.assert_allclose(imager.image_at(z_focus_um), expected, atol=1e-5 * in_focus_peak)


def test_focus_between_planes_matches_exact_psf():
    imager = WidefieldImager(SMALL, _single_bead(), focus_range_um=(-0.5, 1.5))
    peak = _exact_bead_image(SMALL, 0.0, 0.0).max()
    for z_focus_um in np.linspace(0.03, 1.0, 9):
        error = np.abs(imager.image_at(z_focus_um) - _exact_bead_image(SMALL, 0.0, -z_focus_um)).max()
        assert error < 0.015 * peak, f"focus {z_focus_um:.2f} µm: error {error / peak:.2%}"


@pytest.mark.parametrize("fraction", [0.25, 0.5])
def test_bead_between_planes_matches_exact_psf(fraction):
    z_bead_um = fraction * SMALL.z_step_um
    imager = WidefieldImager(SMALL, _single_bead(z_um=z_bead_um), focus_range_um=(-0.5, 1.5))
    peak = _exact_bead_image(SMALL, 0.0, 0.0).max()
    for k in (0, 2, 5):
        z_focus_um = k * SMALL.z_step_um
        exact = _exact_bead_image(SMALL, 0.0, z_bead_um - z_focus_um)
        assert np.abs(imager.image_at(z_focus_um) - exact).max() < 0.015 * peak


@pytest.mark.parametrize("setup", [SMALL, SMALL_10X], ids=["63x", "10x"])
@pytest.mark.parametrize("shift_px", [0.25, 0.5])
def test_bead_between_pixels_matches_exact_psf(setup, shift_px):
    """Exact Fourier-space placement (and, at 10x, internal sub-pixels):
    no extra blur or ripples from sub-pixel bead positions."""
    x_um = shift_px * setup.pixel_size_nm / 1000
    dof_um = 3 * setup.z_step_um
    imager = WidefieldImager(setup, _single_bead(x_um=x_um), focus_range_um=(-dof_um, dof_um))
    peak = _exact_bead_image(setup, 0.0, 0.0).max()
    for z_focus_um in (0.0, dof_um / 2):
        exact = _exact_bead_image(setup, shift_px, -z_focus_um)
        assert np.abs(imager.image_at(z_focus_um) - exact).max() < 0.01 * peak


# --- Lateral sampling -----------------------------------------------------

def test_subpixels_only_where_camera_undersamples():
    """10x pixels (650 nm) are 1.5x coarser than lambda/(4 NA) = 433 nm and get
    2 x 2 internal sub-pixels; the others are within the 20 % allowance."""
    chosen = {name: ImagingSetup(o, WAVELENGTH_NM).subpixels_per_axis for name, o in OBJECTIVES.items()}
    expected = {"10x / 0.30 Dry": 2, "40x / 0.75 Dry": 1, "63x / 1.40 Oil": 1, "100x / 1.45 Oil": 1}
    expected |= {"10x / 0.30 Dry Ph1": 2, "40x / 0.75 Dry Ph2": 1, "63x / 1.40 Oil Ph3": 1}  # same optics + ring
    # AxioObserver: the low-magnification lenses are all undersampled by 6.5 um camera pixels
    expected |= {name: 2 for name in OBJECTIVES if "WD" in name and OBJECTIVES[name].magnification <= 20}
    expected |= {"63x / 1.40 Oil, WD 0.19 mm": 1, "63x / 1.20 Water Corr, WD 0.28 mm": 1,
                 "100x / 1.40 Oil, WD 0.17 mm": 1}
    assert chosen == expected


@pytest.mark.parametrize("setup", [SMALL, SMALL_10X], ids=["63x", "10x"])
def test_centered_bead_is_centered_on_a_camera_pixel(setup):
    image = WidefieldImager(setup, _single_bead(), focus_range_um=(-0.1, 0.1)).image_at(0.0)
    c = setup.image_size_px // 2
    assert np.unravel_index(np.argmax(image), image.shape) == (c, c)
    np.testing.assert_allclose(image[c, c - 1], image[c, c + 1], rtol=1e-4)
    np.testing.assert_allclose(image[c - 1, c], image[c + 1, c], rtol=1e-4)


@pytest.mark.parametrize("setup", [SMALL, SMALL_10X], ids=["63x", "10x"])
def test_interpolation_ripples_are_negligible(setup):
    """Images are kept linear (no clipping); negative ripples stay < 0.5 % of the max."""
    imager = WidefieldImager(setup, bead_slide(12, setup.image_size_px * setup.pixel_size_nm / 1000, seed=0))
    low_um, high_um = imager.focus_range_um
    for z_um in np.linspace(low_um, high_um, 9):
        image = imager.image_at(z_um)
        assert image.min() > -0.005 * image.max()


# --- Physical invariants --------------------------------------------------

def test_light_from_a_bead_is_conserved_through_focus():
    setup = ImagingSetup(OIL_63X, WAVELENGTH_NM, image_size_px=96, padding_px=16)
    imager = WidefieldImager(setup, _single_bead(fluorophores=500.0), focus_range_um=(-1.0, 1.0))
    totals = [imager.image_at(z).sum() for z in (-1.0, -0.4, 0.0, 0.25, 1.0)]
    np.testing.assert_allclose(totals, 500.0, rtol=0.02)


def test_images_are_linear_and_superpose():
    a = Specimen("a", beads=(Bead((0.2, 0.1, 0.3), 100.0),))
    b = Specimen("b", ellipsoids=(Ellipsoid((-0.3, 0.2, 0.5), (0.8, 0.6, 0.4), 50.0),))
    both = Specimen("ab", beads=a.beads, ellipsoids=b.ellipsoids)
    focus_range_um = (-1.0, 2.0)
    images = [WidefieldImager(SMALL, s, focus_range_um).image_at(0.42) for s in (a, b, both)]
    np.testing.assert_allclose(images[2], images[0] + images[1], atol=1e-4 * images[2].max())


def test_uniform_sheet_looks_equally_bright_at_every_focus():
    """Widefield has no optical sectioning: a uniform fluorescent layer gives
    the same mean intensity whatever the focus, only the detail changes."""
    p = SMALL.internal_padded_size_px
    pixel_um = SMALL.pixel_size_nm / 1000
    beads = tuple(
        Bead(((i - p // 2) * pixel_um, (j - p // 2) * pixel_um, 0.0), 1.0)
        for i in range(p) for j in range(p)
    )
    imager = WidefieldImager(SMALL, Specimen("sheet", beads=beads), focus_range_um=(-1.0, 1.0))
    means = [imager.image_at(z).mean() for z in (-1.0, -0.5, 0.0, 0.3, 1.0)]
    np.testing.assert_allclose(means, means[2], rtol=0.02)


def test_out_of_focus_light_makes_thick_samples_hazy():
    """Focusing above a fluorescent blob lowers its peak much faster than its
    total light: the light is still there, spread out as haze."""
    setup = ImagingSetup(OIL_63X, WAVELENGTH_NM, image_size_px=96, padding_px=32)
    blob = Specimen("blob", ellipsoids=(Ellipsoid((0.0, 0.0, 1.0), (1.0, 1.0, 1.0), 100.0),))
    imager = WidefieldImager(setup, blob)
    in_focus, above = imager.image_at(1.0), imager.image_at(3.5)
    assert above.max() < 0.35 * in_focus.max()
    assert above.sum() > 0.9 * in_focus.sum()


def test_padding_brings_in_blur_from_outside_the_field_of_view():
    outside_um = (SMALL.image_size_px // 2 + 8) * SMALL.pixel_size_nm / 1000
    specimen = _single_bead(x_um=outside_um, fluorophores=1000.0)
    with_padding = WidefieldImager(SMALL, specimen, focus_range_um=(-1.0, 1.0)).image_at(1.0)
    no_padding_setup = ImagingSetup(OIL_63X, WAVELENGTH_NM, image_size_px=32, padding_px=0)
    without = WidefieldImager(no_padding_setup, specimen, focus_range_um=(-1.0, 1.0)).image_at(1.0)
    assert with_padding.sum() > 1.0
    assert without.sum() == 0.0


def test_image_shape_and_dtype():
    image = WidefieldImager(SMALL, cultured_cell(seed=0), focus_range_um=(0.0, 1.0)).image_at(0.5)
    assert image.dtype == np.float32
    assert image.shape == (32, 32)


def test_focus_outside_range_is_rejected():
    imager = WidefieldImager(SMALL, _single_bead(), focus_range_um=(-0.5, 0.5))
    with pytest.raises(ValueError, match="outside range"):
        imager.image_at(2.0)


def test_returning_to_a_focus_position_reuses_cached_planes():
    imager = WidefieldImager(SMALL, _single_bead(), focus_range_um=(-0.5, 0.5))
    imager.image_at(0.1)
    cached = len(imager._image_cache)
    imager.image_at(0.1)
    assert len(imager._image_cache) == cached


def test_dense_beads_are_rasterized_and_still_conserve_light():
    """Above EXACT_BEAD_LIMIT beads, the fast path is used; light is still conserved."""
    setup = ImagingSetup(OIL_63X, WAVELENGTH_NM, image_size_px=64, padding_px=16)
    half_um = 20 * setup.pixel_size_nm / 1000
    rng = np.random.default_rng(0)
    beads = tuple(Bead((float(x), float(y), 0.0), 1.0)
                  for x, y in rng.uniform(-half_um, half_um, size=(EXACT_BEAD_LIMIT + 50, 2)))
    image = WidefieldImager(setup, Specimen("dense", beads=beads), focus_range_um=(-0.3, 0.3)).image_at(0.0)
    assert image.sum() == pytest.approx(len(beads), rel=0.02)


# --- Prefetching and caching ----------------------------------------------

def test_prefetch_fills_nearest_focus_positions_first():
    imager = WidefieldImager(SMALL, _single_bead(), focus_range_um=(-1.0, 1.0))
    assert imager.prefetch(near_um=0.5, max_planes=3) == 3
    dz_um = SMALL.z_step_um
    cached_um = sorted(k * dz_um for k in imager._image_cache)
    assert all(abs(z - 0.5) <= 1.5 * dz_um for z in cached_um)


def test_prefetch_until_done_then_images_are_unchanged():
    imager = WidefieldImager(SMALL, _single_bead(), focus_range_um=(-0.5, 0.5))
    before = imager.image_at(0.21).copy()
    while imager.prefetch(near_um=0.0, max_planes=4):
        pass
    assert imager.fully_prefetched
    assert imager.prefetch(near_um=0.0) == 0
    np.testing.assert_array_equal(imager.image_at(0.21), before)


def test_cache_returns_same_imager_when_switching_back():
    cache = ImagerCache()
    specimen = _single_bead()
    oil = cache.get(SMALL, specimen, (-0.5, 0.5))
    cache.get(SMALL_10X, specimen, (-5.0, 5.0))
    assert cache.get(SMALL, specimen, (-0.5, 0.5)) is oil
    assert len(cache) == 2


def test_cache_drops_least_recently_used_imager_over_budget():
    cache = ImagerCache(memory_budget_mb=0.0)  # every extra imager exceeds the budget
    specimen = _single_bead()
    cache.get(SMALL, specimen, (-0.5, 0.5))
    current = cache.get(SMALL_10X, specimen, (-5.0, 5.0))
    assert len(cache) == 1  # the current imager is always kept
    assert cache.get(SMALL_10X, specimen, (-5.0, 5.0)) is current


# --- Performance ----------------------------------------------------------

@pytest.fixture(scope="module")
def full_size_63x_imager():
    return WidefieldImager(ImagingSetup(OIL_63X, WAVELENGTH_NM), cell_culture(seed=1))


def test_focus_drag_step_is_under_100_ms_at_full_size(full_size_63x_imager):
    """Dragging the focus slider by one plane at 63x, 512 x 512 (native Python;
    the browser is slower and is measured separately in Phase 6)."""
    imager = full_size_63x_imager
    dz_um = imager.setup.z_step_um
    imager.image_at(3.0 + 0.3 * dz_um)  # first visit fills the neighboring planes
    durations_s = []
    for step in range(1, 6):
        start = time.perf_counter()
        imager.image_at(3.0 + (step + 0.3) * dz_um)
        durations_s.append(time.perf_counter() - start)
    assert np.median(durations_s) < 0.100


# --- Stage movement --------------------------------------------------------

def test_moving_the_stage_shifts_the_image_and_shares_otfs():
    """Shift invariance: moving the stage by whole pixels shifts the image the opposite way."""
    from microscope_sim.imager_cache import ImagerCache
    setup = ImagingSetup(OBJECTIVES["40x / 0.75 Dry"], 520.0, image_size_px=128, padding_px=32)
    cell = cultured_cell(seed=1)
    cache = ImagerCache()
    centered = cache.get(setup, cell, (1.0, 2.0))
    shift_px = 10
    moved = cache.get(setup, cell, (1.0, 2.0), stage_xy_um=(shift_px * setup.pixel_size_nm / 1000, 0.0))
    assert moved.otfs is centered.otfs and len(cache) == 2
    a, b = centered.image_at(1.5), moved.image_at(1.5)
    np.testing.assert_allclose(b[:, : -shift_px - 20], a[:, shift_px : -20], rtol=0.02, atol=0.02 * a.max())
    assert cache.memory_mb < centered.cache_memory_mb + moved.cache_memory_mb  # OTFs counted once


# --- Shared, wavelength-scaled optics and focus-first computation ---------

def test_dyes_sharing_one_diffraction_integral_get_the_same_otfs():
    """The PSF scales exactly with wavelength, so a table computed once for
    several dyes gives the same OTFs as computing each dye on its own."""
    from microscope_sim.imaging import OtfBuilder, ProfileBuilder, otf_defocus_um
    specimen = _single_bead(z_um=0.5)
    setups = [ImagingSetup(OIL_63X, nm, image_size_px=32, padding_px=16) for nm in (461.0, 520.0, 610.0)]
    defocus = [otf_defocus_um(s, specimen, (-0.5, 1.5)) for s in setups]
    shared = ProfileBuilder(list(zip(setups, defocus)))
    for setup, dz in zip(setups, defocus):
        alone, together = OtfBuilder(setup, dz), OtfBuilder(setup, dz, shared)
        alone.advance(), together.advance()
        np.testing.assert_allclose(together.otfs, alone.otfs, atol=2e-3 * np.abs(alone.otfs).max())


def test_otfs_for_the_current_focus_come_first():
    """The image at the current focus is exact before the remaining OTFs are done,
    and equals the image from complete optics."""
    from microscope_sim.imaging import OtfBuilder, otf_defocus_um, otf_window
    specimen, focus_range = _single_bead(z_um=0.5), (-3.0, 6.0)
    builder = OtfBuilder(SMALL, otf_defocus_um(SMALL, specimen, focus_range))
    window = otf_window(SMALL, specimen, focus_range, 0.4)
    builder.advance(wanted=window, only_wanted=True)
    assert builder.window_ready(window) and not builder.done
    partial = WidefieldImager(SMALL, specimen, focus_range, otfs=builder.otfs, otf_ready=builder.ready)
    assert partial.can_image_at(0.4) and not partial.can_image_at(5.5)
    with pytest.raises(RuntimeError):
        partial.image_at(5.5)
    complete = WidefieldImager(SMALL, specimen, focus_range)
    np.testing.assert_allclose(partial.image_at(0.4), complete.image_at(0.4), atol=1e-6)


def test_added_changes_image_like_a_specimen_that_contains_them():
    """Image is linear in the specimen: base + set_changes(cloud) == imaging base and cloud together."""
    base = Specimen("base", ellipsoids=(Ellipsoid((0.3, -0.2, 0.5), (0.8, 0.6, 0.4), 500.0),))
    rng = np.random.default_rng(2)
    cloud = PointCloud(np.column_stack((rng.uniform(-1, 1, (40, 2)), rng.uniform(0.2, 0.8, 40))),
                       rng.uniform(-50, 100, 40), "EGFP")
    stage_um = (0.4, -0.3)
    combined = Specimen("both", ellipsoids=base.ellipsoids, clouds=(cloud,))
    expected = WidefieldImager(SMALL, combined, (-0.5, 1.5), stage_um).image_at(0.5)
    imager = WidefieldImager(SMALL, base, (-0.5, 1.5), stage_um)
    plain = imager.image_at(0.5)
    imager.set_changes(cloud)
    np.testing.assert_allclose(imager.image_at(0.5), expected, atol=1e-3 * np.abs(expected).max())
    imager.set_changes(None)  # removing the changes restores the plain image
    np.testing.assert_allclose(imager.image_at(0.5), plain, atol=1e-3 * np.abs(plain).max())


def test_a_z_symmetric_psf_stores_each_defocus_distance_once():
    """Without an immersion mismatch the PSF at -dz equals the one at +dz: the table holds each
    |dz| once (up to half the memory) and gives exactly the OTFs of the full table."""
    from microscope_sim.imaging import OtfBuilder, otf_defocus_um
    dz = otf_defocus_um(SMALL, _single_bead(z_um=0.5), (-3.0, 6.0))
    full, mirrored = OtfBuilder(SMALL, dz, mirrored=False), OtfBuilder(SMALL, dz)
    full.advance(), mirrored.advance()
    steps = np.rint(np.abs(dz) / SMALL.z_step_um).astype(np.intp)
    assert mirrored.otfs.shape[0] == steps.max() + 1 < full.otfs.shape[0]  # here 45 of 75 planes
    np.testing.assert_allclose(mirrored.otfs[steps], full.otfs, atol=1e-6)


@pytest.mark.parametrize("lens_medium, symmetric", [(None, True), (WATER, False)])
def test_defocus_blur_is_the_same_above_and_below_focus_only_without_aberration(lens_medium, symmetric):
    """A bead looks the same 1 um above and below focus with the right immersion; with water
    under an oil lens (spherical aberration) it does not, and every signed defocus is stored."""
    from dataclasses import replace
    from microscope_sim.imaging import otf_defocus_um
    setup = replace(SMALL, lens_medium=lens_medium)
    z_step_um = setup.z_step_um
    specimen = _single_bead(z_um=10 * z_step_um)
    imager = WidefieldImager(setup, specimen, (-3.0, 6.0))
    above, below = (imager.image_at((10 + m) * z_step_um) for m in (7, -7))
    assert np.allclose(above, below, rtol=1e-4, atol=1e-6 * above.max()) == symmetric
    full = otf_defocus_um(setup, specimen, (-3.0, 6.0)).size
    assert (imager.otfs.shape[0] < full) == symmetric


@pytest.mark.parametrize("objective_name", ["10x / 0.30 Dry", "40x / 0.75 Dry", "63x / 1.40 Oil", "100x / 1.45 Oil"])
def test_quick_preview_of_an_in_focus_bead_does_not_ring(objective_name):
    """The preview (coarse pixels, Gaussian PSF) draws beads on the grid and samples its PSF at
    pixel centers: no negative ringing (the dotted crosses through in-focus vesicles) and the
    bead's light is the same as in the exact image."""
    from microscope_sim.imaging import gaussian_otfs, otf_defocus_um, otf_table_defocus_um, preview_setup
    setup = ImagingSetup(OBJECTIVES[objective_name], WAVELENGTH_NM, image_size_px=64, padding_px=16)
    quick = preview_setup(setup)
    specimen = _single_bead(x_um=0.37 * quick.pixel_size_nm / 1000.0)  # off a pixel center
    otfs = gaussian_otfs(quick, otf_table_defocus_um(quick, otf_defocus_um(quick, specimen, (-1.0, 1.0))), sampled=True)
    preview = WidefieldImager(quick, specimen, (-1.0, 1.0), otfs=otfs).image_at(0.0)  # as VirtualMicroscope builds it
    assert preview.min() >= -1e-5 * preview.max()
    exact = WidefieldImager(setup, specimen, (-1.0, 1.0)).image_at(0.0)
    assert preview.sum() == pytest.approx(exact.sum(), rel=0.03)
