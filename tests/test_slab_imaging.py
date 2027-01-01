"""Tests of the thick-specimen engine (exact near slab + coarse far haze) against the exact imager."""

import time

import numpy as np
import pytest
from scipy.special import j0

from microscope_sim.imaging import ImagingSetup, WidefieldImager
from microscope_sim.presets import OBJECTIVES
from microscope_sim.slab_imaging import (
    GEOMETRIC_RINGING, GEOMETRIC_WAVES, SlabImager, _diffraction_transfer, _diffraction_transfers,
    _geometric_transfer, _pack, _unpack, defocus_waves, focus_weights, haze_transfer, plan_slab, tan_max,
)
from microscope_sim.sampling import cubic_weights, linear_weights
from microscope_sim.specimens import Bead, Ellipsoid, PointCloud, Specimen, rasterize


def _phantom(setup, thickness_um, seed=0, n_points=40_000, n_ellipsoids=300, n_beads=0):
    """Tissue-like test block filling the padded field: points, small compartments, a few beads."""
    rng = np.random.default_rng(seed)
    half_um = setup.internal_padded_size_px * setup.internal_pixel_size_nm / 2000.0
    xy_um = rng.uniform(-half_um, half_um, (n_points, 2))
    points = PointCloud(np.column_stack((xy_um, rng.uniform(0.3, thickness_um - 0.3, n_points))),
                        rng.uniform(300, 3000, n_points), "EGFP")
    ellipsoids = tuple(
        Ellipsoid((float(x), float(y), float(z)), (2.0, 1.5, 1.0), 1500.0, float(a), label="EGFP")
        for x, y, z, a in zip(*rng.uniform(-half_um, half_um, (2, n_ellipsoids)),
                              rng.uniform(1.5, thickness_um - 1.5, n_ellipsoids), rng.uniform(0, 180, n_ellipsoids)))
    beads = tuple(Bead((float(x), float(y), float(z)), 20_000.0) for x, y, z in
                  zip(*rng.uniform(-half_um / 2, half_um / 2, (2, n_beads)), rng.uniform(1, thickness_um - 1, n_beads)))
    return Specimen("phantom", beads=beads, ellipsoids=ellipsoids, clouds=(points,))


# (objective, wavelength, image px, thickness um). The exact imager drops blur that
# leaves its grid, so the blocks are thin enough for most of it to stay on the grid.
CASES = [("63x / 1.40 Oil", 520.0, 512, 12.0), ("40x / 0.75 Dry", 520.0, 256, 24.0),
         ("100x / 1.45 Oil", 670.0, 512, 10.0), ("10x / 0.30 Dry", 520.0, 256, 150.0)]


@pytest.fixture(scope="module", params=CASES, ids=[c[0].split()[0] for c in CASES])
def pair(request):
    """(setup, exact images, slab images) at every focus lattice position through the block."""
    name, wavelength_nm, size_px, thickness_um = request.param
    setup = ImagingSetup(OBJECTIVES[name], wavelength_nm, image_size_px=size_px)
    specimen = _phantom(setup, thickness_um, n_beads=40 if name.startswith("63x") else 0)
    focus_range_um = (0.0, thickness_um)
    exact = WidefieldImager(setup, specimen, focus_range_um=focus_range_um)
    slab = SlabImager(setup, specimen, plan_slab(setup, thickness_um, exact_limit_mb=0.0), focus_range_um=focus_range_um)
    lattice = np.arange(0, int(thickness_um / setup.z_step_um) + 1)
    return (setup, np.array([exact.image_at(k * setup.z_step_um) for k in lattice]),
            np.array([slab.image_at(k * setup.z_step_um) for k in lattice]))


def test_thin_specimens_keep_the_exact_engine():
    setup = ImagingSetup(OBJECTIVES["63x / 1.40 Oil"], 520.0)
    assert plan_slab(setup, 12.0) is None  # a cell monolayer: the exact imager is affordable
    assert plan_slab(setup, 4.0, exact_limit_mb=0.0) is None  # no room for a slab inside the specimen
    plan = plan_slab(setup, 150.0)
    assert plan is not None and 1.0 < plan.half_width_um < 4.0


def test_slab_images_match_the_exact_imager(pair):
    """Same image to < 2 % of the peak anywhere. Apart from a uniform offset (the exact
    imager loses up to ~1 % of the light whose blur leaves its grid; the slab keeps it),
    the images agree to < 0.5 % on average."""
    setup, exact, slab = pair
    peak, mean = exact.max(axis=(1, 2)), exact.mean(axis=(1, 2))
    difference = slab - exact
    offset = difference.mean(axis=(1, 2), keepdims=True)
    assert np.max(np.abs(difference).max(axis=(1, 2)) / peak) < 0.02
    assert np.all((offset.ravel() > -0.002 * mean) & (offset.ravel() < 0.015 * mean))  # slab never loses light
    assert np.max(np.abs(difference - offset).mean(axis=(1, 2)) / mean) < 0.005


def test_focus_changes_smoothly_across_the_hand_over(pair):
    """Each focus step changes the slab image exactly as much as the exact one: no jumps
    where planes move from the near slab to the haze."""
    _, exact, slab = pair
    steps_exact, steps_slab = np.diff(exact, axis=0), np.diff(slab, axis=0)
    assert np.max(np.abs(steps_slab - steps_exact).max(axis=(1, 2)) / exact[1:].max(axis=(1, 2))) < 0.01


def test_every_plane_is_counted_once_and_no_light_is_lost():
    """Zero frequency of the image spectrum (= total light) equals the dye content on the grid:
    near weight + haze weight = 1 for every plane, the coarse grid covers exactly the fine
    grid's area, haze OTFs pass all light and exact OTFs > 99.5 %."""
    setup = ImagingSetup(OBJECTIVES["63x / 1.40 Oil"], 520.0, image_size_px=128, padding_px=32)
    specimen = _phantom(setup, 30.0, n_points=5000, n_ellipsoids=0)
    imager = SlabImager(setup, specimen, plan_slab(setup, 30.0, exact_limit_mb=0.0), focus_range_um=(0.0, 30.0))
    total = rasterize(specimen, setup.internal_pixel_size_nm, setup.internal_padded_size_px, imager.z_planes_um).sum()
    for z_focus_um in (0.0, 7.3, 15.0, 29.0):
        k = int(round(z_focus_um / setup.z_step_um))
        light = imager._near_part(k)[0, 0].real + imager._haze_part(k)[0, 0].real
        assert light == pytest.approx(total, rel=5e-3)
    assert np.allclose(imager._haze_otfs[:, 0, 0], 1.0, atol=1e-4)


def test_image_is_linear_in_the_specimen():
    setup = ImagingSetup(OBJECTIVES["40x / 0.75 Dry"], 520.0, image_size_px=128, padding_px=32)
    a, b = _phantom(setup, 30.0, seed=1, n_points=3000), _phantom(setup, 30.0, seed=2, n_points=3000)
    both = Specimen("a+b", ellipsoids=a.ellipsoids + b.ellipsoids, clouds=a.clouds + b.clouds)
    plan = plan_slab(setup, 30.0, exact_limit_mb=0.0)
    images = [SlabImager(setup, s, plan, focus_range_um=(0.0, 30.0)).image_at(12.3) for s in (a, b, both)]
    assert np.abs(images[2] - images[0] - images[1]).max() < 1e-4 * images[2].max()


@pytest.mark.parametrize("name", ["63x / 1.40 Oil", "40x / 0.75 Dry"])
def test_geometric_haze_otf_agrees_with_diffraction_where_it_takes_over(name):
    """From GEOMETRIC_WAVES of defocus on, the cheap geometric OTF is within 2 % of the exact one."""
    setup = ImagingSetup(OBJECTIVES[name], 520.0)
    defocus_um = GEOMETRIC_WAVES / defocus_waves(setup, 1.0)
    f_per_um = np.linspace(0.0, 1.0, 200)
    geometric = _geometric_transfer(setup, f_per_um, defocus_um)
    assert np.abs(geometric - _diffraction_transfer(setup, f_per_um, defocus_um)).max() < 0.02
    assert haze_transfer(setup, np.array([0.0]), 3 * defocus_um)[0] == pytest.approx(1.0, abs=1e-6)


def test_diffraction_haze_nodes_together_equal_one_by_one():
    """#153 step 3: the haze nodes of the diffraction regime share one integral; each PSF still ends at
    its own reach, so every node's OTF is as computed alone (the finer pupil sampling the largest
    defocus needs changes it far below the camera noise)."""
    setup = ImagingSetup(OBJECTIVES["63x / 1.40 Oil"], 520.0)
    defocus_um = np.geomspace(0.5, 0.9, 8) * GEOMETRIC_WAVES / defocus_waves(setup, 1.0)
    f_per_um = np.linspace(0.0, 2.5, 256)
    together = _diffraction_transfers(setup, f_per_um, defocus_um)
    alone = np.array([_diffraction_transfer(setup, f_per_um, d) for d in defocus_um])
    assert np.abs(together - alone).max() < 1e-5


@pytest.mark.parametrize("name", ["10x / 0.30 Dry", "40x / 0.75 Dry", "63x / 1.40 Oil"])
def test_geometric_haze_otf_leaves_out_only_faint_ringing(name):
    """#153 step 3: beyond f |dz| where only the pupil edge's ringing is left the geometric OTF is 0;
    against the full integral it is off by at most ~GEOMETRIC_RINGING (invisible)."""
    setup = ImagingSetup(OBJECTIVES[name], 520.0)
    u_max = tan_max(setup)
    f_per_um, defocus_um = np.linspace(0.0, 1.0, 256), 2000.0
    samples = int(64 + 8 * f_per_um.max() * defocus_um * u_max)
    u = (np.arange(samples) + 0.5) * (u_max / samples)
    weight = u / (1 + u**2) ** 2
    full = j0(2 * np.pi * np.multiply.outer(f_per_um * defocus_um, u)) @ weight / weight.sum()
    cut = _geometric_transfer(setup, f_per_um, defocus_um)
    assert (cut == 0).any()  # the ringing is left out here
    assert np.abs(cut - full).max() < 3 * GEOMETRIC_RINGING


def test_thick_block_is_fast_and_small(time_limit_s):
    """150 um of tissue at 63x: setup in seconds, a focus step in < 0.3 s, ~125 MB per dye
    (an exact imager would need ~3.5 GB)."""
    setup = ImagingSetup(OBJECTIVES["63x / 1.40 Oil"], 520.0)
    specimen = _phantom(setup, 150.0, n_points=100_000, n_ellipsoids=0)
    start = time.perf_counter()
    imager = SlabImager(setup, specimen, plan_slab(setup, 150.0), focus_range_um=(0.0, 150.0))
    imager.image_at(75.0)
    setup_s = time.perf_counter() - start
    start = time.perf_counter()
    imager.image_at(75.0 + setup.z_step_um)
    assert time.perf_counter() - start < time_limit_s(0.3)
    assert setup_s < time_limit_s(8.0)
    assert imager.memory_mb < 150.0


def test_stored_plane_spectra_keep_every_frequency_to_half_float_precision():
    """Plane spectra are stored as float16 scaled per plane: every frequency, large or small,
    keeps its value to < 1e-3 (relative), across a dynamic range of 1e8."""
    rng = np.random.default_rng(3)
    magnitude = 10.0 ** rng.uniform(-4, 4, (3, 64, 33))
    spectra = (magnitude * np.exp(2j * np.pi * rng.random((3, 64, 33)))).astype(np.complex64)
    packed, scales = _pack(spectra * np.array([1.0, 1e6, 1e-6], dtype=np.float32)[:, None, None])
    restored = _unpack(packed, scales / np.array([1.0, 1e6, 1e-6]))
    assert np.abs(restored - spectra).max(axis=(1, 2)).max() < 1e-3 * 1e4
    assert np.all(np.abs(restored - spectra) <= 1e-3 * np.abs(spectra) + 1e-12 * 1e4)


def test_focusing_through_a_deep_block_draws_each_plane_chunk_only_a_few_times(monkeypatch):
    """U14/U15: as the focus approaches a chunk of planes it needs a wider band of their spectra, and
    redrawing them is the slow part (~10 redraws per chunk at 63x, 60-80 um deep). Widened chunks are
    drawn CHUNK_BAND_GROWTH times wider, so each is drawn a few times only; the images stay the same."""
    setup = ImagingSetup(OBJECTIVES["63x / 1.40 Oil"], 520.0, image_size_px=128, padding_px=32)
    specimen = _phantom(setup, 60.0, n_points=5000, n_ellipsoids=0)
    plan = plan_slab(setup, 60.0, exact_limit_mb=0.0)
    walker = SlabImager(setup, specimen, plan, focus_range_um=(0.0, 60.0))
    fresh = SlabImager(setup, specimen, plan, focus_range_um=(0.0, 60.0))
    draws: dict[int, int] = {}
    real_chunk = SlabImager._chunk

    def counting_chunk(self, index, band):
        if self is walker and not (index in self._chunks and self._chunks[index][0] >= band):
            draws[index] = draws.get(index, 0) + 1
        return real_chunk(self, index, band)

    monkeypatch.setattr(SlabImager, "_chunk", counting_chunk)
    for z_um in np.arange(0.0, 30.01, 1.0):
        walker.image_at(z_um)
    assert max(draws.values()) <= 3  # 8 when each chunk was redrawn just as wide as needed
    assert np.array_equal(walker.image_at(30.0), fresh.image_at(30.0))


def test_tissue_frames_blend_two_focus_images_and_point_sources_four():
    """Tissue: a frame between two focus lattice positions is their linear blend (2 images: faster focusing
    and stacks); with beads or point clouds the cubic blend of 4 (a point near focus changes too steeply)."""
    setup = ImagingSetup(OBJECTIVES["40x / 0.75 Dry"], 520.0, image_size_px=128, padding_px=32)
    tissue = Specimen("tissue", ellipsoids=_phantom(setup, 30.0, n_points=0).ellipsoids)
    imager = SlabImager(setup, tissue, plan_slab(setup, 30.0, exact_limit_mb=0.0), focus_range_um=(0.0, 30.0))
    k = int(12.3 // setup.z_step_um)
    t = 12.3 / setup.z_step_um - k
    blend = (1 - t) * imager._image_at_lattice(k) + t * imager._image_at_lattice(k + 1)
    np.testing.assert_allclose(imager.image_at(12.3), blend, rtol=0, atol=1e-5 * blend.max())
    assert focus_weights(tissue) is linear_weights
    assert focus_weights(_phantom(setup, 30.0, n_points=10, n_ellipsoids=0)) is cubic_weights
    assert focus_weights(Specimen("beads", beads=(Bead((0.0, 0.0, 5.0), 1000.0),))) is cubic_weights


def test_only_tissue_gets_the_looser_band_cut_and_coarse_near_chunks():
    """U14: deep views of tissue cut near planes at TISSUE_BAND_CONTRAST and draw narrow chunks on coarser
    grids (faster, <= 0.2 % of the peak); specimens with beads or point clouds keep BAND_CONTRAST and the
    fine grid (at the looser cut faint beads lost ~25 % of their peak)."""
    from microscope_sim import slab_imaging
    from microscope_sim.microscope import VirtualMicroscope, SPECIMEN_FACTORIES
    m = VirtualMicroscope(seed=0)
    for name in SPECIMEN_FACTORIES:
        for label in m.specimen(name).labels:
            specimen = m.dye_specimen(name, label)
            expected = (slab_imaging.BAND_CONTRAST if specimen.beads or specimen.clouds
                        else slab_imaging.TISSUE_BAND_CONTRAST)
            assert slab_imaging.band_contrast(specimen) == expected
    assert slab_imaging.TISSUE_BAND_CONTRAST > slab_imaging.BAND_CONTRAST
    tissue = [n for n in SPECIMEN_FACTORIES if n.startswith(("C. elegans", "Zebrafish", "Arabidopsis"))]
    assert len(tissue) == 3 and all(slab_imaging.band_contrast(m.dye_specimen(n, l)) == slab_imaging.TISSUE_BAND_CONTRAST
                                    for n in tissue for l in m.specimen(n).labels)
    block = next(n for n in SPECIMEN_FACTORIES if n.startswith("Thick bead block"))
    assert all(slab_imaging.band_contrast(m.dye_specimen(block, l)) == slab_imaging.BAND_CONTRAST
               for l in m.specimen(block).labels)
