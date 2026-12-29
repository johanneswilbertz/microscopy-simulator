"""Tests of procedural specimens and their rasterization onto voxel grids."""

from dataclasses import dataclass

import numpy as np
import pytest

from microscope_sim.specimens import (
    Bead, Ellipsoid, PointCloud, Specimen, bead_slide, bead_spectrum, rasterize,
)
from microscope_sim.blobs import Blob
from microscope_sim.cells import (
    DAPI_PER_2N, MITO_POINT_SPACING_UM, MITO_TUBULE_UM_PER_UM2, cell_culture, cultured_cell, live_cell_culture,
)

PIXEL_63X_NM = 6500.0 / 63.0
PIXEL_10X_NM = 650.0


def _planes(z_low_um, z_high_um, dz_um):
    return np.arange(np.floor(z_low_um / dz_um) - 2, np.ceil(z_high_um / dz_um) + 3) * dz_um


# --- Ellipsoids -----------------------------------------------------------

@pytest.mark.parametrize("pixel_nm, dz_um", [(PIXEL_63X_NM, 0.14), (PIXEL_10X_NM, 2.82)])
def test_ellipsoid_fluorophores_conserved(pixel_nm, dz_um):
    """Total content matches density x (4/3) pi a b c on fine and coarse grids."""
    nucleus = Ellipsoid((0.3, -0.2, 3.0), (5.0, 4.0, 2.2), fluorophores_per_um3=200.0)
    size_px = int(14_000 / pixel_nm) + 8
    volume = rasterize(Specimen("n", ellipsoids=(nucleus,)), pixel_nm, size_px, _planes(0.8, 5.2, dz_um))
    assert volume.sum(dtype=np.float64) == pytest.approx(nucleus.total_fluorophores, rel=0.03)


def test_ellipsoid_centroid_preserved():
    ellipsoid = Ellipsoid((1.23, -0.71, 2.9), (2.0, 1.5, 1.0), fluorophores_per_um3=100.0)
    z_planes_um = _planes(1.9, 3.9, 0.14)
    volume = rasterize(Specimen("e", ellipsoids=(ellipsoid,)), PIXEL_63X_NM, 64, z_planes_um).astype(float)
    coords_um = (np.arange(64) - 32) * PIXEL_63X_NM / 1000
    total = volume.sum()
    centroid_um = (
        (volume.sum(axis=(0, 1)) * coords_um).sum() / total,
        (volume.sum(axis=(0, 2)) * coords_um).sum() / total,
        (volume.sum(axis=(1, 2)) * z_planes_um).sum() / total,
    )
    np.testing.assert_allclose(centroid_um, ellipsoid.center_um, atol=0.02)


def test_rotated_ellipsoid_conserved_and_oriented():
    """A cell rotated by 30 degrees keeps its content, and its long axis points at 30 degrees."""
    cell = Ellipsoid((0.0, 0.0, 1.0), (6.0, 2.0, 1.0), fluorophores_per_um3=50.0, angle_deg=30.0)
    volume = rasterize(Specimen("r", ellipsoids=(cell,)), PIXEL_63X_NM, 160, _planes(0, 2, 0.14))
    assert volume.sum(dtype=np.float64) == pytest.approx(cell.total_fluorophores, rel=0.02)
    image = volume.sum(axis=0).astype(float)
    coords = (np.arange(160) - 80) * PIXEL_63X_NM / 1000
    x, y = np.meshgrid(coords, coords)
    cov_xx, cov_yy, cov_xy = [(image * q).sum() / image.sum() for q in (x * x, y * y, x * y)]
    long_axis_deg = np.degrees(0.5 * np.arctan2(2 * cov_xy, cov_xx - cov_yy))
    assert long_axis_deg == pytest.approx(30.0, abs=1.0)


def test_dome_has_flat_base_and_half_the_content():
    dome = Ellipsoid((0.0, 0.0, 0.0), (3.0, 2.0, 1.5), 100.0, upper_half_only=True)
    assert dome.z_extent_um == (0.0, 1.5)
    assert dome.total_fluorophores == pytest.approx(100.0 * 2 / 3 * np.pi * 3.0 * 2.0 * 1.5)
    z_planes_um = _planes(0.0, 1.5, 0.14)
    volume = rasterize(Specimen("d", ellipsoids=(dome,)), PIXEL_63X_NM, 72, z_planes_um)
    assert volume.sum(dtype=np.float64) == pytest.approx(dome.total_fluorophores, rel=0.02)
    profile = volume.sum(axis=(1, 2))
    assert profile[z_planes_um < -0.3].sum() < 0.01 * profile.sum()  # nothing below the glass


def test_objects_outside_the_grid_cost_nothing():
    far = Ellipsoid((500.0, 0.0, 1.0), (14.0, 9.0, 3.0), 20.0)
    volume = rasterize(Specimen("far", ellipsoids=(far,)), PIXEL_63X_NM, 64, _planes(0, 2, 0.14))
    assert volume.sum() == 0.0


# --- Beads ----------------------------------------------------------------

def test_bead_amount_and_subpixel_centroid_preserved():
    bead = Bead((0.0371, -0.0522, 0.33), fluorophores=1234.0)
    z_planes_um = _planes(0.0, 0.5, 0.14)
    volume = rasterize(Specimen("b", beads=(bead,)), PIXEL_63X_NM, 16, z_planes_um).astype(float)
    assert volume.sum() == pytest.approx(1234.0, rel=1e-6)
    coords_um = (np.arange(16) - 8) * PIXEL_63X_NM / 1000
    x_um = (volume.sum(axis=(0, 1)) * coords_um).sum() / volume.sum()
    y_um = (volume.sum(axis=(0, 2)) * coords_um).sum() / volume.sum()
    z_um = (volume.sum(axis=(1, 2)) * z_planes_um).sum() / volume.sum()
    np.testing.assert_allclose((x_um, y_um, z_um), bead.position_um, atol=1e-6)


def test_linear_z_beads_are_never_negative_and_keep_amount_and_centroid():
    """Previews share beads between the two nearest planes: no negative cubic lobes."""
    bead = Bead((0.0371, -0.0522, 0.33), fluorophores=1234.0)
    z_planes_um = _planes(0.0, 0.8, 0.28)
    cubic = rasterize(Specimen("b", beads=(bead,)), PIXEL_63X_NM, 16, z_planes_um).astype(float)
    linear = rasterize(Specimen("b", beads=(bead,)), PIXEL_63X_NM, 16, z_planes_um, linear_z_beads=True).astype(float)
    assert cubic.min() < 0.0 <= linear.min()
    assert linear.sum() == pytest.approx(1234.0, rel=1e-6)
    z_um = (linear.sum(axis=(1, 2)) * z_planes_um).sum() / linear.sum()
    assert z_um == pytest.approx(bead.position_um[2], abs=1e-6)


def test_material_outside_grid_is_dropped():
    far_bead = Bead((50.0, 0.0, 0.0), fluorophores=100.0)
    volume = rasterize(Specimen("b", beads=(far_bead,)), PIXEL_63X_NM, 16, _planes(0, 0, 0.14))
    assert volume.sum() == 0.0


# --- Point clouds (many points, e.g. mitochondria) ---------------------

def test_point_cloud_conserves_amounts_and_stays_within_half_a_pixel():
    """Nearest pixel in XY, linear in Z: totals exact, each point within half a pixel."""
    rng = np.random.default_rng(0)
    positions_um = np.column_stack((rng.uniform(-0.6, 0.6, (50, 2)), rng.uniform(0.0, 0.5, 50)))
    z_planes_um = _planes(0.0, 0.5, 0.14)
    pixel_um = PIXEL_63X_NM / 1000
    coords_um = (np.arange(16) - 8) * pixel_um
    for point_um in positions_um:
        cloud = PointCloud(point_um[None, :], np.array([37.0]), "mCherry")
        volume = rasterize(Specimen("p", clouds=(cloud,)), PIXEL_63X_NM, 16, z_planes_um).astype(float)
        assert volume.sum() == pytest.approx(37.0, rel=1e-6)
        x_um = (volume.sum(axis=(0, 1)) * coords_um).sum() / volume.sum()
        y_um = (volume.sum(axis=(0, 2)) * coords_um).sum() / volume.sum()
        z_um = (volume.sum(axis=(1, 2)) * z_planes_um).sum() / volume.sum()
        assert abs(x_um - point_um[0]) <= pixel_um / 2 + 1e-9 and abs(y_um - point_um[1]) <= pixel_um / 2 + 1e-9
        assert z_um == pytest.approx(point_um[2], abs=1e-6)  # Z centroid exact
    many = PointCloud(positions_um, np.full(50, 37.0), "mCherry")
    volume = rasterize(Specimen("p", clouds=(many,)), PIXEL_63X_NM, 16, z_planes_um)
    assert volume.sum(dtype=np.float64) == pytest.approx(50 * 37.0, rel=1e-6)


def test_point_cloud_translation_and_field_selection():
    cloud = PointCloud(np.array([[0.0, 0.0, 1.0], [30.0, 0.0, 2.0]]), np.array([1.0, 2.0]), "mCherry")
    moved = Specimen("p", clouds=(cloud,)).translated(5.0, -1.0, keep_beads_within_um=10.0).clouds[0]
    np.testing.assert_allclose(moved.positions_um, [[5.0, -1.0, 1.0]])  # the far point is left out
    np.testing.assert_allclose(moved.fluorophores, [1.0])
    assert Specimen("p", clouds=(cloud,)).labels == ("mCherry",)
    assert Specimen("p", clouds=(cloud,)).only("EGFP").clouds == ()


def test_bead_spectrum_at_pixel_center_equals_fft_of_delta():
    size_px = 16
    bead = Bead((3 * PIXEL_63X_NM / 1000, -2 * PIXEL_63X_NM / 1000, 0.0), fluorophores=7.0)
    delta = np.zeros((size_px, size_px))
    delta[8 - 2, 8 + 3] = 7.0
    np.testing.assert_allclose(
        bead_spectrum(bead, PIXEL_63X_NM, size_px), np.fft.rfft2(delta), atol=1e-5
    )


def test_bead_spectrum_conserves_light_and_rejects_outside_beads():
    inside = bead_spectrum(Bead((0.0123, 0.0456, 0.0), 5.0), PIXEL_63X_NM, 32)
    assert inside[0, 0].real == pytest.approx(5.0)  # DC term = total amount
    outside = bead_spectrum(Bead((10.0, 0.0, 0.0), 5.0), PIXEL_63X_NM, 32)
    assert not outside.any()


# --- Generators -----------------------------------------------------------

def test_generators_are_deterministic_for_a_seed():
    assert cultured_cell(seed=3) == cultured_cell(seed=3)
    assert bead_slide(10, 20.0, seed=3) == bead_slide(10, 20.0, seed=3)
    assert cultured_cell(seed=3) != cultured_cell(seed=4)


def _footprint_um2(blob, step_um=0.25):
    """Area (um^2) of a blob's irregular outline, counted on a fine grid."""
    r = blob.max_radius_um
    offsets = np.arange(-r, r + step_um, step_um)
    dx, dy = np.meshgrid(offsets, offsets)
    return (blob.normalized_radius(dx, dy) < 1.0).sum() * step_um**2


def _coverage(blobs, field_um, step_um=0.5):
    """Fraction of a square field covered by the blobs' outlines (overlaps counted once)."""
    grid_um = np.arange(-field_um / 2, field_um / 2, step_um)
    x, y = np.meshgrid(grid_um, grid_um)
    covered = np.zeros_like(x, dtype=bool)
    for blob in blobs:
        covered |= blob.normalized_radius(x - blob.center_um[0], y - blob.center_um[1]) < 1.0
    return covered.mean()


def _bodies(specimen):
    return [b for b in specimen.blobs if b.label == "mCherry"]


def _nuclei(specimen):
    return [b for b in specimen.blobs if b.label == "DAPI"]


def test_cultured_cell_matches_published_u2os_size():
    """Spread area ~1,300 +/- 400 um^2, a few um tall, nucleus ~100-250 um^2
    projected; vesicles lie inside the cell but outside the nucleus."""
    cell = cultured_cell(seed=1)
    z_low_um, z_high_um = cell.z_range_um
    assert z_low_um == pytest.approx(0.0, abs=1e-9)  # flat base on the coverslip
    assert 3.0 <= z_high_um <= 6.0
    body, nucleus = cell.blobs
    assert 700 <= _footprint_um2(body) <= 2200
    assert 80 <= _footprint_um2(nucleus) <= 250
    assert z_low_um < nucleus.z_extent_um[0] and nucleus.z_extent_um[1] < z_high_um
    xy = np.array([v.position_um[:2] for v in cell.beads])
    assert np.all(body.normalized_radius(*(xy - body.center_um).T) < 1.0)
    assert np.all(nucleus.normalized_radius(*(xy - nucleus.center_um).T) > 1.0)


def test_bead_slide_lies_in_one_plane_within_field():
    slide = bead_slide(25, field_um=40.0, seed=0, z_um=1.5)
    positions = np.array([b.position_um for b in slide.beads])
    assert np.all(np.abs(positions[:, :2]) <= 20.0)
    assert np.all(positions[:, 2] == 1.5)


def test_cell_culture_reaches_target_confluency():
    """About half of the coverslip is covered by cells. Only the ~70 % of cells
    that express mCherry have a visible body, so their bodies cover ~35 %."""
    culture = cell_culture(seed=2, field_um=200.0, confluency=0.5)
    assert 0.25 <= _coverage(_bodies(culture), 200.0) <= 0.45


def test_cell_culture_fills_every_part_of_the_field():
    centers = np.array([n.center_um for n in _nuclei(cell_culture(seed=2))])
    for sx in (-1, 1):
        for sy in (-1, 1):
            in_quadrant = (np.sign(centers[:, 0]) == sx) & (np.sign(centers[:, 1]) == sy)
            assert in_quadrant.sum() > 10


def test_cell_culture_cells_vary_in_size_shape_and_orientation():
    culture = cell_culture(seed=2)
    spread = [b for b in _bodies(culture) if b.profile == "cell"]
    areas = np.array([_footprint_um2(b, step_um=0.5) for b in spread])
    assert np.std(np.log(areas)) > 0.15  # sizes differ by tens of percent
    assert np.std([b.angle_deg for b in spread]) > 30.0
    assert all(b.harmonics for b in spread)  # irregular, not perfectly oval
    assert len({b.harmonics for b in spread}) == len(spread)  # every outline is different


def test_cell_cycle_population():
    """~5 % of cells are in mitosis; DAPI per interphase nucleus spans 2N to 4N."""
    culture = cell_culture(seed=1)
    nuclei = _nuclei(culture)
    plates = [e for e in culture.ellipsoids if e.label == "DAPI"]
    mitotic_low, mitotic_high = len(plates) / 2, len(plates)  # anaphase cells have two plates
    assert 0.02 <= mitotic_low / (mitotic_low + len(nuclei))
    assert mitotic_high / (mitotic_high + len(nuclei)) <= 0.10
    dna = np.array([n.density_per_um3 * 2 / 3 * np.pi * np.prod(n.semi_axes_um) * n.height_um for n in nuclei])
    ploidy = 2 * dna / DAPI_PER_2N
    assert ploidy.min() == pytest.approx(2.0, rel=1e-6) and ploidy.max() == pytest.approx(4.0, rel=1e-6)
    assert 0.3 <= np.mean(ploidy < 2.01) <= 0.7  # G1 is the largest group


def test_nuclei_have_nucleoli_and_grainy_chromatin():
    for nucleus in _nuclei(cell_culture(seed=1)):
        factors = [f for *_, f in nucleus.spots]
        assert 1 <= sum(f < 1.0 for f in factors) <= 4  # DAPI-poor nucleoli
        assert nucleus.texture and nucleus.rim_boost > 0


def test_transient_transfection_leaves_some_cells_dark():
    """~30 % of cells do not express mCherry; the others vary ~10-fold."""
    culture = cell_culture(seed=1)
    interphase_bodies = [b for b in _bodies(culture) if b.profile == "cell"]
    dark_fraction = 1 - len(interphase_bodies) / len(_nuclei(culture))
    assert 0.15 <= dark_fraction <= 0.45
    densities = np.array([b.density_per_um3 for b in interphase_bodies])
    assert np.percentile(densities, 90) / np.percentile(densities, 10) > 4


def test_lens_blob_conserves_fluorophores():
    """An untextured lens blob holds density x (2/3) pi a b h, also on the coarse 10x grid."""
    nucleus = Blob((0.4, -0.3), (6.0, 4.5), 25.0, 0.4, 3.0, 1000.0, "DAPI")
    expected = 1000.0 * 2 / 3 * np.pi * 6.0 * 4.5 * 3.0
    for pixel_nm, dz_um in [(PIXEL_63X_NM, 0.14), (PIXEL_10X_NM, 2.82)]:
        size_px = int(16_000 / pixel_nm) + 8
        volume = rasterize(Specimen("n", blobs=(nucleus,)), pixel_nm, size_px, _planes(0.4, 3.4, dz_um))
        assert volume.sum(dtype=np.float64) == pytest.approx(expected, rel=0.03)


# --- Stage movement and batched bead spectra ----------------------------------

def test_translated_moves_everything_in_xy_only():
    cell = cultured_cell(seed=1)
    moved = cell.translated(5.0, -2.0)
    assert moved.z_range_um == cell.z_range_um
    np.testing.assert_allclose(np.subtract(moved.blobs[0].center_um, cell.blobs[0].center_um), (5.0, -2.0))
    np.testing.assert_allclose(
        np.subtract(moved.beads[3].position_um, cell.beads[3].position_um), (5.0, -2.0, 0.0)
    )


def test_add_bead_spectra_matches_single_bead_spectra():
    from microscope_sim.specimens import add_bead_spectra
    beads = [Bead((0.31, -0.52, 0.0), 100.0), Bead((-1.07, 0.44, 0.0), 250.0), Bead((40.0, 0.0, 0.0), 9.0)]
    weights = np.array([[1.0, 0.0], [0.25, 0.75], [1.0, 0.0]])
    batched = np.zeros((2, 32, 17), dtype=np.complex64)
    add_bead_spectra(batched, beads, weights, PIXEL_63X_NM)
    single = [bead_spectrum(b, PIXEL_63X_NM, 32) for b in beads]
    expected = np.stack([single[0] + 0.25 * single[1] + single[2], 0.75 * single[1]])
    np.testing.assert_allclose(batched, expected, atol=1e-3)


def test_mcherry_is_mostly_cytoplasmic():
    """In the plane through the middle of the nucleus, mCherry inside the nucleus
    is only 15-35 % of the cytoplasm right next to it."""
    body, nucleus = cultured_cell(seed=1).blobs
    mid_um = nucleus.z_base_um + nucleus.height_um / 2
    volume = rasterize(Specimen("c", blobs=(body,)), PIXEL_63X_NM, 900, np.array([mid_um - 0.07, mid_um, mid_um + 0.07]))[1]
    coords_um = (np.arange(900) - 450) * PIXEL_63X_NM / 1000
    x, y = np.meshgrid(coords_um, coords_um)
    rho = nucleus.normalized_radius(x - nucleus.center_um[0], y - nucleus.center_um[1])
    inside, collar = volume[rho < 0.7].mean(), volume[(rho > 1.15) & (rho < 1.4)].mean()
    assert inside / collar == pytest.approx(body.excluded_factor, rel=0.35)


def test_texture_has_no_preferred_direction():
    """The stain texture is isotropic: no straight stripes (an earlier plane-wave texture had them)."""
    from microscope_sim.blobs import _texture_field
    field = _texture_field(7, 30.0, ((0.4, 0.1), (1.2, 0.1), (4.0, 0.1)))
    power = np.abs(np.fft.fftshift(np.fft.fft2(field - field.mean()))) ** 2
    ky, kx = np.indices(power.shape) - np.array(power.shape)[:, None, None] // 2
    angle = np.degrees(np.arctan2(ky, kx)) % 180
    ring = (np.hypot(kx, ky) > 3) & (np.hypot(kx, ky) < 40)
    per_sector = [power[ring & (angle >= a) & (angle < a + 15)].mean() for a in range(0, 180, 15)]
    assert max(per_sector) / min(per_sector) < 3.0  # random scatter ~1.5-2; stripes give >> 10


def test_coarse_pixels_see_the_mean_texture_of_their_area():
    """A 1 um pixel collects the average of the finer texture over its area
    (here: exactly the mean of the 4 x 4 quarter-um pixels inside it), from one
    texture field shared by every pixel size."""
    from microscope_sim.cells import cultured_cell
    body = next(b for b in cultured_cell(seed=3).blobs if b.texture)
    fine_um = (np.arange(-40, 40) + 0.5) * 0.25
    coarse_um = (np.arange(-10, 10) + 0.5) * 1.0
    fine = body._pixel_mean_texture(fine_um, fine_um, 0.25)
    coarse = body._pixel_mean_texture(coarse_um, coarse_um, 1.0)
    np.testing.assert_allclose(coarse, fine.reshape(20, 4, 20, 4).mean(axis=(1, 3)), rtol=1e-5)


def test_idle_texture_preparation_covers_every_cell():
    from microscope_sim.blobs import _texture_field
    from microscope_sim.microscope import VirtualMicroscope
    name = "Fixed cells (DAPI, EGFP, mCherry)"
    microscope = VirtualMicroscope(seed=0)
    while not microscope.prepare_textures(name, time_budget_ms=50.0):
        pass
    textured = {(b.texture_seed, b.max_radius_um, b.texture) for b in microscope.specimen(name).blobs if b.texture}
    before = _texture_field.cache_info()
    for key in textured:
        _texture_field(*key)
    assert _texture_field.cache_info().misses == before.misses  # all were prepared


# --- Live cells -------------------------------------------------------------

def _live_culture():
    return live_cell_culture(seed=1, field_um=200.0)


def test_live_cells_carry_live_cell_labels_only():
    """Live cells: Hoechst (DAPI needs fixation), cytosolic EGFP, mito-mCherry; no mitoses."""
    specimen = _live_culture()
    assert specimen.labels == ("EGFP", "Hoechst", "mCherry")
    assert [c.label for c in specimen.clouds] == ["mCherry"] and not specimen.ellipsoids and not specimen.beads
    bodies = [b for b in specimen.blobs if b.label == "EGFP"]
    assert sum(b.density_per_um3 > 0 for b in bodies) >= 0.9 * len(bodies)  # stable line: nearly all express


def test_mitochondria_lie_in_the_cytoplasm_with_the_planned_density():
    specimen = _live_culture()
    bodies = [b for b in specimen.blobs if b.label == "EGFP"]
    nuclei = [b for b in specimen.blobs if b.label == "Hoechst"]
    points_um = specimen.clouds[0].positions_um
    in_body = np.zeros(len(points_um), dtype=bool)
    in_nucleus = np.zeros(len(points_um), dtype=bool)
    for blob, inside in [(b, in_body) for b in bodies] + [(n, in_nucleus) for n in nuclei]:
        inside |= blob.normalized_radius(points_um[:, 0] - blob.center_um[0], points_um[:, 1] - blob.center_um[1]) < 1
    assert in_body.all() and not in_nucleus.any()
    length_per_area = len(points_um) * MITO_POINT_SPACING_UM / sum(np.pi * np.prod(b.semi_axes_um) for b in bodies)
    assert length_per_area == pytest.approx(MITO_TUBULE_UM_PER_UM2, rel=0.1)
    assert points_um[:, 2].min() >= 0.0 and points_um[:, 2].max() < 5.0


def test_live_culture_is_deterministic_for_a_seed():
    a, b = _live_culture(), live_cell_culture(seed=1, field_um=200.0)
    np.testing.assert_array_equal(a.clouds[0].positions_um, b.clouds[0].positions_um)
    assert a.blobs == b.blobs


# --- SphereSet: many small spheres drawn at once -----------------------------

def _sphere_set():
    from microscope_sim.specimens import SphereSet
    rng = np.random.default_rng(0)
    n = 300
    centers_um = np.column_stack((rng.uniform(-10, 10, (n, 2)), rng.uniform(2.0, 8.0, n)))
    return SphereSet(centers_um, rng.uniform(0.2, 2.0, n), rng.uniform(500.0, 2000.0, n), "EGFP")


@pytest.mark.parametrize("pixel_nm", [65.0, 400.0, 3000.0])
def test_sphere_sets_conserve_their_total_at_any_pixel_size(pixel_nm):
    """Even spheres smaller than a pixel keep all their dye (drawn as one column)."""
    spheres = _sphere_set()
    size_px = int(np.ceil(30_000 / pixel_nm / 2) * 2)
    volume = rasterize(Specimen("s", spheres=(spheres,)), pixel_nm, size_px, np.arange(0.0, 10.5, 0.25))
    assert volume.sum() == pytest.approx(spheres.total_fluorophores, rel=1e-4)


def test_sphere_set_matches_ellipsoids():
    spheres = _sphere_set()
    ellipsoids = tuple(Ellipsoid(tuple(c), (r, r, r), rho) for c, r, rho in
                       zip(spheres.centers_um, spheres.radii_um, spheres.fluorophores_per_um3))
    planes_um = np.arange(0.0, 10.5, 0.25)
    a = rasterize(Specimen("s", spheres=(spheres,)), 100.0, 256, planes_um)
    b = rasterize(Specimen("e", ellipsoids=ellipsoids), 100.0, 256, planes_um)
    assert np.abs(a - b).sum() < 0.02 * b.sum()  # same shapes; the set is rescaled to exact totals


def test_sphere_set_moves_and_is_culled_by_depth():
    spheres = _sphere_set()
    moved = spheres.translated(5.0, -2.0, keep_within_um=4.0)
    assert np.all(np.abs(moved.centers_um[:, :2]) - moved.radii_um[:, None] <= 4.0)
    deep = spheres.within_z(7.0, 9.0)
    assert np.all(deep.centers_um[:, 2] + deep.radii_um >= 7.0) and len(deep.radii_um) < len(spheres.radii_um)


def test_tube_layer_draws_exact_capsules():
    """A straight tube is a capsule (a cylinder with rounded ends): drawn, it holds density x its
    volume, spans 2r in depth through its axis and is 2r wide; bends are not counted twice."""
    from microscope_sim.specimens import TubeLayer

    r_um, length_um, rho = 3.0, 40.0, 100.0
    straight = TubeLayer((np.array([[-20.0, 0.0], [20.0, 0.0]]),), np.array([10.0]), np.array([r_um]), rho, "EGFP")
    capsule_um3 = np.pi * r_um**2 * length_um + 4.0 / 3.0 * np.pi * r_um**3
    planes_um = np.arange(5.0, 15.01, 0.25)
    volume = rasterize(Specimen("tube", layers=(straight,)), 250.0, 256, planes_um)
    assert volume.sum() == pytest.approx(rho * capsule_um3, rel=0.01)
    assert straight.total_fluorophores == pytest.approx(rho * np.pi * r_um**2 * length_um)
    depth_um = np.count_nonzero(volume[:, 128, 128]) * 0.25
    width_um = np.count_nonzero(volume.sum(axis=0)[:, 128]) * 0.25
    assert depth_um == pytest.approx(2 * r_um, abs=0.5) and width_um == pytest.approx(2 * r_um, abs=0.5)
    bent = TubeLayer((np.array([[-20.0, 0.0], [0.0, 0.0], [0.0, 20.0]]),), np.array([10.0]), np.array([r_um]), rho, "EGFP")
    bent_volume = rasterize(Specimen("bent", layers=(bent,)), 250.0, 256, planes_um)
    assert bent_volume.max() <= volume.max() * 1.0001  # the joint is one tube, not two overlapping ones


def test_lens_set_draws_oblate_spheroids_of_the_right_thickness():
    """A lens (equatorial radius a, half-thickness t*a along its axis) holds density x 4/3 pi a^3 t;
    lying flat it spans 2ta in depth and 2a across, standing on edge 2a in depth."""
    from microscope_sim.specimens import LensSet
    lenses = LensSet(np.array([[-5.0, 0.0, 5.0], [5.0, 0.0, 5.0]]), np.array([2.5, 2.5]), np.array([100.0, 100.0]),
                     "x", np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]), 0.4)
    assert lenses.volumes_um3 == pytest.approx(4 / 3 * np.pi * 2.5**3 * 0.4)
    assert lenses.half_depths_um == pytest.approx([1.0, 2.5])
    planes_um = np.arange(0.0, 10.05, 0.1)
    volume = rasterize(Specimen("l", spheres=(lenses,)), 100.0, 160, planes_um)
    assert volume.sum() == pytest.approx(lenses.total_fluorophores, rel=1e-3)
    flat, edge = volume[:, 80, 30], volume[:, 80, 130]  # columns through the two centers
    assert np.ptp(planes_um[flat > 0]) == pytest.approx(2.0, abs=0.25)
    assert np.ptp(planes_um[edge > 0]) == pytest.approx(5.0, abs=0.25)
    flat_width = np.count_nonzero(volume[50, 80, :80]) * 0.1  # the flat lens, seen through its middle plane
    assert flat_width == pytest.approx(5.0, abs=0.3)


@dataclass(frozen=True)
class _SlabLayer:
    """A flat stained slab z 10-14 um over a 20 um square; its density as an array or on request."""

    on_request: bool
    calls: list
    label: str = "dye"
    offset_um: tuple = (0.0, 0.0)

    @property
    def z_extent_um(self):
        return 10.0, 14.0

    def translated(self, dx_um, dy_um, keep_within_um=None):
        return self

    def columns(self, x_um, y_um):
        rows, cols = (slice(*np.searchsorted(v, (-10.0, 10.0))) for v in (y_um, x_um))
        shape = (rows.stop - rows.start, cols.stop - cols.start)
        density = 100.0 * (1.0 + np.sin(x_um[cols])[None, :] * np.ones(shape))

        def on_request(meets):
            self.calls.append(int(meets.sum()))
            return density
        return rows, cols, [(np.full(shape, 10.0), np.full(shape, 14.0), on_request if self.on_request else density)]


def test_a_layer_density_given_on_request_draws_the_same_and_only_where_needed():
    """A costly pattern may come as a function (TissueLayer): drawn identically, and not computed at all
    for planes the tissue does not reach."""
    calls = []
    as_array = rasterize(Specimen("a", layers=(_SlabLayer(False, calls),)), 40.0, 64, np.arange(0.0, 24.0, 2.0))
    on_request = rasterize(Specimen("b", layers=(_SlabLayer(True, calls),)), 40.0, 64, np.arange(0.0, 24.0, 2.0))
    assert np.array_equal(as_array, on_request) and as_array.sum() > 0 and calls
    calls.clear()
    rasterize(Specimen("c", layers=(_SlabLayer(True, calls),)), 40.0, 64, np.arange(30.0, 40.0, 2.0))
    assert calls == []


@pytest.mark.parametrize("make", ["worm", "zebrafish"])
def test_a_tissue_drawn_in_chunks_reuses_its_columns_and_matches_one_drawing(make, monkeypatch):
    """A thick specimen is drawn in chunks of planes; a tissue's column intervals depend on X and Y only,
    so they are computed once per layer and grid (specimens._layer_columns), and the chunks equal the
    planes drawn at once, bit for bit. The zebrafish's vessels come as a generator of parts (column_boxes)."""
    from microscope_sim import specimens
    from microscope_sim.worm import c_elegans
    from microscope_sim.zebrafish import zebrafish_embryo
    whole = c_elegans(seed=1) if make == "worm" else zebrafish_embryo(seed=1)
    layers = whole.layers[:1] if make == "worm" else tuple(
        layer for layer in whole.layers if hasattr(layer, "column_boxes"))[:1]
    if make == "worm":
        stage_um, planes_um = layers[0].body.centerline_um[1000], np.arange(0.0, 60.0, 1.0)
    else:  # over the middle of the first vessel, through its depth
        path_um = layers[0].paths_um[0]
        stage_um, planes_um = path_um[len(path_um) // 2], np.arange(50.0, 110.0, 1.0)
    tissue = Specimen("tissue", layers=tuple(layer.translated(-stage_um[0], -stage_um[1]) for layer in layers))
    specimens._column_cache.clear()
    at_once = rasterize(tissue, 500.0, 192, planes_um)
    computed = []
    original = specimens._columns_mb
    monkeypatch.setattr(specimens, "_columns_mb", lambda parts: computed.append(1) or original(parts))
    specimens._column_cache.clear()
    chunks = np.concatenate([rasterize(tissue, 500.0, 192, planes_um[k:k + 20]) for k in (0, 20, 40)])
    assert len(computed) == len(layers)  # one computation for all three chunks
    assert at_once.sum() > 0
    np.testing.assert_array_equal(chunks, at_once)
