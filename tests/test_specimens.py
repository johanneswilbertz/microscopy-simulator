"""Tests of procedural specimens and their rasterization onto voxel grids."""

import numpy as np
import pytest

from microscope_sim.specimens import (
    Bead, Ellipsoid, Specimen, bead_slide, bead_spectrum, cell_culture, cultured_cell, rasterize,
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


def test_material_outside_grid_is_dropped():
    far_bead = Bead((50.0, 0.0, 0.0), fluorophores=100.0)
    volume = rasterize(Specimen("b", beads=(far_bead,)), PIXEL_63X_NM, 16, _planes(0, 0, 0.14))
    assert volume.sum() == 0.0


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


def test_cultured_cell_matches_published_u2os_size():
    """Spread area ~1,100-1,300 um^2, volume between ~2,400 (measured) and
    ~4,000 um^3 (estimate), nucleus ~150 um^2 projected and 66-500 um^3."""
    cell = cultured_cell(seed=1)
    z_low_um, z_high_um = cell.z_range_um
    assert z_low_um == pytest.approx(0.0, abs=1e-9)  # flat base on the coverslip
    assert 3.0 <= z_high_um <= 4.5
    body, nucleus = cell.ellipsoids
    assert 1000 <= np.pi * body.semi_axes_um[0] * body.semi_axes_um[1] <= 1400
    assert 2400 <= body.volume_um3 <= 4000
    assert 120 <= np.pi * nucleus.semi_axes_um[0] * nucleus.semi_axes_um[1] <= 200
    assert 66 <= nucleus.volume_um3 <= 500
    assert z_low_um < nucleus.z_extent_um[0] and nucleus.z_extent_um[1] < z_high_um
    for vesicle in cell.beads:
        offset_body = np.subtract(vesicle.position_um, body.center_um) / body.semi_axes_um
        offset_nucleus = np.subtract(vesicle.position_um, nucleus.center_um) / nucleus.semi_axes_um
        assert np.sum(offset_body**2) <= 1.0 < np.sum(offset_nucleus**2)


def test_bead_slide_lies_in_one_plane_within_field():
    slide = bead_slide(25, field_um=40.0, seed=0, z_um=1.5)
    positions = np.array([b.position_um for b in slide.beads])
    assert np.all(np.abs(positions[:, :2]) <= 20.0)
    assert np.all(positions[:, 2] == 1.5)


def test_cell_culture_reaches_target_confluency():
    """About half of the coverslip is covered by cells (overlaps counted once)."""
    culture = cell_culture(seed=2, field_um=200.0, confluency=0.5)
    grid_um = np.arange(-100, 100, 0.5)
    x, y = np.meshgrid(grid_um, grid_um)
    covered = np.zeros_like(x, dtype=bool)
    for body in culture.ellipsoids[::2]:  # bodies and nuclei alternate
        a, b, _ = body.semi_axes_um
        theta = np.radians(body.angle_deg)
        dx, dy = x - body.center_um[0], y - body.center_um[1]
        u, v = np.cos(theta) * dx + np.sin(theta) * dy, -np.sin(theta) * dx + np.cos(theta) * dy
        covered |= (u / a) ** 2 + (v / b) ** 2 <= 1
    assert 0.40 <= covered.mean() <= 0.55


def test_cell_culture_fills_every_part_of_the_field():
    culture = cell_culture(seed=2)
    centers = np.array([body.center_um[:2] for body in culture.ellipsoids[::2]])
    for sx in (-1, 1):
        for sy in (-1, 1):
            in_quadrant = (np.sign(centers[:, 0]) == sx) & (np.sign(centers[:, 1]) == sy)
            assert in_quadrant.sum() > 10


def test_cell_culture_cells_vary_in_size_and_orientation():
    bodies = cell_culture(seed=2).ellipsoids[::2]
    assert np.std([b.semi_axes_um[0] for b in bodies]) > 1.0
    assert np.std([b.angle_deg for b in bodies]) > 30.0


# --- Stage movement and batched bead spectra ----------------------------------

def test_translated_moves_everything_in_xy_only():
    cell = cultured_cell(seed=1)
    moved = cell.translated(5.0, -2.0)
    assert moved.z_range_um == cell.z_range_um
    np.testing.assert_allclose(
        np.subtract(moved.ellipsoids[0].center_um, cell.ellipsoids[0].center_um), (5.0, -2.0, 0.0)
    )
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
