"""Tests of the cytoskeleton specimen: filament geometry, conserving line rasterization, imaging."""

import time
import tracemalloc

import numpy as np
import pytest

from microscope_sim.cytoskeleton import ACTIN_LABEL, TUBULIN_LABEL, cytoskeleton_culture
from microscope_sim.imaging import ImagingSetup, WidefieldImager
from microscope_sim.presets import OBJECTIVES
from microscope_sim.specimens import Filaments, Specimen, rasterize


def _random_filaments(seed=0, n_filaments=30, half_field_um=4.0):
    """Wiggly polylines with uneven segment lengths (0.01-1.5 um), inside a small field."""
    rng = np.random.default_rng(seed)
    counts = rng.integers(2, 40, n_filaments)
    steps = rng.normal(0, 1, (counts.sum(), 3)) * rng.uniform(0.01, 1.5, (counts.sum(), 1)) / np.sqrt(3)
    vertices = np.cumsum(steps, axis=0)
    vertices[:, :2] = np.clip(vertices[:, :2] - vertices[:, :2].mean(axis=0), -half_field_um, half_field_um)
    vertices[:, 2] = np.clip(vertices[:, 2] - vertices[:, 2].min() + 0.3, 0.3, 3.0)
    return Filaments(vertices.astype(np.float32), np.concatenate(([0], np.cumsum(counts))),
                     rng.uniform(300, 5000, n_filaments).astype(np.float32), "Alexa 647")


def test_cytoskeleton_culture_is_deterministic_from_the_seed():
    a, b = cytoskeleton_culture(seed=3, field_um=150.0), cytoskeleton_culture(seed=3, field_um=150.0)
    assert a.labels == ("Alexa 488", "Alexa 647", "DAPI")
    for fa, fb in zip(a.filaments, b.filaments, strict=True):
        assert fa.label == fb.label
        np.testing.assert_array_equal(fa.vertices_um, fb.vertices_um)
        np.testing.assert_array_equal(fa.starts, fb.starts)
        np.testing.assert_array_equal(fa.fluorophores_per_um, fb.fluorophores_per_um)
    assert [x.center_um for x in a.blobs] == [x.center_um for x in b.blobs]
    other = cytoskeleton_culture(seed=4, field_um=150.0)
    assert other.filaments[0].vertices_um.shape != a.filaments[0].vertices_um.shape or not np.array_equal(
        other.filaments[0].vertices_um, a.filaments[0].vertices_um)
    # each dye is imaged on its own: the per-dye part keeps its filaments
    assert [f.label for f in a.only(TUBULIN_LABEL).filaments] == [TUBULIN_LABEL]


@pytest.mark.parametrize("pixel_size_nm", [16.0, 32.5, 65.0, 103.2, 325.0, 650.0])
def test_filament_rasterization_conserves_fluorophores_for_any_sampling(pixel_size_nm):
    """Total on the grid = sum of segment length x dyes per um, for any pixel size; splitting a
    straight fibre into many short segments (shared vertices) changes nothing."""
    filaments = _random_filaments()
    size_px = int(np.ceil(2 * 4.5e3 / pixel_size_nm))
    z_planes_um = np.arange(-0.5, 4.0, 0.25)
    volume = rasterize(Specimen("f", filaments=(filaments,)), pixel_size_nm, size_px, z_planes_um)
    assert volume.sum() == pytest.approx(filaments.total_fluorophores, rel=1e-5)

    ends = np.array([[-3.0, 0.2, 1.0], [3.0, -0.4, 1.5]])
    one = Filaments(ends.astype(np.float32), np.array([0, 2]), np.array([1000.0], np.float32), "Alexa 647")
    fine = np.linspace(ends[0], ends[1], 301)  # 300 segments of 0.02 um: shorter than any spacing
    many = Filaments(fine.astype(np.float32), np.array([0, 301]), np.array([1000.0], np.float32), "Alexa 647")
    totals = [rasterize(Specimen("f", filaments=(f,)), pixel_size_nm, size_px, z_planes_um).sum() for f in (one, many)]
    assert totals == pytest.approx([1000.0 * np.linalg.norm(ends[1] - ends[0])] * 2, rel=1e-5)


def test_filaments_stay_inside_their_cell_and_outside_the_nucleus():
    culture = cytoskeleton_culture(seed=2, field_um=150.0)
    bodies = [b for b in culture.blobs if b.label == ACTIN_LABEL]
    nuclei = [b for b in culture.blobs if b.label == "DAPI"]
    for filaments in culture.filaments:
        x, y, z = filaments.vertices_um.astype(float).T
        rho = np.min([b.normalized_radius(x - b.center_um[0], y - b.center_um[1]) for b in bodies], axis=0)
        assert rho.max() < 1.0  # inside a cell
        for nucleus in nuclei:  # never inside a nucleus: below it (stress fibres) or above it
            dx, dy = x - nucleus.center_um[0], y - nucleus.center_um[1]
            rho_n = nucleus.normalized_radius(dx, dy)
            bottom_um, top_um = nucleus.column_um(dx, dy, rho_n)
            assert not np.any((rho_n < 1) & (z > bottom_um) & (z < top_um))
        assert z.min() > 0.0  # above the coverslip
    # microtubules radiate from one centrosome per cell (~1 um wide)
    microtubules = culture.filaments[0]
    assert microtubules.label == TUBULIN_LABEL
    starts_um = microtubules.vertices_um[microtubules.starts[:-1]].astype(float)
    for body in bodies:
        mine = starts_um[body.normalized_radius(starts_um[:, 0] - body.center_um[0],
                                                starts_um[:, 1] - body.center_um[1]) < 1]
        assert 100 <= len(mine) <= 250
        assert np.all(mine[:, :2].std(axis=0) < 0.6)


def _line_fwhm_um(objective_name, wavelength_nm):
    """FWHM of the in-focus image of one straight filament (along x, at z = 0), sampled finely."""
    setup = ImagingSetup(OBJECTIVES[objective_name], wavelength_nm, camera_pixel_size_um=0.5,
                         image_size_px=64, padding_px=32)
    line = Filaments(np.array([[-60.0, 0.0, 0.0], [60.0, 0.0, 0.0]], np.float32), np.array([0, 2]),
                     np.array([400.0], np.float32), TUBULIN_LABEL)
    image = WidefieldImager(setup, Specimen("line", filaments=(line,)), focus_range_um=(-0.5, 0.5)).image_at(0.0)
    profile = image[:, image.shape[1] // 2]
    above = np.flatnonzero(profile >= profile.max() / 2)
    left, right = above[0], above[-1]  # interpolate the two half-maximum crossings
    half = profile.max() / 2
    left_px = left - 1 + (half - profile[left - 1]) / (profile[left] - profile[left - 1])
    right_px = right + (profile[right] - half) / (profile[right] - profile[right + 1])
    return (right_px - left_px) * setup.pixel_size_nm / 1000.0


def test_apparent_filament_width_scales_with_wavelength_over_na():
    """A 25 nm fibre images as wide as the PSF: width / (lambda / NA) is the same for every setup."""
    setups = [("63x / 1.40 Oil", 520.0), ("63x / 1.40 Oil", 670.0), ("40x / 0.75 Dry", 520.0),
              ("10x / 0.30 Dry", 670.0)]
    ratios = []
    for objective_name, wavelength_nm in setups:
        width_um = _line_fwhm_um(objective_name, wavelength_nm)
        ratios.append(width_um / (wavelength_nm / 1000.0 / OBJECTIVES[objective_name].numerical_aperture))
    assert ratios == pytest.approx([np.mean(ratios)] * len(ratios), rel=0.1)
    assert 0.35 < np.mean(ratios) < 0.6  # line spread FWHM ~0.45-0.5 lambda / NA
    assert _line_fwhm_um("63x / 1.40 Oil", 520.0) < 0.25  # ~0.2 um, far wider than the 0.025 um fibre


def test_cytoskeleton_generation_time_and_memory(time_limit_s):
    """The full 450 um culture builds quickly and its filaments stay small (float32 polylines)."""
    tracemalloc.start()
    start = time.perf_counter()
    culture = cytoskeleton_culture(seed=1)
    elapsed_s = time.perf_counter() - start
    peak_mb = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    stored_mb = sum(f.vertices_um.nbytes + f.starts.nbytes + f.fluorophores_per_um.nbytes
                    for f in culture.filaments) / 1e6
    assert elapsed_s < time_limit_s(3.0)  # ~1.9 s on the reference laptop
    assert stored_mb < 15.0  # ~7 MB for ~75 cells
    assert peak_mb < 150.0
