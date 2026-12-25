"""Single mRNAs in live cells (N1a, mrna.py): MS2 reporter, MCP-GFP spots.

Physical invariants: diffusion (MSD = 4 D t in the plane), confinement to the right compartment, a
steady state of transcription, export and decay, step-wise bleaching of each spot's GFPs, motion blur
that grows with exposure, and seeded, order-independent cells."""

import time

import numpy as np
import pytest

from microscope_sim import mrna
from microscope_sim.mrna import (
    BOUND, CYTOPLASM, D_CYTOPLASM_UM2_PER_S, D_NUCLEUS_UM2_PER_S, NASCENT, NUCLEAR, CellMrnas, MrnaSimulation,
    blur_samples, mean_gfp_per_mrna, mrna_cell_culture, walk_step_s,
)

SEED = 3


@pytest.fixture(scope="module")
def culture():
    return mrna_cell_culture(SEED).mrna


def _cell(culture, index=0, clock_s=0.0):
    return CellMrnas(culture.cells[index], culture.seed, index, clock_s=clock_s)


def _central_cells(culture, n=4):
    """Indices of n cells near the middle of the dish (the ones a student sees first)."""
    centers = np.array([c.body.center_um for c in culture.cells])
    return list(np.argsort(np.hypot(*centers.T))[:n])


def test_one_mrna_carries_about_34_gfps(culture):
    """24 stem-loops x 2 MCP-GFP x 70 % occupancy; each mRNA its own binomial draw."""
    assert mean_gfp_per_mrna() == pytest.approx(33.6)
    cell = _cell(culture)
    gfp = cell.gfp[cell.kind >= NASCENT]
    assert gfp.size > 50 and gfp.mean() == pytest.approx(33.6, rel=0.1) and gfp.std() > 2.0


def test_the_culture_shows_nuclei_and_mrnas():
    specimen = mrna_cell_culture(SEED)
    assert specimen.mrna is not None and len(specimen.mrna.cells) > 20
    assert all(b.label == mrna.MRNA_LABEL for b in specimen.blobs)  # free MCP-GFP, mostly nuclear
    assert specimen.clouds[0].label == mrna.MRNA_LABEL and len(specimen.clouds[0].positions_um) == 0


def test_mrnas_stay_in_their_compartment(culture):
    for index in _central_cells(culture, 3):
        cell = _cell(culture, index)
        cell.advance_to(10.0)
        where = cell.shape.compartment(cell.positions_um)
        assert np.all(where[cell.kind == NUCLEAR] == NUCLEAR)
        assert np.all(where[(cell.kind == CYTOPLASM) | (cell.kind == BOUND)] == CYTOPLASM)
        assert np.all(cell.positions_um[cell.kind >= NASCENT, 2] >= 0.0)


@pytest.mark.parametrize("kind, diffusion", [(NUCLEAR, D_NUCLEUS_UM2_PER_S), (CYTOPLASM, D_CYTOPLASM_UM2_PER_S)])
def test_mean_square_displacement_follows_the_diffusion_coefficient(culture, kind, diffusion):
    """In the plane MSD = 4 D t; walls (nuclear envelope, cell edge) lower it only a little in 1 s."""
    moved, start = [], []
    for index in _central_cells(culture, 4):
        cell = _cell(culture, index)
        group = cell.kind == kind
        here_um, kinds = np.tile(cell.positions_um[group], (10, 1)), np.tile(cell.kind[group], 10)
        start.append(here_um)
        for _ in range(10):
            here_um, _ = cell._stepped(here_um, kinds, 0.1)
        moved.append(here_um)
    start, moved = np.concatenate(start), np.concatenate(moved)
    msd_um2 = np.mean(np.sum((moved[:, :2] - start[:, :2]) ** 2, axis=1))
    assert len(start) > 500
    assert msd_um2 == pytest.approx(4 * diffusion * 1.0, rel=0.2)


def test_bound_mrnas_barely_move(culture):
    cell = _cell(culture, _central_cells(culture, 1)[0])
    bound = cell.kind == BOUND
    moved, _ = cell._stepped(cell.positions_um[bound], cell.kind[bound], 1.0)
    assert bound.sum() > 10
    assert np.mean(np.sum((moved - cell.positions_um[bound]) ** 2, axis=1)) < 0.02


def test_the_steady_state_holds_over_a_minute_and_after_a_long_pause(culture):
    """Transcription, export and decay balance: the number of cytoplasmic mRNAs stays about the
    same while walking, and after skipping an hour (jump plus catch-up walk, quick)."""
    cells = [_cell(culture, i) for i in _central_cells(culture, 4)]
    total = lambda: sum(c.counts()["cytoplasm"] + c.counts()["bound"] for c in cells)  # noqa: E731
    before = total()
    for c in cells:
        c.advance_to(60.0)
    assert total() == pytest.approx(before, rel=0.1)
    start = time.perf_counter()
    for c in cells:
        c.advance_to(3660.0)
    assert time.perf_counter() - start < 10.0  # not 36 000 walk steps per cell
    assert total() == pytest.approx(before, rel=0.25)
    assert all(c.clock_s == pytest.approx(3660.0) for c in cells)


def test_transcription_sites_make_nascent_rnas_in_bursts(culture):
    """Over many cells about burst_on_fraction of the sites are on, each with nascent RNAs near it."""
    cells = [_cell(culture, i) for i in range(len(culture.cells))]
    on = np.concatenate([c._site_on for c in cells])
    assert on.mean() == pytest.approx(mrna.burst_on_fraction(), abs=0.12)
    for c in cells:
        nascent = c.positions_um[c.kind == NASCENT]
        if len(nascent):
            distance_um = np.min(np.linalg.norm(nascent[:, None, :] - c._site_um[None], axis=2), axis=1)
            assert np.all(distance_um < 6 * mrna.SITE_SPREAD_UM)


def test_each_gfp_bleaches_on_its_own(culture):
    """Survival exp(-dose) per GFP: the mean falls by that factor, spots lose whole GFPs (integers)
    and never go below zero; unlit spots keep theirs."""
    cell = _cell(culture, _central_cells(culture, 1)[0])
    before = cell.gfp.copy()
    cell.bleach(lambda p: np.full(len(p), 0.5))
    alive = before > 0
    assert cell.gfp.dtype.kind == "i" and np.all(cell.gfp >= 0) and np.all(cell.gfp <= before)
    assert cell.gfp[alive].sum() / before[alive].sum() == pytest.approx(np.exp(-0.5), rel=0.05)
    kept = cell.gfp.copy()
    cell.bleach(lambda p: np.zeros(len(p)))
    assert np.array_equal(cell.gfp, kept)


def test_bleached_mrnas_are_replaced_over_hours(culture):
    cell = _cell(culture, _central_cells(culture, 1)[0])
    cell.bleach(lambda p: np.full(len(p), 5.0))
    dark = cell.gfp[(cell.kind == CYTOPLASM) | (cell.kind == BOUND)].mean()
    cell.advance_to(4 * 3600.0)
    bright = cell.gfp[(cell.kind == CYTOPLASM) | (cell.kind == BOUND)].mean()
    assert dark < 1.0 and bright > 25.0


def test_motion_blur_grows_with_exposure(culture):
    """Longer exposures spread each moving spot over more of its path (more samples, wider)."""
    assert blur_samples(0.01) < blur_samples(0.1) < blur_samples(1.0) <= mrna.MAX_BLUR_SAMPLES
    assert blur_samples(1.0, mrna.D_IMMOBILE_UM2_PER_S) == 1
    spread = []
    for exposure_s in (0.02, 0.5):
        cell = _cell(culture, _central_cells(culture, 1)[0])
        positions_um, amounts = cell.frame_points(exposure_s)
        here_um = cell.positions_um[cell.kind == CYTOPLASM]
        k = blur_samples(exposure_s, D_CYTOPLASM_UM2_PER_S)
        assert amounts.sum() == pytest.approx(cell.gfp[cell.kind >= NASCENT].sum(), rel=1e-6)
        start = sum(np.sum(cell.kind == kind) * blur_samples(exposure_s, mrna._DIFFUSION[kind])
                    for kind in (NASCENT, NUCLEAR))
        path = positions_um[start:start + k * len(here_um)].reshape(k, len(here_um), 3)
        spread.append(np.mean(np.sum((path - path.mean(axis=0)) ** 2, axis=2)))
    assert spread[1] > 10 * spread[0]


def test_a_point_scan_sees_each_mrna_once_at_its_line_time(culture):
    """Line time = now: the frame shows each mRNA where it is, with all its GFPs; an earlier line
    time walks it back."""
    cell = _cell(culture, _central_cells(culture, 1)[0])
    alive = cell.gfp > 0
    positions_um, amounts = cell.frame_points(0.5, line_time=lambda p: np.full(len(p), cell.clock_s))
    assert np.allclose(positions_um, cell.positions_um[alive]) and np.array_equal(amounts, cell.gfp[alive])
    earlier_um, _ = cell.frame_points(0.5, line_time=lambda p: np.full(len(p), cell.clock_s - 1.0))
    moving = np.isin(cell.kind[alive], (NUCLEAR, CYTOPLASM))
    assert np.mean(np.any(earlier_um[moving] != positions_um[moving], axis=1)) > 0.9


def test_cells_are_reproducible_and_independent_of_viewing_order(culture):
    a, b = _cell(culture, 2), _cell(culture, 2)
    a.advance_to(3.0), b.advance_to(3.0)
    assert np.array_equal(a.positions_um, b.positions_um) and np.array_equal(a.gfp, b.gfp)
    first, second = _central_cells(culture, 2)
    one, other = MrnaSimulation(culture), MrnaSimulation(culture)
    box = lambda i: tuple(np.repeat(culture.cells[i].body.center_um, 2) + (-1, 1, -1, 1))  # noqa: E731
    one.cells_in(box(first), 0.0), one.cells_in(box(second), 0.0)
    other.cells_in(box(second), 0.0)
    one.cells_in(box(second), 2.0), other.cells_in(box(second), 2.0)
    assert np.array_equal(one.cells[second].positions_um, other.cells[second].positions_um)


def test_the_walk_step_resolves_half_a_pixel():
    """Fine pixels need fine steps (0.1 s at 63x), coarse ones allow up to 1 s."""
    assert walk_step_s(0.1) == pytest.approx(0.1)
    assert walk_step_s(0.65) == pytest.approx(0.65**2 / 4 / (2 * D_CYTOPLASM_UM2_PER_S))
    assert walk_step_s(5.0) == pytest.approx(1.0)
