"""Phototoxicity: light dose, wavelength weighting and the delayed stress response of living cells."""

from dataclasses import replace

import numpy as np
import pytest

from microscope_sim.microscope import MRNA_CELLS, AcquisitionSettings, VirtualMicroscope
from microscope_sim.cells import MITO_POINT_SPACING_UM
from microscope_sim.didactic_help import PHOTOTOXICITY_WARNINGS
from microscope_sim.phototoxicity import (
    BLEB_GRID_UM, BLEB_HEIGHT_RANGE_UM, BLEB_REACH_UM, BLEB_ROOT_INSIDE_UM, DAMAGE_STEPS, PhototoxicityTracker,
    bleb_points, crossing_times_s, fragmented,
    phototoxic_weight, stress_changes,
)
from microscope_sim.presets import (
    BLEBBING_DOSE_J_PER_CM2, CHANNELS, MITO_FRAGMENTATION_DOSE_J_PER_CM2, PHOTOTOXIC_ONSET_S, PHOTOTOXIC_WEIGHT_PER_LINE,
)

LIVE = "Live cells (Hoechst, EGFP, mito-mCherry)"
FIXED = "Fixed cells (DAPI, EGFP, mCherry)"


def _settings(channel="GFP", objective="100x / 1.45 Oil", power_mw=0.02, stage_xy_um=(0.0, 0.0)):
    ch = CHANNELS[channel]
    return AcquisitionSettings(LIVE, objective, 1.0, power_mw, 100.0, stage_xy_um=stage_xy_um,
                               filter_cube_name=ch.cube_name, lasers_on_nm=(ch.laser_nm,))


def _central_cell(microscope):
    tracker = microscope.phototoxicity(LIVE)
    index = int(np.argmin(np.hypot(*tracker.cell_centers_um.T)))
    return tracker, index, tuple(tracker.cell_centers_um[index])


def test_shorter_wavelengths_are_more_harmful_and_hoechst_sensitizes_405():
    weights = [phototoxic_weight(nm, hoechst_stained=False) for nm in sorted(PHOTOTOXIC_WEIGHT_PER_LINE)]
    assert weights == sorted(weights, reverse=True)
    assert phototoxic_weight(405.0, True) == pytest.approx(1.5 * phototoxic_weight(405.0, False))
    assert phototoxic_weight(488.0, True) == phototoxic_weight(488.0, False)


def test_threshold_crossing_is_timed_within_the_illumination_interval():
    """Dose rising linearly 0 -> 120 J/cm^2 in 10 s crosses 60 J/cm^2 after 5 s."""
    times_s = crossing_times_s(np.array([0.0, 70.0]), np.array([120.0, 80.0]), np.array([60.0]), 100.0, 10.0)
    assert times_s[0, 0] == pytest.approx(105.0)
    assert np.isnan(times_s[1, 0])  # was already above: crossed earlier, not now


def test_fixed_cells_and_beads_do_not_suffer_phototoxicity():
    microscope = VirtualMicroscope()
    assert microscope.phototoxicity(FIXED) is None
    assert microscope.phototoxicity(LIVE) is not None


def test_dose_rate_follows_irradiance_and_wavelength():
    """Same power on a smaller field (higher M) = higher irradiance ~ M^2; blocked lines do nothing."""
    microscope = VirtualMicroscope()
    rate_100x = microscope.phototoxic_dose_rate(_settings())
    rate_40x = microscope.phototoxic_dose_rate(_settings(objective="40x / 0.75 Dry"))
    assert rate_100x / rate_40x == pytest.approx((100 / 40) ** 2, rel=1e-6)
    assert microscope.phototoxic_dose_rate(_settings(power_mw=0.04)) == pytest.approx(2 * rate_100x)
    hoechst_405 = microscope.phototoxic_dose_rate(_settings("DAPI"))
    assert hoechst_405 / rate_100x == pytest.approx(40 * 1.5, rel=1e-6)  # equal laser power, per-line weights
    blocked = replace(_settings(), lasers_on_nm=(405.0,))  # the GFP cube's excitation filter blocks 405 nm
    assert microscope.phototoxic_dose_rate(blocked) == 0.0


def test_default_power_allows_about_half_a_minute_of_focusing_at_100x():
    """At the default 0.02 mW (488 nm, 100x), a centered cell starts to fragment after ~20-40 s."""
    microscope = VirtualMicroscope()
    tracker, index, center_um = _central_cell(microscope)
    settings = _settings(stage_xy_um=center_um)
    for _ in range(60):
        microscope.illuminate([(settings, 1.0)], 1.0)
    onset_s = tracker.threshold_time_s[index, 0]
    assert 20.0 < onset_s < 40.0
    assert tracker.cell_doses_j_per_cm2()[index] > MITO_FRAGMENTATION_DOSE_J_PER_CM2


def test_damage_develops_over_a_minute_also_in_the_dark_and_is_permanent():
    microscope = VirtualMicroscope()
    tracker, index, center_um = _central_cell(microscope)
    microscope.illuminate([(_settings("DAPI", stage_xy_um=center_um), 1.0)], 2.0)  # 405 nm + Hoechst: fast
    crossed_s = tracker.threshold_time_s[index, 0]
    assert crossed_s < 2.0
    microscope.let_time_pass(PHOTOTOXIC_ONSET_S / 2)  # shutter closed
    halfway = (tracker.clock_s - crossed_s) / PHOTOTOXIC_ONSET_S
    assert tracker.progress()[index, 0] == pytest.approx(halfway)
    microscope.let_time_pass(PHOTOTOXIC_ONSET_S)
    assert tracker.progress()[index, 0] == 1.0
    microscope.let_time_pass(3600.0)
    assert tracker.progress()[index, 0] == 1.0  # no recovery


def test_the_beam_reaches_neighbouring_cells_but_less():
    microscope = VirtualMicroscope()
    tracker, index, center_um = _central_cell(microscope)
    microscope.illuminate([(_settings(stage_xy_um=center_um), 1.0)], 30.0)
    doses = tracker.cell_doses_j_per_cm2()
    distance_um = np.hypot(*(tracker.cell_centers_um - center_um).T)
    neighbour = int(np.argsort(distance_um)[1])
    assert 0.0 < doses[neighbour] < doses[index]
    assert np.all(doses[distance_um > 200.0] == 0.0)


def test_dose_order_gives_fragmentation_before_blebbing():
    tracker = PhototoxicityTracker(np.zeros((1, 2)), half_extent_um=100.0)
    for _ in range(4):
        before = tracker.cell_doses_j_per_cm2()
        tracker.dose_map.add_beam((0.0, 0.0), 50.0, 200.0)  # 200 J/cm^2 per 10 s step
        tracker.advance(10.0, before)
    assert tracker.threshold_time_s[0, 0] < tracker.threshold_time_s[0, 1] < 40.0


# --- Visible stress signs ------------------------------------------------------

def _live_specimen():
    return VirtualMicroscope().specimen(LIVE)


def test_fission_makes_separate_fragments_and_keeps_every_molecule():
    specimen = _live_specimen()
    start, stop = specimen.living_cells[0].mito_points
    tubules_um = specimen.clouds[0].positions_um[start:stop]
    amounts = specimen.clouds[0].fluorophores[start:stop]
    same_um, same_amounts = fragmented(tubules_um, amounts, 0.0, seed=0)
    assert same_um is tubules_um and same_amounts is amounts
    pieces_um, new_amounts = fragmented(tubules_um, amounts, 1.0, seed=0)
    assert pieces_um.shape == tubules_um.shape
    assert new_amounts.sum() == pytest.approx(amounts.sum())  # total mCherry conserved
    assert new_amounts.std() > 0.2 * new_amounts.mean()  # fragments differ in brightness
    np.testing.assert_allclose(pieces_um[:, :2].mean(axis=0), tubules_um[:, :2].mean(axis=0), atol=0.1)
    within = np.linalg.norm(np.diff(tubules_um, axis=0), axis=1) < 0.15  # neighbours on one tubule
    jumps_um = np.linalg.norm(np.diff(pieces_um, axis=0), axis=1)[within]
    assert np.mean(jumps_um > 0.3) > 0.05  # gaps opened between fragments
    assert np.median(jumps_um) < 2 * MITO_POINT_SPACING_UM  # within a (swollen) fragment, points stay close
    assert pieces_um[:, 2].min() > 0.0


def test_blebs_grow_out_of_the_cell_edge_as_thin_as_the_edge():
    body = _live_specimen().living_cells[0].body
    assert len(bleb_points(body, 0.0, seed=0)[0]) == 0
    positions_um, amounts = bleb_points(body, 1.0, seed=0)
    dx, dy = positions_um[:, 0] - body.center_um[0], positions_um[:, 1] - body.center_um[1]
    rho = body.normalized_radius(dx, dy)
    beyond_um = np.hypot(dx, dy) * (1.0 - 1.0 / rho)  # distance outside the outline (negative: inside)
    assert beyond_um.max() > BLEB_REACH_UM[0] and beyond_um.max() < BLEB_REACH_UM[1] + 0.5
    thickness_um = amounts / (body.density_per_um3 * BLEB_GRID_UM**2)
    assert np.all(thickness_um > 0) and thickness_um.max() <= BLEB_HEIGHT_RANGE_UM[1] + 1e-9
    deep = beyond_um < -BLEB_ROOT_INSIDE_UM  # where a lobe overlaps the thin cell edge, it only tops it up
    assert beyond_um.min() > -5.0 and thickness_um[deep].sum() < 0.1 * thickness_um.sum()
    _, cell_top_um = body.column_um(dx, dy, rho)
    assert np.all(positions_um[:, 2] >= cell_top_um / 2)  # only above the cell's own cytosol
    assert 0.0 < positions_um[:, 2].min()


def test_stress_moves_mitochondria_without_creating_or_losing_any():
    specimen = _live_specimen()
    levels = np.zeros((len(specimen.living_cells), 2))
    assert stress_changes(specimen.living_cells, specimen.clouds[0], levels) == {}
    levels[3] = (1.0, 0.5)
    changes = stress_changes(specimen.living_cells, specimen.clouds[0], levels)
    assert set(changes) == {"mCherry", "EGFP"}
    assert changes["mCherry"].fluorophores.sum() == pytest.approx(0.0, abs=1e-6)
    assert np.all(changes["EGFP"].fluorophores > 0)


def test_signs_appear_in_quarter_steps_and_at_most_every_few_seconds():
    microscope = VirtualMicroscope()
    tracker, index, center_um = _central_cell(microscope)
    assert not microscope.update_stress(LIVE)  # healthy: nothing to show
    microscope.illuminate([(_settings("DAPI", stage_xy_um=center_um), 1.0)], 2.0, bleach=False)
    microscope.let_time_pass(PHOTOTOXIC_ONSET_S / DAMAGE_STEPS)
    assert microscope.update_stress(LIVE)
    assert microscope.stress_levels(LIVE)[index, 0] == 1 / DAMAGE_STEPS
    microscope.let_time_pass(PHOTOTOXIC_ONSET_S / DAMAGE_STEPS)
    assert not microscope.update_stress(LIVE, min_interval_s=1000.0)  # too soon after the last update
    assert microscope.update_stress(LIVE, min_interval_s=0.0)
    assert microscope.stress_levels(LIVE)[index, 0] == 2 / DAMAGE_STEPS
    assert microscope.stress_levels(FIXED) is None and not microscope.update_stress(FIXED)


def test_light_damage_changes_the_image_but_without_bleaching():
    microscope = VirtualMicroscope()
    _, _, center_um = _central_cell(microscope)
    mito = replace(_settings("mCherry", stage_xy_um=center_um), focus_um=0.8, exposure_ms=300.0, laser_power_mw=1.0)
    before = microscope.mean_photon_image(mito)
    microscope.illuminate([(_settings("DAPI", stage_xy_um=center_um), 1.0)], 10.0, bleach=False)
    assert microscope.fluorescence_remaining(mito) == {"mCherry": 1.0}  # bleaching off: no fading
    microscope.let_time_pass(2 * PHOTOTOXIC_ONSET_S)
    assert microscope.update_stress(LIVE)
    after = microscope.mean_photon_image(mito)
    assert after.sum() == pytest.approx(before.sum(), rel=0.1)  # same molecules, moved (a few in or out of view)
    assert np.abs(after - before).sum() > 0.05 * before.sum()  # clearly different structure (haze stays)


# --- Status for readouts and warnings -----------------------------------------

def test_status_predicts_when_cells_in_view_will_be_damaged():
    microscope = VirtualMicroscope()
    assert microscope.phototoxicity_status([(replace(_settings(), specimen_name=FIXED), 1.0)]) is None
    tracker, index, center_um = _central_cell(microscope)
    live_view = [(_settings(stage_xy_um=center_um), 1.0)]
    status = microscope.phototoxicity_status(live_view)
    assert status.cells_in_view >= 1 and status.max_dose_j_per_cm2 == 0.0
    assert 20.0 < status.seconds_to_damage < 40.0  # default power at 100x: ~half a minute
    microscope.illuminate(live_view, 10.0)
    later = microscope.phototoxicity_status(live_view)
    assert later.seconds_to_damage == pytest.approx(status.seconds_to_damage - 10.0, rel=0.02)
    half_duty = microscope.phototoxicity_status([(live_view[0][0], 0.5)])  # e.g. one of two channels
    assert half_duty.dose_rate_j_per_cm2_s == pytest.approx(later.dose_rate_j_per_cm2_s / 2)


def test_status_counts_stressed_cells_and_warnings_can_be_filled_in():
    microscope = VirtualMicroscope()
    _, _, center_um = _central_cell(microscope)
    dapi_view = [(_settings("DAPI", stage_xy_um=center_um), 1.0)]
    microscope.illuminate(dapi_view, 20.0, bleach=False)
    microscope.let_time_pass(10.0)
    status = microscope.phototoxicity_status(dapi_view)
    assert status.fragmenting_cells >= 1 and status.blebbing_cells >= 1
    assert status.max_dose_j_per_cm2 > BLEBBING_DOSE_J_PER_CM2
    text = PHOTOTOXICITY_WARNINGS["damaged"].format(
        fragmenting=status.fragmenting_cells, cells=status.cells_in_view, dose=status.max_dose_j_per_cm2,
        blebbing=PHOTOTOXICITY_WARNINGS["blebbing"].format(blebbing=status.blebbing_cells),
        sign=PHOTOTOXICITY_WARNINGS["sign"],
    )
    assert "blebbing" in text and "{" not in text and status.mitochondria_labelled
    assert "{" not in PHOTOTOXICITY_WARNINGS["soon"].format(seconds=12.3, onset=PHOTOTOXICITY_WARNINGS["onset"])


def test_mrna_cells_report_that_their_mitochondria_are_not_labelled():
    microscope = VirtualMicroscope()
    settings = replace(_settings(), specimen_name=MRNA_CELLS)
    status = microscope.phototoxicity_status([(settings, 1.0)])
    assert status is not None and not status.mitochondria_labelled
    texts = (PHOTOTOXICITY_WARNINGS["damaged"].format(fragmenting=1, cells=1, dose=1.0, blebbing="",
                                                      sign=PHOTOTOXICITY_WARNINGS["sign_unlabelled"]),
             PHOTOTOXICITY_WARNINGS["soon"].format(seconds=9.0, onset=PHOTOTOXICITY_WARNINGS["onset_unlabelled"]))
    assert all("mitochondria" not in text and "{" not in text for text in texts)
