"""Phototoxicity: light dose, wavelength weighting and the delayed stress response of living cells."""

from dataclasses import replace

import numpy as np
import pytest

from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope
from microscope_sim.phototoxicity import PhototoxicityTracker, crossing_times_s, phototoxic_weight
from microscope_sim.presets import (
    CHANNELS, MITO_FRAGMENTATION_DOSE_J_PER_CM2, PHOTOTOXIC_ONSET_S, PHOTOTOXIC_WEIGHT_PER_LINE,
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
