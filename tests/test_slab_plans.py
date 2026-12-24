"""U11: the thick-specimen plans the app's default settings ask for are precomputed (scripts/make_slab_plans.py),
so a lens or dye change does not freeze the app for a plan search (0.5-3.6 s per dye, ~5 s on the
spinning disk in the browser)."""

import sys
from pathlib import Path

import pytest

import microscope_sim.slab_imaging as slab_imaging
from microscope_sim.microscope import VirtualMicroscope
from microscope_sim.slab_imaging import cached_plan, plan_slab, plan_table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_slab_plans import table_setups  # noqa: E402


@pytest.fixture(scope="module")
def setups():
    return table_setups(VirtualMicroscope(seed=0))


def _kind(setup) -> str:
    confocal = setup.confocal
    return "widefield" if confocal is None else "disk" if confocal.disk_pitch_ratio else "point scan"


def test_the_table_holds_every_plan_the_default_settings_ask_for(setups):
    """A new lens, dye, medium or microscope changes the keys: then run scripts/make_slab_plans.py."""
    missing = sorted(key for key in setups if key not in plan_table())
    assert not missing, f"{len(missing)} of {len(setups)} plans missing: run scripts/make_slab_plans.py"


@pytest.mark.parametrize("kind", ["widefield", "disk", "point scan"])
def test_the_table_agrees_with_a_fresh_search(setups, kind):
    """A sample of each kind searched again: a change to the optics, PSF or plan code makes the table stale
    (then run scripts/make_slab_plans.py)."""
    key = min(k for k, (setup, _) in setups.items() if _kind(setup) == kind)
    plan = plan_slab(*setups[key])
    expected = plan_table()[key]
    assert (None if plan is None else [plan.coarse_factor, plan.half_width_um, plan.ramp_um]) == expected


def test_a_setup_in_the_table_is_not_searched(setups, monkeypatch):
    setup, depth_um = setups[min(setups)]
    monkeypatch.setattr(slab_imaging, "plan_slab", lambda *args: pytest.fail("searched although in the table"))
    cached_plan.cache_clear()
    try:
        cached_plan(setup, depth_um)
    finally:
        cached_plan.cache_clear()
