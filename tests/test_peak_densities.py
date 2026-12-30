"""The thick specimens' peak dye densities are precomputed (scripts/make_peak_densities.py): which dyes a
view draws depends on them, and computing them took 0.1-0.4 s per dye, unsliced."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_peak_densities import computed_densities  # noqa: E402

from microscope_sim.microscope import VirtualMicroscope  # noqa: E402
from microscope_sim.peak_densities import DENSITIES  # noqa: E402


def test_the_table_matches_the_specimens():
    """A changed thick specimen (or a new dye) makes the table stale: then run scripts/make_peak_densities.py."""
    computed = computed_densities()
    assert set(DENSITIES) == set(computed)
    for key, value in computed.items():
        assert DENSITIES[key] == pytest.approx(value, rel=1e-6), key


def test_the_microscope_uses_the_table_without_rasterizing(monkeypatch):
    import microscope_sim.microscope as microscope_module
    monkeypatch.setattr(microscope_module, "peak_column_density_per_um2", lambda *a, **k: pytest.fail("rasterized"))
    microscope = VirtualMicroscope(seed=0)
    for (name, label), value in DENSITIES.items():
        assert microscope.dye_peak_density_per_um2(name, label) == value
