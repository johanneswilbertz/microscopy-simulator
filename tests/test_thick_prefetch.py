"""Thick specimens' coverslip optics (SlabOptics at depth 0): shared between specimens with the same lens
setup and slab plan, and built while idle for the next thick specimen in the menu
(VirtualMicroscope.prefetch_thick_optics)."""

import numpy as np
import pytest

from microscope_sim import slab_imaging
from microscope_sim.microscope import (
    ARABIDOPSIS, BEAD_BLOCK, FIXED_CELLS, SPECIMEN_FACTORIES, THICK_PREFETCH_MB, THICK_SPECIMENS, WORM, ZEBRAFISH,
    AcquisitionSettings, VirtualMicroscope,
)
from microscope_sim.presets import THICK_SPECIMEN_UM

DRY_40X = "40x / 0.75 Dry"


def _settings(name):
    return AcquisitionSettings(name, DRY_40X, 1.5, 0.5, 100.0, immersion_name="Air")


def _ready(microscope, settings):
    microscope.set_view([settings])
    while not microscope.frame_ready(settings):
        microscope.build_optics([settings], 300.0)
    return microscope.mean_photon_image(settings)


def _idle(microscope, settings, slices=400):
    """Prefetch as the app does while idle: the view, the next lenses, then the next thick specimen."""
    for _ in range(slices):
        if (microscope.prefetch(settings, 300.0) and microscope.prefetch_optics(settings, 300.0)
                and microscope.prefetch_thick_optics(settings, 300.0)):
            return
    raise AssertionError(f"the idle prefetch did not finish in {slices} slices")


def _coverslip_optics(microscope, settings):
    return [microscope._imagers.optics(microscope._optics_key(settings, label)) for label in microscope.exact_dyes(settings)]


def test_the_thick_specimens_are_those_deeper_than_the_slide_range():
    microscope = VirtualMicroscope(seed=0)
    deep = {name for name in SPECIMEN_FACTORIES
            if np.diff(microscope.focus_range_um(name))[0] > THICK_SPECIMEN_UM}
    assert deep == set(THICK_SPECIMENS)


def test_the_next_thick_specimen_is_the_next_one_down_the_menu():
    microscope = VirtualMicroscope(seed=0)
    following = {name: microscope.next_thick_settings(_settings(name)).specimen_name
                 for name in (FIXED_CELLS, WORM, ZEBRAFISH, ARABIDOPSIS)}
    assert following == {FIXED_CELLS: BEAD_BLOCK, WORM: ZEBRAFISH, ZEBRAFISH: ARABIDOPSIS, ARABIDOPSIS: BEAD_BLOCK}
    assert microscope.next_thick_settings(_settings(WORM)).focus_um == 1.5  # a new slide starts at the coverslip


def test_a_shared_table_gives_the_same_image_as_its_own():
    """Arabidopsis after the zebrafish (same EGFP setup and plan, smaller offset) reuses the zebrafish's
    table and draws the same image, bit for bit, as from a table of its own."""
    shared = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    _ready(shared, _settings(ZEBRAFISH))
    zebrafish_tables = {id(optics[0]) for optics in _coverslip_optics(shared, _settings(ZEBRAFISH))}
    image = _ready(shared, _settings(ARABIDOPSIS))
    assert {id(optics[0]) for optics in _coverslip_optics(shared, _settings(ARABIDOPSIS))} <= zebrafish_tables
    assert np.array_equal(image, _ready(VirtualMicroscope(seed=0, memory_budget_mb=400.0), _settings(ARABIDOPSIS)))


@pytest.fixture(scope="module")
def worm_after_idle():
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    settings = _settings(WORM)
    _ready(microscope, settings)
    _idle(microscope, settings)
    return microscope, settings


def test_the_next_thick_specimen_needs_no_new_coverslip_optics(worm_after_idle, monkeypatch):
    """After idle time on the worm, the zebrafish's coverslip optics are ready; a focus step on the worm
    (build_optics) keeps them, and the zebrafish's first view computes none."""
    microscope, worm = worm_after_idle
    _ready(microscope, AcquisitionSettings(WORM, DRY_40X, 3.0, 0.5, 100.0, immersion_name="Air"))
    assert all(optics is not None and optics[1].all() for optics in _coverslip_optics(microscope, _settings(ZEBRAFISH)))
    calls = []
    original = slab_imaging.SlabOptics.advance
    monkeypatch.setattr(slab_imaging.SlabOptics, "advance", lambda self, *a, **k: calls.append(1) or original(self, *a, **k))
    _ready(microscope, _settings(ZEBRAFISH))
    assert calls == []


def test_the_thick_prefetch_stops_at_its_cap_and_never_fills_the_cache(monkeypatch):
    """The background tables stay within THICK_PREFETCH_MB (the one being finished may add its few tens of
    MB) and stop once the imager cache is full, so the view's imagers are never pushed out."""
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    settings = _settings(WORM)
    _ready(microscope, settings)
    view_keys = set(microscope._imagers._imagers)
    monkeypatch.setattr(microscope._imagers, "memory_budget_mb", microscope._imagers.memory_mb + 10.0)
    _idle(microscope, settings)
    assert view_keys <= set(microscope._imagers._imagers)
    assert microscope._next_thick_mb() <= THICK_PREFETCH_MB
    assert not all(optics is not None and optics[1].all() for optics in _coverslip_optics(microscope, _settings(ZEBRAFISH)))
