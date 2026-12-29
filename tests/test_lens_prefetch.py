"""U12: while the student is idle, the diffraction integrals of the lenses they may pick next are computed
(VirtualMicroscope.prefetch_optics), and the view's own prefetch finishes."""

import pytest

from microscope_sim import imaging
from microscope_sim.microscope import FIXED_CELLS, PREFETCH_PROFILES_FRACTION, AcquisitionSettings, VirtualMicroscope

DRY_40X, OIL_63X = "40x / 0.75 Dry", "63x / 1.40 Oil"


def _settings(lens, medium):
    return AcquisitionSettings(FIXED_CELLS, lens, 1.5, 0.5, 100.0, immersion_name=medium)


def _ready(microscope, settings):
    microscope.set_view([settings])
    while not microscope.frame_ready(settings):
        microscope.build_optics([settings], 300.0)


def _idle(microscope, settings, slices=400):
    """Prefetch as the app does while idle: the view first, then the next lenses; the number of slices."""
    for n in range(slices):
        if microscope.prefetch(settings, 300.0) and microscope.prefetch_optics(settings, 300.0):
            return n
    raise AssertionError(f"the idle prefetch did not finish in {slices} slices")


@pytest.fixture(scope="module")
def after_idle():
    """The 40x dry lens on fixed cells under air (the app's start), after the idle prefetch."""
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    settings = _settings(DRY_40X, "Air")
    _ready(microscope, settings)
    _idle(microscope, settings)
    return microscope, settings


def test_the_view_prefetch_finishes_and_keeps_the_views_own_optics():
    """63x oil, fixed cells under GFP: faint DAPI and mCherry bleed-through are drawn by the light engine.
    The prefetch once built full imagers for them too, which pushed EGFP's optics out of the budget after
    ~20 slices; from then on it returned 'not done' at once, forever."""
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    settings = _settings(OIL_63X, "Immersion oil")
    _ready(microscope, settings)
    assert microscope.light_dyes(settings)  # the case that failed: bleed-through on the light engine
    slices = next(n for n in range(200) if microscope.prefetch(settings, 300.0))
    assert slices < 100
    assert microscope.frame_ready(settings)


def test_the_next_lenses_are_the_turret_with_the_medium_on_the_slide(after_idle):
    microscope, settings = after_idle
    names = [s.objective_name for s in microscope.likely_next_settings(settings)]
    assert DRY_40X not in names and OIL_63X in names and not any("Ph" in n for n in names)
    assert {s.immersion_name for s in microscope.likely_next_settings(settings)} == {"Air"}  # the drop stays (B13)
    in_air = _settings(OIL_63X, "Air")  # an oil lens without oil: next, its own medium on the same lens
    first = microscope.likely_next_settings(in_air)[0]
    assert (first.objective_name, first.immersion_name) == (OIL_63X, None)


def test_a_prefetched_lens_needs_no_new_diffraction_integral(after_idle, monkeypatch):
    """After the idle prefetch, switching to the 63x (in air, as the student first does) computes no
    diffraction integral: the slowest part of a first-use wait (6.4 of 7.9 s in the browser)."""
    microscope, _ = after_idle
    calls = []
    original = imaging.ProfileBuilder.advance
    monkeypatch.setattr(imaging.ProfileBuilder, "advance",
                        lambda self, *a, **k: calls.append(1) or original(self, *a, **k))
    nxt = _settings(OIL_63X, "Air")
    assert all(table.done for table in microscope._shared_profiles_of(nxt))
    _ready(microscope, nxt)
    assert calls == []


def test_the_prefetch_stays_within_its_budget_and_keeps_the_views_tables(monkeypatch):
    """With a small profile budget the prefetch stops starting tables at PREFETCH_PROFILES_FRACTION of
    it (it never makes room: a table pushed out would be computed again, forever; the one being finished
    may still add its few MB) and keeps the view's own tables; once oil is on the slide, the
    tables kept are only those of the view and of the lenses now likely (some lenses, e.g. the 10x dry,
    do not reach the drop: their tables are the same under air and oil)."""
    microscope = VirtualMicroscope(seed=0, memory_budget_mb=400.0)
    monkeypatch.setattr(microscope._imagers, "PROFILE_CACHE_MB", 12.0)

    def kept():
        return {id(p) for p in microscope._imagers._profiles.values()}

    def tables(frames):
        return {id(t) for s in frames for t in microscope._shared_profiles_of(s)}

    def within_budget():
        largest_mb = max(p.nbytes for p in microscope._imagers._profiles.values()) / 1e6
        return microscope._imagers.profiles_mb <= PREFETCH_PROFILES_FRACTION * 12.0 + largest_mb

    settings = _settings(DRY_40X, "Air")
    _ready(microscope, settings)
    _idle(microscope, settings)
    assert within_budget() and tables([settings]) <= kept()
    oil = _settings(DRY_40X, "Immersion oil")
    _ready(microscope, oil)
    _idle(microscope, oil)
    assert kept() <= tables([oil, *microscope.likely_next_settings(oil)])
    assert tables([oil]) <= kept() and within_budget()
