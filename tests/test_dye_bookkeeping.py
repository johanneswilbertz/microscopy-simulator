"""Per-frame dye bookkeeping is cached (code review batch 1): same answers, bounded memory."""

from dataclasses import replace

import pytest

from microscope_sim.microscope import PHOTON_CACHE_SIZE, SPECIMEN_FACTORIES, AcquisitionSettings, VirtualMicroscope
from microscope_sim.specimens import Specimen

CELLS = "Fixed cells (DAPI, EGFP, mCherry)"


def _settings(name=CELLS, **changes):
    return replace(AcquisitionSettings(name, "40x / 0.75 Dry", 1.5, 0.1, 100.0), **changes)


@pytest.mark.parametrize("name", list(SPECIMEN_FACTORIES))
def test_cached_labels_are_the_dyes_of_the_specimen(name):
    specimen = VirtualMicroscope(seed=0).specimen(name)
    objects = (*specimen.beads, *specimen.ellipsoids, *specimen.blobs, *specimen.clouds, *specimen.filaments,
               *specimen.spheres, *specimen.layers)
    assert specimen.labels == tuple(sorted({o.label for o in objects}))
    assert specimen.labels is specimen.labels  # computed once


def test_cached_photons_equal_a_fresh_computation_and_are_copies():
    microscope = VirtualMicroscope(seed=0)
    for settings in (_settings(), _settings(laser_power_mw=1.0), _settings(lasers_on_nm=(405.0, 488.0),
                                                                           laser_power_mw=(0.5, 0.1))):
        assert microscope.dye_photons(settings) == microscope._compute_dye_photons(settings)
    photons = microscope.dye_photons(_settings())
    photons["EGFP"] = -1.0  # a caller changing its copy must not change the cache
    assert microscope.dye_photons(_settings())["EGFP"] > 0.0


def test_photon_cache_stays_bounded_while_focusing():
    microscope = VirtualMicroscope(seed=0)
    for i in range(3 * PHOTON_CACHE_SIZE):
        microscope.dye_photons(_settings(focus_um=0.01 * i))
    assert len(microscope._photons) == PHOTON_CACHE_SIZE


def test_one_frames_bookkeeping_computes_the_photons_once(monkeypatch):
    """Deciding which dyes to draw, and with which engine, asks for the photons many times."""
    microscope = VirtualMicroscope(seed=0)
    settings = _settings()
    calls = []
    original = microscope._compute_dye_photons
    monkeypatch.setattr(microscope, "_compute_dye_photons", lambda s: calls.append(s) or original(s))
    microscope.set_view([settings])
    for _ in range(3):
        microscope.exact_dyes(settings), microscope.light_dyes(settings), microscope.needs_preview(settings)
    assert calls == [settings]
    assert isinstance(Specimen.__dict__["labels"], type(Specimen.__dict__["_hash"]))  # both cached_property
