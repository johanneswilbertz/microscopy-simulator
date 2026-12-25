"""G1: the multi-channel cards a specimen starts with match the dyes it carries."""

from microscope_sim import presets
from microscope_sim.microscope import CYTOSKELETON, DEFAULT_CHANNELS, SPECIMEN_FACTORIES, default_channels


def test_every_specimen_starts_with_existing_channels():
    for name in SPECIMEN_FACTORIES:
        channels = default_channels(name)
        assert channels, name
        assert set(channels) <= set(presets.CHANNELS), (name, channels)


def test_the_cytoskeleton_starts_with_its_microtubule_channel():
    """Its microtubules carry Alexa 647 (Cy5 cube); it has no mCherry label."""
    assert default_channels(CYTOSKELETON) == ("DAPI", "GFP", "Cy5")


def test_the_mrna_cells_start_with_gfp_only():
    """MCP-GFP is their only label (N1, user 2026-12-24)."""
    from microscope_sim.microscope import MRNA_CELLS

    assert default_channels(MRNA_CELLS) == ("GFP",)


def test_other_specimens_keep_dapi_gfp_mcherry():
    """In the worm, fish and leaf the DAPI channel shows their autofluorescence: part of the lesson."""
    from microscope_sim.microscope import MRNA_CELLS

    for name in SPECIMEN_FACTORIES:
        if name not in (CYTOSKELETON, MRNA_CELLS):
            assert default_channels(name) == DEFAULT_CHANNELS
