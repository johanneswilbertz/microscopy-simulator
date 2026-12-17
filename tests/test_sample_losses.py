"""B22c: light lost in thick samples (depth.py): ballistic emission exp(-z / l) plus a diffuse glow."""

import numpy as np
import pytest

from microscope_sim.depth import ballistic_fraction
from microscope_sim.imaging import ImagingSetup, WidefieldImager
from microscope_sim.microscope import SPECIMEN_FACTORIES, VirtualMicroscope
from microscope_sim.presets import OBJECTIVES, SCATTERING_LENGTH_520NM_UM, WATER
from microscope_sim.specimens import Bead, Specimen

SETUP = ImagingSetup(OBJECTIVES["40x / 1.20 Water"], 520.0, image_size_px=128, padding_px=32, lens_medium=WATER,
                     sample_index=WATER.refractive_index)


def test_ballistic_fraction_falls_exponentially_and_red_reaches_deeper():
    assert ballistic_fraction([0.0, 50.0, 100.0], 50.0, 520.0) == pytest.approx([1.0, np.exp(-1), np.exp(-2)])
    assert ballistic_fraction([-2.0], 50.0, 520.0) == pytest.approx([1.0])  # below the coverslip surface
    assert np.all(ballistic_fraction([30.0, 80.0], None, 520.0) == 1.0)  # clear sample
    assert ballistic_fraction([100.0], 50.0, 610.0)[0] > ballistic_fraction([100.0], 50.0, 520.0)[0]


def _image(scattering_length_um, z_um=20.0):
    specimen = Specimen("bead", beads=(Bead((0.0, 0.0, z_um), 2000.0),), medium=WATER,
                        scattering_length_um=scattering_length_um)
    imager = WidefieldImager(SETUP, specimen, (z_um - 2.0, z_um + 2.0))
    return imager, imager.image_at(z_um)


def test_a_deep_point_keeps_its_ballistic_peak_and_its_light():
    """The sharp image keeps exp(-z / l) of its peak; the scattered rest is a broad glow, so the total
    light on the whole (padded) grid is conserved."""
    clear_imager, clear = _image(None)
    hazy_imager, hazy = _image(20.0)
    assert hazy.max() / clear.max() == pytest.approx(np.exp(-1.0), rel=0.02)
    k = 20.0 / SETUP.z_step_um
    total = [abs(im._spectrum_at_lattice(int(round(k)))[0, 0]) for im in (clear_imager, hazy_imager)]
    assert total[1] == pytest.approx(total[0], rel=2e-3)  # the OTF keeps ~99.9 % on the grid, the glow 100 %


def test_thick_specimens_scatter_and_cell_cultures_do_not():
    microscope = VirtualMicroscope(seed=0)
    lengths = {name: microscope.specimen(name).scattering_length_um for name in SPECIMEN_FACTORIES}
    assert lengths["Fixed cells (DAPI, EGFP, mCherry)"] is None
    assert lengths[next(n for n in lengths if n.startswith("Thick bead block"))] == SCATTERING_LENGTH_520NM_UM["agarose gel"]
    assert lengths[next(n for n in lengths if n.startswith("Zebrafish"))] == SCATTERING_LENGTH_520NM_UM["zebrafish embryo"]
    dye = microscope.dye_specimen(next(n for n in lengths if n.startswith("Zebrafish")), "EGFP")
    assert dye.scattering_length_um == SCATTERING_LENGTH_520NM_UM["zebrafish embryo"]  # kept per dye
