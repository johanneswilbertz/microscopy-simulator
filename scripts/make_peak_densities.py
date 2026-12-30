r"""Precompute the thick specimens' peak dye densities (VirtualMicroscope.dye_peak_density_per_um2).

Which dyes a view draws (visible_dyes, exact_dyes) depends on each dye's peak molecules per um^2, found by
rasterizing the dye over the slide: 0.1-0.4 s per dye of a thick specimen (Arabidopsis 1.7 s in all),
unsliced, before a first view and before the idle build of the next thick specimen's optics. The values
depend only on the specimen, so they are computed here once and shipped in
src/microscope_sim/peak_densities.py. Run again after changing a thick specimen (tests/test_peak_densities.py
recomputes them and fails on a stale table). From the repository root:

    .venv\Scripts\python scripts\make_peak_densities.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microscope_sim.microscope import THICK_SPECIMENS, VirtualMicroscope  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "src" / "microscope_sim" / "peak_densities.py"


def computed_densities() -> dict[tuple[str, str], float]:
    """(specimen, dye) -> peak molecules per um^2, computed live (no table)."""
    microscope = VirtualMicroscope(seed=0, peak_density_table={})
    return {(name, label): microscope.dye_peak_density_per_um2(name, label)
            for name in THICK_SPECIMENS for label in microscope.specimen(name).labels}


def main() -> None:
    rows = "".join(f"    {key!r}: {value!r},\n" for key, value in computed_densities().items())
    OUT.write_text('"""Peak dye densities of the thick specimens (molecules per um^2), written by\n'
                   'scripts/make_peak_densities.py: do not edit."""\n\nDENSITIES = {\n' + rows + "}\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
