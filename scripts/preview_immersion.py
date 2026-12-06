r"""Save a PNG comparing correct and wrong immersion media (cultured cells, focus 1.5 um).

Run from the repository root:

    .venv\Scripts\python scripts\preview_immersion.py

Writes output/immersion.png, four camera frames (auto contrast each, 1 mW, 100 ms):
  63x oil with oil | 63x oil without oil | 40x dry without oil | 40x dry dipped in oil
"""

from pathlib import Path

import numpy as np

from microscope_sim.display import auto_contrast_limits, to_display_rgb
from microscope_sim.microscope import SPECIMEN_FACTORIES, AcquisitionSettings, VirtualMicroscope
from png_utils import write_png_rgb

CASES = [("63x / 1.40 Oil", "Immersion oil"), ("63x / 1.40 Oil", "Air"),
         ("40x / 0.75 Dry", "Air"), ("40x / 0.75 Dry", "Immersion oil")]


def main() -> None:
    Path("output").mkdir(exist_ok=True)
    microscope = VirtualMicroscope(seed=0)
    tiles = []
    for objective, medium in CASES:
        settings = AcquisitionSettings(list(SPECIMEN_FACTORIES)[0], objective, 1.5, 1.0, 100.0,
                                       immersion_name=medium)
        frame = microscope.acquire(settings)
        tiles.append(to_display_rgb(frame, *auto_contrast_limits(frame), microscope.camera))
        print(f"{objective} + {medium:13s}: max {frame.max():6d} ADU, "
              f"NA_eff {microscope.effective_numerical_aperture(settings):.2f}, "
              f"{microscope.rms_aberration_waves(settings):.1f} waves rms")
    gap = np.zeros((512, 6, 3), np.uint8)
    write_png_rgb(Path("output/immersion.png"),
                  np.concatenate([tiles[0], gap, tiles[1], gap, tiles[2], gap, tiles[3]], axis=1))
    print("-> output/immersion.png")


if __name__ == "__main__":
    main()
