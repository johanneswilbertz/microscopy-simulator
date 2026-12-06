"""Save PNG previews of widefield images of the synthetic cell culture (~50 % confluent).

Run from the repository root:

    .venv\\Scripts\\python scripts\\preview_imaging.py

For each objective, two images are written to output/:
  cell_<obj>_focus.png  2 x 2 focus series: on the glass (0.3 µm), mid-nucleus,
                        top of the cells (3 µm) and 2 µm above them, on one shared
                        brightness scale so the haze is comparable.
  cell_<obj>_xz.png     side view through the field center (Z up, equal
                        µm scale in X and Z): top = true fluorophore
                        distribution, bottom = what the widefield
                        microscope records when focusing through it
                        (scaled to the 99th percentile, so the bright
                        vesicles saturate and the haze stays visible).
"""

import time
from pathlib import Path

import numpy as np

from microscope_sim.imaging import ImagingSetup, WidefieldImager
from microscope_sim.presets import OBJECTIVES
from microscope_sim.specimens import rasterize
from microscope_sim.cells import cell_culture
from png_utils import to_gray_rgb, write_png_rgb

WAVELENGTH_NM = 520.0
OUTPUT_DIR = Path("output")
GAP_PX = 6


def focus_series(imager: WidefieldImager, z_values_um: list[float]) -> np.ndarray:
    """2 x 2 montage of images at the given focus positions, shared scale."""
    images = [imager.image_at(z) for z in z_values_um]
    signal = images[1][images[1] > 0.01 * images[1].max()]  # ignore empty background
    vmax = np.percentile(signal, 99.0)
    tiles = [to_gray_rgb(image, vmax) for image in images]
    n = tiles[0].shape[0]
    gap_v = np.zeros((n, GAP_PX, 3), np.uint8)
    rows = [np.concatenate([tiles[i], gap_v, tiles[i + 1]], axis=1) for i in (0, 2)]
    gap_h = np.zeros((GAP_PX, rows[0].shape[1], 3), np.uint8)
    return np.concatenate([rows[0], gap_h, rows[1]], axis=0)


def side_view(imager: WidefieldImager, specimen) -> np.ndarray:
    """XZ sections (truth above, widefield below) at equal µm scale in X and Z."""
    s = imager.setup
    n, pixel_um = s.image_size_px, s.pixel_size_nm / 1000.0
    z_um = np.arange(-1.0, 6.5, pixel_um)[::-1]  # top row = highest Z
    truth = rasterize(specimen, s.pixel_size_nm, n, z_um[::-1])[::-1, n // 2, :]
    recorded = np.stack([imager.image_at(z)[n // 2, :] for z in z_um])
    gap = np.zeros((GAP_PX, n, 3), np.uint8)
    return np.concatenate([
        to_gray_rgb(truth, np.percentile(truth, 99.5)), gap,
        to_gray_rgb(recorded, np.percentile(recorded, 99.0)),
    ], axis=0)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    cell = cell_culture(seed=1)
    for name in ("63x / 1.40 Oil", "40x / 0.75 Dry", "10x / 0.30 Dry"):
        setup = ImagingSetup(OBJECTIVES[name], WAVELENGTH_NM)
        start = time.perf_counter()
        imager = WidefieldImager(setup, cell, focus_range_um=(-1.0, 7.0))
        setup_s = time.perf_counter() - start
        tag = name.split(" /")[0]
        write_png_rgb(OUTPUT_DIR / f"cell_{tag}_focus.png", focus_series(imager, [0.3, 1.5, 3.0, 6.5]))
        write_png_rgb(OUTPUT_DIR / f"cell_{tag}_xz.png", side_view(imager, cell))
        fov_um = setup.image_size_px * setup.pixel_size_nm / 1000
        print(f"{name}: field of view {fov_um:.0f} um, setup {setup_s:.1f} s -> "
              f"output/cell_{tag}_focus.png, output/cell_{tag}_xz.png")


if __name__ == "__main__":
    main()
