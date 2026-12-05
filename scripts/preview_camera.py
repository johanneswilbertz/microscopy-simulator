"""Save PNG previews of camera effects on the cell culture at 63x (focus 1.5 µm).

Run from the repository root:

    .venv\\Scripts\\python scripts\\preview_camera.py

Writes output/camera_63x.png, a 2 x 3 montage (each panel 512 x 512):
  top:    dim (0.005 mW, 20 ms) | good (0.1 mW, 100 ms) | too bright (2 mW, 200 ms, Hi/Lo LUT)
  bottom: dim, 2x2 binned       | good, raw 16-bit display (0 .. 65,535) | too bright, auto contrast
All panels use auto contrast unless stated otherwise.
"""

from pathlib import Path

import numpy as np

from microscope_sim.camera import acquire_frame, is_saturated
from microscope_sim.display import auto_contrast_limits, full_range_limits, to_display_rgb
from microscope_sim.imaging import ImagingSetup, WidefieldImager
from microscope_sim.photon_budget import photons_per_fluorophore
from microscope_sim.presets import EGFP, OBJECTIVES, SCMOS_CAMERA
from microscope_sim.specimens import cell_culture
from png_utils import write_png_rgb

OUTPUT_DIR = Path("output")
GAP_PX = 6


def record(image, objective, power_mw, exposure_ms, binning=1, seed=0):
    k = photons_per_fluorophore(EGFP, objective, power_mw, exposure_ms, SCMOS_CAMERA.pixel_size_um, 512)
    return acquire_frame(image * k, SCMOS_CAMERA, np.random.default_rng(seed), binning)


def panel(adu, limits=None, hilo=False):
    black, white = limits or auto_contrast_limits(adu)
    rgb = to_display_rgb(adu, black, white, SCMOS_CAMERA, hilo)
    scale = 512 // rgb.shape[0]
    return rgb.repeat(scale, axis=0).repeat(scale, axis=1)  # binned frames shown at the same size


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    objective = OBJECTIVES["63x / 1.40 Oil"]
    imager = WidefieldImager(ImagingSetup(objective, EGFP.emission_wavelength_nm), cell_culture(seed=1),
                             focus_range_um=(0.5, 2.5))
    image = imager.image_at(1.5)
    dim, good, bright = (record(image, objective, p, t) for p, t in ((0.005, 20), (0.1, 100), (2.0, 200)))
    dim_binned = record(image, objective, 0.005, 20, binning=2)
    panels = [
        [panel(dim), panel(good), panel(bright, hilo=True)],
        [panel(dim_binned), panel(good, full_range_limits(SCMOS_CAMERA)), panel(bright)],
    ]
    gap_v = np.zeros((512, GAP_PX, 3), np.uint8)
    rows = [np.concatenate([row[0], gap_v, row[1], gap_v, row[2]], axis=1) for row in panels]
    montage = np.concatenate([rows[0], np.zeros((GAP_PX, rows[0].shape[1], 3), np.uint8), rows[1]])
    write_png_rgb(OUTPUT_DIR / "camera_63x.png", montage)
    for name, adu in (("dim", dim), ("good", good), ("bright", bright)):
        print(f"{name:6s}: max {adu.max():5d} ADU, saturated pixels {is_saturated(adu, SCMOS_CAMERA).sum()}")
    print("-> output/camera_63x.png")


if __name__ == "__main__":
    main()
