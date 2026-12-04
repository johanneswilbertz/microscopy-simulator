"""Save PNG previews of the widefield PSF for each objective preset.

Run from the repository root:

    .venv\\Scripts\\python scripts\\preview_psf.py

Each image shows two panels with the same physical scale in X, Y and Z:
  left:  XY cross-section at focus (Airy pattern with rings)
  right: XZ cross-section through the optical axis (Z points up)
Intensity is shown on a logarithmic scale over 4 decades using a "hot"
color map, so faint rings and out-of-focus blur stay visible.
"""

import struct
import zlib
from pathlib import Path

import numpy as np

from microscope_sim import optics
from microscope_sim.presets import OBJECTIVES
from microscope_sim.psf import psf_3d, radial_psf

WAVELENGTH_NM = 520.0  # GFP emission
PANEL_PX = 256
GAP_PX = 6
LOG_DECADES = 4.0
OUTPUT_DIR = Path("output")


def write_png_rgb(path: Path, rgb: np.ndarray) -> None:
    """Write an (H, W, 3) uint8 array as a PNG using only the standard library."""
    height, width, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def to_hot_rgb(intensity: np.ndarray) -> np.ndarray:
    """Map intensity to a log-scaled black-red-yellow-white color map."""
    log_i = np.log10(np.maximum(intensity / intensity.max(), 10.0**-LOG_DECADES))
    t = (log_i + LOG_DECADES) / LOG_DECADES
    rgb = np.stack([3 * t, 3 * t - 1, 3 * t - 2], axis=-1)
    return (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)


def render_objective(objective) -> tuple[np.ndarray, float, float]:
    """Return the two-panel image and the half-widths (µm) of the XY and XZ views."""
    na = objective.numerical_aperture
    n = objective.immersion.refractive_index
    xy_half_um = 3 * optics.lateral_resolution_nm(WAVELENGTH_NM, na) / 1000.0
    xz_half_um = 2.5 * optics.axial_resolution_nm(WAVELENGTH_NM, na, n) / 1000.0

    xy_pixel_nm = 2000.0 * xy_half_um / PANEL_PX
    xy = psf_3d(objective, WAVELENGTH_NM, xy_pixel_nm, [0.0], size_px=PANEL_PX)[0]

    axis_um = np.linspace(-xz_half_um, xz_half_um, PANEL_PX)
    xz = radial_psf(np.abs(axis_um) * 1000.0, axis_um[::-1], WAVELENGTH_NM, na, n)

    gap = np.zeros((PANEL_PX, GAP_PX, 3), dtype=np.uint8)
    image = np.concatenate([to_hot_rgb(xy), gap, to_hot_rgb(xz)], axis=1)
    return image, xy_half_um, xz_half_um


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    for objective in OBJECTIVES.values():
        image, xy_half_um, xz_half_um = render_objective(objective)
        filename = "psf_" + objective.name.split(" /")[0] + ".png"
        write_png_rgb(OUTPUT_DIR / filename, image)
        print(
            f"{OUTPUT_DIR / filename}: {objective.name}  |  "
            f"XY panel {2 * xy_half_um:.2f} um wide  |  "
            f"XZ panel {2 * xz_half_um:.1f} um wide and tall"
        )


if __name__ == "__main__":
    main()
