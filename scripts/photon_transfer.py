r"""Measure the camera's gain, read noise, offset and full well (lab experiment E3, PROJECT.md H4).

Record with the real camera (same readout mode as for imaging, e.g. standard scan, 16 bit,
no binning; no objective-specific settings matter):

1. dark.tif: at least 2 frames with the shutter closed, short exposure (e.g. 10 ms).
2. flat_*.tif: at least 2 frames each of an even, featureless field at increasing
   brightness, from a few hundred ADU above the offset to beyond saturation
   (e.g. 8-15 levels, changing the exposure time or the lamp). An empty slide in
   transmitted light, or a fluorescent plastic slide, both work.

Each file is a multi-page TIFF (a stack); the first two pages are used. Then run from
the repository root:

    .venv\Scripts\python scripts\photon_transfer.py dark.tif flat_*.tif [--roi 512]

It prints the values and a line for the shared camera, presets.SCMOS_CAMERA (ask first: PROJECT.md H4). `--roi`
uses a central square (pixels) of each frame: the evenly lit middle of the field.
"""

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from microscope_sim.photon_transfer import photon_transfer  # noqa: E402


def read_pair(path: str, roi_px: int | None) -> tuple[np.ndarray, np.ndarray]:
    """The first two pages of a TIFF stack, cropped to a central square if `roi_px`."""
    with Image.open(path) as stack:
        pages = [np.array(page, dtype=np.float64) for _, page in zip(range(2), ImageSequence.Iterator(stack))]
    if len(pages) < 2:
        sys.exit(f"{path}: needs at least 2 frames (a multi-page TIFF)")
    if roi_px:
        h, w = pages[0].shape
        top, left = max(0, (h - roi_px) // 2), max(0, (w - roi_px) // 2)
        pages = [p[top:top + roi_px, left:left + roi_px] for p in pages]
    return pages[0], pages[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dark", help="TIFF stack with >= 2 dark frames")
    parser.add_argument("flats", nargs="+", help="TIFF stacks with >= 2 flat frames each (wildcards allowed)")
    parser.add_argument("--roi", type=int, default=None, help="central square in pixels")
    args = parser.parse_args()
    flat_paths = sorted({p for pattern in args.flats for p in (glob.glob(pattern) or [pattern])})
    result = photon_transfer(read_pair(args.dark, args.roi), [read_pair(p, args.roi) for p in flat_paths])
    print("level  signal (ADU)  variance (ADU^2)")
    for path, s, v in zip(flat_paths, result.signals_adu, result.variances_adu2):
        print(f"{Path(path).name:>20}  {s:10.1f}  {v:12.1f}")
    print(f"\ngain        {result.gain_e_per_adu:.3f} e-/ADU")
    print(f"read noise  {result.read_noise_e:.2f} e- rms")
    print(f"offset      {result.offset_adu:.1f} ADU")
    full_well = "not reached (add brighter levels)" if result.full_well_e is None else f">= {result.full_well_e:,.0f} e-"
    print(f"full well   {full_well}")
    print(f"\npresets.py: gain_e_per_adu={result.gain_e_per_adu:.3f}, read_noise_e={result.read_noise_e:.2f}, "
          f"offset_adu={round(result.offset_adu)}")


if __name__ == "__main__":
    main()
