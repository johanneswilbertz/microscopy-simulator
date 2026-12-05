"""Turning raw camera data into a screen image (display only, the data are unchanged).

A 16-bit camera records 0 .. 65,535 grey levels, a screen shows 0 .. 255.
The display maps a chosen black level -> 0 and white level -> 255 linearly
(contrast stretching). This changes only what the student sees, never the
measured values: a stretched dim image is still noisy, and a saturated pixel
stays saturated.

Hi/Lo look-up table: detector-saturated pixels (information lost) are shown
in red, pixels at 0 ADU (signal below the digitizer range) in blue, so
clipping is visible even when the display stretch hides it.
"""

import numpy as np

from .presets import Camera

HI_COLOR_RGB = (255, 0, 0)
LO_COLOR_RGB = (0, 0, 255)


def full_range_limits(camera: Camera) -> tuple[float, float]:
    """Raw display: black = 0, white = the camera's largest value (65,535 for 16 bit)."""
    return 0.0, float(camera.max_adu)


def auto_contrast_limits(
    adu: np.ndarray, low_percentile: float = 0.1, high_percentile: float = 99.9
) -> tuple[float, float]:
    """Stretch between two percentiles of the image (like 'auto' in acquisition software)."""
    sample = adu[::2, ::2]  # a quarter of the pixels is plenty and 4x faster
    black, white = np.percentile(sample, (low_percentile, high_percentile))
    return float(black), float(max(white, black + 1.0))


def to_display_rgb(
    adu: np.ndarray,
    black_adu: float,
    white_adu: float,
    camera: Camera,
    hilo: bool = False,
) -> np.ndarray:
    """Linear grey display of raw ADU, optionally with the Hi/Lo LUT. Returns (H, W, 3) uint8."""
    scale = 255.0 / max(white_adu - black_adu, 1e-9)
    gray = np.clip((adu.astype(np.float32) - black_adu) * scale, 0.0, 255.0).astype(np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    if hilo:
        rgb[adu >= camera.max_adu] = HI_COLOR_RGB
        rgb[adu <= 0] = LO_COLOR_RGB
    return rgb
