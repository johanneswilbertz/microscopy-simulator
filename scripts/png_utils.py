"""Minimal PNG writing and color maps for preview scripts (standard library + NumPy only)."""

import struct
import zlib
from pathlib import Path

import numpy as np

LOG_DECADES = 4.0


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


def to_gray_rgb(intensity: np.ndarray, vmax: float | None = None) -> np.ndarray:
    """Linear grayscale display, scaled so vmax (default: the image maximum) is white."""
    vmax = intensity.max() if vmax is None else vmax
    gray = np.clip(intensity / vmax, 0.0, 1.0)
    return (np.repeat(gray[..., None], 3, axis=-1) * 255).astype(np.uint8)
