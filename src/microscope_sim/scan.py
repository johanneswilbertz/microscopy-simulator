"""Timing of a point-scanning confocal (C1a, docs/DESIGN.md §3.5): dwell, flyback, frame time.

A galvo scanner moves the focused laser spot along each line of the field, pixel by pixel, and
the detector integrates for the pixel dwell time at each. In C1a the scan field is the camera field
(IMAGE_SIZE_PX x IMAGE_SIZE_PX pixels on the same grid), so widefield and confocal images of a view
compare pixel for pixel.

- **Unidirectional scan** (C1a): each line is recorded left to right; the mirror then flies back
  and turns round (FLYBACK_US), with the laser blanked. Line time = pixels x dwell + flyback.
- **Bidirectional scan** (C1b): the next line is recorded on the way back, so the mirror only turns
  round at each line end (TURNAROUND_US): ~2x the frame rate at short dwell. The light per frame
  is the same (every pixel still gets one dwell), so the image is the same; only the frame comes
  sooner and the mean dose rate is higher. A real scanner must time its two directions to the
  sub-pixel (the "phase"); the simulator assumes it is calibrated (no zipper between lines).
- **Zoom** (C1b): the scanner sweeps a smaller square, field / zoom, with the same 512 x 512 pixels:
  the pixels shrink by the zoom (finer sampling, up to the resolution's Nyquist pixel and beyond)
  and the same laser power falls on zoom^2 less area (more bleaching per area). Frame time is
  unchanged.
- **Calibration:** 512 x 512 pixels at the shortest dwell time scan at ~13 frames/s
  bidirectionally (LSM 990-class galvos; to verify). That fixes the turn-round time per line;
  unidirectionally the mirror returns at the forward speed and turns twice, so the fastest
  unidirectional frame is half as fast (~6.5 frames/s).
- **Line averaging** (N): every line is scanned N times and the results averaged: N x the frame
  time and the light dose, the noise falls by sqrt(N) (point_detector.py).
- **Light dose:** the laser lights the sample only while pixels are recorded. The fraction of the
  frame time it is on is `scan_duty`; per frame the sample gets pixels x lines x dwell x averaging
  of light (`lit_time_ms`), spread evenly over the scanned square.
- **Line time skew** (C1c): the lines are recorded one after another, top line first, so a frame
  is not a snapshot: line r shows the sample at its own time (`line_times_s`). Whatever moves while
  the scan passes is drawn at a different place in each line: a stage moved during a slow scan
  shears the picture sideways (x) or stretches or squeezes it (y) (`scanned_while_moving`).
  Single mRNAs are recorded at their line's time too (mrna.py); a spot spans only a few lines,
  scanned within milliseconds, so its own skew is invisible. Within a line the pixels follow each
  other in microseconds: no skew along a line, in either scan direction.
"""

import numpy as np
from scipy import ndimage

from .presets import IMAGE_SIZE_PX

MIN_PIXEL_DWELL_US: float = 0.2  # shortest dwell time of the galvo scanner (to verify)
BIDIRECTIONAL_FRAMES_PER_S: float = 13.0  # 512 x 512 at the shortest dwell, scanning both ways (to verify)
# Turn-round of the mirror at a line end: what is left of a bidirectional line at 13 frames/s.
TURNAROUND_US: float = 1.0e6 / (BIDIRECTIONAL_FRAMES_PER_S * IMAGE_SIZE_PX) - IMAGE_SIZE_PX * MIN_PIXEL_DWELL_US
# Unidirectional: the mirror sweeps back at the forward speed (the laser blanked) and turns twice.
FLYBACK_US: float = IMAGE_SIZE_PX * MIN_PIXEL_DWELL_US + 2.0 * TURNAROUND_US
PIXEL_DWELL_STEPS_US: tuple[float, ...] = (0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
DEFAULT_PIXEL_DWELL_US: float = 1.0
SCAN_AVERAGING_STEPS: tuple[int, ...] = (1, 2, 4, 8, 16)
PIEZO_SETTLE_S: float = 0.01  # piezo focus drive: one Z-stack step and settling (zstack.py)
ZOOM_STEPS: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)  # fixed steps: optics tables are cached


def line_time_us(pixel_dwell_us: float, pixels: int = IMAGE_SIZE_PX, bidirectional: bool = False) -> float:
    """One scan line: the pixels, then the flyback (laser blanked); bidirectionally only the turn-round."""
    if pixel_dwell_us < MIN_PIXEL_DWELL_US:
        raise ValueError(f"the scanner dwells at least {MIN_PIXEL_DWELL_US} us per pixel, not {pixel_dwell_us}")
    return pixels * pixel_dwell_us + (TURNAROUND_US if bidirectional else FLYBACK_US)


def frame_time_ms(pixel_dwell_us: float, averaging: int = 1, pixels: int = IMAGE_SIZE_PX,
                  lines: int = IMAGE_SIZE_PX, bidirectional: bool = False) -> float:
    """Time to record one frame: lines x line time x averaging (each line scanned `averaging` times)."""
    if averaging < 1:
        raise ValueError(f"averaging must be >= 1, got {averaging}")
    return lines * line_time_us(pixel_dwell_us, pixels, bidirectional) * averaging / 1000.0


def lit_time_ms(pixel_dwell_us: float, averaging: int = 1, pixels: int = IMAGE_SIZE_PX,
                lines: int = IMAGE_SIZE_PX) -> float:
    """Time the laser is on during one frame: every pixel's dwell, `averaging` times."""
    return pixels * lines * pixel_dwell_us * averaging / 1000.0


def scan_duty(pixel_dwell_us: float, pixels: int = IMAGE_SIZE_PX, bidirectional: bool = False) -> float:
    """Fraction of the frame time the laser lights the sample (it is blanked during flyback and turn-round)."""
    return pixels * pixel_dwell_us / line_time_us(pixel_dwell_us, pixels, bidirectional)


def frames_per_s(pixel_dwell_us: float, averaging: int = 1, bidirectional: bool = False) -> float:
    """Frame rate of the full field (the student's readout)."""
    return 1000.0 / frame_time_ms(pixel_dwell_us, averaging, bidirectional=bidirectional)


def line_times_s(frame_time_s: float, end_s: float, lines: int = IMAGE_SIZE_PX) -> np.ndarray:
    """When each line of a frame ending at end_s is scanned (its middle), top line first:
    t_r = end - T (1 - (r + 0.5) / N) for frame time T and N lines (averaged lines included)."""
    return end_s - frame_time_s * (1.0 - (np.arange(lines) + 0.5) / lines)


def scanned_while_moving(pictures: list[np.ndarray], offsets_px: list[tuple[float, float]],
                         line_offsets_px: np.ndarray) -> np.ndarray:
    """A point-scan frame while the stage moves (C1c), from clean pictures of the same view at the
    stage positions of the last frames: pictures[0] now, then older ones. Picture i's pixel p shows
    what pixel p + offsets_px[i] (rows, cols) of the current picture shows (offsets_px[0] = (0, 0)).
    line_offsets_px (lines, 2): where each line's view lies in the current picture's pixels (the
    stage at that line's time minus the stage now, in pixels). Each pixel is read, bilinearly, from
    the newest picture that covers it (a straight move between two frames is covered by those two);
    pixels no picture covers take the nearest edge of the oldest."""
    n_rows, n_cols = pictures[0].shape
    rows = np.broadcast_to(np.arange(n_rows, dtype=np.float32)[:, None] + line_offsets_px[:, :1], (n_rows, n_cols))
    cols = np.arange(n_cols, dtype=np.float32)[None, :] + line_offsets_px[:, 1:2]
    result = np.empty((n_rows, n_cols), dtype=np.float32)
    filled = np.zeros((n_rows, n_cols), dtype=bool)
    for picture, (d_row, d_col) in zip(pictures, offsets_px):
        r, c = rows - np.float32(d_row), cols - np.float32(d_col)
        inside = ~filled & (r >= 0) & (r <= n_rows - 1) & (c >= 0) & (c <= n_cols - 1)
        if inside.any():
            result[inside] = ndimage.map_coordinates(picture, [r[inside], c[inside]], order=1)
        filled |= inside
    if not filled.all():
        r, c = rows - np.float32(offsets_px[-1][0]), cols - np.float32(offsets_px[-1][1])
        result[~filled] = ndimage.map_coordinates(pictures[-1], [r[~filled], c[~filled]], order=1, mode="nearest")
    return result
