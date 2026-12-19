"""Timing of a point-scanning confocal (C1a, docs/CONFOCAL_PLAN.md §3.5): dwell, flyback, frame time.

A galvo scanner moves the focused laser spot along each line of the field, pixel by pixel, and
the detector integrates for the pixel dwell time at each. In C1a the scan field is the camera field
(IMAGE_SIZE_PX x IMAGE_SIZE_PX pixels on the same grid), so widefield and confocal images of a view
compare pixel for pixel.

- **Unidirectional scan** (C1a): each line is recorded left to right; the mirror then flies back
  and turns round (FLYBACK_US), with the laser blanked. Line time = pixels x dwell + flyback.
  Bidirectional scanning (records on the way back too, ~2x faster) comes in C1b.
- **Calibration:** 512 x 512 pixels at the shortest dwell time scan at ~13 frames/s
  bidirectionally (LSM 990-class galvos; to verify). That fixes the turn-round time per line;
  unidirectionally the mirror returns at the forward speed and turns twice, so the fastest
  unidirectional frame is half as fast (~6.5 frames/s).
- **Line averaging** (N): every line is scanned N times and the results averaged: N x the frame
  time and the light dose, the noise falls by sqrt(N) (point_detector.py).
- **Light dose:** the laser lights the sample only while pixels are recorded. The fraction of the
  frame time it is on is `scan_duty`; per frame the sample gets pixels x lines x dwell x averaging
  of light (`lit_time_ms`), spread evenly over the scanned square.
"""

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


def line_time_us(pixel_dwell_us: float, pixels: int = IMAGE_SIZE_PX) -> float:
    """One unidirectional scan line: the pixels, then the flyback (laser blanked)."""
    if pixel_dwell_us < MIN_PIXEL_DWELL_US:
        raise ValueError(f"the scanner dwells at least {MIN_PIXEL_DWELL_US} us per pixel, not {pixel_dwell_us}")
    return pixels * pixel_dwell_us + FLYBACK_US


def frame_time_ms(pixel_dwell_us: float, averaging: int = 1, pixels: int = IMAGE_SIZE_PX,
                  lines: int = IMAGE_SIZE_PX) -> float:
    """Time to record one frame: lines x line time x averaging (each line scanned `averaging` times)."""
    if averaging < 1:
        raise ValueError(f"averaging must be >= 1, got {averaging}")
    return lines * line_time_us(pixel_dwell_us, pixels) * averaging / 1000.0


def lit_time_ms(pixel_dwell_us: float, averaging: int = 1, pixels: int = IMAGE_SIZE_PX,
                lines: int = IMAGE_SIZE_PX) -> float:
    """Time the laser is on during one frame: every pixel's dwell, `averaging` times."""
    return pixels * lines * pixel_dwell_us * averaging / 1000.0


def scan_duty(pixel_dwell_us: float, pixels: int = IMAGE_SIZE_PX) -> float:
    """Fraction of the frame time the laser lights the sample (it is blanked during the flyback)."""
    return pixels * pixel_dwell_us / line_time_us(pixel_dwell_us, pixels)


def frames_per_s(pixel_dwell_us: float, averaging: int = 1) -> float:
    """Frame rate of the full field (the student's readout)."""
    return 1000.0 / frame_time_ms(pixel_dwell_us, averaging)
