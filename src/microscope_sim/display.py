"""Turning raw camera data into a screen image (display only, the data are unchanged).

A 16-bit camera records 0 .. 65,535 grey levels, a screen shows 0 .. 255.
The display maps a chosen black level -> 0 and white level -> 255 linearly
(contrast stretching). This changes only what the student sees, never the
measured values: a stretched dim image is still noisy, and a saturated pixel
stays saturated.

Hi/Lo look-up table: detector-saturated pixels (information lost) are shown
in red, pixels at or below the camera offset (no signal measured above the
camera's zero level, P7) in blue, so clipping and underexposure are visible
even when the display stretch hides them. The offset keeps raw values above
0 ADU, so blue at 0 ADU (before P7) never appeared. A color-blind-safe
variant (U10) uses magenta and cyan: red reads as dark grey to red-weak eyes.
"""

import numpy as np

from .presets import Camera

HI_COLOR_RGB = (255, 0, 0)
LO_COLOR_RGB = (0, 0, 255)
SAFE_HI_COLOR_RGB = (255, 0, 255)  # magenta: dark against white, also for red-weak eyes
SAFE_LO_COLOR_RGB = (0, 255, 255)  # cyan: bright against black

# The Hi/Lo LUT choices (the display menu) and their (saturated, no signal) colors.
HILO_OFF = "Off"
HILO_RED_BLUE = "Red / blue"
HILO_SAFE = "Magenta / cyan (color-blind safe)"
HILO_OPTIONS = (HILO_OFF, HILO_RED_BLUE, HILO_SAFE)
HILO_COLORS: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    HILO_RED_BLUE: (HI_COLOR_RGB, LO_COLOR_RGB),
    HILO_SAFE: (SAFE_HI_COLOR_RGB, SAFE_LO_COLOR_RGB),
}


def hilo_colors(hilo) -> tuple[tuple[int, int, int], tuple[int, int, int]] | None:
    """(saturated, no signal) colors of a Hi/Lo choice, or None for no Hi/Lo. Takes a menu choice,
    True (the red / blue LUT) or False, or a (hi, lo) color pair as the live canvas carries it."""
    if isinstance(hilo, str):
        return HILO_COLORS.get(hilo)
    if isinstance(hilo, (list, tuple)):
        return tuple(tuple(int(c) for c in color) for color in hilo)
    return HILO_COLORS[HILO_RED_BLUE] if hilo else None


def full_range_limits(camera: Camera) -> tuple[float, float]:
    """Raw display: black = 0, white = the camera's largest value (65,535 for 16 bit)."""
    return 0.0, float(camera.max_adu)


def manual_range_steps_adu(max_adu: int) -> list[int]:
    """Grey levels a manual black/white slider can stop at: fine steps where dim
    images live (a few hundred ADU), coarse ones near the top of the 16-bit range."""
    ladder = (range(0, 200, 2), range(200, 1000, 10), range(1000, 5000, 50),
              range(5000, 20000, 250), range(20000, max_adu, 1000))
    return [v for part in ladder for v in part if v < max_adu] + [int(max_adu)]


def snap_range_to_steps(black_adu: float, white_adu: float, steps: list[int]) -> tuple[int, int]:
    """Nearest slider stops to a (black, white) pair; white stays above black."""
    values = np.asarray(steps)
    black = int(np.abs(values - black_adu).argmin())
    white = max(int(np.abs(values - white_adu).argmin()), min(black + 1, len(steps) - 1))
    return int(values[black]), int(values[white])


def auto_contrast_limits(
    adu: np.ndarray, low_percentile: float = 0.1, high_percentile: float = 99.9
) -> tuple[float, float]:
    """Stretch between two percentiles of the image (like 'auto' in acquisition software).

    A flat image (e.g. every pixel saturated) shows white, or black if it is all zero.
    """
    sample = adu[::2, ::2]  # a quarter of the pixels is plenty and 4x faster
    black, white = np.percentile(sample, (low_percentile, high_percentile))
    if white - black < 1.0:
        return (float(black) - 1.0, float(black)) if black > 0 else (0.0, 1.0)
    return float(black), float(white)


DISPLAY_CLIP_WARNING_FRACTION = 0.8  # warn when this much of a frame shows as plain white or plain black


def display_clipping(adu: np.ndarray, black_adu: float, white_adu: float) -> str | None:
    """'white' or 'black' if most of the frame lies beyond the display range (and so shows one flat
    color), else None. Only a display matter: the recorded data are unchanged."""
    sample = adu[::2, ::2]
    if np.mean(sample >= white_adu) >= DISPLAY_CLIP_WARNING_FRACTION:
        return "white"
    if np.mean(sample <= black_adu) >= DISPLAY_CLIP_WARNING_FRACTION:
        return "black"
    return None


def to_display_rgb(
    adu: np.ndarray,
    black_adu: float,
    white_adu: float,
    camera: Camera,
    hilo=False,
) -> np.ndarray:
    """Linear grey display of raw ADU, optionally with a Hi/Lo LUT (see hilo_colors). Returns (H, W, 3) uint8."""
    scale = 255.0 / max(white_adu - black_adu, 1e-9)
    gray = np.clip((adu.astype(np.float32) - black_adu) * scale, 0.0, 255.0).astype(np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    colors = hilo_colors(hilo)
    if colors:
        rgb[adu >= camera.saturated_from_adu] = colors[0]  # saturated (camera.is_saturated)
        rgb[adu <= camera.offset_adu] = colors[1]  # no signal above the camera's zero level
    return rgb


def thumbnail_adu(adu: np.ndarray, size_px: int = 256) -> np.ndarray:
    """Raw frame shrunk for a channel thumbnail: the mean of each k x k block (k = side // size_px,
    rounded down), as uint16. A frame at most `size_px` wide is returned unchanged. Averaging keeps
    the grey levels, so the thumbnail uses the same black and white levels as the image."""
    k = adu.shape[0] // size_px
    if k <= 1:
        return adu
    n, m = adu.shape[0] // k, adu.shape[1] // k
    blocks = adu[: n * k, : m * k].reshape(n, k, m, k)
    return (blocks.sum(axis=(1, 3), dtype=np.uint32) // (k * k)).astype(np.uint16)


# Time colours of a time-lapse's track view (T1c): early frames blue, late ones yellow, through a muted
# grey-blue. Blue-yellow stays distinct for red-green colour blindness (like cividis), and no colour is
# dark, so early tracks stay visible on black.
TIME_COLOURS_RGB: tuple[tuple[float, float, float], ...] = ((0.15, 0.45, 1.0), (0.62, 0.66, 0.78), (1.0, 0.84, 0.12))


def time_colour(fraction: np.ndarray) -> np.ndarray:
    """RGB (0-1) along TIME_COLOURS_RGB for time fractions 0 (first frame) to 1 (last): (..., 3)."""
    stops = np.asarray(TIME_COLOURS_RGB)
    position = np.clip(np.asarray(fraction, dtype=np.float32), 0.0, 1.0) * (len(stops) - 1)
    lower = np.minimum(position.astype(np.intp), len(stops) - 2)
    weight = (position - lower)[..., None]
    return stops[lower] * (1.0 - weight) + stops[lower + 1] * weight


def draw_tracks(base_rgb: np.ndarray, tracks, times_s: np.ndarray, opacity: float = 1.0) -> np.ndarray:
    """Tracks (tracking.Track) drawn as lines on a copy of `base_rgb`: the step from frame k to k + 1 in
    the colour of frame k's time on one scale for the whole series (time_colour: t = 0 blue, the last
    frame yellow), so a track starting halfway through starts halfway between blue and yellow. With
    `opacity` < 1 the lines are blended over the picture, so the spots under them stay visible."""
    from PIL import Image, ImageDraw

    image = Image.fromarray(base_rgb)
    draw = ImageDraw.Draw(image)
    colours = np.round(255.0 * time_colour(np.asarray(times_s) / max(float(times_s[-1]), 1e-9))).astype(int)
    for track in tracks:
        points = [(float(col) + 0.5, float(row) + 0.5) for row, col in track.positions_px]
        for step in range(len(points) - 1):
            draw.line([points[step], points[step + 1]], fill=tuple(colours[track.start_frame + step]), width=1)
    if opacity >= 1.0:
        return np.asarray(image)
    blended = base_rgb + opacity * (np.asarray(image, dtype=np.float32) - base_rgb)  # undrawn pixels unchanged
    return np.round(blended).astype(np.uint8)


NICE_SCALE_BAR_MANTISSAS: tuple[int, ...] = (1, 2, 5)


def scale_bar_length_um(field_of_view_um: float, target_fraction: float = 0.25) -> float:
    """Length of the image scale bar: the longest "nice" length (1, 2 or 5 x 10^n um)
    that is at most `target_fraction` of the field-of-view width.

    Round numbers are easy to read off; with steps of at most 2.5x the bar stays
    between 10 % and 25 % of the image width. Examples (512 px sCMOS): 10x
    (333 um field) -> 50 um, 40x (83 um) -> 20 um, 63x (53 um) -> 10 um.
    """
    if field_of_view_um <= 0 or not 0 < target_fraction <= 1:
        raise ValueError("Field of view and target fraction must be positive (fraction <= 1)")
    limit_um = field_of_view_um * target_fraction
    exponent = int(np.floor(np.log10(limit_um)))
    candidates = [m * 10.0**e for e in (exponent - 1, exponent) for m in NICE_SCALE_BAR_MANTISSAS]
    return max(c for c in candidates if c <= limit_um * (1 + 1e-9))


def scale_bar_label(length_um: float) -> str:
    """Text under the bar: '50 µm', '0.5 µm' (no trailing zeros)."""
    return f"{length_um:g} µm"


def false_color_overlay(
    frames_adu: list[np.ndarray],
    limits_adu: list[tuple[float, float]],
    colors_rgb: list[tuple[float, float, float]],
) -> np.ndarray:
    """Additive false-color merge of several channels. Returns (H, W, 3) uint8.

    Each channel is scaled linearly between its own (black, white) limits to
    0-1, multiplied by its color and added; sums above 1 are clipped (white).
    Where two channels overlap their colors add (green + magenta = white),
    which is why the overlay can suggest colocalization that is only
    bleed-through: always check the single channels.
    """
    rgb = np.zeros((*frames_adu[0].shape, 3), dtype=np.float32)
    for adu, (black, white), color in zip(frames_adu, limits_adu, colors_rgb):
        level = np.clip((adu.astype(np.float32) - black) / max(white - black, 1e-9), 0.0, 1.0)
        rgb += level[..., None] * np.asarray(color, dtype=np.float32)
    return (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
