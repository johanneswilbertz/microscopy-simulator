"""Pixel intensity histograms of camera frames, drawn as a small SVG chart.

The histogram counts how many pixels have each grey level (ADU). It is how
microscopists judge exposure: the camera offset and background form a peak at
the left, structures a tail to the right, and saturated pixels a spike at the
camera's maximum (65,535 for 16 bit). The count axis is logarithmic, so the
huge background peak and the few bright signal pixels are visible together.
Display only: nothing here changes the data.
"""

import html
import math
from dataclasses import dataclass

import numpy as np

N_BINS = 128
CHART_WIDTH_PX, CHART_HEIGHT_PX = 400, 150  # fits the review column (L1)
_LEFT_PX, _BOTTOM_PX, _TOP_PX = 42, 18, 6  # margins for axis labels ("10,000" at 11 px)
SATURATED_COLOR = "#dc2626"


@dataclass
class ChannelHistogram:
    """Counts of one channel's frame over [0, upper_adu) in N_BINS equal bins."""

    name: str
    color_rgb: tuple[float, float, float]
    counts: np.ndarray
    black_adu: float
    white_adu: float
    saturated: bool


def axis_upper_adu(brightest_adu: float, max_adu: int) -> int:
    """'Nice' upper end of the ADU axis (1, 2, 5 x 10^k) just above the brightest value."""
    target = max(1.1 * brightest_adu, 200.0)
    for exponent in range(2, 6):
        for mantissa in (1, 2, 5):
            if mantissa * 10**exponent >= target:
                return min(mantissa * 10**exponent, max_adu + 1)
    return max_adu + 1


def adu_counts(adu: np.ndarray, upper_adu: int, n_bins: int = N_BINS) -> np.ndarray:
    """Pixels per bin over [0, upper_adu); brighter pixels go into the last bin.

    Counts every grey level first (fast for integer camera data), then sums
    levels into bins: bin i holds the levels with floor(level * n / upper) = i.
    """
    per_level = np.bincount(adu.ravel(), minlength=upper_adu)
    first_levels = (np.arange(n_bins) * upper_adu + n_bins - 1) // n_bins  # ceil(i * upper / n)
    counts = np.add.reduceat(per_level[:upper_adu], first_levels)
    counts[-1] += per_level[upper_adu:].sum()
    return counts


def _x_px(adu: float, upper_adu: int) -> float:
    return _LEFT_PX + (CHART_WIDTH_PX - _LEFT_PX - 4) * min(adu / upper_adu, 1.0)


def _y_px(count: float, log_max: float) -> float:
    plot_px = CHART_HEIGHT_PX - _BOTTOM_PX - _TOP_PX
    return CHART_HEIGHT_PX - _BOTTOM_PX - plot_px * math.log10(1.0 + count) / log_max


def _css_color(color_rgb: tuple[float, float, float]) -> str:
    r, g, b = (int(255 * c) for c in color_rgb)
    return f"rgb({r},{g},{b})"


def _channel_path(channel: ChannelHistogram, upper_adu: int, log_max: float) -> str:
    """Filled step outline of one channel, plus its dashed display black / white levels."""
    color = _css_color(channel.color_rgb)
    n = len(channel.counts)
    base_px = CHART_HEIGHT_PX - _BOTTOM_PX
    plot_px = base_px - _TOP_PX
    scale_px = (CHART_WIDTH_PX - _LEFT_PX - 4) / n
    edges_px = _LEFT_PX + scale_px * np.arange(n + 1)
    heights_px = base_px - plot_px * np.log10(1.0 + channel.counts) / log_max
    xs = np.concatenate(([edges_px[0]], np.repeat(edges_px, 2)[1:-1], [edges_px[-1]]))
    ys = np.concatenate(([base_px], np.repeat(heights_px, 2), [base_px]))
    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs.tolist(), ys.tolist()))
    levels = "".join(
        f'<line x1="{_x_px(v, upper_adu):.1f}" x2="{_x_px(v, upper_adu):.1f}" y1="{_TOP_PX}" y2="{base_px}" '
        f'stroke="{color}" stroke-width="1" stroke-dasharray="3,3" opacity="0.8"/>'
        for v in (channel.black_adu, channel.white_adu) if v < upper_adu
    )
    return (f'<polygon points="{points}" fill="{color}" fill-opacity="0.18" '
            f'stroke="{color}" stroke-width="1.2" stroke-linejoin="round"/>' + levels)


def _axes(upper_adu: int, log_max: float, saturated: bool) -> str:
    """Baseline, ADU ticks, count gridlines (powers of ten) and the saturation marker."""
    base_px = CHART_HEIGHT_PX - _BOTTOM_PX
    parts = [f'<line x1="{_LEFT_PX}" x2="{CHART_WIDTH_PX - 4}" y1="{base_px}" y2="{base_px}" stroke="#9ca3af"/>']
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        adu = fraction * upper_adu
        if fraction == 1 and upper_adu % 10:  # full camera range: label its maximum, 65,535
            adu = upper_adu - 1
        anchor = "start" if fraction == 0 else ("end" if fraction == 1 else "middle")
        parts.append(f'<text x="{_x_px(adu, upper_adu):.1f}" y="{CHART_HEIGHT_PX - 4}" text-anchor="{anchor}">'
                     f'{adu:,.0f}{" ADU" if fraction == 1 else ""}</text>')
    for exponent in range(0, int(log_max) + 1, 2):
        y = _y_px(10**exponent - 1, log_max)
        parts.append(f'<line x1="{_LEFT_PX}" x2="{CHART_WIDTH_PX - 4}" y1="{y:.1f}" y2="{y:.1f}" '
                     f'stroke="#e5e7eb"/><text x="{_LEFT_PX - 4}" y="{y + 3:.1f}" text-anchor="end">'
                     f'{10**exponent:,}</text>')
    parts.append(f'<text x="{(_LEFT_PX + CHART_WIDTH_PX) / 2:.0f}" y="{_TOP_PX + 8}" text-anchor="middle">'
                 f'pixels per grey level (log scale)</text>')
    if saturated:
        x = _x_px(upper_adu, upper_adu)
        parts.append(f'<rect x="{x - 3:.1f}" y="{_TOP_PX}" width="3" height="{base_px - _TOP_PX}" '
                     f'fill="{SATURATED_COLOR}"/><text x="{x - 6:.1f}" y="{_TOP_PX + 10}" text-anchor="end" '
                     f'fill="{SATURATED_COLOR}">saturated</text>')
    return "".join(parts)


def histogram_svg(channels: list[ChannelHistogram], upper_adu: int, pixels_per_frame: int) -> str:
    """Overlaid histograms of all channels: pixel count (log) against grey level (ADU)."""
    log_max = math.log10(1.0 + pixels_per_frame)
    body = _axes(upper_adu, log_max, any(c.saturated for c in channels)) + "".join(
        _channel_path(c, upper_adu, log_max) for c in channels
    )
    return (f'<svg viewBox="0 0 {CHART_WIDTH_PX} {CHART_HEIGHT_PX}" width="{CHART_WIDTH_PX}" '
            f'height="{CHART_HEIGHT_PX}" role="img" aria-label="{html.escape("Pixel intensity histogram")}" '
            f'style="display:block;max-width:100%;height:auto;font:11px sans-serif;fill:#4b5563">{body}</svg>')
