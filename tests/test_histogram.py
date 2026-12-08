"""Pixel intensity histograms: counts, axis range, and the drawn chart."""

import numpy as np

from microscope_sim.histogram import (
    N_BINS, SATURATED_COLOR, ChannelHistogram, adu_counts, axis_upper_adu, histogram_svg,
)


def test_every_pixel_is_counted_once():
    adu = np.random.default_rng(0).integers(0, 70000, size=(64, 64)).clip(0, 65535).astype(np.uint16)
    counts = adu_counts(adu, 1000)
    assert counts.sum() == adu.size and len(counts) == N_BINS
    assert counts[-1] == np.count_nonzero(adu >= 1000 - 1000 / N_BINS)  # brighter pixels pile into the last bin


def test_dark_frame_peaks_at_the_camera_offset():
    """A dark frame (offset 100 ADU + read noise) is one narrow peak near 100 ADU."""
    adu = np.random.default_rng(1).normal(100.0, 2.0, size=(128, 128)).round().astype(np.uint16)
    upper = axis_upper_adu(adu.max(), 65535)
    counts = adu_counts(adu, upper)
    peak_adu = (np.argmax(counts) + 0.5) * upper / N_BINS
    assert abs(peak_adu - 100.0) < upper / N_BINS


def test_axis_ends_just_above_the_brightest_pixel_but_never_beyond_the_camera():
    assert axis_upper_adu(450.0, 65535) == 500
    assert axis_upper_adu(4744.0, 65535) == 10000
    assert axis_upper_adu(65535.0, 65535) == 65536


def test_chart_draws_every_channel_and_flags_saturation():
    counts = np.ones(N_BINS, dtype=np.int64)
    green = ChannelHistogram("GFP", (0.0, 1.0, 0.0), counts, 100.0, 400.0, saturated=False)
    magenta = ChannelHistogram("mCherry", (1.0, 0.0, 1.0), counts, 100.0, 400.0, saturated=True)
    svg = histogram_svg([green, magenta], 500, 512 * 512)
    assert svg.count("<polygon") == 2 and "rgb(0,255,0)" in svg and "rgb(255,0,255)" in svg
    assert SATURATED_COLOR in svg
    assert SATURATED_COLOR not in histogram_svg([green], 500, 512 * 512)
