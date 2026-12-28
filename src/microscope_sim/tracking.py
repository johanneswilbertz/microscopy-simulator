"""Approximate single-particle tracks in a time-lapse (T1c).

A deliberately simple tracker, so students see what tracking needs:
- Detection: each frame is band-pass filtered (smoothed by about a spot, minus its diffuse background,
  a wide blur made of two box filters, close to a Gaussian and faster); a spot is a local maximum above TRACK_THRESHOLD_SIGMA x the local
  noise level (1.4826 x the median absolute deviation in blocks of TRACK_NOISE_BLOCK_PX, robust because
  spots are few; local, because a bright nucleus is noisier than the dark background), refined to the
  centroid of its 3 x 3 neighbourhood.
- Linking: frame by frame, the closest pairs first, each spot used once, at most TRACK_MAX_JUMP_UM apart.
  No gap closing: a spot missing for one frame (too dim, bleached, out of focus) ends its track, and a
  reappearing one starts a new track. Crossing tracks can swap. Tracks shorter than TRACK_MIN_FRAMES
  are dropped as noise.
Real tracking software (e.g. TrackMate) models motion and closes gaps; this one does not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .presets import (
    TRACK_BACKGROUND_SIGMA_PX, TRACK_MAX_JUMP_UM, TRACK_MIN_FRAMES, TRACK_NOISE_BLOCK_PX, TRACK_SPOT_SIGMA_PX,
    TRACK_THRESHOLD_SIGMA,
)


@dataclass(frozen=True)
class Track:
    """One followed spot: its (row, col) position in pixels in every frame from `start_frame` on."""

    start_frame: int
    positions_px: np.ndarray  # (n_frames_followed, 2)


def spot_filter(frame_adu: np.ndarray) -> np.ndarray:
    """Band pass: spots stay, single noisy pixels and the diffuse background go. The background is two
    box filters of width w, a near-Gaussian blur of sigma sqrt((w^2 - 1) / 6) = TRACK_BACKGROUND_SIGMA_PX."""
    frame = frame_adu.astype(np.float32)
    width_px = int(round(np.sqrt(6.0 * TRACK_BACKGROUND_SIGMA_PX ** 2 + 1.0))) | 1
    background = ndimage.uniform_filter(ndimage.uniform_filter(frame, width_px), width_px)
    return ndimage.gaussian_filter(frame, TRACK_SPOT_SIGMA_PX) - background


def local_noise_level(filtered: np.ndarray, block_px: int = TRACK_NOISE_BLOCK_PX) -> tuple[np.ndarray, np.ndarray]:
    """(median, noise) per pixel, each constant within blocks of block_px x block_px: the block's median
    and 1.4826 x its median absolute deviation (the standard deviation for Gaussian noise), both from
    every 4th pixel of the block (256 samples at 32 px: plenty, and 4x faster)."""
    height, width = filtered.shape
    n_rows, n_cols = -(-height // block_px), -(-width // block_px)
    padded = np.pad(filtered, ((0, n_rows * block_px - height), (0, n_cols * block_px - width)), mode="edge")
    blocks = padded.reshape(n_rows, block_px, n_cols, block_px).transpose(0, 2, 1, 3).reshape(n_rows, n_cols, -1)[..., ::4]
    median = np.median(blocks, axis=2)
    noise = 1.4826 * np.median(np.abs(blocks - median[..., None]), axis=2)

    def per_pixel(values):
        return np.repeat(np.repeat(values, block_px, axis=0), block_px, axis=1)[:height, :width]

    return per_pixel(median), per_pixel(np.maximum(noise, 1e-6))


def detect_spots_px(frame_adu: np.ndarray, threshold_sigma: float = TRACK_THRESHOLD_SIGMA) -> np.ndarray:
    """(n, 2) spot centres (row, col) in pixels: local maxima of spot_filter above threshold_sigma x the
    local noise level (local_noise_level), at the centroid of their 3 x 3 neighbourhood."""
    filtered = spot_filter(frame_adu)
    median, noise = local_noise_level(filtered)
    peaks = (filtered == ndimage.maximum_filter(filtered, size=5)) & (filtered > median + threshold_sigma * noise)
    peaks[[0, -1], :] = peaks[:, [0, -1]] = False  # the 3 x 3 centroid needs all neighbours
    rows, cols = np.nonzero(peaks)
    offsets = np.arange(-1, 2, dtype=np.intp)
    weights = np.clip(filtered[rows[:, None, None] + offsets[None, :, None], cols[:, None, None] + offsets[None, None, :]]
                      - median[rows, cols][:, None, None], 0.0, None)
    total = np.maximum(weights.sum(axis=(1, 2)), 1e-12)
    d_row = (weights.sum(axis=2) * offsets).sum(axis=1) / total
    d_col = (weights.sum(axis=1) * offsets).sum(axis=1) / total
    return np.stack([rows + d_row, cols + d_col], axis=1).astype(np.float32)


def nearest_pairs(before_px: np.ndarray, after_px: np.ndarray, max_jump_px: float) -> list[tuple[int, int]]:
    """Greedy linking of two frames' spots: the closest pairs first, each spot at most once, at most
    max_jump_px apart. [(index before, index after)]."""
    if not len(before_px) or not len(after_px):
        return []
    candidates = cKDTree(before_px).sparse_distance_matrix(cKDTree(after_px), max_jump_px, output_type="ndarray")
    used_before, used_after, pairs = set(), set(), []
    for k in np.argsort(candidates["v"], kind="stable"):
        i, j = int(candidates["i"][k]), int(candidates["j"][k])
        if i not in used_before and j not in used_after:
            used_before.add(i), used_after.add(j), pairs.append((i, j))
    return pairs


def link_tracks(spots_px: list[np.ndarray], max_jump_px: float, min_frames: int = TRACK_MIN_FRAMES) -> list[Track]:
    """Tracks through a list of per-frame spot arrays (nearest_pairs between consecutive frames, no gap
    closing); those followed for fewer than min_frames frames are dropped."""
    current = {i: (0, [p]) for i, p in enumerate(spots_px[0])} if spots_px else {}
    finished = []
    for k in range(1, len(spots_px)):
        following = {}
        for i, j in nearest_pairs(spots_px[k - 1], spots_px[k], max_jump_px):
            start, path = current.pop(i)
            following[j] = (start, path + [spots_px[k][j]])
        finished.extend(current.values())  # not found in this frame: the track ends
        current = {j: following.get(j, (k, [p])) for j, p in enumerate(spots_px[k])}
    finished.extend(current.values())
    return [Track(start, np.array(path, dtype=np.float32)) for start, path in finished if len(path) >= min_frames]


def find_tracks(frames_adu: np.ndarray, pixel_size_um: float, max_jump_um: float = TRACK_MAX_JUMP_UM) -> list[Track]:
    """Approximate tracks of an (n_frames, height, width) time series with pixels of pixel_size_um at
    the sample (detect_spots_px in every frame, then link_tracks)."""
    return link_tracks([detect_spots_px(frame) for frame in frames_adu], max_jump_um / pixel_size_um)
