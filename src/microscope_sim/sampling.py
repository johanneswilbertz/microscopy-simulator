"""Interpolation weights shared by specimen rasterization and focus interpolation."""

import numpy as np


def cubic_weights(position: float) -> tuple[int, np.ndarray]:
    """Catmull-Rom cubic weights for a fractional lattice position.

    Returns (first_index, weights): the value at `position` is
    sum(weights[i] * value[first_index + i]) over 4 neighboring lattice
    points. The weights sum to exactly 1 (conserves total light) and
    reproduce linear functions exactly (preserves centroids). Used in the
    other direction ("splatting"), the same weights share a point between
    4 planes. Error falls as dz^3, versus dz^2 for linear interpolation.
    """
    k = int(np.floor(position))
    t = position - k
    weights = np.array([
        (-t**3 + 2 * t**2 - t) / 2,
        (3 * t**3 - 5 * t**2 + 2) / 2,
        (-3 * t**3 + 4 * t**2 + t) / 2,
        (t**3 - t**2) / 2,
    ])
    return k - 1, weights


def linear_weights(position: float) -> tuple[int, np.ndarray]:
    """Linear weights (first_index, 2 weights) for a fractional lattice position, as `cubic_weights`
    (exact for linear functions; error ~dz^2). Used between the focus images of thick tissue
    (slab_imaging.focus_weights).
    """
    k = int(np.floor(position))
    t = position - k
    return k, np.array([1.0 - t, t])
