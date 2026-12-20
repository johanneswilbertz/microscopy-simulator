"""Camera calibration from a photon transfer curve (PROJECT.md H4, lab experiment E3).

Physical model
--------------
A camera pixel reads ADU = electrons / g + offset, with electrons Poisson
distributed (variance = mean) plus Gaussian read noise sigma_r. In ADU:

    signal  S = mean - offset                      (ADU)
    variance V = S / g + (sigma_r / g)^2           (ADU^2)

so the variance grows linearly with the signal and the slope is 1/g
(the conversion gain g in electrons per ADU).

Measurement (the standard photon transfer method):
- Dark pairs (shutter closed, same short exposure): offset = mean of the
  frames, read noise = std(dark_1 - dark_2) / sqrt(2) in ADU. The difference of
  two frames removes each pixel's fixed offset pattern, so only noise that
  changes from frame to frame remains.
- Flat pairs (even light, several brightness levels from dim to beyond
  saturation): S from the pair's mean, V = var(flat_1 - flat_2) / 2 minus the
  read variance. A straight line through the origin, V = S / g, fitted to the
  unsaturated levels gives g; read noise in electrons = g x read noise in ADU.
- Full well: the largest signal before the variance collapses (a full pixel
  no longer fluctuates), times g.

Only numpy: runs anywhere, also in the browser (not used by the app itself).
"""

from dataclasses import dataclass

import numpy as np

# Levels whose variance falls below this fraction of the linear fit count as saturated.
SATURATION_VARIANCE_DROP = 0.7


@dataclass(frozen=True)
class PhotonTransferResult:
    """Camera values measured from the frame pairs."""

    gain_e_per_adu: float
    read_noise_e: float
    offset_adu: float
    full_well_e: float | None  # brightest level below saturation (a lower bound); None: none saturated
    signals_adu: tuple[float, ...]  # per flat level: mean signal above the offset
    variances_adu2: tuple[float, ...]  # per flat level: temporal variance (read noise removed)


def pair_statistics(frame_1: np.ndarray, frame_2: np.ndarray) -> tuple[float, float]:
    """(mean, temporal variance) in ADU of two frames taken under the same light:
    var(frame_1 - frame_2) / 2 removes the fixed pattern of each pixel."""
    a, b = frame_1.astype(np.float64), frame_2.astype(np.float64)
    return float((a.mean() + b.mean()) / 2.0), float(np.var(a - b) / 2.0)


def _gain_fit(signals_adu: np.ndarray, variances_adu2: np.ndarray) -> float:
    """g from the least-squares line through the origin V = S / g."""
    slope = float((signals_adu * variances_adu2).sum() / (signals_adu**2).sum())
    if slope <= 0.0:
        raise ValueError("the variance does not grow with the signal: check the flat frames")
    return 1.0 / slope


def _unsaturated(signals_adu: np.ndarray, variances_adu2: np.ndarray) -> np.ndarray:
    """Levels below the first one whose variance collapses (V/S drops below
    SATURATION_VARIANCE_DROP x the median V/S of the dimmer half)."""
    order = np.argsort(signals_adu)
    ratio = variances_adu2[order] / np.maximum(signals_adu[order], 1e-12)
    reference = np.median(ratio[: max(2, len(ratio) // 2)])
    keep = np.ones(len(order), dtype=bool)
    collapsed = np.nonzero(ratio < SATURATION_VARIANCE_DROP * reference)[0]
    if collapsed.size:
        keep[collapsed[0]:] = False
    mask = np.zeros(len(order), dtype=bool)
    mask[order[keep]] = True
    return mask


def photon_transfer(dark_pair, flat_pairs) -> PhotonTransferResult:
    """Gain, read noise, offset and full well from one dark pair and flat pairs
    (each a (frame_1, frame_2) tuple of 2D arrays in ADU), see the module docstring."""
    offset_adu, read_variance_adu2 = pair_statistics(*dark_pair)
    stats = np.array([pair_statistics(a, b) for a, b in flat_pairs])
    signals_adu = stats[:, 0] - offset_adu
    variances_adu2 = stats[:, 1] - read_variance_adu2
    usable = _unsaturated(signals_adu, variances_adu2) & (signals_adu > 0.0)
    if usable.sum() < 2:
        raise ValueError("need at least two unsaturated flat levels above the dark level")
    gain = _gain_fit(signals_adu[usable], variances_adu2[usable])
    saturated = not usable[signals_adu > 0.0].all()
    full_well_e = float(signals_adu[usable].max() * gain) if saturated else None
    return PhotonTransferResult(gain, float(np.sqrt(read_variance_adu2)) * gain, offset_adu, full_well_e,
                                tuple(map(float, signals_adu)), tuple(map(float, variances_adu2)))
