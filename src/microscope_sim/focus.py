"""Focus drive: coarse and fine focus, parfocality, working distance and far defocus.

Physical model
--------------
The focus knobs move the objective along the optical axis. The focus
position f = coarse + fine is 0 when the coverslip surface is in focus;
positive values move the objective toward the sample (inverted microscope).

1. Parfocality: objectives of one set are built so that the same plane stays
   in focus after switching, up to a small error e (a few um): the objective
   travels t = f + e from where it has the coverslip surface in focus. At 10x
   (depth of field ~8 um) e is invisible; at 63x (~0.5 um) a quick touch of
   the fine focus is needed.
2. Focal shift: moving the objective by t moves the focus inside the sample
   by z = (n_sample / n_lens) t (paraxial refraction at the coverslip, whose
   fixed thickness the lens is corrected for): a dry lens focusing into water
   travels 1 um for every 1.33 um of depth, an oil lens 1 um for 0.88 um.
   n_lens is the medium actually between lens and coverslip. At high NA the
   marginal rays shift more (dry) or less (oil) than the paraxial ones; the
   microscope uses the best focus, the least-squares fit of the whole pupil's
   focal shift (aberrations.best_focus_scale, B22): 1.46 for the dry 40x / 0.75,
   0.74 for an NA 1.4 oil lens into water. The knob readout
   and Z-stacks report t, as a real stand does: axial distances measured
   from knob positions are scaled by n_lens / n_sample.
3. Working distance: with the coverslip surface in focus, the gap between
   the front lens and the coverslip equals the working distance WD. Moving
   the objective by t closes the gap by t: gap = WD - t.
   At gap = 0 the lens touches the coverslip and cannot move further
   (in reality: a cracked coverslip or a scratched front lens). With
   WD = 140 um at 63x, overshooting with the coarse knob is easy; with
   16 mm at 10x it is impossible.
4. Far defocus: images are simulated in full detail only for focal planes
   inside the specimen's focus range (`FOCUS_RANGE_UM` for thin specimens). Further out, the sample is many depths of field
   away and geometric optics suffices: every point spreads into a disk of
   radius r = |dz| tan(theta_max), tan(theta_max) = NA / sqrt(n^2 - NA^2),
   for the extra defocus dz beyond the range. The edge image is blurred by a
   Gaussian with the disk's per-axis rms width sigma = r / 2, which conserves
   the total light (as real defocus does) and fades into a uniform glow.
"""

import math

import numpy as np
import scipy.fft as sfft

from .presets import FOCUS_RANGE_UM, Objective


def objective_travel_um(objective: Objective, focus_position_um: float) -> float:
    """Objective movement from where the coverslip surface is in focus: t = f + parfocal error."""
    return focus_position_um + objective.parfocal_error_um


def axial_scale(sample_index: float, lens_index: float) -> float:
    """Focal shift per objective travel, n_sample / n_lens (paraxial; see the module docstring)."""
    return sample_index / lens_index


def focal_plane_um(objective: Objective, focus_position_um: float, scale: float = 1.0) -> float:
    """Height above the coverslip surface that is in focus: z = scale x (f + parfocal error)."""
    return scale * objective_travel_um(objective, focus_position_um)


def lens_gap_um(objective: Objective, focus_position_um: float) -> float:
    """Free distance between front lens and coverslip: gap = WD - t (0 = touching)."""
    return objective.working_distance_mm * 1000.0 - objective_travel_um(objective, focus_position_um)


def contact_focus_position_um(objective: Objective) -> float:
    """Focus position at which the front lens touches the coverslip (gap = 0)."""
    return objective.working_distance_mm * 1000.0 - objective.parfocal_error_um


def limit_focus_position(objective: Objective, focus_position_um: float) -> tuple[float, bool]:
    """Stop the objective where it touches the coverslip.

    Returns (reachable focus position, True if the lens touches the coverslip).
    """
    contact_um = contact_focus_position_um(objective)
    if focus_position_um >= contact_um:
        return contact_um, True
    return focus_position_um, False


def geometric_blur_sigma_um(objective: Objective, defocus_um: float, numerical_aperture: float | None = None) -> float:
    """Per-axis rms width (um) of the geometric defocus disk, sigma = |dz| tan(theta) / 2, with
    sin(theta) = NA / n_immersion. `numerical_aperture`: the NA the medium under the lens passes
    (an oil lens in air: 1.0, not 1.40; aberrations.effective_numerical_aperture); default the design NA."""
    n = objective.immersion.refractive_index
    na = objective.numerical_aperture if numerical_aperture is None else numerical_aperture
    return abs(defocus_um) * na / math.sqrt(n**2 - na**2) / 2.0


def blur_far_defocus(image: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian blur by multiplication in Fourier space (exact for any width, light conserved).

    The image is treated as periodic: light leaving one side re-enters on the
    other, standing in for the similar sample just outside the field of view.
    """
    if sigma_px <= 0:
        return image
    rows, cols = image.shape
    freq_y = sfft.fftfreq(rows)[:, None]
    freq_x = sfft.rfftfreq(cols)[None, :]
    transfer = np.exp(-2.0 * np.pi**2 * sigma_px**2 * (freq_y**2 + freq_x**2)).astype(np.float32)
    return sfft.irfft2(sfft.rfft2(image) * transfer, s=image.shape).astype(np.float32)


def split_defocus_um(z_focal_um: float, focus_range_um: tuple[float, float] = FOCUS_RANGE_UM) -> tuple[float, float]:
    """(nearest focal plane inside the focus range simulated in detail, remaining extra defocus beyond it)."""
    low_um, high_um = focus_range_um
    edge_um = min(max(z_focal_um, low_um), high_um)
    return edge_um, z_focal_um - edge_um
