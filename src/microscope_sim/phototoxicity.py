"""Phototoxicity: living cells harmed by the light used to image them.

Physical model
--------------
Excitation light is absorbed not only by the fluorophores but also by
molecules in the cell (flavins, porphyrins, and DNA-bound dyes such as
Hoechst) that pass the energy to oxygen, making reactive oxygen species.
The harm grows with the *light dose* (J/cm^2 = irradiance x time) and
depends strongly on wavelength: per joule, 405 nm is ~40x as harmful as
488 nm, and 561 / 640 nm are 30-100x gentler (presets.py). Doses are
combined as one "488 nm equivalent" dose:

    D = sum over laser lines [ w(lambda) x irradiance(lambda) x time ]

with w x1.5 at 405 nm for Hoechst-stained cells (photosensitization).

Like bleaching, the dose follows the round Gaussian beam (illumination.py),
which reaches beyond the camera field: neighbouring cells get light too.
Each cell's dose is read at its center.

Visible stress follows in order of dose: mitochondria fragment above
~60 J/cm^2, the plasma membrane blebs above ~600 J/cm^2. A sign does not
appear at once: from the moment its threshold dose is reached, it develops
over PHOTOTOXIC_ONSET_S (~1 min), also in the dark. Damage is permanent.

Assumptions and limits
----------------------
- Damage depends on total dose only (no repair, no dependence on how fast
  it was delivered). Real cells repair some damage at low dose rates, so
  slow imaging is somewhat safer than this model predicts.
- Thresholds are typical values; real cells vary from cell to cell.
"""

import numpy as np

from .bleaching import BleachMap
from .presets import (
    BLEBBING_DOSE_J_PER_CM2, HOECHST_405_SENSITIZATION, MITO_FRAGMENTATION_DOSE_J_PER_CM2,
    PHOTOTOXIC_ONSET_S, PHOTOTOXIC_WEIGHT_PER_LINE,
)

# Stress signs in order of dose; columns of PhototoxicityTracker.progress().
SIGNS = ("mito_fragmentation", "blebbing")
THRESHOLDS_J_PER_CM2 = np.array([MITO_FRAGMENTATION_DOSE_J_PER_CM2, BLEBBING_DOSE_J_PER_CM2])


def phototoxic_weight(wavelength_nm: float, hoechst_stained: bool) -> float:
    """Harm per J/cm^2 of this laser line, relative to 488 nm (x1.5 at 405 nm with Hoechst)."""
    weight = PHOTOTOXIC_WEIGHT_PER_LINE[wavelength_nm]
    if hoechst_stained and wavelength_nm == 405.0:
        weight *= HOECHST_405_SENSITIZATION
    return weight


def crossing_times_s(dose_before, dose_after, thresholds, start_s, seconds):
    """Time each dose crossed each threshold during [start, start + seconds] (NaN: not crossed).

    The dose rises linearly in the interval, so the crossing is interpolated.
    Returns an (n_cells, n_thresholds) array.
    """
    before, after = dose_before[:, None], dose_after[:, None]
    crossed = (before < thresholds) & (after >= thresholds)
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = np.clip((thresholds - before) / (after - before), 0.0, 1.0)
    return np.where(crossed, start_s + fraction * seconds, np.nan)


class PhototoxicityTracker:
    """Light dose and stress of every living cell in one specimen.

    `dose_map` holds the 488 nm equivalent dose (J/cm^2) over the stage;
    `clock_s` is the sample's own time (light and dark), advanced by advance().
    """

    def __init__(self, cell_centers_um: np.ndarray, half_extent_um: float) -> None:
        self.cell_centers_um = np.asarray(cell_centers_um, dtype=float).reshape(-1, 2)
        self.dose_map = BleachMap(half_extent_um)
        self.clock_s = 0.0
        self.threshold_time_s = np.full((len(self.cell_centers_um), len(SIGNS)), np.nan)

    def cell_doses_j_per_cm2(self) -> np.ndarray:
        """488 nm equivalent dose each cell has received (at its center)."""
        return self.dose_map.values_at(self.cell_centers_um).astype(float)

    def advance(self, seconds: float, dose_before: np.ndarray | None = None) -> None:
        """Let `seconds` pass. If light was added in that time, pass the doses from before it,
        so that threshold crossings are timed within the interval."""
        if dose_before is not None:
            times_s = crossing_times_s(dose_before, self.cell_doses_j_per_cm2(), THRESHOLDS_J_PER_CM2,
                                       self.clock_s, seconds)
            new = np.isnan(self.threshold_time_s) & ~np.isnan(times_s)
            self.threshold_time_s[new] = times_s[new]
        self.clock_s += seconds

    def progress(self) -> np.ndarray:
        """(n_cells, len(SIGNS)): how far each sign has developed, 0 (none) to 1 (full)."""
        elapsed_s = self.clock_s - self.threshold_time_s
        return np.nan_to_num(np.clip(elapsed_s / PHOTOTOXIC_ONSET_S, 0.0, 1.0), nan=0.0)
