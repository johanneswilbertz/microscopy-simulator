"""Hardware presets and physical constants for the simulated microscope.

All objective, immersion medium, and camera definitions live here so that
educators can adjust the virtual microscope without touching physics code.
Values are typical for modern research microscopes, not one specific vendor.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ImmersionMedium:
    """The medium between the front lens of the objective and the coverslip."""

    name: str
    refractive_index: float

    def __post_init__(self) -> None:
        if self.refractive_index < 1.0:
            raise ValueError(f"Refractive index must be >= 1.0, got {self.refractive_index}")


@dataclass(frozen=True)
class Objective:
    """A microscope objective lens.

    The numerical aperture is NA = n * sin(theta), where n is the refractive
    index of the immersion medium and theta is the half-angle of the cone of
    light the lens collects. Because sin(theta) <= 1, NA can never exceed n.
    """

    name: str
    magnification: float
    numerical_aperture: float
    immersion: ImmersionMedium
    working_distance_mm: float

    def __post_init__(self) -> None:
        if self.magnification <= 0:
            raise ValueError(f"Magnification must be positive, got {self.magnification}")
        if self.numerical_aperture <= 0:
            raise ValueError(f"NA must be positive, got {self.numerical_aperture}")
        if self.numerical_aperture >= self.immersion.refractive_index:
            raise ValueError(
                f"NA {self.numerical_aperture} must be smaller than the immersion "
                f"refractive index {self.immersion.refractive_index} (NA = n sin theta)"
            )
        if self.working_distance_mm <= 0:
            raise ValueError(f"Working distance must be positive, got {self.working_distance_mm}")


# --- Immersion media -------------------------------------------------------

AIR = ImmersionMedium(name="Air", refractive_index=1.000)
WATER = ImmersionMedium(name="Water", refractive_index=1.333)
OIL = ImmersionMedium(name="Immersion oil", refractive_index=1.518)

IMMERSION_MEDIA: dict[str, ImmersionMedium] = {m.name: m for m in (AIR, WATER, OIL)}


# --- Objectives ------------------------------------------------------------

OBJECTIVES: dict[str, Objective] = {
    obj.name: obj
    for obj in (
        Objective("10x / 0.30 Dry", 10.0, 0.30, AIR, working_distance_mm=16.0),
        Objective("40x / 0.75 Dry", 40.0, 0.75, AIR, working_distance_mm=0.66),
        Objective("63x / 1.40 Oil", 63.0, 1.40, OIL, working_distance_mm=0.14),
        Objective("100x / 1.45 Oil", 100.0, 1.45, OIL, working_distance_mm=0.13),
    )
}


# --- Camera ----------------------------------------------------------------

# Physical pixel size of a typical scientific CMOS (sCMOS) camera sensor.
CAMERA_PIXEL_SIZE_UM: float = 6.5

# Simulation grid size in XY (see CLAUDE.md: keep at 512 x 512 for speed).
IMAGE_SIZE_PX: int = 512
