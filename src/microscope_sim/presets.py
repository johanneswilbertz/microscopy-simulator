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

    Objectives of one set are "parfocal": after switching, the same specimen
    plane is (nearly) in focus. `parfocal_error_um` is the small residual
    focus offset of this lens, which a quick touch of the fine focus fixes.
    """

    name: str
    magnification: float
    numerical_aperture: float
    immersion: ImmersionMedium
    working_distance_mm: float
    parfocal_error_um: float = 0.0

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

# A drop of water or oil on the coverslip only reaches lenses whose working
# distance is shorter than this; long-distance (low-magnification) lenses stay dry.
MAX_IMMERSION_BRIDGE_MM: float = 1.0


# --- Objectives ------------------------------------------------------------

OBJECTIVES: dict[str, Objective] = {
    obj.name: obj
    for obj in (
        # Parfocal errors: a few um at most, invisible at 10x (depth of field
        # ~8 um) but enough to need a fine-focus touch-up at 63x and 100x.
        Objective("10x / 0.30 Dry", 10.0, 0.30, AIR, working_distance_mm=16.0, parfocal_error_um=2.0),
        Objective("40x / 0.75 Dry", 40.0, 0.75, AIR, working_distance_mm=0.66, parfocal_error_um=0.0),
        Objective("63x / 1.40 Oil", 63.0, 1.40, OIL, working_distance_mm=0.14, parfocal_error_um=-0.8),
        Objective("100x / 1.45 Oil", 100.0, 1.45, OIL, working_distance_mm=0.13, parfocal_error_um=0.6),
    )
}


# --- Camera ----------------------------------------------------------------

# Physical pixel size of a typical scientific CMOS (sCMOS) camera sensor.
CAMERA_PIXEL_SIZE_UM: float = 6.5


@dataclass(frozen=True)
class Camera:
    """A digital scientific camera (detector chain: photons -> electrons -> ADU).

    - quantum_efficiency: fraction of arriving photons that free an electron.
    - read_noise_e: Gaussian noise (rms electrons) added when a pixel is read out.
    - full_well_e: electrons a pixel can hold before it saturates.
    - gain_e_per_adu: electrons per digital count (analog-to-digital unit).
    - offset_adu: constant added so that noise around zero is not cut off.
    - bit_depth: the digitizer delivers values 0 .. 2**bit_depth - 1.
    Dark current is omitted: in a cooled sCMOS it is < 0.1 e/pixel/s, invisible
    at microscopy exposure times.
    """

    name: str
    pixel_size_um: float
    quantum_efficiency: float
    read_noise_e: float
    full_well_e: float
    gain_e_per_adu: float
    offset_adu: int
    bit_depth: int

    def __post_init__(self) -> None:
        if not 0.0 < self.quantum_efficiency <= 1.0:
            raise ValueError(f"QE must be in (0, 1], got {self.quantum_efficiency}")
        if min(self.pixel_size_um, self.full_well_e, self.gain_e_per_adu) <= 0:
            raise ValueError("Pixel size, full well and gain must be positive")

    @property
    def max_adu(self) -> int:
        """Largest digital value the camera can output (e.g. 65535 for 16 bit)."""
        return 2**self.bit_depth - 1


# Typical values for a modern front-illuminated sCMOS camera.
SCMOS_CAMERA = Camera(
    name="sCMOS (16-bit)",
    pixel_size_um=CAMERA_PIXEL_SIZE_UM,
    quantum_efficiency=0.80,
    read_noise_e=1.6,
    full_well_e=30_000.0,
    # 0.45 e/ADU maps the full well (30,000 e) slightly above 65,535 ADU, so a
    # full pixel always reads exactly 65,535: saturation is unambiguous.
    gain_e_per_adu=0.45,
    offset_adu=100,
    bit_depth=16,
)


# --- Fluorophores and light path ------------------------------------------

@dataclass(frozen=True)
class Fluorophore:
    """Photophysics of one fluorescent dye or protein (peak values)."""

    name: str
    excitation_wavelength_nm: float
    emission_wavelength_nm: float
    extinction_coefficient_per_m_cm: float  # molar absorption at the excitation peak
    quantum_yield: float  # emitted photons per absorbed photon


EGFP = Fluorophore("EGFP", 488.0, 507.0, extinction_coefficient_per_m_cm=56_000.0, quantum_yield=0.60)

FLUOROPHORES: dict[str, Fluorophore] = {f.name: f for f in (EGFP,)}

# Fraction of collected emission that reaches the camera (dichroic, emission
# filter, tube lens, glass surfaces). Typical widefield values are 0.4 - 0.6.
EMISSION_PATH_TRANSMISSION: float = 0.5

PLANCK_CONSTANT_J_S: float = 6.626e-34
SPEED_OF_LIGHT_M_S: float = 2.998e8
AVOGADRO_PER_MOL: float = 6.022e23

# Simulation grid size in XY (see CLAUDE.md: keep at 512 x 512 for speed).
IMAGE_SIZE_PX: int = 512


# --- Control ranges for the interactive UI ---------------------------------

# Focal-plane range simulated in full detail (from 3 um below the coverslip
# surface to 3.5 um above the tallest cells). Further out, the image is the
# edge image with extra geometric defocus blur (focus.blur_far_defocus).
FOCUS_RANGE_UM: tuple[float, float] = (-3.0, 8.0)

# Focus drive: like on a real stand, the coarse and fine knobs turn the same
# drive, so the fine knob works over the whole travel. Focus position 0 = the
# coverslip surface in focus (up to the objective's parfocal error);
# positive = objective closer to the sample.
FOCUS_TRAVEL_UM: tuple[float, float] = (-1000.0, 1000.0)
# Knob sensitivity: (um per pixel dragged, um per mouse-wheel notch or arrow key).
COARSE_FOCUS_SENSITIVITY_UM: tuple[float, float] = (2.0, 20.0)
FINE_FOCUS_SENSITIVITY_UM: tuple[float, float] = (0.05, 0.25)

# The stage can move the field center up to this far from the slide center (X and Y).
STAGE_LIMIT_UM: float = 200.0

# Roughly logarithmic steps: light levels span several orders of magnitude.
LASER_POWER_STEPS_MW: tuple[float, ...] = (
    0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0,
)
EXPOSURE_STEPS_MS: tuple[float, ...] = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
BINNING_OPTIONS: tuple[int, ...] = (1, 2)
