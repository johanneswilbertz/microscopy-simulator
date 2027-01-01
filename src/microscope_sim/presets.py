"""Hardware presets and physical constants for the simulated microscope.

All objective, immersion medium, and camera definitions live here so that
educators can adjust the virtual microscope without touching physics code.
Values are typical for modern research microscopes, not one specific vendor.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from .spinning_disk import NipkowDisk


@dataclass(frozen=True)
class ImmersionMedium:
    """The medium between the front lens of the objective and the coverslip."""

    name: str
    refractive_index: float

    def __post_init__(self) -> None:
        if self.refractive_index < 1.0:
            raise ValueError(f"Refractive index must be >= 1.0, got {self.refractive_index}")


@dataclass(frozen=True)
class PhaseRing:
    """Zernike phase contrast: a condenser annulus and the matching ring in the objective.

    In Koehler illumination the annulus is imaged onto the objective's back
    focal plane, where a ring (slightly wider than the annulus image) dims
    the direct, unscattered light and shifts its phase by a quarter wave.
    Light scattered by the specimen mostly passes beside the ring, so the
    two interfere and invisible phase delays become intensity. Both are
    given as NA (radius in the pupil = NA / lambda).
    """

    name: str
    annulus_na: tuple[float, float]  # condenser annulus, inner and outer NA
    ring_na: tuple[float, float]  # phase ring in the objective pupil, inner and outer NA
    ring_amplitude: float = 0.5  # amplitude transmission of the ring (0.5 = 25 % of the direct light)
    # The ring advances the direct light by a quarter wave (-pi/2 here: positive phase = delayed), so it
    # interferes destructively with light scattered by denser matter: positive (dark) phase contrast.
    ring_phase_rad: float = -1.5707963267948966


# Annuli of a universal condenser turret and the rings of matching objectives.
PHASE_RINGS: dict[str, PhaseRing] = {
    ring.name: ring
    for ring in (
        PhaseRing("Ph1", annulus_na=(0.09, 0.12), ring_na=(0.08, 0.13)),
        PhaseRing("Ph2", annulus_na=(0.21, 0.26), ring_na=(0.20, 0.27)),
        PhaseRing("Ph3", annulus_na=(0.43, 0.50), ring_na=(0.42, 0.51)),
    )
}
# Condenser turret positions: an open aperture (brightfield), a phase annulus, or DIC.
DIC_POSITION: str = "DIC"
CONDENSER_POSITIONS: tuple[str, ...] = ("Brightfield", *PHASE_RINGS, DIC_POSITION)

# DIC (Nomarski): a polarizer, a Wollaston/Nomarski prism under the condenser
# and one above the objective, then an analyzer. The prisms split the light
# into two beams a "shear" apart; the analyzer makes them interfere.
DIC_SHEAR_FRACTION: float = 0.4  # shear = 0.4 x lambda / NA of the objective (just below its resolution)
DIC_SHEAR_ANGLE_DEG: float = 45.0  # shear direction: the image diagonal (sets the 'light' direction)
# Bias retardation between the two beams (moving the objective prism or a de Senarmont
# compensator): 0 = dark background; +-lambda/4 at 550 nm = half the light, flat relief.
DIC_BIAS_LIMIT_NM: float = 135.0
DIC_BIAS_STEP_NM: float = 5.0
DIC_DEFAULT_BIAS_NM: float = 70.0  # ~lambda/8: the classic gray, shadow-cast look
# Polarizer on the unpolarized lamp light (~40 %) times the analyzer's loss on polarized light (~85 %).
DIC_POLARIZER_TRANSMISSION: float = 0.35
# Crossed polarizers never block all light (imperfect extinction, strain in the glass): this
# fraction of the brightfield background leaks through even at zero bias.
DIC_EXTINCTION_LEAK: float = 0.001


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
    phase_ring: str | None = None  # a key of PHASE_RINGS for phase-contrast (Ph) objectives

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

# --- Specimen media ----------------------------------------------------------
# The liquid (or mountant) the specimen sits in. Its refractive index limits
# the light a lens can collect (photon_budget.collected_fraction) and, later,
# sets the phase contrast of cells (their index minus the medium's).
PBS = ImmersionMedium(name="PBS", refractive_index=1.334)
CULTURE_MEDIUM = ImmersionMedium(name="Culture medium", refractive_index=1.337)
MOUNTANT = ImmersionMedium(name="Mountant (glycerol-based)", refractive_index=1.46)

SPECIMEN_MEDIA: dict[str, ImmersionMedium] = {m.name: m for m in (WATER, PBS, CULTURE_MEDIUM, MOUNTANT)}

# --- Transmitted light: what unstained structures do to light ---------------
# Refractive index of each structure (tomographic phase microscopy of cultured
# cells, e.g. Schuermann et al. 2016: nuclei slightly BELOW the cytoplasm,
# nucleoli clearly above). Contrast in transmitted light comes from the index
# difference to what surrounds a structure, STRUCTURE_PARENT (None = the
# specimen's medium): the volumes of inner structures are also counted in
# their parent, so only the excess index is added for them.
STRUCTURE_REFRACTIVE_INDEX: dict[str, float] = {
    "cytoplasm": 1.360,
    "nucleus": 1.355,
    "nucleolus": 1.385,
    "chromosomes": 1.39,
    "polystyrene": 1.59,
    "silica": 1.46,  # silica microspheres (~1.45-1.46): matched by a glycerol mountant
}
STRUCTURE_PARENT: dict[str, str | None] = {
    "cytoplasm": None,
    "nucleus": None,  # cut out of the cytoplasm (the cell body excludes it)
    "nucleolus": "nucleus",
    "chromosomes": "cytoplasm",
    "polystyrene": None,
    "silica": None,
}
# Intensity absorption coefficient (1/um). Unstained cells and polystyrene
# absorb almost nothing: they are seen through their phase delay alone.
STRUCTURE_ABSORPTION_PER_UM: dict[str, float] = {name: 0.0 for name in STRUCTURE_REFRACTIVE_INDEX}
# Transmitted light is imaged through a green filter (standard for phase contrast).
TRANSMITTED_WAVELENGTH_NM: float = 550.0

# Brightfield lamp (Koehler illumination). Photons per um^2 of sample per ms
# with the lamp at 100 % and the condenser fully open (CONDENSER_MAX_NA).
# Calibrated so that 40x, condenser NA 0.4, lamp 30 %, 100 ms fills the
# camera to about half its full well (a typical starting point).
LAMP_PHOTONS_PER_UM2_PER_MS: float = 150_000.0
CONDENSER_MAX_NA: float = 0.9  # dry universal condenser
LAMP_DEFAULT_PERCENT: float = 30.0
CONDENSER_DEFAULT_NA: float = 0.4
TRANSMITTED_LAYER_STEP_UM: float = 0.125  # finest slab thickness of the transmitted-light specimen model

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
        Objective("10x / 0.30 Dry Ph1", 10.0, 0.30, AIR, working_distance_mm=16.0, parfocal_error_um=2.0,
                  phase_ring="Ph1"),
        Objective("40x / 0.75 Dry", 40.0, 0.75, AIR, working_distance_mm=0.66, parfocal_error_um=0.0),
        Objective("40x / 0.75 Dry Ph2", 40.0, 0.75, AIR, working_distance_mm=0.66, parfocal_error_um=0.0,
                  phase_ring="Ph2"),
        # Water immersion, as the C-Apochromat 40x / 1.2 W of the lab's LSM 990: it images deep into
        # watery samples without the focal shift and depth aberration of an oil lens. Working
        # distance and parfocal error are typical values (datasheet class, ~0.28 mm; not measured on the
        # lab's lens: OBJECTIVE_TYPICAL_VALUES); the correction collar stays at the right setting.
        Objective("40x / 1.20 Water", 40.0, 1.20, WATER, working_distance_mm=0.28, parfocal_error_um=0.5),
        Objective("63x / 1.40 Oil", 63.0, 1.40, OIL, working_distance_mm=0.14, parfocal_error_um=-0.8),
        Objective("63x / 1.40 Oil Ph3", 63.0, 1.40, OIL, working_distance_mm=0.14, parfocal_error_um=-0.8,
                  phase_ring="Ph3"),
        Objective("100x / 1.45 Oil", 100.0, 1.45, OIL, working_distance_mm=0.13, parfocal_error_um=0.6),
    )
}


# Lens values that are typical (datasheet class) rather than measured on the lab's own lens: the app,
# README and metadata label them "typical value" (PROJECT §5 Q5). Kept apart from `Objective` so the
# lens's description, and with it every cached optics key and the plan table, stays unchanged.
OBJECTIVE_TYPICAL_VALUES: dict[str, tuple[str, ...]] = {
    "40x / 1.20 Water": ("working_distance_mm", "parfocal_error_um"),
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
    - qe_curve: (wavelength_nm, QE) points of a measured curve (empty: one QE for all
      colors); quantum_efficiency is then the curve's peak.
    - gain_mode: the readout mode these gain, read noise and bit depth belong to (G1,
      CAMERA_GAIN_MODES; `in_mode` switches).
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
    qe_curve: tuple[tuple[float, float], ...] = ()
    gain_mode: str = "16-bit high dynamic range"

    def in_mode(self, mode_name: str) -> "Camera":
        """The same sensor read out in another gain mode (CAMERA_GAIN_MODES): its gain, read noise
        and bit depth; QE, pixel size, full well and offset stay."""
        if mode_name == self.gain_mode:
            return self
        mode = CAMERA_GAIN_MODES[mode_name]
        return replace(self, gain_e_per_adu=mode.gain_e_per_adu, read_noise_e=mode.read_noise_e,
                       bit_depth=mode.bit_depth, gain_mode=mode_name)

    def __post_init__(self) -> None:
        if not 0.0 < self.quantum_efficiency <= 1.0:
            raise ValueError(f"QE must be in (0, 1], got {self.quantum_efficiency}")
        if min(self.pixel_size_um, self.full_well_e, self.gain_e_per_adu) <= 0:
            raise ValueError("Pixel size, full well and gain must be positive")
        if self.qe_curve and abs(max(qe for _, qe in self.qe_curve) - self.quantum_efficiency) > 1e-9:
            raise ValueError("quantum_efficiency must be the peak of qe_curve")

    def qe_at(self, wavelength_nm: float) -> float:
        """QE at this wavelength: linear between the curve's points (constant beyond its ends)."""
        if not self.qe_curve:
            return self.quantum_efficiency
        wavelengths_nm, qes = zip(*self.qe_curve)
        return float(np.interp(wavelength_nm, wavelengths_nm, qes))

    @property
    def full_pixel_adu(self) -> int:
        """ADU of a pixel holding a full well: offset + full well / gain (at most max_adu)."""
        return min(self.max_adu, int(self.offset_adu + self.full_well_e / self.gain_e_per_adu))

    @property
    def saturated_from_adu(self) -> int:
        """Pixels at or above this are saturated: max_adu, or 5 read-noise sigma below a full
        pixel if the full well digitizes below max_adu (its read noise scatters it)."""
        if self.full_pixel_adu >= self.max_adu:
            return self.max_adu
        return self.full_pixel_adu - math.ceil(5 * self.read_noise_e / self.gain_e_per_adu)

    @property
    def max_adu(self) -> int:
        """Largest digital value the camera can output (e.g. 65535 for 16 bit)."""
        return 2**self.bit_depth - 1


@dataclass(frozen=True)
class CameraGainMode:
    """One readout mode of an sCMOS camera (G1). A pixel's charge is read through an amplifier of
    fixed gain: high gain spreads few electrons over many grey levels (fine steps, the lowest read
    noise, but 4095 levels hold only ~1,000 e: bright pixels saturate); low gain fits the whole
    full well into 12 bits, but one grey level is several electrons (quantization noise
    gain / sqrt(12) once the signal's own noise spans a level; below that, faint detail and even the
    read noise round away). A 16-bit high-dynamic-range mode reads each pixel through both amplifiers and
    merges the two readings; real cameras then reach about high gain's read noise in the dark, while
    this mode keeps today's 1.6 e so that existing images stay the same (DESIGN §2.1).
    Binning (camera._bin) sums into the same range: in a 12-bit mode the sum must fit 4095 levels too.
    Typical sCMOS datasheet values, not measured on the lab's camera (verified False)."""

    gain_e_per_adu: float
    read_noise_e: float
    bit_depth: int
    verified: bool = False


CAMERA_GAIN_MODES: dict[str, CameraGainMode] = {
    # Today's camera (SCMOS_CAMERA below): the full well just fills the 16-bit range.
    "16-bit high dynamic range": CameraGainMode(gain_e_per_adu=0.45, read_noise_e=1.6, bit_depth=16),
    # (4095 - 100 offset) x 0.25 e = 998.75 e before the digitizer is full (not 4095 x 0.25: the offset
    # takes the bottom 100 levels).
    "12-bit high gain": CameraGainMode(gain_e_per_adu=0.25, read_noise_e=1.1, bit_depth=12),
    # (4095 - 100) x 7.5 e = 29,962 e, about the full well; quantization noise 7.5 / sqrt(12) = 2.17 e rms,
    # more than the read noise.
    "12-bit low gain": CameraGainMode(gain_e_per_adu=7.5, read_noise_e=1.6, bit_depth=12),
}
DEFAULT_CAMERA_GAIN_MODE = "16-bit high dynamic range"


# Typical values for a modern front-illuminated sCMOS camera.
SCMOS_CAMERA = Camera(
    name="Generic sCMOS",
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
    """Photophysics of one fluorescent dye or protein.

    Spectra (spectra.py) are smooth skewed peaks: absorption falls off slowly
    toward the blue and steeply toward the red; emission the other way round,
    with a vibronic shoulder that gives the long red tail responsible for
    much of the bleed-through. Widths are Gaussian sigmas on each side.
    """

    name: str
    excitation_wavelength_nm: float  # absorption peak
    emission_wavelength_nm: float  # emission peak
    extinction_coefficient_per_m_cm: float  # molar absorption at the excitation peak
    quantum_yield: float  # emitted photons per absorbed photon
    excitation_sigma_blue_nm: float = 40.0
    excitation_sigma_red_nm: float = 14.0
    emission_sigma_blue_nm: float = 10.0
    emission_sigma_red_nm: float = 30.0
    # Photostability as defined by Shaner et al. 2005 (Nat. Methods 2:905, Table 1):
    # time for the emission of a molecule population to fall from 1,000 to
    # 500 photons/s per molecule under widefield arc-lamp illumination
    # (<= 10 W/cm^2). The bleaching quantum yield follows from it (bleaching.py).
    photostability_half_life_s: float = 100.0
    # Excited-state lifetime: a focused laser spot excites a molecule k_exc times per second; above
    # k_exc x lifetime ~ 0.1 the dye starts to saturate (microscope.peak_excited_fraction, C1a).
    lifetime_ns: float = 3.0  # typical of the dyes here (approximate where not set)


# Widths chosen to reproduce typical published spectra where it matters for
# the image: relative excitation at the laser lines (DAPI ~0.3 at 405 nm,
# EGFP ~0.1 at 405 nm, mCherry ~0.1 at 488 nm) and the emission tails.
DAPI = Fluorophore(
    "DAPI", 358.0, 461.0, extinction_coefficient_per_m_cm=27_000.0, quantum_yield=0.62,
    excitation_sigma_blue_nm=25.0, excitation_sigma_red_nm=30.0,
    emission_sigma_blue_nm=22.0, emission_sigma_red_nm=45.0,
    # No standardized value published; DNA-bound DAPI fades visibly within
    # tens of seconds under UV (and photoconverts). Estimate: less stable than
    # the fluorescent proteins below, more stable than fluorescein (5.2 s).
    photostability_half_life_s=20.0,
)
EGFP = Fluorophore(
    "EGFP", 488.0, 507.0, extinction_coefficient_per_m_cm=56_000.0, quantum_yield=0.60,
    excitation_sigma_blue_nm=40.0, excitation_sigma_red_nm=14.0,
    emission_sigma_blue_nm=10.0, emission_sigma_red_nm=30.0,
    photostability_half_life_s=174.0,  # Shaner et al. 2005, Table 1
    lifetime_ns=2.6,  # EGFP ~2.6 ns (literature)
)
MCHERRY = Fluorophore(
    "mCherry", 587.0, 610.0, extinction_coefficient_per_m_cm=72_000.0, quantum_yield=0.22,
    excitation_sigma_blue_nm=45.0, excitation_sigma_red_nm=15.0,
    emission_sigma_blue_nm=15.0, emission_sigma_red_nm=30.0,
    photostability_half_life_s=96.0,  # Shaner et al. 2005, Table 1
    lifetime_ns=1.5,  # mCherry ~1.5 ns (literature)
)

# Hoechst 33342: cell-permeant DNA stain for live cells (DAPI needs fixed or
# permeabilized cells). DNA-bound: absorption peak ~350 nm, emission 461 nm,
# epsilon ~45,000 /M/cm, quantum yield ~0.4 (approximate literature values;
# it is excited at 405 nm on the absorption tail, like DAPI). Its UV/violet
# excitation and DNA binding make it strongly phototoxic in live cells.
HOECHST = Fluorophore(
    "Hoechst", 350.0, 461.0, extinction_coefficient_per_m_cm=45_000.0, quantum_yield=0.40,
    excitation_sigma_blue_nm=25.0, excitation_sigma_red_nm=30.0,
    emission_sigma_blue_nm=22.0, emission_sigma_red_nm=45.0,
    photostability_half_life_s=20.0,  # estimate, as for DAPI
)

# Synthetic dyes for fixed-cell stains (cytoskeleton specimen): phalloidin-Alexa
# Fluor 488 on F-actin, an anti-tubulin antibody with Alexa Fluor 647 on
# microtubules (the far-red Cy5 channel). Peaks, extinction coefficients and
# quantum yields as published by the manufacturer (Thermo Fisher). Widths tuned
# like the others: Alexa 488 ~0.97 at 488 nm, Alexa 647 ~0.95 at 640 nm and
# ~0.01 at 561 nm. Photostability: no value on the Shaner et al. scale exists
# for synthetic dyes; estimates (both are known to be more photostable than
# fluorescein and EGFP under widefield light).
ALEXA488 = Fluorophore(
    "Alexa 488", 496.0, 519.0, extinction_coefficient_per_m_cm=71_000.0, quantum_yield=0.92,
    excitation_sigma_blue_nm=35.0, excitation_sigma_red_nm=12.0,
    emission_sigma_blue_nm=10.0, emission_sigma_red_nm=28.0,
    photostability_half_life_s=300.0,  # estimate
    lifetime_ns=4.1,  # Thermo Fisher
)
ALEXA647 = Fluorophore(
    "Alexa 647", 650.0, 665.0, extinction_coefficient_per_m_cm=239_000.0, quantum_yield=0.33,
    excitation_sigma_blue_nm=30.0, excitation_sigma_red_nm=14.0,
    emission_sigma_blue_nm=10.0, emission_sigma_red_nm=30.0,
    photostability_half_life_s=200.0,  # estimate
    lifetime_ns=1.0,  # Thermo Fisher
)

# Autofluorescence of C. elegans gut granules (lysosome-related organelles): a mix of
# blue-emitting anthranilic-acid glucosyl esters (excited in the UV-violet, emission
# ~430 nm) and broader lipofuscin-like pigments (excited up to ~500 nm, emission into
# the yellow-red). Modelled as one broad "dye": excitation ~0.87 at 405 nm, ~0.26 at
# 488 nm, ~0.03 at 561 nm and ~0.001 at 640 nm; emission peak 450 nm with a long red
# tail, so the granules appear strongly in the DAPI channel, clearly in the GFP channel
# and faintly in the mCherry channel. "Molecules" are emitter equivalents (epsilon and
# quantum yield are effective values, not measured). Bleaches under violet light.
GUT_AUTOFLUORESCENCE = Fluorophore(
    "Gut autofluorescence", 365.0, 450.0, extinction_coefficient_per_m_cm=20_000.0, quantum_yield=0.2,
    excitation_sigma_blue_nm=30.0, excitation_sigma_red_nm=75.0,
    emission_sigma_blue_nm=25.0, emission_sigma_red_nm=70.0,
    photostability_half_life_s=30.0,  # estimate
)

# Autofluorescence of the zebrafish embryo, above all of its yolk (lipoprotein
# platelets; Shi et al. 2009 and ZFIN images show yolk in the GFP and RFP channels).
# Modelled as one broad "dye": excitation ~1 at 405 nm, ~0.45 at 488 nm, ~0.07 at
# 561 nm; emission peak 525 nm, wide on both sides (~0.25 at 450 nm, ~0.6 at
# 610 nm). So the yolk is bright in the GFP channel, clear in the DAPI channel
# and dimmer, but present, in the mCherry channel. Effective values, not measured.
YOLK_AUTOFLUORESCENCE = Fluorophore(
    "Yolk autofluorescence", 400.0, 525.0, extinction_coefficient_per_m_cm=20_000.0, quantum_yield=0.2,
    excitation_sigma_blue_nm=40.0, excitation_sigma_red_nm=70.0,
    emission_sigma_blue_nm=45.0, emission_sigma_red_nm=85.0,
    photostability_half_life_s=60.0,  # estimate
)

# Chlorophyll in the chloroplasts of a leaf (chlorophyll a and b with their antenna
# carotenoids). Real absorption has two bands, the Soret band (~430-470 nm) and the
# Qy band (~670 nm), with a dip in the green; one peak cannot show both, so it is
# modelled as one broad band (excitation ~0.75 at 405 nm, ~0.95 at 488 nm, ~0.7 at
# 561 nm and ~0.4 at 640 nm): chloroplasts glow under every laser. Emission peaks at
# 682 nm with a steep blue edge and a far-red shoulder: bright in the Cy5 channel,
# a faint edge in the mCherry channel, nothing in the GFP or DAPI channels.
# Quantum yield ~0.05 in vivo (most absorbed light drives photosynthesis).
CHLOROPHYLL = Fluorophore(
    "Chlorophyll", 435.0, 682.0, extinction_coefficient_per_m_cm=80_000.0, quantum_yield=0.05,
    excitation_sigma_blue_nm=40.0, excitation_sigma_red_nm=150.0,
    emission_sigma_blue_nm=18.0, emission_sigma_red_nm=40.0,
    photostability_half_life_s=60.0,  # estimate
)

# Blue autofluorescence of the leaf's upper (adaxial) epidermis: phenylpropanoids,
# above all sinapate esters (a UV screen) and wall-bound ferulate, emission ~440-470 nm.
# Effective "dye": excitation ~0.9 at 405 nm and ~0.1 at 488 nm; emission peak 460 nm
# with a tail into the green, so the walls glow in the DAPI channel and faintly in GFP.
WALL_AUTOFLUORESCENCE = Fluorophore(
    "Cell wall autofluorescence", 380.0, 460.0, extinction_coefficient_per_m_cm=20_000.0, quantum_yield=0.2,
    excitation_sigma_blue_nm=30.0, excitation_sigma_red_nm=50.0,
    emission_sigma_blue_nm=25.0, emission_sigma_red_nm=60.0,
    photostability_half_life_s=60.0,  # estimate
)

FLUOROPHORES: dict[str, Fluorophore] = {
    f.name: f for f in (DAPI, HOECHST, EGFP, MCHERRY, ALEXA488, ALEXA647, GUT_AUTOFLUORESCENCE, YOLK_AUTOFLUORESCENCE,
                        CHLOROPHYLL, WALL_AUTOFLUORESCENCE)
}


@dataclass(frozen=True)
class FilterCube:
    """Excitation filter + dichroic + emission filter, as one turret position.

    Bands are (center_nm, full_width_nm) with ideal edges: a laser line is
    used only if it falls inside an excitation band; emitted light passes
    only inside an emission band (blocking outside is complete).
    """

    name: str
    excitation_bands_nm: tuple[tuple[float, float], ...]
    emission_bands_nm: tuple[tuple[float, float], ...]


FILTER_CUBES: dict[str, FilterCube] = {
    cube.name: cube
    for cube in (
        FilterCube("DAPI (405 / 450-50)", ((405.0, 10.0),), ((450.0, 50.0),)),
        FilterCube("GFP (488 / 525-50)", ((488.0, 10.0),), ((525.0, 50.0),)),
        FilterCube("mCherry (561 / 610-60)", ((561.0, 14.0),), ((610.0, 60.0),)),
        FilterCube("Cy5 (640 / 690-50)", ((640.0, 14.0),), ((690.0, 50.0),)),
        # Multi-band cube: all four lines at once, four narrow emission windows.
        FilterCube(
            "Quad band (405/488/561/640)",
            ((405.0, 10.0), (488.0, 10.0), (561.0, 14.0), (640.0, 14.0)),
            ((440.0, 40.0), (521.0, 21.0), (607.0, 34.0), (700.0, 45.0)),
        ),
    )
}

# Laser lines of the light source (each can be switched on or off).
LASER_LINES_NM: tuple[float, ...] = (405.0, 488.0, 561.0, 640.0)

QUAD_CUBE_NAME = "Quad band (405/488/561/640)"


@dataclass(frozen=True)
class Channel:
    """One channel of a multi-channel acquisition (one camera frame each).

    Sequential mode: the channel's own single-band cube and only its laser.
    Simultaneous excitation: all channel lasers through the quad dichroic,
    and a filter wheel in front of the camera puts `wheel_emission_band_nm`
    (one window of the quad dichroic) into the beam for this channel's frame.
    LED widefield microscope: its one multiband cube stays in place and
    only this channel's LED (`led_nm`) is on during its frame.
    Point-scanning confocal: the main beam splitter reflects all four laser lines, and the
    channel's detector records the emission window `scan_window_nm` (`scan_window_path`).
    """

    name: str
    laser_nm: float
    cube_name: str
    wheel_emission_band_nm: tuple[float, float]  # (center, full width)
    color_rgb: tuple[float, float, float]  # false color in the overlay (0-1)
    led_nm: float = 0.0  # Colibri 7 LED for this channel behind set 90 HE
    scan_window_nm: tuple[float, float] = (0.0, 0.0)  # confocal detection window (lower, upper edge)


CHANNELS: dict[str, Channel] = {
    channel.name: channel
    for channel in (
        # Blue / green / magenta / magenta (D3): no red next to green, which red-green colour-blind
        # students cannot tell apart. mCherry and Cy5 share magenta: no specimen labels both.
        # Grey is kept for the transmitted-light channel.
        Channel("DAPI", 405.0, "DAPI (405 / 450-50)", (440.0, 40.0), (0.25, 0.45, 1.0), led_nm=385.0,
                scan_window_nm=(415.0, 480.0)),
        Channel("GFP", 488.0, "GFP (488 / 525-50)", (521.0, 21.0), (0.0, 1.0, 0.0), led_nm=470.0,
                scan_window_nm=(495.0, 550.0)),
        Channel("mCherry", 561.0, "mCherry (561 / 610-60)", (607.0, 34.0), (1.0, 0.0, 1.0), led_nm=567.0,
                scan_window_nm=(570.0, 630.0)),
        Channel("Cy5", 640.0, "Cy5 (640 / 690-50)", (700.0, 45.0), (1.0, 0.0, 1.0), led_nm=625.0,
                scan_window_nm=(650.0, 730.0)),
    )
}


def emission_wheel_path(channel: Channel) -> FilterCube:
    """Quad dichroic (all four laser lines) + this channel's emission filter in the wheel."""
    return FilterCube(
        f"Quad dichroic + {channel.name} emitter",
        FILTER_CUBES[QUAD_CUBE_NAME].excitation_bands_nm,
        (channel.wheel_emission_band_nm,),
    )


def scan_window_path(channel: Channel) -> FilterCube:
    """Point-scanning confocal (C1a): the main beam splitter for all four laser lines (the quad
    dichroic's bands) and this channel's detection window (set by the scan head's secondary
    dichroics and the detector's spectral slit; ideal edges). The windows leave out every laser
    line and do not overlap, so two detectors can record two channels at once."""
    lower_nm, upper_nm = channel.scan_window_nm
    return FilterCube(
        f"Confocal {channel.name} window ({lower_nm:g}-{upper_nm:g} nm)",
        FILTER_CUBES[QUAD_CUBE_NAME].excitation_bands_nm,
        (((lower_nm + upper_nm) / 2.0, upper_nm - lower_nm),),
    )


SCAN_WINDOW_PATHS: dict[str, FilterCube] = {name: scan_window_path(c) for name, c in CHANNELS.items()}

# Every light path an acquisition can use: the turret cubes, plus the
# quad dichroic with each emission-wheel filter (simultaneous excitation),
# plus the point-scanning confocal's detection windows.
LIGHT_PATHS: dict[str, FilterCube] = {
    **FILTER_CUBES,
    **{path.name: path for path in map(emission_wheel_path, CHANNELS.values())},
    **{path.name: path for path in SCAN_WINDOW_PATHS.values()},
}

# --- LED light source and filter set of the LED widefield microscope (PROJECT.md H2, H3) ------
# An LED has a fixed radiance (brightness per area and angle), not a fixed power: the
# objective, which also condenses the excitation light, delivers an irradiance ~ L pi NA^2,
# the same for every magnification (a laser's fixed power gets concentrated ~ M^2 instead).

@dataclass(frozen=True)
class Led:
    """One LED module. Its band is a Gaussian of full width at half maximum `fwhm_nm` around
    `center_nm` (incl. the light source's own clean-up filter). `irradiance_w_per_cm2` is the
    whole band at the center of the field, at 100 % intensity, through an LED_REFERENCE_NA
    objective, BEFORE the cube's excitation filter (spectra.led_transmitted_fraction gives the
    part that passes; a power-meter reading taken through the cube is divided by it)."""

    center_nm: float
    fwhm_nm: float
    irradiance_w_per_cm2: float


@dataclass(frozen=True)
class LedSource:
    """An LED light source with Koehler illumination: the open field diaphragm lights an even
    disc of diameter field_number_mm / M at the sample, `corner_falloff` dimmer at the camera
    field's corners (vignetting)."""

    name: str
    leds: tuple[Led, ...]
    field_number_mm: float = 23.0
    corner_falloff: float = 0.10

    def led(self, center_nm: float) -> Led:
        return next(led for led in self.leds if led.center_nm == center_nm)

    @property
    def lines_nm(self) -> tuple[float, ...]:
        return tuple(led.center_nm for led in self.leds)


LED_REFERENCE_NA: float = 1.4
# Zeiss Colibri 7 (7 LEDs). Placeholder irradiances (no power-meter values yet): widefield LED
# systems give ~1-10 W/cm^2 (Laissue et al. 2017, Nat. Methods 14:657); green and amber are weaker
# (the LED "green gap"). P10 (user, 2026-12-29): the first values (470 nm: 5 W/cm^2 at NA 1.4) put
# only ~3.7 mW at the sample under a 40x / 0.75 at 100 % (Koehler field 23 mm / 40), ~3 % of the
# 469 nm LED's 110 mW nominal output; all were raised 4x (an estimate: ~15 mW there, ~13 %).
# Replace with power-meter readings at the sample.
LED_IRRADIANCE_ESTIMATE_FACTOR: float = 4.0
COLIBRI_7 = LedSource("Colibri 7", tuple(Led(nm, fwhm_nm, LED_IRRADIANCE_ESTIMATE_FACTOR * e) for nm, fwhm_nm, e in (
    (385.0, 15.0, 3.0), (420.0, 20.0, 4.0), (470.0, 25.0, 5.0), (520.0, 35.0, 1.5),
    (567.0, 30.0, 2.5), (590.0, 25.0, 1.5), (625.0, 20.0, 3.0),
)))
LED_INTENSITY_STEPS_PERCENT: tuple[float, ...] = (1, 2, 5, 10, 20, 30, 50, 70, 100)
DEFAULT_LED_INTENSITY_PERCENT: float = 50.0
# Zeiss filter set 90 HE: one quad-band cube for DAPI/GFP/RFP/Cy5 (beamsplitter 405/493/575/653
# assumed ideal); channels are switched by switching LEDs, not cubes.
SET_90_HE = FilterCube(
    "Set 90 HE (385/469/555/631)",
    excitation_bands_nm=((385.0, 30.0), (469.0, 38.0), (555.0, 30.0), (631.0, 33.0)),
    emission_bands_nm=((425.0, 30.0), (514.0, 30.0), (592.0, 25.0), (709.0, 100.0)),
)
LIGHT_PATHS[SET_90_HE.name] = SET_90_HE


# Spinning-disk pinhole disks (C2a; spinning_disk.NipkowDisk, sizes on the disk). CSU-W1: 50 um pinholes
# (Yokogawa datasheet: diameter); its pitch is NOT in the datasheet, which says only "wider inter-pinhole
# distance" than the CSU-X1: 500 um is the commonly cited value, a placeholder until the lab confirms it.
# CSU-X1: 50 um at 253 um (literature reference), for comparison (crosstalk ~4x the W1's).
CSU_W1_DISK = NipkowDisk("CSU-W1 type", pinhole_um=50.0, pitch_um=500.0, pitch_verified=False)
CSU_X1_DISK = NipkowDisk("CSU-X1 type (reference)", pinhole_um=50.0, pitch_um=253.0, pitch_verified=False)



@dataclass(frozen=True)
class CsuDisk:
    """A spinning-disk unit (C2a): its pinhole disk, the field its laser lights and its light losses
    outside the pinholes (those are in the PSF, spinning_disk.py). The laser is spread evenly over the
    lit field (`field_mm` on the disk, / M at the sample), much larger than the camera field, so only
    its share A_camera / A_lit reaches what the camera sees; the even field is a disc of the same
    area (`field_number_mm`). `excitation_throughput`: the laser power that leaves the objective /
    the power entering the unit (microlens collection into the pinholes, disk and dichroic);
    `emission_transmission`: the unit's relay optics and dichroic on the way to the camera."""

    name: str
    disk: NipkowDisk
    field_mm: tuple[float, float]
    excitation_throughput: float
    emission_transmission: float
    losses_verified: bool = False

    @property
    def lit_area_mm2(self) -> float:
        return self.field_mm[0] * self.field_mm[1]

    @property
    def field_number_mm(self) -> float:
        """Diameter of the disc with the lit field's area (on the disk)."""
        return math.sqrt(4.0 * self.lit_area_mm2 / math.pi)


# CSU-W1 type: field 17 x 16 mm (Yokogawa brochure). Throughputs are placeholders (to verify): the
# microlens array focuses most of the laser into the pinholes (assumed 50 % reaches the sample),
# and the unit's dichroic and relay lenses pass an assumed 75 % of the emission.
CSU_W1 = CsuDisk("CSU-W1 type", CSU_W1_DISK, field_mm=(17.0, 16.0), excitation_throughput=0.5,
                 emission_transmission=0.75, losses_verified=False)


@dataclass(frozen=True)
class PointDetector:
    """A photomultiplier of a point-scanning confocal (C1a, point_detector.py).

    - qe_curve: (wavelength_nm, QE) points of its photocathode (linear between them, constant
      beyond); quantum_efficiency is the peak.
    - excess_noise_factor F: the dynode chain multiplies every photoelectron by a random gain, so
      the signal's noise variance is F^2 x that of the photoelectrons (F = 1: a noise-free gain).
    - dark_counts_per_s: photoelectrons the cathode emits without light (thermal).
    - dead_time_ns: in photon counting (C1b), the time after a counted pulse during which the
      counter misses the next one (pulse width and electronics; to verify).
    `verified` False: placeholders until the lab gives figures (docs/PROJECT.md §5).
    """

    name: str
    qe_curve: tuple[tuple[float, float], ...]
    excess_noise_factor: float
    dark_counts_per_s: float
    dead_time_ns: float = 10.0
    verified: bool = False

    def __post_init__(self) -> None:
        if not all(0.0 < qe <= 1.0 for _, qe in self.qe_curve):
            raise ValueError("QE must be in (0, 1]")
        if self.excess_noise_factor < 1.0:
            raise ValueError("a multiplying detector adds noise: F >= 1")

    @property
    def quantum_efficiency(self) -> float:
        return max(qe for _, qe in self.qe_curve)

    def qe_at(self, wavelength_nm: float) -> float:
        wavelengths_nm, qes = zip(*self.qe_curve)
        return float(np.interp(wavelength_nm, wavelengths_nm, qes))


# Placeholders (to verify; shapes of typical datasheet curves). GaAsP photocathode: up to ~45 % in
# the green, falling steeply beyond 650 nm (Cy5 is dim on it). Multialkali (S20-type): ~25 % in
# the blue, ~5 % at 700 nm. Gain noise F ~ 1.3 for both; cooled GaAsP darks ~200/s, multialkali ~50/s.
GAASP_DETECTOR = PointDetector(
    "GaAsP", ((400.0, 0.25), (450.0, 0.35), (500.0, 0.42), (550.0, 0.45), (600.0, 0.42),
              (650.0, 0.33), (700.0, 0.15), (750.0, 0.03)), excess_noise_factor=1.3, dark_counts_per_s=200.0)
MULTIALKALI_DETECTOR = PointDetector(
    "Multialkali PMT", ((400.0, 0.25), (450.0, 0.24), (500.0, 0.20), (550.0, 0.15), (600.0, 0.10),
                        (650.0, 0.07), (700.0, 0.04), (750.0, 0.02)), excess_noise_factor=1.3, dark_counts_per_s=50.0)


@dataclass(frozen=True)
class ScanHead:
    """The scan head of a point-scanning confocal (C1a): its detectors, its pinhole steps (Airy
    units at the channel's detection window; None = wide open) and the transmission of its
    detection path outside the pinhole (scan mirrors, relay optics, dichroics; the pinhole's share
    is in the PSF, confocal.py). The laser power is set as the power at the sample."""

    name: str
    detectors: tuple[PointDetector, ...]
    pinhole_steps_au: tuple[float | None, ...]
    emission_transmission: float
    losses_verified: bool = False

    def detector(self, name: str) -> PointDetector:
        for detector in self.detectors:
            if detector.name == name:
                return detector
        raise KeyError(f"no detector {name!r} on the {self.name}")


# LSM 990-inspired (PROJECT.md §6): GaAsP and multialkali detectors; fixed pinhole steps, so that
# tables can be cached. Detection path transmission 60 % (placeholder, to verify).
PINHOLE_STEPS_AU: tuple[float | None, ...] = (0.2, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, None)
LSM_SCAN_HEAD = ScanHead("LSM type", (GAASP_DETECTOR, MULTIALKALI_DETECTOR), PINHOLE_STEPS_AU,
                         emission_transmission=0.6, losses_verified=False)


@dataclass(frozen=True)
class MicroscopeModel:
    """One microscope the student can work at. Every microscope carries the same objectives
    (OBJECTIVES, in turret order) and the same camera, so cached optics are shared between them
    (docs/PROJECT.md §6, S1); they differ in their fluorescence light source (None: the
    teaching lasers, LASER_LINES_NM; or an LED source) and its filter cubes (keys of LIGHT_PATHS).
    `default_objective` is the lens in place when the student sits down; `lamp_default_percent`
    the transmitted-light lamp setting that fills about half the camera range with it (PROJECT.md B14).
    `disk_unit`: a spinning-disk confocal (C2a) with the teaching lasers and cubes; `scan_head`: a
    point-scanning confocal (C1a) with the teaching lasers and its own detection windows. The
    confocals have no transmitted-light path in the simulator."""

    name: str
    default_objective: str = "40x / 0.75 Dry"
    led_source: "LedSource | None" = None
    filter_cube_names: tuple[str, ...] = tuple(FILTER_CUBES)
    camera: Camera = SCMOS_CAMERA
    lamp_default_percent: float = LAMP_DEFAULT_PERCENT
    disk_unit: CsuDisk | None = None
    laser_default_mw: float | None = None  # None: DEFAULT_LASER_POWER_MW
    scan_head: ScanHead | None = None
    extra_laser_steps_mw: tuple[float, ...] = ()  # power steps above LASER_POWER_STEPS_MW (stronger lasers)

    def __post_init__(self) -> None:
        if self.default_objective not in OBJECTIVES:
            raise ValueError(f"{self.default_objective!r} is not on the nosepiece")
        if (self.disk_unit is not None or self.scan_head is not None) and self.led_source is not None:
            raise ValueError("the confocals are lit by the lasers")
        if self.disk_unit is not None and self.scan_head is not None:
            raise ValueError("a microscope is a spinning disk or a point scanner, not both")

    @property
    def modality(self) -> str:
        """How the image is formed: "widefield", "spinning_disk" or "point_scan"."""
        if self.scan_head is not None:
            return "point_scan"
        return "widefield" if self.disk_unit is None else "spinning_disk"

    @property
    def has_transmitted_light(self) -> bool:
        return self.modality == "widefield"

    @property
    def default_laser_power_mw(self) -> float:
        return DEFAULT_LASER_POWER_MW if self.laser_default_mw is None else self.laser_default_mw

    @property
    def laser_power_steps_mw(self) -> tuple[float, ...]:
        """The laser power slider's steps on this microscope."""
        return LASER_POWER_STEPS_MW + self.extra_laser_steps_mw

    @property
    def objective_names(self) -> tuple[str, ...]:
        return tuple(OBJECTIVES)


TEACHING_MICROSCOPE = "Teaching microscope"
# Identical to the teaching microscope except its fluorescence light: Colibri-7-type LEDs through
# the multiband set 90 HE, channels switched by switching LEDs (PROJECT.md H2, H3; S1).
LED_MICROSCOPE = "LED widefield microscope"
# The teaching lasers and cubes through a CSU-W1-type disk onto the same camera (C2a). Its unit spreads
# the laser over its whole lit field (CsuDisk), so 1 mW gives the camera field about the irradiance of
# the widefield default (1 mW x 0.5 x 11.1 / 272 mm^2 = 0.02 mW there): the same light dose at start.
DISK_DEFAULT_LASER_POWER_MW: float = 1.0
# Typical value (PROJECT §5): CSU-W1 systems bring tens of mW to the sample; single mRNAs need ~40 W/cm^2
# (N1b): 50 mW gives the camera field ~37 W/cm^2, as 1 mW does on the teaching microscope.
DISK_EXTRA_LASER_STEPS_MW: tuple[float, ...] = (20.0, 50.0)
SPINNING_DISK_MICROSCOPE = "Spinning disk (CSU-W1 type)"
# The point-scanning confocal (C1a, LSM 990-inspired): the teaching lasers (power at the sample) and its
# scan head's detection windows. Its scan field is the camera field (same pixel grid). Default 5 uW at
# the sample, typical of confocal work: at the default 1 us dwell and 650 V the brightest fixed cells
# reach ~1/8 of the 8-bit range at the start lens (40x / 0.75) and saturate at 63x / 1.40 (a lesson:
# lower the gain), and the focused spot excites ~1.5 % of the molecules at 63x (linear; the app warns above 10 %,
# didactic_help.SATURATION_NOTE).
LSCM_MICROSCOPE = "Point-scanning confocal (LSM type)"
LSCM_DEFAULT_LASER_POWER_MW: float = 0.005
MICROSCOPES: dict[str, MicroscopeModel] = {
    model.name: model
    for model in (
        MicroscopeModel(TEACHING_MICROSCOPE),
        MicroscopeModel(LED_MICROSCOPE, led_source=COLIBRI_7, filter_cube_names=(SET_90_HE.name,)),
        MicroscopeModel(SPINNING_DISK_MICROSCOPE, disk_unit=CSU_W1, laser_default_mw=DISK_DEFAULT_LASER_POWER_MW,
                        extra_laser_steps_mw=DISK_EXTRA_LASER_STEPS_MW),
        MicroscopeModel(LSCM_MICROSCOPE, filter_cube_names=tuple(SCAN_WINDOW_PATHS[c].name for c in CHANNELS),
                        scan_head=LSM_SCAN_HEAD, laser_default_mw=LSCM_DEFAULT_LASER_POWER_MW),
    )
}
LSCM_MODEL = MICROSCOPES[LSCM_MICROSCOPE]
# Every microscope model a settings object may name (all of them are on the app's menu since C1a part 2).
MICROSCOPE_MODELS: dict[str, MicroscopeModel] = MICROSCOPES


# Time to change the light path between two channels: a motorized cube turret
# is slow, a fast emission filter wheel is ~10x faster; lasers switch in us (AOTF).
CUBE_TURRET_SWITCH_S: float = 0.5
FILTER_WHEEL_SWITCH_S: float = 0.05
# LED microscope: switching LEDs takes microseconds; between frames the camera and software
# need a few ms (assumed 10 ms; Colibri 7 with hardware triggering).
LED_SWITCH_S: float = 0.01
# Multi-channel with a DIC frame: the motorized analyzer moves into the emission path
# for the DIC frame (and out for fluorescence, where it would block ~60 % of the light).
ANALYZER_SWITCH_S: float = 0.5
# The transmitted-light channel of a multi-channel acquisition (lamp, condenser turret, DIC).
TRANSMITTED_CHANNEL: str = "Transmitted"
TRANSMITTED_CHANNEL_COLOR_RGB: tuple[float, float, float] = (0.7, 0.7, 0.7)  # grey in the overlay


def channel_color_rgb(name: str) -> tuple[float, float, float]:
    """False color of a multi-channel frame: a fluorescence channel's, or grey for transmitted light."""
    return TRANSMITTED_CHANNEL_COLOR_RGB if name == TRANSMITTED_CHANNEL else CHANNELS[name].color_rgb

# Time for the motorized focus drive to move one Z-stack step and settle before
# the next exposure (stepper focus drive; a piezo stage would take ~10 ms).
# The light is off meanwhile, so it costs time but no light dose.
Z_STEP_SETTLE_S: float = 0.05

# Transmission of a filter inside its pass band (hard-coated interference filters).
FILTER_PASSBAND_TRANSMISSION: float = 0.93
# Emission path without the emission filter band (dichroic, tube lens, glass).
OPTICS_TRANSMISSION: float = 0.8

PLANCK_CONSTANT_J_S: float = 6.626e-34
SPEED_OF_LIGHT_M_S: float = 2.998e8
AVOGADRO_PER_MOL: float = 6.022e23

# Simulation grid size in XY (see CLAUDE.md: keep at 512 x 512 for speed).
IMAGE_SIZE_PX: int = 512


# --- Control ranges for the interactive UI ---------------------------------

# Focal-plane range simulated in full detail for thin specimens (from 3 um below the
# coverslip surface to 8 um above it, 1.5 um above the tallest cells). Further out, the image is the
# edge image with extra geometric defocus blur (focus.blur_far_defocus).
FOCUS_RANGE_UM: tuple[float, float] = (-3.0, 8.0)
# Specimens taller than this (tissue, gel blocks) are simulated in detail through their
# whole depth: focal planes from FOCUS_RANGE_UM[0] to this margin above their top.
THICK_SPECIMEN_UM: float = 20.0
FOCUS_MARGIN_ABOVE_UM: float = 3.5

# Light lost in thick samples (depth.py, B22c). Scattering length of the emitted light at 520 nm:
# the depth over which the light that still forms a sharp image falls to 1/e. ASSUMPTIONS (decided
# with the user, 2026-12-18, PROJECT.md K2): no direct measurement at 520 nm exists for these specimens,
# so the values are order-of-magnitude choices: clear agarose ~mm; transparent embryos and worms
# ~100-200 um; leaves tens of um, because the air spaces between mesophyll cells dominate (filling
# them with perfluorodecalin roughly doubles the confocal imaging depth, Littlejohn et al. 2010,
# New Phytol. 186:1018). This is an effective length for image loss, not the scattering mean free
# path: tissue scatters mostly forward (g ~ 0.8-0.9), so one scattering event blurs little. For
# C. elegans an angle-resolved fit gives a mean free path of ~12 um with g ~ 0.83 (PMC13253194).
SCATTERING_LENGTH_520NM_UM: dict[str, float] = {
    "agarose gel": 1500.0,
    "C. elegans": 200.0,
    "zebrafish embryo": 150.0,
    "Arabidopsis cotyledon": 50.0,
}
# Scattering length ~ wavelength^b: red light reaches deeper (tissue b ~ 0.5-1.5; assumption, PROJECT.md K2).
SCATTERING_WAVELENGTH_EXPONENT: float = 1.0
# Scattered light still reaches the camera, as a glow spread over about its depth
# (Gaussian sigma = GLOW_SPREAD x depth; assumption, PROJECT.md K2).
GLOW_SPREAD: float = 1.0

# Focus drive: like on a real stand, the coarse and fine knobs turn the same
# drive, so the fine knob works over the whole travel. Focus position 0 = the
# coverslip surface in focus (up to the objective's parfocal error);
# positive = objective closer to the sample.
FOCUS_TRAVEL_UM: tuple[float, float] = (-1000.0, 1000.0)
# Focus position at the start and after a new specimen is placed: just inside the sample, above the
# coverslip. A specimen change goes back here (U16 step 2): a thick sample viewed first at the depth
# the last one was left at needed its deep optics at once (zebrafish 20 vs 12 s in the browser).
START_FOCUS_UM: float = 1.5
# Knob sensitivity: (um per pixel dragged, um per mouse-wheel notch or arrow key).
COARSE_FOCUS_SENSITIVITY_UM: tuple[float, float] = (2.0, 20.0)
FINE_FOCUS_SENSITIVITY_UM: tuple[float, float] = (0.05, 0.25)

# The stage can move the field center up to this far from the slide center (X and Y).
STAGE_LIMIT_UM: float = 200.0
# Larger specimens get a longer stage travel (a real stage moves many mm): a 1 mm worm.
WORM_STAGE_LIMIT_UM: float = 450.0
# A 3 mm zebrafish embryo (48 hpf): head and tail tip are ~1.4-1.7 mm from the slide center.
ZEBRAFISH_STAGE_LIMIT_UM: float = 1650.0

# Widefield laser illumination: a round Gaussian beam centered on the optical
# axis, 1/e^2 radius = this x the camera field width. Overfilling the camera
# like this is typical: the image corners get ~60 % of the center irradiance,
# and light spills onto the sample around the field. The beam is imaged into
# the sample through the objective, so its size scales with 1/M like the field.
BEAM_RADIUS_PER_FIELD_WIDTH: float = 1.4

# Laser power when the app starts: low enough to focus a live sample at 100x for
# ~30 s before the first phototoxic signs (488 nm), bright enough to see cells.
DEFAULT_LASER_POWER_MW: float = 0.02

# --- Phototoxicity (phototoxicity.py) ---------------------------------------
# Light damages living cells mostly through endogenous absorbers (flavins,
# porphyrins) that make reactive oxygen species; blue and violet light are far
# more harmful per joule than red. Weights: damage per J/cm^2 relative to
# 488 nm, from U2OS survival after equal doses (Waeldchen et al. 2015, Sci Rep
# 5:15348): 405 nm kills at ~1.2 kJ/cm^2, 488 nm at ~48 kJ/cm^2 (x40), 561 nm
# needs ~30x and 640 nm ~100x the 488 nm dose for similar harm.
# 385 nm (UV-A, for the LED source) is assumed ~2x as harmful as 405 nm (no equal-dose data;
# UV-A damage rises steeply toward shorter wavelengths). Between these points the weight is
# interpolated log-linearly (phototoxicity.phototoxic_weight), beyond them it stays constant.
PHOTOTOXIC_WEIGHT_PER_LINE: dict[float, float] = {
    385.0: 80.0, 405.0: 40.0, 488.0: 1.0, 561.0: 1.0 / 30.0, 640.0: 1.0 / 100.0,
}
HOECHST_SENSITIZATION_BELOW_NM: float = 430.0  # Hoechst absorbs violet and UV light, not blue
# DNA-bound Hoechst 33342 absorbs 405 nm light and makes it more damaging
# (photosensitization): x1.5 for 405 nm when the cells are Hoechst-stained.
HOECHST_405_SENSITIZATION: float = 1.5
# Doses (J/cm^2, 488 nm equivalent) at which visible stress begins. Early
# signs appear far below lethal doses (PhotoFiTT: effects at ~60 J/cm^2, 475 nm).
MITO_FRAGMENTATION_DOSE_J_PER_CM2: float = 60.0  # tubular mitochondria break into fragments
BLEBBING_DOSE_J_PER_CM2: float = 600.0  # plasma membrane blebs
# Damage is not instant: once a threshold dose is reached, the change develops
# over about a minute, also after the light is switched off.
PHOTOTOXIC_ONSET_S: float = 60.0

# Roughly logarithmic steps: light levels span several orders of magnitude.
LASER_POWER_STEPS_MW: tuple[float, ...] = (
    0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0,
)
EXPOSURE_STEPS_MS: tuple[float, ...] = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
BINNING_OPTIONS: tuple[int, ...] = (1, 2)

# Z-stacks: step choices, and how many frames (planes x channels) one stack may
# have. Measured in the browser (WebAssembly) build on a 2022 laptop (i5-12500H):
# about 25 ms per frame (303 frames in 7 s). Assuming a school laptop is 3x
# slower, the warning means about 15 s of waiting and the limit about 45 s.
# The limit also protects browser memory: 0.5 MB per frame, and the Results tab
# keeps at most RESULTS_KEPT acquisitions within RESULTS_MEMORY_MB.
Z_STEP_OPTIONS_UM: tuple[float, ...] = (0.1, 0.2, 0.25, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)
ZSTACK_FRAME_WARNING: int = 200
ZSTACK_FRAME_LIMIT: int = 600  # larger stacks are not recorded
ZSTACK_OVERSAMPLING_FACTOR: float = 3.0  # warn when the step is this many times finer than Nyquist
# Time-lapses (T1): interval choices in s (0: as fast as possible, one frame after the other) and frame
# counts. Frames x channels share the Z-stack limit above (time and memory are the same per frame).
TIMELAPSE_INTERVAL_STEPS_S: tuple[float, ...] = (0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0)
TIMELAPSE_FRAME_STEPS: tuple[int, ...] = (5, 10, 20, 30, 50, 100, 200, 300, 600)
# Line time skew of point scans (C1c, scan.scanned_while_moving): the stage path is kept as the stage
# positions of the live frames within one frame time (at most SCAN_PATH_FRAMES), with clean pictures
# (1 MB each) for at most SCAN_PATH_PICTURES of them, for each of the last SCAN_PATH_VIEWS views (one per
# channel of a multi-channel scan): at most 32 MB.
SCAN_PATH_FRAMES = 64
SCAN_PATH_PICTURES = 8
SCAN_PATH_VIEWS = 4
# Approximate tracks of a time-lapse (T1c, tracking.py): spots found in each frame, joined to the nearest
# spot of the next frame within TRACK_MAX_JUMP_UM (cytoplasmic mRNAs move ~0.45 um in 0.5 s, ~1.4 um in 5 s,
# so tracks break at long intervals), no gap closing; shorter tracks are dropped as noise.
TRACK_MAX_JUMP_UM = 1.0
TRACK_MIN_FRAMES = 3
TRACK_THRESHOLD_SIGMA = 5.0  # a spot: filtered signal above 5 x the frame's noise level
TRACK_SPOT_SIGMA_PX = 1.0  # smoothing of a frame, about a diffraction-limited spot
TRACK_BACKGROUND_SIGMA_PX = 6.0  # the diffuse background subtracted (difference of Gaussians)
TRACK_NOISE_BLOCK_PX = 32  # the noise level is estimated per block: a bright nucleus is noisier
TRACK_BACKGROUND_DIM = 0.4  # the max projection behind the tracks, dimmed so the tracks stand out
TRACK_OVERLAY_OPACITY = 0.5  # tracks over a single frame: half transparent, so the spots stay visible
# Acquisitions (frames and Z-stacks) kept in the Results tab, newest first. A frame holds
# 0.5 MB per channel, so the count matters for frames and the memory limit for stacks.
RESULTS_KEPT: int = 20
# ... and only as many of the newest as fit in this memory (always the newest): five stacks of
# 600 frames would hold ~1.6 GB, on top of the optics, and crash the browser tab.
RESULTS_MEMORY_MB: float = 300.0

# Browser memory (B15). The browser runs 32-bit Python (Pyodide): its memory can grow to 4 GiB and
# never shrinks. Measured in headless Edge (2026-12-14, fresh page per view): 406 MB after start-up;
# peaks 1.22 GB (fixed cells 63x, 3 colors), 1.29 GB (zebrafish 10x, 3 colors), 1.27 GB (leaf 10x,
# 3 colors), 1.62 GB (worm, former AxioObserver 63x, one color, engines still being built). The predicted peak
# of a view (microscope.predicted_browser_peak_mb) is start-up + the view's engines + everything else
# that may still be held (other cached views up to the cache budget, recorded stacks) + the temporary
# memory of building engines; it bounds all measured peaks. The memory note shows only
# when it passes BROWSER_MEMORY_WARNING_MB: ~1.3 GB below the limit, more than the largest jump one
# step was measured to add (~0.9 GB), so a student who sees it can still back off before a crash.
# In the browser the real heap (microscope.browser_heap_mb) replaces the prediction (Phase 1 step 2):
# the prediction was ~1 GB too high on a fresh page, yet blind to a long session's kept peaks and to
# the ~2x zip size of a stack download. The heap never shrinks, so the note asks for a reload.
BROWSER_MEMORY_LIMIT_MB: float = 4294.9  # 4 GiB, Pyodide's maximum heap (emscripten_get_heap_max)
BROWSER_STARTUP_MB: float = 410.0
BROWSER_BUILD_MARGIN_MB: float = 550.0
BROWSER_MEMORY_WARNING_MB: float = 3000.0
