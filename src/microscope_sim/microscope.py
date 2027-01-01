"""The virtual microscope: one entry point that turns acquisition settings into a camera frame.

Pipeline per frame (each step documented in its own module):
    specimen (specimens.py), split by dye
    -> widefield image of each dye at the focus, with its own emission PSF (imaging.py)
    -> photons per molecule of each dye for the chosen cube and lasers (spectra.py,
       photon_budget.py); bleed-through is just a nonzero value for the "wrong" dye
    -> sum of the dye images, weighted by their photons -> noisy 16-bit frame (camera.py), or on the
       point-scanning confocal a PMT frame (point_detector.py; its timing: scan.py)

Slow work (specimen rasterization, OTFs) happens once per specimen, dye and
objective and is cached (imager_cache.ImagerCache). Dyes that contribute nothing
visible to the current view are skipped. Everything after the cached focus
images is recomputed on every slider move and takes ~20-40 ms.
"""

import math
import sys
import time
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
from scipy import ndimage

from .aberrations import (
    best_focus_scale, effective_numerical_aperture, immersion_status, is_matched, medium_at_lens,
    mismatch_pupil_phase, rms_aberration_waves, usable_numerical_aperture,
)
from .depth import blend, rms_waves_per_travel_wave, step_travel_waves
from .sampling import cubic_weights
from .camera import acquire_frame
from .point_detector import (
    DEFAULT_BIT_DEPTH, DEFAULT_GAIN_V, DEFAULT_OFFSET_PERCENT, acquire_counting_frame, acquire_point_frame,
    counting_camera, equivalent_camera,
)
from .scan import DEFAULT_PIXEL_DWELL_US, frame_time_ms, line_times_s, scan_duty, scanned_while_moving
from .focus import (
    blur_far_defocus, focal_plane_um, geometric_blur_sigma_um, lens_gap_um, limit_focus_position,
    split_defocus_um,
)
from collections import OrderedDict, deque

from .imager_cache import ImagerCache, slab_plan
from .imaging import (
    ImagingSetup, WidefieldImager, gaussian_otfs, otf_defocus_um, otf_table_defocus_um, otf_window, preview_setup,
)
from .slab_imaging import (
    DEPTH_DETAIL_BUDGET_MB, DEPTH_DETAIL_MIN_PER_DYE_MB, DEPTH_DETAIL_TOTAL_MB, OUT_OF_BAND_CONTRAST, TIMED_IMAGES,
    SlabImager, SlabOptics, focus_weights, haze_max_offset, quick_plan, specimen_thickness_um,
)
from .stack_sums import ONE_PASS_SUMS_PER_IMAGE, StackSums
from .confocal import (
    AIRY_UNIT_FACTOR, ConfocalOptics, pinhole_au_from_um, pinhole_signal_fraction, saturated_signal_fraction,
    saturation_step,
)
from .didactic_help import DEPTH_DETAIL_NOTE
from .optics import depth_of_field_um, lateral_nyquist_pixel_nm, lateral_resolution_nm, pixel_size_at_sample_nm
from .photon_budget import (
    excitation_rate_per_s, excitation_rate_through_cube_per_s, focused_peak_irradiance_mw_per_um2, fov_area_um2,
    irradiance_mw_per_um2, irradiance_w_per_cm2,
    led_excitation_rate_per_s, led_irradiance_w_per_cm2, line_powers_mw, per_line, photons_from_excitation_rate,
)
from .presets import (
    CAMERA_PIXEL_SIZE_UM, CONDENSER_DEFAULT_NA, DIC_DEFAULT_BIAS_NM, DIC_POSITION, DIC_SHEAR_ANGLE_DEG, DIC_SHEAR_FRACTION, EGFP, FLUOROPHORES, LAMP_DEFAULT_PERCENT, LIGHT_PATHS, FOCUS_RANGE_UM, IMAGE_SIZE_PX,
    THICK_SPECIMEN_UM, FOCUS_MARGIN_ABOVE_UM, START_FOCUS_UM, LASER_LINES_NM, DEFAULT_LED_INTENSITY_PERCENT, LedSource,
    MICROSCOPE_MODELS, DEFAULT_CAMERA_GAIN_MODE,
    TEACHING_MICROSCOPE, MicroscopeModel, PLANCK_CONSTANT_J_S, SPEED_OF_LIGHT_M_S,
    IMMERSION_MEDIA, MOUNTANT, OBJECTIVES, PHASE_RINGS, SCMOS_CAMERA, STAGE_LIMIT_UM, TRANSMITTED_WAVELENGTH_NM, WORM_STAGE_LIMIT_UM,
    WATER, ZEBRAFISH_STAGE_LIMIT_UM, Camera, Fluorophore, ImmersionMedium,
    BROWSER_BUILD_MARGIN_MB, BROWSER_MEMORY_WARNING_MB, BROWSER_STARTUP_MB, RESULTS_MEMORY_MB,
    SCAN_PATH_FRAMES, SCAN_PATH_PICTURES, SCAN_PATH_VIEWS,
)
from .brightfield import (
    PADDING_PX, CellLayers, background_photons_per_pixel, layer_step_um, relative_image, split_matter,
)
from .weak_object import ABERRATION_SAMPLES, DicPrism, TransmittedOptics
from .blobs import prepare_texture
from .bleaching import BEAM_REACH, BleachMap, bleach_quantum_yield
from .illumination import FlatField, ScanField, beam_radius_um, field_mean, irradiance_profile
from .phototoxicity import (
    DAMAGE_STEPS, STRESS_REFRESH_S, THRESHOLDS_J_PER_CM2, PhototoxicityTracker, phototoxic_weight, stress_changes,
)
from .spectra import (
    OWN_CHANNEL_FRACTION, detected_wavelength_nm, imaging_wavelength_nm, is_own_channel, led_band_through_cube,
    led_excitation_factor_nm,
    led_transmitted_fraction, relative_excitation, usable_laser_lines_nm,
)
from .specimens import Specimen, bead_block, bead_slide, microsphere_slide, peak_column_density_per_um2
from .cells import cell_culture, live_cell_culture
from .mrna import MRNA_LABEL, MrnaSimulation, mrna_cell_culture, walk_step_s
from .cytoskeleton import cytoskeleton_culture
from .worm import c_elegans
from .zebrafish import zebrafish_embryo
from .arabidopsis import arabidopsis_cotyledon

WORM = "C. elegans, live adult (muscle GFP, nuclear mCherry)"
ZEBRAFISH = "Zebrafish embryo, 48 hpf (vessel GFP, muscle mCherry)"
ARABIDOPSIS = "Arabidopsis cotyledon, live (membrane GFP, nuclear mCherry)"
CYTOSKELETON = "Fixed cells, cytoskeleton (DAPI, actin, tubulin)"
MRNA_CELLS = "Live cells, single mRNAs (MS2 reporter, MCP-GFP)"

SPECIMEN_FACTORIES = {
    "Fixed cells (DAPI, EGFP, mCherry)": lambda: cell_culture(seed=1),
    "Live cells (Hoechst, EGFP, mito-mCherry)": lambda: live_cell_culture(seed=1),
    MRNA_CELLS: lambda: mrna_cell_culture(seed=1),
    CYTOSKELETON: lambda: cytoskeleton_culture(seed=1),
    "Multi-color beads (sub-resolution)": lambda: bead_slide(
        250, field_um=340.0, seed=1, labels=("DAPI", "EGFP", "mCherry"),
    ),
    "Thick bead block, 100 µm gel (DAPI, EGFP, mCherry)": lambda: bead_block(seed=1, thickness_um=100.0, field_um=840.0),
    "Microspheres 3 µm (in water)": lambda: microsphere_slide(seed=1, medium=WATER),
    "Microspheres 3 µm (in mountant)": lambda: microsphere_slide(seed=1, medium=MOUNTANT),
    WORM: lambda: c_elegans(seed=1),
    ZEBRAFISH: lambda: zebrafish_embryo(seed=1),
    ARABIDOPSIS: lambda: arabidopsis_cotyledon(seed=1),
}
# Stage travel (+/- um from the slide center) for specimens larger than the usual field.
STAGE_LIMITS_UM = {WORM: WORM_STAGE_LIMIT_UM, ZEBRAFISH: ZEBRAFISH_STAGE_LIMIT_UM}


# Multi-channel cards switched on when a specimen is chosen (PROJECT.md G1): the channels its labels need.
# Most specimens use DAPI, GFP and mCherry (in the worm, fish and leaf the DAPI channel shows their
# autofluorescence, part of the lesson); the cytoskeleton's microtubules carry Alexa 647 (Cy5 cube).
DEFAULT_CHANNELS: tuple[str, ...] = ("DAPI", "GFP", "mCherry")
SPECIMEN_CHANNELS: dict[str, tuple[str, ...]] = {CYTOSKELETON: ("DAPI", "GFP", "Cy5"), MRNA_CELLS: ("GFP",)}


def disk_pinhole_au(model: MicroscopeModel, objective_name: str, cube_names) -> dict[float, float]:
    """A spinning disk's pinhole in Airy units at the centre of each emission band of these cubes (the
    Light tab's readout per lens and color; the PSF uses each dye's own detected wavelength,
    VirtualMicroscope.pinhole_au). Empty on a widefield microscope."""
    if model.disk_unit is None:
        return {}
    objective = OBJECTIVES[objective_name]
    centers_nm = sorted({center for name in cube_names for center, _ in LIGHT_PATHS[name].emission_bands_nm})
    return {nm: pinhole_au_from_um(model.disk_unit.disk.pinhole_um, objective.magnification, nm,
                                   objective.numerical_aperture) for nm in centers_nm}


def scan_pinhole_um(objective_name: str, window_name: str, pinhole_au: float | None) -> float | None:
    """The point scan's physical pinhole (in the image plane) for a setting in Airy units at a detection
    window's centre wavelength, with the objective's NA, as a microscope's software sets it (None: open)."""
    if pinhole_au is None:
        return None
    objective = OBJECTIVES[objective_name]
    window_nm = LIGHT_PATHS[window_name].emission_bands_nm[0][0]
    return pinhole_au * AIRY_UNIT_FACTOR * window_nm / 1000.0 / objective.numerical_aperture * objective.magnification


@dataclass(frozen=True)
class ScanSampling:
    """The point scan's pixel at the sample against the Nyquist pixel (optics.lateral_nyquist_pixel_nm)."""

    pixel_nm: float
    field_um: float
    nyquist_nm: float
    window_nm: float
    verdict: str  # "under" (pixels too coarse), "good", "over" (finer than half the Nyquist pixel)


def sampling_verdict(pixel_nm: float, nyquist_nm: float) -> str:
    """'under' if the pixel exceeds the Nyquist pixel, 'over' if it is below half of it, else 'good'."""
    return "under" if pixel_nm > nyquist_nm else ("over" if pixel_nm < nyquist_nm / 2.0 else "good")


@dataclass(frozen=True)
class ResolutionFacts:
    """U8: what one dye's image (or the lamp light's) can resolve, and how finely the pixels sample it."""

    wavelength_nm: float  # the imaging wavelength (lamp: TRANSMITTED_WAVELENGTH_NM)
    numerical_aperture: float  # the NA its point spread function uses (ImagingSetup.usable_numerical_aperture)
    resolution_nm: float  # Rayleigh, 0.61 lambda / NA (optics.lateral_resolution_nm)
    in_focus_depth_um: float | None  # optics.depth_of_field_um; None on the confocals (the pinhole sets it)
    pixel_nm: float  # at the sample, binned (point scan: / zoom)
    nyquist_pixel_nm: float  # lambda / (4 NA) (optics.lateral_nyquist_pixel_nm)

    @property
    def verdict(self) -> str:
        """'under', 'good' or 'over' (sampling_verdict)."""
        return sampling_verdict(self.pixel_nm, self.nyquist_pixel_nm)


def scan_sampling(objective_name: str, window_name: str, zoom: float) -> ScanSampling:
    """How finely a zoomed scan samples: pixel = camera pixel / (M zoom), the same 512 pixels across
    field / zoom; Nyquist lambda / (4 NA) at the detection window's centre, with the objective's NA."""
    objective = OBJECTIVES[objective_name]
    window_nm = LIGHT_PATHS[window_name].emission_bands_nm[0][0]
    pixel_nm = pixel_size_at_sample_nm(CAMERA_PIXEL_SIZE_UM / zoom, objective.magnification)
    nyquist_nm = lateral_nyquist_pixel_nm(window_nm, objective.numerical_aperture)
    return ScanSampling(pixel_nm, IMAGE_SIZE_PX * pixel_nm / 1000.0, nyquist_nm, window_nm,
                        sampling_verdict(pixel_nm, nyquist_nm))


def default_channels(specimen_name: str) -> tuple[str, ...]:
    """Channels switched on in multi-channel mode when this specimen is chosen."""
    return SPECIMEN_CHANNELS.get(specimen_name, DEFAULT_CHANNELS)


@dataclass(frozen=True)
class StartLight:
    """A fixed sample's light when it is chosen (P10): widefield laser power, spinning-disk laser power
    and LED intensity, so that its first image is clearly visible."""

    laser_mw: float
    disk_laser_mw: float
    led_percent: float


# P10 (user, 2026-12-29): a fixed sample starts clearly visible, its brightest structures at 40x at
# ~1,000-2,000 e (signal-to-noise 30-45; the old 0.02 mW gave fixed cells ~40 e), at 63x below 0.05 %
# saturated pixels. Beads stay dimmer on the LED and disk microscopes (~50 e at 40x, at their maximum).
# Every other specimen (living ones, the transmitted-light microspheres) keeps each microscope's default (0.02 mW: the phototoxicity calibration, focusing at
# 100x safe for ~30 s), on the LED microscope LIVING_LED_PERCENT. The point scan keeps its tuned default.
FIXED_CELLS = "Fixed cells (DAPI, EGFP, mCherry)"
BEADS = "Multi-color beads (sub-resolution)"
BEAD_BLOCK = "Thick bead block, 100 µm gel (DAPI, EGFP, mCherry)"
def _peak_density_table() -> dict[tuple[str, str], float]:
    """The thick specimens' precomputed peak dye densities (scripts/make_peak_densities.py), {} if missing."""
    try:
        from .peak_densities import DENSITIES
    except ImportError:
        return {}
    return DENSITIES


# Specimens deeper than THICK_SPECIMEN_UM, drawn by the thick-specimen engine (slab_imaging), known without
# creating them (`next_thick_settings`; a test checks the list).
THICK_SPECIMENS = (BEAD_BLOCK, WORM, ZEBRAFISH, ARABIDOPSIS)
FIXED_SAMPLE_LIGHT: dict[str, StartLight] = {
    FIXED_CELLS: StartLight(laser_mw=0.5, disk_laser_mw=50.0, led_percent=100.0),
    CYTOSKELETON: StartLight(laser_mw=0.1, disk_laser_mw=10.0, led_percent=50.0),  # LED 100 %: 0.5 % saturated at 63x
    BEADS: StartLight(laser_mw=2.0, disk_laser_mw=50.0, led_percent=100.0),
    BEAD_BLOCK: StartLight(laser_mw=0.5, disk_laser_mw=50.0, led_percent=100.0),
}
# The LED estimate (presets.LED_IRRADIANCE_ESTIMATE_FACTOR, 4x) at 10 % gives living cells 0.8x the
# light of the former 50 % default.
LIVING_LED_PERCENT: float = 10.0


def default_light(specimen_name: str, model: MicroscopeModel) -> tuple[float, float]:
    """(laser power mW, LED intensity %) a specimen starts with on this microscope (P10)."""
    start = FIXED_SAMPLE_LIGHT.get(specimen_name)
    if start is None or model.scan_head is not None:
        return model.default_laser_power_mw, LIVING_LED_PERCENT if start is None else DEFAULT_LED_INTENSITY_PERCENT
    laser_mw = start.disk_laser_mw if model.disk_unit is not None else start.laser_mw
    return laser_mw, start.led_percent


def browser_heap_mb() -> float | None:
    """The browser tab's memory for Python (Pyodide's WebAssembly heap) in MB; None outside the
    browser. The heap only grows: it holds the most ever needed at once, plus gaps between pieces."""
    if sys.platform != "emscripten":
        return None
    try:
        import pyodide_js  # the browser's Pyodide module; exists only in the browser
        return pyodide_js._module.HEAPU8.buffer.byteLength / 1e6
    except Exception:  # an older or newer Pyodide without this attribute: fall back to the prediction
        return None


def stage_limit_um(specimen_name: str) -> float:
    """How far the stage travels from the center for this specimen (+/- um in X and Y)."""
    return STAGE_LIMITS_UM.get(specimen_name, STAGE_LIMIT_UM)
ILLUMINATIONS = ("Fluorescence", "Transmitted light")

# A dye is drawn when its expected signal in the densest spot of the slide reaches this
# multiple of the read noise per pixel (see `visible_dyes`). Fainter dyes would not show in
# one frame, yet each costs a full set of images (in thick specimens ~2x memory and time).
VISIBLE_MULTIPLE_OF_READ_NOISE = 1.0
DYE_DENSITY_TILE_UM = 2.0  # tiles over which a dye's peak amount per area is taken
# Slow preparations for which the app shows a quick preview while the exact
# optics are computed in the background (see `build_optics`).
PREVIEW_REASONS = ("startup", "objective", "immersion", "color")
PREVIEW_CACHE_SIZE = 8
# Idle prefetch of the next lenses' diffraction integrals (U12) stops at this share of the profile
# budget, so a table being finished (up to ~5 MB) never pushes out one in use.
PREFETCH_PROFILES_FRACTION = 0.8
# Idle build of the next thick specimen's coverslip optics (SlabOptics at depth 0, 30-45 MB per dye at
# 40x): at most this much, and never past the imager cache's budget (user, 2026-12-29).
THICK_PREFETCH_MB = 100.0
# ... and at most this much memory (the previews of the frames on screen are always kept): a
# thick specimen's previews take 20-80 MB each, outside the imager cache's memory budget.
PREVIEW_MEMORY_MB = 100.0
# Photons per molecule of recently used settings (`dye_photons`), and the imager keys and exact dyes
# of recent frames: the dye bookkeeping of one frame asks for them dozens of times (~25 ms per
# 3-channel update without these caches). A Z-stack block checks up to 32 planes x 4 channels every
# slice (zstack.SUMS_BLOCK_PLANES), so the caches hold more than that: at 64 entries a 2-colour block
# (64 frames + the view) evicted what it needed next, and the checks filled whole 0.4 s slices.
PHOTON_CACHE_SIZE = 1024
# Faint bleed-through (peak at most this fraction of the frame's brightest own-channel dye)
# whose own channel is not on screen is imaged with the light preview engine (`light_dyes`):
# a full engine costs ~140 MB at 63x, and a Gaussian blur at half resolution looks the same
# at a few percent of the brightest signal.
LIGHT_ENGINE_MAX_FRACTION = 0.02
# An LED lights the sample if at least this share of its band passes the cube's excitation filter.
LED_MIN_PASSING_FRACTION = 0.01


@dataclass(frozen=True)
class PhototoxicityStatus:
    """Light damage of the living cells in the field of view (for readouts and warnings)."""

    cells_in_view: int
    dose_rate_j_per_cm2_s: float  # 488 nm equivalent, at the most exposed cell in view
    max_dose_j_per_cm2: float  # most exposed cell in view
    seconds_to_damage: float | None  # until the next cell in view reaches the first threshold (None: never)
    fragmenting_cells: int  # first sign developing or done
    blebbing_cells: int
    mitochondria_labelled: bool = True  # False: the first sign happens but is not visible (mRNA cells)


@dataclass(frozen=True)
class ScanSettings:
    """The point-scanning confocal's own settings (C1a; ignored on the other microscopes): pinhole in
    Airy units at the channel's detection window (None: wide open), pixel dwell, line averaging, and
    the detector (a name on presets.ScanHead), its voltage, offset (% of the range) and bit depth.
    C1b (scan.py, point_detector.py): zoom (the scanned square is the camera field / zoom), scanning in
    both directions, and photon counting (gain and offset then do not apply)."""

    pinhole_au: float | None = 1.0
    pixel_dwell_us: float = DEFAULT_PIXEL_DWELL_US
    averaging: int = 1
    detector_name: str = "GaAsP"
    gain_v: float = DEFAULT_GAIN_V
    offset_percent: float = DEFAULT_OFFSET_PERCENT
    bits: int = DEFAULT_BIT_DEPTH
    zoom: float = 1.0
    bidirectional: bool = False
    photon_counting: bool = False

    def __post_init__(self) -> None:
        if self.zoom < 1.0:
            raise ValueError(f"the scan field cannot exceed the camera field: zoom >= 1, got {self.zoom}")

    @property
    def frame_time_ms(self) -> float:
        return frame_time_ms(self.pixel_dwell_us, self.averaging, bidirectional=self.bidirectional)


@dataclass(frozen=True)
class AcquisitionSettings:
    """Everything the student chooses for one camera frame."""

    specimen_name: str
    objective_name: str
    focus_um: float  # focus position = coarse + fine knob (focus.py); 0 = coverslip in focus
    laser_power_mw: float | tuple[float, ...]  # one value for every line that is on, or one per line
    exposure_ms: float
    binning: int = 1
    camera_gain_mode: str = DEFAULT_CAMERA_GAIN_MODE  # a key of presets.CAMERA_GAIN_MODES (G1)
    stage_xy_um: tuple[float, float] = (0.0, 0.0)  # specimen point at the field center
    immersion_name: str | None = None  # medium applied on the coverslip; None = the right one
    filter_cube_name: str = "GFP (488 / 525-50)"  # a key of presets.LIGHT_PATHS
    lasers_on_nm: tuple[float, ...] = (488.0,)
    illumination: str = "Fluorescence"  # one of ILLUMINATIONS
    lamp_percent: float = LAMP_DEFAULT_PERCENT  # transmitted-light lamp
    condenser_na: float = CONDENSER_DEFAULT_NA  # condenser aperture diaphragm (brightfield position)
    condenser: str = "Brightfield"  # condenser turret: a key of presets.CONDENSER_POSITIONS
    dic_bias_nm: float = DIC_DEFAULT_BIAS_NM  # DIC prism bias (retardation between the two beams)
    # LED microscopes (presets.MicroscopeModel.led_source):
    leds_on_nm: tuple[float, ...] = ()  # centers of the LEDs that are on
    led_intensity_percent: float | tuple[float, ...] = DEFAULT_LED_INTENSITY_PERCENT  # one for all, or one per LED
    # Which microscope (a key of presets.MICROSCOPES): every microscope carries the same lenses,
    # so the objective no longer tells (S1).
    microscope_name: str = TEACHING_MICROSCOPE
    scan: ScanSettings = ScanSettings()  # point-scanning confocal only

    def __post_init__(self) -> None:
        """A point scan has no exposure and no binning: its frame time (scan.py: dwell, averaging) is
        the time the frame takes and lights the sample, so `exposure_ms` is set to it, and binning to 1.
        Everything that times frames (channels, Z-stacks, live view, light dose) then works unchanged."""
        if self.model.scan_head is not None:
            object.__setattr__(self, "exposure_ms", self.scan.frame_time_ms)
            object.__setattr__(self, "binning", 1)

    @property
    def model(self) -> MicroscopeModel:
        return MICROSCOPE_MODELS[self.microscope_name]

    @property
    def point_scan(self) -> bool:
        return self.model.scan_head is not None

    @property
    def transmitted(self) -> bool:
        return self.illumination == "Transmitted light"


def snap_stage_um(
    stage_xy_um: tuple[float, float], pixel_size_um: float, limit_um: float = STAGE_LIMIT_UM,
) -> tuple[float, float]:
    """Clamp the stage to its travel range and round to whole camera pixels at the sample.

    Rounding keeps the specimen on the same pixel grid, so revisiting a stage
    position reuses the cached images; a shift below one pixel is invisible.
    """
    def snap(v_um):
        clamped_um = min(max(v_um, -limit_um), limit_um)
        return round(clamped_um / pixel_size_um) * pixel_size_um
    return snap(stage_xy_um[0]), snap(stage_xy_um[1])


class VirtualMicroscope:
    """Holds the caches and the noise generator; `acquire` records one frame."""

    def __init__(
        self,
        camera: Camera | None = None,
        seed: int = 0,
        memory_budget_mb: float = 800.0,
        fluorophores: dict[str, Fluorophore] = FLUOROPHORES,
        peak_density_table: dict[tuple[str, str], float] | None = None,
    ) -> None:
        # Precomputed peak dye densities (peak_densities.py); {} computes them all live (the script, tests).
        self._density_table = peak_density_table if peak_density_table is not None else _peak_density_table()
        # The camera comes from the microscope (`camera_for`); `camera` replaces it (tests).
        # All have 6.5 um pixels: self.camera serves pixel sizes and the digitizer range.
        self._camera_override = camera
        self._record_s: deque[float] = deque(maxlen=TIMED_IMAGES)  # recent frames' recording time (acquire)
        self.camera = camera or SCMOS_CAMERA
        self.fluorophores = fluorophores
        self._rng = np.random.default_rng(seed)  # new noise every frame, reproducible sequence
        self._imagers = ImagerCache(memory_budget_mb)
        self._specimens: dict[str, Specimen] = {}
        self._dye_specimens: dict[tuple[str, str], Specimen] = {}
        self._peak_densities: dict[tuple[str, str], float] = {}
        self._previews: OrderedDict[tuple, WidefieldImager] = OrderedDict()
        self._photons: OrderedDict[AcquisitionSettings, dict[str, float]] = OrderedDict()
        self._excited: OrderedDict[AcquisitionSettings, dict[str, float]] = OrderedDict()  # peak k tau (C1b)
        self._keys: OrderedDict[tuple, tuple] = OrderedDict()  # (settings, dye) -> `_imager_key`
        self._steps: OrderedDict[tuple, frozenset[int]] = OrderedDict()  # (settings, dye) -> `_needed_steps`
        self._exact: OrderedDict[AcquisitionSettings, list[str]] = OrderedDict()  # `exact_dyes` in this view
        self._view_imagers = 1  # imagers the current view needs at once (set_view)
        self._view_frames: list[AcquisitionSettings] = []
        self._next_thick_keys: set[tuple] = set()  # optics keys built for the next thick specimen (kept)
        self._textures_ready: set[str] = set()  # specimens whose stain textures are generated
        self._bleach_maps: dict[tuple[str, str], BleachMap] = {}  # (specimen, dye) -> bleaching so far
        self._illumination: dict[float, np.ndarray] = {}  # sample pixel size -> beam profile
        self._phototoxicity: dict[str, PhototoxicityTracker] = {}  # living specimen -> light dose and stress
        self._scan_clock_s = 0.0  # time passed (let_time_pass), for the stage path of point scans (C1c)
        # point-scan view (settings without the stage) -> its last frames [(time, stage um, clean picture)]
        self._scan_paths: list[tuple[AcquisitionSettings, list]] = []
        # living specimen -> (shown stress levels, sample time they were set, {dye: changes to the image})
        self._stress: dict[str, tuple[np.ndarray, float, dict]] = {}
        self._mrna: dict[str, MrnaSimulation] = {}  # specimen with moving mRNAs -> their story (mrna.py)
        self._cell_layers: dict[tuple, CellLayers] = {}  # (specimen, stage, pixel) -> transmitted-light slabs
        self._focus_ranges: dict[str, tuple[float, float]] = {}  # specimen -> focal planes simulated in detail
        self._depth_steps: dict[tuple, np.ndarray] = {}  # (lens, media, wavelength, top) -> depth steps (depth.py)

    def specimen(self, name: str) -> Specimen:
        """The specimen with this name (generated once, then reused)."""
        if name not in self._specimens:
            self._specimens[name] = SPECIMEN_FACTORIES[name]()
        return self._specimens[name]

    @staticmethod
    def stage_limit_um(name: str) -> float:
        """Stage travel (+/- um in X and Y) for this specimen."""
        return stage_limit_um(name)

    def has_transmitted_light_model(self, name: str) -> bool:
        """True if the specimen's matter is modelled for transmitted light (brightfield, phase
        contrast, DIC; `Specimen.transparent`). Thick tissues and the gel block are fluorescence only:
        without a model, transmitted light would show an empty lamp field."""
        return self.specimen(name).transparent is not None

    def focus_range_um(self, name: str) -> tuple[float, float]:
        """Focal planes simulated in detail: FOCUS_RANGE_UM (cell layers, slides), or for a
        specimen taller than THICK_SPECIMEN_UM, from the same depth below the coverslip
        to FOCUS_MARGIN_ABOVE_UM above its top. Beyond, focus.blur_far_defocus applies."""
        if name not in self._focus_ranges:
            specimen = self.specimen(name)
            top_um = specimen.z_range_um[1] if specimen.labels else 0.0  # unstained: transmitted light only
            low_um, high_um = FOCUS_RANGE_UM
            thick = top_um > THICK_SPECIMEN_UM
            self._focus_ranges[name] = (low_um, top_um + FOCUS_MARGIN_ABOVE_UM) if thick else FOCUS_RANGE_UM
        return self._focus_ranges[name]

    def dye_specimen(self, name: str, label: str) -> Specimen:
        """The part of the specimen stained with one dye (cached: it is part of cache keys)."""
        if (name, label) not in self._dye_specimens:
            self._dye_specimens[(name, label)] = self.specimen(name).only(label)
        return self._dye_specimens[(name, label)]

    def lens_medium(self, settings: AcquisitionSettings) -> ImmersionMedium | None:
        """Medium actually under the lens if it differs from the design medium, else None."""
        if settings.immersion_name is None:
            return None
        objective = OBJECTIVES[settings.objective_name]
        medium = medium_at_lens(objective, IMMERSION_MEDIA[settings.immersion_name])
        return None if is_matched(objective, medium) else medium

    def immersion_status(self, settings: AcquisitionSettings) -> str:
        """'ok', 'missing', 'wrong_liquid' or 'liquid_on_dry_lens' (aberrations.immersion_status)."""
        if settings.immersion_name is None:
            return "ok"
        return immersion_status(OBJECTIVES[settings.objective_name], IMMERSION_MEDIA[settings.immersion_name])

    def effective_numerical_aperture(self, settings: AcquisitionSettings) -> float:
        objective = OBJECTIVES[settings.objective_name]
        return effective_numerical_aperture(objective, self.lens_medium(settings) or objective.immersion)

    def rms_aberration_waves(self, settings: AcquisitionSettings) -> float:
        """Wavefront error at the imaging wavelength of the brightest dye in view."""
        objective = OBJECTIVES[settings.objective_name]
        medium = self.lens_medium(settings) or objective.immersion
        photons = self.dye_photons(settings)
        brightest = max(photons, key=photons.get) if any(photons.values()) else EGFP.name
        return rms_aberration_waves(objective, medium, self.imaging_wavelength_nm(settings, brightest))

    def depth_aberration_waves(self, settings: AcquisitionSettings) -> float:
        """rms spherical aberration of focusing this deep into the sample (B22, depth.py), at the imaging
        wavelength of the brightest dye in view: it grows with the objective travel t past the coverslip."""
        objective = OBJECTIVES[settings.objective_name]
        medium = self.lens_medium(settings) or objective.immersion
        n_sample = self.specimen(settings.specimen_name).medium.refractive_index
        photons = self.dye_photons(settings)
        brightest = max(photons, key=photons.get) if any(photons.values()) else EGFP.name
        travel_um = max(self.focal_plane_um(settings), 0.0) / self.axial_scale(settings)
        travel_waves = travel_um / (self.imaging_wavelength_nm(settings, brightest) / 1000.0)
        return rms_waves_per_travel_wave(objective, medium, n_sample) * travel_waves

    def usable_numerical_aperture(self, settings: AcquisitionSettings) -> float:
        """NA of the fluorescence PSF in this sample: min(NA, n_lens, 0.98 n_sample) (aberrations.py)."""
        objective = OBJECTIVES[settings.objective_name]
        n_sample = self.specimen(settings.specimen_name).medium.refractive_index
        return usable_numerical_aperture(objective, self.lens_medium(settings) or objective.immersion, n_sample)

    def dye_photons(self, settings: AcquisitionSettings) -> dict[str, float]:
        """Photons per molecule of each dye in the specimen reaching the camera (spectra.py).

        They depend only on the (unchangeable) settings, not on bleaching or stress (applied to the
        image later), so the last PHOTON_CACHE_SIZE results are kept. Returns a copy."""
        if settings not in self._photons:
            self._photons[settings] = self._compute_dye_photons(settings)
            while len(self._photons) > PHOTON_CACHE_SIZE:
                self._photons.popitem(last=False)
        self._photons.move_to_end(settings)
        return dict(self._photons[settings])

    def _compute_dye_photons(self, settings: AcquisitionSettings) -> dict[str, float]:
        """Photons per molecule reaching the camera (or the confocal's detector, summed over the scans of
        a frame: `exposure_ms` is its frame time); a confocal's unit or scan head passes its emission
        transmission (the pinholes' share of the light is in the PSF, confocal.py, spinning_disk.py). On the
        point scan the dye's saturation beyond its optics' step (`_saturation_correction`) scales them too."""
        objective, cube = OBJECTIVES[settings.objective_name], LIGHT_PATHS[settings.filter_cube_name]
        specimen = self.specimen(settings.specimen_name)
        unit = settings.model.disk_unit or settings.model.scan_head
        unit_transmission = 1.0 if unit is None else unit.emission_transmission
        return {
            label: unit_transmission * self._saturation_correction(settings, label) * photons_from_excitation_rate(
                k_per_s, self.fluorophores[label], objective, cube, settings.exposure_ms, self.lens_medium(settings),
                specimen.medium,
            )
            for label, k_per_s in self.excitation_rates_per_s(settings).items()
        }

    def excitation_rates_per_s(self, settings: AcquisitionSettings) -> dict[str, float]:
        """Absorbed photons per second for one molecule of each dye, mean over the camera field:
        laser lines (photon_budget.excitation_rate_through_cube_per_s) or LED bands (`_led_rates`)."""
        objective, cube = OBJECTIVES[settings.objective_name], LIGHT_PATHS[settings.filter_cube_name]
        labels = self.specimen(settings.specimen_name).labels
        if self._led_source(settings) is not None:
            return {label: self._led_rate_per_s(settings, label) for label in labels}
        return {
            label: excitation_rate_through_cube_per_s(
                self.fluorophores[label], objective, cube, settings.lasers_on_nm, self._laser_powers_mw(settings),
                self.sensor_pixel_um(settings), IMAGE_SIZE_PX,
            )
            for label in labels
        }

    def _laser_powers_mw(self, settings: AcquisitionSettings) -> tuple[float, ...]:
        """Power of each laser line that is on (`lasers_on_nm` order), as if spread over the camera field:
        the laser power itself in widefield; a spinning disk's unit passes its excitation throughput and
        spreads it over its whole lit field, of which the camera field gets A_camera / A_lit; a point scan
        lights the field only while recording pixels (scan.scan_duty: blanked during the flyback), so its
        mean over the frame time is power x duty (the scanned field is the camera field)."""
        powers_mw = line_powers_mw(settings.lasers_on_nm, settings.laser_power_mw)
        disk = settings.model.disk_unit
        share = 1.0
        if settings.point_scan:
            share = scan_duty(settings.scan.pixel_dwell_us, bidirectional=settings.scan.bidirectional)
        if disk is not None:
            camera_area_mm2 = (IMAGE_SIZE_PX * self.camera.pixel_size_um / 1000.0) ** 2
            share = disk.excitation_throughput * camera_area_mm2 / disk.lit_area_mm2
        return tuple(share * powers_mw[nm] for nm in settings.lasers_on_nm)

    # --- Confocals: spinning disk (C2a: presets.CsuDisk, spinning_disk.py), point scan (C1a) ----------

    def confocal_excitation_nm(self, settings: AcquisitionSettings, label: str) -> float:
        """The laser line whose focused spot forms a dye's confocal PSF: of the lines that are on and pass
        the cube, the one exciting it most (photons ~ P lambda epsilon); with none, its best line on the
        microscope (no light reaches it then, but its optics stay defined). With several lines exciting
        one dye (simultaneous channels), their slightly different spot sizes are not mixed."""
        dye = self.fluorophores[label]
        usable = usable_laser_lines_nm(LIGHT_PATHS[settings.filter_cube_name], settings.lasers_on_nm)
        if not usable:
            return max(LASER_LINES_NM, key=lambda nm: relative_excitation(dye, nm))
        powers_mw = line_powers_mw(settings.lasers_on_nm, settings.laser_power_mw)
        return max(usable, key=lambda nm: powers_mw[nm] * nm * relative_excitation(dye, nm))

    def pinhole_um(self, settings: AcquisitionSettings) -> float | None:
        """The physical pinhole diameter (in the image plane, M x its size at the sample): the disk's
        fixed pinholes; on the point scan the student's Airy units at the channel's detection window
        (its centre wavelength, the objective's NA), as a microscope's software sets it. None: wide
        open (point scan) or no pinhole (widefield)."""
        model = settings.model
        if model.disk_unit is not None:
            return model.disk_unit.disk.pinhole_um
        if not settings.point_scan:
            return None
        return scan_pinhole_um(settings.objective_name, settings.filter_cube_name, settings.scan.pinhole_au)

    def pinhole_au(self, settings: AcquisitionSettings, label: str,
                   numerical_aperture: float | None = None) -> float | None:
        """The pinhole in Airy units for this lens and dye: d / M / (1.22 lambda_det / NA) (None: open). With
        the objective's NA by default (the figure a microscope's software shows); the PSF uses the NA it can
        use in the sample (`_confocal_optics`), so that the pinhole keeps its physical size."""
        pinhole_um = self.pinhole_um(settings)
        if pinhole_um is None:
            return None
        objective = OBJECTIVES[settings.objective_name]
        na = objective.numerical_aperture if numerical_aperture is None else numerical_aperture
        return pinhole_au_from_um(pinhole_um, objective.magnification, self.imaging_wavelength_nm(settings, label), na)

    def peak_excited_fraction(self, settings: AcquisitionSettings) -> dict[str, float]:
        """Point scan: k_exc x lifetime of each dye at the centre of the focused spot, from every line that
        is on and passes the beam splitter (DESIGN §3.9 check 5; empty on the other microscopes): s, the
        dye saturation's measure (confocal.py, C1b; from ~0.1 on the signal grows sub-linearly). Uses the
        NA the lens reaches in the sample. Cached per settings (it is asked for every imager key)."""
        if settings not in self._excited:
            self._excited[settings] = self._compute_peak_excited(settings)
            while len(self._excited) > PHOTON_CACHE_SIZE:
                self._excited.popitem(last=False)
        self._excited.move_to_end(settings)
        return dict(self._excited[settings])

    def saturation_fraction(self, settings: AcquisitionSettings, label: str) -> float:
        """eta(s): the dye's in-focus signal relative to linear excitation (confocal.saturated_signal_fraction;
        1 off the point scan). It also slows bleaching: a dye bleaches per excitation."""
        return saturated_signal_fraction(self.peak_excited_fraction(settings).get(label, 0.0))

    def _saturation_correction(self, settings: AcquisitionSettings, label: str) -> float:
        """What the dye's optics, built at the saturation step s_q, leave to the photons: the in-focus signal
        through its pinhole at s over that at s_q (confocal.pinhole_signal_fraction), so the brightness follows
        the laser power smoothly across the steps."""
        s = self.peak_excited_fraction(settings).get(label, 0.0)
        if s <= 0.0:
            return 1.0
        optics = self._imager_key(settings, label)[0]
        c = optics.confocal
        return (pinhole_signal_fraction(s, c.pinhole_au, optics.emission_wavelength_nm, c.excitation_wavelength_nm)
                / pinhole_signal_fraction(c.saturation, c.pinhole_au, optics.emission_wavelength_nm,
                                          c.excitation_wavelength_nm))

    def _compute_peak_excited(self, settings: AcquisitionSettings) -> dict[str, float]:
        if not settings.point_scan or settings.transmitted:
            return {}
        na = self.usable_numerical_aperture(settings)
        powers_mw = line_powers_mw(settings.lasers_on_nm, settings.laser_power_mw)
        lines_nm = usable_laser_lines_nm(LIGHT_PATHS[settings.filter_cube_name], settings.lasers_on_nm)
        fractions = {}
        for label in self.specimen(settings.specimen_name).labels:
            dye = self.fluorophores[label]
            k_per_s = sum(excitation_rate_per_s(focused_peak_irradiance_mw_per_um2(powers_mw[nm], nm, na), dye, nm,
                                                relative_excitation(dye, nm)) for nm in lines_nm)
            fractions[label] = k_per_s * dye.lifetime_ns * 1e-9
        return fractions

    def _confocal_optics(self, settings: AcquisitionSettings, label: str, setup: ImagingSetup) -> ConfocalOptics | None:
        """The confocal optics of a dye on a spinning disk or the point scan (None: widefield)."""
        model = settings.model
        if model.modality == "widefield" or settings.transmitted:
            return None
        pitch_ratio = None if model.disk_unit is None else model.disk_unit.disk.pitch_ratio
        saturation = saturation_step(self.peak_excited_fraction(settings).get(label, 0.0))
        return ConfocalOptics(self.confocal_excitation_nm(settings, label),
                              self.pinhole_au(settings, label, setup.usable_numerical_aperture), pitch_ratio,
                              saturation)

    # --- LED light (PROJECT.md H2: presets.LedSource, spectra.py point 4) -------

    def _led_source(self, settings: AcquisitionSettings) -> LedSource | None:
        """The LED light source of the chosen microscope (None: lasers)."""
        return settings.model.led_source

    def _led_field(self, settings: AcquisitionSettings) -> FlatField:
        """The even LED field: a disc of field number / M, vignetted toward the camera corners."""
        source = self._led_source(settings)
        width_um = self._field(settings)[2]
        magnification = OBJECTIVES[settings.objective_name].magnification
        return FlatField(width_um, source.field_number_mm * 1000.0 / (2.0 * magnification), source.corner_falloff)

    def _flat_field(self, settings: AcquisitionSettings) -> FlatField | ScanField | None:
        """The even field of an LED source (field diaphragm), a spinning disk (its whole lit field, a
        disc of the same area, even: CsuDisk) or the point scan (the scanned square, the camera field);
        None: the Gaussian beam of the widefield lasers."""
        if self._led_source(settings) is not None:
            return self._led_field(settings)
        if settings.point_scan:
            return ScanField(self._field(settings)[2])
        disk = settings.model.disk_unit
        if disk is None:
            return None
        magnification = OBJECTIVES[settings.objective_name].magnification
        return FlatField(self._field(settings)[2], disk.field_number_mm * 1000.0 / (2.0 * magnification), 0.0)

    def led_field_mean_w_per_cm2(self, settings: AcquisitionSettings) -> dict[float, float]:
        """Irradiance of each LED that is on (whole band, before the cube), mean over the camera field.
        LEDs the cube blocks (< LED_MIN_PASSING_FRACTION passes) are left out, as `excitation_reaches_sample` says."""
        source, peak_per_mean = self._led_source(settings), self._led_field(settings).peak_per_mean
        na = self.effective_numerical_aperture(settings)
        passing = self._led_lines_through_cube_nm(settings, settings.leds_on_nm, LED_MIN_PASSING_FRACTION)
        return {nm: led_irradiance_w_per_cm2(source.led(nm), percent, na) / peak_per_mean
                for nm, percent in per_line(settings.leds_on_nm, settings.led_intensity_percent).items()
                if nm in passing}

    def _led_rate_per_s(self, settings: AcquisitionSettings, label: str) -> float:
        source, cube = self._led_source(settings), LIGHT_PATHS[settings.filter_cube_name]
        return sum(led_excitation_rate_per_s(self.fluorophores[label], source.led(nm), cube, w_per_cm2)
                   for nm, w_per_cm2 in self.led_field_mean_w_per_cm2(settings).items())

    def _led_lines_through_cube_nm(self, settings: AcquisitionSettings, lines_nm, min_fraction: float):
        """LEDs among `lines_nm` of which at least `min_fraction` passes the cube's excitation filter."""
        source, cube = self._led_source(settings), LIGHT_PATHS[settings.filter_cube_name]
        return tuple(nm for nm in lines_nm if led_transmitted_fraction(source.led(nm), cube) >= min_fraction)

    def excitation_reaches_sample(self, settings: AcquisitionSettings) -> bool:
        """False in fluorescence if no laser line is on, or none that is on passes the cube's
        excitation filter: no dye is excited and the camera records only its read noise."""
        if settings.transmitted:
            return True
        if self._led_source(settings) is not None:  # an LED counts if >= 1 % of its band passes
            return bool(self._led_lines_through_cube_nm(settings, settings.leds_on_nm, LED_MIN_PASSING_FRACTION))
        return bool(usable_laser_lines_nm(LIGHT_PATHS[settings.filter_cube_name], settings.lasers_on_nm))

    def matching_laser_lines_nm(self, settings: AcquisitionSettings) -> tuple[float, ...]:
        """The microscope's laser lines (or LEDs, most of whose band passes) that pass this cube's excitation filter."""
        source = self._led_source(settings)
        if source is not None:
            return self._led_lines_through_cube_nm(settings, source.lines_nm, 0.5)
        return usable_laser_lines_nm(LIGHT_PATHS[settings.filter_cube_name], LASER_LINES_NM)

    def visible_dyes(self, settings: AcquisitionSettings) -> list[str]:
        """Dyes contributing a visible signal to this view (the others are not computed; none in brightfield).

        A dye counts if its expected peak signal per (binned) pixel reaches
        the read noise (VISIBLE_MULTIPLE_OF_READ_NOISE), however faint next to the
        brightest dye: bleed-through of an abundant dye must show (`peak_signal_e`).
        """
        if settings.transmitted:
            return []
        threshold_e = VISIBLE_MULTIPLE_OF_READ_NOISE * self.camera_for(settings).read_noise_e * settings.binning  # binned: noise x b
        photons = self.dye_photons(settings)
        return [label for label, n in photons.items() if self.peak_signal_e(settings, label, n) >= threshold_e]

    def peak_signal_e(self, settings: AcquisitionSettings, label: str, photons_per_molecule: float) -> float:
        """Expected electrons per (binned) pixel from one dye in the densest spot of the slide:
        photons per molecule x peak molecules per um^2 x pixel area at the sample x QE (at its color)."""
        pixel_um = pixel_size_at_sample_nm(self.sensor_pixel_um(settings), OBJECTIVES[settings.objective_name].magnification)
        area_um2 = (pixel_um / 1000.0 * settings.binning) ** 2
        density = self.dye_peak_density_per_um2(settings.specimen_name, label)
        camera = self.camera_for(settings)
        return photons_per_molecule * density * area_um2 * camera.quantum_efficiency * self.qe_weight(settings, label)

    def camera_for(self, settings: AcquisitionSettings) -> Camera:
        """The camera of the chosen microscope (PROJECT.md H4) in the chosen gain mode (G1); on the point scan
        its detector chain described as a camera (point_detector.equivalent_camera: scale, saturation, QE curve)."""
        if self._camera_override is not None:
            return self._camera_override
        if settings.point_scan:
            scan = settings.scan
            detector = settings.model.scan_head.detector(scan.detector_name)
            chain = (counting_camera(detector, scan.bits, scan.pixel_dwell_us, scan.averaging) if scan.photon_counting
                     else equivalent_camera(detector, scan.gain_v, scan.offset_percent, scan.bits, scan.averaging))
            return replace(chain, pixel_size_um=self.sensor_pixel_um(settings))
        return settings.model.camera.in_mode(settings.camera_gain_mode)

    def sensor_pixel_um(self, settings: AcquisitionSettings) -> float:
        """Pixel size in the image plane (at the sample x magnification): the camera's; on the point scan the
        camera's / zoom (scan.py: the scanned square shrinks, the pixel count stays)."""
        zoom = settings.scan.zoom if settings.point_scan else 1.0
        return self.camera.pixel_size_um / zoom

    def qe_weight(self, settings: AcquisitionSettings, label: str) -> float:
        """QE at the dye's mean detected wavelength / the camera's peak QE (1 without a QE curve):
        weights its photons, so that camera.mean_electrons (x peak QE) gives the right electrons."""
        camera = self.camera_for(settings)
        if not camera.qe_curve:
            return 1.0
        wavelength_nm = detected_wavelength_nm(self.fluorophores[label], LIGHT_PATHS[settings.filter_cube_name])
        return camera.qe_at(wavelength_nm) / camera.quantum_efficiency

    def dye_peak_density_per_um2(self, name: str, label: str) -> float:
        """Peak molecules per um^2 of one dye, seen from above (specimens.peak_column_density_per_um2;
        computed once per specimen and dye; the thick specimens' are precomputed, 0.1-0.4 s per dye)."""
        if (name, label) not in self._peak_densities and (name, label) in self._density_table:
            self._peak_densities[(name, label)] = self._density_table[(name, label)]  # precomputed (thick)
        if (name, label) not in self._peak_densities:
            low_um, high_um = self.focus_range_um(name)
            self._peak_densities[(name, label)] = peak_column_density_per_um2(
                self.dye_specimen(name, label), self._viewable_half_extent_um(name), (low_um - 2.0, high_um + 2.0),
                DYE_DENSITY_TILE_UM,
            )
        return self._peak_densities[(name, label)]

    def imaging_wavelength_nm(self, settings: AcquisitionSettings, label: str) -> float:
        """Wavelength a dye is imaged at through this light path: the mean wavelength of its light
        reaching the camera; bleed-through borrows the dye's own channel (spectra.imaging_wavelength_nm)."""
        if self._led_source(settings) is not None:  # one cube for all channels: one detected wavelength
            return detected_wavelength_nm(self.fluorophores[label], LIGHT_PATHS[settings.filter_cube_name])
        return imaging_wavelength_nm(self.fluorophores[label], LIGHT_PATHS[settings.filter_cube_name])

    def resolution_facts(self, settings: AcquisitionSettings) -> dict[str, ResolutionFacts]:
        """U8, per visible dye (transmitted light: 'Lamp light'): Rayleigh resolution at its imaging
        wavelength and the NA its PSF uses, the widefield in-focus depth (with the lens medium's index),
        and the binned pixel at the sample against the Nyquist pixel."""
        objective = OBJECTIVES[settings.objective_name]
        lens_index = (self.lens_medium(settings) or objective.immersion).refractive_index
        pixel_um = self.sensor_pixel_um(settings) * settings.binning
        confocal = settings.point_scan or settings.model.disk_unit is not None
        waves = ({"Lamp light": TRANSMITTED_WAVELENGTH_NM} if settings.transmitted else
                 {label: self.imaging_wavelength_nm(settings, label) for label in self.visible_dyes(settings)})
        facts = {}
        for label, wavelength_nm in waves.items():
            na = ImagingSetup(objective, wavelength_nm, lens_medium=self.lens_medium(settings),
                              sample_index=self.specimen(settings.specimen_name).medium.refractive_index,
                              ).usable_numerical_aperture
            depth_um = None if confocal else depth_of_field_um(wavelength_nm, na, lens_index, objective.magnification,
                                                              pixel_um)
            facts[label] = ResolutionFacts(wavelength_nm, na, lateral_resolution_nm(wavelength_nm, na), depth_um,
                                           pixel_size_at_sample_nm(pixel_um, objective.magnification),
                                           lateral_nyquist_pixel_nm(wavelength_nm, na))
        return facts

    def own_channel(self, settings: AcquisitionSettings, label: str) -> bool:
        """True if this light path shows the dye in one of its own channels, not as bleed-through.
        Lasers: spectra.is_own_channel. LEDs (one cube): the LEDs that are on excite the dye at least
        OWN_CHANNEL_FRACTION as well as its best single LED (each at full intensity)."""
        cube = LIGHT_PATHS[settings.filter_cube_name]
        source = self._led_source(settings)
        if source is None:
            return is_own_channel(self.fluorophores[label], cube)
        def strength(led):
            return led.irradiance_w_per_cm2 * led_excitation_factor_nm(self.fluorophores[label], led, cube)
        best = max(strength(led) for led in source.leds)
        on = sum(strength(source.led(nm)) for nm in settings.leds_on_nm)
        return best > 0.0 and on >= OWN_CHANNEL_FRACTION * best

    def light_dyes(self, settings: AcquisitionSettings) -> list[str]:
        """Visible dyes imaged with the light preview engine (half resolution, Gaussian PSF):
        bleed-through at most LIGHT_ENGINE_MAX_FRACTION of the frame's brightest own-channel
        dye, whose own channel is not part of the view (`set_view`; there its full engine is
        shared at no cost). Without an own-channel dye in the frame, every dye is exact."""
        visible, photons = self.visible_dyes(settings), self.dye_photons(settings)
        own = [label for label in visible if self.own_channel(settings, label)]
        if not own:
            return []
        brightest_e = max(self.peak_signal_e(settings, label, photons[label]) for label in own)
        shared = self._own_channel_engines_in_view()
        return [label for label in visible if label not in own
                and self.peak_signal_e(settings, label, photons[label]) <= LIGHT_ENGINE_MAX_FRACTION * brightest_e
                and (self._imager_key(settings, label)[0], settings.specimen_name, label) not in shared]

    def exact_dyes(self, settings: AcquisitionSettings) -> list[str]:
        """Visible dyes imaged with the full (exact) engine: all but `light_dyes`. Kept per frame until the
        view changes (`set_view`): the choice depends only on the settings and on the view."""
        if settings not in self._exact:
            light = self.light_dyes(settings)
            self._exact[settings] = [label for label in self.visible_dyes(settings) if label not in light]
            while len(self._exact) > PHOTON_CACHE_SIZE:
                self._exact.popitem(last=False)
        self._exact.move_to_end(settings)
        return list(self._exact[settings])

    def _own_channel_engines_in_view(self) -> set[tuple]:
        """(setup, specimen, dye) of every dye imaged in its own channel by a frame of the view."""
        return {(self._imager_key(s, label)[0], s.specimen_name, label) for s in self._view_frames
                for label in self.visible_dyes(s) if self.own_channel(s, label)}

    def _builder(self, settings: AcquisitionSettings, label: str):
        return self._imagers.builder(*self._optics_key(settings, label), group=self._optics_group(settings))

    # --- Depth steps (depth.py): optics of deeper focus positions, attached to the imager -------------

    def _depth(self, settings: AcquisitionSettings, label: str) -> tuple[np.ndarray, float]:
        """(depth steps in travel waves, focal-plane um per travel wave) of one dye (cached). Just one
        step (no depth effect) when the medium under the lens matches the sample."""
        setup = self._imager_key(settings, label)[0]
        scale, top_um = self.axial_scale(settings), self.focus_range_um(settings.specimen_name)[1]
        key = (setup, scale, top_um)
        if key not in self._depth_steps:
            um_per_wave = scale * setup.emission_wavelength_nm / 1000.0
            lens_medium = setup.lens_medium or setup.objective.immersion
            steps = step_travel_waves(setup.objective, lens_medium, setup.sample_refractive_index, top_um / um_per_wave)
            self._depth_steps[key] = (steps, um_per_wave)
        return self._depth_steps[key]

    def _step_key(self, settings: AcquisitionSettings, label: str, step: int) -> tuple:
        """Optics key (setup at depth step `step` >= 1, dye specimen, focal planes it serves): from the
        step before it to the step after it."""
        setup, specimen, (low_um, high_um) = self._optics_key(settings, label)
        steps, um_per_wave = self._depth(settings, label)
        low_um = max(low_um, float(steps[step - 1]) * um_per_wave)
        if step < steps.size - 1:
            high_um = min(high_um, float(steps[step + 1]) * um_per_wave)
        return replace(setup, depth_travel_waves=float(steps[step])), specimen, (low_um, high_um)

    def _step_defocus_um(self, settings: AcquisitionSettings, label: str, key: tuple) -> np.ndarray:
        """Defocus values a thin specimen's depth-step OTFs cover: every plane-to-focus offset of the focal
        planes the step serves (a thick specimen's steps find their own window, `_step_builder`)."""
        return otf_defocus_um(*key)

    def _step_builder(self, settings: AcquisitionSettings, label: str, step: int):
        """The optics builder of one dye's depth step. The dyes of a thin specimen share one diffraction
        integral; a thick specimen's step optics (depth_slab.SlabStepOptics: its own near window that
        follows the aberrated focus, DESIGN §2.2 B22d) are computed per dye, as at depth 0."""
        key = self._step_key(settings, label, step)
        optics_key = self._optics_key(settings, label)
        plan = slab_plan(*optics_key)
        if plan is not None:
            return self._imagers.slab_step_builder(key, plan, haze_max_offset(*optics_key))
        return self._imagers.step_builder(key, self._step_defocus_um(settings, label, key),
                                          self._step_group(settings, step))

    def _step_group(self, settings: AcquisitionSettings, step: int) -> tuple:
        """(key, defocus) of every dye of a thin specimen at this depth step: they share one integral."""
        return tuple((other_key, self._step_defocus_um(settings, other, other_key))
                     for other in self.specimen(settings.specimen_name).labels
                     if step < self._depth(settings, other)[0].size
                     for other_key in [self._step_key(settings, other, step)])

    def _needed_steps(self, settings: AcquisitionSettings, label: str) -> set[int]:
        """Depth steps >= 1 blended into one dye's image at the current focus (its lattice neighbours, as
        `image_at` interpolates: cubic, a thick specimen's as slab_imaging.focus_weights). Kept for recent
        frames: it depends only on the settings."""
        if (settings, label) not in self._steps:
            self._steps[settings, label] = frozenset(self._compute_needed_steps(settings, label))
            while len(self._steps) > PHOTON_CACHE_SIZE:
                self._steps.popitem(last=False)
        self._steps.move_to_end((settings, label))
        return set(self._steps[settings, label])

    def _compute_needed_steps(self, settings: AcquisitionSettings, label: str) -> set[int]:
        """The steps `_needed_steps` returns, computed."""
        steps, um_per_wave = self._depth(settings, label)
        if steps.size == 1:
            return set()
        dz_um = self._imager_key(settings, label)[0].z_step_um
        thick = slab_plan(*self._optics_key(settings, label)) is not None
        weights_at = focus_weights(self.dye_specimen(settings.specimen_name, label)) if thick else cubic_weights
        first, weights = weights_at(self._focus_edge_um(settings)[0] / dz_um)
        return {step for k in range(first, first + len(weights))
                for step, _ in blend(steps, max(k * dz_um, 0.0) / um_per_wave) if step > 0}

    def _step_ready(self, settings: AcquisitionSettings, label: str, step: int) -> bool:
        """True if this depth step's optics are ready for the current focus (a thick specimen: all of them)."""
        key = self._step_key(settings, label, step)
        optics = self._imagers.optics(key)
        if optics is None:
            return False
        if slab_plan(*self._optics_key(settings, label)) is not None:
            return bool(optics[1].all())
        return self._imagers.has_otfs_at(*key, self._focus_edge_um(settings)[0])

    def _build_steps(self, settings: AcquisitionSettings, label: str, deadline_s: float) -> bool:
        """Build the needed depth steps' optics until `deadline_s` (nearest the focus first); True when ready."""
        edge_um = self._focus_edge_um(settings)[0]
        thick = slab_plan(*self._optics_key(settings, label)) is not None
        for step in sorted(self._needed_steps(settings, label)):
            while not self._step_ready(settings, label, step):
                remaining_ms = (deadline_s - time.perf_counter()) * 1000.0
                if remaining_ms <= 0:
                    return False
                window = None if thick else otf_window(*self._step_key(settings, label, step), edge_um)
                self._step_builder(settings, label, step).advance(remaining_ms, wanted=window, only_wanted=not thick)
        return True

    def _attach_steps(self, imager: WidefieldImager | SlabImager, settings: AcquisitionSettings, label: str) -> None:
        """Give the imager the optics of the depth steps its current focus needs (as far as built)."""
        steps, um_per_wave = self._depth(settings, label)
        if steps.size == 1:
            return
        imager.set_depth(steps, um_per_wave)
        imager.step_provider = partial(self._provide_step, settings, label)
        needed = self._needed_steps(settings, label)
        imager.keep_steps(needed)
        for step in needed:
            key = self._step_key(settings, label, step)
            optics = self._imagers.optics(key)
            if optics is None:
                continue
            if isinstance(imager, SlabImager):
                if optics[1].all() and not imager.has_step(step):
                    imager.attach_step(step, optics[0])
            else:
                imager.attach_step(step, optics[0], optics[1], key[2])

    def _imager_key(self, settings: AcquisitionSettings, label: str) -> tuple:
        """(setup, stage position) identifying the imager for one dye, imaged at its imaging wavelength in
        the specimen's medium. Its own optics are depth step 0; deeper steps are attached (`_attach_steps`).
        Kept for recent frames: it depends only on the settings."""
        if (settings, label) not in self._keys:
            self._keys[settings, label] = self._compute_imager_key(settings, label)
            while len(self._keys) > PHOTON_CACHE_SIZE:
                self._keys.popitem(last=False)
        self._keys.move_to_end((settings, label))
        return self._keys[settings, label]

    def _compute_imager_key(self, settings: AcquisitionSettings, label: str) -> tuple:
        """The key `_imager_key` returns, computed."""
        setup = ImagingSetup(
            OBJECTIVES[settings.objective_name],
            self.imaging_wavelength_nm(settings, label),
            camera_pixel_size_um=self.sensor_pixel_um(settings),
            lens_medium=self.lens_medium(settings),
            sample_index=self.specimen(settings.specimen_name).medium.refractive_index,
        )
        setup = replace(setup, confocal=self._confocal_optics(settings, label, setup))
        return setup, snap_stage_um(settings.stage_xy_um, setup.pixel_size_nm / 1000.0,
                                    stage_limit_um(settings.specimen_name))

    def _optics_key(self, settings: AcquisitionSettings, label: str) -> tuple:
        """(setup, dye specimen, focus range): what the OTFs of one dye depend on."""
        name = settings.specimen_name
        return self._imager_key(settings, label)[0], self.dye_specimen(name, label), self.focus_range_um(name)

    def _optics_group(self, settings: AcquisitionSettings) -> tuple[tuple, ...]:
        """Optics keys of every dye in the specimen: they share one diffraction
        integral (psf.ScaledProfiles), computed once for all colors."""
        return tuple(self._optics_key(settings, label) for label in self.specimen(settings.specimen_name).labels)

    def imager(self, settings: AcquisitionSettings, label: str, keep_recent: int = 1) -> WidefieldImager:
        """Cached image-formation engine for one dye, objective and stage position.

        All imagers of the current view stay cached together (one per visible
        dye and channel, see `set_view`), so they never push each other out of
        the memory budget; so do the `keep_recent` most recently used ones.
        The optics of the depth steps its focus needs are attached (`_attach_steps`).
        """
        setup, stage_um = self._imager_key(settings, label)
        specimen = self.dye_specimen(settings.specimen_name, label)
        keep = max(1, keep_recent, self._view_imagers, len(self.exact_dyes(settings)))
        imager = self._imagers.get(setup, specimen, self.focus_range_um(settings.specimen_name), stage_um,
                                   keep_recent=keep, group=self._optics_group(settings))
        imager.set_changes(self.stress_cloud(settings.specimen_name, label))
        if isinstance(imager, SlabImager):  # deep windows (depth_slab): the dyes on screen share the budget
            share_mb = DEPTH_DETAIL_TOTAL_MB / max(1, self._view_imagers, len(self.exact_dyes(settings)))
            imager.set_detail_limit(min(DEPTH_DETAIL_BUDGET_MB, max(share_mb, DEPTH_DETAIL_MIN_PER_DYE_MB)))
        self._attach_steps(imager, settings, label)
        return imager

    def depth_detail_lost(self, frames: list[AcquisitionSettings]) -> float:
        """Largest fine-detail contrast that the thick-specimen engines of these frames gave to the haze
        to fit the memory budget (depth_slab notes; 0: none)."""
        lost = 0.0
        for settings in frames:
            for label in self.exact_dyes(settings):
                setup, stage_um = self._imager_key(settings, label)
                imager = self._imagers.cached(setup, self.dye_specimen(settings.specimen_name, label),
                                              self.focus_range_um(settings.specimen_name), stage_um)
                if isinstance(imager, SlabImager):
                    lost = max(lost, imager.depth_detail_lost)
        return lost

    def depth_detail_note(self, frames: list[AcquisitionSettings]) -> str | None:
        """The note explaining a deep focus whose far planes keep only their blur (None if nothing visible
        was given up: at most OUT_OF_BAND_CONTRAST, the slab engine's own hand-over criterion)."""
        lost = self.depth_detail_lost(frames)
        return DEPTH_DETAIL_NOTE.format(contrast_percent=100.0 * lost) if lost > OUT_OF_BAND_CONTRAST else None

    def view_memory_mb(self, frames: list[AcquisitionSettings]) -> float:
        """Memory held by the engines of these frames (e.g. all channels on screen; one engine
        per visible dye, plus its depth steps), shared optics counted once."""
        keys, light, steps = [], {}, {}
        for settings in frames:
            focus_range_um = self.focus_range_um(settings.specimen_name)
            for label in self.exact_dyes(settings):
                setup, stage_um = self._imager_key(settings, label)
                key = (setup, self.dye_specimen(settings.specimen_name, label), focus_range_um, stage_um)
                if key not in keys:
                    keys.append(key)
                for step in self._needed_steps(settings, label):
                    optics = self._imagers.optics(self._step_key(settings, label, step))
                    if optics is not None:
                        steps[id(optics[0])] = optics[0].nbytes / 1e6
            for label in self.light_dyes(settings):
                imager = self._preview_imager(settings, label)
                light[id(imager)] = imager
        return (self._imagers.memory_mb_of(keys) + ImagerCache.light_memory_mb(list(light.values()))
                + sum(steps.values()))

    def predicted_browser_peak_mb(self, frames: list[AcquisitionSettings]) -> float:
        """Upper estimate of the browser's memory with these frames on screen: start-up, their
        engines, what may still be held besides (other cached views up to the cache budget,
        recorded stacks) and the temporary memory of building engines (presets, B15)."""
        return (BROWSER_STARTUP_MB + self.view_memory_mb(frames) + self._imagers.memory_budget_mb
                + RESULTS_MEMORY_MB + BROWSER_BUILD_MARGIN_MB)

    def memory_heavy(self, frames: list[AcquisitionSettings], heap_mb: float | None = None) -> bool:
        """True if the browser is close to its memory limit (4 GiB), with enough reserve left to
        download results before the tab crashes. In the browser `heap_mb` is its real memory
        (browser_heap_mb); elsewhere the predicted peak of this view stands in for it."""
        if heap_mb is None:
            heap_mb = self.predicted_browser_peak_mb(frames)
        return heap_mb > BROWSER_MEMORY_WARNING_MB

    def pending_preparation(self, settings: AcquisitionSettings) -> str | None:
        """Which slow preparation the next frame needs, so the UI can explain the wait.

        'startup' (very first image), 'specimen' (new sample generated),
        'objective' (optics of this objective computed: first use only),
        'immersion' (optics recomputed for a different medium under the lens),
        'color' (optics computed for another dye's emission wavelength),
        'stage' (specimen re-rendered at a new stage position), 'depth' (optics
        of a new depth step, or a thick specimen's planes near a new focus drawn
        in detail), or None (fast).
        """
        if settings.transmitted:
            return None if settings.specimen_name in self._specimens else "specimen"
        if len(self._imagers) == 0:
            return "startup"
        if settings.specimen_name not in self._specimens:
            return "specimen"
        edge_um = self._focus_edge_um(settings)[0]
        focus_range_um = self.focus_range_um(settings.specimen_name)
        for label in self.exact_dyes(settings):
            setup, stage_um = self._imager_key(settings, label)
            specimen = self.dye_specimen(settings.specimen_name, label)
            if not self._imagers.has_otfs_at(setup, specimen, focus_range_um, edge_um):
                others = [s for s in self._imagers.setups() if s.objective == setup.objective]
                if any(s.lens_medium == setup.lens_medium for s in others):
                    return "color"
                return "immersion" if others else "objective"
            if not all(self._step_ready(settings, label, step) for step in self._needed_steps(settings, label)):
                return "depth"
            if not self._imagers.has(setup, specimen, focus_range_um, stage_um):
                return "stage"
            imager = self.imager(settings, label)
            if isinstance(imager, SlabImager) and not imager.ready_at(edge_um):
                return "depth"
        return None

    def needs_preview(self, settings: AcquisitionSettings) -> bool:
        """True if the exact frame needs slow work that the app should do in the background
        (build_optics) while a quick preview is shown: the optics, or for a thick specimen
        also a new stage position or depth (a second or more of drawing). Thin specimens
        draw a new stage position at once."""
        if not self.optics_ready(settings):
            return True
        thick = self.focus_range_um(settings.specimen_name) != FOCUS_RANGE_UM
        return thick and not settings.transmitted and self.pending_preparation(settings) in ("stage", "depth")

    def set_view(self, frames: list[AcquisitionSettings]) -> None:
        """Declare all frames shown together (e.g. the channels of a multi-channel
        image), so none of their imagers or unfinished optics is dropped to make
        room for another."""
        self._view_frames = list(frames)
        self._exact.clear()  # light_dyes shares the engines of own-channel dyes in view
        self._view_imagers = len({
            (self._imager_key(s, label), s.specimen_name, label) for s in frames for label in self.exact_dyes(s)
        })

    def optics_ready(self, settings: AcquisitionSettings) -> bool:
        """True if the exact optics (OTFs) every visible dye needs at the current focus are computed,
        those of its depth steps included."""
        edge_um = self._focus_edge_um(settings)[0]
        return all(self._dye_optics_ready(settings, label, edge_um) for label in self.exact_dyes(settings))

    def _dye_optics_ready(self, settings: AcquisitionSettings, label: str, edge_um: float) -> bool:
        return (self._imagers.has_otfs_at(*self._optics_key(settings, label), edge_um)
                and all(self._step_ready(settings, label, step) for step in self._needed_steps(settings, label)))

    def engines_ready(self, settings: AcquisitionSettings) -> bool:
        """True if the optics (depth steps included) and the engine of every exact dye are built: only the
        image at this focus may still be missing (`build_optics` with `images` False)."""
        if not self.optics_ready(settings):
            return False
        for label in self.exact_dyes(settings):
            setup, stage_um = self._imager_key(settings, label)
            specimen = self.dye_specimen(settings.specimen_name, label)
            if not self._imagers.has(setup, specimen, self.focus_range_um(settings.specimen_name), stage_um):
                return False
        return True

    def stack_sums(self, planes: list[AcquisitionSettings]) -> list[StackSums]:
        """One-pass sums (stack_sums.StackSums) of the thick-specimen images these frames still need: one
        channel's frames at the focus positions of a Z-stack, engines built (`engines_ready`). One job per
        dye drawn by a SlabImager, without moving mRNAs or stress signs (those keep the frame-by-frame path)."""
        jobs = []
        first = planes[0]
        for label in self.exact_dyes(first):
            imager = self.imager(first, label)
            if (not isinstance(imager, SlabImager) or self.specimen(first.specimen_name).mrna is not None
                    or self.stress_cloud(first.specimen_name, label) is not None):
                continue
            focus_um = sorted({e for p in planes for e in [self._focus_edge_um(p)[0]] if not imager.ready_at(e)})
            if focus_um:
                steps = set().union(*(self._needed_steps(p, label) for p in planes))
                jobs.append(StackSums(imager, focus_um, {step: self._stack_window(imager, first, label, step)
                                                         for step in steps}))
        return jobs

    def stack_compute_s(self, frames: list[AcquisitionSettings], planes_um) -> float | None:
        """Rough time to compute a stack of these frames' thick-specimen images (focus-knob positions
        `planes_um`) in this runtime: per exact dye drawn by a SlabImager, its estimate from its recent work
        in the live view (SlabImager.stack_seconds), plus recording each frame (the median time of recent
        live frames without new focus images). Optics of depths not visited yet are not counted. None if
        no such image was timed (e.g. a thin specimen: its stacks are quick)."""
        seconds = {}  # engine id -> its estimate (a dye seen in two channels: one engine)
        for settings in frames:
            edges_um = [self._focus_edge_um(replace(settings, focus_um=float(z)))[0] for z in planes_um]
            for label in self.exact_dyes(settings):
                setup, stage_um = self._imager_key(settings, label)
                imager = self._imagers.cached(setup, self.dye_specimen(settings.specimen_name, label),
                                              self.focus_range_um(settings.specimen_name), stage_um)
                estimate = imager.stack_seconds(edges_um, ONE_PASS_SUMS_PER_IMAGE) \
                    if isinstance(imager, SlabImager) else None
                if estimate is not None:
                    seconds[id(imager)] = estimate
        if not seconds:
            return None
        record_s = float(np.median(self._record_s)) if self._record_s else 0.0
        return sum(seconds.values()) + len(planes_um) * len(frames) * record_s

    def _stack_window(self, imager: SlabImager, settings: AcquisitionSettings, label: str, step: int):
        """A depth step's window as the imager draws it (depth_slab.StepWindow): its attached one, else the
        built optics trimmed to its detail limit (computed now if they are missing)."""
        optics = self._imagers.optics(self._step_key(settings, label, step))
        optics = optics[0] if optics is not None and optics[1].all() else self._provide_step(settings, label, step)[0]
        attached = imager._steps.get(step)
        return attached if attached is not None and attached.optics is optics else optics.trim(imager.detail_limit_mb)

    def _has_stack_image(self, settings: AcquisitionSettings, label: str, edge_um: float) -> bool:
        """True if a Z-stack summed this dye's image at this focus in one pass (`stack_sums`): the frame
        needs neither the optics nor any sums of its own."""
        setup, stage_um = self._imager_key(settings, label)
        imager = self._imagers.cached(setup, self.dye_specimen(settings.specimen_name, label),
                                      self.focus_range_um(settings.specimen_name), stage_um)
        return isinstance(imager, SlabImager) and imager.has_stack_image(edge_um)

    def frame_ready(self, settings: AcquisitionSettings) -> bool:
        """True if an exact frame needs no slow work: optics, specimen and focus image are done (or the
        image was summed by a Z-stack)."""
        edge_um = self._focus_edge_um(settings)[0]
        labels = [label for label in self.exact_dyes(settings) if not self._has_stack_image(settings, label, edge_um)]
        if not all(self._dye_optics_ready(settings, label, edge_um) for label in labels):
            return False
        for label in labels:
            setup, stage_um = self._imager_key(settings, label)
            specimen = self.dye_specimen(settings.specimen_name, label)
            if not self._imagers.has(setup, specimen, self.focus_range_um(settings.specimen_name), stage_um):
                return False
            if not self.imager(settings, label).ready_at(edge_um):
                return False
        return True

    def build_optics(self, frames: list[AcquisitionSettings], time_budget_ms: float = 300.0,
                     images: bool = True) -> bool:
        """Prepare exact images of these frames for up to `time_budget_ms`, in short steps.

        Call repeatedly (e.g. while a preview is shown). Frames are finished one
        after another, so each can be shown as soon as it is ready
        (`frame_ready`). Per dye: (1) the OTFs needed at the current focus
        (the diffraction integral is shared by all dyes of one objective), those
        of its depth steps included, (2) the specimen at this stage position,
        (3) the image at the current focus (not with `images` False: a Z-stack sums a thick specimen's
        images in one pass, `stack_sums`). The remaining OTFs are finished later,
        by `prefetch`. Returns True when every frame is ready. Unfinished
        computations for settings outside the current view are dropped to free
        memory. The imagers of all these frames are kept, even over the memory
        budget: dropping one to make room for the next would rebuild it on the
        next call, forever.
        """
        deadline_s = time.perf_counter() + time_budget_ms / 1000.0
        worked = False  # any step done in this call
        jobs = [(settings, label) for settings in frames for label in self.exact_dyes(settings)]
        keep = len(jobs)  # every imager of these frames (each job is used once per call, see below)
        self._imagers.keep_builders(self._wanted_optics(frames + self._view_frames) | self._next_thick_keys)
        for settings, label in jobs:
            setup, stage_um = self._imager_key(settings, label)
            specimen = self.dye_specimen(settings.specimen_name, label)
            focus_range_um = self.focus_range_um(settings.specimen_name)
            edge_um = self._focus_edge_um(settings)[0]
            while not self._imagers.has_otfs_at(setup, specimen, focus_range_um, edge_um):  # 1. optics
                remaining_ms = (deadline_s - time.perf_counter()) * 1000.0
                if remaining_ms <= 0:
                    return False
                window = otf_window(setup, specimen, focus_range_um, edge_um)
                self._builder(settings, label).advance(remaining_ms, wanted=window, only_wanted=True)
                worked = True
            if not all(self._step_ready(settings, label, step) for step in self._needed_steps(settings, label)):
                worked = True  # 1b. optics of the depth steps around this focus
                if not self._build_steps(settings, label, deadline_s):
                    return False
            if not self._imagers.has(setup, specimen, focus_range_um, stage_um):  # 2. specimen
                thick = focus_range_um[1] - focus_range_um[0] > THICK_SPECIMEN_UM
                if thick and worked:
                    return False  # drawing all depths for the haze takes ~1 s: start it in a fresh slice
                self.imager(settings, label, keep)
                worked = True
                if time.perf_counter() >= deadline_s:
                    return False
            imager = self.imager(settings, label, keep)
            while images and not imager.ready_at(edge_um):  # 3. images at the current focus
                imager.prefetch(edge_um, max_planes=1)
                worked = True
                if time.perf_counter() >= deadline_s:
                    return False
        return True

    def _preview_imager(self, settings: AcquisitionSettings, label: str) -> WidefieldImager | SlabImager:
        """Cheap imager for previews: half resolution, Gaussian PSF model (imaging.gaussian_otfs, sampled at the pixel centers);
        for a thick specimen a slab imager with quick optics (slab_imaging.SlabOptics)."""
        key = self._preview_key(settings, label)
        setup, specimen, stage_um = key
        focus_range_um = self.focus_range_um(settings.specimen_name)
        if key not in self._previews:
            donor = next((im for k, im in self._previews.items() if k[:2] == key[:2]), None)
            plan = donor.plan if isinstance(donor, SlabImager) else quick_plan(setup, specimen_thickness_um(specimen))
            if plan is not None:
                optics = donor.otfs if donor else SlabOptics(
                    setup, plan, haze_max_offset(setup, specimen, focus_range_um), quick=True)
                self._previews[key] = SlabImager(setup, specimen, plan, focus_range_um, stage_um, optics)
            else:
                otfs = donor.otfs if donor else gaussian_otfs(
                    setup, otf_table_defocus_um(setup, otf_defocus_um(setup, specimen, focus_range_um)), sampled=True)
                self._previews[key] = WidefieldImager(setup, specimen, focus_range_um, stage_um, otfs)
            self._drop_old_previews(keep=key)
        self._previews.move_to_end(key)
        self._previews[key].set_changes(self.stress_cloud(settings.specimen_name, label))
        return self._previews[key]

    def _preview_key(self, settings: AcquisitionSettings, label: str) -> tuple:
        """(half-resolution setup, dye specimen, stage position) of one dye's preview imager."""
        setup = preview_setup(self._imager_key(settings, label)[0])
        stage_um = snap_stage_um(settings.stage_xy_um, setup.pixel_size_nm / 1000.0,
                                 stage_limit_um(settings.specimen_name))
        return setup, self.dye_specimen(settings.specimen_name, label), stage_um

    def _drop_old_previews(self, keep: tuple) -> None:
        """Drop the oldest previews while more than PREVIEW_CACHE_SIZE or PREVIEW_MEMORY_MB are kept,
        but never `keep` or a preview of the frames on screen (`set_view`)."""
        protected = {keep} | {self._preview_key(s, label) for s in self._view_frames for label in self.visible_dyes(s)}
        for key in list(self._previews):
            over = (len(self._previews) > PREVIEW_CACHE_SIZE
                    or ImagerCache.light_memory_mb(list(self._previews.values())) > PREVIEW_MEMORY_MB)
            if not over:
                return
            if key not in protected:
                del self._previews[key]

    def focus_position_um(self, settings: AcquisitionSettings) -> float:
        """Focus position actually reached: the objective stops at the coverslip."""
        return limit_focus_position(OBJECTIVES[settings.objective_name], settings.focus_um)[0]

    def lens_touching(self, settings: AcquisitionSettings) -> bool:
        """True if the student drove the objective into the coverslip."""
        return limit_focus_position(OBJECTIVES[settings.objective_name], settings.focus_um)[1]

    def lens_gap_um(self, settings: AcquisitionSettings) -> float:
        """Free distance between front lens and coverslip (shown to the student)."""
        return lens_gap_um(OBJECTIVES[settings.objective_name], self.focus_position_um(settings))

    def axial_scale(self, settings: AcquisitionSettings) -> float:
        """Focal shift per objective travel: the best focus in the sample (aberrations.best_focus_scale;
        n_sample / n_lens at low NA, 0.74 instead of 0.88 for an oil lens into water)."""
        objective = OBJECTIVES[settings.objective_name]
        lens_medium = self.lens_medium(settings) or objective.immersion
        return best_focus_scale(objective, lens_medium, self.specimen(settings.specimen_name).medium.refractive_index)

    def focal_plane_um(self, settings: AcquisitionSettings) -> float:
        """Height above the coverslip that is in focus, in the sample (focus.focal_plane_um)."""
        objective = OBJECTIVES[settings.objective_name]
        return focal_plane_um(objective, self.focus_position_um(settings), self.axial_scale(settings))

    def _focus_edge_um(self, settings: AcquisitionSettings) -> tuple[float, float]:
        """(nearest focal plane simulated in detail, extra defocus beyond it)."""
        return split_defocus_um(self.focal_plane_um(settings), self.focus_range_um(settings.specimen_name))

    def mean_photon_image(self, settings: AcquisitionSettings, preview: bool = False) -> np.ndarray:
        """Expected photons per camera pixel: sum over dyes of image x photons per molecule.

        Inside the specimen's focus range (`focus_range_um`) the dye images come from the detailed imagers;
        beyond, the sum gets the extra geometric defocus blur (focus.py).
        With `preview`, a quick approximation (half resolution, Gaussian PSF)
        is used instead, each preview pixel shared out over 2 x 2 camera pixels.
        Each dye image is weighted by the camera QE at its color (`qe_weight`), the uneven illumination
        (illumination.py) and dimmed by its surviving fraction (bleaching.py).
        Both are applied after the optical blur: they vary over tens of um,
        far more slowly than the blur.
        """
        if settings.transmitted:
            camera = self.camera_for(settings)
            return self.brightfield_image(settings) * np.float32(
                camera.qe_at(TRANSMITTED_WAVELENGTH_NM) / camera.quantum_efficiency)
        edge_um, extra_um = self._focus_edge_um(settings)
        photons = self.dye_photons(settings)
        image = np.zeros((IMAGE_SIZE_PX, IMAGE_SIZE_PX), dtype=np.float32)
        light = self.light_dyes(settings)
        for label in self.visible_dyes(settings):
            dye_image, spots = self._dye_image(settings, label, preview or label in light, preview, edge_um)
            weight = self.illumination(settings)
            survival = self.survival(settings, label)
            if survival is not None:  # bleached molecules emit nothing, at every depth
                weight = weight * survival
            if spots is not None:  # moving mRNAs: each carries its own bleaching (mrna.py)
                dye_image = dye_image * weight + spots * self.illumination(settings)
                weight = np.float32(1.0)
            image += np.float32(photons[label] * self.qe_weight(settings, label)) * dye_image * weight
        if extra_um == 0.0:
            return image
        objective = OBJECTIVES[settings.objective_name]
        pixel_um = pixel_size_at_sample_nm(self.sensor_pixel_um(settings), objective.magnification) / 1000.0
        sigma_um = geometric_blur_sigma_um(objective, extra_um, self.effective_numerical_aperture(settings))
        return blur_far_defocus(image, sigma_um / pixel_um)

    def _dye_image(self, settings: AcquisitionSettings, label: str, quick: bool, blocks: bool, edge_um: float):
        """(image of one dye's molecules at the focus edge, image of its moving mRNAs or None), on the
        camera pixels. `quick`: the half-resolution preview imager, shared out over 2 x 2 pixels in
        `blocks`, else upsampled smoothly (faint bleed-through: no 2 x 2 blocks)."""
        imager = self._preview_imager(settings, label) if quick else self.imager(settings, label)
        images = [imager.image_at(edge_um)]
        spots = self._mrna_points(settings, label)
        if spots is not None:
            images.append(imager.points_image(*spots, edge_um))
        if quick:
            images = [np.repeat(np.repeat(i, 2, axis=0), 2, axis=1) / 4.0 if blocks
                      else ndimage.zoom(i, 2, order=1, grid_mode=True, mode="nearest") / 4.0 for i in images]
        return images[0], (images[1] if len(images) > 1 else None)

    # --- Moving mRNAs (mrna.py) ------------------------------------------

    def mrna_simulation(self, specimen_name: str) -> MrnaSimulation | None:
        """The moving mRNAs of this specimen (None if it has none)."""
        culture = self.specimen(specimen_name).mrna
        if culture is None:
            return None
        if specimen_name not in self._mrna:
            self._mrna[specimen_name] = MrnaSimulation(culture)
        return self._mrna[specimen_name]

    def sample_time_s(self, specimen_name: str) -> float:
        """The sample's clock (s): real time for living specimens (their phototoxicity tracker)."""
        tracker = self.phototoxicity(specimen_name)
        return 0.0 if tracker is None else tracker.clock_s

    def _mrna_view(self, settings: AcquisitionSettings) -> tuple[tuple, tuple, float]:
        """(cells simulated: the field and half a field around it, lit by the beam's tail and soon in
        view; mRNAs drawn: the field and 2 um around it; walk step for this pixel), in um."""
        (cx, cy), pixel_um, width_um = self._field(settings)
        cx, cy = cx - pixel_um / 2, cy - pixel_um / 2  # the field's center (pixel N/2 is right of it)
        simulated, drawn = width_um, width_um / 2 + 2.0
        return ((cx - simulated, cx + simulated, cy - simulated, cy + simulated),
                (cx - drawn, cx + drawn, cy - drawn, cy + drawn), walk_step_s(pixel_um))

    def _mrna_points(self, settings: AcquisitionSettings, label: str):
        """(positions, GFPs) of the moving mRNAs this frame sees (ending now on the sample clock), or None.
        A point scan records each mRNA when its line is scanned (top line first), a camera averages
        each over the exposure (motion blur)."""
        simulation = self.mrna_simulation(settings.specimen_name)
        if simulation is None or label != MRNA_LABEL:
            return None
        simulated, drawn, step_s = self._mrna_view(settings)
        end_s, exposure_s = self.sample_time_s(settings.specimen_name), settings.exposure_ms / 1000.0
        line_time = None
        if settings.point_scan:
            def line_time(positions_um):
                share = np.clip((positions_um[:, 1] - drawn[2] - 2.0) / (drawn[3] - drawn[2] - 4.0), 0.0, 1.0)
                return end_s - exposure_s * (1.0 - share)
        pixel_um = self._field(settings)[1]
        return simulation.frame_points(end_s, exposure_s, simulated, step_s, line_time, drawn, pixel_um / 2)

    def _bleach_mrnas(self, settings: AcquisitionSettings, depth: float) -> None:
        """Bleach the moving mRNAs: `depth` (field mean) shaped like the light at each mRNA."""
        simulation = self.mrna_simulation(settings.specimen_name)
        if simulation is None or depth <= 0.0:
            return
        simulated, _, step_s = self._mrna_view(settings)
        simulation.bleach(lambda positions_um: depth * self._relative_light_at(settings, positions_um[:, :2]),
                          simulated, self.sample_time_s(settings.specimen_name), step_s)

    # --- Transmitted light (brightfield.py) ------------------------------

    def transmitted_optics(self, settings: AcquisitionSettings) -> TransmittedOptics:
        """Objective NA (as limited by immersion and specimen medium), illumination, green light, medium.

        Turret at 'Brightfield' or 'DIC': a disk of NA_c (aperture diaphragm). At a phase
        annulus: that annulus, clipped by the aperture diaphragm if it is closed
        further than the annulus (no light at all below its inner edge). A Ph
        objective adds its phase ring to the pupil, whatever the turret position.
        The wrong immersion medium adds its spherical aberration (at 550 nm).
        """
        n_medium = self.specimen(settings.specimen_name).medium.refractive_index
        objective = OBJECTIVES[settings.objective_name]
        objective_na = min(self.effective_numerical_aperture(settings), n_medium)
        inner_na, outer_na = 0.0, settings.condenser_na
        if settings.condenser in PHASE_RINGS:
            inner_na, outer_na = PHASE_RINGS[settings.condenser].annulus_na
            outer_na = max(inner_na, min(outer_na, settings.condenser_na))  # inner = outer: no light
        ring = {}
        if objective.phase_ring is not None:
            phase_ring = PHASE_RINGS[objective.phase_ring]
            ring = dict(ring_na=phase_ring.ring_na, ring_amplitude=phase_ring.ring_amplitude,
                        ring_phase_rad=phase_ring.ring_phase_rad)
        return TransmittedOptics(objective_na, outer_na, TRANSMITTED_WAVELENGTH_NM, n_medium,
                                 condenser_inner_na=inner_na, aberration_rad=self._transmitted_aberration(settings),
                                 **ring)

    def _transmitted_aberration(self, settings: AcquisitionSettings) -> tuple[float, ...]:
        """Wavefront error of a mismatched immersion (aberrations.mismatch_pupil_phase) at 550 nm, sampled
        for TransmittedOptics.aberration_rad (rounded: equal settings give equal, cacheable optics)."""
        objective = OBJECTIVES[settings.objective_name]
        medium = self.lens_medium(settings)
        if medium is None:
            return ()
        phase_rad, _ = mismatch_pupil_phase(objective, medium, TRANSMITTED_WAVELENGTH_NM)
        n_medium = self.specimen(settings.specimen_name).medium.refractive_index
        na_eff = self.effective_numerical_aperture(settings)
        rho = np.linspace(0.0, min(na_eff, n_medium), ABERRATION_SAMPLES) / na_eff
        return tuple(round(float(v), 4) for v in phase_rad(rho))

    def dic_prism(self, settings: AcquisitionSettings) -> DicPrism | None:
        """The DIC prisms when the turret is at DIC (else None): shear DIC_SHEAR_FRACTION x lambda / NA of
        the objective along DIC_SHEAR_ANGLE_DEG, bias phase 2 pi x bias / lambda."""
        if settings.condenser != DIC_POSITION:
            return None
        objective = OBJECTIVES[settings.objective_name]
        wavelength_um = TRANSMITTED_WAVELENGTH_NM / 1000.0
        return DicPrism(shear_um=DIC_SHEAR_FRACTION * wavelength_um / objective.numerical_aperture,
                        angle_rad=math.radians(DIC_SHEAR_ANGLE_DEG),
                        bias_rad=2 * math.pi * settings.dic_bias_nm / TRANSMITTED_WAVELENGTH_NM)

    def _cells_and_spheres(self, settings: AcquisitionSettings) -> tuple[CellLayers, tuple]:
        """The specimen's matter at this stage position: weak slabs (cached) and the exact spheres."""
        center_um, pixel_um, width_um = self._field(settings)
        key = (settings.specimen_name, center_um, round(pixel_um, 9))
        matter = self.specimen(settings.specimen_name).transparent
        if matter is not None:
            reach_um = width_um / 2 + PADDING_PX * pixel_um
            matter = matter.translated(-center_um[0], -center_um[1], keep_beads_within_um=reach_um)
        weak, spheres = split_matter(matter)
        if key not in self._cell_layers:
            objective = OBJECTIVES[settings.objective_name]
            n_medium = self.specimen(settings.specimen_name).medium.refractive_index
            step_um = layer_step_um(min(objective.numerical_aperture, n_medium), n_medium, TRANSMITTED_WAVELENGTH_NM)
            self._cell_layers = {key: CellLayers(weak, pixel_um, IMAGE_SIZE_PX, step_um=step_um)}  # one view at a time
        return self._cell_layers[key], spheres

    def brightfield_image(self, settings: AcquisitionSettings) -> np.ndarray:
        """Expected photons per camera pixel in transmitted light (brightfield, phase contrast, DIC):
        clear background x relative image.

        Beyond the specimen's focus range the image at the range edge gets the extra
        geometric defocus blur, as in fluorescence.
        """
        objective = OBJECTIVES[settings.objective_name]
        optics = self.transmitted_optics(settings)
        cells, spheres = self._cells_and_spheres(settings)
        edge_um, extra_um = self._focus_edge_um(settings)
        prism = self.dic_prism(settings)
        image = relative_image(cells, spheres, optics, edge_um, prism)
        if extra_um != 0.0:
            sigma_um = geometric_blur_sigma_um(objective, extra_um, self.effective_numerical_aperture(settings))
            image = blur_far_defocus(image, sigma_um / cells.pixel_um)
        background = background_photons_per_pixel(
            settings.lamp_percent, optics, objective.magnification, settings.exposure_ms, self.camera.pixel_size_um,
            polarized=prism is not None,
        )
        return np.float32(background) * image

    def irradiance_w_per_cm2(self, settings: AcquisitionSettings) -> dict[float, float]:
        """Excitation irradiance at the specimen of each laser line (or LED, the part passing the
        cube) that is on, mean over the camera field (shown to the student)."""
        source = self._led_source(settings)
        if source is not None:
            cube = LIGHT_PATHS[settings.filter_cube_name]
            return {nm: w * led_transmitted_fraction(source.led(nm), cube)
                    for nm, w in self.led_field_mean_w_per_cm2(settings).items()}
        magnification = OBJECTIVES[settings.objective_name].magnification
        area_um2 = fov_area_um2(magnification, self.sensor_pixel_um(settings), IMAGE_SIZE_PX)
        return {
            nm: irradiance_w_per_cm2(irradiance_mw_per_um2(power_mw, area_um2))
            for nm, power_mw in zip(settings.lasers_on_nm, self._laser_powers_mw(settings))
        }

    def acquire(self, settings: AcquisitionSettings, preview: bool = False) -> np.ndarray:
        """Record one noisy 16-bit camera frame (uint16 ADU); `preview`: quick approximate optics."""
        start_s, computed_s = time.perf_counter(), SlabImager.computed_s
        camera = self.camera_for(settings)
        if not preview and not settings.transmitted:
            self._finish_optics(settings)
        mean_photons = self.mean_photon_image(settings, preview)
        if settings.point_scan and not settings.transmitted:
            mean_photons = self._scanned_mean(settings, mean_photons)
        frame = self._record(settings, mean_photons, camera)
        if not preview and not settings.transmitted:  # timed for stack_compute_s, without new focus images
            self._record_s.append(time.perf_counter() - start_s - (SlabImager.computed_s - computed_s))
        return frame

    def _scan_path(self, settings: AcquisitionSettings, picture: np.ndarray) -> list:
        """The last frames of this point-scan view [(time, stage um, clean picture or None)], oldest first,
        now included: those within one frame time, plus the one before (where the move began), at most
        SCAN_PATH_FRAMES. Pictures are kept for at most SCAN_PATH_PICTURES of them (1 MB each): the
        newest and older ones spread over the move (the second newest is dropped first). Any other
        change of the view starts a new path."""
        key = replace(settings, stage_xy_um=(0.0, 0.0))
        path = next((p for k, p in self._scan_paths if k == key), None)
        if path is None:
            path = []
            self._scan_paths = [(key, path)] + self._scan_paths[: SCAN_PATH_VIEWS - 1]
        now_s, stage_um = self._scan_clock_s, self._field(settings)[0]
        if path and path[-1][0] >= now_s:
            path.pop()  # no time passed since: this frame replaces it
        path.append((now_s, stage_um, picture))
        start_s = now_s - settings.exposure_ms / 1000.0  # a point scan's exposure is its frame time
        while len(path) > SCAN_PATH_FRAMES or (len(path) > 2 and path[1][0] <= start_s):
            path.pop(0)
        kept = [i for i, (_, _, p) in enumerate(path) if p is not None]
        if len(kept) > SCAN_PATH_PICTURES:
            t, stage, _ = path[kept[-2]]
            path[kept[-2]] = (t, stage, None)
        return path

    def _scanned_mean(self, settings: AcquisitionSettings, picture: np.ndarray) -> np.ndarray:
        """Line time skew (C1c, scan.scanned_while_moving): each line shows the sample where the stage
        was when that line was scanned, top line first. The stage moves in straight lines between the
        positions of the last frames (sample clock); still, the picture is returned unchanged."""
        path = self._scan_path(settings, picture)
        times_s = np.array([t for t, _, _ in path])
        if len({stage for _, stage, _ in path}) < 2 or times_s[-1] <= times_s[0]:
            return picture
        pixel_um, (now_x, now_y) = self._field(settings)[1], path[-1][1]
        lines_s = line_times_s(settings.exposure_ms / 1000.0, times_s[-1])
        line_offsets_px = np.stack([(np.interp(lines_s, times_s, [s[1] for _, s, _ in path]) - now_y) / pixel_um,
                                    (np.interp(lines_s, times_s, [s[0] for _, s, _ in path]) - now_x) / pixel_um], axis=1)
        kept = [(stage, p) for _, stage, p in reversed(path) if p is not None]  # newest first
        offsets_px = [((y - now_y) / pixel_um, (x - now_x) / pixel_um) for (x, y), _ in kept]
        return scanned_while_moving([p for _, p in kept], offsets_px, line_offsets_px.astype(np.float32))

    def _record(self, settings: AcquisitionSettings, mean_photons: np.ndarray, camera: Camera) -> np.ndarray:
        """The detector's noisy frame of these mean photons: the camera, or the point scan's PMT."""
        if not settings.point_scan or self._camera_override is not None:
            return acquire_frame(mean_photons, camera, self._rng, settings.binning)
        scan = settings.scan
        detector = settings.model.scan_head.detector(scan.detector_name)
        if scan.photon_counting:
            return acquire_counting_frame(mean_photons, detector, scan.bits, scan.pixel_dwell_us, scan.averaging,
                                          self._rng)
        return acquire_point_frame(mean_photons, detector, scan.gain_v, scan.offset_percent, scan.bits,
                                   scan.pixel_dwell_us, scan.averaging, self._rng)

    def _finish_optics(self, settings: AcquisitionSettings) -> None:
        """Compute now the OTFs this frame still needs at its focus (its depth steps' too). Optics are
        built in short steps, nearest the live focus first (`build_optics`), and an imager may share OTFs
        that are still unfinished: a frame acquired at once after a change of lens or focus (or a
        Z-stack plane far from the live focus) would otherwise find them missing."""
        edge_um = self._focus_edge_um(settings)[0]
        for label in self.exact_dyes(settings):
            if self._has_stack_image(settings, label, edge_um):
                continue
            optics_key = self._optics_key(settings, label)
            while not self._imagers.has_otfs_at(*optics_key, edge_um):
                self._builder(settings, label).advance(math.inf, wanted=otf_window(*optics_key, edge_um),
                                                       only_wanted=True)
            self._build_steps(settings, label, math.inf)
        self._imagers.drop_step_builders(self._wanted_optics([settings] + self._view_frames))

    def prefetch(self, settings: AcquisitionSettings, time_budget_ms: float = 100.0) -> bool:
        """Use idle time for up to `time_budget_ms`: finish the remaining OTFs
        (nearest to the current focus first), then precompute focus images
        near the current focus, then build the optics of the next depth steps.
        Returns True when nothing is left to do.
        """
        if not self.optics_ready(settings):
            return False  # the exact optics are still being built (see build_optics)
        near_um = self._focus_edge_um(settings)[0]
        deadline_s = time.perf_counter() + time_budget_ms / 1000.0
        # The exact dyes only: faint bleed-through is drawn by the light engine (`light_dyes`). Full imagers
        # for it were never used, and making one could push the view's own out of the memory budget (the
        # 63x oil fixed cells under GFP: EGFP's optics dropped after ~20 slices, then this never finished).
        for label in self.exact_dyes(settings):
            optics_key = self._optics_key(settings, label)
            if not self._imagers.has_otfs(*optics_key):
                window = otf_window(*optics_key, near_um)
                remaining_ms = (deadline_s - time.perf_counter()) * 1000.0
                if remaining_ms <= 0 or not self._builder(settings, label).advance(remaining_ms, wanted=window):
                    return False
            imager = self.imager(settings, label)
            while True:  # prefetch returns 0 when nothing is left near this focus
                if time.perf_counter() >= deadline_s:
                    return False
                if imager.prefetch(near_um, max_planes=1) == 0:
                    break
        return self._prefetch_next_steps(settings, deadline_s)

    def _next_steps(self, settings: AcquisitionSettings, label: str) -> set[int]:
        """The depth steps just beyond the needed ones: next when the focus moves on (prefetched)."""
        steps = self._depth(settings, label)[0]
        needed = self._needed_steps(settings, label) | {0}
        return {s for s in (min(needed) - 1, max(needed) + 1) if 1 <= s < steps.size} - needed

    def _provide_step(self, settings: AcquisitionSettings, label: str, step: int) -> tuple:
        """Compute one depth step's optics now (an image asked for at a focus whose steps are not
        built, e.g. a Z-stack plane): what the imager's attach_step takes."""
        builder = self._step_builder(settings, label, step)
        builder.advance(math.inf)
        if slab_plan(*self._optics_key(settings, label)) is not None:
            return (builder,)
        return builder.otfs, builder.ready, self._step_key(settings, label, step)[2]

    def _wanted_optics(self, frames: list[AcquisitionSettings]) -> set[tuple]:
        """Optics keys of these frames (depth step 0, the needed and the next steps), kept while built."""
        return {key for s in frames for label in self.exact_dyes(s)
                for key in [self._optics_key(s, label)] + [self._step_key(s, label, step) for step in
                                                            self._needed_steps(s, label) | self._next_steps(s, label)]}

    def _prefetch_next_steps(self, settings: AcquisitionSettings, deadline_s: float) -> bool:
        """Build the optics of the depth steps next to the current ones while time is left; True when done."""
        for label in self.exact_dyes(settings):
            for step in sorted(self._next_steps(settings, label)):
                if self._imagers.has_otfs(*self._step_key(settings, label, step)):
                    continue
                remaining_ms = (deadline_s - time.perf_counter()) * 1000.0
                if remaining_ms <= 0 or not self._step_builder(settings, label, step).advance(remaining_ms):
                    return False
        return True

    def likely_next_settings(self, settings: AcquisitionSettings) -> list[AcquisitionSettings]:
        """What the student may switch to next (U12): the current lens with its own immersion medium (the
        drop not applied yet), then the other lenses of the turret, nearest first, under the medium now on
        the slide (it stays when the objective changes, B13). Everything else as now. Phase-contrast (Ph)
        twins are left out: the same lens with a phase ring, mostly used for transmitted light."""
        names = [n for n, lens in OBJECTIVES.items() if lens.phase_ring is None or n == settings.objective_name]
        here = names.index(settings.objective_name)
        others = sorted((n for n in names if n != settings.objective_name), key=lambda n: abs(names.index(n) - here))
        right = [] if settings.immersion_name is None else [replace(settings, immersion_name=None)]
        return [s for s in right if self.lens_medium(s) != self.lens_medium(settings)] + [
            replace(settings, objective_name=name) for name in others]

    def prefetch_optics(self, settings: AcquisitionSettings, time_budget_ms: float = 100.0) -> bool:
        """Use idle time for up to `time_budget_ms` to compute the diffraction integrals (shared profile
        tables) of `likely_next_settings`, at depth 0 and the depth steps the current focus needs: most
        of a lens's first-use wait (the 63x oil in air: 6.4 of 7.9 s in the browser). Only these small
        tables (1-5 MB each): no OTFs or imagers, so the view on screen keeps its memory. It stops when
        the tables reach PREFETCH_PROFILES_FRACTION of `ImagerCache.PROFILE_CACHE_MB`, never making room
        (a table pushed out would be computed again, forever). Thick specimens' own near optics are not
        shared and not prefetched. True when nothing is left."""
        deadline_s = time.perf_counter() + time_budget_ms / 1000.0
        full_mb = PREFETCH_PROFILES_FRACTION * self._imagers.PROFILE_CACHE_MB
        in_view = [t for s in [settings, *self._view_frames] for t in self._shared_profiles_of(s)]
        wanted = [t for s in self.likely_next_settings(settings) for t in self._shared_profiles_of(s)]
        self._imagers.drop_profiles_except({id(t) for t in in_view + wanted})  # tables of earlier guesses
        for profiles in wanted:
            while not profiles.done:
                if self._imagers.profiles_mb > full_mb:
                    return True  # full: the rest is computed when it is chosen
                remaining_ms = (deadline_s - time.perf_counter()) * 1000.0
                if remaining_ms <= 0:
                    return False
                profiles.advance(remaining_ms)
        return True

    def next_thick_settings(self, settings: AcquisitionSettings) -> AcquisitionSettings | None:
        """The next thick specimen in the menu after this one (wrapping round), at the start focus, the rest
        as now: students go down the menu (worm, zebrafish, Arabidopsis). None if there is none."""
        names = list(SPECIMEN_FACTORIES)
        here = names.index(settings.specimen_name)
        name = next((n for n in names[here + 1:] + names[:here] if n in THICK_SPECIMENS), None)
        return None if name is None else replace(settings, specimen_name=name, focus_um=START_FOCUS_UM)

    def prefetch_thick_optics(self, settings: AcquisitionSettings, time_budget_ms: float = 100.0) -> bool:
        """Use idle time for up to `time_budget_ms` to build the coverslip optics (SlabOptics) of the next
        thick specimen's exact dyes: ~4.7 s of a first zebrafish view in the browser. Built under that
        specimen's own optics keys and kept by `build_optics`, or shared with the tables in use
        (ImagerCache, same setup and plan). Stops at THICK_PREFETCH_MB, or when the cache is full (it never
        pushes an imager out). The first call creates that specimen (0.1-2 s, once). True when done."""
        deadline_s = time.perf_counter() + time_budget_ms / 1000.0
        upcoming = self.next_thick_settings(settings)
        keys = [] if upcoming is None else [self._optics_key(upcoming, label) for label in self.exact_dyes(upcoming)]
        self._next_thick_keys = {key for key in keys if slab_plan(*key) is not None}
        for key in [k for k in keys if k in self._next_thick_keys]:
            builder = self._imagers.builder(*key, group=self._optics_group(upcoming))
            while not builder.done:
                if self._next_thick_mb() > THICK_PREFETCH_MB or self._imagers.memory_mb > self._imagers.memory_budget_mb:
                    return True  # full: the rest is computed when it is chosen
                remaining_ms = (deadline_s - time.perf_counter()) * 1000.0
                if remaining_ms <= 0:
                    return False
                builder.advance(remaining_ms)
        return True

    def _next_thick_mb(self) -> float:
        """Memory of the optics built for the next thick specimen (shared tables counted once)."""
        return self._imagers.memory_mb_of_builders(self._next_thick_keys)

    def _shared_profiles_of(self, settings: AcquisitionSettings) -> list:
        """The shared profile tables an image at these settings would use: one for the dyes at depth 0,
        one per depth step the focus needs (thin specimens; a thick one has none to share)."""
        labels = self.exact_dyes(settings)
        if not labels or slab_plan(*self._optics_key(settings, labels[0])) is not None:
            return []
        group = self._optics_group(settings)
        tables = [self._imagers.shared_profiles(self._optics_key(settings, labels[0]), group)]
        steps = sorted(set().union(*(self._needed_steps(settings, label) for label in labels)))
        tables += [self._imagers.step_profiles(self._step_group(settings, step)) for step in steps]
        return [t for t in tables if t is not None]

    def prepare_textures(self, specimen_name: str, time_budget_ms: float = 100.0) -> bool:
        """Generate the stain textures of every cell for up to `time_budget_ms`.

        Call while the student is idle: textures are needed by every dye and
        objective, and generating them all at once (e.g. when switching on all
        channels at 10x, where every cell is in view) would cause a wait.
        Returns True when all are done.
        """
        if specimen_name in self._textures_ready:
            return True
        deadline_s = time.perf_counter() + time_budget_ms / 1000.0
        for blob in self.specimen(specimen_name).blobs:
            prepare_texture(blob)  # cached: instant for textures already made
            if time.perf_counter() >= deadline_s:
                return False
        self._textures_ready.add(specimen_name)
        return True

    # --- Photobleaching (bleaching.py) -----------------------------------

    def _beam_map_half_extent_um(self, specimen_name: str) -> float:
        """Half width of maps that record light: the stage range plus the farthest reach of any
        objective's light on any microscope (laser beam: BEAM_REACH radii; LED: the field
        diaphragm's disc)."""
        def reach_um(model, name):
            magnification = OBJECTIVES[name].magnification
            if model.led_source is not None:
                return model.led_source.field_number_mm * 1000.0 / (2.0 * magnification)
            if model.disk_unit is not None:
                return model.disk_unit.field_number_mm * 1000.0 / (2.0 * magnification)
            if model.scan_head is not None:
                return ScanField(self._fov_um(magnification)).radius_um
            return BEAM_REACH * beam_radius_um(self._fov_um(magnification))
        reach = max(reach_um(model, name) for model in MICROSCOPE_MODELS.values() for name in model.objective_names)
        return stage_limit_um(specimen_name) + reach + 5.0

    def _viewable_half_extent_um(self, specimen_name: str) -> float:
        """Half width of the region any camera pixel can show: the stage range plus half the widest field."""
        widest_fov_um = max(self._fov_um(o.magnification) for o in OBJECTIVES.values())
        return stage_limit_um(specimen_name) + widest_fov_um / 2

    def _bleach_map(self, specimen_name: str, label: str) -> BleachMap:
        if (specimen_name, label) not in self._bleach_maps:
            self._bleach_maps[(specimen_name, label)] = BleachMap(self._beam_map_half_extent_um(specimen_name))
        return self._bleach_maps[(specimen_name, label)]

    def _fov_um(self, magnification: float) -> float:
        return IMAGE_SIZE_PX * self.camera.pixel_size_um / magnification

    def _field(self, settings: AcquisitionSettings) -> tuple[tuple[float, float], float, float]:
        """(center of pixel (N/2, N/2) in specimen coordinates, camera pixel at the sample, field width), in um."""
        magnification = OBJECTIVES[settings.objective_name].magnification
        pixel_um = pixel_size_at_sample_nm(self.sensor_pixel_um(settings), magnification) / 1000.0
        stage_um = snap_stage_um(settings.stage_xy_um, pixel_um, stage_limit_um(settings.specimen_name))
        return stage_um, pixel_um, IMAGE_SIZE_PX * pixel_um

    def illumination(self, settings: AcquisitionSettings) -> np.ndarray:
        """Relative excitation irradiance at each camera pixel, mean 1 over the field (Gaussian laser
        beam, or the even field of the LEDs or a spinning disk)."""
        _, pixel_um, width_um = self._field(settings)
        field = self._flat_field(settings)
        key = (round(pixel_um, 9), field)
        if key not in self._illumination:
            self._illumination[key] = (field.pixel_profile(IMAGE_SIZE_PX, pixel_um) if field is not None
                                       else irradiance_profile(IMAGE_SIZE_PX, pixel_um, beam_radius_um(width_um)))
        return self._illumination[key]

    def bleach_rates_per_s(self, settings: AcquisitionSettings) -> dict[str, float]:
        """Mean bleaching depth per second over the field for each dye: Phi_b * k_exc (on the point scan
        times eta(s): a saturated dye is excited, and bleaches, less often than k_exc says).

        k_exc counts every laser line that reaches the sample through the
        cube's excitation filter, so one channel's laser also bleaches other
        dyes that absorb it (cross-excitation).
        """
        if settings.transmitted:  # green lamp light: treated as harmless to the dyes
            return {label: 0.0 for label in self.specimen(settings.specimen_name).labels}
        return {label: bleach_quantum_yield(self.fluorophores[label]) * k_per_s * self.saturation_fraction(settings, label)
                for label, k_per_s in self.excitation_rates_per_s(settings).items()}

    def illuminate(self, schedule: list[tuple[AcquisitionSettings, float]], seconds: float, bleach: bool = True) -> None:
        """Bleach the sample, and dose its living cells, with `seconds` of illumination.

        `schedule`: (settings, duty) pairs; each light path is on for the
        fraction `duty` of the time (e.g. one frame of a sequential
        multi-channel cycle; channels.illumination_schedule). The Gaussian
        beam (illumination.py) is centered on the field and lights the full
        depth of the sample; its peak is 1 / field_mean x the field's mean.
        Living cells always receive the dose; `bleach` False skips bleaching
        (the student's photobleaching switch).
        """
        trackers = {s.specimen_name: self.phototoxicity(s.specimen_name) for s, _ in schedule}
        doses_before = {name: t.cell_doses_j_per_cm2() for name, t in trackers.items() if t is not None}
        moving = []  # (settings, bleaching depth) of the moving mRNAs, applied at the end of the time
        for settings, duty in schedule:
            if duty <= 0.0:
                continue
            add_light = self._light_adder(settings)
            for label, rate_per_s in (self.bleach_rates_per_s(settings) if bleach else {}).items():
                if rate_per_s > 0.0:
                    add_light(self._bleach_map(settings.specimen_name, label), rate_per_s * duty * seconds)
                    if label == MRNA_LABEL:
                        moving.append((settings, rate_per_s * duty * seconds))
            tracker = trackers[settings.specimen_name]
            if tracker is not None:
                add_light(tracker.dose_map, self.phototoxic_dose_rate(settings) * duty * seconds)
        for name, dose_before in doses_before.items():
            trackers[name].advance(seconds, dose_before)
        self.let_time_pass(seconds, skip=set(doses_before))
        for settings, depth in moving:
            self._bleach_mrnas(settings, depth)

    def _light_adder(self, settings: AcquisitionSettings):
        """f(map, field-mean amount): adds the light of this frame to a BleachMap, centered on the
        field and shaped like the Gaussian laser beam or an even field (LEDs, spinning disk)."""
        center_um, pixel_um, width_um = self._field(settings)
        light_center_um = (center_um[0] - pixel_um / 2, center_um[1] - pixel_um / 2)
        field = self._flat_field(settings)
        if field is not None:
            return lambda light_map, amount: light_map.add_flat_field(light_center_um, field, amount * field.peak_per_mean)
        radius_um = beam_radius_um(width_um)
        peak_per_mean = 1.0 / field_mean(width_um, radius_um)
        return lambda light_map, amount: light_map.add_beam(light_center_um, radius_um, amount * peak_per_mean)

    # --- Phototoxicity (phototoxicity.py) --------------------------------

    def phototoxicity(self, specimen_name: str) -> PhototoxicityTracker | None:
        """Light dose and stress of the specimen's living cells (None for fixed samples and beads)."""
        if specimen_name not in self._phototoxicity:
            cells = self.specimen(specimen_name).living_cells
            if not cells:
                return None
            centers_um = [c.center_um for c in cells]
            self._phototoxicity[specimen_name] = PhototoxicityTracker(centers_um, self._beam_map_half_extent_um(specimen_name))
        return self._phototoxicity[specimen_name]

    def phototoxic_dose_rate(self, settings: AcquisitionSettings) -> float:
        """488 nm equivalent dose rate (J/cm^2 per s), mean over the field, of the lines reaching the sample.
        Zero in brightfield: the dim green lamp light is treated as harmless."""
        if settings.transmitted:
            return 0.0
        hoechst = "Hoechst" in self.specimen(settings.specimen_name).labels
        source = self._led_source(settings)
        if source is not None:  # weight the LED band that passes the cube, wavelength by wavelength
            cube = LIGHT_PATHS[settings.filter_cube_name]
            def weighted(nm):
                wavelengths_nm, weights = led_band_through_cube(source.led(nm), cube)
                return float(np.sum(weights * phototoxic_weight(wavelengths_nm, hoechst)))
            return sum(w * weighted(nm) for nm, w in self.led_field_mean_w_per_cm2(settings).items())
        usable_nm = usable_laser_lines_nm(LIGHT_PATHS[settings.filter_cube_name], settings.lasers_on_nm)
        return sum(phototoxic_weight(nm, hoechst) * w_per_cm2
                   for nm, w_per_cm2 in self.irradiance_w_per_cm2(settings).items() if nm in usable_nm)

    def update_stress(self, specimen_name: str, min_interval_s: float = STRESS_REFRESH_S) -> bool:
        """Bring the visible stress signs up to date; True if the image changes.

        Signs grow in steps of 1 / DAMAGE_STEPS, and the image is updated at
        most every `min_interval_s` of sample time: each update re-renders the
        changed part of the specimen.
        """
        tracker = self.phototoxicity(specimen_name)
        if tracker is None:
            return False
        levels = np.floor(tracker.progress() * DAMAGE_STEPS) / DAMAGE_STEPS
        shown = self._stress.get(specimen_name)
        if shown is not None and (np.array_equal(levels, shown[0]) or tracker.clock_s - shown[1] < min_interval_s):
            return False
        if shown is None and not levels.any():
            return False
        specimen = self.specimen(specimen_name)
        changes = stress_changes(specimen.living_cells, specimen.clouds[0], levels)
        self._stress[specimen_name] = (levels, tracker.clock_s, changes)
        return True

    def stress_levels(self, specimen_name: str) -> np.ndarray | None:
        """Stress levels shown in the image ((n_cells, 2): fragmentation, blebbing), None if healthy."""
        shown = self._stress.get(specimen_name)
        return None if shown is None else shown[0]

    def stress_cloud(self, specimen_name: str, label: str):
        """Signed point cloud the stress signs add to one dye's image, or None."""
        shown = self._stress.get(specimen_name)
        return None if shown is None else shown[2].get(label)

    def _cell_dose_rates(self, schedule: list[tuple[AcquisitionSettings, float]], centers_um: np.ndarray) -> np.ndarray:
        """Dose rate (J/cm^2/s, 488 nm equivalent) at each cell center under the live light schedule:
        each light path's field-mean rate x duty, shaped by the Gaussian beam or the even field."""
        rates = np.zeros(len(centers_um))
        for settings, duty in schedule:
            rates += duty * self.phototoxic_dose_rate(settings) * self._relative_light_at(settings, centers_um)
        return rates

    def _relative_light_at(self, settings: AcquisitionSettings, points_um: np.ndarray) -> np.ndarray:
        """Excitation at these (x, y) points relative to the field's mean: the Gaussian beam or the even
        field (LEDs, spinning disk, point scan), centered on the field."""
        center_um, pixel_um, width_um = self._field(settings)
        offsets_um = points_um - (center_um[0] - pixel_um / 2, center_um[1] - pixel_um / 2)
        field = self._flat_field(settings)
        if field is not None:
            return field.relative_xy(offsets_um[:, 0], offsets_um[:, 1]) * field.peak_per_mean
        radius_um = beam_radius_um(width_um)
        return np.exp(-2.0 * np.sum(offsets_um**2, axis=1) / radius_um**2) / field_mean(width_um, radius_um)

    def phototoxicity_status(self, schedule: list[tuple[AcquisitionSettings, float]]) -> PhototoxicityStatus | None:
        """Light damage of the living cells in view under this live light schedule (None: no living cells)."""
        settings = schedule[0][0]
        tracker = self.phototoxicity(settings.specimen_name)
        if tracker is None:
            return None
        labelled = self.specimen(settings.specimen_name).clouds[0].fluorophores.size > 0
        center_um, _, width_um = self._field(settings)
        in_view = np.all(np.abs(tracker.cell_centers_um - center_um) <= width_um / 2, axis=1)
        if not in_view.any():
            return PhototoxicityStatus(0, 0.0, 0.0, None, 0, 0, labelled)
        doses = tracker.cell_doses_j_per_cm2()[in_view]
        rates = self._cell_dose_rates(schedule, tracker.cell_centers_um[in_view])
        progress = tracker.progress()[in_view]
        healthy = (doses < THRESHOLDS_J_PER_CM2[0]) & (rates > 0.0)
        to_damage_s = (THRESHOLDS_J_PER_CM2[0] - doses[healthy]) / rates[healthy]
        return PhototoxicityStatus(
            int(in_view.sum()), float(rates.max()), float(doses.max()),
            float(to_damage_s.min()) if to_damage_s.size else None,
            int((progress[:, 0] > 0).sum()), int((progress[:, 1] > 0).sum()), labelled,
        )

    def let_time_pass(self, seconds: float, skip: set[str] = frozenset()) -> None:
        """Advance the clock of living specimens (light damage keeps developing in the dark) and the
        scan clock (the stage path of point scans, C1c)."""
        self._scan_clock_s += seconds
        for name, tracker in self._phototoxicity.items():
            if name not in skip:
                tracker.advance(seconds)

    def survival(self, settings: AcquisitionSettings, label: str, size_px: int = IMAGE_SIZE_PX) -> np.ndarray | None:
        """Surviving fraction of a dye at each pixel (size_px samples across the field), or None if unbleached."""
        if (settings.specimen_name, label) not in self._bleach_maps:
            return None
        center_um, pixel_um, width_um = self._field(settings)
        scale = IMAGE_SIZE_PX / size_px
        return self._bleach_maps[(settings.specimen_name, label)].survival(
            (center_um[0] + (scale - 1) * pixel_um / 2, center_um[1] + (scale - 1) * pixel_um / 2),
            width_um / size_px, size_px,
        )

    def fluorescence_remaining(self, settings: AcquisitionSettings) -> dict[str, float]:
        """Mean surviving fraction of each visible dye over the field of view (1.0 = unbleached)."""
        remaining = {}
        for label in self.visible_dyes(settings):
            survival = self.survival(settings, label, size_px=64)
            remaining[label] = 1.0 if survival is None else float(survival.mean())
        return remaining

    def dark_frame(self, settings: AcquisitionSettings) -> np.ndarray:
        """Frame with the shutter closed: no light, only the camera's offset and read noise (point scan: the
        detector's dark counts, offset and amplifier noise)."""
        dark = np.zeros((IMAGE_SIZE_PX, IMAGE_SIZE_PX), dtype=np.float32)
        return self._record(settings, dark, self.camera_for(settings))
