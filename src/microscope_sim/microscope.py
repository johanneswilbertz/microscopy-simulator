"""The virtual microscope: one entry point that turns acquisition settings into a camera frame.

Pipeline per frame (each step documented in its own module):
    specimen (specimens.py) -> widefield image at the focus (imaging.py)
    -> photons per pixel (photon_budget.py) -> noisy 16-bit frame (camera.py)

Slow work (specimen rasterization, OTFs) happens once per specimen and
objective and is cached (imaging.ImagerCache). Everything after the cached
focus images is recomputed on every slider move and takes ~20-40 ms.
"""

import time
from dataclasses import dataclass

import numpy as np

from .aberrations import (
    effective_numerical_aperture, immersion_status, is_matched, medium_at_lens, rms_aberration_waves,
)
from .camera import acquire_frame
from .focus import (
    blur_far_defocus, focal_plane_um, geometric_blur_sigma_um, lens_gap_um, limit_focus_position,
    split_defocus_um,
)
from .imaging import ImagerCache, ImagingSetup, WidefieldImager
from .optics import pixel_size_at_sample_nm
from .photon_budget import (
    fov_area_um2, irradiance_mw_per_um2, irradiance_w_per_cm2, photons_per_fluorophore,
)
from .presets import (
    EGFP, FOCUS_RANGE_UM, IMAGE_SIZE_PX, IMMERSION_MEDIA, OBJECTIVES, SCMOS_CAMERA, STAGE_LIMIT_UM,
    Camera, Fluorophore, ImmersionMedium,
)
from .specimens import Specimen, bead_slide, cell_culture

SPECIMEN_FACTORIES = {
    "Cultured cells (U2OS-like, ~50 % confluent)": lambda: cell_culture(seed=1),
    "Fluorescent beads (sub-resolution)": lambda: bead_slide(250, field_um=340.0, seed=1),
}


@dataclass(frozen=True)
class AcquisitionSettings:
    """Everything the student chooses for one camera frame."""

    specimen_name: str
    objective_name: str
    focus_um: float  # focus position = coarse + fine knob (focus.py); 0 = coverslip in focus
    laser_power_mw: float
    exposure_ms: float
    binning: int = 1
    stage_xy_um: tuple[float, float] = (0.0, 0.0)  # specimen point at the field center
    immersion_name: str | None = None  # medium applied on the coverslip; None = the right one


def snap_stage_um(stage_xy_um: tuple[float, float], pixel_size_um: float) -> tuple[float, float]:
    """Clamp the stage to its travel range and round to whole camera pixels at the sample.

    Rounding keeps the specimen on the same pixel grid, so revisiting a stage
    position reuses the cached images; a shift below one pixel is invisible.
    """
    def snap(v_um):
        clamped_um = min(max(v_um, -STAGE_LIMIT_UM), STAGE_LIMIT_UM)
        return round(clamped_um / pixel_size_um) * pixel_size_um
    return snap(stage_xy_um[0]), snap(stage_xy_um[1])


class VirtualMicroscope:
    """Holds the caches and the noise generator; `acquire` records one frame."""

    def __init__(
        self,
        fluorophore: Fluorophore = EGFP,
        camera: Camera = SCMOS_CAMERA,
        seed: int = 0,
        memory_budget_mb: float = 800.0,
    ) -> None:
        self.fluorophore = fluorophore
        self.camera = camera
        self._rng = np.random.default_rng(seed)  # new noise every frame, reproducible sequence
        self._imagers = ImagerCache(memory_budget_mb)
        self._specimens: dict[str, Specimen] = {}

    def specimen(self, name: str) -> Specimen:
        """The specimen with this name (generated once, then reused)."""
        if name not in self._specimens:
            self._specimens[name] = SPECIMEN_FACTORIES[name]()
        return self._specimens[name]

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
        objective = OBJECTIVES[settings.objective_name]
        medium = self.lens_medium(settings) or objective.immersion
        return rms_aberration_waves(objective, medium, self.fluorophore.emission_wavelength_nm)

    def _imager_key(self, settings: AcquisitionSettings) -> tuple:
        """(setup, stage position) identifying the imager for these settings."""
        setup = ImagingSetup(
            OBJECTIVES[settings.objective_name],
            self.fluorophore.emission_wavelength_nm,
            camera_pixel_size_um=self.camera.pixel_size_um,
            lens_medium=self.lens_medium(settings),
        )
        return setup, snap_stage_um(settings.stage_xy_um, setup.pixel_size_nm / 1000.0)

    def imager(self, settings: AcquisitionSettings) -> WidefieldImager:
        """Cached image-formation engine for this specimen, objective and stage position."""
        setup, stage_um = self._imager_key(settings)
        return self._imagers.get(setup, self.specimen(settings.specimen_name), FOCUS_RANGE_UM, stage_um)

    def pending_preparation(self, settings: AcquisitionSettings) -> str | None:
        """Which slow preparation the next frame needs, so the UI can explain the wait.

        'startup' (very first image), 'specimen' (new sample generated),
        'objective' (optics of this objective computed: first use only),
        'immersion' (optics recomputed for a different medium under the lens),
        'stage' (specimen re-rendered at a new stage position), or None (fast).
        """
        if len(self._imagers) == 0:
            return "startup"
        if settings.specimen_name not in self._specimens:
            return "specimen"
        setup, stage_um = self._imager_key(settings)
        specimen = self._specimens[settings.specimen_name]
        if not self._imagers.has_otfs(setup, specimen, FOCUS_RANGE_UM):
            same_lens = any(other.objective == setup.objective for other in self._imagers.setups())
            return "immersion" if same_lens else "objective"
        if not self._imagers.has(setup, specimen, FOCUS_RANGE_UM, stage_um):
            return "stage"
        return None

    def focus_position_um(self, settings: AcquisitionSettings) -> float:
        """Focus position actually reached: the objective stops at the coverslip."""
        return limit_focus_position(OBJECTIVES[settings.objective_name], settings.focus_um)[0]

    def lens_touching(self, settings: AcquisitionSettings) -> bool:
        """True if the student drove the objective into the coverslip."""
        return limit_focus_position(OBJECTIVES[settings.objective_name], settings.focus_um)[1]

    def lens_gap_um(self, settings: AcquisitionSettings) -> float:
        """Free distance between front lens and coverslip (shown to the student)."""
        return lens_gap_um(OBJECTIVES[settings.objective_name], self.focus_position_um(settings))

    def optical_image(self, settings: AcquisitionSettings) -> np.ndarray:
        """Widefield image (fluorophore-equivalents per pixel) at the plane in focus.

        Inside FOCUS_RANGE_UM it comes from the detailed imager; beyond, the
        edge image gets the extra geometric defocus blur (focus.py).
        """
        objective = OBJECTIVES[settings.objective_name]
        z_um = focal_plane_um(objective, self.focus_position_um(settings))
        edge_um, extra_um = split_defocus_um(z_um)
        image = self.imager(settings).image_at(edge_um)
        if extra_um == 0.0:
            return image
        pixel_um = pixel_size_at_sample_nm(self.camera.pixel_size_um, objective.magnification) / 1000.0
        return blur_far_defocus(image, geometric_blur_sigma_um(objective, extra_um) / pixel_um)

    def photons_per_fluorophore(self, settings: AcquisitionSettings) -> float:
        return photons_per_fluorophore(
            self.fluorophore, OBJECTIVES[settings.objective_name], settings.laser_power_mw,
            settings.exposure_ms, self.camera.pixel_size_um, IMAGE_SIZE_PX, self.lens_medium(settings),
        )

    def irradiance_w_per_cm2(self, settings: AcquisitionSettings) -> float:
        """Excitation irradiance at the specimen (shown to the student)."""
        magnification = OBJECTIVES[settings.objective_name].magnification
        area_um2 = fov_area_um2(magnification, self.camera.pixel_size_um, IMAGE_SIZE_PX)
        return irradiance_w_per_cm2(irradiance_mw_per_um2(settings.laser_power_mw, area_um2))

    def acquire(self, settings: AcquisitionSettings) -> np.ndarray:
        """Record one noisy 16-bit camera frame (uint16 ADU)."""
        mean_photons = self.optical_image(settings) * self.photons_per_fluorophore(settings)
        return acquire_frame(mean_photons, self.camera, self._rng, settings.binning)

    def prefetch(self, settings: AcquisitionSettings, time_budget_ms: float = 100.0) -> bool:
        """Precompute focus images near the current focus for up to `time_budget_ms`.

        Call while the student is idle. Returns True when nothing is left to do.
        """
        imager = self.imager(settings)
        objective = OBJECTIVES[settings.objective_name]
        near_um = split_defocus_um(focal_plane_um(objective, self.focus_position_um(settings)))[0]
        deadline_s = time.perf_counter() + time_budget_ms / 1000.0
        while time.perf_counter() < deadline_s:
            if imager.prefetch(near_um, max_planes=1) == 0:
                return True
        return imager.fully_prefetched
