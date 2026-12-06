"""The virtual microscope: one entry point that turns acquisition settings into a camera frame.

Pipeline per frame (each step documented in its own module):
    specimen (specimens.py), split by dye
    -> widefield image of each dye at the focus, with its own emission PSF (imaging.py)
    -> photons per molecule of each dye for the chosen cube and lasers (spectra.py,
       photon_budget.py); bleed-through is just a nonzero value for the "wrong" dye
    -> sum of the dye images, weighted by their photons -> noisy 16-bit frame (camera.py)

Slow work (specimen rasterization, OTFs) happens once per specimen, dye and
objective and is cached (imaging.ImagerCache). Dyes that contribute nothing
visible to the current view are skipped. Everything after the cached focus
images is recomputed on every slider move and takes ~20-40 ms.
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
from .photon_budget import fov_area_um2, irradiance_mw_per_um2, irradiance_w_per_cm2, photons_per_molecule
from .presets import (
    EGFP, FILTER_CUBES, FLUOROPHORES, FOCUS_RANGE_UM, IMAGE_SIZE_PX, IMMERSION_MEDIA, OBJECTIVES,
    SCMOS_CAMERA, STAGE_LIMIT_UM, Camera, Fluorophore, ImmersionMedium,
)
from .specimens import Specimen, bead_slide
from .cells import cell_culture

SPECIMEN_FACTORIES = {
    "Cultured cells (DAPI, EGFP, mCherry)": lambda: cell_culture(seed=1),
    "Multi-color beads (sub-resolution)": lambda: bead_slide(
        250, field_um=340.0, seed=1, labels=("DAPI", "EGFP", "mCherry"),
    ),
}

# A dye is left out of the image when it delivers fewer photons per molecule
# than this (absolute, far below read noise even for a bright vesicle) or less
# than this fraction of the brightest dye in the view (invisible next to it).
MIN_PHOTONS_PER_MOLECULE = 1.0e-4
MIN_RELATIVE_SIGNAL = 1.0e-3


@dataclass(frozen=True)
class AcquisitionSettings:
    """Everything the student chooses for one camera frame."""

    specimen_name: str
    objective_name: str
    focus_um: float  # focus position = coarse + fine knob (focus.py); 0 = coverslip in focus
    laser_power_mw: float  # per laser line that is switched on
    exposure_ms: float
    binning: int = 1
    stage_xy_um: tuple[float, float] = (0.0, 0.0)  # specimen point at the field center
    immersion_name: str | None = None  # medium applied on the coverslip; None = the right one
    filter_cube_name: str = "GFP (488 / 525-50)"
    lasers_on_nm: tuple[float, ...] = (488.0,)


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
        camera: Camera = SCMOS_CAMERA,
        seed: int = 0,
        memory_budget_mb: float = 800.0,
        fluorophores: dict[str, Fluorophore] = FLUOROPHORES,
    ) -> None:
        self.camera = camera
        self.fluorophores = fluorophores
        self._rng = np.random.default_rng(seed)  # new noise every frame, reproducible sequence
        self._imagers = ImagerCache(memory_budget_mb)
        self._specimens: dict[str, Specimen] = {}
        self._dye_specimens: dict[tuple[str, str], Specimen] = {}

    def specimen(self, name: str) -> Specimen:
        """The specimen with this name (generated once, then reused)."""
        if name not in self._specimens:
            self._specimens[name] = SPECIMEN_FACTORIES[name]()
        return self._specimens[name]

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
        """Wavefront error at the emission wavelength of the brightest dye in view."""
        objective = OBJECTIVES[settings.objective_name]
        medium = self.lens_medium(settings) or objective.immersion
        photons = self.dye_photons(settings)
        brightest = max(photons, key=photons.get) if any(photons.values()) else EGFP.name
        return rms_aberration_waves(objective, medium, self.fluorophores[brightest].emission_wavelength_nm)

    def dye_photons(self, settings: AcquisitionSettings) -> dict[str, float]:
        """Photons per molecule of each dye in the specimen reaching the camera (spectra.py)."""
        objective, cube = OBJECTIVES[settings.objective_name], FILTER_CUBES[settings.filter_cube_name]
        return {
            label: photons_per_molecule(
                self.fluorophores[label], objective, cube, settings.lasers_on_nm, settings.laser_power_mw,
                settings.exposure_ms, self.camera.pixel_size_um, IMAGE_SIZE_PX, self.lens_medium(settings),
            )
            for label in self.specimen(settings.specimen_name).labels
        }

    def visible_dyes(self, settings: AcquisitionSettings) -> list[str]:
        """Dyes contributing a visible signal to this view (the others are not computed)."""
        photons = self.dye_photons(settings)
        brightest = max(photons.values(), default=0.0)
        return [
            label for label, n in photons.items()
            if n >= MIN_PHOTONS_PER_MOLECULE and n >= MIN_RELATIVE_SIGNAL * brightest
        ]

    def _imager_key(self, settings: AcquisitionSettings, label: str) -> tuple:
        """(setup, stage position) identifying the imager for one dye."""
        setup = ImagingSetup(
            OBJECTIVES[settings.objective_name],
            self.fluorophores[label].emission_wavelength_nm,
            camera_pixel_size_um=self.camera.pixel_size_um,
            lens_medium=self.lens_medium(settings),
        )
        return setup, snap_stage_um(settings.stage_xy_um, setup.pixel_size_nm / 1000.0)

    def imager(self, settings: AcquisitionSettings, label: str) -> WidefieldImager:
        """Cached image-formation engine for one dye, objective and stage position.

        All imagers of the current view stay cached together (one per visible
        dye), so they never push each other out of the memory budget.
        """
        setup, stage_um = self._imager_key(settings, label)
        specimen = self.dye_specimen(settings.specimen_name, label)
        keep = max(1, len(self.visible_dyes(settings)))
        return self._imagers.get(setup, specimen, FOCUS_RANGE_UM, stage_um, keep_recent=keep)

    def pending_preparation(self, settings: AcquisitionSettings) -> str | None:
        """Which slow preparation the next frame needs, so the UI can explain the wait.

        'startup' (very first image), 'specimen' (new sample generated),
        'objective' (optics of this objective computed: first use only),
        'immersion' (optics recomputed for a different medium under the lens),
        'color' (optics computed for another dye's emission wavelength),
        'stage' (specimen re-rendered at a new stage position), or None (fast).
        """
        if len(self._imagers) == 0:
            return "startup"
        if settings.specimen_name not in self._specimens:
            return "specimen"
        for label in self.visible_dyes(settings):
            setup, stage_um = self._imager_key(settings, label)
            specimen = self.dye_specimen(settings.specimen_name, label)
            if not self._imagers.has_otfs(setup, specimen, FOCUS_RANGE_UM):
                others = [s for s in self._imagers.setups() if s.objective == setup.objective]
                if any(s.lens_medium == setup.lens_medium for s in others):
                    return "color"
                return "immersion" if others else "objective"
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

    def _focus_edge_um(self, settings: AcquisitionSettings) -> tuple[float, float]:
        """(nearest focal plane simulated in detail, extra defocus beyond it)."""
        objective = OBJECTIVES[settings.objective_name]
        return split_defocus_um(focal_plane_um(objective, self.focus_position_um(settings)))

    def mean_photon_image(self, settings: AcquisitionSettings) -> np.ndarray:
        """Expected photons per camera pixel: sum over dyes of image x photons per molecule.

        Inside FOCUS_RANGE_UM the dye images come from the detailed imagers;
        beyond, the sum gets the extra geometric defocus blur (focus.py).
        """
        edge_um, extra_um = self._focus_edge_um(settings)
        photons = self.dye_photons(settings)
        image = np.zeros((IMAGE_SIZE_PX, IMAGE_SIZE_PX), dtype=np.float32)
        for label in self.visible_dyes(settings):
            image += np.float32(photons[label]) * self.imager(settings, label).image_at(edge_um)
        if extra_um == 0.0:
            return image
        objective = OBJECTIVES[settings.objective_name]
        pixel_um = pixel_size_at_sample_nm(self.camera.pixel_size_um, objective.magnification) / 1000.0
        return blur_far_defocus(image, geometric_blur_sigma_um(objective, extra_um) / pixel_um)

    def irradiance_w_per_cm2(self, settings: AcquisitionSettings) -> float:
        """Excitation irradiance at the specimen per laser line (shown to the student)."""
        magnification = OBJECTIVES[settings.objective_name].magnification
        area_um2 = fov_area_um2(magnification, self.camera.pixel_size_um, IMAGE_SIZE_PX)
        return irradiance_w_per_cm2(irradiance_mw_per_um2(settings.laser_power_mw, area_um2))

    def acquire(self, settings: AcquisitionSettings) -> np.ndarray:
        """Record one noisy 16-bit camera frame (uint16 ADU)."""
        return acquire_frame(self.mean_photon_image(settings), self.camera, self._rng, settings.binning)

    def prefetch(self, settings: AcquisitionSettings, time_budget_ms: float = 100.0) -> bool:
        """Precompute focus images near the current focus for up to `time_budget_ms`.

        Call while the student is idle. Returns True when nothing is left to do.
        """
        near_um = self._focus_edge_um(settings)[0]
        deadline_s = time.perf_counter() + time_budget_ms / 1000.0
        for label in self.visible_dyes(settings):
            imager = self.imager(settings, label)
            while not imager.fully_prefetched:
                if time.perf_counter() >= deadline_s:
                    return False
                imager.prefetch(near_um, max_planes=1)
        return True
