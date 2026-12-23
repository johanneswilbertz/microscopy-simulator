"""Z-stacks: record the specimen plane by plane, and know the cost before you start.

A Z-stack is a series of camera frames at evenly spaced focus positions, from
a bottom to a top position the student sets by focusing ("Set bottom / Set
top"). Positions are focus-knob positions (focus.py; 0 = coverslip in focus).

The physics a stack teaches:
- Cost: every plane needs its full exposure (all channels), plus a move of the
  focus drive between planes. Time and light dose grow with the plane count.
- Cumulative photobleaching: widefield light passes through the whole sample
  depth at every plane, so each plane bleaches the sample for all later
  planes, and the last planes are dimmer than the first.
- Live cells collect the stack's light dose (phototoxicity.py), always, as in
  live viewing; the photobleaching switch decides only about bleaching.
- The shutter: with it closed, a stack records dark frames (camera noise only),
  like the live view. No light reaches the sample, so nothing bleaches and live
  cells receive no dose; the sample's clock still runs for the stack's duration.
- Axial Nyquist sampling: steps larger than lambda / (2 (n - sqrt(n^2 - NA^2)))
  miss axial detail (optics.axial_nyquist_step_um); smaller steps cost light
  and time without adding information.
"""

import math
import time
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from .microscope import AcquisitionSettings, VirtualMicroscope
from .optics import axial_nyquist_step_um, pixel_size_at_sample_nm
from .presets import OBJECTIVES, TRANSMITTED_WAVELENGTH_NM, Z_STEP_SETTLE_S, ZSTACK_FRAME_LIMIT
from .scan import PIEZO_SETTLE_S

Schedule = list[tuple[AcquisitionSettings, float]]  # (light path, duty), see channels.illumination_schedule


@dataclass(frozen=True)
class ZStackPlan:
    """Focus range and step of a stack (focus-knob positions in um)."""

    bottom_um: float
    top_um: float
    z_step_um: float

    def __post_init__(self) -> None:
        if not self.z_step_um > 0:
            raise ValueError("The Z step must be positive")
        if self.top_um < self.bottom_um:
            raise ValueError("The top of the stack must not be below its bottom")

    @property
    def n_planes(self) -> int:
        """Planes from the bottom up in whole steps; a last partial step is left out."""
        return int(math.floor((self.top_um - self.bottom_um) / self.z_step_um + 1e-9)) + 1

    @property
    def planes_um(self) -> np.ndarray:
        """Focus position of every plane, bottom first."""
        return self.bottom_um + self.z_step_um * np.arange(self.n_planes)


@dataclass(frozen=True)
class ZStackCost:
    """What a stack costs, shown to the student before recording."""

    n_planes: int
    duration_s: float  # exposures, light-path changes and focus moves
    light_on_s: float  # time the sample is lit (simultaneous excitation: the whole cycle)
    fluorescence_remaining: dict[str, float]  # estimated mean fraction left after the stack, per dye
    dose_j_per_cm2: float | None  # added 488 nm-equivalent dose, most exposed cell in view (None: no living cells)
    nyquist_step_um: float  # largest Z step without axial aliasing (focus-drive travel, like the step)
    undersampled: bool  # the step is larger than nyquist_step_um
    lens_touches_coverslip: bool  # a plane drives the objective into the coverslip


@dataclass(frozen=True)
class ZStack:
    """A recorded stack: one (n_planes, height, width) uint16 array per frame name."""

    planes_um: np.ndarray
    frames_adu: dict[str, np.ndarray]
    z_step_um: float
    pixel_size_um: float  # camera pixel at the sample, binning included
    duration_s: float
    shutter_open: bool = True  # False: dark frames (no light on the sample)


def z_step_settle_s(acquisitions: dict[str, AcquisitionSettings]) -> float:
    """The focus move between planes: the stepper drive, or the point scan's piezo (scan.PIEZO_SETTLE_S)."""
    return PIEZO_SETTLE_S if any(s.point_scan for s in acquisitions.values()) else Z_STEP_SETTLE_S


def stack_duration_s(n_planes: int, cycle_s: float, settle_s: float = Z_STEP_SETTLE_S) -> float:
    """One multi-channel image per plane plus a focus move between planes."""
    return n_planes * cycle_s + max(0, n_planes - 1) * settle_s


def light_on_per_cycle_s(schedule: Schedule, cycle_s: float) -> float:
    """Time the sample is lit during one multi-channel image (sum of the duties x cycle)."""
    return cycle_s * sum(duty for _, duty in schedule)


def axial_nyquist_step_for(microscope: VirtualMicroscope, acquisitions: dict[str, AcquisitionSettings]) -> float:
    """Strictest axial Nyquist step over all frames and dyes they show, in focus-drive
    travel (the unit of the Z step and the focus readout).

    Uses each dye's emission wavelength, the usable NA (immersion mismatch lowers it)
    and the index n of the medium actually under the lens (the design immersion when
    matched). Paraxially, focusing in that medium is what the drive does: the focal
    plane in the sample moves `axial_scale` times as far, and so does this step
    (microscope.axial_scale; ~2 lambda n / NA^2 at low NA in either unit system).
    """
    steps = []
    for settings in acquisitions.values():
        objective = OBJECTIVES[settings.objective_name]
        n = (microscope.lens_medium(settings) or objective.immersion).refractive_index
        na = microscope.effective_numerical_aperture(settings)
        labels = microscope.visible_dyes(settings) or microscope.specimen(settings.specimen_name).labels
        wavelengths_nm = [microscope.imaging_wavelength_nm(settings, label) for label in labels]
        if settings.transmitted or not wavelengths_nm:  # transmitted light: the green imaging wavelength
            wavelengths_nm = [TRANSMITTED_WAVELENGTH_NM]
        steps += [axial_nyquist_step_um(nm, na, n) for nm in wavelengths_nm]
    return min(steps)


def _remaining_after(microscope: VirtualMicroscope, schedule: Schedule, lit_s: float) -> dict[str, float]:
    """Estimated mean surviving fraction per dye after `lit_s` seconds of the schedule.

    Field-mean bleaching depth (rate x duty x time), applied to what is left
    now. The beam is brighter at the center, so the true mean is slightly
    higher (the estimate errs on the safe side).
    """
    depth = {}
    for settings, duty in schedule:
        for label, rate_per_s in microscope.bleach_rates_per_s(settings).items():
            depth[label] = depth.get(label, 0.0) + rate_per_s * duty * lit_s
    now = {}
    for settings, _ in schedule:
        now.update(microscope.fluorescence_remaining(settings))
    return {label: fraction * math.exp(-depth.get(label, 0.0)) for label, fraction in now.items()}


def stack_cost(
    microscope: VirtualMicroscope, plan: ZStackPlan, acquisitions: dict[str, AcquisitionSettings],
    schedule: Schedule, cycle_s: float, bleach: bool = True, shutter_open: bool = True,
) -> ZStackCost:
    """Time, light and sampling of a planned stack, without recording it.

    `cycle_s`: time of one (multi-channel) image (channels.acquisition_time_s;
    single channel: the exposure). `schedule`: the light during that image.
    With the shutter closed no light reaches the sample: no light time, no bleaching, no dose.
    """
    if not shutter_open:
        schedule = []
    lit_s = plan.n_planes * light_on_per_cycle_s(schedule, cycle_s)
    status = microscope.phototoxicity_status(schedule) if schedule else None
    dose = None if status is None else status.dose_rate_j_per_cm2_s * plan.n_planes * cycle_s
    remaining = _remaining_after(microscope, schedule, lit_s if bleach else 0.0)
    if not schedule:  # shutter closed: what is left now stays (dyes of the live frames)
        remaining = {label: fraction for settings in acquisitions.values()
                     for label, fraction in microscope.fluorescence_remaining(settings).items()}
    nyquist_um = axial_nyquist_step_for(microscope, acquisitions)
    touches = any(microscope.lens_touching(replace(s, focus_um=float(z)))
                  for s in acquisitions.values() for z in (plan.bottom_um, plan.top_um))
    return ZStackCost(
        plan.n_planes, stack_duration_s(plan.n_planes, cycle_s, z_step_settle_s(acquisitions)), lit_s, remaining,
        dose,
        nyquist_um, plan.z_step_um > nyquist_um * (1 + 1e-9), touches,
    )


class ZStackRecorder:
    """A stack recorded in short slices (`step`), so the browser stays responsive between them and the
    student can cancel: a cancelled recorder is simply dropped (the light it already gave stays).

    Plane by plane (all frames at one focus, then the next plane up). After each plane the sample
    receives that plane's light (bleaching if `bleach`, always the dose for living cells) and sample
    time passes for the focus move, so later planes show the bleaching caused by earlier ones. With
    the shutter closed every frame is a dark frame and the sample gets no light; its clock still runs.
    A plane whose exact optics are not ready is built in short steps first (microscope.build_optics).
    Stacks of more than ZSTACK_FRAME_LIMIT frames (planes x channels) are refused.
    """

    def __init__(self, microscope: VirtualMicroscope, plan: ZStackPlan, acquisitions: dict[str, AcquisitionSettings],
                 schedule: Schedule, cycle_s: float, bleach: bool = True, shutter_open: bool = True) -> None:
        frames = plan.n_planes * len(acquisitions)
        if frames > ZSTACK_FRAME_LIMIT:
            raise ValueError(f"{frames} frames: more than the limit of {ZSTACK_FRAME_LIMIT}")
        for settings in acquisitions.values():  # the sample's clock runs even if no light ever reaches it
            microscope.phototoxicity(settings.specimen_name)
        self.microscope, self.plan, self.acquisitions = microscope, plan, acquisitions
        self.schedule, self.cycle_s, self.bleach, self.shutter_open = schedule, cycle_s, bleach, shutter_open
        self.planes_done = 0
        self._stacks: dict[str, np.ndarray] = {}  # allocated at the first plane, written in place (no 2x copy)
        self._started_s: float | None = None  # wall clock at the first step, for `seconds_left`

    @property
    def finished(self) -> bool:
        return self.planes_done == self.plan.n_planes

    def step(self, time_budget_ms: float = math.inf, max_planes: int | None = None) -> bool:
        """Record planes (building optics first where needed) for about `time_budget_ms`, at most
        `max_planes`; at least one piece of work per call. Returns True when the stack is complete."""
        now_s = time.monotonic()
        self._started_s = now_s if self._started_s is None else self._started_s
        deadline_s, stop_at = now_s + time_budget_ms / 1000.0, self.planes_done + (max_planes or self.plan.n_planes)
        while not self.finished and self.planes_done < stop_at:
            z_um = float(self.plan.planes_um[self.planes_done])
            planes = {name: replace(s, focus_um=z_um) for name, s in self.acquisitions.items()}
            lit = [s for s in planes.values() if self.shutter_open and not s.transmitted]
            if lit and not all(map(self.microscope.frame_ready, lit)):
                left_ms = max(1.0, (deadline_s - time.monotonic()) * 1000.0)
                if not self.microscope.build_optics(lit, time_budget_ms=left_ms):
                    break  # optics still being built: the next slice goes on
            self._record_plane(planes)
            if time.monotonic() >= deadline_s:
                break
        return self.finished

    def _record_plane(self, planes: dict[str, AcquisitionSettings]) -> None:
        """One plane: the focus move (light off), every frame, then that plane's light on the sample."""
        i, microscope = self.planes_done, self.microscope
        if i:
            microscope.let_time_pass(z_step_settle_s(self.acquisitions))
        for name, plane in planes.items():
            frame = microscope.acquire(plane) if self.shutter_open else microscope.dark_frame(plane)
            if name not in self._stacks:
                self._stacks[name] = np.empty((self.plan.n_planes, *frame.shape), dtype=frame.dtype)
            self._stacks[name][i] = frame
        if self.shutter_open and self.schedule:
            microscope.illuminate(self.schedule, self.cycle_s, bleach=self.bleach)
        else:  # no light on the sample; time passes for the image (light damage keeps developing)
            microscope.let_time_pass(self.cycle_s)
        self.planes_done = i + 1

    def seconds_left(self) -> float | None:
        """Waiting time left, from the pace so far (None before the first plane is done)."""
        if not self.planes_done or self._started_s is None:
            return None
        per_plane_s = (time.monotonic() - self._started_s) / self.planes_done
        return per_plane_s * (self.plan.n_planes - self.planes_done)

    def result(self) -> ZStack:
        """The finished stack (call once `finished`)."""
        if not self.finished:
            raise RuntimeError("the stack is not finished")
        first = next(iter(self.acquisitions.values()))
        magnification = OBJECTIVES[first.objective_name].magnification
        pixel_um = pixel_size_at_sample_nm(self.microscope.camera.pixel_size_um, magnification) / 1000.0 * first.binning
        duration_s = stack_duration_s(self.plan.n_planes, self.cycle_s, z_step_settle_s(self.acquisitions))
        return ZStack(self.plan.planes_um, self._stacks, self.plan.z_step_um, pixel_um, duration_s,
                      shutter_open=self.shutter_open)


def record_zstack(
    microscope: VirtualMicroscope, plan: ZStackPlan, acquisitions: dict[str, AcquisitionSettings],
    schedule: Schedule, cycle_s: float, bleach: bool = True,
    on_plane: Callable[[int, int], None] | None = None, shutter_open: bool = True,
) -> ZStack:
    """Record the whole stack at once (ZStackRecorder without slices); `on_plane(done, total)` is
    called after each plane (progress display)."""
    recorder = ZStackRecorder(microscope, plan, acquisitions, schedule, cycle_s, bleach, shutter_open)
    while not recorder.finished:
        recorder.step(max_planes=1)
        if on_plane is not None:
            on_plane(recorder.planes_done, plan.n_planes)
    return recorder.result()


def frame_plan(focus_um: float) -> ZStackPlan:
    """A single (multi-channel) frame as a one-plane plan at `focus_um` (no focus move, the step is unused)."""
    return ZStackPlan(focus_um, focus_um, 1.0)


def record_frame(
    microscope: VirtualMicroscope, acquisitions: dict[str, AcquisitionSettings], schedule: Schedule,
    cycle_s: float, bleach: bool = True, shutter_open: bool = True,
) -> ZStack:
    """Acquire one (multi-channel) frame at the settings' own focus: a stack of one plane.

    A real exposure, exactly as one plane of a stack: exact optics, the sample receives the
    frame's light afterwards (bleaching if `bleach`, always the dose for living cells), and with
    the shutter closed the frame is a dark frame. Each frame is an (1, height, width) array.
    """
    focus_um = next(iter(acquisitions.values())).focus_um
    return record_zstack(microscope, frame_plan(focus_um), acquisitions, schedule, cycle_s,
                         bleach=bleach, shutter_open=shutter_open)


def stack_memory_mb(stack: ZStack) -> float:
    """Memory held by a recorded stack's frames (0.5 MB per 512 x 512 frame)."""
    return sum(frames.nbytes for frames in stack.frames_adu.values()) / 1e6


def stacks_to_keep(stacks: list[ZStack], max_count: int, budget_mb: float) -> int:
    """How many of the newest acquisitions (last in `stacks`; a frame is a one-plane stack) to keep
    in the Results tab: at most `max_count`, and only as many as fit in `budget_mb` together, but
    always the newest."""
    kept, used_mb = 0, 0.0
    for stack in reversed(stacks[-max_count:]):
        used_mb += stack_memory_mb(stack)
        if kept and used_mb > budget_mb:
            break
        kept += 1
    return kept


def max_intensity_projection(frames_adu: np.ndarray) -> np.ndarray:
    """Brightest value of every pixel over all planes of a (planes, height, width) stack.

    Shows all in-focus structures at once, but it is a maximum of noisy data:
    the background comes out brighter and grainier than in any single plane
    (the largest of many noise values), and out-of-focus haze from every plane
    adds up. The result keeps the camera's ADU scale (no rescaling).
    """
    return frames_adu.max(axis=0)


def xz_section(frames_adu: np.ndarray, row_px: int) -> np.ndarray:
    """Side view of a (planes, height, width) stack along one image row: (planes, width).

    Row 0 of the result is the bottom plane. Each plane is one row of data, so
    the Z axis is sampled only every Z step: coarse steps show as thick bands.
    In widefield, a point source looks stretched along Z here (the axial PSF is
    several times longer than the lateral one) with out-of-focus light flaring
    above and below it.
    """
    if not 0 <= row_px < frames_adu.shape[1]:
        raise ValueError(f"Row {row_px} is outside the image (0 to {frames_adu.shape[1] - 1})")
    return frames_adu[:, row_px, :]


def xz_aspect_ratio(n_planes: int, z_step_um: float, width_px: int, pixel_size_um: float) -> float:
    """Height / width of the side view in true micrometer proportions.

    Height: the stack depth (n_planes x z_step_um, each plane a slab one step
    thick). Width: the field of view along the row (width_px x pixel_size_um).
    """
    return n_planes * z_step_um / (width_px * pixel_size_um)


def brightest_row_px(frames_adu: np.ndarray) -> int:
    """Image row with the most signal summed over all planes (a good first line for the side view)."""
    return int(np.argmax(frames_adu.sum(axis=(0, 2), dtype=np.float64)))
