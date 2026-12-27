"""Time-lapses: the same field recorded again and again at a fixed interval (T1).

A time-lapse is N (multi-channel) frames at one focus, one every `interval_s` of sample time.
Interval 0 means "as fast as possible": each frame follows the previous one directly (streaming),
so the interval is one image cycle (all channels' exposures).

The physics a time-lapse teaches:
- Light is the budget: every frame adds bleaching and, for living cells, light dose. The light is
  on only during the exposures (triggered illumination), never in the gaps between frames.
- The interval must match the biology: moving mRNAs (N1) need short intervals to be followed from
  frame to frame; slow processes (light damage developing) need long ones.
- Real time (user, 2026-12-27): frames are recorded at their real time; a 10 min time-lapse takes
  10 min. When the browser cannot compute a frame within the interval (short intervals), every
  frame still shows the sample at the time it would have been taken (the sample's clock moves by
  exactly the interval), and the recording runs slower than real time (`TimeLapse.wall_s`).
- With the shutter closed every frame is a dark frame and the sample gets no light; its clock runs.
"""

import math
import time
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from .microscope import AcquisitionSettings, VirtualMicroscope
from .optics import pixel_size_at_sample_nm
from .presets import OBJECTIVES, ZSTACK_FRAME_LIMIT
from .zstack import Schedule, light_on_per_cycle_s, remaining_after, xz_section


@dataclass(frozen=True)
class TimeLapsePlan:
    """How many frames, and the sample time from one frame's start to the next (0: as fast as possible)."""

    n_frames: int
    interval_s: float

    def __post_init__(self) -> None:
        if self.n_frames < 1:
            raise ValueError("A time-lapse needs at least one frame")
        if self.interval_s < 0:
            raise ValueError("The interval must not be negative")


def frame_interval_s(plan: TimeLapsePlan, cycle_s: float) -> float:
    """The interval actually used: never shorter than one image cycle (the exposures of all channels)."""
    return max(plan.interval_s, cycle_s)


def frame_times_s(plan: TimeLapsePlan, cycle_s: float) -> np.ndarray:
    """Start of every frame in sample time (s), the first at 0."""
    return frame_interval_s(plan, cycle_s) * np.arange(plan.n_frames)


def timelapse_duration_s(plan: TimeLapsePlan, cycle_s: float) -> float:
    """From the first frame's start to the last frame's end."""
    return (plan.n_frames - 1) * frame_interval_s(plan, cycle_s) + cycle_s


@dataclass(frozen=True)
class TimeLapseCost:
    """What a time-lapse costs, shown to the student before recording."""

    n_frames: int
    interval_s: float  # the interval used (never shorter than one image cycle)
    duration_s: float
    light_on_s: float  # time the sample is lit: the exposures only
    fluorescence_remaining: dict[str, float]  # estimated mean fraction left afterwards, per dye
    dose_j_per_cm2: float | None  # added 488 nm-equivalent dose, most exposed cell in view (None: no living cells)


def timelapse_cost(
    microscope: VirtualMicroscope, plan: TimeLapsePlan, schedule: Schedule, cycle_s: float,
    bleach: bool = True, shutter_open: bool = True,
) -> TimeLapseCost:
    """Time and light of a planned time-lapse, without recording it. `cycle_s`: one (multi-channel)
    image (channels.acquisition_time_s); `schedule`: the light during that image."""
    if not shutter_open:
        schedule = []
    lit_s = plan.n_frames * light_on_per_cycle_s(schedule, cycle_s)
    status = microscope.phototoxicity_status(schedule) if schedule else None
    dose = None if status is None else status.dose_rate_j_per_cm2_s * plan.n_frames * cycle_s
    remaining = remaining_after(microscope, schedule, lit_s if bleach else 0.0) if schedule else {}
    return TimeLapseCost(plan.n_frames, frame_interval_s(plan, cycle_s), timelapse_duration_s(plan, cycle_s),
                         lit_s, remaining, dose)


@dataclass(frozen=True)
class TimeLapse:
    """A recorded time-lapse: one (n_frames, height, width) uint16 array per frame name."""

    times_s: np.ndarray  # start of every frame in sample time, the first at 0
    frames_adu: dict[str, np.ndarray]
    interval_s: float
    focus_um: float
    pixel_size_um: float  # camera pixel at the sample, binning included
    duration_s: float  # sample time from the first frame's start to the last frame's end
    wall_s: float  # how long the recording took (longer than duration_s: slower than real time)
    shutter_open: bool = True  # False: dark frames (no light on the sample)


class TimeLapseRecorder:
    """A time-lapse recorded in short slices (`step`), in real time: frame i is recorded once
    i x interval of wall-clock time has passed since the first (never earlier); between frames
    `step` does nothing, so the browser is free. Each frame: the frames of all channels, the
    frame's light on the sample, then the dark gap to the next frame on the sample's clock
    (light damage develops, mRNAs move). A cancelled recorder is simply dropped.
    Time-lapses of more than ZSTACK_FRAME_LIMIT frames (frames x channels) are refused.
    `clock`: the wall clock in s (tests pass their own)."""

    def __init__(self, microscope: VirtualMicroscope, plan: TimeLapsePlan,
                 acquisitions: dict[str, AcquisitionSettings], schedule: Schedule, cycle_s: float,
                 bleach: bool = True, shutter_open: bool = True, clock: Callable[[], float] = time.monotonic) -> None:
        frames = plan.n_frames * len(acquisitions)
        if frames > ZSTACK_FRAME_LIMIT:
            raise ValueError(f"{frames} frames: more than the limit of {ZSTACK_FRAME_LIMIT}")
        for settings in acquisitions.values():  # the sample's clock runs even if no light ever reaches it
            microscope.phototoxicity(settings.specimen_name)
        self.microscope, self.plan, self.acquisitions = microscope, plan, acquisitions
        self.schedule, self.cycle_s, self.bleach, self.shutter_open = schedule, cycle_s, bleach, shutter_open
        self.interval_s = frame_interval_s(plan, cycle_s)
        self.frames_done = 0
        self._clock, self._started_s, self._ended_s = clock, None, None
        self._series: dict[str, np.ndarray] = {}  # allocated at the first frame, written in place

    @property
    def finished(self) -> bool:
        return self.frames_done == self.plan.n_frames

    def due_in_s(self) -> float:
        """Wall-clock time until the next frame is due (0: due now or late)."""
        if self._started_s is None:
            return 0.0
        return max(0.0, self._started_s + self.frames_done * self.interval_s - self._clock())

    def step(self, time_budget_ms: float = math.inf) -> bool:
        """Record the frames that are due (building optics first where needed) for about
        `time_budget_ms`. Returns True when the time-lapse is complete."""
        deadline_s = self._clock() + time_budget_ms / 1000.0
        while not self.finished and self.due_in_s() == 0.0:
            lit = [s for s in self.acquisitions.values() if self.shutter_open and not s.transmitted]
            if lit and not all(map(self.microscope.frame_ready, lit)):
                left_ms = max(1.0, (deadline_s - self._clock()) * 1000.0)
                if not self.microscope.build_optics(lit, time_budget_ms=left_ms):
                    break  # optics still being built: the next slice goes on
            self._record_frame()
            if self._clock() >= deadline_s:
                break
        return self.finished

    def _record_frame(self) -> None:
        """One frame: every channel, that frame's light, then the dark gap until the next frame."""
        i, microscope = self.frames_done, self.microscope
        self._started_s = self._clock() if self._started_s is None else self._started_s
        for name, settings in self.acquisitions.items():
            frame = microscope.acquire(settings) if self.shutter_open else microscope.dark_frame(settings)
            if name not in self._series:
                self._series[name] = np.empty((self.plan.n_frames, *frame.shape), dtype=frame.dtype)
            self._series[name][i] = frame
        if self.shutter_open and self.schedule:
            microscope.illuminate(self.schedule, self.cycle_s, bleach=self.bleach)
        else:
            microscope.let_time_pass(self.cycle_s)
        self.frames_done = i + 1
        if self.finished:
            self._ended_s = self._clock()
        else:
            microscope.let_time_pass(self.interval_s - self.cycle_s)  # the dark gap (0 when streaming)

    def seconds_left(self) -> float | None:
        """Waiting time left: the frames still due in real time, or the pace so far if slower."""
        if self._started_s is None:
            return None
        if self.finished:
            return 0.0
        elapsed_s = self._clock() - self._started_s
        pace_s = max(self.interval_s, elapsed_s / self.frames_done)
        return max(0.0, self._started_s + pace_s * (self.plan.n_frames - 1) - self._clock()) + self.cycle_s

    def latest_frames(self) -> dict[str, np.ndarray]:
        """The frames of the last time point recorded, per frame name (empty before the first)."""
        return {name: series[self.frames_done - 1] for name, series in self._series.items()} if self.frames_done else {}

    def result(self, stopped: bool = False) -> TimeLapse:
        """The finished time-lapse (call once `finished`), or with `stopped` the frames recorded so far
        (the student stopped it early; at least one frame)."""
        if not (self.finished or (stopped and self.frames_done)):
            raise RuntimeError("the time-lapse is not finished")
        done = self.frames_done
        first = next(iter(self.acquisitions.values()))
        magnification = OBJECTIVES[first.objective_name].magnification
        pixel_um = pixel_size_at_sample_nm(self.microscope.camera.pixel_size_um, magnification) / 1000.0 * first.binning
        ended_s = self._ended_s if self.finished else self._clock()
        plan = replace(self.plan, n_frames=done)
        return TimeLapse(
            frame_times_s(plan, self.cycle_s), {name: series[:done] for name, series in self._series.items()},
            self.interval_s, first.focus_um, pixel_um, timelapse_duration_s(plan, self.cycle_s),
            ended_s - self._started_s + self.cycle_s, shutter_open=self.shutter_open,
        )


def record_timelapse(
    microscope: VirtualMicroscope, plan: TimeLapsePlan, acquisitions: dict[str, AcquisitionSettings],
    schedule: Schedule, cycle_s: float, bleach: bool = True, shutter_open: bool = True,
) -> TimeLapse:
    """Record a whole time-lapse at once without waiting for the real time between frames (tests and
    scripts): the recorder's clock jumps to each frame's due time. The frames are the same as in real
    time (the sample's clock moves by the interval either way); `wall_s` is then the computing time."""
    skipped_s = [0.0]
    recorder = TimeLapseRecorder(microscope, plan, acquisitions, schedule, cycle_s, bleach, shutter_open,
                                 clock=lambda: time.monotonic() + skipped_s[0])
    while not recorder.step():
        skipped_s[0] += recorder.due_in_s()
    result = recorder.result()
    return replace(result, wall_s=result.wall_s - skipped_s[0])


def kymograph(frames_adu: np.ndarray, row_px: int) -> np.ndarray:
    """One image row through time, for an (n_frames, height, width) series: (n_frames, width), row 0
    the first frame. A spot that stays put draws a vertical line, a moving one a slanted or wandering
    line (its slope is its speed); a spot that bleaches fades along time, in one step for one molecule.
    Only what crosses this row shows (zstack.brightest_row_px finds a good first row)."""
    return xz_section(frames_adu, row_px)


def kymograph_rows_per_frame(n_frames: int, width_px: int) -> int:
    """Display rows per frame so that a short time-lapse still gives a readable picture: about half as
    tall as wide, at least one row per frame."""
    return max(1, round(width_px / 2 / n_frames))
