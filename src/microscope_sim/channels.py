"""Multi-channel acquisition: one camera, one frame per channel, two ways to excite.

With a single camera, channels are always recorded one after another. What
differs is the excitation and the light path:

- Sequential: for each channel, its own single-band filter cube and only its
  own laser line. Each dye is lit only during its own frame, and bleed-through
  comes only from overlapping spectra. Changing the cube turret between
  channels is slow (presets.CUBE_TURRET_SWITCH_S).
- Sequential with LED switching (the LED widefield microscope): one multiband cube (set 90
  HE) stays in place and only the channel's LED is on during its frame. Fast
  (no turret move, presets.LED_SWITCH_S) and each dye is lit only in its own
  frame, but the cube's other emission bands also pass the other dyes that
  this LED excites a little (multiband crosstalk). Simultaneous excitation is
  not possible there: without an emission filter wheel, all lit dyes would
  land in the same frame.
- Simultaneous excitation: all channel lasers stay on through the quad-band
  dichroic for the whole acquisition, and a fast emission filter wheel picks
  each channel's emission band (presets.emission_wheel_path). Faster, but every
  dye is lit during every frame (more light dose, later: more bleaching), and
  a dye excited by another channel's laser can leak into its neighbor's
  emission band (cross-excitation bleed-through, e.g. mCherry into GFP).

Point-scanning confocal (C1a; presets.scan_window_path): the main beam splitter reflects all four
laser lines and each channel's detector records its own emission window.
- Sequential (frame switching, the default): one laser per frame, scanned one after another (the
  lasers switch in microseconds; the detector settings take ~10 ms, SCAN_SWITCH_S). Like the
  sequential widefield mode, each dye is lit only during its own frame.
- Simultaneous (one detector per channel): all channel lasers on during one scan and every
  detector records at once: one frame time for all channels, but cross-excitation and bleed-through
  as in simultaneous widefield (488 nm excites mCherry a little; the EGFP tail reaches the red
  window). The simulator gives every channel its own detector of the chosen type (an LSM 990 has
  several; its 32-channel array and unmixing are left out, CONFOCAL_PLAN §1).
The frame time of each channel (`ChannelSetting.exposure_ms` here) is the scan's frame time.

A transmitted-light channel (presets.TRANSMITTED_CHANNEL: brightfield, phase
contrast or DIC, as set for transmitted light) can join either mode. Its frame
is taken through an empty turret position (or an open filter-wheel slot), so
changing to it costs one light-path change. With DIC and fluorescence in one
image, the motorized analyzer moves into the emission path for the DIC frame
(ANALYZER_SWITCH_S; out again for fluorescence, which it would dim ~60 %).
The lasers are blanked during the transmitted exposure; the lamp light
itself causes no bleaching or light dose (as in transmitted-light mode).
"""

from dataclasses import dataclass, replace

from .microscope import AcquisitionSettings
from .presets import (
    ANALYZER_SWITCH_S, CHANNELS, CUBE_TURRET_SWITCH_S, DEFAULT_LED_INTENSITY_PERCENT, DIC_POSITION,
    FILTER_WHEEL_SWITCH_S, LED_SWITCH_S, TRANSMITTED_CHANNEL, emission_wheel_path, scan_window_path,
)

SEQUENTIAL = "Sequential"
SIMULTANEOUS = "Simultaneous excitation"
EXCITATION_MODES = (SEQUENTIAL, SIMULTANEOUS)  # laser microscope: the student chooses
LED_SEQUENTIAL = "Sequential (LED switching)"  # LED microscope: the only mode
SCAN_SEQUENTIAL = "Sequential (frame switching)"  # point-scanning confocal (C1a), the default
SCAN_SIMULTANEOUS = "Simultaneous (one detector per channel)"
SCAN_MODES = (SCAN_SEQUENTIAL, SCAN_SIMULTANEOUS)
SCAN_SWITCH_S = 0.01  # between two frames of a sequential scan: detector and laser settings (assumed)
SWITCH_S = {SEQUENTIAL: CUBE_TURRET_SWITCH_S, SIMULTANEOUS: FILTER_WHEEL_SWITCH_S, LED_SEQUENTIAL: LED_SWITCH_S,
            SCAN_SEQUENTIAL: SCAN_SWITCH_S, SCAN_SIMULTANEOUS: 0.0}
ALL_LASERS_ON = (SIMULTANEOUS, SCAN_SIMULTANEOUS)  # every channel laser lights every frame


@dataclass(frozen=True)
class ChannelSetting:
    """What the student chose for one channel row (presets.CHANNELS gives the hardware)."""

    channel_name: str
    laser_power_mw: float  # 0 for the transmitted channel (its lamp is set for transmitted light)
    exposure_ms: float
    led_intensity_percent: float = DEFAULT_LED_INTENSITY_PERCENT  # LED microscope only


def _fluorescence(channels: list[ChannelSetting]) -> list[ChannelSetting]:
    return [c for c in channels if c.channel_name != TRANSMITTED_CHANNEL]


def _transmitted(channels: list[ChannelSetting]) -> ChannelSetting | None:
    return next((c for c in channels if c.channel_name == TRANSMITTED_CHANNEL), None)


def channel_acquisitions(
    base: AcquisitionSettings, channels: list[ChannelSetting], mode: str
) -> dict[str, AcquisitionSettings]:
    """Settings of every channel's camera frame (same sample, focus, stage and camera as `base`)."""
    if mode not in SWITCH_S:
        raise ValueError(f"unknown excitation mode {mode!r}")
    if (mode in SCAN_MODES) != base.point_scan:
        raise ValueError(f"{mode!r} is not a mode of the {base.microscope_name}")
    if mode in ALL_LASERS_ON:  # every channel laser is on during every fluorescence frame
        lines = sorted((CHANNELS[c.channel_name].laser_nm, c.laser_power_mw) for c in _fluorescence(channels))
        lasers_nm, powers_mw = tuple(nm for nm, _ in lines), tuple(mw for _, mw in lines)
    acquisitions = {}
    for setting in channels:
        if setting.channel_name == TRANSMITTED_CHANNEL:  # lamp, turret, aperture and bias come from `base`
            # Every laser and LED is off, so their per-line settings go too (one value per line that is on).
            acquisitions[setting.channel_name] = replace(
                base, illumination="Transmitted light", exposure_ms=setting.exposure_ms, lasers_on_nm=(),
                laser_power_mw=(), leds_on_nm=(), led_intensity_percent=())
            continue
        channel = CHANNELS[setting.channel_name]
        if mode == LED_SEQUENTIAL:  # the multiband cube of `base` stays; only this channel's LED is on
            light = dict(leds_on_nm=(channel.led_nm,), led_intensity_percent=setting.led_intensity_percent,
                         lasers_on_nm=(), laser_power_mw=())
        elif mode == SEQUENTIAL:
            light = dict(filter_cube_name=channel.cube_name, lasers_on_nm=(channel.laser_nm,),
                         laser_power_mw=setting.laser_power_mw)
        elif mode == SCAN_SEQUENTIAL:
            light = dict(filter_cube_name=scan_window_path(channel).name, lasers_on_nm=(channel.laser_nm,),
                         laser_power_mw=setting.laser_power_mw)
        elif mode == SCAN_SIMULTANEOUS:
            light = dict(filter_cube_name=scan_window_path(channel).name, lasers_on_nm=lasers_nm,
                         laser_power_mw=powers_mw)
        else:
            light = dict(filter_cube_name=emission_wheel_path(channel).name, lasers_on_nm=lasers_nm,
                         laser_power_mw=powers_mw)
        acquisitions[setting.channel_name] = replace(base, exposure_ms=setting.exposure_ms, **light)
    return acquisitions


def analyzer_swap_s(channels: list[ChannelSetting], condenser: str) -> float:
    """Analyzer move per image: only when a DIC frame and fluorescence frames share the image."""
    dic = _transmitted(channels) is not None and condenser == DIC_POSITION
    return ANALYZER_SWITCH_S if dic and _fluorescence(channels) else 0.0


def acquisition_time_s(channels: list[ChannelSetting], mode: str, condenser: str = "Brightfield") -> float:
    """Time for one multi-channel image: all exposures, the light-path changes between them, and the
    analyzer move for a DIC frame (`condenser`: turret position of the transmitted channel). A
    simultaneous scan records every channel in one frame time."""
    if mode == SCAN_SIMULTANEOUS:
        return max((c.exposure_ms for c in channels), default=0.0) / 1000.0
    switch_s = SWITCH_S[mode]
    return (sum(c.exposure_ms for c in channels) / 1000.0 + switch_s * max(0, len(channels) - 1)
            + analyzer_swap_s(channels, condenser))


def illumination_time_s(
    channels: list[ChannelSetting], mode: str, condenser: str = "Brightfield",
) -> dict[str, float]:
    """How long each fluorescence channel's laser lights the sample per multi-channel image.

    Sequential (also LED switching): only during its own exposure. Simultaneous: during the whole
    acquisition, including the other channels' exposures and filter changes,
    except the transmitted exposure (lasers blanked).
    """
    if mode not in ALL_LASERS_ON:
        return {c.channel_name: c.exposure_ms / 1000.0 for c in _fluorescence(channels)}
    transmitted = _transmitted(channels)
    total_s = acquisition_time_s(channels, mode, condenser) - (transmitted.exposure_ms / 1000.0 if transmitted else 0.0)
    return {c.channel_name: total_s for c in _fluorescence(channels)}


def illumination_schedule(
    acquisitions: dict[str, AcquisitionSettings], channels: list[ChannelSetting], mode: str,
    condenser: str = "Brightfield",
) -> list[tuple[AcquisitionSettings, float]]:
    """Which light reaches the sample during live multi-channel imaging, and for
    what fraction of the time: (settings, duty) pairs for VirtualMicroscope.illuminate.

    The camera cycles through the channels continuously. Sequential: each
    channel's laser is on only during its own exposure (the lasers are
    blanked while the turret turns). Simultaneous: all channel lasers stay on
    for the whole cycle, including the filter-wheel and analyzer moves, but
    not during a transmitted exposure. The lamp adds nothing (harmless).
    """
    fluorescence = _fluorescence(channels)
    if not fluorescence:
        return []
    cycle_s = acquisition_time_s(channels, mode, condenser)
    if mode in ALL_LASERS_ON:  # every fluorescence frame has all lasers on: one entry, lit most of the time
        lit_s = illumination_time_s(channels, mode, condenser)[fluorescence[0].channel_name]
        return [(acquisitions[fluorescence[0].channel_name], lit_s / cycle_s)]
    return [(acquisitions[c.channel_name], c.exposure_ms / 1000.0 / cycle_s) for c in fluorescence]
