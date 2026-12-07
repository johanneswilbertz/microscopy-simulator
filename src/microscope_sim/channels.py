"""Multi-channel acquisition: one camera, one frame per channel, two ways to excite.

With a single camera, channels are always recorded one after another. What
differs is the excitation and the light path:

- Sequential: for each channel, its own single-band filter cube and only its
  own laser line. Each dye is lit only during its own frame, and bleed-through
  comes only from overlapping spectra. Changing the cube turret between
  channels is slow (presets.CUBE_TURRET_SWITCH_S).
- Simultaneous excitation: all channel lasers stay on through the quad-band
  dichroic for the whole acquisition, and a fast emission filter wheel picks
  each channel's emission band (presets.emission_wheel_path). Faster, but every
  dye is lit during every frame (more light dose, later: more bleaching), and
  a dye excited by another channel's laser can leak into its neighbor's
  emission band (cross-excitation bleed-through, e.g. mCherry into GFP).
"""

from dataclasses import dataclass, replace

from .microscope import AcquisitionSettings
from .presets import CHANNELS, CUBE_TURRET_SWITCH_S, FILTER_WHEEL_SWITCH_S, emission_wheel_path

SEQUENTIAL = "Sequential"
SIMULTANEOUS = "Simultaneous excitation"
EXCITATION_MODES = (SEQUENTIAL, SIMULTANEOUS)


@dataclass(frozen=True)
class ChannelSetting:
    """What the student chose for one channel row (presets.CHANNELS gives the hardware)."""

    channel_name: str
    laser_power_mw: float
    exposure_ms: float


def channel_acquisitions(
    base: AcquisitionSettings, channels: list[ChannelSetting], mode: str
) -> dict[str, AcquisitionSettings]:
    """Settings of every channel's camera frame (same sample, focus, stage and camera as `base`)."""
    if mode not in EXCITATION_MODES:
        raise ValueError(f"unknown excitation mode {mode!r}")
    if mode == SIMULTANEOUS:  # every channel laser is on during every frame
        lines = sorted((CHANNELS[c.channel_name].laser_nm, c.laser_power_mw) for c in channels)
        lasers_nm, powers_mw = tuple(nm for nm, _ in lines), tuple(mw for _, mw in lines)
    acquisitions = {}
    for setting in channels:
        channel = CHANNELS[setting.channel_name]
        if mode == SEQUENTIAL:
            light = dict(filter_cube_name=channel.cube_name, lasers_on_nm=(channel.laser_nm,),
                         laser_power_mw=setting.laser_power_mw)
        else:
            light = dict(filter_cube_name=emission_wheel_path(channel).name, lasers_on_nm=lasers_nm,
                         laser_power_mw=powers_mw)
        acquisitions[setting.channel_name] = replace(base, exposure_ms=setting.exposure_ms, **light)
    return acquisitions


def acquisition_time_s(channels: list[ChannelSetting], mode: str) -> float:
    """Time for one multi-channel image: all exposures plus the light-path changes between them."""
    switch_s = CUBE_TURRET_SWITCH_S if mode == SEQUENTIAL else FILTER_WHEEL_SWITCH_S
    return sum(c.exposure_ms for c in channels) / 1000.0 + switch_s * max(0, len(channels) - 1)


def illumination_time_s(channels: list[ChannelSetting], mode: str) -> dict[str, float]:
    """How long each channel's laser lights the sample per multi-channel image.

    Sequential: only during its own exposure. Simultaneous: during the whole
    acquisition, including the other channels' exposures and filter changes.
    """
    if mode == SEQUENTIAL:
        return {c.channel_name: c.exposure_ms / 1000.0 for c in channels}
    total_s = acquisition_time_s(channels, mode)
    return {c.channel_name: total_s for c in channels}
