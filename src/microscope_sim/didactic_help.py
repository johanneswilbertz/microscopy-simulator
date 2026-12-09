"""Didactic tooltip texts for every UI control (plain data, no logic, no UI code).

Educators can edit these texts freely. Each entry answers three questions:
  physics:    what the control does physically,
  image:      how it changes the image,
  trade_offs: key trade-offs or common beginner pitfalls.
The dictionary key must match the control's id in the app (a test enforces this).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class HelpEntry:
    label: str
    physics: str
    image: str
    trade_offs: str


HELP: dict[str, HelpEntry] = {
    "specimen": HelpEntry(
        label="Specimen",
        physics="Chooses the sample. Fixed cells: DAPI nuclei, EGFP vesicles, mCherry cytoplasm (transfected, "
        "so some cells stay dark), a few in mitosis. Live cells: Hoechst nuclei (DAPI needs fixed cells), "
        "cytosolic EGFP and mCherry-labeled mitochondria (thin tubules). Each bead carries all three dyes.",
        image="Beads are below the resolution limit, so each shows the point spread function (PSF). "
        "Thick cells add out-of-focus haze; mitochondria above or below focus blur out at 100x.",
        trade_offs="Beads: judge resolution and focus. Cells: see why thick samples look blurry even "
        "'in focus'. Live cells are harmed by the imaging light: use as little as the image allows.",
    ),
    "objective": HelpEntry(
        label="Objective",
        physics="Magnification (M) sets how large the sample appears on the camera; numerical "
        "aperture (NA = n sin θ) sets the cone of light collected and the resolution, ~0.61 λ/NA.",
        image="Higher NA gives sharper detail, a thinner in-focus layer and much more collected light. "
        "Higher M shows a smaller field of view with finer pixels.",
        trade_offs="At the same laser power, a higher-M objective concentrates the light on a smaller "
        "area (M²): brighter, but more bleaching. Oil objectives (NA > 1) need immersion oil and "
        "have a working distance of only ~0.14 mm.",
    ),
    "immersion": HelpEntry(
        label="Immersion medium",
        physics="The liquid placed between coverslip and lens. Oil (n = 1.52) matches the glass, so "
        "steep light rays pass straight into an oil objective; an NA above 1.0 only exists with oil "
        "or water. Long-distance dry lenses (10x) never touch the drop.",
        image="Right medium: sharp and bright. Oil objective without oil: steep rays are totally "
        "reflected at the glass (usable NA <= 1.0) and the rest is badly aberrated - a dim, "
        "mushy blur that no focusing can fix.",
        trade_offs="Apply oil before swinging in an oil lens. Turning a dry 40x into the oil drop "
        "gets oil on its front lens and blurs the image - clean it (choose 'None'). Never use "
        "water under an oil lens.",
    ),
    "focus_drive": HelpEntry(
        label="Focus",
        physics="Both knobs move the objective on one drive: coarse in big steps, fine in small ones "
        "(drag up/down, scroll, or arrow keys). Turning up brings the lens closer to the sample.",
        image="The focal plane is sharp; planes above and below add blurred haze. Far from focus "
        "there is only a faint, even glow - the light is spread out, not gone.",
        trade_offs="Find the sample at 10x first (in-focus layer ~8 µm; 63x: ~0.5 µm). Touch up the "
        "fine focus after switching objectives. With a short working distance (63x: 0.14 mm) the "
        "coarse knob can hit the coverslip - watch the 'Lens-coverslip gap' readout.",
    ),
    "filter_cube": HelpEntry(
        label="Filter cube",
        physics="Excitation filter, dichroic mirror and emission filter in one block. It decides which "
        "laser lines reach the sample and which colors of emitted light reach the camera.",
        image="Each cube shows the dye whose emission falls in its band. A dye whose emission tail "
        "reaches into another band also shows up there, dimmer: bleed-through.",
        trade_offs="Match cube and laser: a laser outside the cube's excitation band is blocked, giving "
        "a dark image. The quad-band cube passes all lines at once - fast, but more bleed-through.",
    ),
    "laser_lines": HelpEntry(
        label="Laser lines",
        physics="Switches the 405, 488, 561 and 640 nm lasers on or off. A dye absorbs strongly near "
        "its excitation peak and weakly further away (e.g. 488 nm still excites mCherry a little).",
        image="Only lines that pass the filter cube light up the sample. Extra lines add signal from "
        "other dyes (cross-excitation) to the same image.",
        trade_offs="Switch on only the line you need: every extra line adds bleed-through and light "
        "dose (bleaching) without improving the image of your dye.",
    ),
    "laser_power_mw": HelpEntry(
        label="Laser power (mW)",
        physics="Each laser line that is on has its own power, spread over the field of view. Each "
        "fluorophore emits in proportion to the irradiance (power per area).",
        image="More power gives a brighter image and relatively less noise, until pixels saturate.",
        trade_offs="Signal grows with power x exposure, but so does the light dose: photobleaching and "
        "phototoxicity. Use the lowest power that gives enough signal-to-noise. Live cells: per "
        "joule, 405 nm harms ~40x more than 488 nm, 561 nm ~30x less.",
    ),
    "acquisition_mode": HelpEntry(
        label="Acquisition",
        physics="Single channel: one camera frame with the filter cube and lasers you choose. "
        "Multi-channel: one frame per channel, recorded one after another on the single camera, "
        "merged in false colors.",
        image="Multi-channel shows a color overlay of all channels, with each channel in grey below it.",
        trade_offs="Every extra channel costs time and light. The overlay looks convincing, but "
        "bleed-through can fake colocalization: always check the single channels.",
    ),
    "excitation_mode": HelpEntry(
        label="Excitation",
        physics="Sequential: each channel uses its own filter cube and only its own laser. "
        "Simultaneous excitation: all channel lasers stay on through a quad-band dichroic, and a fast "
        "filter wheel in front of the camera picks each channel's emission.",
        image="Simultaneous excitation adds bleed-through: e.g. DAPI, lit by 405 nm during the GFP "
        "frame, leaks into the GFP channel.",
        trade_offs="Simultaneous is faster (filter wheel ~0.05 s vs. cube turret ~0.5 s per switch) but "
        "lights every dye during every frame: more bleaching, more crosstalk. Sequential is the safer "
        "choice for quantification.",
    ),
    "channel_on": HelpEntry(
        label="{channel} ({laser_nm:.0f} nm)",
        physics="Adds this channel to the acquisition: one more camera frame with its laser and "
        "emission filter.",
        image="The channel appears in the overlay in its false color and as a grey image below it.",
        trade_offs="Record only the channels you need: each adds time and light dose. A channel "
        "without its dye (Cy5 here) still shows noise and bleed-through from other dyes.",
    ),
    "channel_laser_power_mw": HelpEntry(
        label="Laser power (mW)",
        physics="Power of this channel's laser line, spread over the field of view.",
        image="More power: more photons per molecule, a brighter and less noisy channel.",
        trade_offs="Balance channels with power and exposure, not with display contrast. High power "
        "bleaches faster; in simultaneous mode this laser also lights the sample during the other "
        "channels' frames.",
    ),
    "channel_exposure_ms": HelpEntry(
        label="Exposure (ms)",
        physics="How long the camera collects light for this channel's frame.",
        image="Longer exposure: a brighter, less noisy channel. Set per channel, so a dim stain can get "
        "more time than a bright one.",
        trade_offs="Long exposures slow the acquisition and, in simultaneous mode, keep every laser on "
        "longer. Watch bright channels for saturation.",
    ),
    "exposure_ms": HelpEntry(
        label="Exposure time (ms)",
        physics="How long the camera collects photons for one frame.",
        image="Longer exposure collects more photons: brighter, less grainy images. Shot noise grows "
        "only as the square root of the signal, so the signal-to-noise ratio improves as √N.",
        trade_offs="Long exposures blur moving samples, slow down acquisition and increase the light "
        "dose (bleaching). Too long and bright structures saturate (check with the Hi/Lo LUT).",
    ),
    "shutter": HelpEntry(
        label="Shutter",
        physics="Opens or closes the excitation light path. Open (live): the lasers light the sample "
        "continuously while the camera streams images. Closed: no light reaches the sample.",
        image="With the shutter closed the camera sees only its own dark noise (a black image). With "
        "photobleaching on, an open shutter makes the image fade over time.",
        trade_offs="Light bleaches the sample even while you are only reading or thinking: close the "
        "shutter whenever you are not looking. In live mode, shorter exposures do not save light; "
        "the laser stays on between frames. Closing it stops further light damage to live cells, but "
        "damage already done keeps developing.",
    ),
    "photobleaching": HelpEntry(
        label="Photobleaching",
        physics="Every absorbed photon has a small chance of destroying the dye molecule for good "
        "(EGFP survives ~400,000 absorptions on average, DAPI far fewer). The dose that matters is "
        "laser power x time, concentrated on the field of view: at the same power, 100x bleaches "
        "~6x faster than 40x.",
        image="The field dims fastest in the middle, where the round laser beam is strongest, and "
        "through the whole depth. The beam is wider than the view: move the stage to see a round "
        "bleached spot, and its soft edge reaching sample you have not looked at yet.",
        trade_offs="On for live cells; off (practice mode) for fixed samples, though real ones bleach "
        "too. Switching off keeps past bleaching. Use the lowest usable power.",
    ),
    "binning": HelpEntry(
        label="Camera binning",
        physics="2 x 2 binning adds the signal of four neighbouring pixels into one bigger pixel.",
        image="Four times the signal per pixel and a smoother image, but half as many pixels per axis "
        "(blockier, lower resolution).",
        trade_offs="Useful for very dim samples or faster imaging. Each original pixel still adds "
        "its read noise, and fine details below two binned pixels are lost (Nyquist sampling).",
    ),
    "display_range": HelpEntry(
        label="Display range",
        physics="Maps the camera's 0-65,535 grey levels to the 256 levels of the screen. "
        "This changes only the display, never the recorded data.",
        image="'Manual' (the default) keeps the black and white levels fixed (one pair per channel, "
        "first set from the image). 'Auto contrast' re-stretches every frame from its darkest to "
        "brightest pixels.",
        trade_offs="Auto contrast can make a noisy, nearly empty image look bright, hides saturation, "
        "and hides fading (it re-brightens a bleaching sample). Use Manual to compare frames. Judge "
        "exposure from the numbers (max ADU) and the Hi/Lo LUT, not the display.",
    ),
    "manual_display_range": HelpEntry(
        label="Black / white (ADU)",
        physics="Pixels at or below the black level are shown black, pixels at or above the white "
        "level white, and everything between as a linear grey ramp. The recorded data are unchanged.",
        image="Raising black hides the camera offset and background; lowering white brightens dim "
        "structures. The levels stay fixed from frame to frame, so a bleaching sample visibly darkens. "
        "In multi-channel mode each channel has its own slider, so a dim channel can be shown as "
        "brightly as a strong one.",
        trade_offs="Same levels = fair comparison between frames, fields or samples. Setting white far "
        "below the brightest pixels makes them look saturated on screen although the camera is not.",
    ),
    "manual_display_from_image": HelpEntry(
        label="Set from image",
        physics="Copies the current auto-contrast levels (darkest to brightest pixels of this frame) "
        "into the black / white sliders, once (each channel from its own frame).",
        image="The image looks as with Auto contrast, but the levels then stay put.",
        trade_offs="Press it before an experiment, not between the frames you want to compare: "
        "re-adjusting the display between frames hides real intensity changes.",
    ),
    "hilo_lut": HelpEntry(
        label="Hi/Lo LUT",
        physics="Colours pixels at the camera's maximum value (65,535 = saturated) red and pixels at "
        "zero blue.",
        image="Red pixels have lost information: their true brightness is unknown.",
        trade_offs="Saturated pixels ruin intensity measurements and make objects look bigger. "
        "Reduce exposure or power until no red remains in structures you want to measure.",
    ),
    "stage_view": HelpEntry(
        label="XY stage (drag the image)",
        physics="Dragging moves the motorized stage, so a different part of the slide lies under "
        "the objective. The image moves with the sample, as when you use the stage joystick.",
        image="New cells come into view. At high magnification the same mouse movement moves the "
        "stage much less, because the field of view is smaller. The scale bar shows true size at the sample.",
        trade_offs="Find interesting regions at low magnification first, then switch to a high-NA "
        "objective. Every new position is exposed to light: survey quickly and with low power.",
    ),
    "histogram": HelpEntry(
        label="Pixel intensity histogram",
        physics="Counts how many camera pixels have each grey level (ADU), one curve per channel. The "
        "count axis is logarithmic, so the many background pixels and the few bright ones both show.",
        image="Left peak: camera offset (~100 ADU) plus background and noise. Tail to the right: your "
        "structures. A red bar at the right end: saturated pixels. Dashed lines: the display black and "
        "white levels.",
        trade_offs="A good exposure spreads the signal well away from the offset peak without reaching "
        "the camera maximum. A bright-looking image can still be a tiny tail: auto contrast hides this, "
        "the histogram does not.",
    ),
    "didactic_hints": HelpEntry(
        label="Didactic hints",
        physics="Shows or hides these explanations when you hover over a control.",
        image="No effect on the image.",
        trade_offs="Turn hints off once you know the controls.",
    ),
}


# Messages shown while the simulator prepares something slow. Keys match
# VirtualMicroscope.pending_preparation(); "{objective}" and "{specimen}" are
# filled in by the app. (title, explanation)
# Shown while a quick preview is on screen and the exact optics are computed
# in the background ({title} and {explanation} come from WAIT_MESSAGES).
PREVIEW_NOTE = (
    "**Preview:** {title} {explanation} Until then you see simplified optics at half resolution; "
    "the exact image appears automatically. All controls keep working."
)

WAIT_MESSAGES: dict[str, tuple[str, str]] = {
    "startup": (
        "Microscope starting up...",
        "Generating the specimen and computing the optics of the first objective. "
        "This takes about half a minute, once.",
    ),
    "specimen": (
        "Placing a new specimen on the stage...",
        "Generating the 3D sample and computing its image. This takes a few seconds, once per specimen.",
    ),
    "objective": (
        "Objective is changing to {objective}...",
        "Computing how this objective blurs light at every focus depth (its 3D point spread "
        "function), once per objective; switching back later is instant.",
    ),
    "immersion": (
        "Changing the immersion medium...",
        "Recomputing how light passes from the coverslip through the new medium into the lens, "
        "once per medium.",
    ),
    "color": (
        "Preparing a new color...",
        "Light of another wavelength forms a different point spread function (resolution ~ λ/NA), "
        "so the optics are computed once per dye and objective.",
    ),
    "stage": (
        "Moving the stage...",
        "Bringing a new region of the slide into view.",
    ),
}


# Warnings shown above the image when the immersion medium is wrong. Keys match
# aberrations.immersion_status(); "{na_eff}" and "{rms_waves}" are filled in.
# Shown whatever the hints setting: on a real microscope you would feel and hear it.
FOCUS_WARNINGS: dict[str, str] = {
    "lens_touching": "Crunch! The objective is pressing against the coverslip and cannot move further "
    "({objective}, working distance {working_distance_mm:.2f} mm). On a real microscope this cracks "
    "the coverslip or scratches the front lens. Turn the coarse focus back down.",
}

IMMERSION_WARNINGS: dict[str, str] = {
    "missing": "No immersion oil under this oil objective! Light steeper than the critical angle "
    "is lost (usable NA {na_eff:.2f}) and the rest suffers {rms_waves:.0f} waves of spherical "
    "aberration: the image is dim and blurred however you focus. Apply immersion oil.",
    "wrong_liquid": "Wrong immersion liquid for this objective (usable NA {na_eff:.2f}, "
    "{rms_waves:.0f} waves of spherical aberration). Use the medium written on the objective.",
    "liquid_on_dry_lens": "This dry objective dips into the immersion liquid: {rms_waves:.1f} waves "
    "of spherical aberration blur the image, and oil on a dry lens must be cleaned off. "
    "Remove the drop (choose 'None') when using dry objectives.",
}


SHUTTER_CLOSED_NOTE = (
    "**Shutter closed:** no light reaches the sample, so nothing bleaches and the camera shows only "
    "its dark noise. Open the shutter to see the sample again."
)


# Phototoxicity notes below the image for live cells (follow the didactic-hints switch:
# with hints off, students must recognize damaged cells in the image). Placeholders
# are filled from microscope.PhototoxicityStatus.
PHOTOTOXICITY_WARNING_LEAD_S = 120.0  # warn when cells in view are this close to damage
PHOTOTOXICITY_WARNINGS: dict[str, str] = {
    "soon": "**The light is harming these live cells.** At these settings the most exposed cell in view "
    "reaches a damaging light dose in **~{seconds:.0f} s**; its mitochondria then fragment over the "
    "following minute, even with the shutter closed. Lower the laser power, prefer longer wavelengths "
    "(per joule, 405 nm is ~40x more harmful than 488 nm), find and focus at lower magnification, and "
    "close the shutter while you think.",
    "damaged": "**Light damage:** {fragmenting} of {cells} cells in view have fragmenting mitochondria"
    "{blebbing}. The imaging light did this (dose up to {dose:,.0f} J/cm², 488 nm equivalent), and it is "
    "permanent: these cells no longer behave normally, so data from them would be wrong. Move to a "
    "fresh area and image more gently.",
    "blebbing": ", and {blebbing} are blebbing (membrane bulges at the edge)",
}
