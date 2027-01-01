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
        physics="Chooses the sample: fixed cells, live cells, live cells with single mRNAs, the "
        "cytoskeleton, beads or microspheres. The menu names the dyes. Worm, zebrafish, leaf and the "
        "bead block are thick, so light comes from many depths.",
        image="Small beads and fibres look as wide as the blur spot of the lens: ~0.2 µm at NA 1.4, "
        "~1 µm at NA 0.3.",
        trade_offs="Use a high NA to separate fine detail: two fibres closer than ~λ/2NA merge into "
        "one.",
    ),
    "microscope": HelpEntry(
        label="Microscope",
        physics="Chooses the microscope. Teaching: lasers and filter cubes. LED widefield: LEDs and "
        "one quad-band cube. Spinning disk: lasers through a spinning disk of pinholes. "
        "Point-scanning confocal: one laser spot scans the field, and a detector behind a pinhole "
        "records each pixel.",
        image="Lens, sample, stage and focus stay the same. The confocals remove most haze.",
        trade_offs="Expect the disk to need more laser power and to section well only at high NA. The "
        "point scan is slow (~0.4 s per frame), but you choose its pinhole.",
    ),
    "pinhole_readout": HelpEntry(
        label="Pinhole size",
        physics="The disk's pinholes are 50 µm wide, and the lens shrinks them onto the sample. In "
        "Airy units (1 AU = 1.22 λ / NA, the size of a point's image) the same pinhole differs with "
        "every lens and color.",
        image="Near 1 AU (100x) the pinhole passes the focus and blocks haze: thin optical sections. "
        "At about 2.3 AU (10x, 40x water) far more haze passes.",
        trade_offs="Expect better axial resolution and contrast, hardly sharper lateral detail. In "
        "thick, dense samples the neighboring pinholes let some haze back in (crosstalk).",
    ),
    "scan_window": HelpEntry(
        label="Detection window",
        physics="The main beam splitter reflects all four laser lines to the sample; the emission between the "
        "window's edges goes through the pinhole to the detector. The windows leave out every laser line.",
        image="Each dye shows in its own window; a dye whose spectrum reaches the next window shows a little "
        "there too (bleed-through), as with filter cubes.",
        trade_offs="A wider window collects more light but more bleed-through. Pick the window that matches "
        "the laser you switched on.",
    ),
    "pinhole_au": HelpEntry(
        label="Pinhole (Airy units)",
        physics="A hole in front of the detector, in the image of the focus. 1 AU (1.22 λ / NA, the size of "
        "a point's image) passes the focus and blocks light from above and below it.",
        image="Smaller: thinner optical sections and less haze, but a dimmer, noisier image. Open: as bright "
        "as widefield detection, with no sectioning.",
        trade_offs="The smallest pinhole is not the best: below ~0.5 AU you lose most of the signal for "
        "little gain. Confocal mainly improves axial resolution and contrast, hardly lateral sharpness.",
    ),
    "objective": HelpEntry(
        label="Objective",
        physics="Magnification (M) sets how large the sample appears on the camera. Numerical "
        "aperture (NA = n sin θ) sets the cone of collected light and the resolution, ~0.61 λ/NA.",
        image="Higher NA: sharper detail, a thinner sharp layer and much more light. Higher M: a "
        "smaller field of view with finer pixels.",
        trade_offs="Expect faster bleaching at higher M: the same laser power falls on a smaller area "
        "(M²). Oil objectives (NA > 1) need oil. 'Ph' lenses carry a phase ring that costs ~3-9 % of "
        "the fluorescence.",
    ),
    "immersion": HelpEntry(
        label="Immersion medium",
        physics="The liquid between coverslip and lens. Oil (n = 1.52) matches the glass, so steep "
        "light rays pass straight into an oil objective. An NA above 1.0 needs oil or water.",
        image="Right medium: sharp and bright. An oil objective in air loses its steep rays (usable "
        "NA ≤ 1.0) and blurs. No focusing can fix this.",
        trade_offs="Apply oil before you turn in an oil lens. Use water with the 40x/1.2 water lens: "
        "it stays sharp deep in watery samples.",
    ),
    "focus_drive": HelpEntry(
        label="Focus",
        physics="Both knobs move the objective: coarse in big steps, fine in small ones. The readout "
        "is lens travel, not depth. In watery samples the focus moves ~1.46 µm per µm of travel with "
        "the dry 40x, ~1.0 with the water 40x and ~0.74 with oil.",
        image="The focal plane is sharp. Light from other planes adds haze.",
        trade_offs="Find the sample at 10x first, then switch objectives and correct with the fine "
        "focus. Watch the 'Lens-coverslip gap': the 63x can hit the coverslip.",
    ),
    "illumination": HelpEntry(
        label="Illumination",
        physics="Fluorescence: lasers or LEDs excite the dyes, and only their light is imaged. "
        "Transmitted light: lamp light passes through the sample, as brightfield, phase contrast or DIC.",
        image="Unstained cells nearly vanish in brightfield when in perfect focus. Slightly out of "
        "focus, they show bright or dark rims.",
        trade_offs="Choose transmitted light for unstained samples: it causes no bleaching. Do not "
        "close the condenser for contrast: that costs resolution.",
    ),
    "condenser": HelpEntry(
        label="Condenser turret",
        physics="Brightfield: an open aperture. Ph1 / Ph2 / Ph3: a ring of light that the matching "
        "ring in the objective dims and delays by a quarter wave. DIC: prisms split polarized light "
        "into two close beams.",
        image="Phase contrast: cells dark on grey, with bright halos. DIC: cells look like reliefs "
        "lit from one side, without halos.",
        trade_offs="Match the Ph number to the objective, or the phase effect is gone. In DIC, edges "
        "along one diagonal fade, and the relief is not a real height map.",
    ),
    "dic_bias_nm": HelpEntry(
        label="DIC bias (nm), 0 = darkest",
        physics="Path difference between the two DIC beams, set by sliding the objective prism. At 0 "
        "the polarizers are crossed and the two beams cancel on the background.",
        image="0: dark background, edges glow on both sides. ~50-80 nm: grey background, the "
        "strongest 3D shadow look. Large bias: bright and flat. The sign swaps the lit and shadowed "
        "sides.",
        trade_offs="Raise lamp or exposure near 0: the relief is strongest there, but the image is "
        "dark and noisy. The shadows come from the bias, not from real light direction or height.",
    ),
    "lamp_percent": HelpEntry(
        label="Lamp intensity (%)",
        physics="Brightness of the transmitted-light lamp. The background brightness is lamp x "
        "exposure x (condenser NA)², spread over the field: higher magnification = fewer photons per pixel.",
        image="Sets how bright the clear background is. Transparent objects only modulate this "
        "background, so their contrast in % does not change - only the noise does.",
        trade_offs="Turn the lamp down at 10x (the camera saturates easily: white, featureless image) "
        "and up at 63x-100x. Use the lamp, not the condenser diaphragm, to set the brightness.",
    ),
    "condenser_na": HelpEntry(
        label="Condenser aperture (NA)",
        physics="The aperture diaphragm sets the cone of light angles from the condenser (NA_c). "
        "Resolution ~ λ / (NA_objective + NA_c).",
        image="Closed: more contrast and a deeper sharp layer, but halos and fringes at edges. Open: "
        "finer detail, but faint contrast.",
        trade_offs="Brightfield: set it to about 70-80 % of the objective NA. Closing it fully trades "
        "resolution for contrast. Phase contrast: open it fully, or it cuts the light ring. DIC: open "
        "it wide (70-90 %).",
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
    "leds": HelpEntry(
        label="LEDs (Colibri 7)",
        physics="Switches the LEDs on or off. Each LED emits a band ~15-35 nm wide. The cube passes "
        "only the parts inside its excitation bands: 385, 470, 567 and 625 nm get through, while 420, "
        "520 and 590 nm are mostly blocked.",
        image="LED light fills the field evenly. One LED excites its own dye, and weakly its "
        "neighbors, which the quad-band cube also passes.",
        trade_offs="Switch on one LED per image: with several on, all their dyes land in the same "
        "picture. A blocked LED gives a dark image.",
    ),
    "led_intensity_percent": HelpEntry(
        label="LED intensity (%)",
        physics="Electrical drive of the LED: its light output, and the irradiance at the sample, rise in "
        "proportion. The irradiance grows with the objective's NA squared, not with magnification.",
        image="More intensity: a brighter, less noisy image, until pixels saturate.",
        trade_offs="An LED gives ~1-5 W/cm², tens of times less than a focused laser: gentler on the "
        "sample, but low-NA lenses need long exposures. Signal and light dose both grow with "
        "intensity x exposure.",
    ),
    "acquisition_mode": HelpEntry(
        label="Acquisition",
        physics="Single channel: one camera frame with the filter cube and light (lasers or LEDs) you choose. "
        "Multi-channel: one frame per channel, recorded one after another on the single camera, "
        "merged in false colors.",
        image="Multi-channel shows a color overlay of all channels, with each channel in grey below it.",
        trade_offs="Every extra channel costs time and light. The overlay looks convincing, but "
        "bleed-through can fake colocalization: always check the single channels.",
    ),
    "excitation_mode": HelpEntry(
        label="Excitation",
        physics="Sequential: each channel uses its own filter cube and only its own laser. "
        "Simultaneous: all channel lasers stay on through one quad-band mirror, and a fast filter "
        "wheel picks each channel's emission.",
        image="Simultaneous adds bleed-through: for example, DAPI lit by 405 nm during the GFP frame "
        "leaks into the GFP channel.",
        trade_offs="Choose sequential for quantification. Simultaneous is faster (filter wheel ~0.05 "
        "s, cube turret ~0.5 s per switch), but every dye is lit in every frame: more bleaching and "
        "crosstalk.",
    ),
    "channel_on": HelpEntry(
        label="{channel} ({laser_nm:.0f} nm)",
        physics="Adds this channel to the acquisition: one more camera frame with its laser and "
        "emission filter.",
        image="The channel appears in the overlay in its false color and as a grey image below it.",
        trade_offs="Record only the channels you need: each adds time and light dose. A channel "
        "without its dye (Cy5 here) still shows noise and bleed-through from other dyes.",
    ),
    "led_channel_on": HelpEntry(
        label="{channel} ({led_nm:.0f} nm LED)",
        physics="Adds this channel: one more camera frame with only its LED on, through the same "
        "quad-band cube.",
        image="The channel appears in the overlay in its false color and as a grey image below it. "
        "The quad-band cube also passes weak signal of other dyes this LED excites.",
        trade_offs="Record only the channels you need: each adds time and light dose. Switching LEDs "
        "takes milliseconds, so many channels stay fast.",
    ),
    "channel_led_intensity_percent": HelpEntry(
        label="LED intensity (%)",
        physics="Drive of this channel's LED, on only during its own frame.",
        image="More intensity: more photons per molecule, a brighter and less noisy channel.",
        trade_offs="Balance channels with intensity and exposure, not with display contrast. "
        "Higher intensity bleaches faster.",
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
    "transmitted_channel_on": HelpEntry(
        label="Transmitted light (lamp)",
        physics="Adds a transmitted-light frame (brightfield, phase contrast or DIC, as set by the "
        "turret) to each multi-channel image, taken through an empty filter position.",
        image="Shows the cells' outlines in grey under the fluorescence, so you see which cell each "
        "stain is in.",
        trade_offs="Expect one light-path change per image. With DIC the analyzer also moves: left "
        "in, it would dim the fluorescence by ~60 %. The lamp itself does not bleach.",
    ),
    "transmitted_channel_exposure_ms": HelpEntry(
        label="Exposure (ms)",
        physics="How long the camera collects lamp light for the transmitted frame.",
        image="Longer exposure: a brighter, smoother transmitted frame; the lamp setting does the same.",
        trade_offs="Set lamp and exposure so the grey frame is well exposed but not saturated; it adds "
        "to the time of every multi-channel image.",
    ),
    "exposure_ms": HelpEntry(
        label="Exposure time (ms)",
        physics="How long the camera collects photons for one frame.",
        image="Longer exposure collects more photons: brighter, less grainy images. Shot noise grows "
        "only as the square root of the signal, so the signal-to-noise ratio improves as √N.",
        trade_offs="Long exposures blur moving samples, slow down acquisition and increase the light "
        "dose (bleaching). Too long and bright structures saturate (check with the Hi/Lo LUT).",
    ),
    "pixel_dwell_us": HelpEntry(
        label="Pixel dwell (µs)",
        physics="How long the laser spot rests on each pixel while the detector counts photons. A frame "
        "scans 512 x 512 pixels one after another, plus the mirror's return at each line end.",
        image="Longer dwell: more photons per pixel, a smoother image, and a slower frame (1 µs: ~0.4 s).",
        trade_offs="Dwell and laser power both set the light dose: doubling either doubles the bleaching. "
        "Each line is taken at its own time, top line first: whatever moves during a slow frame (the "
        "stage, a fast sample) is drawn sheared or stretched.",
    ),
    "scan_averaging": HelpEntry(
        label="Line averaging",
        physics="Each line is scanned N times and the readings averaged before the next line.",
        image="The same brightness, the noise falls by √N: 4x averaging halves it.",
        trade_offs="N times the frame time and the light dose; for noise alone, a longer dwell does the same "
        "at the same dose. Averaging helps most against noise from the detector itself.",
    ),
    "detector": HelpEntry(
        label="Detector",
        physics="A photomultiplier counts the photons that pass the pinhole. GaAsP: up to ~45 % of the "
        "photons in the green, few beyond 650 nm. Multialkali PMT: ~25 % in the blue, less toward red.",
        image="GaAsP gives about twice the signal in green and red at the same gain; in the far red (Cy5) "
        "both are weak.",
        trade_offs="More detected photons is the only thing that lowers shot noise. Values are typical "
        "datasheet curves (typical values, not measured on the lab's detectors).",
    ),
    "detector_gain_v": HelpEntry(
        label="Detector gain (V)",
        physics="The voltage across the photomultiplier's dynodes: each photoelectron is multiplied into a "
        "pulse whose size grows steeply with it (~V^7) and varies from pulse to pulse.",
        image="More gain makes the image brighter; at high gain single photons show as bright specks.",
        trade_offs="More gain is not more signal: the signal-to-noise ratio stays (the gain's own scatter "
        "even adds a little noise). Set the gain so the brightest structures do not saturate.",
    ),
    "detector_offset_percent": HelpEntry(
        label="Offset (% of range)",
        physics="A constant added to every pixel before digitizing, so that the noise around zero light "
        "is not cut off.",
        image="With 0 the dark background is clipped to 0 and looks deceptively black; a little offset "
        "keeps it just above.",
        trade_offs="Too much offset wastes grey levels; too little loses the faint end. Subtract it before "
        "measuring intensities.",
    ),
    "detector_bits": HelpEntry(
        label="Bit depth",
        physics="8 bit: 256 grey levels (0-255); 16 bit: 65,536. The detector's signal is cut into that many "
        "steps.",
        image="8 bit saturates easily (check with the Hi/Lo LUT); 16 bit keeps more steps between dark and "
        "bright.",
        trade_offs="16-bit files are twice as large. More bits do not add photons: they only record the "
        "noise more finely.",
    ),
    "frame_time": HelpEntry(
        label="Frame time",
        physics="512 lines x (512 pixels x dwell + the mirror's return), times the averaging. The laser is "
        "blanked while the mirror returns; scanning both ways replaces the return with a short turn.",
        image="The live image shows a new frame when a setting changes; each frame takes this long on a real "
        "scanner.",
        trade_offs="A camera records all pixels at once; a point scanner collects them one by one, so it is "
        "slower at the same light per pixel.",
    ),
    "scan_zoom": HelpEntry(
        label="Scan zoom",
        physics="The mirrors sweep a smaller square, field / zoom, with the same 512 x 512 pixels: each pixel "
        "covers zoom x less of the sample. The objective and its resolution do not change.",
        image="Finer pixels resolve detail that coarse ones miss, up to the Nyquist pixel (readout below); "
        "beyond it the image only gets bigger, not sharper. The field shrinks.",
        trade_offs="The same laser power falls on zoom² less area: zoom 2 bleaches 4x faster, and zooming "
        "out afterwards shows a dark square. The frame time stays the same.",
    ),
    "scan_direction": HelpEntry(
        label="Scan direction",
        physics="One way: each line is recorded left to right, then the mirror flies back with the "
        "laser off. Both ways: the next line is recorded on the way back, so only a short turn is "
        "lost.",
        image="The same image, up to twice as fast at short dwell times. At long dwell the gain is "
        "small, because the return is a small part of each line.",
        trade_offs="Expect more light per second with more frames per second. A real scanner must "
        "align the two directions, or lines zigzag. The simulator assumes it is aligned.",
    ),
    "photon_counting": HelpEntry(
        label="Detection mode",
        physics="Analog: the detector's amplified current is averaged into grey levels. Photon "
        "counting: each detected photon's pulse is counted once, so one grey level is one photon.",
        image="Counting removes the gain's extra noise and the offset: the cleanest images of dim "
        "samples. Bright pixels fall short, because the counter is blind for a few ns after each "
        "pulse.",
        trade_offs="Use counting for dim samples and analog for bright ones. Gain and offset do not "
        "apply. With averaging, the counts add up instead of being averaged.",
    ),
    "shutter": HelpEntry(
        label="Shutter",
        physics="Opens or closes the excitation light path. Open: light hits the sample continuously. "
        "Closed: no light reaches it.",
        image="Closed: black, with only camera noise. Open, with photobleaching on: the image slowly "
        "fades.",
        trade_offs="Close it whenever you are not looking: the sample bleaches even while you read. "
        "In live mode, shorter exposures do not help, because the light stays on between frames. "
        "Damage already done to live cells keeps developing.",
    ),
    "photobleaching": HelpEntry(
        label="Photobleaching",
        physics="Each absorbed photon may destroy a dye molecule for good. EGFP survives ~400,000 "
        "absorptions on average, DAPI far fewer. At the same power, 100x bleaches ~6x faster than "
        "40x: its light falls on a smaller field.",
        image="The middle fades first, where the light is strongest. Move the stage to see the round "
        "bleached spot.",
        trade_offs="Turn it on to see how fast your sample fades. On switches the display to Manual, so "
        "the fading shows. Light damage to live cells is simulated even when off.",
    ),
    "binning": HelpEntry(
        label="Camera binning",
        physics="2 x 2 binning adds the signal of four neighboring pixels into one bigger pixel.",
        image="Four times the signal per pixel and a smoother image, but half as many pixels per axis "
        "(blockier, lower resolution).",
        trade_offs="Useful for very dim samples or faster imaging. Each original pixel still adds "
        "its read noise, and fine details below two binned pixels are lost (Nyquist sampling).",
    ),
    "camera_gain_mode": HelpEntry(
        label="Camera gain mode",
        physics="Sets how many electrons (e⁻) make one grey level. High gain (0.25 e⁻ per level) has "
        "the lowest read noise, but only ~1,000 e⁻ fit. Low gain (7.5 e⁻ per level) holds the full "
        "well. 16-bit merges both readings.",
        image="High gain: bright parts saturate early (red in Hi/Lo). Low gain: dim images look flat "
        "and stepped.",
        trade_offs="Choose high gain for dim signals of tens of e⁻. From a few hundred e⁻ all modes "
        "give the same signal-to-noise ratio. Gain creates no signal: only photons do.",
    ),
    "display_range": HelpEntry(
        label="Display range",
        physics="Maps the camera's grey levels (0-65,535 in 16-bit mode, 0-4,095 in the 12-bit modes) to "
        "the 256 levels of the screen. Only the display changes, never the recorded data.",
        image="Auto contrast stretches each frame from its darkest to its brightest pixel. Manual "
        "keeps the levels fixed. Photobleaching switches the live view to Manual.",
        trade_offs="Use Manual to compare frames: Auto contrast hides saturation and fading. Judge "
        "the exposure from the max ADU readout and the Hi/Lo colors, not from the display.",
    ),
    "manual_display_range": HelpEntry(
        label="Black / white (ADU)",
        physics="Sets the black and white levels in camera grey values (ADU). Between them, the grey "
        "rises linearly. The recorded data do not change.",
        image="The levels stay fixed from frame to frame, so a bleaching sample visibly darkens. In "
        "multi-channel mode each channel has its own slider.",
        trade_offs="Keep the same levels to compare frames or samples fairly. Do not set white far "
        "below the brightest pixels: they then look saturated, although the camera is not.",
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
        physics="A color table (LUT). Saturated pixels (the camera's top value) turn red. Pixels at or "
        "below the camera offset (no light measured) turn blue. The color-blind-safe choice uses "
        "magenta and cyan.",
        image="Red pixels have lost their true brightness. Blue speckle in the background is normal "
        "noise. Blue inside your structures means too little light.",
        trade_offs="Lower exposure or power until no red remains where you measure. Raise them if "
        "your structures turn blue. Saturation ruins measurements and makes objects look "
        "bigger.",
    ),
    "stage_view": HelpEntry(
        label="XY stage (drag the image)",
        physics="Dragging moves the motorized stage, so another part of the slide lies under the "
        "objective. The image moves with the sample.",
        image="New cells come into view. At high magnification the same mouse movement moves the "
        "stage less, because the field of view is smaller.",
        trade_offs="Survey quickly and with low power: every new position gets light. On the "
        "point-scanning confocal, moving the stage during a slow scan shears the image.",
    ),
    "histogram": HelpEntry(
        label="Pixel intensity histogram",
        physics="Counts how many pixels have each grey level (ADU), one curve per channel. The count "
        "axis is logarithmic, so the many dark pixels and the few bright ones both show.",
        image="Left peak: camera offset (~100 ADU), background and noise. Tail to the right: your "
        "structures. Red bar at the right end: saturated pixels. Dashed lines: the display levels.",
        trade_offs="Expose so the signal lies well away from the offset peak, without reaching the "
        "camera maximum. A bright-looking image can still be only a tiny tail.",
    ),
    "didactic_hints": HelpEntry(
        label="Didactic hints",
        physics="Shows or hides these explanations. They open when you hover over a control or reach it "
        "with the Tab key. On a touch screen, tap the small (i) to pin one open. Esc closes it.",
        image="No effect on the image.",
        trade_offs="Turn hints off once you know the controls.",
    ),
    "report_problem": HelpEntry(
        label="Report a problem",
        physics="Prepares a problem report: the simulator's version, your browser, every setting (sample, "
        "lens, light, focus, stage) and the last error. Opens GitHub's New issue page with it filled in, "
        "or copies it for an e-mail.",
        image="No effect on the image. Attach a downloaded image.png if the picture looked wrong.",
        trade_offs="The report is public: never add names or e-mail addresses. Say what you did just "
        "before the problem; with the settings attached it can usually be reproduced and fixed.",
    ),
    "zstack_set_bottom": HelpEntry(
        label="Set bottom",
        physics="Stores the current focus position as the lowest plane of the Z-stack.",
        image="The live image does not change; the stored position appears in the stack table below.",
        trade_offs="Focus down until the structures of interest have just gone out of focus, then a "
        "little further: the blur below the sample is part of the data (see the XZ side view). "
        "Every extra plane costs time and light.",
    ),
    "zstack_set_top": HelpEntry(
        label="Set top",
        physics="Stores the current focus position as the highest plane of the Z-stack.",
        image="The live image does not change; the stored position appears in the stack table below.",
        trade_offs="Focus up until the tallest structures have just gone out of focus, then a little "
        "further. A stack that is too short cuts off the top of the cells; one that is too long "
        "only adds blur, time and light dose.",
    ),
    "zstack_step_um": HelpEntry(
        label="Z step (µm)",
        physics="Distance the focus moves between planes. A widefield image changes along Z only up to "
        "a finest axial detail; the axial Nyquist step λ / (2 (n − √(n² − NA²))) samples it fully.",
        image="Smaller steps give more planes and a smoother side view; larger steps skip what lies "
        "between the planes.",
        trade_offs="Steps above the Nyquist step lose axial detail for good. Steps far below it cost "
        "light, bleaching and time without new information. High-NA objectives need much finer steps.",
    ),
    "zstack_mode": HelpEntry(
        label="Acquire as Z-stack",
        physics="On: Acquire moves the focus from bottom to top and records every channel at each plane. "
        "Widefield light passes through the whole sample at every plane, so earlier planes bleach the later ones.",
        image="After a stack, live view stops (the shutter closes) and the stack opens in the Results tab. "
        "Off: Acquire takes one frame at the current focus.",
        trade_offs="Check the cost table first. Live cells receive the light dose of every plane, even "
        "with photobleaching off.",
    ),
    "acquire": HelpEntry(
        label="Acquire",
        physics="Takes a real exposure with the current settings: one frame of every active channel, "
        "or the Z-stack or time-lapse if that mode is on. The line below says what it will record.",
        image="The result goes to the Results tab. After a frame, live view goes on. After a stack or "
        "a time-lapse, it stops.",
        trade_offs="Every acquisition costs light, like live viewing: it bleaches the dyes and doses "
        "live cells. With the shutter closed you record dark frames (camera noise only).",
    ),
    "acquire_cancel": HelpEntry(
        label="Cancel",
        physics="Stops the Z-stack or time-lapse being recorded; it shows only while one runs. As in "
        "acquisition software, the shutter closes at once.",
        image="A cancelled stack is not saved: with planes missing at the top it would look complete but is "
        "not. A stopped time-lapse keeps the frames recorded so far (shorter, but each frame is real).",
        trade_offs="The light the recorded frames gave the sample is not undone: the dyes stay bleached and "
        "live cells keep their dose.",
    ),
    "snapshot_download": HelpEntry(
        label="Download frame (.zip)",
        physics="Saves the chosen frame as one ZIP file: image.png as shown here, one 16-bit TIFF per "
        "channel with the raw camera values and the pixel size for Fiji, and the settings in "
        "metadata.json and metadata.csv.",
        image="Nothing changes on screen. The files hold exactly this frame, noise included.",
        trade_offs="Measure only in the TIFFs: the PNG is scaled by the display levels. Subtract the "
        "camera offset before you compare signals.",
    ),
    "show_all": HelpEntry(
        label="Show all",
        physics="Shows the advanced settings: sequential or simultaneous excitation, the condenser "
        "aperture and camera binning. Off, they keep sensible defaults.",
        image="No effect on the image by itself; the settings it reveals do change it.",
        trade_offs="Start with it off. A setting changed and then hidden still applies; a note says so.",
    ),
    "control_tabs": HelpEntry(
        label="Settings / Objective / Light / Camera / Z & time",
        physics="The controls, grouped in the order of an experiment: choose the sample, the lens, set "
        "up the light and the camera, then Acquire. Focus, shutter, light path and Acquire stay above the tabs.",
        image="Switching tabs changes nothing in the image; only the settings inside them do.",
        trade_offs="Settings in a hidden tab still apply. ← / → focus the sample after a tab click.",
    ),
    "view_tabs": HelpEntry(
        label="Live / Results",
        physics="Live shows what the camera sees now. Results keeps every frame, Z-stack and time-lapse you acquired, "
        "with the settings they were acquired with, and is where you download them.",
        image="Results never changes when you change the microscope: acquired data stay as acquired.",
        trade_offs="Only the 20 most recent acquisitions are kept (fewer for large stacks), and all are "
        "lost when the page reloads: download what you need.",
    ),
    "zstack_download": HelpEntry(
        label="Download Z-stack (.zip)",
        physics="Saves the stack as one ZIP file: the picture shown here, one 16-bit TIFF per channel "
        "with every plane in raw camera values, and the settings in metadata.json and metadata.csv. "
        "Fiji reads the X, Y and Z scale.",
        image="Nothing changes on screen. Fiji opens each TIFF as a Z-stack.",
        trade_offs="Check the Z step before you measure depths: if the immersion and the sample "
        "differ in refractive index, Fiji's Z distances are off (see z_step_in_sample_um).",
    ),
    "live_thumbnails": HelpEntry(
        label="Channel thumbnails",
        physics="Each channel's camera frame on its own, in grey, with that channel's display levels. "
        "Click one to show it alone in the large image. Click the color 'Merged' tile to see all "
        "channels again.",
        image="Grey on black shows a channel best: faint signal, clipped blacks and saturation are "
        "easier to judge than in the color overlay.",
        trade_offs="Check each channel alone before you acquire: in the merge a bright channel can "
        "hide a dim one. Only the display changes, never the recorded frames.",
    ),
    "results_thumbnails": HelpEntry(
        label="Channel thumbnails",
        physics="Each acquired channel on its own, in grey. Click one to show it alone in the large "
        "picture; a color \"Merged\" tile then appears first: click it for the merged color image.",
        image="Downloads save image.png as shown: one channel alone if you chose one. The raw TIFFs "
        "always hold every channel.",
        trade_offs="For a figure, show each channel alone in grey next to the merge: colors hide "
        "dim structures and are hard to read for color-blind readers.",
    ),
    "results_item": HelpEntry(
        label="Acquisition",
        physics="Chooses which acquired frame or Z-stack is shown, newest first. Each name lists specimen, "
        "objective, channels and, for a stack, the number of planes.",
        image="The picture, histogram and table below all describe the chosen acquisition.",
        trade_offs="Check the name before you download: the downloads save the acquisition chosen here.",
    ),
    "results_channel_on": HelpEntry(
        label="{channel}",
        physics="Shows or hides this channel's color in the merged picture. The recorded data stay as "
        "they are.",
        image="Hiding channels shows how the others overlap, e.g. whether green vesicles sit inside "
        "the blue nucleus or only near it. The grey thumbnails and the histogram keep every channel.",
        trade_offs="A merged picture can hide a weak channel under a bright one: look at each channel "
        "on its own before judging colocalization.",
    ),
    "results_view": HelpEntry(
        label="View",
        physics="Single plane: one focus position. Max intensity projection: each pixel's brightest "
        "value over all planes. XZ side view: the stack cut along one image row, with Z as focus "
        "travel.",
        image="The projection shows all sharp structures at once, but haze adds up in its background. "
        "The side view shows the haze directly. A dry lens in water shows depths ~31 % too short (oil: "
        "~36 % too long).",
        trade_offs="Use the planes to judge depth and to measure intensities: in a projection, two "
        "objects above each other look like one.",
    ),
    "results_xz_row": HelpEntry(
        label="XZ line (image row)",
        physics="Chooses the image row the side view cuts through, marked by the yellow line on the "
        "plane above. It starts at the row with the most signal.",
        image="In widefield a point looks stretched along Z: its blur spot is 3-4x longer than wide, "
        "more at low NA, with cones of haze above and below. Each plane is one band, as thick as the "
        "Z step.",
        trade_offs="Do not measure heights from the side view: the stretch is optics, not the "
        "specimen's shape. Coarse Z steps make it blocky and can skip small objects.",
    ),
    "zstack_plane": HelpEntry(
        label="Plane",
        physics="Chooses which plane of the recorded stack is shown. No light reaches the sample while "
        "you browse.",
        image="Planes above and below the cells show the widefield blur of out-of-focus light. The "
        "numbers below the image describe the plane shown.",
        trade_offs="Later planes can be dimmer because earlier ones bleached the sample.",
    ),
    "timelapse_mode": HelpEntry(
        label="Acquire as time-lapse",
        physics="On: Acquire records the same field again and again at the interval below, every "
        "channel at each time point, in real time. The light is on only during the exposures.",
        image="Each new frame appears in the live image. Afterwards live view stops and the series "
        "opens in Results, with a frame slider, a projection over time and a kymograph.",
        trade_offs="Check the cost table first: every frame bleaches and doses the cells, so frames × "
        "light is the budget. Live cells keep changing between frames.",
    ),
    "timelapse_interval_s": HelpEntry(
        label="Interval",
        physics="Time from the start of one frame to the next. As fast as possible: one frame right "
        "after the other.",
        image="Short intervals follow moving mRNAs from frame to frame. At long intervals they jump "
        "so far that you cannot tell which spot is which.",
        trade_offs="Match the interval to the speed of the biology: shorter only adds light. The "
        "browser computes ~3-4 frames per second, so short intervals record slower than real time. "
        "Each frame still shows the sample at its own time.",
    ),
    "timelapse_frames": HelpEntry(
        label="Frames",
        physics="How many time points to record. Duration = (frames - 1) x interval + one exposure.",
        image="More frames give a longer movie, each one a real exposure with its own noise.",
        trade_offs="Bleaching adds up over the frames: later frames are dimmer. With several channels "
        "each time point costs one frame per channel (at most 600 frames in all).",
    ),
    "timelapse_frame": HelpEntry(
        label="Frame",
        physics="Chooses which time point of the recorded series is shown; its time is in the caption. No "
        "light reaches the sample while you browse.",
        image="Replay the movie by dragging the slider, or click it and step with the ← / → keys. The "
        "numbers below describe the frame shown.",
        trade_offs="Follow single spots along their tracks. Later frames can be dimmer because earlier ones "
        "bleached the sample.",
    ),
    "results_series_view": HelpEntry(
        label="View",
        physics="Single frame: one time point. Tracks: each spot joined to the nearest spot in the "
        "next frame. Kymograph: the row under the yellow line through time, with time running down.",
        image="Track colors show time: blue at the start, yellow at the end. In a kymograph a still "
        "spot makes a vertical line and a moving spot a slanted one.",
        trade_offs="Treat tracks as approximate: a spot lost for one frame starts a new track, and "
        "close spots can swap. A kymograph shows only its own row.",
    ),
    "results_show_tracks": HelpEntry(
        label="Show tracks",
        physics="Draws the approximate tracks (spots found in every frame, joined to the nearest spot of the "
        "next frame) half transparent over the frame shown; one channel at a time.",
        image="Step through the frames with the slider or ← / →: each spot should move along its track, and "
        "the track's color where the spot sits matches the marker on the color bar.",
        trade_offs="Check the tracks against the data: a spot that leaves its track, or a track without a "
        "spot, shows a wrong link or a missed spot. Switch it off to see the data alone.",
    ),
    "results_kymograph_row": HelpEntry(
        label="Kymograph line (image row)",
        physics="Chooses the image row the kymograph follows through time, marked by the yellow line on the "
        "frame above. It starts at the row with the most signal.",
        image="Each frame is one band of the kymograph, the first at the top. The slope of a line is the "
        "spot's speed along the row.",
        trade_offs="Spots moving across the row cross it only briefly: a short dash, not a track. Short "
        "intervals give smooth lines; long ones break them into steps you cannot connect.",
    ),
    "timelapse_download": HelpEntry(
        label="Download time-lapse (.zip)",
        physics="Saves the chosen time-lapse as one ZIP file: the picture shown here, one 16-bit TIFF "
        "per channel with every frame in raw camera values, and the settings, frame times and dose in "
        "metadata.json and metadata.csv. Fiji reads the X, Y and time scale.",
        image="Nothing changes on screen. Fiji opens each TIFF as a time series.",
        trade_offs="Trust the frame times: they are sample times, correct even if the recording ran "
        "slower than real time. Large series take seconds to pack.",
    ),
}


# Messages shown while the simulator prepares something slow. Keys match
# VirtualMicroscope.pending_preparation(); "{objective}" and "{specimen}" are
# filled in by the app. (title, explanation)
# Shown while a quick preview is on screen and the exact optics are computed
# in the background ({title} and {explanation} come from WAIT_MESSAGES).
# Badge on the live image while it is a preview (U15): (text, tooltip). Always shown, like PREVIEW_NOTE,
# so a student focusing through a thick sample expects the sharper exact image instead of being surprised.
PREVIEW_BADGE: tuple[str, str] = (
    "Preview \u2013 exact image coming\u2026",
    "Simplified optics at half resolution while the exact image at this focus is computed. "
    "It replaces this one automatically; keep focusing if you like.",
)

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
    "depth": (
        "Focusing into the thick sample...",
        "Drawing the planes near the new focus in full detail. A widefield camera also collects "
        "the light of every plane above and below as haze; that part is already included.",
    ),
}


# Shown whatever the hints setting: on a real microscope you would feel and hear it.
FOCUS_WARNINGS: dict[str, str] = {
    "lens_touching": "Crunch! The objective is pressing against the coverslip and cannot move further "
    "({objective}, working distance {working_distance_mm:.2f} mm). On a real microscope this cracks "
    "the coverslip or scratches the front lens. Turn the coarse focus back down.",
}

# Warnings shown with the image when the immersion medium is wrong. Keys match
# aberrations.immersion_status(); "{na_eff}" and "{rms_waves}" are filled in.
# {liquid} and {lens}: words from IMMERSION_LIQUIDS for the objective's own medium, or for
# 'liquid_on_dry_lens' the liquid applied.
# P8 (user, 2026-12-30): the focus shift of a wrong medium is left out (aberrations.py item 3); say so.
IMMERSION_FOCUS_NOTE = ("On a real microscope the focal plane would also move, often by tens of µm; "
                        "here the focus stays where it was, so only the blur and the dimming remain.")
IMMERSION_WARNINGS: dict[str, str] = {
    "missing": "No {liquid} under this {lens} objective! Light steeper than the critical angle "
    "is lost (usable NA {na_eff:.2f}) and the rest suffers {rms_waves:.0f} waves of spherical "
    "aberration: the image is dim and blurred however you focus. Apply {liquid}. "
    + IMMERSION_FOCUS_NOTE,
    "wrong_liquid": "Wrong immersion liquid: this objective needs {liquid} (usable NA {na_eff:.2f}, "
    "{rms_waves:.0f} waves of spherical aberration). Use the medium written on the objective. "
    + IMMERSION_FOCUS_NOTE,
    "liquid_on_dry_lens": "This dry objective dips into the immersion liquid: {rms_waves:.1f} waves "
    "of spherical aberration blur the image, and {liquid} on a dry lens must be cleaned off. "
    "Remove the drop (choose 'None') when using dry objectives. " + IMMERSION_FOCUS_NOTE,
}
# Design medium of an immersion objective (presets.IMMERSION_MEDIA name) -> (liquid, lens) words.
IMMERSION_LIQUIDS: dict[str, tuple[str, str]] = {
    "Immersion oil": ("immersion oil", "oil"),
    "Water": ("water", "water-immersion"),
}


DEPTH_DETAIL_NOTE = (
    "**Simplified deep image:** focusing this deep spreads each point's light along the optical axis "
    "(spherical aberration). To fit the browser's memory, the planes furthest along that smear show their "
    "blur but not their faintest fine detail (up to {contrast_percent:.1f} % contrast). Show fewer colors "
    "at once to keep all of it."
)

MEMORY_HEAVY_NOTE = (
    "**Browser memory nearly full:** this tab has used almost all the memory a browser gives one page, "
    "and it never gives memory back, not even in a lighter view. Download the results you want to keep "
    "(Results tab), then reload the page to start fresh. Until then, more colors or a higher "
    "magnification may crash the tab."
)


# Notes on single specimens, shown under the specimen menu while didactic hints are on.
# Keys are specimen names (microscope.SPECIMEN_FACTORIES).
SPECIMEN_NOTES: dict[str, str] = {
    "Live cells, single mRNAs (MS2 reporter, MCP-GFP)": (
        "**Live U2OS cells** with a reporter mRNA carrying 24 MS2 stem-loops, each bound by two **MCP-GFP**: "
        "~34 GFPs per mRNA, a diffraction-limited spot. Free MCP-GFP (with an NLS) gives the nucleus a dim "
        "glow. **Transcription sites** burst on and off; mRNAs leave the nucleus and wander the cytoplasm "
        "(~0.1 µm²/s), some held still for a while. **Single molecules need far more light** than the start "
        "values (try ~1 mW, 50 ms; on the spinning disk tens of mW), which bleaches and harms faster. Long "
        "exposures smear moving spots, short ones are noisy; each spot bleaches in steps. The live view "
        "here shows ~3-4 frames/s; a real camera at 20 ms takes 50."
    ),
    "C. elegans, live adult (muscle GFP, nuclear mCherry)": (
        "**Live worm, ~50 µm thick.** Levamisole paralyses it (its muscles contract), so it lies still on an "
        "agarose pad without fixation; the coverslip flattens it a little, so more of the muscle next to the "
        "glass is in focus at once. **GFP** (*myo-3* promoter) fills four muscle bands just under the "
        "cuticle: sharp near the top and bottom surface, while the bands of the far side add haze. "
        "**mCherry** marks all 959 somatic nuclei. **Gut granules autofluoresce** in several channels: "
        "brightest with 405 nm, clear with 488 nm, faint in red. Everything in the DAPI channel is "
        "autofluorescence (this worm carries no blue dye), so a spot in several channels is not co-localization."
    ),
    "Zebrafish embryo, 48 hpf (vessel GFP, muscle mCherry)": (
        "**Live embryo, ~3 mm long and ~160 µm thick,** in low-melt agarose with tricaine; PTU keeps it free "
        "of pigment. At 10x one field shows a tenth of it: move the stage. **GFP** (*fli1a*) lines the vessels: "
        "hollow tubes, two bright walls in focus; the left and right intersegmental vessels lie ~35 µm apart in "
        "depth. **mCherry** fills the fast-muscle fibres of each chevron-shaped somite. The **yolk autofluoresces** strongly with "
        "405 and 488 nm and still faintly with 561 nm: its haze covers whatever lies near it. The 63x oil "
        "lens reaches only ~105 µm deep (0.14 mm working distance; in water the focus moves ~0.74 µm per "
        "µm), and deep down its image blurs: compare the 40x/1.2 water lens."
    ),
    "Arabidopsis cotyledon, live (membrane GFP, nuclear mCherry)": (
        "**Live seedling leaf, ~110 µm thick,** in water under a coverslip, top side down. Jigsaw-shaped "
        "**epidermis** cells with **stomata**, then columnar palisade and round spongy cells. **GFP** marks the "
        "plasma membranes (two touching membranes look brighter), **mCherry** histones: zoom in to see bright "
        "chromocenters and a dark nucleolus. **Chlorophyll** in lens-shaped chloroplasts glows deep red "
        "with every laser (it bleeds into the mCherry channel) and blurs deep layers into haze. **Cell walls** "
        "autofluoresce blue with 405 nm. The epidermis holds few chloroplasts (guard cells only): the "
        "chloroplasts start in the palisade below."
    ),
}


# Under the live image when no excitation light reaches the sample (always shown: on a real
# microscope you would see at once that the sample is not lit). Placeholders filled by the app.
NO_EXCITATION_NOTES = {
    "blocked": "**No light reaches the sample:** the {lines} laser light cannot pass the excitation filter "
    "of the **{cube}** cube ({bands}). The camera records only its read noise, which auto contrast "
    "stretches into a grain that can look like a sample. Switch on {suggestion}, or choose a cube "
    "that passes your laser line.",
    "no_laser": "**No laser line is switched on:** no light reaches the sample. The camera records only "
    "its read noise, which auto contrast stretches into a grain that can look like a sample. Switch on "
    "{suggestion} for the **{cube}** cube.",
    "blocked_led": "**No light reaches the sample:** the {lines} LED light cannot pass the excitation "
    "filter of the **{cube}** cube ({bands}). The camera records only its read noise, which auto "
    "contrast stretches into a grain that can look like a sample. Switch on {suggestion} instead.",
    "no_led": "**No LED is switched on:** no light reaches the sample. The camera records only its read "
    "noise, which auto contrast stretches into a grain that can look like a sample. Switch on "
    "{suggestion} for the **{cube}** cube.",
}
# Light tab of the LED microscope: its one cube, and why its channels are always sequential.
FIXED_CUBE_NOTE = (
    "**Filter cube: {cube}**, the only cube of this microscope. It passes four LED colors and four "
    "emission bands at once, so you choose the color by switching LEDs, not cubes."
)
LED_SEQUENTIAL_NOTE = (
    "**Channels: sequential, by switching LEDs** (~10 ms each, no cube turret). Simultaneous excitation "
    "is not possible here: without an emission filter wheel, every lit dye would land in the same frame."
)


SHUTTER_CLOSED_NOTE = (
    "**Shutter closed:** no light reaches the sample, so nothing bleaches and the camera shows only "
    "its dark noise. Open the shutter to see the sample again."
)


# Z-stacks. Shown below the image while a recorded stack is displayed; placeholders
# are filled by the app.
RESULTS_EMPTY_NOTE = (
    "Nothing acquired yet. Set up the microscope and press **Acquire** (above the control tabs): a "
    "frame, a Z-stack (**Acquire as Z-stack**) or a time-lapse (**Acquire as time-lapse**) appears here to "
    "inspect and download."
)
RESULTS_NOTE = (
    "Recorded in **{duration_s:.1f} s** of microscope time *(computed in {compute_s:.1f} s on this "
    "computer)*. Live view stopped after recording: open the shutter on the Live tab to continue."
)
# Results tab, a time-lapse; {slower}: TIMELAPSE_SLOWER_NOTE when the recording took longer than real time.
RESULTS_TIMELAPSE_NOTE = (
    "**{frames} frames** over **{duration}** of sample time, one every {interval}; recorded in {wall}.{slower} "
    "Live view stopped after recording: open the shutter on the Live tab to continue."
)
# Under the Tracks picture of a time-lapse (T1c): how approximate the tracks are.
TRACKS_NOTE = (
    "**Tracks are approximate:** spots are found in each frame and joined to the nearest spot in the next "
    "frame (at most {max_jump_um:g} µm away); tracks shorter than {min_frames} frames are not drawn. A spot "
    "lost for even one frame (too dim, bleached, out of focus) starts a new track, and close or crossing "
    "spots can swap. Longer intervals or weaker light break the tracks. Tracking software (e.g. TrackMate "
    "in Fiji) links more carefully."
)
TRACKS_NONE_NOTE = ("**No tracks found:** no spots stayed visible for {min_frames} frames in a row. Tracks need "
                    "small bright spots (e.g. single mRNAs) and enough light per frame.")
TRACKS_MERGE_NOTE = "Tracks are drawn for one channel at a time: click a channel's thumbnail to see its tracks."
TIMELAPSE_SLOWER_NOTE = (" *The browser was slower than the interval, so the recording took longer than real "
                         "time; each frame still shows the sample at its own time.*")
# Results tab, a single frame (live view went on after it).
RESULTS_FRAME_NOTE = (
    "One exposure of **{duration_s:.2f} s** at focus {focus_um:+.2f} µm, acquired at {time}. "
    "Measure in the downloaded TIFFs, not in the picture."
)
# Results tab, when an acquisition removed older ones to stay within presets.RESULTS_KEPT / RESULTS_MEMORY_MB.
RESULTS_MEMORY_NOTE = (
    "*To save browser memory, the {count} oldest acquisition(s) were removed: the Results tab keeps at "
    "most {kept} acquisitions and {budget_mb:.0f} MB (0.5 MB per frame).*"
)
# The line under the Acquire button: what a click will record now (filled in by the app), or why it
# cannot. Always shown, also with hints off: students must know what they are about to record.
ACQUIRE_PLAN: dict[str, str] = {
    "frame": "Acquire takes **one frame**: {channels} ({time_s:.2f} s).",
    "zstack": "Acquire records a **Z-stack**: {planes} planes x {channels} ({time_s:.1f} s).",
    "dark": " **Shutter closed:** dark frames only (camera noise).",
    "no_channel": "Switch on at least one channel to acquire.",
    "zstack_not_set": "Acquire as Z-stack is on: set the bottom and top of the stack first (Z & time tab).",
    "zstack_refused": "This Z-stack cannot be recorded: see the Z & time tab.",
    "timelapse": "Acquire records a **time-lapse**: {frames} frames x {channels}, one every {interval} "
    "(**{duration}** in real time).",
    "timelapse_refused": "This time-lapse cannot be recorded: see the Z & time tab.",
    "both_modes": "**Acquire as Z-stack and Acquire as time-lapse are both on:** switch one off.",
    "recording_timelapse": "**Recording the time-lapse:** frame {done} of {total}{next}{left}. The live image "
    "shows each new frame.",
    "next_frame": ", next in {time_s:.0f} s",
    "time_left_long": ", about {duration} left",
    "stopped": "**Time-lapse stopped** after {done} of {total} frames: those are in the Results tab.",
    "stopped_empty": "**Time-lapse cancelled** before its first frame: nothing was saved.",
    "saved_frame": "Frame {number} is in the Results tab.",
    "recording": "**Recording the Z-stack:** plane {done} of {total}{left}. The live image waits until it is done.",
    "computing": "**Recording the Z-stack:** computing the images of planes {first} to {last} of {total} together, "
    "{percent:.0f} % done{left}. The live image waits until it is done.",
    "time_left": ", about {time_s:.0f} s left",
    "cancelled": "**Z-stack cancelled** after {done} of {total} planes: nothing was saved. The light those planes "
    "gave the sample stays (bleaching, dose).",
    "busy": "**A Z-stack or time-lapse is still being recorded:** wait for it, or press Cancel.",
    "refused": "**Nothing was acquired:** see the reason above.",
}
# Under the live image when the manual display range turns most of a frame into one flat color.
DISPLAY_CLIPPED_NOTE = (
    "**{frame}: most of the image is shown {color}** because it lies {side} the display range "
    "(Black / white). The camera data are fine. Press **Set from image** or choose **Auto contrast**."
)
DISPLAY_CLIPPED_SIDES = {"white": "above", "black": "below"}
# Display panel, photobleaching on and display Manual: why the display range changed by itself.
DISPLAY_BLEACHING_NOTE = ("*Photobleaching is on, so the display range is **Manual**: fixed levels show the "
                          "fading (Auto contrast would re-brighten it).*")
# Control panel, Show all off: an advanced setting that still differs from its default.
HIDDEN_SETTING_NOTE = "*{label}: **{value}** (changed earlier; turn on **Show all** in Settings to change it).*"
# Control panel: why a control is greyed out. Shown under the control (always, also with hints off:
# a control that cannot be used needs a reason), only where the constraint itself teaches something.
GREYED_OUT_REASONS: dict[str, str] = {
    "immersion": "This lens works {working_distance_mm:g} mm above the coverslip: no drop bridges that gap, "
    "so it always images through air.",
    "dic_bias_nm": "Needs the DIC turret position: without the Nomarski prisms there is no beam shear to bias.",
    "illumination": "Transmitted light (brightfield, phase contrast, DIC) is not available for this "
    "specimen: the simulator does not model how its thick tissue or gel bends the lamp beam that shines "
    "through it. Use fluorescence here; transmitted light works with the cells, beads and microspheres.",
}
# The same on the spinning disk, where the reason is the stand, not the specimen (keys: control ids).
DISK_GREYED_OUT_REASONS: dict[str, str] = {
    "illumination": "The spinning disk works with fluorescence only here: the simulator has no "
    "transmitted-light path on this stand. Brightfield, phase contrast and DIC are on the two widefield "
    "microscopes.",
}
# The same on the point-scanning confocal (keys: control ids): no lamp path, and a scan has no exposure
# time or camera binning (scan.py: its frame time comes from the dwell and averaging).
LSCM_GREYED_OUT_REASONS: dict[str, str] = {
    "illumination": "The point-scanning confocal works with fluorescence only here: the simulator has no "
    "transmitted-light detector on this stand. Brightfield, phase contrast and DIC are on the two widefield "
    "microscopes.",
    "exposure_ms": "A point scanner has no exposure time: each pixel gets the pixel dwell (Detector tab), and "
    "the frame takes the frame time shown there.",
    "channel_exposure_ms": "Set by the scan: every channel takes one frame time (pixel dwell and averaging, "
    "Detector tab).",
    "binning": "A point scanner records each pixel on its own: no camera, no binning. The scan zoom (Show "
    "all) sets how much of the sample each pixel covers.",
    "detector_gain_v": "Photon counting counts each detected photon once: the gain only has to make the pulses "
    "big enough to count, so it no longer changes the image.",
    "detector_offset_percent": "Photon counting records whole counts from zero: no offset is needed.",
}
# Light tab, point scan: the student's pinhole as a physical size and in Airy units per detected color.
# `sizes`: "28.7 µm (GFP window)", joined; each channel's pinhole is set in AU at its own window.
SCAN_PINHOLE_READOUT = "Pinhole **{pinhole}** = {sizes} with the {objective} (1 AU = 1.22 λ / NA at the window)."
# Detector tab, point scan: the frame time of the scan (always shown).
FRAME_TIME_READOUT = (
    "Frame time **{frame_s:.2f} s** ({fps:.1f} frames/s): 512 x 512 pixels at {dwell_us:g} µs, {averaging}x "
    "averaged, scanned {direction}; the laser is on {duty_percent:.0f} % of the time.")
SCAN_DIRECTIONS = {False: "one way", True: "both ways"}
# Detector tab, point scan: the pixel at the sample against the Nyquist pixel lambda / (4 NA) at the channel's
# detection window (optics.lateral_nyquist_pixel_nm); `verdict` from SCAN_SAMPLING.
SCAN_PIXEL_READOUT = (
    "Pixel at the sample **{pixel_nm:.0f} nm**, field {field_um:.0f} µm (zoom {zoom:g}x). The {objective} "
    "needs pixels of at most {nyquist_nm:.0f} nm for {window_nm:.0f} nm light (Nyquist): {verdict}.")
# Details, "Pixel against Nyquist" row (U8): the binned pixel at the sample against each dye's Nyquist pixel
# lambda / (4 NA) (microscope.ResolutionFacts.verdict); {ratio}: pixel / Nyquist (under) or Nyquist / pixel (over).
PIXEL_SAMPLING: dict[str, str] = {
    "under": "{ratio:.1f}x too coarse: finer detail is lost",
    "good": "fine enough",
    "over": "{ratio:.1f}x finer than needed: no more detail",
}
SCAN_SAMPLING = {
    "under": "the pixels are too coarse for the finest detail; zoom in",
    "good": "fine enough",
    "over": "finer than needed: no extra detail, but zoom² more light per area and a smaller field",
}
# Detector tab, point scan in photon counting (instead of DETECTOR_FACTS): `max_counts` per pixel and scan.
COUNTING_FACTS = (
    "**{name}** detector, **photon counting**: up to {qe_percent:.0f} % of the photons at its best color; each "
    "detected photon adds 1 count ({bits}-bit, 0 - {max_adu:,}). After each count the counter is blind for "
    "{dead_ns:g} ns, so at {dwell_us:g} µs it saturates near {max_counts:.0f} counts per scan.")
# Detector tab, point scan: what the chosen detector is (always shown).
DETECTOR_FACTS = (
    "**{name}** detector: up to {qe_percent:.0f} % of the photons at its best color, {bits}-bit (0 - {max_adu:,} "
    "grey levels), about {adu_per_e:.2g} grey levels per photoelectron at this gain.")
# Light tab, point scan: shown when the focused spot's k tau exceeds 0.1 (~10 % of a dye's molecules excited);
# `percent`: the excited fraction k tau / (1 + k tau) at the spot centre.
SATURATION_NOTE = (
    "**The laser spot is very intense:** at its centre {dye} molecules are excited {percent:.0f} % of the "
    "time. The dye saturates: the spot's bright core flattens, so the signal grows less than the power and "
    "the spot widens (resolution is lost), while the extra light still harms living cells. Lower the power "
    "and use a longer dwell or averaging instead.")
SATURATION_NOTE_FRACTION = 0.1
# Light tab, spinning disk: the fixed pinhole in Airy units for this lens and each detected color
# (`sizes`: "1.7 AU at 525 nm", joined), always shown: it is the lesson an adjustable pinhole hides.
PINHOLE_READOUT = "Pinhole {pinhole_um:g} µm on the disk = **{sizes}** with the {objective}."
# Camera tab: what the chosen microscope's camera is, always shown. Without Show all, a pointer to its
# settings. "qe_curve": a camera whose QE depends on the color (presets.Camera.qe_curve).
CAMERA_FACTS = {
    "one_qe": "**{name}** camera, {mode}: {pixel_um:g} µm pixels, {bits}-bit (0 - {max_adu:,} grey levels), "
    "{gain:g} e⁻ per grey level (above the {offset}-level offset the range holds ~{range_e:,.0f} e⁻), read noise {read_noise_e:g} e⁻ per pixel; "
    "detects {qe_percent:.0f} % of the photons that reach it. Typical datasheet values.",
    "qe_curve": "**{name}** camera: {pixel_um:g} µm pixels, {bits}-bit (0 - {max_adu:,} grey levels), "
    "{gain:g} e⁻ per grey level, read noise {read_noise_e:g} e⁻ per pixel. It detects up to {qe_percent:.0f} % "
    "of the photons (green-orange), fewer in blue and far red: DAPI and Cy5 look dimmer than on the "
    "teaching camera. Typical datasheet values, not measured on the lab's camera (photon transfer curve).",
}
CAMERA_SHOW_ALL_NOTE = "*Gain mode and binning: turn on **Show all** in Settings.*"
# Under a maximum intensity projection of a transmitted-light stack.
TRANSMITTED_PROJECTION_NOTE = (
    "**A projection does not suit transmitted light.** Transparent cells are seen as small brighter and "
    "darker changes of a bright background, which differ from plane to plane. Taking the brightest value of "
    "every pixel keeps the bright fringes of out-of-focus planes and the noise peaks, and drops the dark "
    "in-focus detail: a washed-out image. Look at single planes (or the XZ side view) instead."
)
# Warnings under the Z-stack cost table. "shutter_closed", "lens_contact", "too_many_frames" and
# "frame_limit" are always shown; the sampling warnings follow the didactic-hints switch.
ZSTACK_WARNINGS: dict[str, str] = {
    "not_set": "Focus to the bottom and the top of your sample and press **Set bottom** and **Set top**.",
    "mode_off": "**Acquire as Z-stack** is off: Acquire takes a single frame. Turn it on to record this stack.",
    "shutter_closed": "**Shutter closed: the stack will contain dark frames only** (camera noise, no "
    "light on the sample). Open the shutter to record the specimen.",
    "no_channel": "Switch on at least one channel.",
    "lens_contact": "**The stack would drive the objective into the coverslip.** Lower the top of the stack.",
    "too_many_frames": "**{frames} frames:** more than {limit} frames can take a while to compute in "
    "the browser (up to a minute on a slow computer). Use fewer planes (larger step, shorter range) "
    "or fewer channels.",
    "frame_limit": "**{frames} frames: too many to record** (at most {limit} in the browser). Use a "
    "larger step, a shorter range or fewer channels.",
    "undersampled": "**Step {step_um:.2f} µm is larger than the Nyquist step ({nyquist_um:.2f} µm):** detail "
    "between the planes is lost and cannot be recovered later.",
    "oversampled": "**Step {step_um:.2f} µm is much finer than needed** (Nyquist step {nyquist_um:.2f} µm): more "
    "planes, light and bleaching without more information.",
}
# The planned stack's row for the simulator's own computing time (issue #153; shown from
# zstack.COMPUTE_SHOWN_S): not part of the microscope's time above it.
ZSTACK_COMPUTE_ROW = "| Computing (the simulator, not the microscope) | about **{duration}** on this computer |"
# The planned stack's "Z step" row (issue #152): the chosen step against the axial Nyquist step;
# {ratio}: step / Nyquist (coarse) or Nyquist / step (fine).
ZSTEP_VERDICTS: dict[str, str] = {
    "coarse": "{ratio:.1f}x coarser than the Nyquist step: axial detail is lost",
    "fine": "{ratio:.1f}x finer than needed: more light for no more detail",
    "ok": "within the Nyquist step",
}
# Warnings under the time-lapse cost table. "shutter_closed", "frame_limit", "too_many_frames" and "long"
# are always shown; "streaming" and "slower" follow the didactic-hints switch.
TIMELAPSE_WARNINGS: dict[str, str] = {
    "mode_off": "**Acquire as time-lapse** is off: Acquire takes a single frame. Turn it on to record this series.",
    "no_channel": "Switch on at least one channel.",
    "shutter_closed": "**Shutter closed: the time-lapse will contain dark frames only** (camera noise, no "
    "light on the sample). Open the shutter to record the specimen.",
    "frame_limit": "**{frames} frames: too many to record** (at most {limit} in the browser). Use fewer "
    "frames or fewer channels.",
    "too_many_frames": "**{frames} frames:** more than {limit} frames take a lot of browser memory. Use fewer "
    "frames or fewer channels.",
    "long": "**This time-lapse takes {duration} in real time.** Keep this page open and the computer awake "
    "until it is done.",
    "streaming": "**As fast as possible:** one image every {cycle_s:.2f} s (the exposures of all channels), "
    "with no pause in between.",
    "slower": "**Shorter than the browser can keep up with** (~3-4 frames per second): the recording takes "
    "longer than real time, but each frame shows the sample at its own time.",
}


# Phototoxicity notes below the image for live cells (follow the didactic-hints switch:
# with hints off, students must recognize damaged cells in the image). Placeholders
# are filled from microscope.PhototoxicityStatus.
PHOTOTOXICITY_WARNING_LEAD_S = 120.0  # warn when cells in view are this close to damage
PHOTOTOXICITY_WARNINGS: dict[str, str] = {
    "soon": "**The light is harming these live cells.** At these settings the most exposed cell in view "
    "reaches a damaging light dose in **~{seconds:.0f} s**; {onset} over the "
    "following minute, even with the shutter closed. Lower the laser power, prefer longer wavelengths "
    "(per joule, 405 nm is ~40x more harmful than 488 nm), find and focus at lower magnification, and "
    "close the shutter while you think.",
    "damaged": "**Light damage:** {fragmenting} of {cells} cells in view {sign}{blebbing}. The imaging light did this (dose up to {dose:,.0f} J/cm², 488 nm equivalent), and it is "
    "permanent: these cells no longer behave normally, so data from them would be wrong. Move to a "
    "fresh area and image more gently.",
    "blebbing": ", and {blebbing} are blebbing (membrane bulges at the edge)",
    # {onset} and {sign}: cells with labelled mitochondria show the first sign; the others (the mRNA
    # cells) only hear that they are damaged.
    "onset": "its mitochondria then fragment",
    "sign": "have fragmenting mitochondria",
    "onset_unlabelled": "the damage then develops",
    "sign_unlabelled": "are light-damaged",
    # Added to either warning while the photobleaching switch is off (issue #151): the switch only
    # stops the dye fading; living cells still receive the light.
    "bleaching_off": " *Photobleaching is switched off, but light damage is simulated anyway: the switch "
    "only stops the dyes fading, living cells still receive the light.*",
}


# Start-up screen (scripts/boot_screen.html): one tip every ~7 s, in random order, while the
# browser loads Python (~30 s). One sentence each, under 120 characters (tests/test_web_build.py).
# The first item names the small picture shown with the tip (an icon of the boot screen).
STARTUP_TIPS: tuple[tuple[str, str], ...] = (
    ("stage", "Drag the camera image with the mouse to move the stage across the sample."),
    ("focus", "The left and right arrow keys turn the fine focus; hold Shift for the coarse focus."),
    ("hint", "Hover over any control to read what it does physically and what it costs."),
    ("objective", "A higher NA gives a sharper, brighter image, but a thinner slice of the sample in focus."),
    ("objective", "Oil objectives need a drop of immersion oil: without it the image is dim and blurred."),
    ("light", "More laser power gives a cleaner image, but bleaches the dyes and harms living cells faster."),
    ("camera", "Watch the histogram: pixels at the top of the range are saturated and their information is lost."),
    ("camera", "A longer exposure collects more photons: less noise, but slower imaging and more bleaching."),
    ("light", "Find and focus your sample at low magnification and low light, then zoom in."),
    ("camera", "2 x 2 binning adds four pixels into one: four times the signal, half the resolution."),
    ("light", "Close the shutter while you think: light that is not needed only bleaches the sample."),
    ("focus", "A Z-stack records the sample plane by plane: finer steps cost more time and more light."),
)
