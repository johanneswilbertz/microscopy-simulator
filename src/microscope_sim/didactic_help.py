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
        physics="Fixed cells: DAPI nuclei, EGFP vesicles, mCherry cytoplasm. Live cells: Hoechst, EGFP, mCherry "
        "mitochondria. Cytoskeleton: DAPI, Alexa 488 actin, Alexa 647 tubulin (Cy5 cube). Beads carry all dyes; "
        "the bead block: one-color beads in 100 µm gel. Worm, zebrafish, leaf: live. "
        "Microspheres: unstained.",
        image="Beads and fibres look as wide as the PSF: ~0.2 µm at NA 1.4, ~1 µm at NA 0.3. Thick samples add haze "
        "from every depth, and blur deeper down when the immersion differs from the sample (oil lens in "
        "water); a mountant hides silica spheres.",
        trade_offs="Two fibres closer than ~λ/2NA merge: use high NA and fine pixels. "
        "Light harms live cells: use as little as the image allows. New slides start at "
        "the coverslip.",
    ),
    "microscope": HelpEntry(
        label="Microscope",
        physics="Which microscope you sit at; all have the same lenses. Teaching: lasers, cubes, camera. LED "
        "widefield: LEDs, one quad-band cube. Spinning disk (CSU-W1 type): the lasers through a disk of "
        "pinholes onto the camera. Point-scanning confocal: one laser spot scans the field; a pinhole and a "
        "PMT detector record each pixel.",
        image="Sample, lens, stage and focus stay: you compare the same spot. The confocals remove most "
        "out-of-focus haze; LED, disk and scan light is even.",
        trade_offs="The disk needs more laser power and sections well only at high NA. The point scan "
        "takes ~0.4 s per frame and lets you choose the pinhole.",
    ),
    "pinhole_readout": HelpEntry(
        label="Pinhole size",
        physics="The disk's pinholes are 50 µm wide; the lens shrinks them onto the sample. In Airy units "
        "(1 AU = 1.22 λ / NA, the size of a point's image) the same pinhole is a different size with every "
        "lens and color.",
        image="Near 1 AU (100x) the pinhole passes the focus and blocks the haze: thin optical sections. At "
        "about 2.3 AU (10x, 40x water) far more haze passes.",
        trade_offs="A confocal mainly improves axial resolution and contrast, hardly lateral sharpness. In "
        "thick, dense samples light from the neighbouring pinholes brings some haze back (crosstalk).",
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
        physics="Magnification (M) sets how large the sample appears on the camera; numerical "
        "aperture (NA = n sin θ) sets the cone of light collected and the resolution, ~0.61 λ/NA.",
        image="Higher NA gives sharper detail, a thinner in-focus layer and much more collected light. "
        "Higher M shows a smaller field of view with finer pixels.",
        trade_offs="At the same laser power, a higher-M objective concentrates the light on a smaller "
        "area (M²): brighter, but more bleaching. Oil objectives (NA > 1) need immersion oil. "
        "'Ph' lenses carry a phase ring for phase contrast; it costs ~3-9 % of fluorescence light.",
    ),
    "immersion": HelpEntry(
        label="Immersion medium",
        physics="The liquid placed between coverslip and lens. Oil (n = 1.52) matches the glass, so "
        "steep light rays pass straight into an oil objective; an NA above 1.0 only exists with oil "
        "or water. Long-distance dry lenses (10x) never touch the drop.",
        image="Right medium: sharp and bright. Oil objective without oil: steep rays are totally "
        "reflected at the glass (usable NA <= 1.0) and the rest is badly aberrated - a dim, "
        "mushy blur that no focusing can fix.",
        trade_offs="Apply oil before swinging in an oil lens. A dry 40x turned into the oil gets oil "
        "on its front lens and blurs - clean it (choose 'None'). The 40x/1.2 water lens needs water: "
        "in watery samples it stays sharp deep down, while an oil lens blurs with depth.",
    ),
    "focus_drive": HelpEntry(
        label="Focus",
        physics="Both knobs move the objective on one drive: coarse in big steps, fine in small ones "
        "(drag or scroll; anywhere, Left/Right arrow = fine, Shift + arrow = coarse); up moves the lens "
        "closer. The readout is lens travel, not depth: in watery samples the focus moves ~1.46 µm per "
        "µm of travel with the dry 40x (refraction pushes it deeper), ~1.0 with the water 40x, ~0.74 "
        "with oil. Details shows the depth.",
        image="The focal plane is sharp; other planes add haze. Far from focus only an even glow remains.",
        trade_offs="Find the sample at 10x first (in-focus layer ~8 µm; 63x: ~0.5 µm); touch up the fine "
        "focus after switching objectives. The 63x (working distance 0.14 mm) can hit the coverslip: "
        "watch the 'Lens-coverslip gap'.",
    ),
    "illumination": HelpEntry(
        label="Illumination",
        physics="Fluorescence: lasers excite the dyes and only their emitted light is imaged. Transmitted "
        "light: a lamp shines through the sample via the condenser (green filter, 550 nm); the "
        "condenser turret selects brightfield, phase contrast or DIC.",
        image="Unstained cells and beads absorb almost no light: in brightfield they show up only through "
        "how they bend and delay it. In perfect focus they nearly vanish; slightly defocused they "
        "appear with bright or dark rims.",
        trade_offs="Brightfield needs no stain and the dim lamp light is harmless (no bleaching), but "
        "transparent cells give little contrast. Beginners close the condenser to see them - "
        "that costs resolution (see 'Condenser aperture').",
    ),
    "condenser": HelpEntry(
        label="Condenser turret",
        physics="Brightfield: an open aperture. Ph1 / Ph2 / Ph3: an annulus that the phase objective's ring "
        "dims and shifts by a quarter wave. DIC: prisms split polarized light into two beams a "
        "fraction of a micron apart, which the analyzer recombines.",
        image="Phase (matching Ph number): cells dark on grey with bright halos. DIC: cells look like "
        "reliefs lit from one side, sharp and halo-free, with a thin in-focus layer.",
        trade_offs="A wrong annulus misses the ring: the phase effect is gone. DIC only shows changes along "
        "one diagonal (edges along the other one fade), loses much light in the polarizers, and its "
        "relief is not a real height map.",
    ),
    "dic_bias_nm": HelpEntry(
        label="DIC bias (nm), 0 = darkest",
        physics="Path difference between the two DIC beams, set by sliding the objective prism (or a "
        "de Senarmont compensator). 0 = crossed polarizers: the two beams cancel on the background.",
        image="0: dark background, edges glow on both sides. Small bias (~50-80 nm): grey background, "
        "strongest 3D shadow-cast look. Large bias: bright and flat. The sign swaps the lit and "
        "shadowed side of every cell.",
        trade_offs="Near zero the relief is strongest but the image is very dark (more lamp or exposure, "
        "more noise). The shadows come from the bias, not from real light direction or height.",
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
        physics="The condenser aperture diaphragm sets the cone of illumination angles (NA_c). "
        "Resolution limit ~ lambda / (NA_objective + NA_condenser).",
        image="Closed (small NA_c): more contrast and a deeper in-focus layer, transparent cells stand "
        "out, with halos and fringes around edges. Open: finer detail but faint, washed-out contrast.",
        trade_offs="Brightfield: about 70-80 % of the objective NA; closing it fully trades resolution "
        "for contrast - a classic beginner habit. Phase contrast: open it fully, or it cuts off the "
        "annulus. DIC: open it wide (70-90 % of the objective NA) for the thinnest in-focus layer.",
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
        physics="Switches the LEDs on or off. Each LED emits a band ~15-35 nm wide; the filter cube passes "
        "only the parts inside its excitation bands (set 90 HE: 385, 470, 567 and 625 nm get through, "
        "420, 520 and 590 nm are mostly blocked).",
        image="LED light fills the field evenly (only ~10 % dimmer at the corners). One LED lights its "
        "own dye but also, weakly, its neighbors, which the quad-band cube passes to the camera.",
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
        physics="Adds a transmitted-light frame (brightfield, phase contrast or DIC, as set by the turret "
        "below) to each multi-channel image, taken through an empty filter position.",
        image="Shows the cells' outlines in grey under the fluorescence, so stains can be placed in their cells.",
        trade_offs="Costs a light-path change per image; with DIC also an analyzer move (it would dim "
        "fluorescence by ~60 % if left in), during which lasers in simultaneous mode stay on. The lamp "
        "itself does not bleach. A Ph objective dims fluorescence a little.",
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
        physics="One way: each line is recorded left to right, then the mirror flies back with the laser "
        "blanked. Both ways: the next line is recorded on the way back, so only a short turn is lost.",
        image="The same image (each pixel still gets one dwell) up to twice as fast at short dwell times; "
        "little gain at long dwell, where the return is a small part of each line.",
        trade_offs="A real scanner must match the two directions to a fraction of a pixel (the phase), or "
        "lines zigzag; the simulator assumes it is calibrated. More frames per second, more light per second.",
    ),
    "photon_counting": HelpEntry(
        label="Detection mode",
        physics="Analog: the detector's amplified current is averaged into grey levels. Photon counting: each "
        "photoelectron's pulse is counted once, so a grey level is one detected photon.",
        image="Counting removes the gain's extra noise and the offset: the cleanest images of dim samples, "
        "with exact photon numbers. Bright pixels fall short: after each pulse the counter is blind for a "
        "few ns, so it saturates at a few hundred counts per µs of dwell.",
        trade_offs="Use counting for dim samples, analog for bright ones. Gain and offset do not apply. With "
        "averaging the counts add up instead of being averaged.",
    ),
    "shutter": HelpEntry(
        label="Shutter",
        physics="Opens or closes the excitation light path. Open (live): the lasers or LEDs light the "
        "sample continuously while the camera streams images. Closed: no light reaches the sample.",
        image="With the shutter closed the camera sees only its own dark noise (a black image). With "
        "photobleaching on, an open shutter makes the image fade over time.",
        trade_offs="Light bleaches the sample even while you are only reading, thinking or in another "
        "tab (that time counts in full): close the shutter whenever you are not looking. In live mode, "
        "shorter exposures do not save light; the light stays on between frames. Closing it stops "
        "further light damage to live cells, but "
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
        "bleached spot with a soft edge.",
        trade_offs="Off at start (practice); real samples always bleach. Light damage to live cells is "
        "simulated even when off. On sets the display to Manual (fading shows). Use the lowest usable power.",
    ),
    "binning": HelpEntry(
        label="Camera binning",
        physics="2 x 2 binning adds the signal of four neighbouring pixels into one bigger pixel.",
        image="Four times the signal per pixel and a smoother image, but half as many pixels per axis "
        "(blockier, lower resolution).",
        trade_offs="Useful for very dim samples or faster imaging. Each original pixel still adds "
        "its read noise, and fine details below two binned pixels are lost (Nyquist sampling).",
    ),
    "camera_gain_mode": HelpEntry(
        label="Camera gain mode",
        physics="How many electrons make one grey level. High gain: 0.25 e⁻ per level, lowest read noise; "
        "above the 100-level offset, 4095 levels hold ~1,000 e⁻. Low gain: 7.5 e⁻ per level, the full well "
        "fits. 16-bit reads each pixel at both gains and merges them.",
        image="High gain: bright parts saturate early (Hi/Lo red), also when binned pixels are summed. "
        "Low gain: dim images look flat and stepped.",
        trade_offs="Gain creates no signal: photons do. From a few hundred e⁻ the modes give the same "
        "signal-to-noise ratio (shot noise rules); for dim signals of tens of e⁻ high gain is clearly "
        "better, low gain worst. Typical datasheet values.",
    ),
    "display_range": HelpEntry(
        label="Display range",
        physics="Maps the camera's 0-65,535 grey levels to the 256 levels of the screen. "
        "This changes only the display, never the recorded data.",
        image="'Auto contrast' (the default in the live view) re-stretches every frame from its darkest "
        "to brightest pixels. 'Manual' keeps the black and white levels fixed (one pair per channel, "
        "first set from the image); the live view switches to it while photobleaching is on.",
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
        physics="Colours saturated pixels (the camera's top value) red, and pixels at or below the camera "
        "offset (~100 grey levels: no light measured above the camera's zero) blue.",
        image="Red pixels have lost information: their true brightness is unknown. Blue speckle in the "
        "background is normal (noise around zero); blue inside your structures means too little light.",
        trade_offs="Saturated pixels ruin intensity measurements and make objects look bigger. "
        "Reduce exposure or power until no red remains in structures you want to measure, "
        "and raise them if those structures turn blue.",
    ),
    "stage_view": HelpEntry(
        label="XY stage (drag the image)",
        physics="Dragging moves the motorized stage, so a different part of the slide lies under "
        "the objective. The image moves with the sample, as when you use the stage joystick.",
        image="New cells come into view. At high magnification the same mouse movement moves the "
        "stage much less, because the field of view is smaller. The scale bar shows true size at the sample.",
        trade_offs="Find interesting regions at low magnification first, then switch to a high-NA "
        "objective. Every new position is exposed to light: survey quickly and with low power. On the "
        "point-scanning confocal, moving the stage during a slow scan shears the image.",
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
        "a finest axial detail; the axial Nyquist step lambda / (2 (n - sqrt(n² - NA²))) samples it fully.",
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
        physics="Takes a real exposure with the current settings: one frame of every active channel, the "
        "Z-stack (Acquire as Z-stack on) or the time-lapse (Acquire as time-lapse on). The line below says "
        "what it will record.",
        image="The result goes to the Results tab, where you inspect it and choose what to download. "
        "After a frame, live view goes on; after a stack or a time-lapse it stops.",
        trade_offs="Every acquisition costs light: it bleaches the dyes and doses live cells like live "
        "viewing. With the shutter closed you record dark frames (camera noise only).",
    ),
    "acquire_cancel": HelpEntry(
        label="Cancel",
        physics="Stops the Z-stack or time-lapse being recorded; it shows only while one runs. As in "
        "acquisition software, the shutter closes at once.",
        image="A cancelled stack is not saved: with planes missing at the top it would look complete but is "
        "not. A stopped time-lapse keeps the frames recorded so far (shorter, but each frame is real).",
        trade_offs="The light the recorded frames gave the sample is not undone: the dyes stay bleached and "
        "live cells keep their dose. Check the cost table in its tab before you start.",
    ),
    "snapshot_download": HelpEntry(
        label="Download frame (.zip)",
        physics=("Saves the chosen frame as one ZIP: image.png as shown here (with scale bar), one 16-bit TIFF per "
                 "channel with the raw camera values (ADU) and the pixel size for Fiji, and metadata.json and "
                 "metadata.csv with objective, light, exposure, camera, focus and stage."),
        image="Nothing changes on screen; the files hold exactly this frame, noise included.",
        trade_offs=("Measure only in the TIFFs: the PNG is stretched to 8 bits by the display levels, so its values "
                    "mean nothing. The TIFF values include the camera offset: subtract it before comparing signals. "
                    "With the shutter closed you save dark frames."),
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
        physics=("Saves the chosen stack as one ZIP: the picture shown here (with scale bar), one multi-page 16-bit "
                 "TIFF per channel with every plane in raw camera values (ADU), calibrated for Fiji in X, Y and Z, "
                 "and metadata.json and metadata.csv with settings, Z range, step, duration and dose."),
        image="Nothing changes on screen. Fiji opens each TIFF as a Z-stack (Image > Stacks > Z Project redoes the MIP).",
        trade_offs=("The Z spacing is the focus-drive step. If the immersion and the sample's refractive index differ, "
                    "the focal plane moves more or less than that in the sample (see z_step_in_sample_um), so Fiji's "
                    "Z distances are off by that factor. Large stacks take seconds to pack."),
    ),
    "live_thumbnails": HelpEntry(
        label="Channel thumbnails",
        physics="Each channel's camera frame on its own, in grey: white is bright, black is dark, with "
        "that channel's display levels. Click one to show it alone in the large image; a color "
        "\"Merged\" tile then appears first: click it for all channels together again.",
        image="Grey on black shows a channel's levels best: faint signal, clipped blacks and "
        "saturated whites are easier to judge than in the color overlay.",
        trade_offs="Only the display changes: the camera records the same frames. In the merged image a "
        "bright channel can hide a dim one; check each channel alone before you acquire.",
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
        trade_offs="Compare acquisitions with Manual display levels; Auto contrast hides real brightness "
        "differences between them.",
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
        physics="Single plane: one recorded focus position. Max intensity projection: every pixel "
        "takes its brightest value over all planes. XZ side view: the stack cut along one image row, "
        "Z upwards as focus travel: a dry lens in water shows depths 25 % too short (oil: 14 % too long).",
        image="The projection shows all in-focus structures at once, but its background is brighter "
        "and grainier and out-of-focus haze adds up. The side view shows that haze directly.",
        trade_offs="A projection hides depth: two objects above each other look like one. Never "
        "measure intensities on a projection; use the planes.",
    ),
    "results_xz_row": HelpEntry(
        label="XZ line (image row)",
        physics="Chooses the image row the side view cuts through, marked by the yellow line on the "
        "plane above. It starts at the row with the most signal.",
        image="In widefield, a point looks stretched along Z (the axial PSF is 3-4x longer than the "
        "lateral one, more at low NA), with cones of out-of-focus light above and below. Each plane "
        "is one band, as thick as the Z step.",
        trade_offs="Coarse Z steps make the side view blocky and can skip a small object entirely. "
        "The stretch is optics, not the shape of the specimen: do not measure heights from it.",
    ),
    "zstack_plane": HelpEntry(
        label="Plane",
        physics="Chooses which plane of the recorded stack is shown. No light reaches the sample while "
        "you browse.",
        image="Planes above and below the cells show the widefield blur of out-of-focus light. The "
        "numbers below the image describe the plane shown.",
        trade_offs="Later planes can be dimmer because earlier ones bleached the sample. Compare "
        "planes with fixed (Manual) display levels: Auto contrast hides the fading.",
    ),
    "timelapse_mode": HelpEntry(
        label="Acquire as time-lapse",
        physics="On: Acquire records the same field again and again, every channel at each time point, at the "
        "interval below, in real time. The light is on only during the exposures, never in between.",
        image="Each new frame appears in the live image. Afterwards live view stops and the series opens in "
        "the Results tab, with a frame slider, a projection over time and a kymograph.",
        trade_offs="Every frame bleaches and doses the cells: frames x light is the budget. Check the cost "
        "table first. Live cells keep changing between frames, and light damage keeps developing.",
    ),
    "timelapse_interval_s": HelpEntry(
        label="Interval",
        physics="Time from the start of one frame to the next. As fast as possible: one frame right after "
        "the other (the interval is then one exposure of every channel).",
        image="Short intervals follow moving mRNAs from frame to frame; at long intervals they jump so far "
        "that you cannot tell which spot is which. Slow changes need long intervals, not many frames.",
        trade_offs="Match the interval to the speed of the biology: shorter than needed only adds light. "
        "The browser computes ~3-4 frames per second: shorter intervals record slower than real time, "
        "but each frame still shows the sample at its own time.",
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
        image="Replay the movie by dragging the slider, or click it and step with the ← / → keys; follow single "
        "spots along their tracks. The numbers below describe the frame shown.",
        trade_offs="Later frames can be dimmer because earlier ones bleached the sample. Compare frames with "
        "fixed (Manual) display levels: Auto contrast hides the fading.",
    ),
    "results_series_view": HelpEntry(
        label="View",
        physics="Single frame: one time point. Tracks: spots found in every frame and joined to the nearest "
        "spot of the next frame, on the dimmed max projection over time (one channel). Kymograph: one image "
        "row (the yellow line) through time, time downwards.",
        image="Each step of a track has the colour of its frame's time: blue at the start, yellow at the end. "
        "In the kymograph a still spot is a vertical line, a moving one a slanted or wandering line.",
        trade_offs="Tracks are approximate: a spot lost for one frame starts a new track, close spots can swap, "
        "and long intervals or weak light break or mix up tracks. A kymograph shows only its row.",
    ),
    "results_show_tracks": HelpEntry(
        label="Show tracks",
        physics="Draws the approximate tracks (spots found in every frame, joined to the nearest spot of the "
        "next frame) half transparent over the frame shown; one channel at a time.",
        image="Step through the frames with the slider or ← / →: each spot should move along its track, and "
        "the track's colour where the spot sits matches the marker on the colour bar.",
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
        physics=("Saves the chosen time-lapse as one ZIP: the picture shown here (with scale bar), one multi-page "
                 "16-bit TIFF per channel with every frame in raw camera values (ADU), calibrated for Fiji in X, Y "
                 "and time, and metadata.json and metadata.csv with settings, interval, frame times and dose."),
        image="Nothing changes on screen. Fiji opens each TIFF as a time series (Plugins > Tracking for spots).",
        trade_offs=("Frame times are sample times: if the recording was slower than real time, they are still "
                    "correct. Large series take seconds to pack."),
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
