# Microscopy Simulator

A virtual microscope simulator (fluorescence and transmitted light) that runs in your web browser. Choose an objective, focus through cells, set the light power and exposure time, switch between brightfield, phase contrast and DIC, compare widefield with a spinning-disk and a point-scanning confocal, and see exactly what a real camera or detector would record, including the blur, the noise and the bleaching. Nothing to break, lots to learn.

**Try it:** https://johanneswilbertz.github.io/microscopy-simulator/ (Nothing to install. Simulator loading in your browser takes a few seconds.).

> **Status:** in active development. See also the [Roadmap](#project-roadmap).

### Why not just pre-compute all the images?

This is a physics-based simulator. This means images are quickly calculated based on the chosen microscope parameters, following established optic principles. Pre-computing all possible images is not practical because the "state space" of a real microscope is essentially infinite:

Even with rough, simplified settings, the number of possible frames is far too big to store in advance (or to access rapidly):

- **Microscope & contrast mode:** ~12 options (widefield lasers, LED widefield, spinning-disk, point-scanning, plus brightfield, phase contrast, and DIC)
- **Objective & immersion:** ~15 combinations (5 lenses × dry, water, or oil)
- **Focus depths:** 100 steps (e.g., 1 µm apart)
- **Stage positions:** ~400 tiles (a 20 × 20 grid across the sample)
- **Channels & light settings:** ~40 combinations (channels, sequential vs. simultaneous, coarse power/exposure)
- **Detector / scan settings:** ~6 combinations (binning, gain, dwell)

$$12 \times 15 \times 100 \times 400 \times 40 \times 6 = 1.73 \times 10^{10} \text{ frames}$$

At about 1 MB per multi-channel frame, that single-frame table would be roughly **17 petabytes**. And it still leaves out camera noise, photobleaching, and many other things.

How the simulator makes an image is explained [here](#how-an-image-is-made). More details on the physics engine and how samples were designed can be found [here](#for-microscopy-specialists--educators-technical-details).

Example images using different samples and microscopy parameters (i.e. objectives, exposure time) can be viewed [here](#example-gallery).

---

## Why This Simulator?

In microscopic imaging every setting is a trade-off. More light gives a cleaner image but bleaches the sample. A stronger objective shows finer detail but a smaller area. Forgetting the immersion oil ruins the picture. It requires time, practice, and a solid theoretical understanding to design optimal microscopy experiments.

Doing this on a real microscope takes booked instrument time, expensive samples and patient supervisors. Also, many students are afraid "to break something" when starting microscopy. Existing free online resources help only partly:

- **Tutorial applets** usually explain one topic at a time (a filter cube, a single 2D image) with fixed, disconnected examples.
- **Virtual slide viewers** let you browse scanned slides, mostly 2D brightfield or histology, but you can't change how the image was taken.
- **Research software** for computing microscope optics is accurate but needs programming or command-line skills.

**This simulator joins these pieces into a single imaging experience:**

- **One microscope, everything connected.** Change one setting (objective, light power, exposure time, focus) and the whole image responds the way a real one would.
- **Real consequences you can see.** Out-of-focus haze in thick cells, grainy images when light is scarce, saturated (clipped) pixels when it's too bright, a dim, smeared image when the immersion oil is missing, and one dye showing up in another dye's channel (bleed-through), which gets worse with simultaneous excitation. Photobleaching: the field you look at fades while the shutter is open, leaving a round dark spot when you move on. $Z$-stacks that cost time and light. Phase-contrast halos, a phase objective used with the wrong condenser annulus, and DIC relief that flips with the prism bias.
- **Explanations where you need them.** Hover over any control (or reach it with the Tab key; on a touch screen tap its small (i)) to learn what it does physically, how it changes the image and what beginners often get wrong. Teachers can switch the hints off for tests.
- **Uncluttered controls.** Settings are grouped in tabs in the order of an experiment (sample, objective, light, camera, $Z$-stack), with focus and shutter always at hand. Beginners see the essentials; *Show all* reveals the advanced settings. A control that cannot be used says why.
- **Nothing to install.** It opens from a web link on any recent computer, and a whole class can use it at the same time.

## What Students Learn

- **How light forms an image:** why a point of light becomes a blurred spot, what limits resolution, and why widefield images of thick samples look hazy.
- **How to operate a microscope:** focusing, choosing the right objective and immersion medium, moving the stage, setting light power and exposure time, and matching the condenser to the objective for phase contrast and DIC.
- **How to weigh trade-offs:** detail vs. field of view, bright image vs. sample damage, speed vs. noise, one color at a time vs. all at once, and fine $Z$ steps vs. light dose.

Planned **guided challenges** will set concrete goals, such as *"Image a 3-color sample without bleed-through or saturation"* or *"Find the mitotic spindle without bleaching it"*. They will be offered for three groups (beginner, experienced, advanced) and designed around the essential microscope components and concepts behind high-quality, reproducible images, such as the difference between magnification and resolution and the trade-offs made while imaging.

---

## Example Gallery

Every picture in this gallery is a **simulation**: a camera frame computed by the simulator, exactly as students see it in the app. No real micrographs were used. The specimens are synthetic, generated by the simulator and inspired by real biological samples (cultured cells, beads, a worm, a zebrafish embryo, a plant leaf). Their images come from the physics of image formation: diffraction through the objective, the dyes' spectra, photon counting and camera noise, and bleaching. Display brightness is linear and set per panel unless the text says otherwise.

### A stronger objective shows finer detail, but less of the sample

![The same fixed cell seen with a 10x, 40x, 63x and 100x objective](docs/figures/fig1-magnifications-cytoskeleton.png)

Fixed cells stained for DNA (blue), actin fibres (green) and microtubules (magenta), with the same nucleus at the center of each panel. All four objectives get the same light (0.05 mW per laser, 100 ms, one color at a time). A higher numerical aperture (NA) collects more light and resolves single microtubules, but the field of view shrinks with the magnification.

### The wrong immersion medium ruins the image

![Oil lens with and without oil; dry lens without liquid and with an oil drop](docs/figures/fig2-immersion-mistake.png)

Mitochondria seen through an oil lens with and without its oil, and through a dry lens kept dry and with a drop of oil by mistake. The two mistake images had to be brightened 14x and 2x to show anything at all. Every objective is built for one medium between lens and cover glass; the wrong one gives a dim, smeared image that no camera setting can repair.

### Light arrives as photons: too little light makes a grainy image

![The same cell recorded with too little and with enough light](docs/figures/fig3-low-light-noise.png)

The same cell (EGFP, 40x) recorded with about 11 photons per pixel at its brightest spots, and with 25 times more light (about 279 photons). Photon counts fluctuate, so a dim image is noisy. More light or a longer exposure gives a cleaner picture, at the cost of more bleaching.

### Recording all colors at once mixes the channels

![The mCherry channel recorded one color at a time and with all lasers on together](docs/figures/fig4-channel-crosstalk.png)

The green dots of the GFP channel reappear in the red (mCherry) channel when all lasers are on together, but not when each color is recorded on its own (fixed cells, 63x; both red panels on the same display levels). Dyes absorb and glow over a range of colors: sequential recording keeps each channel clean, simultaneous recording is faster but mixes them.

### A strong objective bleaches the sample faster

![Fading at 10x and 100x, and the dark area left behind after the stage moves](docs/figures/fig5-photobleaching-combined.png)

(A) At the same laser power (1 mW), the dye fades within seconds at 100x but hardly at 10x: the strong objective squeezes the light into a much smaller area. (B) After two minutes with the shutter open, moving the stage reveals the faded field (left of the dashed line) next to fresh, bright sample. Each row is shown on the levels of its first frame. Close the shutter whenever you are not recording.

### Making transparent cells visible

![The same unstained cells in brightfield, phase contrast and DIC](docs/figures/fig6-transmitted-light.png)

The same unstained live cells at 40x in brightfield, phase contrast and DIC, all on the same contrast scale. Clear cells are almost invisible in plain brightfield; phase contrast and DIC turn their small differences in optical path into light and dark.

### Whole organisms, tens to hundreds of micrometers thick

![A worm, a zebrafish embryo and a plant leaf, each at 10x and 63x](docs/figures/fig7-thick-samples.png)

A *C. elegans* worm (muscle green, nuclei magenta, gut granules glowing blue), a zebrafish embryo (blood vessels green, muscle magenta) and an *Arabidopsis* seed leaf (cell outlines green, nuclei magenta, chlorophyll grey), each at 10x and at 63x. At 63x the oil lens focuses into watery tissue, so these deeper views come out soft and hazy. Besides cells in a dish, students explore whole organisms, where finding the right spot and the right depth is part of the task.

### Deep in a thick sample: haze, depth and the right immersion

![Zebrafish trunk at two depths and with four objectives, seen from above and from the side](docs/figures/fig8-zebrafish-depth.png)

(A) The zebrafish trunk 62 µm deep at 10x and 63x, and 99 µm deep, where the blood vessel on the far side of the fish lies, with the 63x oil lens and the 40x water lens. (B) Side views built from focus series through the same spot. The 10x smears each vessel over about 100 µm of depth, while the 40x and 63x lenses separate the near and far vessels. The fish is mostly water, so the oil lens blurs and dims with depth (spherical aberration) and reaches only about 104 µm before its front lens touches the coverslip (hatched). The water lens stays sharp all the way through. Light from above and below the focus adds haze, and the tissue scatters part of the light into a diffuse glow.


<details>
<summary><b>How to reproduce these pictures in the app</b></summary>

Each figure is one frame per channel, not a Z-stack projection, recorded on the **Teaching microscope** with sequential channels (unless stated) and 100 ms per channel. The specimens are generated from fixed seeds, so the app shows exactly the same cells and organisms; only the photon noise differs. *Focus* is the focus readout (focus-drive travel), *stage* the stage position (x, y). The figures set each channel's black level at its 20th percentile and its white level at its 99.9th; the app's *Auto* contrast sets black at the 0.1st percentile, so its backgrounds look a little lighter (use *Manual* to match). The script `scripts/make_readme_figures.py` makes all of them.

| Figure | Specimen | Objective | Channels and light | Focus, stage |
|---|---|---|---|---|
| Finer detail | Fixed cells, cytoskeleton | 10x, 40x, 63x, 100x | DAPI, GFP, Cy5; 0.05 mW each | on the actin fibres at the coverslip (the focal plane 0.35 µm deep); stage −4.3, −4.1 µm |
| Immersion | Live cells | 63x oil, 40x dry | mCherry; 0.1 mW | 1.5 µm; stage 24.0, −18.7 µm; immersion as titled |
| Photons | Live cells | 40x dry | GFP; 0.02 mW, 20 ms and 0.05 mW, 200 ms | 1.5 µm; stage 24.0, −18.7 µm |
| Mixed channels | Fixed cells | 63x oil | DAPI, GFP, mCherry; 0.05 mW each; sequential and simultaneous | 1.5 µm; stage 14.3, 25.1 µm |
| Bleaching | Fixed cells | 10x, 100x, 40x | GFP; 1 mW, photobleaching on, shutter open for the times shown | 1.5 µm; stage 14.3, 25.1 µm |
| Transparent cells | Live cells | 40x dry (Ph2 lens for phase contrast) | transmitted light, 20 ms; condenser Brightfield, Ph2, DIC | 1.5 µm; stage 24.0, −18.7 µm |
| Whole organisms | *C. elegans* | 10x, 63x oil | DAPI, GFP, mCherry; 0.5 mW each | 10x: 30 µm, stage 0, 0; 63x: 25 µm, stage 0, −17 µm |
| | Zebrafish embryo | 10x, 63x oil | GFP, mCherry; 0.5 mW each | 10x: 80 µm, stage 0, 0; 63x: 72 µm, stage −75, 0 µm |
| | *Arabidopsis* leaf | 10x, 63x oil | DAPI, GFP, mCherry, Cy5; 0.5 mW each (the stomata glow in the DAPI channel: cell-wall autofluorescence) | 6 µm (the epidermis), stage 0, 0; 63x: 6 µm, stage 35.5, −11.6 µm |
| Deep in a thick sample | Zebrafish embryo | 10x, 40x dry, 40x water, 63x oil | GFP, mCherry; 0.5 mW each | focal plane 62 or 99 µm deep (*Details* shows it); stage −75, 0 µm; side views: Z-stacks from the coverslip up, 1-2 µm steps |

Each specimen starts with its own light. Fixed samples start clearly visible (fixed cells: 0.5 mW per laser, ~1,000 photoelectrons in the brightest pixels at 40x, almost none saturated at 63x); living cells start at 0.02 mW per laser (10 % on the LED microscope) to spare them, so their frames are grainy until the power or the exposure is raised. Choosing a specimen resets only the light sliders.

</details>

---

## Project Roadmap

Status, the full roadmap and open issues are in [docs/PROJECT.md](docs/PROJECT.md); the physics models and their assumptions in [docs/DESIGN.md](docs/DESIGN.md).

**Confocal microscopes:**

- [x] Confocal engine: confocal PSF from the same diffraction integral (pinhole in Airy units, optical sectioning), then the thick-specimen version
- [x] Spinning-disk confocal (CSU-W1 type, shared sCMOS camera): fixed pinholes whose size in Airy units changes with the lens, pinhole crosstalk in thick samples
- [x] Point-scanning confocal inspired by the ZEISS LSM 990: adjustable pinhole, PMT / GaAsP detectors, pixel dwell and frame time
- [x] Scan physics: zoom, bidirectional scan, photon counting, dye saturation
- [x] Scan details in the app (behind *Show all*): zoom with a Nyquist readout, scan direction, photon counting
- [ ] Later: spinning-disk details (stripes at very short exposures)

**Later** (not scheduled):

- [ ] Guided challenges (concrete goals with pass checks)
- [ ] A microscope choice at start-up
- [ ] Slide mini-map (paused)

**Built:**

- [x] **Optics:** scalar Debye 3D PSF; image formation with out-of-focus blur; objectives, resolution, depth of field, brightness and field of view; one nosepiece for every microscope (10x, 40x, 40x / 1.20 W water, 63x and 100x oil, phase-contrast versions)
- [x] **Immersion and focus:** missing or wrong immersion, usable NA and spherical aberration; parfocality, working distance, coarse, fine and arrow-key focus; aberration, focal shift and light scattering that grow with depth in the sample
- [x] **Fluorescence:** dye spectra, laser lines, filter cubes and bleed-through; multi-channel acquisition with per-channel power and exposure, sequential or simultaneous excitation
- [x] **Two widefield microscopes** with the same lenses and camera: the teaching microscope (lasers, single-band cubes) and the LED widefield microscope (Colibri 7 LEDs, filter set 90 HE)
- [x] **Spinning-disk confocal** (CSU-W1 type) with the same lenses, lasers, cubes and camera: optical sectioning, the fixed pinhole in Airy units per lens and color, pinhole crosstalk in thick samples
- [x] **Camera and display:** photon budget, shot and read noise, 16-bit, binning, Hi/Lo LUT, logarithmic histogram
- [x] **Light damage:** photobleaching (live shutter, light dose from power and field size, round bleached spots; off for practice) and phototoxicity in live cells
- [x] **Transmitted light:** brightfield, phase contrast, DIC, condenser aperture; transmitted channel in multi-channel images and Z-stacks
- [x] **Acquisition and export:** Z-stacks (Nyquist guidance, light dose, plane browser, maximum projection, XZ side view); time-lapses in real time (frame browser, approximate tracks coloured by time, kymograph); Acquire and Results; frames, stacks and time-lapses as raw 16-bit TIFF for Fiji, PNG and metadata (JSON and CSV)
- [x] **Live cells with single mRNAs** (MS2 / MCP-GFP): moving spots in the live view, bleaching and light damage
- [x] **Specimens:** fixed and live cultured cells, cytoskeleton, bead slide and microspheres, a 100 µm bead block, *C. elegans*, zebrafish embryo, *Arabidopsis* cotyledon (with a depth engine for thick samples)
- [x] **App:** Marimo UI with didactic tooltips and a mouse-drag stage; workflow tabs, *Show all*, greyed-out controls with their physical reason; zero-install browser version (WebAssembly, GitHub Pages); *Report a problem* button; end-to-end browser tests

---

## For Microscopy Specialists & Educators (Technical Details)

This section describes the physical models, so you can judge what the images do and do not represent. The design notes behind them, with assumptions and measurements, are in [docs/DESIGN.md](docs/DESIGN.md).

The guiding rule: model physics wherever the effect is **visible** to a student. I chose to simplify where a more exact model would change nothing a human can see, in order to make the computation lighter and allow the "in browser" experience. Every simplification is documented in the code.

### How an image is made

The simulator stores no pictures. It computes each image on demand from a mathematical 3D specimen: it blurs the specimen with wave optics, converts the result into photon counts from the light, dyes and filters, and adds the detector's noise. Between images, light-damage rules change the sample.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340}}}%%
flowchart TD
    A["<b>1. Specimen</b><br/>3D shapes in µm, each with a dye amount"]
    B["<b>2. Draw</b><br/>dye molecules per voxel, plane by plane"]
    C["<b>3. Blur</b><br/>each plane by the PSF for its distance from focus, then add all planes"]
    D["<b>4. Count photons</b><br/>light, dye spectra, filters, NA, exposure, bleaching"]
    E["<b>5. Detect</b><br/>shot noise, detector noise, saturation, grey levels"]
    F["<b>6. Display</b><br/>contrast and color only, raw data unchanged"]
    A --> B --> C --> D --> E --> F
    L["<b>Light dose</b><br/>while the shutter is open"]
    L -. "bleaching: fewer glowing molecules" .-> D
    L -. "phototoxicity: damaged live cells" .-> B
```

1. **Specimen.** Cells, beads and organisms are lists of shapes (ellipsoids, tubes, filaments, points) with positions in µm and a number of dye molecules. They are generated from a fixed random seed, so everyone sees the same sample.
2. **Draw.** The part of the specimen in view is drawn onto a 3D grid that suits the objective, separately for each dye. The total number of dye molecules is conserved.
3. **Blur.** Each plane is blurred by the point spread function (PSF) for its distance from focus, and all planes are added up. This gives both the sharp structures and the out-of-focus haze. The PSF comes from diffraction theory and depends on NA, wavelength, immersion and depth. Confocal microscopes use the same sum with a different PSF, which rejects most out-of-focus light.
4. **Count photons.** Each dye's image is multiplied by the photons one molecule sends to the detector, by the uneven illumination and by the fraction of dye not yet bleached. The dye images are then added. Bleed-through needs no special rule: a dye simply has a value above zero in the "wrong" channel.
5. **Detect.** The camera or photomultiplier model turns the expected photons into a noisy digital image. The noise is drawn anew for every frame, so two frames of the same view are never identical.
6. **Display.** Contrast and false colors are applied for the screen. Exported TIFF files contain the raw values from step 5.

**Light damage feeds back into the sample.** While the shutter is open, the simulator adds up the light dose at each stage position. If photobleaching is switched on, the dose dims the dyes (step 4). In live cells it also fragments mitochondria and then makes the membrane bleb (step 2).

**Transmitted light takes a different route through steps 2 to 4.** Unstained cells do not glow, they delay light. The simulator draws their refractive index instead of dye molecules and computes how the delayed light forms a brightfield, phase-contrast or DIC image. Steps 5 and 6 are the same.

**Only what changed is recomputed.** Slow results are kept in memory:

| You change | What is recomputed | Kept from before |
|---|---|---|
| Contrast | Display (6) | The recorded frame |
| Light power, exposure | Photons, noise, display (4–6) | Blurred dye images |
| Focus | Sum over planes (3), then 4–6 | Drawn specimen, most PSFs |
| Stage position | Drawing (2), then 3–6 | PSFs |
| Objective, immersion, microscope | PSFs and drawing (2–6) | The specimen's shapes |

One exception: on the point-scanning confocal, laser power high enough to saturate the dye also needs new PSFs. While new optics are being computed, a quick approximate preview is shown, and the exact image replaces it.

### Architecture

The code has three parts. The physics engine knows nothing about the user interface, so it can also be used from a plain Python script.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340}}}%%
flowchart TD
    UI["<b>User interface</b><br/>app/microscope_app.py<br/>controls and image display, no physics"]
    TXT["<b>Educational text</b><br/>didactic_help.py<br/>tooltips and hints as plain data"]
    subgraph ENG[" "]
        VM["<b>Physics engine</b> (src/microscope_sim/)<br/>VirtualMicroscope in microscope.py<br/>runs the steps in order and keeps results in memory"]
        S["Specimens"]
        O["Optics and<br/>image formation"]
        P["Light, dyes<br/>and damage"]
        X["Detectors"]
        VM --> S
        VM --> O
        VM --> P
        VM --> X
    end
    UI -- "AcquisitionSettings" --> VM
    VM -- "one digital frame" --> UI
    UI --> TXT
```

The app collects all control positions in one `AcquisitionSettings` object per channel and passes it to `VirtualMicroscope.acquire()`, which returns one frame.

| Part of the engine | Modules in `src/microscope_sim/` |
|---|---|
| Coordination | `microscope.py`; `imager_cache.py` (keeps slow results) |
| Hardware, dyes, constants | `presets.py` |
| Specimens (1, 2) | `specimens.py`, `blobs.py`, `cells.py`, `cytoskeleton.py`, `worm.py`, `zebrafish.py`, `arabidopsis.py` |
| Optics (3) | `psf.py`, `aberrations.py`, `optics.py`, `focus.py`, `depth.py`; `confocal.py`, `spinning_disk.py` |
| Image formation (3) | `imaging.py` (thin specimens); `slab_imaging.py`, `depth_slab.py`, `slab_plans.py` (thick specimens); `sampling.py` |
| Transmitted light (2–4) | `phase_object.py`, `weak_object.py`, `brightfield.py` |
| Light and dyes (4) | `spectra.py`, `photon_budget.py`, `illumination.py`, `channels.py` |
| Light damage | `bleaching.py`, `phototoxicity.py` |
| Detectors (5) | `camera.py`, `point_detector.py`, `scan.py`; `photon_transfer.py` (measures a real camera) |
| Display, stacks, export (6) | `display.py`, `histogram.py`, `zstack.py`, `snapshot.py`, `problem_report.py` |

- **Runs in the browser:** the app is exported as static HTML/WebAssembly and hosted on GitHub Pages. No server computes anything, so a whole class can use it at once. The runtime packages are `numpy`, `scipy`, `pillow`, `marimo` and `anywidget`, all running through Pyodide.
- **Speed:** images are 512 × 512 pixels. Focus, light power and exposure changes take ~0.1–0.3 s in the browser. After a new objective, immersion medium or dye, the preview appears within a second and the exact image follows after ~3–7 s for cells (1–3 channels). Deep views of thick specimens through the oil lens can take a minute or more. The optics are computed in short background slices, so the controls keep working.
- **Efficient optics:** the diffraction integral is computed once per objective and medium for all dyes, because in the scalar model a PSF simply scales with wavelength. The transfer functions needed at the current focus come first. Pixel integration is one sparse matrix shared by all focus planes, and each transfer function is the cosine transform of one PSF quadrant.
- **Readable code:** physical units in variable names (`wavelength_nm`, `z_um`), typed dataclasses for hardware and settings, and seeded random number generators. Educators can edit all explanation text in one file ([didactic_help.py](src/microscope_sim/didactic_help.py)).
- **Verification:** `pytest` tests check physical invariants: resolution scaling with NA and wavelength, energy conservation through focus, intensity linearity, shot-noise statistics and saturation, $M^2$ irradiance scaling, and aberration magnitudes. A further test fails if any UI control lacks a help entry. Every pull request runs the tests and the browser build on GitHub Actions.

### Image formation & 3D widefield PSF *(implemented)*

- The PSF uses **scalar Debye diffraction theory**, which stays accurate at high NA without the paraxial shortcut. It ignores polarization (not a vectorial model), so at NA 1.4 the focal spot comes out roughly 5–10 % narrower than real.
- The widefield image at focus $z_f$ sums **every** specimen plane, each blurred by the PSF for its distance from focus:
  $I(x,y;z_f) = \sum_j F_j(x,y) \ast h(x,y;\,z_j - z_f)$.
  This is computed in Fourier space and produces the out-of-focus haze of thick samples.
- Light is conserved exactly at every focus position, and each camera pixel integrates all the light falling on its area (no point sampling).
- Planes are sampled at twice the axial Nyquist rate; focus positions in between are interpolated (cubic weights over four positions; linear weights over two in thick tissue, where the difference is invisible).
- **Thick specimens** (more than 20 µm deep) can be focused through their whole depth. When keeping every plane exactly would need more than 400 MB, the sum is split by distance from focus: the planes within a few µm of focus (the *near slab*, its width chosen per objective and color to need the least memory) are computed exactly as above. Farther planes are averaged onto a coarser grid, whose spacing grows with distance. Their blur is so wide that the lost detail is invisible, so they add only haze, using geometric-optics or diffraction transfer functions. A smooth cosine hand-over joins the two parts, and light is still conserved. The result stays within ~1 % of the exact image. To save memory, only frequencies the objective can transmit ($\le 2\,\mathrm{NA}/\lambda$) are stored (for the near planes and the coarse haze alike), at half precision with a scale per plane (≤ 0.05 % error). A focus step takes ~25–60 ms in the browser. After a jump of several µm, a preview appears while the planes near the new focus are drawn (~1–3 s; deep in tissue with an oil lens, where new aberrated optics are needed too, up to a minute or more).
- **Browser memory:** the browser runs 32-bit Python, whose memory can grow to 4 GiB and never shrinks. The heaviest views measured (three colors at 63x, or three colors of a thick specimen at 10x) peak at 1.2–1.6 GB. The app reads the tab's real memory: above ~3 GB a *Browser memory nearly full* note asks the student to download the results they want to keep and reload the page, leaving enough reserve to do so before the tab would crash.
- **Engine choice for thick specimens:** the exact engine is kept while it needs at most 150 MB per dye, and the cheaper of the two is used otherwise. One view may need several dyes at once: in the worm's GFP channel, for example, muscle GFP plus gut autofluorescence. A thin dye inside a thick specimen (the leaf's 12 µm of wall autofluorescence, say) is sized by the whole focus range: focusing 100 µm away from it still needs its haze, so it gets the depth engine rather than an exact stack across the full range.
- **Depth aberration:** when the medium under the lens differs from the sample (an oil lens focusing into water or tissue, a dry lens into water), the rays of different angles refract to different depths at the coverslip. Their path difference grows in proportion to the objective travel $t$ past the coverslip: $W(\rho) = z\sqrt{n_\text{s}^2 - s^2} - t\sqrt{n_\text{l}^2 - s^2}$ with $s = \text{NA}\,\rho$, minus its best-fitting focus (Gibson & Lanni). What remains is spherical aberration: the 63x / 1.40 oil lens in water loses about half a point's peak brightness after 5 µm of focus travel into water (~4 µm deep) and blurs further with depth, while the 40x / 1.20 water lens stays sharp. Steep rays beyond 0.98 $n_\text{sample}$ cannot reach the focus, so the oil lens's usable NA in water is 1.31. The exact PSF is computed at *depth steps* spaced by equal growth of the aberration (0.1 waves rms first, each next step 10 % more than the aberration reached so far; about 17 steps over 110 µm for the 63x oil lens in water). Images between two steps blend their optics (≤ 5 % error in the transfer function), all dyes share one step table, and the next step is built in the background. Thin cells get the effect too (the first step lies ~2 µm deep in watery cells): with the oil lens the top of a 10 µm tall live cell already looks dimmer and softer than its base.
- **Light lost in the sample:** tissue scatters light. Only the fraction $\exp(-z/\ell(\lambda))$ of a plane $z$ deep reaches the image directly ($\ell \propto \lambda$: red light gets out deeper than blue); the scattered rest is not lost but spread into a wide glow ($\sigma = z$) over the image. Scattering lengths at 520 nm are **assumptions** of the right order of magnitude, since no direct measurements exist for these specimens: agarose gel 1.5 mm, *C. elegans* 200 µm, zebrafish embryo 150 µm, *Arabidopsis* cotyledon 50 µm (shortest because of the air spaces between leaf cells). They describe how fast the sharp image fades, not the distance between single scattering events: tissue scatters mostly forward, so one event blurs little. The glow width ($\sigma = z$) and the wavelength dependence ($\ell \propto \lambda$) are assumptions too. Not modelled: absorption, the scattering of the excitation light (widefield lights every depth almost evenly), and index differences inside the specimen.

### Objectives, NA & immersion media *(implemented)*

| Objective | Immersion | NA | Working distance |
|-----------|-----------|----|------------------|
| 10x       | Air ($n = 1.00$)   | 0.30 | 16 mm   |
| 40x       | Air ($n = 1.00$)   | 0.75 | 0.66 mm |
| 40x       | Water ($n = 1.333$) | 1.20 | 0.28 mm (typical value) |
| 63x       | Oil ($n = 1.518$)  | 1.40 | 0.14 mm |
| 100x      | Oil ($n = 1.518$)  | 1.45 | 0.13 mm |

- **Resolution** follows from the PSF itself; the readout uses the Rayleigh criterion $d = 0.61\,\lambda / \text{NA}$.
- **One nosepiece for every microscope:** the same lenses, plus phase-contrast versions of the 10x (Ph1), 40x/0.75 (Ph2) and 63x (Ph3). The 40x / 1.20 water lens (as the C-Apochromat on a ZEISS LSM 990; its correction collar stays at the right setting) images watery samples without the oil lens's focal shift. With 6.5 µm camera pixels it undersamples its resolution (162 nm pixels against 132 nm needed), as on real stands without an extra 1.5x tube lens; the simulator integrates its pixels on a finer grid.
- **Immersion mismatch:**
  - **Which medium reaches the lens:** a drop of water or oil bridges gaps up to ~1 mm. A 10x lens stays in air whatever is on the coverslip; a 40x dry lens dips into a drop.
  - **The drop stays on the slide:** changing the objective keeps it (a dry lens may then dip into it); a new specimen is a new slide, so the medium returns to *None (air)*.
  - **Total internal reflection** limits the usable aperture to $\text{NA}_\text{eff} = \min(\text{NA}, n_\text{medium})$, so an oil objective without oil collects less light and resolves less.
  - **Spherical aberration** comes from the optical path difference through the gap, $t\,(\sqrt{n_\text{act}^2 - s^2} - \sqrt{n_\text{des}^2 - s^2})$, with $s = n\sin\theta$. The least-squares piston and defocus are removed, because the student can refocus. The result is ~10 waves rms for a 63x/1.40 oil lens in air, against < 0.07 waves for a diffraction-limited lens.

### Focus drive, parfocality & working distance *(implemented)*

- **One focus drive, two knobs:** coarse and fine focus move the same position, as on a real stand, over ±1 mm of travel. A new specimen starts at +1.5 µm, just above the coverslip; a microscope or objective change keeps the focus.
- **Parfocality:** each objective has a small residual focus error (+2, 0, −0.8, +0.6 µm for 10x/40x/63x/100x; +0.5 µm for the 40x water lens). This is invisible at 10x (depth of field ~8 µm) but needs a fine-focus touch-up at 63x (~0.5 µm).
- **Working distance:** the lens–coverslip gap is $\text{WD} - t$, where $t$ is the objective's travel from coverslip focus. At gap 0 the objective stops and a warning appears. The 63x lens (0.14 mm) can hit the coverslip; the 10x lens (16 mm) cannot.
- **Focal shift:** refraction at the coverslip moves the focus inside the sample by $z \approx (n_\text{sample}/n_\text{lens})\,t$ for thin rays, with $n_\text{lens}$ the medium actually under the lens. Steep rays refract more, so the simulator moves the focus to the *best focus*, the least-squares fit of the whole pupil's focal shift: a dry 40x / 0.75 focusing into water moves the focus 1.46 µm per µm of travel (paraxially 1.33), an NA 1.4 oil lens 0.74 µm (paraxially 0.88), so the 63x oil lens reaches only ~104 µm into watery tissue. The focus readout and Z-stacks report the travel, as a real stand does, so depths read off the knob (and the XZ side view) are scaled by $n_\text{lens}/n_\text{sample}$; "Details" shows the focal plane in the sample.
- **Far defocus:** beyond the detailed range (−3 to +8 µm), the edge image is blurred by the geometric defocus disk, radius $|\Delta z|\,\text{NA}/\sqrt{n^2-\text{NA}^2}$. Light is conserved, and the image fades to an even glow.

### Dyes, spectra, laser lines & filter cubes *(implemented)*

- **Dyes:** DAPI (358/461 nm), Hoechst 33342 (350/461 nm; ε ≈ 45,000 M⁻¹cm⁻¹, QY ≈ 0.4 when bound to DNA), EGFP (488/507 nm), mCherry (587/610 nm), Alexa Fluor 488 (496/519 nm; ε ≈ 71,000 M⁻¹cm⁻¹, QY ≈ 0.92) and Alexa Fluor 647 (650/665 nm; ε ≈ 239,000 M⁻¹cm⁻¹, QY ≈ 0.33), with published extinction coefficients and quantum yields.
- **Spectra:** smooth approximations, namely a two-sided Gaussian plus a red vibronic shoulder for emission. They are tuned to the values that matter for the image: relative excitation at the laser lines (DAPI ~0.3 at 405 nm, EGFP ~0.1 at 405 nm, mCherry ~0.09 at 488 nm) and the emission tails.
- **Light source and filters (teaching microscope):** laser lines at 405 / 488 / 561 / 640 nm (each on/off with its own power). Single-band DAPI, GFP, mCherry and Cy5 cubes and a quad-band cube have ideal band edges. A laser outside the cube's excitation band is blocked; a note under the image then explains the dark, grainy picture. The LED widefield microscope's LEDs and cube are described below.
- **Image formation per dye:** each dye is imaged with the PSF of the light that actually reaches the camera, at its detected wavelength $\int\lambda\,S_\text{em}T\,d\lambda / \int S_\text{em}T\,d\lambda$ (emission spectrum $S_\text{em}$ times filter transmission $T$). EGFP in its own channel is detected at ~522 nm (peak 507 nm). Faint bleed-through into another channel (less than half the light of the dye's best channel) reuses the optics of that best channel: its true wavelength would change the ghost's width by up to ~15 %, invisible at a few percent brightness, and a separate optics set would cost ~200 MB at 63x. Very faint bleed-through (at most 2 % of the frame's brightest dye in its own channel) whose own channel is not on screen is drawn with the quick preview engine (half resolution, Gaussian PSF): no difference is visible at that brightness, and it saves ~140 MB at 63x. The camera frame is $\sum_\text{dye} N_\text{dye} \cdot I_\text{dye}$, where $N$ = photons per molecule = $\sum_\text{lines} k_\text{exc}(\lambda)\cdot \text{QY}\cdot\eta\cdot T_\text{optics}\cdot F_\text{em}$. Bleed-through and cross-excitation follow directly from the spectral overlaps (e.g. with simultaneous excitation at equal laser powers, EGFP adds ~9 % of its green-channel signal to the mCherry channel; sequentially, 561 nm alone hardly excites EGFP, < 0.001 %); dyes without a visible contribution are not computed.

### Photon budget & camera *(implemented)*

- **Irradiance** = laser power / illuminated field area, so it rises with $M^2$ at higher magnification (LED light instead rises with $\text{NA}^2$, see below).
- **Excitation** uses each dye's absorption cross-section (from its extinction coefficient) at the laser wavelength, and its quantum yield.
- **Collection** uses the exact solid-angle fraction $\eta = \tfrac{1}{2}\left(1 - \sqrt{1 - (\text{NA}/n)^2}\right)$ rather than the $\text{NA}^2$ approximation, times the emission-path transmission.
- **Camera (all microscopes except the point-scanning confocal, generic sCMOS):** QE 0.8, Poisson shot noise, Gaussian read noise of 1.6 e⁻, 30,000 e⁻ full well, 0.45 e⁻/ADU gain, 100 ADU offset, 16-bit digitization (with clipping), and 1x1 / 2x2 binning. The camera model also supports a measured QE curve and a full well below the digitizer's top (counted as saturated); `scripts/photon_transfer.py` turns dark and flat-field image pairs (TIFF stacks) into gain, read noise, offset and full well by the photon transfer method.
- **Display:** auto-contrast (0.1–99.9 percentile, the default), manual black / white levels (fixed between frames, so fading and exposure changes stay visible; chosen automatically while photobleaching is on), and a Hi/Lo LUT marking saturated pixels red and pixels at or below the camera offset (no signal) blue, or magenta and cyan in its colour-blind-safe choice.
- **Histogram:** pixel counts per grey level under the image, all channels overlaid in their colors, on a logarithmic count axis (the background peak and the few bright pixels show together). Dashed lines mark the display black / white levels, a red bar saturated pixels; brightest pixel and saturated fraction are always shown. All other numbers sit in a collapsed *Details* section.

### Two widefield microscopes: lasers or LEDs *(implemented)*

The *Microscope* choice (Settings tab) switches between the teaching microscope above (lasers, single-band cubes) and the LED widefield microscope. Both carry the same objectives and camera and differ only in their fluorescence light, so the same spot can be compared with the same lens: the sample, objective, focus and stage stay; the light, filter cube, exposure, binning, channels, transmitted light and immersion drop start again from that microscope's defaults.

- **Light: Colibri 7 LEDs** at 385, 420, 470, 520, 567, 590 and 625 nm, each a band 15–35 nm wide with its own intensity (%). Without measurements at the sample, the irradiance is an estimate: 6–20 W/cm² per LED at NA 1.4 (green and amber weaker), about 3 % of the LEDs' nominal output reaching the sample (to verify). An LED illuminates the field through the objective at fixed radiance, so its irradiance scales with $\text{NA}^2$, not with $M^2$ as a focused laser's does: at 63x the 470 nm LED gives ~8 W/cm² against ~36 W/cm² for the teaching laser at 1 mW, so it bleaches far more gently.
- **Even field:** Köhler illumination images the open field diaphragm onto the sample as a disc of field number 23 mm / $M$, much larger than the camera field. It is ~10 % dimmer at the camera corners and fades gently toward the disc edge; it bleaches (and doses live cells) far beyond what the camera shows.
- **Filter set 90 HE** is the only cube: excitation 385/30, 469/38, 555/30, 631/33 nm; emission 425/30, 514/30, 592/25, 709/100 nm (ideal edges). The cube attenuates each LED band once; the 420, 520 and 590 nm LEDs are mostly blocked (an LED passing less than 1 % counts as blocked, and the no-light note explains it). Because all four emission bands reach the camera at once, one LED also shows neighbouring dyes (multiband crosstalk): per molecule, the 470 nm LED gives mCherry ~1.6 % and DAPI ~0.06 % of EGFP's signal. How much shows in the image depends on how much of each dye is in view: a few percent of the EGFP signal in the fixed cells.
- **Multi-channel:** sequential only, by switching LEDs behind the one cube (DAPI 385, GFP 470, mCherry 567, Cy5 625 nm; ~10 ms per switch, assumed, instead of ~0.5 s for a cube turret). Simultaneous excitation is not offered: without an emission filter wheel every lit dye would land in the same frame (a note explains this).
- **Phototoxicity of LED light:** the per-joule weights of the laser lines (405 nm ×40, 488 nm ×1, 561 nm ×1/30, 640 nm ×1/100, plus 385 nm ×80) are interpolated log-linearly in wavelength and applied across each LED band as it passes the cube.

### Spinning-disk confocal *(implemented)*

The third *Microscope* choice sends the teaching lasers through a spinning disk of pinholes (Yokogawa CSU-W1 type) onto the same camera, with the same lenses and cubes; only fluorescence is available on it. The model is semi-quantitative and meant for teaching: scalar Debye PSFs, not a vectorial or Monte Carlo model (`spinning_disk.py` states its limits).

- **Pinholes:** 50 µm on the disk (datasheet), 500 µm apart (*a typical value*: the brochure says only "wider" than the CSU-X1's 253 µm), so 0.79 % of the disk is open. Each microlens focuses the laser into its pinhole; averaged over the disk's motion, the PSF is the widefield emission spot times the excitation's share inside the lattice of pinholes. In focus that is the point scan's light; far from focus it levels off at the fill factor instead of falling away: in thick, dense samples the neighbouring pinholes bring some haze back (crosstalk).
- **Airy units:** the Light tab shows the pinhole's size for the lens and colors in use: 1.1 AU at 100x/1.45, 1.7 at 63x/1.40, 2.3 at 10x/0.30 and 40x/1.20 W (525 nm). It sections well only with the high-NA lenses.
- **Light budget:** the unit spreads the laser evenly over a 17 x 16 mm field on the disk, far wider than the camera's, and passes an assumed 50 % of it; the emission passes an assumed 75 % of the unit's optics (both *typical values*). At the same laser power the camera field gets ~49x less light than from the widefield beam, so the disk starts at 1 mW: about the widefield default's irradiance and light dose.

### Point-scanning confocal *(implemented)*

The fourth *Microscope* choice scans one focused laser spot across the field, pixel by pixel, and records each pixel through a pinhole with a photomultiplier (inspired by the ZEISS LSM 990; no spectral array, Airyscan or transmitted-light detector). It uses the same lenses and laser lines; only fluorescence is available on it, and its camera tab is called *Detector*. The scan field is the camera field (512 x 512 pixels on the same grid), so the same spot compares directly with widefield and the spinning disk.

- **Pinhole:** set in Airy units at each channel's detection window (0.2, 0.5, 0.8, 1, 1.5, 2, 3, 5 AU or open); the Light tab shows its size in µm for the lens in use. Smaller pinholes give thinner sections and dimmer images; wide open, the image has no sectioning.
- **Detection windows** instead of filter cubes: DAPI 415–480, GFP 495–550, mCherry 570–630, Cy5 650–730 nm, behind a main beam splitter for all four lines.
- **Scan:** pixel dwell 0.2–32 µs and line averaging 1–16x. A unidirectional galvo scan, calibrated so 512 x 512 at 0.2 µs runs at 13 frames/s bidirectionally, i.e. 6.5 frames/s one way; 1 µs gives 0.36 s per frame. The laser is blanked during the line flyback, and the light dose per frame is power x dwell x pixels x averaging, spread evenly over the scanned square (which bleaches as a square).
- **Line by line, not a snapshot:** each line is recorded at its own time, top line first, so moving the stage during a slow scan shears the picture sideways or stretches and squeezes it vertically, as on a real confocal; single mRNAs are recorded when their line is scanned (no motion blur).
- **Detectors:** GaAsP (QE up to ~45 %, weak beyond 650 nm) or a multialkali PMT (~25 % in the blue). Poisson photoelectrons and dark counts, a gamma-distributed gain with excess noise factor 1.3 (more gain makes the image brighter, not less noisy), gain ~ V⁷ over 400–1000 V, an offset (% of range) that keeps the dark floor above zero, 8- or 16-bit output with saturation. Detector values, the gain scale, the shortest dwell and the 60 % detection-path transmission are *typical values*.
- **Light:** the laser power is the power at the sample (default 5 µW). A note appears when the focused spot excites more than ~10 % of a dye's molecules.
- **Dye saturation:** a molecule cannot be excited faster than it emits (lifetime τ ~ns), so above a peak k τ of ~0.1 (at 63x from ~30 µW) the bright core of the spot flattens. The signal grows less than the power and the in-focus spot widens. The excitation spot becomes h / (1 + s h) (two-level dye, no triplet); the optics tables are built at steps of k τ and the brightness is corrected between them. Bleaching follows the saturated excitation; phototoxicity follows the light.
- **Scan details** *(implemented; Detector tab, behind Show all)*: zoom (the same 512 x 512 pixels over a smaller square: finer pixels, zoom² more light per area, and only that square bleaches; the frame time stays), bidirectional scanning (no flyback: 13 instead of 6.5 frames/s at 0.2 µs, the same light per frame), photon counting (pure shot noise, no gain or offset; the counter's 10 ns dead time, a *typical value*, saturates bright pixels; counts add up over averaging) and integration along the scan line (a pixel sums its light along x at one line height). A readout compares the zoomed pixel with the Nyquist pixel λ / (4 NA) for the lens and window (63x / 1.40: 103 nm at zoom 1 against 93 nm needed, so zoom 1.5 is enough). In photon counting, gain and offset are greyed out.
- **Multi-channel:** sequential frame switching (one laser per frame, ~10 ms between frames) or simultaneous detection (all lasers in one scan, one detector per channel: faster, with cross-excitation and bleed-through). $Z$-stacks move a piezo (~10 ms per step).

### Multi-channel acquisition *(implemented)*

- **Channels:** DAPI (405 nm), GFP (488 nm), mCherry (561 nm) and Cy5 (640 nm), each switched on or off with its own laser power and exposure. With one camera, channels are always recorded one after another.
- **Sequential:** each channel uses its own single-band cube and only its own laser. A cube turret change takes ~0.5 s.
- **Simultaneous excitation:** all channel lasers stay on behind the quad-band dichroic; a fast emission filter wheel (~0.05 s per change) picks each channel's band. Faster, but every dye is lit during every frame, so cross-excitation adds bleed-through (e.g. DAPI, excited at 405 nm, leaking into the GFP channel) and the light dose per dye rises.
- **Transmitted channel:** a brightfield, phase-contrast or DIC frame can join the channels (lamp, condenser and its own exposure). The lasers are off during it; the lamp neither bleaches nor doses cells. The light path switch costs ~0.5 s, and for DIC a motorized analyzer moves out of the fluorescence path and back (another ~0.5 s per image), so DIC does not dim the fluorescence.
- **Display:** false-color overlay (DAPI blue, GFP green, mCherry and Cy5 magenta, transmitted grey: no red next to green, for colour-blind students), each channel auto-contrasted separately, plus a strip of single grey channels. The readout shows photons per molecule of every dye in every channel, the time per multi-channel image and how long each laser lights the sample.

### Photobleaching *(implemented)*

- **Model:** every absorbed photon destroys a molecule with probability Φ_b, so the surviving fraction is exp(−Φ_b · k_exc · t). k_exc is the same excitation rate that sets the image brightness: it follows laser power, the dye's absorption at each laser line (cross-excitation bleaches too) and the field size (at the same power, 100x bleaches (100/40)² ≈ 6x faster than 40x).
- **Bleaching yields** from the photostability of Shaner et al. 2005 (*Nat. Methods* 2:905; time from 1,000 to 500 emitted photons/s per molecule under widefield arc-lamp light): EGFP t½ = 174 s, mCherry 96 s. DAPI has no comparable published value; t½ = 20 s is an estimate (it fades and photoconverts quickly under UV). The Alexa dyes have no value on this scale either: t½ = 300 s (Alexa 488) and 200 s (Alexa 647) are **approximations** (both are more photostable than fluorescein and EGFP). Bleaching is linear in irradiance; above ~100 W/cm² real proteins deviate.
- **Where:** the laser beam is round and Gaussian, $I(r) = I_0\,e^{-2r^2/w^2}$, with its $1/e^2$ radius $w$ = 1.4x the camera field width, so it overfills the camera. The image corners get ~60 % of the center irradiance (uneven illumination, visible in the image), and bleaching is strongest in the middle and reaches the sample around the field. Laser power and irradiance figures are means over the camera field. Light passes through the full depth of the sample, so bleaching is stored as a 2D map per dye over stage coordinates (4 µm grid; the beam is ≥ 90 µm wide). Moving the stage reveals a round, soft-edged bleached spot.
- **Time:** with the shutter open, the sample is lit continuously in real time (live view); closing the shutter stops bleaching and shows the camera's dark frame. In live multi-channel imaging, sequential mode lights each laser only during its own exposure, simultaneous excitation keeps all lasers on.
- **Practice mode:** photobleaching starts switched off, so beginners can learn exposure and power first. Bleaching done so far stays when it is switched off; reloading the page gives a fresh sample.
- **Approximation:** the image is dimmed by the surviving fraction after optical blurring. The same is done for the uneven illumination. Both vary over tens of µm, much more slowly than the blur, so the error is negligible. Not modelled: blinking, recovery, DAPI photoconversion.

### Phototoxicity *(implemented)*

- **Only living cells** (the live-cell specimen) are harmed; fixed cells and beads are not. Always on (independent of the photobleaching switch); the sample's clock keeps running with the shutter closed.
- **Light dose** in J/cm² (irradiance × time), combined over laser lines as a 488 nm equivalent with per-joule weights from U2OS survival after equal doses (Wäldchen et al. 2015, *Sci. Rep.* 5:15348): 405 nm ×40, 488 nm ×1, 561 nm ×1/30, 640 nm ×1/100. DNA-bound Hoechst 33342 photosensitizes: 405 nm ×1.5 more (×60) in Hoechst-stained cells. Only lines that pass the cube's excitation filter count.
- **Where:** the dose follows the same round Gaussian beam as bleaching, so cells next to the field are dosed too. Each cell's dose is read at its center.
- **Thresholds** (488 nm equivalent): mitochondria fragment above 60 J/cm² (early stress, cf. PhotoFiTT: effects at ~60 J/cm² at 475 nm), the membrane blebs above 600 J/cm². Each sign develops over ~60 s after its threshold dose is reached, also in the dark, and does not recover.
- **What this means:** at the default 0.02 mW, 488 nm live view at 100x (~1.8 W/cm²) reaches the first threshold after ~30 s; at 40x after ~3.5 min. Hoechst imaging at 405 nm doses ~60× faster: about 1 s of live view at 100x.
- **Visible signs:** fragmented mitochondria (fission: each tubule falls apart into short rods of 0.5–1.5 µm and swollen puncta with gaps between them; fragments drift 0.1–0.4 µm, turn slightly and vary in brightness, while each cell's total mCherry is conserved) and blebs (4–8 lobed, EGFP-filled bulges reaching 2–4 µm beyond the cell outline; flat domes about as thick as the thin cell edge, adding cytosol only where the cell is not already, so they continue the edge without a seam or a bright spot). They grow in quarter steps, with at most one image update every 3 s; each update renders only the change (a small point cloud with signed amounts) and adds it to the cached specimen spectra (the image is linear in the specimen), so cell bodies and optics are not recomputed.
- **Feedback:** Details shows the dose rate and dose of the most exposed cell in view and how many cells are stressed. With didactic hints on, a warning below the image predicts when the cells in view will reach a damaging dose (shown within 2 minutes of it), and a note explains the damage once it appears. With hints off, students must recognize damaged cells in the image.
- **Photobleaching switch:** off for every specimen at the start (and after a specimen change). Switching it on sets the display range to Manual, so the fading is not hidden by auto-contrast; switching it off returns to Auto contrast.
- **Not modelled:** repair at low dose rates (slow imaging is safer in reality than here), cell-to-cell variation in sensitivity.

### $Z$-stacks *(implemented)*

- **Acquire as Z-stack:** a switch in the *Z & time* tab (like ZEN's *Z-Stack* checkbox). On, the *Acquire* button records the stack; off, it takes a single frame.
- **Range:** students focus to the bottom and the top of the sample and press *Set bottom* / *Set top*, so they must first explore where the information lies. The step is checked against the axial Nyquist step $\lambda / \left(2\,(n - \sqrt{n^2 - \text{NA}^2})\right)$: coarser steps miss detail, much finer ones (> 3x) cost light without adding information. Both are focus-drive travel, with $n$ the index of the liquid actually under the lens (paraxially the drive then moves the focus as in that liquid); with an index mismatch the table also shows both steps in the sample (times `axial_scale`).
- **Cost before recording:** time (all exposures, filter and light-path changes, 0.05 s focus settling per plane), the light on the sample, and the fluorescence left after the stack. Widefield light passes through the whole sample at every plane, so bleaching accumulates and the last planes are dimmer. Live cells collect the stack's dose (phototoxicity).
- **Shutter:** with the shutter closed a stack records dark frames (camera noise only, no light on the sample); the *Z & time* tab warns before recording.
- **Limits:** a warning above 200 frames (planes x channels) and no recording above 600, to keep school laptops responsive.
- **Results tab:** live view stops after recording (as in ZEN), so stacks can be studied without more light. Plane browser, maximum intensity projection, XZ side view, and a table of the settings used. A note explains why a maximum projection does not suit transmitted light.

### Time-lapses *(implemented)*

- **Acquire as time-lapse:** a second switch in the *Z & time* tab, with an interval (*As fast as possible*, 0.1 s to 5 min) and a frame count. Both switches on at once are refused (4D comes later).
- **Real time:** a time-lapse of 60 frames every 10 s takes 10 minutes. The light is on only during the exposures, never between frames, so the same frames bleach the same at any interval; live cells and moving mRNAs keep changing in between. The browser computes ~3-4 frames per second: shorter intervals still show each frame at its own sample time, but the recording takes longer than real time (the Results note says so).
- **Cost before recording:** frames, interval, duration, light-on time, fluorescence left and light dose. The same frame limits as for stacks (frames x channels).
- **While recording:** the live image shows each new frame; the line under *Acquire* counts the frames, the time to the next one and the time left. *Cancel* stops it and keeps the frames recorded so far.
- **Results tab:** frame browser with each frame's time (drag the slider or use ← / → to replay; *Show tracks* draws the tracks over the frame, so each spot can be seen moving along its track), *Tracks (max over time)* (approximate tracks: spots found in each frame and joined to the nearest spot in the next one, no gap closing; each step coloured by its frame's time from blue at the start to yellow at the end, with a colour bar; one channel at a time) and a kymograph along one image row (a still spot is a vertical line, a moving one a wandering line, a bleaching one fades). *Download time-lapse* saves one multi-page TIFF per channel (`GFP_timelapse.tif`) that Fiji opens as a time series with its frame interval, plus the metadata with every frame's time.

### Acquire and Results *(implemented)*

Setting up, acquiring and keeping data are three separate steps, as in acquisition software:

1. **Set up** the microscope in the control tabs (specimen, objective and immersion, light, camera, $Z$ range and step) while watching the live image.
2. **Acquire** (a green button above the control tabs, always visible) takes a real exposure with the current settings: one frame of every active channel, or the planned stack with *Acquire as Z-stack* on. The line under the button always says what a click will record (*one frame: GFP · mCherry (0.35 s)*, *Z-stack: 21 planes x 2 channels (7.4 s)*), or why it cannot (no channel on, no $Z$ range, a stack that would touch the coverslip or has more than 600 frames). With the shutter closed it records dark frames, as the live view shows. Each acquisition bleaches and doses the sample like live viewing. After a frame the live view goes on (*Frame 3 is in the Results tab*); after a stack it stops and the Results tab opens.
3. **Results** keeps every acquisition, newest first (the tab reads *Results (3)*): frames are shown as acquired, stacks with the plane browser, projection and side view, each with its own display settings and a table of what it was acquired with. The last 20 acquisitions are kept, fewer if stacks fill 300 MB of browser memory (a note says so); all are lost when the page reloads. Downloads happen only here.

### Snapshot and Z-stack export *(implemented)*

*Download frame* (Results tab) saves the chosen frame as one ZIP, built only when clicked. Its settings and readouts (fluorescence left, photons, dose) are those of the moment it was acquired; only the display levels and LUT come from the Results tab:

- `image.png`: the picture as displayed in the Results tab (contrast, false colors, chosen channels) with a scale bar. For reports, not for measuring: its 8-bit values depend on the display levels.
- One 16-bit TIFF per channel (`Camera.tif`, or `DAPI.tif`, `GFP.tif`, ...): the raw camera values in ADU, camera offset included. The pixel size at the sample is stored the way ImageJ / Fiji reads it, so measurements come out in µm.
- `metadata.json`: microscope, objective (NA, immersion, working distance, usable NA, aberration), camera (read noise, gain, offset, QE, full well, gain mode), focus and stage position, field of view, acquisition mode and time per image, shutter state; per channel the light (lasers in mW or LEDs in %, cube, irradiance; or lamp and condenser), exposure, binning, pixel size, brightest pixel, saturation, display levels, photons per molecule and fluorescence remaining; for live cells the light dose and stressed cells; and whether `image.png` was drawn with the Hi/Lo LUT (`image_png_lut`). `schema_version` names the layout of the keys (it rises whenever a key is added, removed or renamed), and `typical_values` in the objective, modality and camera sections lists the values that are typical datasheet or literature figures rather than measured on the lab's instrument (e.g. the 40x / 1.20 W working distance); in the camera section it lists the gain mode's typical values.
- `metadata.csv`: the same values as a two-column table (*setting; value*) that opens in Excel, units in the setting name and channel settings prefixed with the channel (`GFP: exposure_ms`). It is `;`-separated with a `sep=;` first line, so Excel splits it correctly in any language setting.

*Download Z-stack* (Results tab) saves the chosen stack the same way: the Results picture as shown (`image.png`), one multi-page 16-bit TIFF per channel (`GFP_stack.tif`, bottom plane first) that Fiji opens as a stack calibrated in X, Y and Z, and `metadata.json` with the settings plus the stack's focus positions, step, Nyquist step (as focus travel and in the sample), duration, light-on time, fluorescence left and added light dose (also as `metadata.csv`). The Z spacing is the focus-drive step, as in a real microscope's file; with a refractive-index mismatch the focal plane moves `axial_scale` times as far in the sample (`z_step_in_sample_um`).

In the browser the ZIP is handed to the page as a `blob:` link (one memory copy) instead of marimo's base64 text, which took ~45 s for a 128 MB stack; downloads now take ~2 s.

### Transmitted light: brightfield, phase contrast, DIC *(implemented)*

- **Which specimens:** the cell cultures, the bead slide and the microspheres. The thick specimens (worm, zebrafish embryo, *Arabidopsis* leaf) and the 100 µm bead block are fluorescence only: their transmitted-light controls are greyed out with the reason.
- **Specimen optics:** cells are phase objects. Refractive indices from tomography (Schürmann et al. 2016): cytoplasm 1.360, nucleus 1.355, nucleoli 1.385, chromosomes 1.39; fixed cells in PBS (1.334) or mountant (1.46), live cells in culture medium (1.337). Delays are computed at 550 nm. A bead slide of 3 µm polystyrene (1.59) and silica (~1.46) beads shows that contrast follows the index difference: silica vanishes in mountant.
- **Lamp and condenser (Köhler):** lamp intensity and condenser aperture (NA up to 0.9). The background per pixel scales with 1/magnification², so each microscope starts at a lamp setting that fills about half the camera range with its default lens (both microscopes start at 40x: 30 %); at lower magnification the lamp must be turned down. Closing the aperture raises contrast and depth of field but costs resolution and light. The lamp is treated as harmless (no bleaching, no dose).
- **Cells (fast path):** weak-object transfer functions for partially coherent light, slab by slab through the cell, so defocus, aperture and immersion aberration all act on the image. A focus change only recombines cached slab spectra (~45–75 ms per frame in the browser).
- **Beads (exact path):** beads delay light by 4–9 rad, far beyond the weak-object model. Their image is computed once per bead type by multislice propagation through the sphere and Abbe imaging over the condenser directions, then stamped at each bead.
- **Phase contrast:** separate Ph1 / Ph2 / Ph3 objectives and a condenser turret. The objective's ring advances the direct light by a quarter wave and passes 25 % of it (positive, dark contrast), giving the typical halos and shade-off. A wrong annulus loses the effect.
- **DIC:** Nomarski prisms shear the beam by 0.4 λ/NA at 45°; the bias slider runs from −λ/4 to +λ/4 (0 = darkest background, edges bright on both sides; the sign flips the shadow side). Polarizer and analyzer pass 35 % of the lamp light. Beads use an exact 2D patch (a DIC image is not round).
- **Not modelled:** darkfield (an annulus outside the objective NA gives a black image), Köhler misalignment, strong scattering in thick tissue.

### User interface *(implemented)*

The layout follows usability research on progressive disclosure (Nielsen Norman Group), the workflow tabs and *Show All* mode of ZEISS ZEN, and the PhET guidelines for teaching simulations (few controls, in small groups, separate from the play area).

- **Always visible:** coarse and fine focus (also ← / → anywhere on the page, Shift for coarse), shutter, light path (fluorescence / transmitted light) and *Acquire*; on the right, the image, channel thumbnails, histogram and the time and dose readouts.
- **Screen size:** the image takes the width next to the control panel (up to 800 px on wide screens, shown from the same 512 x 512 simulation, so no extra computing) and stays pinned in view while the panel scrolls, but only in windows at least 760 px tall, where the controls below it stay reachable. On narrow screens it moves above the panel. Notes under the image have a fixed height with their own scroll bar, so nothing below jumps when a note appears.
- **Channel thumbnails:** in multi-channel images every channel is also shown on its own in grey, two per row; a click shows that channel alone in the image (grey on black is the best way to judge its levels), a second click the merge. In Results, a download saves the picture as shown.
- **Workflow tabs:** *Settings* (specimen, microscope, photobleaching, didactic hints, Show all), *Objective* (lens, immersion medium), *Light* (channels with laser power and exposure, or lamp, condenser and DIC bias; on the confocals the pinhole), *Camera* (camera facts, binning; on the point-scanning confocal *Detector*: detector, gain, offset, bit depth, dwell, averaging, frame time), *$Z$-stack* (Acquire as Z-stack, range, step, cost). The open tab stays open while settings change. *Acquire* sits above the tabs.
- **Show all** (off by default): reveals sequential / simultaneous excitation, the condenser aperture and camera binning. Hidden, they keep their defaults; one changed and then hidden is named in a note, so nothing changes the image unseen.
- **Hidden vs. greyed out:** controls of the inactive mode are hidden. A control that cannot be used for a physical reason is greyed out with the reason underneath: the immersion medium of a lens working farther from the coverslip than a drop can bridge, the DIC bias without the DIC prisms, transmitted light on the confocals, exposure and binning on the point scanner. *Acquire* is never greyed out: the line under it gives the reason instead.

### Specimens & labels

Specimens are procedural 3D volumes, reproducible from a seed:

- **Available:** adherent cultured cells (U2OS-like, ~50 % confluent) with DAPI-stained nuclei, EGFP-labeled vesicles and cytosolic mCherry; a slide of sub-resolution multi-color beads (each bead carries all three dyes); 3 µm polystyrene and silica microspheres in water or mountant (see *Transmitted light*).
- **Cell-to-cell variation (biology-grounded):** spread area varies log-normally (median ~1,250 µm²) with irregular outlines and lamellipodia; cells are in G1/S/G2 (DAPI signal from 2N to 4N, larger nuclei in G2) or ~5 % in mitosis (rounded, with a metaphase plate or two anaphase plates). Nuclei have grainy chromatin, 1-4 DAPI-poor nucleoli, a brighter rim and heterochromatin foci. mCherry is mostly cytoplasmic (nuclear level 15-35 % of the cytoplasm, modeled in 3D) and mimics transient transfection: ~30 % of cells do not express it and expression varies ~10-fold between the rest. Stain textures are smoothed random noise, so they have no preferred direction. Vesicles cluster around the nucleus. Simplification: mitotic cells are capped at 6.5 µm height (real: 12-18 µm) to limit the number of simulated depth planes.
- **Live cells:** the same kind of culture (interphase only) with live-cell labels: Hoechst 33342 nuclei (cell-permeant, unlike DAPI), cytosolic EGFP from a stable line (~3 % silenced cells, ~1.5-fold spread) and mitochondria with matrix-targeted mCherry. Mitochondria are smooth random tubules (median ~3 µm, 0.8-12 µm; ~0.15 µm of tubule per µm² of cell, ~200 µm per cell), denser around the nucleus and spread over the cytoplasm height. They are drawn as chains of points 0.1 µm apart, so each tubule is as thin as a point (real: ~0.3 µm, close to the resolution limit).
- **Cytoskeleton (fixed cells):** the same interphase cells with DAPI nuclei, phalloidin–Alexa 488 on actin and anti-tubulin–Alexa 647 on microtubules (Cy5 cube). 150–250 microtubules per cell grow from a centrosome beside the nucleus, curve gently, pass over the nucleus, run along the cell edge for 1–4 µm and stop (~400 dyes/µm). 10–40 straight stress fibres per cell lie near the glass along the cell's long axis (~2,000–5,500 dyes/µm), 0–4 thinner cap fibres arch over the nucleus, and a diffuse cortex fills the cell, brighter at its edge and nearly absent from the nucleus. Filaments are 7–25 nm thick, far below the resolution, so they are stored as polylines (float32) and drawn on demand as lines of points at least two per grid pixel: each segment is cut into equal pieces whose dye content sits at their centers, so the total is exact at every magnification and no vertex is counted twice. Their apparent width is the PSF's (~0.5 λ/NA: ~0.2 µm at NA 1.4, ~1.1 µm at NA 0.3).
- **Thick bead block:** a 100 µm thick gel (water, $n = 1.33$) with sub-resolution beads at random 3D positions, separate beads for DAPI, EGFP and mCherry (one bead per 400 µm³ per color, ~176,000 per color over an 840 × 840 µm block). Focusing through it shows how widefield haze from every depth fills the image, and how it changes with the objective's NA.
- ***C. elegans* (live adult):** a hermaphrodite ~1 mm long, paralysed with levamisole on an agarose pad and lying on its side in a gentle curve (the stage travels ±450 µm for this specimen, so head and tail are reachable). The coverslip presses it gently, so its cross-section is an oval with the area of the free ~60 µm worm (height ÷ width 0.7: ~72 µm wide in the image and ~50 µm high); the flatter underside brings ~1.4× more of the muscle next to the glass into one focal plane. The anatomy follows WormAtlas: the pharynx with its two bulbs, the nerve ring and head ganglia, a ventrally shifted intestine around a narrow lumen (with a granule-free zone along it), a thin whip-like tail, and four body-wall muscle quadrants under the cuticle, two cells wide, between the lateral lines and the dorsal and ventral cords. Labels: *myo-3p::GFP* in the 95 muscle cells; histone-mCherry in all 959 somatic nuclei, placed by tissue (multicopy transgenes are silenced in the germline); and gut granule autofluorescence (~14,000 granules, 1–2.5 µm). The muscle cells are staggered spindles with slanted ends, so neighbouring rows meet in a diamond pattern; each cell has its own brightness, a dim line at its junctions, a dark void where its nucleus excludes the cytosolic GFP, slightly wavering edges, and striations every 1.2–1.5 µm (the sarcomeres, ±35 % and slightly oblique) that sharpen into view at 40× and above. Stripes finer than a camera pixel are averaged away rather than drawn, so at 10× they blur into an even glow, as they would through a real objective, instead of producing moiré. Nuclei are not uniform balls: about two-thirds of the histone is spread evenly and the rest sits in small chromatin clumps, more of them near the nuclear envelope, around a dark nucleolus. Intestinal nuclei are large ovals (~8.5 × 6 µm) along the body axis with a prominent nucleolus; muscle, hypodermal and neuronal nuclei are smaller (~2–4 µm), round and denser. Gut granules vary in size and brightness (log-normal), larger ones have a brighter core, and none sit in the lumen or inside nuclei. The autofluorescence has a broad spectrum (an effective "dye": excitation 0.87 at 405 nm, 0.26 at 488 nm and 0.03 at 561 nm), so per granule the GFP channel shows ~20 % and the mCherry channel ~1 % of the DAPI channel's signal. Since the worm carries no blue dye, everything in the DAPI channel is autofluorescence. Muscle and gut are drawn as exact Z intervals through each pixel in body coordinates, and nuclei and granules as vectorized sphere sets, so a chunk of planes is drawn in ≤ 0.1 s. Simplifications: the flattening is a plain oval squash (no flat contact patch; muscle and hypodermis thin out where it squeezes them), dense bodies, cuticle autofluorescence and pharyngeal muscle are absent, and each pixel shows one stripe pattern for the whole muscle thickness. Not modelled: germline, embryos, transmitted light, phototoxicity.
- **Zebrafish embryo (48 hpf, live):** a PTU-treated embryo (no pigment) anaesthetised with tricaine and embedded on its side in 1 % low-melt agarose in E3 (refractive index ~1.33). It is ~3 mm long, so one 10x field (~330 µm) shows a tenth of it (the stage travels ±1,650 µm), and ~160 µm thick from left to right: the yolk and the eyes rest on the coverslip, and the 63x oil objective (working distance 0.14 mm) cannot focus through all of it. Anatomy (ZFIN; Kimmel et al. 1995; Isogai et al. 2001): head and eyes (a darker lens), the yolk ball and the yolk extension, the notochord with the neural tube above it, and 33 chevron-shaped somites ('<', tip forward) separated by myosepta. Labels: *fli1a:EGFP* in the vessels (dorsal aorta, posterior cardinal vein, the caudal artery and vein with their plexus, an intersegmental vessel on each side of every somite boundary rising to the paired DLAVs, head vessels near the midline and the heart tube); each vessel is a thin (~1 µm) endothelial wall around a dark lumen, so in focus it shows two bright edges, and the wall is a mosaic of endothelial cells (~30 × 12 µm) with their own brightness, faint junctions and a brighter bulge at each nucleus; *mylpfa:mCherry* in the fast muscle of each somite, under the unlabeled skin and slow-muscle layer, as fast fibres (~7 µm wide, four layers on each side) running along the body from myoseptum to myoseptum, with dim lines between fibres, fibre-to-fibre brightness and three dark elongated nuclei per fibre (fast fibres are multinucleate); and the yolk's strong autofluorescence (an effective broad "dye": excitation ~1 at 405 nm, 0.45 at 488 nm and 0.07 at 561 nm, emission peak 525 nm), so per molecule the DAPI channel shows ~80 % and the mCherry channel ~14 % of the GFP channel's yolk signal. A dim autofluorescence of all tissue shows the eyes and the notochord. The left and right intersegmental vessels lie on top of each other, ~36 µm apart in depth: focusing separates them. Body, eyes and muscle are exact Z intervals computed from the body profiles, the yolk two ellipsoids, and the vessels ~150 hollow tubes (exact Z intervals of the wall); fibre and endothelial patterns are analytic (random values looked up per cell, nothing stored), average exactly 1 so no dye total changes, fade where they are finer than the drawing grid, and are computed only for the planes being drawn. The embryo is built in ~10 ms and a chunk of 8 planes drawn in ≤ 0.6 s (muscle at 10x). Each dye spans only its own depth (vessels ~62 µm, muscle ~87 µm, autofluorescence 160 µm), so one color at 10x needs ~330 MB. Simplifications: each muscle layer is one fibre deep, fibres run straight along the body (no helical angle) and their sarcomere striation is not drawn. Not modelled: blood flow and heartbeat, vessels far from the midline (the common cardinal vein over the yolk, lateral head and eye vessels), fins, otic vesicle, brain ventricles, transmitted light, phototoxicity.
- **Arabidopsis cotyledon (live):** a seed leaf of a 7-day-old seedling in water under a coverslip, upper (adaxial) side on the glass. It is ~108 µm thick and ~880 µm wide, so tissue fills the field at every magnification (the stage travels ±200 µm), and the 63x oil objective (working distance 0.14 mm) reaches ~104 µm deep, nearly through all of it. Layers from the glass up: the adaxial epidermis (0–12 µm) of jigsaw-shaped pavement cells (~55 µm across) with stomata (two kidney-shaped guard cells, ~21 µm long, around a lens-shaped pore whose width varies from stoma to stoma; their blunt ends meet in a septum at each pole; each guard cell holds a small nucleus and a few chloroplasts), one layer of upright palisade cells (13–50 µm), two layers of rounded spongy cells (52–96 µm) and the abaxial epidermis (97–108 µm). Labels: *35S::GFP-LTI6b* in every plasma membrane (seen from above, the two touching membranes of neighbouring cells draw the outlines; their brightness varies ±25% from wall to wall and cell to cell; the flat membranes above and below each cell add an even glow); *UBQ10::H2B-mCherry* in every nucleus (size varies ±15%; pavement-cell nuclei are large and flattened, pressed against the inner wall beside the big central vacuole; inside each nucleus most histone is spread evenly, ~12% sits in 6–10 bright chromocenters near the nuclear edge and the rest in small speckles, and the nucleolus holds none, so it is a dark hole; the total histone per nucleus stays the same); chlorophyll in ~150,000 lens-shaped chloroplasts (4–6 µm across, oblate spheroids lining the walls of mesophyll cells, a few small ones in guard cells; an effective broad "dye" emitting at ~680 nm and excited by every laser: 0.76 at 405 nm, 0.94 at 488 nm, 0.70 at 561 nm, 0.39 at 640 nm), so it appears in the mCherry and Cy5 channels and its out-of-focus light hazes the deep layers; and the blue autofluorescence of the upper epidermis's cell walls (phenolics, brightest in the outer wall and the guard cells; excited at 405 nm, almost not at 488 nm). The cells are exact Z intervals per pixel, from maps of which cell each pixel belongs to (computed in tiles fixed to the leaf and kept, so moving the stage computes only the tiles that come into view); the jigsaw comes from a Voronoi pattern of cell centers in a gently warped plane, with lobes on each wall (a sine wave plus a second harmonic, with a depth that varies from wall to wall, so the lobes interlock unevenly). The leaf is built in ~100 ms; one color at 10x needs ~120–250 MB. Scattering is included only as an average light loss and glow (see *Light lost in the sample* above). Not modelled: refraction and scattering at the individual air spaces (real deep layers look blurrier), veins, trichomes, pavement-cell chloroplasts, autofluorescence of the lower epidermis, the two-band shape of chlorophyll excitation, transmitted light.

| Label | Target | Excitation line | Status |
|-------|--------|-----------------|--------|
| DAPI, Hoechst 33342 | DNA (nuclei) | 405 nm | Built in |
| EGFP | Proteins | 488 nm | Built in |
| Alexa Fluor 488 | Phalloidin (actin) | 488 nm | Built in |
| mCherry | Proteins | 561 nm | Built in |
| Alexa Fluor 647 | Antibodies (anti-tubulin) | 640 nm | Built in |
| Alexa Fluor 568 | Antibodies | 561 nm | Planned |
| MitoTracker (red / deep red variants) | Mitochondria | 561 / 640 nm | Planned |

---

## Development Setup

Requires Python 3.12 or newer (the project is tested with 3.13). The commands below are for Windows; on other systems, use the equivalent `python3` / `bin` paths. Working on two computers, and where the project stands: [docs/PROJECT.md](docs/PROJECT.md) §9 and §1.

```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
```

`uv.lock` pins the exact version of every package (GitHub Actions installs from it). To get exactly these versions locally, run `.venv\Scripts\uv sync --extra dev` (it replaces the packages in `.venv`). After changing the dependencies in `pyproject.toml`, run `.venv\Scripts\uv lock` and commit `uv.lock`. The browser version's own versions (marimo, Pyodide and the numpy, scipy and pillow that come with Pyodide) are written to `site/build-info.json` by every build.

Start the interactive microscope locally (opens in your web browser):

```
.venv\Scripts\marimo run app\microscope_app.py --no-sandbox
```

Build and preview the browser (WebAssembly) version that students use:

```
.venv\Scripts\python scripts\build_web.py
.venv\Scripts\python -m http.server --bind 127.0.0.1 -d site 8000
```

Then open http://127.0.0.1:8000. GitHub Actions runs the tests and this build for every pull request; publishing to GitHub Pages is switched on with the repository variable `DEPLOY_PAGES = true`.

End-to-end browser tests (`tests/browser/`) open the browser version in a headless Edge or Chrome and use it like a student: the app starts, every specimen loads, every objective, filter cube and condenser position gives an image, multi-channel, the arrow-key focus, acquiring a frame and a Z-stack, the Results tab with its projections, and the download from there. The browser runs 32-bit Python (Pyodide), where some numpy calls fail that pass in the normal tests; the page then shows no error, the image simply does not change. Each browser test therefore also fails on any Python error in the browser and prints its traceback. They take a few minutes, so plain `pytest` skips them:

```
.venv\Scripts\python -m pytest tests\browser --browser             (builds site\ first)
.venv\Scripts\python -m pytest tests\browser --browser --site site (uses the existing build)
```

GitHub Actions runs them for every pull request on the site it has just built; screenshots of failures are kept with the run (Artifacts, `e2e-screenshots`). No extra package is needed: the tests drive the browser through its DevTools protocol with `websockets`, which comes with marimo. Set `BROWSER_PATH` if Edge or Chrome is installed somewhere unusual.

Check the physics against closed-form theory and redraw the paper's validation figures (needs matplotlib, development only; the same checks run in pytest via `tests/test_validation.py`):

```
.venv\Scripts\python -m pip install -e ".[validation]"
.venv\Scripts\python validation\make_figures.py
```

The figures go to `validation/figures/` (not tracked by git); give another folder as an argument to write them elsewhere.

Measure a real camera's gain, read noise, offset and full well (photon transfer curve) from a dark TIFF stack and flat-field stacks at increasing brightness (instructions at the top of the script):

```
.venv\Scripts\python scripts\photon_transfer.py dark.tif flat_*.tif --roi 512
```

---

## How to Cite

If you use the simulator in teaching or research, please cite it: see [CITATION.cff](CITATION.cff),
or use the **"Cite this repository"** button on the GitHub page (APA and BibTeX).

## Licence

Copyright (c) 2026 Johannes Wilbertz, IGBMC (CNRS UMR 7104, Inserm U1258, Université de Strasbourg).

- **Code:** BSD 3-Clause licence, see [LICENSE](LICENSE).
- **Educational text, documentation and figures** (the help texts in `didactic_help.py`, this README, `docs/`, figures): CC BY 4.0, see [LICENSE-docs.md](LICENSE-docs.md). Teachers may reuse and adapt them with credit.
