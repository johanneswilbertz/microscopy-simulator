# Plan: one shared nosepiece, then spinning-disk and point-scanning confocal

*Agreed with the user on 2026-12-16. Status 2026-12-19: S1, B23 and B22 are merged and live; the
confocal engines C0b and C0c are done, B22d fixed, and the spinning disk (C2a) is the first visible
confocal. C1a (the point-scanning confocal, physics and app) is done; C1b part 1 (the scan
details' physics, 2026-12-20) is in its PR, part 2 (their controls) next; C2b stays optional (next steps in [AUDIT_2026-12.md](AUDIT_2026-12.md) §1). Work proceeds one phase at a time
(one branch and pull request each), with the user's OK before every next phase (CLAUDE.md).
Phase IDs are stable: use them in branch names and PRs. Values marked **to verify** are datasheet
or literature estimates that stay placeholders until the user supplies figures.*

**Order:** S1 → B23 → B22 → C0b → C0c → C2a → C2b → C1a → C1b; later C1c, C3.

| ID | Phase | What the student gets |
|---|---|---|
| **S1** | One shared nosepiece; the AxioObserver becomes the "LED widefield microscope" | A simpler choice: two widefield microscopes that differ only in the light source |
| B23, B22 | Already queued (AUDIT) | B22: image quality falls with depth in thick samples |
| **C0b** | Confocal PSF engine (no UI) | – |
| **C0c** | Confocal version of the thick-specimen engine | – |
| **C2a** | Spinning disk (CSU-W1 type, sCMOS camera) | Sectioning at camera speed; pinhole size in Airy units per lens |
| C2b | Disk details (optional) | Stripes at very short exposures; disk bypass (ask then) |
| **C1a** | Point-scanning confocal (LSM 990-inspired) | Pinhole trade-off, PMT/GaAsP noise, slow frames |
| C1b | Scan details (behind *Show all*) | Zoom, bidirectional scan, photon counting, dye saturation |
| C1c, C3 | Later | Scan skew of moving samples (after T1/N1); start-up microscope chooser |

---

## 1. Decisions (user, 2026-12-16)

- **Widefield microscopes:**
  - The teaching microscope stays as it is.
  - The Zeiss AxioObserver Z1 becomes the **"LED widefield microscope"**. It is identical to the
    teaching microscope except for its fluorescence light source: Colibri-7-type LEDs with the
    multiband cube (set 90 HE), switching channels by switching LEDs.
  - Both use the same lenses and the same teaching sCMOS camera. The ORCA-Flash4.0 LT preset and the
    WD lens set leave the app (5x, 10x/0.45, 20x/0.80, 63x/1.40 WD 0.19, 63x/1.20 W, 100x/1.40).
- **One shared nosepiece for every microscope:** 10x/0.30 (+Ph1), 40x/0.75 (+Ph2), **new 40x/1.20 W**
  (C-Apochromat type, as on the lab's LSM 990), 63x/1.40 Oil (+Ph3), 100x/1.45 Oil.
- **Point-scanning confocal (LSCM):** inspired by the lab's ZEISS LSM 990.
  - Included: inverted stand; 405/488/561/640 nm lasers; galvo scanner (~13 fps bidirectional at
    512 x 512); GaAsP and conventional multialkali PMT detectors; piezo Z.
  - **Excluded** (too much for students): the 32-channel spectral array and unmixing, Airyscan,
    Lightfield 4D, AI Sample Finder, Definite Focus, the incubation chamber, the eyepiece LED source.
- **Spinning disk:** Yokogawa CSU-W1 type (50 µm pinholes, 500 µm pitch (to verify; the brochure says only "wider" than the CSU-X1), microlens excitation),
  with the shared sCMOS camera (no EMCCD).
- **Order:**
  - S1 comes first: it halves the lenses B22 must handle, and it removes the "each lens on one
    microscope" rule the confocals would break anyway.
  - Confocal comes after B23 and B22, and the spinning disk before the LSCM.
  - B22 designs its depth-dependent aberration and light loss as inputs that both widefield and
    confocal PSFs take.
- **H4** (paste the lab's camera measurements): now applies to the one shared camera; ask when the
  measurements exist. `scripts/photon_transfer.py` stays.

## 2. Why this is also faster

- **Shared optics tables, where the light is the same:** the engine caches PSF/OTF tables by
  `ImagingSetup` (objective, wavelength, pixel size, lens medium).
  - With the same lenses and camera everywhere, both widefield microscopes use the same field and
    stage grid, and the transmitted-light optics are shared.
  - The fluorescence tables are *not* shared: set 90 HE's emission bands give other detected
    wavelengths than the teaching cubes, so a microscope switch rebuilds them, as before S1
    (corrected 2026-12-16 after S1 measured it).
- **Less memory, fewer lenses:** the 20x/0.80 WD lens (~285 MB per color) goes, and fewer lenses
  compete for the 400 MB cache budget. The new 40x/1.20 W is undersampled by the 6.5 µm pixels and
  needs the same 2x2 subpixel grid, so it costs about as much as the old 20x; three colors on it can
  still show "Large setup".
- **One diffraction integral per lens and medium:** a confocal PSF is built from the same widefield
  Debye profiles (`psf.ScaledProfiles`) at the excitation and detection wavelengths. The expensive
  integral is shared by the widefield, disk and LSCM views of a lens.
- **Shared plane spectra (C0b):** the rasterized, Fourier-transformed specimen depends only on the
  sampling grid. Keyed by the grid, it is reused when switching between widefield and confocal at the
  same lens and stage position; only the OTF tables are new.
- **Fewer tests:** the ORCA and WD-lens tests go, so the suite and CI run shorter.
- **Confocal views share less than widefield:** the confocal benefits above (one Debye integral,
  shared plane spectra) hold per lens and dye; every pinhole step still needs its own OTF tables.

## 3. Physics model of the confocals (shared base, C0)

**Key fact:** for incoherent fluorescence, a confocal or spinning-disk image is still linear and
shift-invariant in 3D, `I(z_f) = sum_j F_j (*) h(z_j - z_f)`, exactly the sum in
[imaging.py](../src/microscope_sim/imaging.py). Only the PSF `h` changes. So the rasterization, the
per-|dz| OTF tables, the focus-image cache, the slab engine and the previews all stay. Confocal means
**new PSF tables plus new photon and detector bookkeeping**, not a new renderer.

1. **Point-scan PSF:** `h_c = h_exc(λ_laser) · [h_em ⊗ P](λ_det)`. P is the pinhole disk projected
   into the sample (radius = pinhole diameter / 2 / total magnification).
   - Both factors come from the existing radial Debye integral (`psf._radial_psf_blocks`,
     `ScaledProfiles`).
   - The disk convolution of a radial profile is one fixed ring-overlap matrix K(r, r'; a): the arc
     of the circle of radius r' inside the disk at distance r. It is the same for every z, so it is
     one BLAS product per block of planes.
   - **Normalization (keeps today's units, "fluorophore-equivalents"):** `h_exc` has a plane integral
     of 1 (the share of a molecule's frame excitation spent at each scan pixel); `[h_em ⊗ P]` is the
     fraction of the emission spot that passes the pinhole (0 .. 1).
   - The in-focus plane sums to the pinhole transmission; defocused planes sum to less. **That
     shortfall is the optical sectioning, with no extra code.**
2. **Spinning-disk PSF** (C2a, [spinning_disk.py](../src/microscope_sim/spinning_disk.py)): averaged over
   the disk's motion, with the microlens focusing into each pinhole's centre,
   `h_sd(q, d) = h_em(q, d) / E_em · Σ_L [P ⊗ h_exc / E_exc](q − L, d)` over the pinhole lattice L.
   - The term L = 0 is the single-pinhole confocal.
   - The L ≠ 0 terms are **pinhole crosstalk**: far from focus they tend to fill factor (π·25²/500²
     ≈ 0.8 % for a CSU-W1, to verify) × widefield. So the disk's sectioning weakens in dense thick samples (zebrafish,
     bead block).
   - The lattice sum is averaged over angle (assumption; invisible at teaching level).
3. **Airy units:** 1 AU = 1.22 λ_det / NA at the sample.
   - The disk's fixed 50 µm pinhole is 1.1 AU at 100x/1.45 and 1.7 AU at 63x/1.40, but 2.3 AU at 10x/0.30 and 40x/1.20 W (at 525 nm, with each lens's NA; an oil lens in a watery sample uses a lower NA, the pinhole keeps its size), so the
     disk sections well only with high-magnification lenses.
   - A readout shows the size per lens and color; it is the lesson an adjustable LSCM pinhole hides.
4. **Thick specimens** ([slab_imaging.py](../src/microscope_sim/slab_imaging.py)):
   - The near slab uses the confocal OTFs (same code path).
   - The far haze is `haze_transfer` × the collected fraction g(z), one scalar per plane offset in
     `_assemble_haze_table`:
     - point scan: g = min(1, A_pinhole / (π R(z)²)), R = |z| tanθ;
     - disk: add the fill factor.
   - The near-slab half width may shrink for confocal (measure; memory can only get smaller).
5. **Photon budget** ([photon_budget.py](../src/microscope_sim/photon_budget.py)):
   - The mean irradiance over the lit field is P_sample / A_field. The dose time is the frame time
     (LSCM) or the exposure (disk).
   - Disk (C2a): the unit spreads the laser over its lit field (17 x 16 mm on the disk), of which the
     camera field gets A_camera / A_lit; excitation throughput 50 % and emission transmission 75 % (to
     verify). Default 1 mW: the widefield default's irradiance on the camera field.
   - LSCM: frame time = lines × (pixels × dwell / scan efficiency + flyback), halved when scanning in
     both directions. Calibrated so that 512 x 512 at the minimum dwell is ≈ 13 fps.
   - The peak spot irradiance is shown as a readout.
6. **Bleaching and phototoxicity:** the existing 2D dose maps
   ([bleaching.py](../src/microscope_sim/bleaching.py), [phototoxicity.py](../src/microscope_sim/phototoxicity.py))
   stay valid.
   - In one-photon scanning every plane gets the same integrated light, so a confocal bleaches above
     and below focus just as widefield does (a misconception to teach).
   - Field shapes: an even square for the LSCM (new `ScanField` next to `illumination.FlatField`), an
     even disc for the disk.
   - Per *detected* photon, the pinhole and the detector QE need more dose, hence more bleaching.
7. **Depth (from B22):** attenuation acts on excitation and emission.
   - In confocal the pinhole rejects scattered emission; in widefield it adds haze. Done in C0b (A5):
    ballistic exp(-z/l_exc - z/l_em), glow dropped; scattered excitation not modelled.
   - The 40x/1.20 W vs 63x/1.40 Oil comparison in thick aqueous samples then works on every microscope.

## 4. Technical checks (user, 2026-12-16): part of the design and the tests

1. **Open-pinhole limit.**
   - As the pinhole opens, `[h_em ⊗ P] → 1` over the PSF, so `h_c → h_exc` alone: no detection
     resolution and no sectioning. It is **not** `h_exc · h_em`.
   - Tests:
     - the plane-integrated intensity becomes independent of z (widefield-like haze) as the pinhole
       opens;
     - the in-focus signal rises monotonically with pinhole size, and every plane integral stays ≤ 1;
     - the axial width of the plane-integral curve grows monotonically with pinhole size;
     - a disk with fill factor → 1 loses its sectioning too.
2. **g(z) bounded and continuous.**
   - g(z) ≤ 1 everywhere.
   - At the near/far hand-over, the geometric g is matched to the plane integral of the exact
     confocal PSF at that defocus, so the near-weight ramp blends two equal values.
   - Tests:
     - the exact and haze plane integrals agree within 2 % across the ramp;
     - a Z-stack and an XZ side view of a uniform thick slab are smooth and monotonic, with no step
       above 0.5 % at the hand-over planes.
3. **Simultaneous two-channel detection on the LSCM (C1a).**
   - All selected lasers are on at once. The main beam splitter reflects the laser lines, and a
     secondary dichroic splits the emission between two detectors (e.g. a GaAsP detector at
     490-550 nm and a PMT at 570-650 nm). Each window is a `FilterCube`-like band in `presets.py`.
   - A detector's signal per dye = sum over the lasers of `spectra.relative_excitation` × the emission
     fraction in its window: the existing `spectra.py` products, with no unmixing. So cross-excitation
     (488 nm on mCherry) and bleed-through (the EGFP tail in the red window) appear as on the real
     instrument.
   - Sequential mode (frame switching) lights one laser per detector frame.
   - Tests: bleed-through > 0 in simultaneous mode and close to the widefield sequential values in
     sequential mode; the detector windows do not overlap.
4. **Water and oil, working distance, focal shift (S1, where the 40x/1.20 W arrives).**
   - Tests that switch 40x/1.20 W ↔ 63x/1.40 Oil ↔ 100x/1.45 Oil at the same specimen and stage:
     - the applied medium is kept on an objective change (B13), so a water lens under oil, or an oil
       lens under water, reports a mismatch with its aberration;
     - an air gap where a drop cannot bridge;
     - the working-distance clamp (`focus.limit_focus_position`, lens contact);
     - the focal-shift scale n_sample / n_lens (water lens into water ≈ 1.00, oil lens into water
       ≈ 0.88);
     - `focal_plane_um` is consistent after each switch.
5. **Linear regime and saturation boundary.**
   - C0, C2 and C1a assume linear excitation (k_exc ≪ 1/τ_fluorescence) and linear detection below
     clipping.
   - `photon_budget` reports the peak spot irradiance and the excited fraction k_exc · τ. C1a shows a
     note above 10 % (the linear model then overstates the signal).
   - C1b models saturation, S ∝ kτ / (1 + kτ). Its tests: onset where k_exc · τ ≈ 0.1-1, signal
     sub-linear in laser power above it, resolution loss at high power.
   - `point_detector.py` tests (C1a): clipping at 0 and at 2^bits − 1, the offset keeps the noise
     floor above 0, the saturated fraction is reported.

## 5. Phases

**S1 `feat/s1-one-nosepiece`** (simplification, before B23)
- `presets.py`:
  - one shared `OBJECTIVES` list; add `40x / 1.20 W` (working distance and parfocal error **to
    verify**, C-Apochromat 40x/1.2 W datasheet); remove the WD lenses;
  - the LED microscope keeps `led_source`, `filter_cube_names` and `lamp_default_percent`, takes
    `SCMOS_CAMERA` and is renamed "LED widefield microscope";
  - `ORCA_FLASH4_LT_CAMERA` removed (`Camera.qe_curve` support stays: it is generic);
  - the LED and lamp defaults checked at 40x (B14).
- `AcquisitionSettings.microscope_name`: the lens no longer tells the microscope. It replaces the
  `presets.microscope_of(objective_name)` calls in `microscope.py`, `snapshot.py` and the app.
- App:
  - one objective dropdown instead of one turret per microscope;
  - the microscope menu still resets the imaging settings (B9), but now keeps the objective, since
    every microscope carries it;
  - one camera text in the Camera tab.
- Help texts: microscope, objective, LED notes, the new lens.
- Tests:
  - the microscope-model and LED tests rewritten for "same lenses and camera, LED vs laser";
  - the ORCA tests removed;
  - channel, imaging and snapshot tests adjusted;
  - new: both widefield microscopes give the same transmitted-light image, and a similar default
    fluorescence brightness;
  - technical check 4;
  - browser tests renamed, with the shorter lens list.
- Docs: the README hardware section and any figure that shows a removed lens; HANDOFF §4; AUDIT H1-H4.

**B23, B22** as queued in AUDIT (B22: design first). Its per-depth pupil phase and attenuation are
designed as inputs that the confocal profiles can also take.

**C0b `feat/c0-confocal-psf`** (engine only, no UI)
- New `confocal.py`: pinhole projection, Airy units, ring-overlap matrix; the confocal table is an
  ordinary `ScaledProfiles`, so `PixelIntegrator` and `OtfBuilder` are reused. (The disk crosstalk
  term moved to C2a, its own module: AUDIT C0b.)
- `ImagingSetup` gains `confocal: ConfocalOptics | None` (laser wavelength, pinhole AU; None =
  widefield): new cache keys, widefield keys unchanged.
- `ProfileBuilder` adds the excitation-wavelength rows to the shared integral (own tables for a wrong
  immersion medium and, at depth steps, for the laser's own travel: AUDIT A1, A2).
- Plane spectra keyed by the grid; quick preview with Gaussian confocal widths and g(z).
- Tests: technical check 1; the invariants in §7.

**C0c `feat/c0-confocal-thick`**
- The far-haze weight g(z) and the near-slab plan for confocal (technical check 2).
- Memory and timing tests: bead block, worm and zebrafish at 10x and 63x.

**C2a `feat/c2-spinning-disk`** (first visible instrument)
- `MicroscopeModel("Spinning disk (CSU-W1)", modality="spinning_disk")` with the shared lenses, the
  teaching lasers and the sCMOS camera.
- Preset `CsuDisk`: pinhole disk, lit field (brochure), excitation throughput and emission transmission
  (to verify). Done 2026-12-18 (AUDIT C2a part 2).
- The Light and Camera tabs work as today (power, exposure, binning, sequential channels).
- New readout: "Pinhole 50 µm = x.x AU" for this lens and color.
- Transmitted light greyed out with its reason; a `modality` block in the metadata; help entries.

**C2b `feat/c2-disk-details`** (optional)
- Stripes when the exposure is shorter than ~2 disk sweeps.
- A disk bypass (widefield) switch behind *Show all* (ask then).

**C1a `feat/c1-lscm`** (LSM 990-inspired, shared lenses)
- New `point_detector.py`:
  - multialkali PMT QE ~25 %, GaAsP ~45 % (to verify);
  - Poisson photoelectrons, then a gamma-distributed gain (excess noise factor, to verify);
  - dark counts, offset, 8/16-bit clipping, `np.random.default_rng(seed)`;
  - line or frame averaging lowers the noise by √N, at N times the time and dose.
- New `scan.py`: frame time, dwell, flyback, scan direction; cycle times for `channels.py` and
  `zstack.py`; piezo settle ~10 ms.
- The scan field equals the camera field in C1a: the same grid, shared plane spectra, and a direct
  comparison with widefield.
- Channels: sequential by frame (default) or simultaneous on two detectors (technical check 3).
- UI:
  - Light tab: pinhole (AU steps 0.2, 0.5, 0.8, 1, 1.5, 2, 3, 5, open; fixed steps so tables can be
    cached) and laser power;
  - the Camera tab shows the detector page: detector, gain (V), offset, dwell, averaging, frame-time
    readout;
  - exposure and binning hidden or greyed with a reason;
  - the live view refreshes once per frame time.
- The linear-regime note (technical check 5).

**C1b** (behind *Show all*), in two parts like C1a: part 1 `feat/c1b-scan-physics` (engine and tests,
done 2026-12-20), part 2 the controls, help texts and readouts.
- **Zoom** (`ScanSettings.zoom`, steps 1-1.5-2-3-4-6-8 in `scan.ZOOM_STEPS`): the same 512² pixels over
  field / zoom. The pixel at the sample shrinks by the zoom (`sensor_pixel_um`), the same power falls
  on zoom² less area (irradiance, k_exc and bleaching ×zoom²; only the scanned square bleaches), the
  frame time stays. The peak spot (and so saturation) does not depend on the zoom. Part 2: the Nyquist
  hint.
- **Bidirectional scan** (`ScanSettings.bidirectional`): line = pixels × dwell + turn-round (no
  flyback): 13 fps at 0.2 µs instead of 6.5. The same light per frame; the phase is assumed calibrated
  (no zipper).
- **Photon counting** (`ScanSettings.photon_counting`): Poisson photoelectrons and dark counts, no gain
  noise; a non-paralyzable counter, m = n / (1 + n τd / T) per scan (dead time τd = 10 ns, to verify),
  counts summed over the averaging scans, clipped at 2^bits − 1. Gain and offset do not apply.
- **Dye saturation** (technical check 5): s = k τ at the peak of the ideal in-focus spot; the excitation
  h becomes h / (1 + s h) in the confocal tables, built at steps s_q (×1.6 from 0.1; linear below
  0.07). The photons are scaled by the in-focus pinhole signal at s over that at s_q
  (`pinhole_signal_fraction`), bleaching by the spot's light η(s) (0.96 at s = 0.1, 0.72 at 1, 0.33 at
  10). Results: the signal grows sub-linearly from s ~ 0.1 (63x: ~0.03 mW), the in-focus spot widens.
  Assumptions: the in-focus peak follows the power smoothly; the total of thick samples (mostly
  out-of-focus light, which saturates less) jumps by up to ~4 % where the power crosses a step
  (invisible under shot noise and auto display); two-level dye (no triplet); the Gaussian preview and
  the far haze stay linear; the bleaching uses the in-focus η (out-of-focus planes, less saturated,
  bleach a little more than that).
- **Line integration** (`imaging.to_camera_pixels`): a scan pixel sums its sub-pixels along x on the
  central row in y (×sub), a camera pixel its whole area. An even field gives the same values; only
  sub-pixel detail across the lines differs.

**Later:** C1c line-time skew of moving samples (after T1/N1). C3 start-up chooser (ask at C2a). The
Cy5 display color (D1 follow-up).

## 6. UI, help texts and metadata

- **Controls stay in place** (HANDOFF §5): every control is always rendered and only shown or hidden
  per microscope and modality. The control tab bar is never rebuilt. S1 removes the per-microscope
  objective turrets, so the panel gets simpler.
- **New help keys** in `didactic_help.py` (physics / image / trade-offs, under 700 characters; the
  existing test fails without them):
  - `pinhole_au`, `detector`, `detector_gain_v`, `detector_offset`, `pixel_dwell_us`, `scan_averaging`;
  - later `scan_zoom`, `scan_direction`, `disk_bypass`;
  - readouts `pinhole_readout`, `frame_time`;
  - `GREYED_OUT_REASONS` for exposure, binning and transmitted light on the confocals.
- **Misconceptions the hints address:**
  - "confocal = higher resolution" (mainly axial resolution and contrast);
  - "the smallest pinhole is best";
  - "confocal spares the planes above and below from bleaching";
  - "more PMT gain = more signal" (only more photons raise the SNR);
  - "one pinhole setting means the same for every lens";
  - "a spinning disk is a weaker LSCM" (faster and gentler, but crosstalk in thick samples).
- **Metadata** ([snapshot.py](../src/microscope_sim/snapshot.py)):
  - `microscope` comes from `microscope_name`;
  - a `modality` block for the disk: pinhole µm and AU per channel, pitch, fill factor, microlens
    efficiency;
  - for the LSCM: pinhole AU and µm, dwell µs, frame time, averaging, direction, detector, gain (V),
    offset, bit depth, zoom;
  - `metadata.csv` follows automatically.

## 7. Caching, performance and tests

- **Caching and speed:**
  - Confocal tables are the size of widefield ones, per lens, dye, pinhole step and excitation line.
    The near-focus planes are built first.
  - A pinhole change behaves like an objective change: quick preview, then exact optics. The ~9 steps
    are evicted through the 400 MB budget; the browser-memory prediction (B15) is unchanged.
  - The per-slider fast path is unchanged. The PMT noise draws (512 x 512) are measured against the
    100 ms target in the browser.
  - `np.intp` for all index arrays (32-bit browser).
- **Invariant tests:**
  - technical checks 1-5;
  - plane-integrated intensity: constant with z for widefield, ∝ 1/z² far from focus for the point
    scan, tending to the fill factor for the disk;
  - axial FWHM at 1 AU ≈ widefield / 1.29 (→ / 1.44 for a closed pinhole); lateral FWHM clearly narrower
    only near 0.2 AU (191 → 134 nm at 63x, barely visible on 103 nm camera pixels);
  - in-focus transmission at 1 AU ≈ 0.7-0.8; the AU follows λ / NA;
  - PMT: mean ∝ gain, variance ≈ ENF × mean, SNR independent of gain, √N with averaging;
  - scan timing: ∝ dwell × pixels, bidirectional ≈ ½, the 13 fps calibration;
  - bleaching per frame equals widefield at the same mean dose, the same above and below focus;
  - seeded frames are reproducible.
- **Validation script** (`validation/`, matplotlib for development only): FWHM-versus-pinhole curves
  against the literature (Wilson; Egner et al. 2002 for the Nipkow disk); memory and time per
  preparation step on computer B.
- **Browser tests:**
  - the disk and the LSCM give images with every lens;
  - the pinhole changes brightness and sectioning (the bead-block side view gets thinner);
  - the LSCM live view refreshes at the frame time;
  - an LSCM Z-stack reaches Results with the `modality` metadata;
  - no Python error on the page.

## 8. Assumptions and open choices (defaults in brackets)

- The teaching microscope keeps its name [yes].
- Radially averaged disk lattice sum; pixel-area integration on the LSCM in C1a; the C1a scan field
  equals the camera field [yes].
- With several lasers on, the excitation PSF uses the line that excites the dye most [yes].
- Rename the "Camera" tab to "Detector": on the point scan only (user, 2026-12-19); the disk bypass
  switch [ask at C2b].
- **To verify** (placeholders until the user gives figures): the 40x/1.20 W working distance and
  parfocal error; the CSU-W1 pitch, microlens efficiency and transmission; PMT and GaAsP QE curves
  (peaks 25 % / 45 %), excess noise factor (1.3), dark counts (50 / 200 per s); the shortest dwell
  (0.2 µs) at 13 fps; the PMT gain scale (1 grey level per photoelectron at 700 V, 8 bit, ~V^7);
  the scan head's detection-path transmission (60 %); the photon counter's dead time (10 ns, C1b).
- C1a choices [yes unless the user objects]: the LSCM laser power is the power at the sample
  (default 5 µW); its detection windows are fixed per channel (DAPI 415-480, GFP 495-550, mCherry
  570-630, Cy5 650-730 nm; one detector of the chosen type per channel, also in simultaneous mode);
  sequential frame switching costs 10 ms; line averaging (not frame averaging); 8-bit default;
  the point scan reuses the camera grid's pixel-area integration (a real scan samples points; the
  difference is invisible at the app's pixel sizes; C1b integrates along the line only); the PMT frame averages the N scans before
  clipping (a pixel saturated in some scans only reads a little low).
