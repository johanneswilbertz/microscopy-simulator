"""Detector physics of a point-scanning confocal (C1a): from mean photons per pixel to grey levels.

A photomultiplier (PMT) replaces the camera. For every pixel, in this order:
1. Photon detection: each photon reaching the photocathode frees a photoelectron with
   probability QE (presets.PointDetector.qe_curve; GaAsP ~45 %, multialkali ~25 %, to verify).
   The simulator weights each dye's photons by QE(lambda) / peak QE at its detected wavelength
   (microscope.qe_weight) and multiplies here by the peak QE, as for the camera.
2. Shot noise: the photoelectrons are Poisson distributed; dark counts (thermal photoelectrons
   during the pixel dwell) add to them.
3. Gain: the dynode chain multiplies each photoelectron by a random gain of mean G. The
   charge of n photoelectrons is drawn as a gamma variable with mean n and variance
   n (F^2 - 1), in photoelectron units (the sum of n independent per-electron gains with excess
   noise factor F). The noise variance of the signal is then F^2 x that of the photoelectrons:
   **more gain makes the image brighter, not less noisy** (only more photons raise the SNR).
   G grows steeply with the detector voltage: G ~ V^7 (10 dynodes; `adu_per_photoelectron`).
4. Amplifier noise and offset: a small Gaussian noise (AMPLIFIER_NOISE_GREY_LEVELS) and the
   student's offset (a percentage of the range) are added. With offset 0 the dark floor is cut at
   zero and the mean of a dim background is lost; a small offset keeps it above zero.
5. Digitization: rounded and clipped to 0 .. 2^bits - 1 (8 or 16 bit). Pixels at the top are
   saturated: their information is lost.

Line averaging (N scans of each line, scan.py) averages N independent readings: the mean is that
of one scan and the noise falls by sqrt(N). The N scans are drawn as their sum (Poisson and gamma
sums are exact) divided by N; clipping and rounding act on the average, not on each scan (a pixel
saturated in only some of the scans reads a little low; invisible at teaching level).
"""

import math

import numpy as np

from .presets import CAMERA_PIXEL_SIZE_UM, Camera, PointDetector

GAIN_REFERENCE_V: float = 700.0
# Grey levels per photoelectron at the reference voltage, on the 8-bit scale (x 256 at 16 bit): 1, so
# 400 V shows ~0.02 and 1000 V ~12 grey levels per photoelectron, from bright fixed cells (hundreds of
# photoelectrons per pixel) down to single-photon spikes in dim samples (to verify).
GREY_LEVELS_PER_PHOTOELECTRON_AT_REFERENCE: float = 1.0
GAIN_EXPONENT: float = 7.0  # PMT gain ~ V^(alpha n): n = 10 dynodes, alpha ~ 0.7
GAIN_RANGE_V: tuple[float, float] = (400.0, 1000.0)
DEFAULT_GAIN_V: float = 650.0
AMPLIFIER_NOISE_GREY_LEVELS: float = 0.1  # rms, on the 8-bit scale
DEFAULT_OFFSET_PERCENT: float = 0.5  # of the range: keeps the dark floor above 0
BIT_DEPTHS: tuple[int, ...] = (8, 16)
DEFAULT_BIT_DEPTH: int = 8


def _scale(bits: int) -> float:
    """Grey levels at this bit depth per grey level at 8 bit."""
    if bits not in BIT_DEPTHS:
        raise ValueError(f"bit depth must be one of {BIT_DEPTHS}, got {bits}")
    return 2.0 ** (bits - 8)


def adu_per_photoelectron(gain_v: float, bits: int) -> float:
    """Mean grey levels one photoelectron gives at this detector voltage: steep, ~ V^7."""
    low_v, high_v = GAIN_RANGE_V
    if not low_v <= gain_v <= high_v:
        raise ValueError(f"detector gain must be within {GAIN_RANGE_V} V, got {gain_v}")
    return GREY_LEVELS_PER_PHOTOELECTRON_AT_REFERENCE * _scale(bits) * (gain_v / GAIN_REFERENCE_V) ** GAIN_EXPONENT


def offset_adu(offset_percent: float, bits: int) -> float:
    """The student's offset in grey levels (a share of the range)."""
    return offset_percent / 100.0 * (2**bits - 1)


def acquire_point_frame(
    mean_photons: np.ndarray, detector: PointDetector, gain_v: float, offset_percent: float, bits: int,
    pixel_dwell_us: float, averaging: int, rng: np.random.Generator,
) -> np.ndarray:
    """Record one scanned frame (steps 1-5 above). `mean_photons`: photons per pixel summed over the
    `averaging` scans (QE-weighted, microscope.qe_weight). Returns uint16 grey levels."""
    dark_e = detector.dark_counts_per_s * pixel_dwell_us * 1e-6 * averaging
    counts = rng.poisson(np.clip(mean_photons, 0.0, None) * detector.quantum_efficiency + dark_e)
    excess = detector.excess_noise_factor**2 - 1.0
    charge_e = counts.astype(np.float32)
    if excess > 0.0:  # F = 1 would be a noise-free gain
        charge_e = rng.gamma(counts / excess, excess).astype(np.float32)
    noise = AMPLIFIER_NOISE_GREY_LEVELS * _scale(bits) / math.sqrt(averaging)
    adu = charge_e * np.float32(adu_per_photoelectron(gain_v, bits) / averaging)
    adu += np.float32(offset_adu(offset_percent, bits)) + np.float32(noise) * rng.standard_normal(adu.shape, dtype=np.float32)
    return np.clip(np.rint(adu), 0, 2**bits - 1).astype(np.uint16)


def equivalent_camera(detector: PointDetector, gain_v: float, offset_percent: float, bits: int,
                      averaging: int = 1) -> Camera:
    """The detector chain described as a presets.Camera, for everything that reads a frame's scale:
    the display range, the histogram, saturation and the metadata. Electrons are photoelectrons;
    read noise is the amplifier noise in photoelectrons; the digitizer, not a well, saturates."""
    adu_per_e = adu_per_photoelectron(gain_v, bits)
    max_adu = 2**bits - 1
    return Camera(
        name=detector.name, pixel_size_um=CAMERA_PIXEL_SIZE_UM, quantum_efficiency=detector.quantum_efficiency,
        read_noise_e=AMPLIFIER_NOISE_GREY_LEVELS * _scale(bits) / adu_per_e / math.sqrt(averaging),
        full_well_e=2.0 * max_adu / adu_per_e, gain_e_per_adu=1.0 / adu_per_e,
        offset_adu=int(round(offset_adu(offset_percent, bits))), bit_depth=bits, qe_curve=detector.qe_curve,
    )
