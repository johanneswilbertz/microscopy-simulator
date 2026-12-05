"""Camera detector physics: from mean photons per pixel to a noisy 16-bit image.

Physical model (scientific CMOS camera)
---------------------------------------
For every pixel, in this order:
1. Photon detection: each arriving photon frees an electron with probability
   QE, so the mean signal is S = QE * photons (electrons).
2. Shot noise: light arrives in discrete photons, so the number of electrons
   is Poisson distributed with mean S and standard deviation sqrt(S). This
   noise is a property of light itself; no camera can remove it.
3. Full well: a pixel holds at most `full_well_e` electrons; more light is
   lost (saturation).
4. Read noise: the readout electronics add Gaussian noise (sigma_read,
   electrons rms), independent of the signal. It dominates in very dim images.
5. Digitization: ADU = round(electrons / gain + offset), clipped to
   0 .. 2^bit_depth - 1. The offset keeps negative read-noise excursions
   from being cut off at zero.

Signal-to-noise ratio:  SNR = S / sqrt(S + sigma_read^2).

Binning (sCMOS-style, done digitally after readout): b x b neighbouring pixels
are summed into one. Signal grows b^2-fold but each pixel brings its own read
noise, so read noise grows only b-fold; the image has b-fold fewer pixels per
axis (coarser sampling, lower resolution). A binned pixel counts as saturated
if any of its pixels was saturated, or if the sum exceeds the 16-bit range.
"""

import numpy as np

from .presets import Camera


def mean_electrons(mean_photons: np.ndarray, camera: Camera) -> np.ndarray:
    """Expected photoelectrons per pixel: S = QE * photons (negatives from interpolation -> 0)."""
    return np.clip(mean_photons, 0.0, None) * camera.quantum_efficiency


def snr(signal_e: np.ndarray | float, read_noise_e: float) -> np.ndarray | float:
    """Signal-to-noise ratio of one pixel: S / sqrt(S + sigma_read^2)."""
    return signal_e / np.sqrt(signal_e + read_noise_e**2)


def _digitize(electrons: np.ndarray, camera: Camera) -> np.ndarray:
    """ADU = round(e / gain + offset), clipped to the digitizer range."""
    adu = np.rint(electrons / camera.gain_e_per_adu + camera.offset_adu)
    return np.clip(adu, 0, camera.max_adu)


def _bin(adu: np.ndarray, binning: int, camera: Camera) -> np.ndarray:
    """Sum b x b blocks (offset counted once); saturated blocks stay saturated."""
    n = adu.shape[0] // binning
    blocks = adu[: n * binning, : n * binning].reshape(n, binning, n, binning)
    summed = (blocks - camera.offset_adu).sum(axis=(1, 3)) + camera.offset_adu
    saturated = (blocks >= camera.max_adu).any(axis=(1, 3))
    return np.where(saturated, camera.max_adu, np.clip(summed, 0, camera.max_adu))


def acquire_frame(
    mean_photons: np.ndarray,
    camera: Camera,
    rng: np.random.Generator,
    binning: int = 1,
) -> np.ndarray:
    """Record one camera frame (steps 1-5 and binning above). Returns uint16 ADU."""
    signal_e = mean_electrons(mean_photons, camera)
    electrons = rng.poisson(signal_e).astype(np.float32)
    np.minimum(electrons, camera.full_well_e, out=electrons)
    electrons += camera.read_noise_e * rng.standard_normal(electrons.shape, dtype=np.float32)
    adu = _digitize(electrons, camera)
    if binning > 1:
        adu = _bin(adu, binning, camera)
    return adu.astype(np.uint16)


def is_saturated(adu: np.ndarray, camera: Camera) -> np.ndarray:
    """Pixels at the top of the digitizer range (information lost)."""
    return adu >= camera.max_adu
