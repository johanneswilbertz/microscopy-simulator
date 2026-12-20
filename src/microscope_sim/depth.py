"""Depth steps: where the optics are recomputed as the focus goes deeper into the sample.

Physical model
--------------
Focusing an objective t um into a sample whose index differs from the medium
under the lens adds spherical aberration that grows in proportion to t
(aberrations.depth_pupil_phase). The PSF therefore depends on how deep the
lens focuses, and an exact image would need new optics for every focus
position. Instead the optics are computed at a few *depth steps* and each
image blends the two neighbouring steps linearly (the image is linear in the
OTF, so this is the same as blending the PSFs).

Steps are placed by the rms aberration r they add, r_(i+1) = r_i + R0 + Q r_i:
close together near the coverslip, where the image changes fastest, and
further apart deeper down, where the PSF is already broad. With R0 = 0.1 waves
and Q = 0.1 the blended OTF differs from the exact one by <= 5 % (of the
in-focus contrast 1; measured for 63x / 1.40 oil into water, 0-110 um, 17 steps);
a single point's peak halfway between two steps by ~8 %. The image passes the
steps without any jump.

The rms aberration depends only on t / lambda, so steps are counted in
emission wavelengths of travel ("travel waves"): every dye uses the same
steps, and one diffraction integral per step serves every color.

Light lost in the sample (B22c)
-------------------------------
Emitted light leaving a depth z passes z um of tissue on its way to the lens
(inverted microscope, coverslip at z = 0). A fraction exp(-z / l) leaves
unscattered (ballistic) and forms the sharp image; l is the specimen's
scattering length, l(lambda) = l_520 (lambda / 520 nm)^b
(presets.SCATTERING_LENGTH_520NM_UM, SCATTERING_WAVELENGTH_EXPONENT). The rest
is scattered but, in widefield, still mostly reaches the camera: it is added
as a diffuse glow, the plane blurred by a Gaussian of sigma = GLOW_SPREAD x z,
so light is conserved and deep structures lose contrast rather than vanish.
Both depend only on the depth of the emitter, so they are applied once, when
the specimen planes are drawn, and cost nothing while focusing.
Widefield excitation is a broad field: scattering redistributes it but hardly
weakens it, so it is not attenuated (absorption is small in these samples).
A confocal's pinhole rejects the scattered glow, and its focused laser loses its scattered part too
(`detected_ballistic_fraction`, confocal.py).
"""

import numpy as np

from .aberrations import depth_pupil_phase
from .presets import GLOW_SPREAD, SCATTERING_WAVELENGTH_EXPONENT, ImmersionMedium, Objective

FIRST_STEP_RMS_WAVES = 0.1  # R0: rms aberration added by the first step
STEP_GROWTH = 0.1  # Q: each step adds this fraction of the aberration reached so far
_REFERENCE_WAVELENGTH_NM = 1000.0  # 1 um of travel = 1 travel wave here
_RHO = (np.arange(4096) + 0.5) / 4096


def rms_waves_per_travel_wave(objective: Objective, lens_medium: ImmersionMedium, n_sample: float) -> float:
    """rms depth aberration (waves) per wavelength of objective travel; 0 if there is none."""
    phase, _ = depth_pupil_phase(objective, lens_medium, n_sample, 1.0, _REFERENCE_WAVELENGTH_NM)
    if phase is None:
        return 0.0
    return float(np.sqrt(np.average(phase(_RHO) ** 2, weights=_RHO)) / (2 * np.pi))


def step_travel_waves(objective: Objective, lens_medium: ImmersionMedium, n_sample: float,
                      max_travel_waves: float) -> np.ndarray:
    """Depth steps (travel waves, from 0) covering travel 0 .. max_travel_waves; just [0] when the
    aberration stays below FIRST_STEP_RMS_WAVES / 2 over the whole range (invisible; e.g. a water lens
    in culture medium, or a dry 40x through a cell)."""
    rate = rms_waves_per_travel_wave(objective, lens_medium, n_sample)
    if rate * max_travel_waves < FIRST_STEP_RMS_WAVES / 2:  # invisible over the whole range (also n_l = n_s)
        return np.zeros(1)
    rms, steps = 0.0, [0.0]
    while steps[-1] < max_travel_waves:
        rms += FIRST_STEP_RMS_WAVES + STEP_GROWTH * rms
        steps.append(round(rms / rate, 6))  # rounded: equal settings give equal, cacheable setups
    return np.array(steps)


def blend(steps: np.ndarray, travel_waves: float) -> list[tuple[int, float]]:
    """(step index, weight) pairs whose weighted optics give the image at this travel: one step
    (weight 1) at or outside the ends, else the two neighbours, linearly. Travel above the
    coverslip (negative) uses the first step."""
    if steps.size == 1 or travel_waves <= steps[0]:
        return [(0, 1.0)]
    if travel_waves >= steps[-1]:
        return [(steps.size - 1, 1.0)]
    upper = int(np.searchsorted(steps, travel_waves, side="right"))
    a = (travel_waves - steps[upper - 1]) / (steps[upper] - steps[upper - 1])
    pairs = [(upper - 1, 1.0 - a), (upper, a)]
    return [(i, w) for i, w in pairs if w > 0.0]


def ballistic_fraction(z_um: np.ndarray, scattering_length_um: float | None, wavelength_nm: float) -> np.ndarray:
    """Fraction of the light emitted at depth z that leaves the sample unscattered, exp(-z / l(lambda));
    1 in a clear sample (None) and below the coverslip surface."""
    z_um = np.maximum(np.asarray(z_um, dtype=float), 0.0)
    if scattering_length_um is None:
        return np.ones_like(z_um)
    length_um = scattering_length_um * (wavelength_nm / 520.0) ** SCATTERING_WAVELENGTH_EXPONENT
    return np.exp(-z_um / length_um)


def detected_ballistic_fraction(z_um: np.ndarray, scattering_length_um: float | None, emission_nm: float,
                                confocal_excitation_nm: float | None = None) -> np.ndarray:
    """Share of a plane's light that reaches the image sharp: the unscattered emission, and in a
    confocal (`confocal_excitation_nm` given) also only the unscattered part of the focused laser
    excites at the focus (confocal.py, DESIGN §3.2 A5)."""
    ballistic = ballistic_fraction(z_um, scattering_length_um, emission_nm)
    if confocal_excitation_nm is not None:
        ballistic = ballistic * ballistic_fraction(z_um, scattering_length_um, confocal_excitation_nm)
    return ballistic


def add_scattered_glow(glow: np.ndarray, spectra: np.ndarray, scattered: np.ndarray, z_um: np.ndarray,
                       f2_per_um2: np.ndarray) -> None:
    """Add to `glow` (one image spectrum) the scattered light of these plane spectra: plane j times its
    scattered fraction, blurred by a Gaussian of sigma = GLOW_SPREAD x z_j (transfer exp(-2 pi^2 sigma^2 f^2);
    `f2_per_um2`: squared spatial frequency of every spectrum element)."""
    for spectrum, fraction, depth_um in zip(spectra, scattered, z_um):
        if fraction > 1e-4:
            sigma_um = GLOW_SPREAD * max(float(depth_um), 0.0)
            glow += np.float32(fraction) * spectrum * np.exp(-2 * np.pi**2 * sigma_um**2 * f2_per_um2).astype(np.float32)
