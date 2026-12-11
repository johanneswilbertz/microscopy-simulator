"""Independent checks of the simulator physics for the paper (checks V1, V3 and V4).

Each check compares the engine with a closed-form result or with its own
input parameters. This module only computes numbers (NumPy and SciPy), so
pytest can run it (tests/test_validation.py); make_figures.py draws the
paper figures from it.

- V1: PSF widths. The lateral profile in focus is compared with the Airy
  pattern [2 J1(v) / v]^2; the axial profile with the exact on-axis
  integral of the uniform-pupil scalar Debye PSF.
- V3: a 63x / 1.40 oil objective used with oil, water or air: usable NA,
  rms wavefront error, Strehl ratio and peak brightness.
- V4: photon transfer curve of the simulated sCMOS camera (variance vs
  mean of flat fields), which should give back its gain and read noise.
"""

import numpy as np
from scipy.special import j1

from microscope_sim.aberrations import effective_numerical_aperture, mismatch_pupil_phase, rms_aberration_waves
from microscope_sim.camera import acquire_frame
from microscope_sim.presets import AIR, OBJECTIVES, OIL, SCMOS_CAMERA, WATER
from microscope_sim.psf import radial_psf

WAVELENGTH_NM = 510.0  # EGFP emission
PSF_OBJECTIVES = ("10x / 0.30 Dry", "40x / 0.75 Dry", "63x / 1.40 Oil", "100x / 1.45 Oil")
IMMERSION_OBJECTIVE = "63x / 1.40 Oil"
IMMERSION_MEDIA = (OIL, WATER, AIR)
IMMERSION_RADIUS_NM = 8000.0  # encircled light is counted out to this radius
PTC_SEED = 1


def fwhm(x: np.ndarray, y: np.ndarray) -> float:
    """Full width at half maximum of a peaked profile (linear interpolation).

    A profile starting at x = 0 is taken as a radius (width = 2 x half-width);
    one starting below 0 is measured on both sides.
    """
    y = y / y.max()
    peak = int(np.argmax(y))
    j = peak + int(np.argmax(y[peak:] < 0.5))
    right = np.interp(0.5, [y[j], y[j - 1]], [x[j], x[j - 1]])
    if x[0] >= 0:
        return float(2 * right)
    k = peak - int(np.argmax(y[:peak + 1][::-1] < 0.5))
    left = np.interp(0.5, [y[k], y[k + 1]], [x[k], x[k + 1]])
    return float(right - left)


def axial_closed_form(z_nm: np.ndarray, wavelength_nm: float, na: float, n: float) -> np.ndarray:
    """Exact on-axis intensity of the uniform-pupil scalar Debye PSF (1 in focus).

    A(z) = (2 / NA^2) * integral from a to n of u exp(i k z u) du, a = sqrt(n^2 - NA^2),
    which has the closed form F(n) - F(a), F(u) = exp(b u) (u / b - 1 / b^2), b = i k z.
    """
    k = 2 * np.pi / wavelength_nm
    a = np.sqrt(n**2 - na**2)
    amplitude = np.full(z_nm.shape, (n**2 - a**2) / 2, complex)  # value in focus
    away = np.abs(z_nm) > 1e-9  # the closed form cancels badly as z -> 0
    b = 1j * k * z_nm[away]
    antiderivative = lambda u: np.exp(b * u) * (u / b - 1 / b**2)  # noqa: E731
    amplitude[away] = antiderivative(n) - antiderivative(a)
    return np.abs(2 / na**2 * amplitude) ** 2


def axial_range_nm(na: float, n: float, wavelength_nm: float = WAVELENGTH_NM) -> float:
    """Half of the axial range shown and fitted: 2.5 axial periods lambda / (n - sqrt(n^2 - NA^2))."""
    return 2.5 * wavelength_nm / (n - np.sqrt(n**2 - na**2))


def psf_widths(name: str, wavelength_nm: float = WAVELENGTH_NM) -> dict:
    """V1 for one objective: simulated vs theoretical lateral and axial FWHM (nm) and profile errors."""
    objective = OBJECTIVES[name]
    na, n = objective.numerical_aperture, objective.immersion.refractive_index
    r_nm = np.linspace(0, 1.5 * wavelength_nm / na, 1500)
    lateral = radial_psf(r_nm, np.array([0.0]), wavelength_nm, na, n)[0]
    v = 2 * np.pi / wavelength_nm * na * np.maximum(r_nm, 1e-9)
    airy = (2 * j1(v) / v) ** 2
    z_nm = np.linspace(-axial_range_nm(na, n), axial_range_nm(na, n), 3001)
    axial = radial_psf(np.array([0.0]), z_nm / 1000.0, wavelength_nm, na, n)[:, 0]
    exact = axial_closed_form(z_nm, wavelength_nm, na, n)
    wide_z_nm = np.linspace(-3 * axial_range_nm(na, n), 3 * axial_range_nm(na, n), 20001)
    paraxial = np.sinc(wide_z_nm * na**2 / (2 * wavelength_nm * n)) ** 2
    return dict(objective=name, lat_fwhm_sim_nm=fwhm(r_nm, lateral), lat_fwhm_airy_nm=0.5145 * wavelength_nm / na,
                lat_max_dev=float(np.max(np.abs(lateral - airy))), ax_fwhm_sim_nm=fwhm(z_nm, axial),
                ax_fwhm_exact_nm=fwhm(z_nm, exact), ax_fwhm_paraxial_nm=fwhm(wide_z_nm, paraxial),
                ax_max_dev=float(np.max(np.abs(axial - exact))))


def psf_xz_section(name: str, wavelength_nm: float = WAVELENGTH_NM, size_px: int = 161):
    """XZ section of the simulated PSF for the figure: (x_nm, z_nm, intensity[z, x])."""
    objective = OBJECTIVES[name]
    na, n = objective.numerical_aperture, objective.immersion.refractive_index
    x_nm = np.linspace(-1.5 * wavelength_nm / na, 1.5 * wavelength_nm / na, size_px)
    z_nm = np.linspace(-axial_range_nm(na, n), axial_range_nm(na, n), size_px)
    return x_nm, z_nm, radial_psf(np.abs(x_nm), z_nm / 1000.0, wavelength_nm, na, n)


def _immersion_psf(medium, r_nm: np.ndarray, z_um: np.ndarray, wavelength_nm: float):
    """PSF of the oil objective used with `medium` (1 = peak of the perfect PSF), and its usable NA."""
    objective = OBJECTIVES[IMMERSION_OBJECTIVE]
    na_eff = effective_numerical_aperture(objective, medium)
    phase, cycles = mismatch_pupil_phase(objective, medium, wavelength_nm)
    psf = radial_psf(r_nm, z_um, wavelength_nm, na_eff, objective.immersion.refractive_index,
                     pupil_phase_rad=phase, aberration_cycles=cycles)
    return psf, na_eff


def immersion_mismatch(medium, wavelength_nm: float = WAVELENGTH_NM) -> dict:
    """V3 for one medium: usable NA, rms wavefront error (waves), Strehl ratio and peak brightness
    relative to oil for the same collected light (Strehl x (NA_eff / NA)^2), and the share of the
    light within IMMERSION_RADIUS_NM of the centre in the brightest plane."""
    objective = OBJECTIVES[IMMERSION_OBJECTIVE]
    r_nm, z_um = np.linspace(0, IMMERSION_RADIUS_NM, 4000), np.linspace(-8, 8, 801)
    psf, na_eff = _immersion_psf(medium, r_nm, z_um, wavelength_nm)
    plane_light = wavelength_nm**2 / (np.pi * na_eff**2)  # light per plane, perfect PSF of peak 1
    best_plane = int(np.argmax(psf.max(axis=1)))
    encircled = np.cumsum(psf[best_plane] * 2 * np.pi * r_nm) * (r_nm[1] - r_nm[0]) / plane_light
    strehl = float(psf.max())
    return dict(medium=medium.name, na_eff=float(na_eff),
                rms_waves=float(rms_aberration_waves(objective, medium, wavelength_nm)), strehl=strehl,
                peak_rel_oil=strehl * (na_eff / objective.numerical_aperture) ** 2,
                light_within_radius=float(encircled[-1]),
                half_light_radius_nm=float(np.interp(0.5, encircled, r_nm)) if encircled[-1] >= 0.5 else None)


def immersion_xz_section(medium, wavelength_nm: float = WAVELENGTH_NM):
    """XZ section for the figure, scaled to the same collected light as oil: (x_nm, z_um, intensity[z, x])."""
    objective = OBJECTIVES[IMMERSION_OBJECTIVE]
    x_nm, z_um = np.linspace(-3000, 3000, 241), np.linspace(-8, 8, 201)
    psf, na_eff = _immersion_psf(medium, np.abs(x_nm), z_um, wavelength_nm)
    return x_nm, z_um, psf * (na_eff / objective.numerical_aperture) ** 2


def photon_transfer(camera=SCMOS_CAMERA, seed: int = PTC_SEED) -> dict:
    """V4: flat fields from 0.05 to 120,000 photo-electrons; gain = 1 / slope of variance vs mean
    (ADU) in the linear range; read noise from the darkest frame."""
    rng = np.random.default_rng(seed)
    mean_adu, variance_adu2 = [], []
    for electrons in np.geomspace(0.05, 1.2e5, 45):
        frame = acquire_frame(np.full((256, 256), electrons), camera, rng).astype(float) - camera.offset_adu
        mean_adu.append(frame.mean())
        variance_adu2.append(frame.var())
    mean_adu, variance_adu2 = np.array(mean_adu), np.array(variance_adu2)
    linear = (mean_adu > 5) & (mean_adu < 0.5 * camera.full_well_e / camera.gain_e_per_adu)
    slope, _ = np.polyfit(mean_adu[linear], variance_adu2[linear], 1)
    return dict(gain_set=camera.gain_e_per_adu, gain_fit=float(1 / slope), read_noise_set_e=camera.read_noise_e,
                read_noise_dark_e=float(np.sqrt(variance_adu2[0]) * camera.gain_e_per_adu),
                saturation_mean_adu=float(mean_adu.max()), max_adu_above_offset=camera.max_adu - camera.offset_adu,
                mean_adu=mean_adu.tolist(), variance_adu2=variance_adu2.tolist())


def run_all() -> dict:
    """All checks, as plain numbers (the content of results.json)."""
    return dict(V1=[psf_widths(name) for name in PSF_OBJECTIVES],
                V3=[immersion_mismatch(medium) for medium in IMMERSION_MEDIA], V4=photon_transfer())
