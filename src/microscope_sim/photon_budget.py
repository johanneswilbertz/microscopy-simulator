"""Photon budget (radiometry): how many photons from the specimen reach the camera.

Physical model (epi-fluorescence widefield, laser/LED with a fixed output power)
------------------------------------------------------------------------------
1. Irradiance. `laser_power_mw` is the excitation power arriving on the
   camera's field of view; the irradiance here is its mean over that field
   (the round Gaussian beam profile around this mean: illumination.py):

       fov_area_um2           = (N_px * camera_pixel_size_um / M)^2      ~ 1 / M^2
       irradiance_mw_per_um2  = laser_power_mw / fov_area_um2            ~ M^2

   Going from 10x to 63x at fixed power concentrates the light (63/10)^2 =
   39.69-fold. The same local irradiance x exposure time (the light dose)
   will drive photobleaching in a later phase.
2. Excitation rate of one fluorophore (linear regime: ground-state depletion
   needs ~kW/cm^2, far above widefield irradiances):

       k_exc = sigma * irradiance / (h c / lambda_exc),   sigma = 1000 ln(10) epsilon / N_A

3. Emission: k_em = k_exc * quantum_yield.
4. Collection efficiency: the exact solid-angle fraction of an isotropic
   emitter inside the objective's cone. The emitter sits in the specimen's
   medium (index n_s), so the cone's half-angle theta is measured there:

       sin theta = NA_eff / n_s,   NA_eff = min(NA, n_lens_medium, n_s)
       eta = Omega / (4 pi) = (1 - cos theta) / 2 = (1 - sqrt(1 - (NA_eff / n_s)^2)) / 2

   No ray can leave the specimen at a higher NA than its own index, and none
   crosses a lower-index gap under the lens above that gap's index (total
   internal reflection). Examples in water (n_s = 1.333): 40x / 0.75 dry
   eta = 0.087; 63x / 1.40 oil eta = 0.5 (the whole half-space). The
   small-angle approximation eta ~ NA^2 / (4 n^2) fails at high NA and is not
   used. Dipole orientation and reflections at steep angles are ignored.
5. Emission-path transmission T = OPTICS_TRANSMISSION x the fraction of the
   dye's emission inside the cube's emission band (spectra.py).

Photons per molecule per exposure (photons_per_molecule):
       N = k_exc * QY * eta * T * t_exposure                        ~ M^2 * eta

Photons per camera pixel from a uniform fluorescent layer (fluorophores/um^2):
       pixel_area_um2 = (camera_pixel_size_um / M)^2                ~ 1 / M^2
       N_pixel = density * pixel_area_um2 * N                       ~ eta
The M^2 from concentrated excitation and the 1/M^2 from the smaller
object-space pixel cancel: at fixed laser power, an extended uniform sample
is brighter per pixel only through the collection efficiency eta. A point
source (single molecule, small vesicle) gains the full M^2 * eta.

This differs from the classic lamp rule B ~ NA^4 / M^2
(`optics.relative_fluorescence_brightness`), which assumes a source of
constant radiance whose power at the sample changes with the objective.

Because the image already distributes each fluorophore's light over the
camera pixels (imaging.py: total = 1 per fluorophore), multiplying an image
by `photons_per_molecule` gives the mean photons per pixel.
"""

import math

from .aberrations import effective_numerical_aperture
from .presets import (
    AVOGADRO_PER_MOL, LED_REFERENCE_NA, OPTICS_TRANSMISSION, PHASE_RINGS, PLANCK_CONSTANT_J_S, SPEED_OF_LIGHT_M_S,
    WATER, FilterCube, Fluorophore, ImmersionMedium, Led, Objective,
)
from .spectra import emission_fraction, led_excitation_factor_nm, relative_excitation, usable_laser_lines_nm

UM2_PER_CM2 = 1.0e8
W_PER_MW = 1.0e-3


def fov_area_um2(magnification: float, camera_pixel_size_um: float, image_size_px: int) -> float:
    """Illuminated specimen area = camera field of view: (N_px * p_camera / M)^2."""
    return (image_size_px * camera_pixel_size_um / magnification) ** 2


def object_pixel_area_um2(magnification: float, camera_pixel_size_um: float) -> float:
    """Specimen area seen by one camera pixel: (p_camera / M)^2."""
    return (camera_pixel_size_um / magnification) ** 2


def irradiance_mw_per_um2(laser_power_mw: float, fov_area_um2: float) -> float:
    """Excitation irradiance at the specimen: P / A_fov."""
    return laser_power_mw / fov_area_um2


def irradiance_w_per_cm2(irradiance_mw_per_um2: float) -> float:
    """Unit conversion to the W/cm^2 usually quoted in the literature (1 mW/um^2 = 1e5 W/cm^2)."""
    return irradiance_mw_per_um2 * W_PER_MW * UM2_PER_CM2


def absorption_cross_section_cm2(extinction_coefficient_per_m_cm: float) -> float:
    """sigma = 1000 ln(10) epsilon / N_A  (the factor 1000 converts litres to cm^3)."""
    return 1000.0 * math.log(10.0) * extinction_coefficient_per_m_cm / AVOGADRO_PER_MOL


def excitation_rate_per_s(
    irradiance_mw_per_um2: float,
    fluorophore: Fluorophore,
    laser_wavelength_nm: float | None = None,
    relative_absorption: float = 1.0,
) -> float:
    """Absorbed photons per second for one fluorophore: k = a sigma_peak E / (h c / lambda_laser).

    Defaults: excitation at the dye's absorption peak (a = 1). Off-peak
    lasers pass the dye's relative absorption a (spectra.relative_excitation).
    """
    laser_nm = laser_wavelength_nm or fluorophore.excitation_wavelength_nm
    photon_energy_j = PLANCK_CONSTANT_J_S * SPEED_OF_LIGHT_M_S / (laser_nm * 1e-9)
    sigma_cm2 = relative_absorption * absorption_cross_section_cm2(fluorophore.extinction_coefficient_per_m_cm)
    return sigma_cm2 * irradiance_w_per_cm2(irradiance_mw_per_um2) / photon_energy_j


def focused_peak_irradiance_mw_per_um2(power_mw: float, wavelength_nm: float, numerical_aperture: float) -> float:
    """Irradiance at the centre of a diffraction-limited laser focus: P pi NA^2 / lambda^2 (the Airy
    pattern's peak per unit power; point-scanning confocal, C1a)."""
    return power_mw * math.pi * numerical_aperture**2 / (wavelength_nm / 1000.0) ** 2


def collection_efficiency(numerical_aperture: float, refractive_index: float) -> float:
    """Exact solid-angle fraction collected: (1 - sqrt(1 - (NA/n)^2)) / 2."""
    return 0.5 * (1.0 - math.sqrt(1.0 - (numerical_aperture / refractive_index) ** 2))


def phase_ring_transmission(objective: Objective) -> float:
    """Fraction of collected fluorescence passing a phase-contrast objective's ring (1 for plain lenses).

    The ring dims everything crossing it to a^2 of its intensity; emitted light
    fills the pupil roughly evenly, so the loss is (1 - a^2) x ring area / pupil
    area: ~5 % for the presets. (The ring also slightly changes the PSF; not modelled.)
    """
    if objective.phase_ring is None:
        return 1.0
    ring = PHASE_RINGS[objective.phase_ring]
    area_fraction = (ring.ring_na[1] ** 2 - ring.ring_na[0] ** 2) / objective.numerical_aperture**2
    return 1.0 - (1.0 - ring.ring_amplitude**2) * area_fraction


def collected_fraction(
    objective: Objective, lens_medium: ImmersionMedium | None, specimen_medium: ImmersionMedium,
) -> float:
    """eta for an emitter in `specimen_medium`, imaged through `lens_medium` (None = the design medium).

    NA_eff = min(NA, n_lens_medium, n_specimen); the cone is measured in the specimen.
    """
    n_specimen = specimen_medium.refractive_index
    na_eff = min(effective_numerical_aperture(objective, lens_medium or objective.immersion), n_specimen)
    return collection_efficiency(na_eff, n_specimen)


def line_powers_mw(lasers_on_nm: tuple[float, ...], laser_power_mw: float | tuple[float, ...]) -> dict[float, float]:
    """Power of each laser line that is on: one value for all, or one per line."""
    return per_line(lasers_on_nm, laser_power_mw)


def per_line(lines_nm: tuple[float, ...], values: float | tuple[float, ...]) -> dict[float, float]:
    """One setting per light line that is on: one value for all, or one per line."""
    if isinstance(values, (int, float)):
        return {nm: float(values) for nm in lines_nm}
    if len(values) != len(lines_nm):
        raise ValueError("give one value per light line that is on")
    return dict(zip(lines_nm, map(float, values)))


def led_irradiance_w_per_cm2(led: Led, intensity_percent: float, numerical_aperture: float) -> float:
    """Irradiance of the LED's whole band at the field center, before the cube's excitation
    filter: E = E_ref (NA / NA_ref)^2 x intensity. Fixed radiance: ~ NA^2, independent of M."""
    return led.irradiance_w_per_cm2 * (numerical_aperture / LED_REFERENCE_NA) ** 2 * intensity_percent / 100.0


def led_excitation_rate_per_s(fluorophore: Fluorophore, led: Led, cube: FilterCube, irradiance_w_per_cm2: float) -> float:
    """Absorbed photons per second from one LED band (spectra.py, point 4):
    k = sigma_peak E integral(g T_ex a lambda d lambda) / (h c)."""
    sigma_cm2 = absorption_cross_section_cm2(fluorophore.extinction_coefficient_per_m_cm)
    factor_m = led_excitation_factor_nm(fluorophore, led, cube) * 1e-9
    return sigma_cm2 * irradiance_w_per_cm2 * factor_m / (PLANCK_CONSTANT_J_S * SPEED_OF_LIGHT_M_S)


def excitation_rate_through_cube_per_s(
    fluorophore: Fluorophore,
    objective: Objective,
    cube: FilterCube,
    lasers_on_nm: tuple[float, ...],
    laser_power_mw: float | tuple[float, ...],
    camera_pixel_size_um: float,
    image_size_px: int,
) -> float:
    """Absorbed photons per second for one molecule of this dye in the illuminated field.

    k = sum over usable lines [k_exc(lambda_line, P_line, a(lambda_line))]:
    every laser line that is on and passes the cube's excitation filter
    delivers its power, spread over the field of view (`laser_power_mw` is
    one value for all lines or one per line in `lasers_on_nm`). The same
    rate drives emission (photons_per_molecule) and photobleaching (bleaching.py).
    """
    area_um2 = fov_area_um2(objective.magnification, camera_pixel_size_um, image_size_px)
    powers_mw = line_powers_mw(lasers_on_nm, laser_power_mw)
    return sum(
        excitation_rate_per_s(
            irradiance_mw_per_um2(powers_mw[nm], area_um2), fluorophore, nm, relative_excitation(fluorophore, nm),
        )
        for nm in usable_laser_lines_nm(cube, lasers_on_nm)
    )


def photons_per_molecule(
    fluorophore: Fluorophore,
    objective: Objective,
    cube: FilterCube,
    lasers_on_nm: tuple[float, ...],
    laser_power_mw: float | tuple[float, ...],
    exposure_ms: float,
    camera_pixel_size_um: float,
    image_size_px: int,
    lens_medium: ImmersionMedium | None = None,
    specimen_medium: ImmersionMedium = WATER,
) -> float:
    """Mean photons from one molecule of this dye reaching the camera through a filter cube.

    N = k_exc (excitation_rate_through_cube_per_s) * QY * eta * T_optics * F_em * T_ring * t.
    eta: collected_fraction (the specimen's medium limits the usable cone).
    T_ring: phase_ring_transmission (Ph objectives lose a little light in the ring).
    a(lambda) and F_em come from spectra.py. Zero if no laser line passes the
    cube or the dye emits nothing in the emission band.
    """
    k_exc = excitation_rate_through_cube_per_s(
        fluorophore, objective, cube, lasers_on_nm, laser_power_mw, camera_pixel_size_um, image_size_px,
    )
    return photons_from_excitation_rate(k_exc, fluorophore, objective, cube, exposure_ms, lens_medium, specimen_medium)


def photons_from_excitation_rate(
    k_exc_per_s: float,
    fluorophore: Fluorophore,
    objective: Objective,
    cube: FilterCube,
    exposure_ms: float,
    lens_medium: ImmersionMedium | None = None,
    specimen_medium: ImmersionMedium = WATER,
) -> float:
    """Photons reaching the camera per molecule for any light source: N = k_exc QY eta T t."""
    k_exc = k_exc_per_s
    eta = collected_fraction(objective, lens_medium, specimen_medium)
    transmission = OPTICS_TRANSMISSION * emission_fraction(fluorophore, cube) * phase_ring_transmission(objective)
    return k_exc * fluorophore.quantum_yield * eta * transmission * exposure_ms * 1.0e-3

