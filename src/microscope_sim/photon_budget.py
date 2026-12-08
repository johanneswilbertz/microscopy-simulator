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
   emitter inside the objective's cone (half-angle theta, sin theta = NA / n):

       eta = Omega / (4 pi) = (1 - cos theta) / 2 = (1 - sqrt(1 - (NA / n)^2)) / 2

   The small-angle approximation eta ~ NA^2 / (4 n^2) is within 3 % at NA 0.3
   but underestimates NA 1.4 / oil by ~30 %, so it is not used. Dipole
   orientation and interface effects are ignored.
5. Emission-path transmission T (filters, dichroic, tube lens).

Photons per fluorophore per exposure:
       N_fluor = k_exc * QY * eta * T * t_exposure                  ~ M^2 * eta

Photons per camera pixel from a uniform fluorescent layer (fluorophores/um^2):
       pixel_area_um2 = (camera_pixel_size_um / M)^2                ~ 1 / M^2
       N_pixel = density * pixel_area_um2 * N_fluor                 ~ eta
The M^2 from concentrated excitation and the 1/M^2 from the smaller
object-space pixel cancel: at fixed laser power, an extended uniform sample
is brighter per pixel only through the collection efficiency eta. A point
source (single molecule, small vesicle) gains the full M^2 * eta.

This differs from the classic lamp rule B ~ NA^4 / M^2
(`optics.relative_fluorescence_brightness`), which assumes a source of
constant radiance whose power at the sample changes with the objective.

Because the image already distributes each fluorophore's light over the
camera pixels (imaging.py: total = 1 per fluorophore), multiplying an image
by `photons_per_fluorophore` gives the mean photons per pixel.
"""

import math

from .aberrations import effective_numerical_aperture
from .presets import (
    AVOGADRO_PER_MOL, EMISSION_PATH_TRANSMISSION, OPTICS_TRANSMISSION, PLANCK_CONSTANT_J_S,
    SPEED_OF_LIGHT_M_S, FilterCube, Fluorophore, ImmersionMedium, Objective,
)
from .spectra import emission_fraction, relative_excitation, usable_laser_lines_nm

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


def collection_efficiency(numerical_aperture: float, refractive_index: float) -> float:
    """Exact solid-angle fraction collected: (1 - sqrt(1 - (NA/n)^2)) / 2."""
    return 0.5 * (1.0 - math.sqrt(1.0 - (numerical_aperture / refractive_index) ** 2))


def photons_per_fluorophore(
    fluorophore: Fluorophore,
    objective: Objective,
    laser_power_mw: float,
    exposure_ms: float,
    camera_pixel_size_um: float,
    image_size_px: int,
    lens_medium: ImmersionMedium | None = None,
) -> float:
    """Mean photons from one fluorophore reaching the camera per exposure.

    N_fluor = k_exc(P / A_fov) * QY * eta(NA_eff, n) * T * t_exposure   (steps 1-5).
    `lens_medium` (None = design medium): with a lower-index medium under the
    lens, rays beyond the critical angle are lost, so eta uses
    NA_eff = min(NA, n_medium) (aberrations.py) in the specimen's medium n.
    """
    area_um2 = fov_area_um2(objective.magnification, camera_pixel_size_um, image_size_px)
    k_exc = excitation_rate_per_s(irradiance_mw_per_um2(laser_power_mw, area_um2), fluorophore)
    na_eff = effective_numerical_aperture(objective, lens_medium or objective.immersion)
    eta = collection_efficiency(na_eff, objective.immersion.refractive_index)
    return k_exc * fluorophore.quantum_yield * eta * EMISSION_PATH_TRANSMISSION * exposure_ms * 1.0e-3


def line_powers_mw(lasers_on_nm: tuple[float, ...], laser_power_mw: float | tuple[float, ...]) -> dict[float, float]:
    """Power of each laser line that is on: one value for all, or one per line."""
    if isinstance(laser_power_mw, (int, float)):
        return {nm: float(laser_power_mw) for nm in lasers_on_nm}
    if len(laser_power_mw) != len(lasers_on_nm):
        raise ValueError("give one laser power per laser line that is on")
    return dict(zip(lasers_on_nm, map(float, laser_power_mw)))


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
) -> float:
    """Mean photons from one molecule of this dye reaching the camera through a filter cube.

    N = k_exc (excitation_rate_through_cube_per_s) * QY * eta * T_optics * F_em * t.
    a(lambda) and F_em come from spectra.py. Zero if no laser line passes the
    cube or the dye emits nothing in the emission band.
    """
    k_exc = excitation_rate_through_cube_per_s(
        fluorophore, objective, cube, lasers_on_nm, laser_power_mw, camera_pixel_size_um, image_size_px,
    )
    na_eff = effective_numerical_aperture(objective, lens_medium or objective.immersion)
    eta = collection_efficiency(na_eff, objective.immersion.refractive_index)
    transmission = OPTICS_TRANSMISSION * emission_fraction(fluorophore, cube)
    return k_exc * fluorophore.quantum_yield * eta * transmission * exposure_ms * 1.0e-3


def photons_per_pixel_uniform_layer(
    fluorophores_per_um2: float,
    fluorophore: Fluorophore,
    objective: Objective,
    laser_power_mw: float,
    exposure_ms: float,
    camera_pixel_size_um: float,
    image_size_px: int,
) -> float:
    """Mean photons per camera pixel from a uniform in-focus layer:

    N_pixel = density * (p_camera / M)^2 * N_fluor   (the M^2 factors cancel).
    """
    pixel_area_um2 = object_pixel_area_um2(objective.magnification, camera_pixel_size_um)
    n_fluor = photons_per_fluorophore(
        fluorophore, objective, laser_power_mw, exposure_ms, camera_pixel_size_um, image_size_px
    )
    return fluorophores_per_um2 * pixel_area_um2 * n_fluor
