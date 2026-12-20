"""Textbook optical formulas for a widefield fluorescence microscope.

Each function implements one closed-form relationship. Wavelengths are the
emission wavelength (the light that forms the image) in vacuum.
"""

import math


def lateral_resolution_nm(wavelength_nm: float, numerical_aperture: float) -> float:
    """Lateral (XY) resolution from the Rayleigh criterion.

    d = 0.61 * lambda / NA

    Two point sources closer than d cannot be separated in the image.
    """
    return 0.61 * wavelength_nm / numerical_aperture


def axial_resolution_nm(
    wavelength_nm: float, numerical_aperture: float, refractive_index: float
) -> float:
    """Axial (Z) resolution of a widefield microscope.

    d_z = 2 * lambda * n / NA^2

    Depends on NA squared, so axial resolution is always several times
    worse than lateral resolution.
    """
    return 2.0 * wavelength_nm * refractive_index / numerical_aperture**2


def depth_of_field_um(
    wavelength_nm: float,
    numerical_aperture: float,
    refractive_index: float,
    magnification: float,
    camera_pixel_size_um: float,
) -> float:
    """Total depth of field: the Z range that appears acceptably sharp.

    d_tot = lambda * n / NA^2  +  n * e / (M * NA)

    The first term is diffraction-limited (wave optics); the second is
    geometric and set by the camera pixel size e at magnification M
    (Inoue & Spring, Video Microscopy).
    """
    wavelength_um = wavelength_nm / 1000.0
    diffraction_term_um = wavelength_um * refractive_index / numerical_aperture**2
    geometric_term_um = (
        refractive_index * camera_pixel_size_um / (magnification * numerical_aperture)
    )
    return diffraction_term_um + geometric_term_um


def collection_half_angle_deg(numerical_aperture: float, refractive_index: float) -> float:
    """Half-angle of the light cone accepted by the objective.

    theta = arcsin(NA / n)
    """
    return math.degrees(math.asin(numerical_aperture / refractive_index))


def relative_fluorescence_brightness(numerical_aperture: float, magnification: float) -> float:
    """Relative epi-fluorescence image brightness per unit image area.

    B ~ NA^4 / M^2

    NA enters twice squared: once because the objective focuses the
    excitation light (illumination intensity ~ NA^2) and once because it
    collects the emission (collection efficiency ~ NA^2). The 1/M^2 term
    spreads the light over a larger image. Arbitrary units: only ratios
    between objectives are meaningful.

    This classic rule assumes a lamp of constant radiance (Koehler
    illumination). The simulator's laser/LED model, with a fixed power at
    the sample, is in `photon_budget.py`.
    """
    return numerical_aperture**4 / magnification**2


def pixel_size_at_sample_nm(camera_pixel_size_um: float, magnification: float) -> float:
    """Size of one camera pixel projected back onto the specimen.

    p_sample = p_camera / M
    """
    return camera_pixel_size_um * 1000.0 / magnification


def lateral_nyquist_pixel_nm(wavelength_nm: float, numerical_aperture: float) -> float:
    """Largest pixel at the sample that records the finest lateral detail the lens transfers.

    The incoherent optical transfer function ends at f_max = 2 NA / lambda, so Nyquist sampling
    needs pixels of at most

        p_max = lambda / (4 NA)

    (~0.41 x the Rayleigh resolution). A confocal at ~1 AU transfers little beyond f_max, so the same
    pixel serves it (closed pinholes reach further, with almost no light).
    """
    return wavelength_nm / (4.0 * numerical_aperture)


def field_of_view_um(
    image_size_px: int, camera_pixel_size_um: float, magnification: float
) -> float:
    """Width of the specimen region imaged onto the camera sensor.

    FOV = N_pixels * p_camera / M
    """
    return image_size_px * camera_pixel_size_um / magnification


def axial_nyquist_step_um(
    wavelength_nm: float, numerical_aperture: float, refractive_index: float
) -> float:
    """Largest Z step that samples a widefield image volume without aliasing.

    The widefield 3D optical transfer function extends along Z only up to
    k_z,max = (n - sqrt(n^2 - NA^2)) / lambda, so Nyquist sampling requires

        dz_max = lambda / (2 (n - sqrt(n^2 - NA^2)))

    For low NA this approaches lambda n / NA^2.
    """
    axial_bandwidth = refractive_index - math.sqrt(refractive_index**2 - numerical_aperture**2)
    return wavelength_nm / (2.0 * axial_bandwidth) / 1000.0
