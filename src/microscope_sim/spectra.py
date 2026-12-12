"""Fluorophore spectra, laser lines and filter cubes: how much of each dye a channel sees.

Physical model
--------------
A dye's signal in one camera image is the product of two spectral overlaps:

1. Excitation: each laser line that is switched on *and* passes the cube's
   excitation filter excites the dye in proportion to its relative absorption
   at that wavelength, a(lambda) = epsilon(lambda) / epsilon_peak.
2. Emission: the fraction of the dye's emission spectrum that falls inside
   the cube's emission band(s), F = integral(S_em * T) / integral(S_em).

Bleed-through (crosstalk) is simply this product for the "wrong" dye: e.g.
the long red tail of EGFP emission passing a red emission filter, or 488 nm
light weakly exciting mCherry. Nothing extra has to be simulated.

3. Detected wavelength: the image is blurred by the PSF of the light that
   reaches the camera, not of the dye's emission peak. Its mean wavelength
   is lambda_det = integral(lambda S_em T) / integral(S_em T): EGFP seen
   through a red filter is detected at ~596 nm (peak 507 nm), so its
   bleed-through image is ~18 % blurrier than its green image.

Spectral shapes are smooth approximations (presets.Fluorophore): a two-sided
Gaussian around the peak, and for emission an added vibronic shoulder on the
red side (amplitude 0.35, offset and width 1.2 x the red sigma). This is
accurate to a few percent of the peak, enough for realistic bleed-through
levels; exact measured spectra would change nothing visible.
"""

from functools import lru_cache

import numpy as np

from .presets import FILTER_CUBES, FILTER_PASSBAND_TRANSMISSION, LASER_LINES_NM, FilterCube, Fluorophore

SHOULDER_AMPLITUDE = 0.35
SHOULDER_SCALE = 1.2  # offset and width of the shoulder, in units of the red sigma
_GRID_NM = np.arange(300.0, 900.0, 0.25)  # integration grid covering all dyes
OWN_CHANNEL_FRACTION = 0.5  # below this share of the dye's best channel, a cube shows only bleed-through


def _two_sided_gaussian(wavelength_nm, peak_nm: float, sigma_blue_nm: float, sigma_red_nm: float):
    """1 at the peak; Gaussian fall-off with a different width on each side."""
    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    sigma_nm = np.where(wavelength_nm < peak_nm, sigma_blue_nm, sigma_red_nm)
    return np.exp(-0.5 * ((wavelength_nm - peak_nm) / sigma_nm) ** 2)


def relative_excitation(fluorophore: Fluorophore, wavelength_nm: float) -> float:
    """Absorption relative to the peak (1 at the excitation maximum)."""
    return float(_two_sided_gaussian(
        wavelength_nm, fluorophore.excitation_wavelength_nm,
        fluorophore.excitation_sigma_blue_nm, fluorophore.excitation_sigma_red_nm,
    ))


def _unshifted_emission(fluorophore: Fluorophore, wavelength_nm, peak_nm: float) -> np.ndarray:
    """Main peak at `peak_nm` plus the red vibronic shoulder."""
    sigma_red_nm = fluorophore.emission_sigma_red_nm
    main = _two_sided_gaussian(wavelength_nm, peak_nm, fluorophore.emission_sigma_blue_nm, sigma_red_nm)
    shoulder_nm = peak_nm + SHOULDER_SCALE * sigma_red_nm
    width_nm = SHOULDER_SCALE * sigma_red_nm
    return main + SHOULDER_AMPLITUDE * np.exp(-0.5 * ((np.asarray(wavelength_nm) - shoulder_nm) / width_nm) ** 2)


@lru_cache(maxsize=None)
def _shoulder_shift_nm(fluorophore: Fluorophore) -> float:
    """How far the shoulder pulls the maximum to the red (undone so the peak is where published)."""
    peak_nm = fluorophore.emission_wavelength_nm
    fine_nm = np.arange(peak_nm - 20.0, peak_nm + 40.0, 0.01)
    return float(fine_nm[np.argmax(_unshifted_emission(fluorophore, fine_nm, peak_nm))] - peak_nm)


def emission_spectrum(fluorophore: Fluorophore, wavelength_nm) -> np.ndarray:
    """Emission intensity (arbitrary units) with its maximum at the published emission peak."""
    shifted_peak_nm = fluorophore.emission_wavelength_nm - _shoulder_shift_nm(fluorophore)
    return _unshifted_emission(fluorophore, wavelength_nm, shifted_peak_nm)


def _in_bands(wavelength_nm, bands_nm: tuple[tuple[float, float], ...]):
    """True where the wavelength lies inside any (center, full width) band."""
    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    inside = np.zeros(wavelength_nm.shape, dtype=bool)
    for center_nm, width_nm in bands_nm:
        inside |= np.abs(wavelength_nm - center_nm) <= width_nm / 2.0
    return inside


@lru_cache(maxsize=None)
def emission_fraction(fluorophore: Fluorophore, cube: FilterCube) -> float:
    """Fraction of the dye's emitted photons passing the emission filter (incl. its transmission)."""
    spectrum = emission_spectrum(fluorophore, _GRID_NM)
    passed = spectrum * _in_bands(_GRID_NM, cube.emission_bands_nm)
    return float(FILTER_PASSBAND_TRANSMISSION * passed.sum() / spectrum.sum())


@lru_cache(maxsize=None)
def detected_wavelength_nm(fluorophore: Fluorophore, cube: FilterCube) -> float:
    """Mean wavelength of the dye's light passing the emission filter (whole nm, so that
    optics computed for one dye and cube are reused); the emission peak if none passes."""
    passed = emission_spectrum(fluorophore, _GRID_NM) * _in_bands(_GRID_NM, cube.emission_bands_nm)
    if passed.sum() <= 0.0:
        return float(fluorophore.emission_wavelength_nm)
    return float(round((_GRID_NM * passed).sum() / passed.sum()))


@lru_cache(maxsize=None)
def imaging_wavelength_nm(fluorophore: Fluorophore, cube: FilterCube) -> float:
    """Wavelength the dye is imaged at through this cube (it sets the PSF width).

    In one of the dye's own channels (the cube makes it at least OWN_CHANNEL_FRACTION
    as bright as its best single-band cube, `channel_brightness`): the detected
    wavelength there. Bleed-through into another channel borrows the detected
    wavelength of that best cube, so it reuses those optics instead of a whole
    extra set (~200 MB at 63x). The faint ghost's PSF is then up to ~15 % too
    wide or too narrow, which is invisible at bleed-through levels of a few percent.
    """
    if is_own_channel(fluorophore, cube):
        return detected_wavelength_nm(fluorophore, cube)
    return detected_wavelength_nm(fluorophore, home_cube(fluorophore))


@lru_cache(maxsize=None)
def home_cube(fluorophore: Fluorophore) -> FilterCube:
    """The single-band cube in which the dye looks brightest (`channel_brightness`)."""
    singles = [c for c in FILTER_CUBES.values() if len(c.emission_bands_nm) == 1]
    return max(singles, key=lambda c: channel_brightness(fluorophore, c))


def is_own_channel(fluorophore: Fluorophore, cube: FilterCube) -> bool:
    """True if the cube shows the dye at least OWN_CHANNEL_FRACTION as bright as its home cube;
    otherwise the dye only bleeds through."""
    best = channel_brightness(fluorophore, home_cube(fluorophore))
    return channel_brightness(fluorophore, cube) >= OWN_CHANNEL_FRACTION * best


@lru_cache(maxsize=None)
def channel_brightness(fluorophore: Fluorophore, cube: FilterCube) -> float:
    """How bright the dye looks through this cube, relative units: relative excitation at the
    best laser line the excitation filter passes, times the emission fraction it lets through
    (e.g. DAPI passes the GFP emission filter well but is hardly excited at 488 nm)."""
    lines_nm = usable_laser_lines_nm(cube, LASER_LINES_NM)
    excitation = max((relative_excitation(fluorophore, nm) for nm in lines_nm), default=0.0)
    return excitation * emission_fraction(fluorophore, cube)


def excitation_band_edges_nm(cube: FilterCube) -> tuple[tuple[float, float], ...]:
    """(low_nm, high_nm) of each excitation band: center -/+ half the full width."""
    return tuple((center_nm - width_nm / 2, center_nm + width_nm / 2) for center_nm, width_nm in cube.excitation_bands_nm)


def usable_laser_lines_nm(cube: FilterCube, lasers_on_nm: tuple[float, ...]) -> tuple[float, ...]:
    """Laser lines that are on and pass the cube's excitation filter."""
    return tuple(nm for nm in lasers_on_nm if _in_bands(nm, cube.excitation_bands_nm))
