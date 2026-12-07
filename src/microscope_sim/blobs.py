"""Irregular, textured compartments ("blobs"): realistic cell bodies and nuclei.

A blob is a stained compartment described analytically, so it can be drawn
onto the pixel grid of any objective (specimens.rasterize):

- Outline: an ellipse (semi-axes a, b, rotated) whose radius is modulated
  with angle, r_edge(phi) = 1 + sum_k A_k cos(k phi + p_k) + lobes, giving
  wavy edges and broad lamellipodia. A point's normalized radius is
  rho = r_ellipse / r_edge(phi); the blob covers rho < 1.
- Height: either a "lens" (nucleus, rounded mitotic cell): thickness
  h sqrt(1 - rho^2) centered at z_base + h/2; or a "cell" dome: a thin
  lamella that rises to a peak over the nucleus,
      h(x, y) = lamella + (peak - lamella) exp(-d^2 / 2 w^2),
  thinning smoothly to zero over the outer 30 % of the outline (lamellipodia).
- Stain density: base density x texture x spots x rim, where
      texture = 1 + sum_s A_s G_s * noise   (white noise smoothed with
                Gaussians of a few widths and normalized: isotropic,
                blotchy texture such as chromatin graininess or organelle
                exclusion in the cytoplasm, without stripes)
      spots   = prod_j (1 + (f_j - 1) exp(-r_j^2 / 2 R_j^2))   (nucleoli
                f < 1, bright foci f > 1)
      rim     = 1 + B exp(-(edge distance) / 0.4 um)   (peripheral chromatin)
  The texture lives on a fixed 0.25 um grid attached to the blob, so it
  moves with the cell and looks the same through every objective; for
  coarse camera pixels it is averaged over the pixel before sampling.
- Excluded compartment (optional): a lens-shaped region inside the column
  (the nucleus for a cytoplasmic stain) holds only `excluded_factor` of the
  density. This is done in 3D (specimens._deposit_blob), so the cytoplasm
  above and below the nucleus still glows.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
import math

import numpy as np
from scipy import fft as sfft
from scipy import ndimage  # map_coordinates (texture lookup)

RIM_DECAY_UM = 0.4  # width of the brighter rim (peripheral heterochromatin)
EDGE_TAPER = 0.3  # the cell thins to zero over this outer fraction of the outline (lamellipodia)
TEXTURE_GRID_UM = 0.25  # sampling of the stain texture (finer than any objective resolves)


@dataclass(frozen=True)
class Blob:
    """An irregular, textured compartment. Offsets (um) are relative to `center_um`."""

    center_um: tuple[float, float]
    semi_axes_um: tuple[float, float]
    angle_deg: float
    z_base_um: float
    height_um: float  # lens: full thickness; cell: peak height
    density_per_um3: float  # mean fluorophores per um^3 before texture
    label: str
    profile: str = "lens"  # "lens" or "cell"
    harmonics: tuple[tuple[int, float, float], ...] = ()  # (k, amplitude, phase)
    lobes: tuple[tuple[float, float, float], ...] = ()  # (angle_rad, amplitude, width_rad)
    texture: tuple[tuple[float, float], ...] = ()  # (smoothing width um, relative std)
    texture_seed: int = 0
    spots: tuple[tuple[float, float, float, float], ...] = ()  # (dx, dy, radius_um, factor)
    rim_boost: float = 0.0
    peak_offset_um: tuple[float, float] = (0.0, 0.0)  # cell: where the dome peaks
    peak_width_um: float = 5.0
    lamella_um: float = 0.3
    excluded: "Blob | None" = None  # compartment with less stain; center relative to this blob's center
    excluded_factor: float = 1.0  # stain density inside it, relative to outside

    @property
    def max_radius_um(self) -> float:
        """Radius of a circle that surely contains the outline."""
        wobble = sum(abs(a) for _, a, _ in self.harmonics) + sum(abs(a) for _, a, _ in self.lobes)
        return max(self.semi_axes_um) * (1.0 + wobble)

    @property
    def z_extent_um(self) -> tuple[float, float]:
        return self.z_base_um, self.z_base_um + self.height_um

    def normalized_radius(self, dx_um: np.ndarray, dy_um: np.ndarray) -> np.ndarray:
        """rho = elliptical radius / outline radius at that angle (< 1 inside)."""
        cos_t, sin_t = np.cos(np.radians(self.angle_deg)), np.sin(np.radians(self.angle_deg))
        u = (cos_t * dx_um + sin_t * dy_um) / self.semi_axes_um[0]
        v = (-sin_t * dx_um + cos_t * dy_um) / self.semi_axes_um[1]
        r = np.hypot(u, v)
        z = (u + 1j * v) / np.where(r > 0, r, 1.0)  # exp(i phi), cheaper than arctan2 + cos
        edge = np.ones_like(r)
        z_k = z.copy()
        harmonics = dict((k, amplitude * np.exp(1j * phase)) for k, amplitude, phase in self.harmonics)
        for k in range(1, max(harmonics, default=0) + 1):  # cos(k phi + p) = Re(z^k e^(i p))
            if k > 1:
                z_k *= z
            if k in harmonics:
                edge += (z_k * harmonics[k]).real
        if self.lobes:
            phi = np.angle(z)
            for angle, amplitude, width in self.lobes:
                wrapped = (phi - angle + np.pi) % (2 * np.pi) - np.pi
                edge += amplitude * np.exp(-0.5 * (wrapped / width) ** 2)
        return r / np.clip(edge, 0.3, None)

    def column_um(self, dx_um: np.ndarray, dy_um: np.ndarray, rho: np.ndarray):
        """(z_low, z_high) of the stained column at each point (equal where outside)."""
        inside = np.clip(1.0 - rho, 0.0, None)
        if self.profile == "lens":
            half_um = 0.5 * self.height_um * np.sqrt(inside * (1.0 + rho))  # sqrt(1 - rho^2)
            middle_um = self.z_base_um + 0.5 * self.height_um
            return middle_um - half_um, middle_um + half_um
        d2 = (dx_um - self.peak_offset_um[0]) ** 2 + (dy_um - self.peak_offset_um[1]) ** 2
        rise_um = (self.height_um - self.lamella_um) * np.exp(-0.5 * d2 / self.peak_width_um**2)
        taper = np.sqrt(np.clip(inside / EDGE_TAPER, 0.0, 1.0))  # thin but visible edge
        return np.full_like(rho, self.z_base_um), self.z_base_um + (self.lamella_um + rise_um) * taper

    def density(self, x_um: np.ndarray, y_um: np.ndarray, rho: np.ndarray, pixel_um: float) -> np.ndarray:
        """Stain density (per um^3) on the grid of 1D offsets x_um (columns) and y_um (rows)."""
        texture = np.ones((y_um.size, x_um.size))
        if self.texture:
            texture = self._pixel_mean_texture(x_um, y_um, pixel_um)
        texture = np.clip(texture, 0.15, None)
        for sx_um, sy_um, radius_um, factor in self.spots:
            r2 = (x_um[None, :] - sx_um) ** 2 + (y_um[:, None] - sy_um) ** 2
            texture *= 1.0 + (factor - 1.0) * np.exp(-0.5 * r2 / radius_um**2)
        if self.rim_boost:
            edge_distance_um = np.clip(1.0 - rho, 0.0, None) * min(self.semi_axes_um)
            texture *= 1.0 + self.rim_boost * np.exp(-edge_distance_um / RIM_DECAY_UM)
        return self.density_per_um3 * texture

    def _pixel_mean_texture(self, x_um: np.ndarray, y_um: np.ndarray, pixel_um: float) -> np.ndarray:
        """Texture averaged over each pixel (centers x_um, y_um), as a camera pixel collects it.

        Pixels coarser than the texture grid are sampled m x m times
        (m = pixel / grid, rounded up) and averaged, so coarse pixels see the
        mean stain, not aliased noise. The field itself does not depend on the
        pixel size, so it is computed once per blob and reused by every
        objective and by the quick previews.
        """
        field = _texture_field(self.texture_seed, self.max_radius_um, self.texture)
        middle = (field.shape[0] - 1) / 2
        m = max(1, math.ceil(pixel_um / TEXTURE_GRID_UM - 1e-9))
        sub_um = ((np.arange(m) + 0.5) / m - 0.5) * pixel_um
        ys_um, xs_um = (y_um[:, None] + sub_um).ravel(), (x_um[:, None] + sub_um).ravel()
        rows, cols = np.meshgrid(ys_um / TEXTURE_GRID_UM + middle, xs_um / TEXTURE_GRID_UM + middle, indexing="ij")
        samples = ndimage.map_coordinates(field, (rows, cols), order=1, mode="nearest")
        return samples.reshape(y_um.size, m, x_um.size, m).mean(axis=(1, 3))

    def translated(self, dx_um: float, dy_um: float) -> "Blob":
        return replace(self, center_um=(self.center_um[0] + dx_um, self.center_um[1] + dy_um))


@lru_cache(maxsize=512)  # one field per textured blob (a culture has ~135, ~34 MB in total)
def _texture_field(seed: int, radius_um: float, texture: tuple) -> np.ndarray:
    """1 + smoothed white noise on a grid centered on the blob (step TEXTURE_GRID_UM).

    One white-noise field is filtered in Fourier space with a sum of
    Gaussians, one per (width, std) in `texture`, weighted by the std; the
    result is scaled to the total std sqrt(sum std^2) (by Parseval, the
    variance of filtered unit white noise is the mean of |H|^2).
    Averaging over camera pixels happens when the field is sampled
    (Blob._pixel_mean_texture).
    """
    n = sfft.next_fast_len(2 * int(np.ceil(radius_um / TEXTURE_GRID_UM)) + 5, real=True)  # fast FFT size
    noise = np.random.default_rng(seed).standard_normal((n, n))
    fy, fx = sfft.fftfreq(n), sfft.rfftfreq(n)

    def gauss(f, width_steps):  # 1D factor of a separable 2D Gaussian transfer function
        return np.exp(-2 * np.pi**2 * width_steps**2 * f**2)
    widths = [w / TEXTURE_GRID_UM for w, _ in texture]
    amplitudes = [a for _, a in texture]
    # Variance of the filtered noise = mean of |H|^2 over all frequencies, also separable.
    variance = sum(a1 * a2 * np.mean(gauss(fy, w1) * gauss(fy, w2)) ** 2
                   for w1, a1 in zip(widths, amplitudes) for w2, a2 in zip(widths, amplitudes))
    scale = np.sqrt(sum(a**2 for a in amplitudes) / variance)
    transfer = sum(scale * a * np.outer(gauss(fy, w), gauss(fx, w)) for w, a in zip(widths, amplitudes))
    field = 1.0 + sfft.irfft2(sfft.rfft2(noise) * transfer, s=(n, n))
    return field.astype(np.float32)


def prepare_texture(blob: Blob) -> None:
    """Generate (and cache) the stain texture of a blob ahead of time, e.g. while the app is idle."""
    if blob.texture:
        _texture_field(blob.texture_seed, blob.max_radius_um, blob.texture)
