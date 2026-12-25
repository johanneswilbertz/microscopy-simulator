"""Moving point sources drawn on top of a cached specimen image (N1: single mRNAs).

The image is linear in the specimen, so point sources that move every frame (mRNAs carrying a few
dozen GFPs) are imaged on their own and added to the cached image of the static specimen, instead of
re-imaging the whole specimen every frame.

Each point is treated exactly as `specimens.rasterize` treats a point cloud (shared linearly between
its two nearest specimen planes) and imaged with the same OTF rows as the specimen, so widefield,
spinning disk, point scan, depth steps and a wrong immersion medium all apply unchanged. The PSF of
a plane at a given defocus is split in two:

- **core**: the PSF near the point, times a smooth radial taper (1 within CORE_FLAT_PX internal
  pixels, falling to 0 at CORE_PX: a hard edge would leave a square outline around defocused spots),
  drawn in real space at quarter-pixel positions (SUBPIXEL_STEPS per pixel; quarter-pixel phases
  are Fourier-shifted copies), so a spot moves smoothly instead of jumping from pixel to pixel;
- **halo**: the rest, PSF x (1 - taper) (Airy rings, out-of-focus light), on a grid HALO_BLOCK_PX times coarser: the
  points are shared bilinearly onto it and convolved by FFT with the block-summed halo, then the
  result is interpolated linearly onto the camera pixels. The halo is faint and smooth on this
  scale, so the coarse grid is invisible (<= ~1.5 % of a spot's peak), and it costs a few small FFTs
  instead of one full-size FFT per plane.

Both parts together hold all of the PSF's light. The images at a focus between lattice positions
are blended with the same cubic weights as `WidefieldImager.image_at`.
"""

from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft

CORE_PX = 16  # half width of the real-space core (internal pixels)
CORE_FLAT_PX = 6  # the core's taper is 1 out to here, then falls smoothly (cos^2) to 0 at CORE_PX
SUBPIXEL_STEPS = 4  # core positions per internal pixel and axis (quarter pixels)
HALO_BLOCK_PX = 4  # internal pixels per halo grid pixel
_CORE_FFT_PX = 2 * CORE_PX  # half width of the window Fourier-shifted for the sub-pixel cores
_BATCH_POINTS = 2000  # points drawn at once (limits temporary memory)


@dataclass(frozen=True)
class RowStamps:
    """The PSF of one OTF row, split for drawing: `cores` ((sub S)^2, w, w), the core summed onto
    camera pixels for each of the sub x SUBPIXEL_STEPS positions per camera pixel and axis (index
    py * sub S + px; `camera_cores`), and `halo_otf`, the rfft2 of the block-summed rest on the halo
    grid."""

    cores: np.ndarray
    halo_otf: np.ndarray

    @property
    def nbytes(self) -> int:
        return self.cores.nbytes + self.halo_otf.nbytes


def full_otf_row(otfs: np.ndarray, row: int, size_px: int) -> np.ndarray:
    """One plane's OTF on the whole rfft2 grid (size_px, size_px // 2 + 1). A table of half rows
    (OtfBuilder half_rows) holds only the non-negative frequencies; the negative ones mirror them."""
    otf = otfs[row]
    if otf.shape[0] == size_px:
        return otf
    half = otf.shape[0] - 1
    return np.concatenate([otf[:half + 1], otf[half - 1:0:-1]])


def add_half_band(full: np.ndarray, half: np.ndarray) -> None:
    """full (rfft2 grid) += a radially symmetric band stored for its b non-negative rows (b x b): row
    -k of the band reads row k (as slab_imaging._add_sub_band)."""
    band = half.shape[0]
    full[:band, :band] += half
    if band > 1:
        full[full.shape[0] - (band - 1):, :band] += half[band - 1:0:-1]


def point_psf(otf: np.ndarray, size_px: int, subpixels: int) -> np.ndarray:
    """Image on the internal grid of one molecule at grid index (0, 0) (periodic), aligned to the camera
    pixels as the specimen spectra are (`imaging._subpixel_alignment_ramp`)."""
    if subpixels > 1:
        shift_px = (subpixels - 1) / 2.0
        ramp_y = np.exp(-2j * np.pi * np.fft.fftfreq(size_px) * shift_px)
        ramp_x = np.exp(-2j * np.pi * np.fft.rfftfreq(size_px) * shift_px)
        otf = otf * np.outer(ramp_y, ramp_x).astype(np.complex64)
    return sfft.irfft2(otf, s=(size_px, size_px)).astype(np.float32)


def core_taper() -> np.ndarray:
    """(2C+1)^2 weights of the core: 1 within CORE_FLAT_PX of the center, cos^2 down to 0 at CORE_PX."""
    offsets = np.arange(-CORE_PX, CORE_PX + 1)
    r = np.hypot(offsets[:, None], offsets[None, :])
    fall = np.clip((r - CORE_FLAT_PX) / (CORE_PX - CORE_FLAT_PX), 0.0, 1.0)
    return (np.cos(0.5 * np.pi * fall) ** 2).astype(np.float32)


def _window(image: np.ndarray, half_px: int) -> np.ndarray:
    """The (2 half + 1)^2 pixels around index (0, 0) of a periodic image, centered."""
    index = np.arange(-half_px, half_px + 1) % image.shape[0]
    return image[np.ix_(index, index)]


def _shifted_cores(psf: np.ndarray, steps: int = SUBPIXEL_STEPS) -> np.ndarray:
    """The core at every quarter-pixel shift: a wider window Fourier-shifted, then its center cut out
    (the wider window keeps the shift's wrap-around away from the core). Shift 0 is the PSF itself."""
    wide = _window(psf, _CORE_FFT_PX)
    spectrum = sfft.fft2(wide)
    freq = sfft.fftfreq(wide.shape[0])
    inner = slice(_CORE_FFT_PX - CORE_PX, _CORE_FFT_PX + CORE_PX + 1)
    cores = np.empty((steps**2, 2 * CORE_PX + 1, 2 * CORE_PX + 1), dtype=np.float32)
    for qy in range(steps):
        ramp_y = np.exp(-2j * np.pi * freq * qy / steps)
        for qx in range(steps):
            if qy == qx == 0:
                cores[0] = wide[inner, inner]
                continue
            ramp_x = np.exp(-2j * np.pi * freq * qx / steps)
            shifted = sfft.ifft2(spectrum * np.outer(ramp_y, ramp_x)).real
            cores[qy * steps + qx] = shifted[inner, inner]
    return cores * core_taper()


def _binning(camera: "CameraGrid", rows: bool) -> np.ndarray:
    """(sub, w, 2C+1): for a core centered on sub-pixel a of its camera pixel, the matrix summing its
    internal rows (`rows`, with the line scan's row weights) or columns into w camera pixels, the
    first one floor(-C / sub) pixels from the center's."""
    sub, width = camera.subpixels, 2 * CORE_PX + 1
    first, last = (-CORE_PX) // sub, (sub - 1 + CORE_PX) // sub
    weights = camera.row_weights() if rows else np.ones(sub)
    matrix = np.zeros((sub, last - first + 1, width))
    for a in range(sub):
        for o in range(-CORE_PX, CORE_PX + 1):
            matrix[a, (a + o) // sub - first, o + CORE_PX] = weights[(a + o) % sub]
    return matrix


def camera_cores(cores: np.ndarray, camera: "CameraGrid") -> np.ndarray:
    """The quarter-pixel cores on the internal grid summed onto camera pixels, for every sub-pixel a
    the core's center can lie on (index (a S + q) per axis): a spot then adds one small kernel straight
    to the camera image (as `imaging.to_camera_pixels` would sum it)."""
    steps, sub = camera.steps, camera.subpixels
    if sub == 1 and not camera.line_scan:
        return cores
    width = cores.shape[-1]
    by, bx = _binning(camera, rows=True), _binning(camera, rows=False)
    grid = cores.reshape(steps, steps, width, width)
    binned = np.einsum("aiw,pqwv,bjv->apbqij", by, grid, bx, optimize=True)
    return binned.reshape((sub * steps) ** 2, by.shape[1], bx.shape[1]).astype(np.float32)


def row_stamps(psf: np.ndarray, camera: "CameraGrid") -> RowStamps:
    """Split one plane's point image into its sub-pixel cores (on camera pixels) and its halo (see
    module docstring)."""
    size = psf.shape[0]
    halo = psf.copy()
    index = np.arange(-CORE_PX, CORE_PX + 1) % size
    halo[np.ix_(index, index)] *= 1.0 - core_taper()
    n = size // HALO_BLOCK_PX
    blocks = halo.reshape(n, HALO_BLOCK_PX, n, HALO_BLOCK_PX).sum(axis=(1, 3))
    return RowStamps(camera_cores(_shifted_cores(psf, camera.steps), camera), sfft.rfft2(blocks).astype(np.complex64))


def focus_terms(position: float, weights_fn) -> list[tuple[int, float]]:
    """(focus lattice position, weight) of the images blended for this focus (in z steps), as the
    imagers' `image_at` blend them (exactly one at a lattice position)."""
    if abs(position - round(position)) < 1e-6:
        return [(int(round(position)), 1.0)]
    first, weights = weights_fn(position)
    return [(first + i, float(v)) for i, v in enumerate(weights)]


def grid_points(setup, plane_lattice: np.ndarray, stage_xy_um, positions_um: np.ndarray, amounts) -> "GridPoints":
    """Points in specimen coordinates on an imager's internal grid and specimen planes (clamped to them)."""
    pixel_um, center = setup.internal_pixel_size_nm / 1000.0, setup.internal_padded_size_px // 2
    z = np.asarray(positions_um[:, 2], dtype=float) / setup.z_step_um
    lower = np.clip(np.floor(z), plane_lattice[0], plane_lattice[-1] - 1)
    return GridPoints((positions_um[:, 1] - stage_xy_um[1]) / pixel_um + center,
                      (positions_um[:, 0] - stage_xy_um[0]) / pixel_um + center,
                      lower.astype(np.intp), np.clip(z - lower, 0.0, 1.0), np.asarray(amounts, dtype=float))


@dataclass(frozen=True)
class GridPoints:
    """Points on the internal grid: fractional row / column indices (`rows`, `cols`; a point at
    specimen x = 0 lies at index size // 2, as in `specimens.rasterize`), the index of the lower of
    their two specimen planes (`planes`, relative to the focus lattice position used), the weight of
    the upper plane (`upper`) and their molecules (`amounts`)."""

    rows: np.ndarray
    cols: np.ndarray
    planes: np.ndarray
    upper: np.ndarray
    amounts: np.ndarray

    def on_planes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(rows, cols, plane, molecules) with each point split over its two planes."""
        return (np.concatenate([self.rows, self.rows]), np.concatenate([self.cols, self.cols]),
                np.concatenate([self.planes, self.planes + 1]),
                np.concatenate([self.amounts * (1.0 - self.upper), self.amounts * self.upper]))


@dataclass(frozen=True)
class CameraGrid:
    """How the internal grid maps onto camera pixels (as `imaging.to_camera_pixels`): `subpixels` per
    camera pixel and axis, `padding_px` camera pixels of padding on each side, `image_px` across the
    image, and `line_scan` (a point scan with sub-pixels records each line at one height)."""

    subpixels: int
    padding_px: int
    image_px: int
    line_scan: bool = False
    # positions per internal pixel and axis at which points are drawn: SUBPIXEL_STEPS, or 1 for the quick
    # previews (their coarse pixels undersample the PSF, and a Fourier shift would ring along the axes)
    steps: int = SUBPIXEL_STEPS

    def row_weights(self) -> np.ndarray:
        """Weight of each sub-pixel row within its camera pixel (1, or sub / m on the m central rows
        of a line scan, 0 elsewhere)."""
        sub = self.subpixels
        weights = np.ones(sub)
        if self.line_scan and sub > 1:
            weights[:] = 0.0
            central = np.arange((sub - 1) // 2, sub // 2 + 1)
            weights[central] = sub / central.size
        return weights


class PointSourceLayer:
    """Draws points with an imager's optics; keeps the split PSF of every OTF row it has used."""

    def __init__(self, size_px: int, camera: CameraGrid) -> None:
        if size_px % HALO_BLOCK_PX:
            raise ValueError(f"grid of {size_px} px is not a multiple of {HALO_BLOCK_PX}")
        self.size_px, self.camera = size_px, camera
        self._rows: dict[tuple, RowStamps] = {}
        self._blend_key, self._blended = None, {}  # plane -> (core, halo) at the last focus (`draw`)

    @property
    def nbytes(self) -> int:
        return sum(s.nbytes for s in self._rows.values())

    def forget(self, step: int | None = None) -> None:
        """Drop the stamps of depth step `step` (all if None): the OTF table they came from changed."""
        for key in [k for k in self._rows if step is None or k[0] == step]:
            del self._rows[key]
        self._blend_key, self._blended = None, {}

    def stamps(self, key: tuple, make_otf) -> RowStamps:
        """The split PSF of one plane offset (`key` names it for the cache; key[0] is its depth step);
        `make_otf()` gives its OTF on the whole rfft2 grid."""
        if key not in self._rows:
            self._rows[key] = row_stamps(point_psf(make_otf(), self.size_px, self.camera.subpixels), self.camera)
        return self._rows[key]

    def draw(self, points: GridPoints, blend, blend_key=None) -> np.ndarray:
        """The points' image on the camera pixels. `blend(plane)` gives the list of (weight, RowStamps)
        whose weighted sum is the PSF of that plane at this focus; `blend_key` names that focus (the
        blended PSFs are kept while it stays the same: live view at a fixed focus)."""
        rows, cols, planes, amounts = points.on_planes()
        keep = amounts != 0.0
        rows, cols, planes, amounts = rows[keep], cols[keep], planes[keep], amounts[keep]
        n_px = self.camera.image_px
        image = np.zeros(n_px * n_px)
        if not amounts.size:
            return image.reshape(n_px, n_px).astype(np.float32)
        used = np.unique(planes)
        cores, halos = self._tables(used, blend, blend_key)
        slot = np.searchsorted(used, planes).astype(np.intp)
        for start in range(0, amounts.size, _BATCH_POINTS):
            part = slice(start, start + _BATCH_POINTS)
            _add_cores(image, self.camera, rows[part], cols[part], slot[part], amounts[part], cores)
        halo = _halo_grid(self.size_px // HALO_BLOCK_PX, rows, cols, slot, amounts, halos)
        return (image.reshape(n_px, n_px) + halo_on_camera(halo, self.camera)).astype(np.float32)


    def _tables(self, planes: np.ndarray, blend, blend_key) -> tuple[np.ndarray, np.ndarray]:
        """(cores, halo OTFs) of each plane in `planes`, each the weighted sum `blend(plane)` gives."""
        if blend_key is None or blend_key != self._blend_key:
            self._blend_key, self._blended = blend_key, {}
        for plane in planes:
            if int(plane) not in self._blended:
                terms = blend(int(plane))
                self._blended[int(plane)] = (sum(np.float32(w) * s.cores for w, s in terms).astype(np.float32),
                                             sum(np.complex64(w) * s.halo_otf for w, s in terms))
        return (np.stack([self._blended[int(p)][0] for p in planes]),
                np.stack([self._blended[int(p)][1] for p in planes]))


def _camera_place(index: np.ndarray, camera: CameraGrid) -> tuple[np.ndarray, np.ndarray]:
    """(kernel phase a S + q, first camera pixel of its kernel) of points at fractional internal
    indices along one axis (nearest quarter internal pixel)."""
    steps, sub = camera.steps, camera.subpixels
    quarter = np.rint(index * steps).astype(np.intp)
    internal = quarter // steps - camera.padding_px * sub
    return (internal % sub) * steps + quarter % steps, internal // sub + (-CORE_PX) // sub


def _add_cores(image, camera: CameraGrid, rows, cols, slot, amounts, cores) -> None:
    """Add each point's core kernel (camera_cores) to the flat camera image; parts outside are dropped."""
    n, width, phases = camera.image_px, cores.shape[-1], camera.subpixels * camera.steps
    phase_y, top = _camera_place(rows, camera)
    phase_x, left = _camera_place(cols, camera)
    values = amounts[:, None, None] * cores[slot, phase_y * phases + phase_x]
    offsets = np.arange(width)
    cam_rows, cam_cols = top[:, None] + offsets, left[:, None] + offsets
    edge = np.flatnonzero((top < 0) | (top + width > n) | (left < 0) | (left + width > n))
    if edge.size:  # rare: kernels reaching past the image edge lose their outer part
        values[edge] *= (((cam_rows[edge] >= 0) & (cam_rows[edge] < n))[:, :, None]
                         * ((cam_cols[edge] >= 0) & (cam_cols[edge] < n))[:, None, :])
    index = np.clip(cam_rows, 0, n - 1)[:, :, None] * n + np.clip(cam_cols, 0, n - 1)[:, None, :]
    image += np.bincount(index.ravel(), values.ravel(), minlength=image.size)


def _halo_grid(n, rows, cols, slot, amounts, halos) -> np.ndarray:
    """The halos of all points on the n x n halo grid (pixel j holds the light of internal pixels
    B j .. B j + B - 1, B = HALO_BLOCK_PX): points shared bilinearly onto it (a point at internal
    index 0 lies on halo pixel 0, as the block-summed halo assumes), one plane at a time convolved
    (FFT) with that plane's halo."""
    y, x = rows / HALO_BLOCK_PX, cols / HALO_BLOCK_PX
    y0, x0 = np.floor(y).astype(np.intp), np.floor(x).astype(np.intp)
    ty, tx = y - y0, x - x0
    flat, weights = [], []
    for dy, wy in ((0, 1.0 - ty), (1, ty)):
        for dx, wx in ((0, 1.0 - tx), (1, tx)):
            flat.append(slot * n * n + ((y0 + dy) % n) * n + (x0 + dx) % n)
            weights.append(amounts * wy * wx)
    coarse = np.bincount(np.concatenate(flat), np.concatenate(weights), minlength=len(halos) * n * n)
    spectra = sfft.rfft2(coarse.reshape(len(halos), n, n).astype(np.float32))
    return sfft.irfft2(np.einsum("jab,jab->ab", spectra, halos), s=(n, n))


def _camera_interpolation(n: int, camera: CameraGrid) -> np.ndarray:
    """(image_px, n) linear interpolation from the halo grid to the camera pixels of the image (after
    the padding), times the share of a halo pixel one camera pixel covers."""
    subpixels, image_px = camera.subpixels, camera.image_px
    center_px = ((camera.padding_px + np.arange(image_px) + 0.5) * subpixels - 0.5
                 - (HALO_BLOCK_PX - 1) / 2) / HALO_BLOCK_PX
    low = np.floor(center_px).astype(np.intp)
    t = center_px - low
    matrix = np.zeros((image_px, n))
    matrix[np.arange(image_px), low % n] += 1.0 - t
    matrix[np.arange(image_px), (low + 1) % n] += t
    return matrix * (subpixels / HALO_BLOCK_PX)


def halo_on_camera(halo: np.ndarray, camera: CameraGrid) -> np.ndarray:
    """The halo grid interpolated onto the image's camera pixels (light per camera pixel)."""
    matrix = _camera_interpolation(halo.shape[0], camera)
    return (matrix @ halo @ matrix.T).astype(np.float32)
