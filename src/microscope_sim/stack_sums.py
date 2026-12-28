"""One-pass sums of a thick specimen's Z-stack (issue #153).

A thick specimen's focus image is a sum over its planes: near the focus, plane spectrum x near weight x
exact OTF; farther away, the coarse haze (slab_imaging.SlabImager). The live view computes one focus at a
time, and a stack plane between two focus lattice positions costs two such sums, each over the hundreds
of planes of a deep depth step's window. Neighbouring stack planes need almost the same planes.

This module sums the same terms in another order: one pass over the specimen's plane chunks, each chunk
drawn once (at the widest band any focus needs), and each plane added to every focus of the stack that
needs it. The sum is linear, so a focus between lattice positions (weights w_k) and its depth steps
(weights w_s) use one blended transfer function per plane, sum over k and s of w_k w_s near weight x OTF,
instead of separate images blended afterwards. The radial OTFs of the depth steps are summed before
they are spread over the 2D band, once per plane and focus.

Differences from the live view's images: each plane keeps the widest band of its blended terms (the live
view cuts each lattice image's terms at their own band, where the OTF falls below BAND_CONTRAST), and
fresh chunks are not rounded to half precision. Tissue images agree to ~1e-5 of the peak; a bead block
(sharp points) to ~1 % with BAND_CONTRAST 1e-3, ~2e-5 with 1e-6 (tests/test_stack_parity.py).
"""

import math
import time

import numpy as np

from .point_sources import focus_terms
from .slab_imaging import CHUNK_PLANES, SlabImager, band_row_index

FINISH_SHARE = 0.05  # share of `progress` for the haze and inverse FFT of each focus (after all chunks)
# Sums time of one stack plane in one pass, per sums time of a focus image of the live view (chunk drawing
# apart): zebrafish 63x oil, 19 planes at ~60 um focal depth, one dye: 0.40 s against 0.53 s (DESIGN §4).
ONE_PASS_SUMS_PER_IMAGE = 0.75


def _window(imager: SlabImager, windows: dict, step: int) -> tuple[int, np.ndarray, np.ndarray]:
    """(first plane offset, near weights, bands) of one depth step's near window (step 0: the imager's)."""
    if step == 0:
        return -imager._near_reach, imager._near_w, imager._need0
    window = windows[step]
    return window.first_offset, window.weights, window.bands


class _FocusSum:
    """What one focus of the stack needs: its terms (lattice position k, weight w_k x w_s, depth step s,
    window), the band of every plane in reach, and its near sum so far."""

    def __init__(self, imager: SlabImager, z_focus_um: float, windows: dict) -> None:
        self.z_focus_um = z_focus_um
        self.focus = focus_terms(z_focus_um / imager.setup.z_step_um, imager._focus_weights)
        self.terms = [(k, w_k * w_s, step, *_window(imager, windows, step))
                      for k, w_k in self.focus for step, w_s in imager._pairs(k)]
        self.first_plane = min(k + first for k, _, _, first, _, _ in self.terms)
        end = max(k + first + weights.size for k, _, _, first, weights, _ in self.terms)
        self.bands = np.zeros(end - self.first_plane, dtype=int)
        for k, _, _, first, weights, bands in self.terms:
            part = slice(k + first - self.first_plane, k + first - self.first_plane + weights.size)
            self.bands[part] = np.maximum(self.bands[part], np.where(weights > 0, bands, 0))
        self.near = np.zeros((imager._band_rows.size, imager._top), dtype=np.complex64)

    def band(self, plane: int) -> int:
        """Band this focus needs of a plane (lattice index; 0: not near)."""
        i = plane - self.first_plane
        return int(self.bands[i]) if 0 <= i < self.bands.size else 0

    def otf(self, imager: SlabImager, windows: dict, plane: int, band: int) -> np.ndarray:
        """Blended near OTF (half band, band x band, float32) of a plane: sum over the terms of weight x
        near weight x OTF; the depth steps' radial OTFs are summed first and spread over the band once."""
        total, radial = None, {}  # radial: expander id -> (expander, summed radial OTF)
        for k, weight, step, first, weights, _ in self.terms:
            m = plane - k
            if not 0 <= m - first < weights.size or weights[m - first] <= 0:
                continue
            w = weight * weights[m - first]
            if step == 0:
                part = w * imager._near_otf(m)[:band, :band]
                total = part if total is None else total + part
            else:
                optics = windows[step].optics
                row = w * optics.near_radial[m - optics.first_offset]
                expander, summed = radial.get(id(optics.expander), (optics.expander, 0.0))
                radial[id(optics.expander)] = (expander, summed + row)
        for expander, summed in radial.values():
            spread = expander.expand(summed, band)
            total = spread if total is None else total + spread
        return total.astype(np.float32, copy=False)


def _add_plane(total: np.ndarray, spectrum: np.ndarray, otf: np.ndarray, negative: int) -> None:
    """total += spectrum x OTF over a band (slab_imaging._add_sub_band): `spectrum` holds a wider band's
    rows (non-negative first, negative last); the OTF is stored for the non-negative rows."""
    band = otf.shape[0]
    total[:band, :band] += spectrum[:band, :band] * otf
    if negative:
        total[total.shape[0] - negative:, :band] += spectrum[spectrum.shape[0] - negative:, :band] * otf[negative:0:-1]


class StackSums:
    """The focus images of a stack (one dye, one imager) in one pass over the specimen chunks, in short
    steps (`advance`); then `store` hands them to the imager, whose `image_at` returns them.

    `windows`: depth step -> its trimmed window (depth_slab.StepWindow) for every step these focus
    positions blend; held here, so the imager may drop them meanwhile."""

    def __init__(self, imager: SlabImager, focus_um: list[float], windows: dict) -> None:
        self.imager, self.windows = imager, windows
        self.targets = [_FocusSum(imager, z, windows) for z in focus_um]
        self._first = int(imager._plane_lattice[0])
        n_planes = imager._plane_lattice.size
        low = max(min(t.first_plane for t in self.targets) - self._first, 0)
        high = min(max(t.first_plane + t.bands.size for t in self.targets) - self._first, n_planes)
        self._chunks = list(range(low // CHUNK_PLANES, (high - 1) // CHUNK_PLANES + 1)) if high > low else []
        self._next_chunk, self._next_plane, self._spectra = 0, 0, None
        self.images: dict[float, np.ndarray] = {}

    @property
    def done(self) -> bool:
        return len(self.images) == len(self.targets)

    @property
    def progress(self) -> float:
        """Fraction of the work done (chunks, then the finishing of each focus)."""
        if self._chunks:
            chunks = min((self._next_chunk + self._next_plane / CHUNK_PLANES) / len(self._chunks), 1.0)
        else:  # no planes near any of these focus positions (e.g. the yolk far below): only the haze
            chunks = 1.0
        return (1.0 - FINISH_SHARE) * chunks + FINISH_SHARE * len(self.images) / len(self.targets)

    def advance(self, time_budget_ms: float = math.inf) -> bool:
        """Add planes, then finish focus images, for about `time_budget_ms` (at least one plane or image).
        Returns True when every image is done."""
        deadline_s = time.perf_counter() + time_budget_ms / 1000.0
        while self._next_chunk < len(self._chunks):
            self._add_next_plane()
            if time.perf_counter() >= deadline_s:
                return False
        for target in self.targets:
            if target.z_focus_um not in self.images:
                haze = self.imager.haze_mix(target.focus, self.windows)
                self.images[target.z_focus_um] = self.imager.finished_image(target.near, haze)
                target.near = None
                if time.perf_counter() >= deadline_s and not self.done:
                    return False
        return True

    def _add_next_plane(self) -> None:
        """Add the next plane of the current chunk to every focus that needs it (drawing the chunk first)."""
        chunk = self._chunks[self._next_chunk]
        plane = chunk * CHUNK_PLANES + self._next_plane + self._first
        if self._spectra is None:
            self._spectra = self._draw(chunk)
        band, spectra = self._spectra
        if band:
            spectrum = spectra[self._next_plane] if self._next_plane < spectra.shape[0] else None
            size = self.imager.setup.internal_padded_size_px
            for target in self.targets:
                need = target.band(plane)
                if need and spectrum is not None:
                    otf = target.otf(self.imager, self.windows, plane, need)
                    _add_plane(target.near, spectrum, otf, band_row_index(size, need).size - need)
        self._next_plane += 1
        if self._next_plane == CHUNK_PLANES:
            self._next_chunk, self._next_plane, self._spectra = self._next_chunk + 1, 0, None

    def _draw(self, chunk: int) -> tuple[int, np.ndarray | None]:
        """(widest band any focus needs of this chunk's planes, their spectra at that band); (0, None) if none."""
        first = chunk * CHUNK_PLANES + self._first
        band = max((t.band(p) for t in self.targets for p in range(first, first + CHUNK_PLANES)), default=0)
        if not band:
            return 0, None
        imager = self.imager
        spectra = imager._chunk_spectra(imager._specimen, chunk, band, bool(imager._exact_beads))
        return band, spectra.astype(np.complex64, copy=False)

    def store(self) -> None:
        """Give the finished images to the imager (its `image_at` returns them until `release`)."""
        self.imager.keep_stack_images(self.images)

    def release(self) -> None:
        self.imager.drop_stack_images()
