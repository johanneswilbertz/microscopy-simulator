"""Cache of image-formation engines, one per setup, specimen and stage position.

Each specimen gets the engine its thickness needs:

- thin specimens (cell layers, bead slides): imaging.WidefieldImager, which
  keeps every specimen plane and the exact OTF of every plane-focus offset;
- thick specimens (tissue, gel blocks), when that would exceed
  slab_imaging.EXACT_MEMORY_LIMIT_MB: slab_imaging.SlabImager, an exact near
  slab plus a coarse, light-conserving far haze.

Both are prepared the same way: their optics (OTFs) are computed step by step
by a builder (imaging.OtfBuilder or slab_imaging.SlabOptics), so the app stays
responsive, and are shared by every stage position of the same setup.
"""

from collections import OrderedDict

import numpy as np

from .imaging import (
    ImagingSetup, OtfBuilder, ProfileBuilder, WidefieldImager, otf_defocus_um, otf_table_defocus_um, otf_window,
    spectra_key,
)
from .slab_imaging import (
    SlabImager, SlabOptics, SlabPlan, cached_plan, exact_fits, haze_max_offset, specimen_thickness_um,
)
from .depth_slab import SlabStepOptics
from .presets import THICK_SPECIMEN_UM
from .specimens import Specimen


def engine_depth_um(specimen: Specimen, focus_range_um=None) -> float:
    """The depth an engine for this (one-dye) specimen must cover: its thickness, or, inside a
    thick specimen (focus range deeper than THICK_SPECIMEN_UM), the whole focus range. The
    exact engine keeps a transfer function for every plane-to-focus distance, so a thin
    layer (a leaf's epidermis) focused through 100 um of leaf costs as much as a thick one."""
    depth_um = specimen_thickness_um(specimen)
    if focus_range_um is not None and focus_range_um[1] - focus_range_um[0] > THICK_SPECIMEN_UM:
        depth_um = max(depth_um, focus_range_um[1] - focus_range_um[0])
    return round(depth_um, 3)


def slab_plan(setup: ImagingSetup, specimen: Specimen, focus_range_um=None) -> SlabPlan | None:
    """The thick-specimen split for this setup and specimen, or None: the exact engine.

    Takes ~0.5 s the first time per setup and depth (then remembered).
    """
    return cached_plan(setup, engine_depth_um(specimen, focus_range_um))


def surely_exact(setup: ImagingSetup, specimen: Specimen, focus_range_um=None) -> bool:
    """True if this specimen keeps the exact engine, known without the ~0.5 s slab search."""
    return exact_fits(setup, engine_depth_um(specimen, focus_range_um))


def _shared_optics(builder):
    """What a builder shares with its imagers: the OTF array, or the SlabOptics (SlabStepOptics) itself."""
    return builder if isinstance(builder, (SlabOptics, SlabStepOptics)) else builder.otfs


class ImagerCache:
    """Keeps imagers for recently used objectives, specimens and stage
    positions, so that switching back is instant instead of repeating setup.
    Imagers that differ only in stage position share one set of optics, so a
    new stage position only re-renders the specimen (the slow OTFs are reused).

    Optics are computed by builders, step by step; the dyes of one objective
    and medium can share one diffraction integral (`group`, see ProfileBuilder).
    An exact imager may be created while its OTFs are still being finished.

    The least recently used imager is dropped when the total memory exceeds
    `memory_budget_mb`; the `keep_recent` most recently used imagers (all
    those needed for the current frame, e.g. one per dye) are always kept.
    """

    # Shared profile tables (the diffraction integrals, 1-5 MB each) kept: the turret's lenses with their
    # depth steps fit (~45 MB for fixed cells under air), so lenses prefetched while idle (U12) stay.
    PROFILE_CACHE_MB = 64.0

    def __init__(self, memory_budget_mb: float = 800.0) -> None:
        self.memory_budget_mb = memory_budget_mb
        self._imagers: OrderedDict[tuple, WidefieldImager | SlabImager] = OrderedDict()
        self._builders: dict[tuple, OtfBuilder | SlabOptics] = {}  # optics being computed step by step
        self._profiles: OrderedDict[tuple, ProfileBuilder] = OrderedDict()

    def get(
        self,
        setup: ImagingSetup,
        specimen: Specimen,
        focus_range_um: tuple[float, float] | None = None,
        stage_xy_um: tuple[float, float] = (0.0, 0.0),
        keep_recent: int = 1,
        group: tuple[tuple, ...] | None = None,
    ) -> WidefieldImager | SlabImager:
        """Return the cached imager for these settings, creating it if needed.

        Optics not computed yet are computed now (all of them). An exact imager
        whose builder is still at work shares its unfinished OTFs.
        """
        key = (setup, specimen, focus_range_um, stage_xy_um)
        if key in self._imagers:
            self._imagers.move_to_end(key)
        else:
            optics = self.optics(key[:3])
            if optics is None or (isinstance(optics[0], SlabOptics) and not optics[1].all()):
                self.builder(setup, specimen, focus_range_um, group).advance()  # compute now
                optics = self.optics(key[:3])
            otfs, ready = optics
            if isinstance(otfs, SlabOptics):
                self._imagers[key] = SlabImager(setup, specimen, slab_plan(*key[:3]), focus_range_um, stage_xy_um, otfs)
            else:
                self._imagers[key] = WidefieldImager(
                    setup, specimen, focus_range_um, stage_xy_um, otfs, None if ready.all() else ready,
                    spectra_donor=self._spectra_donor(key),
                )
            if ready.all():
                self._builders.pop(key[:3], None)
        self.enforce_budget(keep_recent)
        return self._imagers[key]

    def _spectra_donor(self, key: tuple) -> WidefieldImager | None:
        """A cached imager whose specimen spectra this one can share (`imaging.spectra_key`): a
        pinhole change then costs new optics only, not a second copy of the specimen."""
        wanted = spectra_key(*key)
        return next((im for k, im in self._imagers.items()
                     if isinstance(im, WidefieldImager) and spectra_key(*k) == wanted), None)

    def optics(self, optics_key: tuple) -> tuple[np.ndarray | SlabOptics, np.ndarray] | None:
        """(OTFs, finished-plane mask) for (setup, specimen, focus range), finished or
        still being computed; None if nothing was started. For a thick specimen:
        (SlabOptics, [done])."""
        builder = self._builders.get(optics_key)
        if isinstance(builder, (SlabOptics, SlabStepOptics)):
            return builder, np.array([builder.done])
        if builder is not None:
            return builder.otfs, builder.ready
        donor = next((im for k, im in self._imagers.items() if k[:3] == optics_key), None)
        if donor is not None:
            return donor.otfs, np.ones(1 if isinstance(donor, SlabImager) else otf_defocus_um(*optics_key).size, dtype=bool)
        return None

    def builder(self, setup, specimen, focus_range_um=None, group: tuple[tuple, ...] | None = None):
        """The step-by-step optics computation for this setup (started on first request):
        an OtfBuilder, or a SlabOptics for a thick specimen.

        `group`: optics keys (setup, specimen, focus range) of all dyes that
        should share one diffraction integral (same objective and medium).
        """
        key = (setup, specimen, focus_range_um)
        if key not in self._builders:
            profiles = self.shared_profiles(key, group)
            plan = slab_plan(*key)
            if plan is None:  # half rows: the OTF is radially symmetric, OTF(-fy) = OTF(fy)
                self._builders[key] = OtfBuilder(setup, otf_defocus_um(*key), profiles, half_rows=True)
            else:
                max_offset = haze_max_offset(*key)
                self._builders[key] = (self._shared_slab_optics(setup, plan, max_offset)
                                       or SlabOptics(setup, plan, max_offset, profiles))
        return self._builders[key]

    def _shared_slab_optics(self, setup: ImagingSetup, plan: SlabPlan, max_offset: int) -> SlabOptics | None:
        """A thick specimen's optics built (or being built) for another specimen with the same setup and
        plan, if its haze table reaches `max_offset`; else None. The near OTFs depend on setup and plan only,
        and the haze nodes are one geometric series from the near window's edge, so the table of a larger
        offset holds a smaller one's rows exactly (the zebrafish's EGFP serves Arabidopsis and the bead block)."""
        tables = [b for b in self._builders.values() if isinstance(b, SlabOptics)]
        tables += [im.otfs for im in self._imagers.values() if isinstance(im, SlabImager)]
        return next((t for t in tables if not t.quick and t.setup == setup and t.plan == plan
                     and t.max_offset >= max_offset), None)

    def shared_profiles(self, key: tuple, group: tuple[tuple, ...] | None) -> ProfileBuilder | None:
        """The diffraction integral the optics of `key` (setup, specimen, focus range) share with the other
        dyes of `group`, or None: dyes of thin specimens share one; a thick specimen's few near OTFs are
        computed per dye (sharing would need every dye's slab search at once)."""
        if not (group and key in group and surely_exact(*key)):
            return None
        return self._profile_builder(tuple(k for k in group if surely_exact(*k[:3])))

    def step_builder(self, key: tuple, defocus_um: np.ndarray, group: tuple[tuple[tuple, np.ndarray], ...]):
        """OTFs of one depth step (depth.py) for these defocus values, every signed one, in short steps
        (started on first request). `key`: (setup with its depth step, specimen, focal planes served);
        `group`: (key, defocus) of every dye at this step: they share one diffraction integral."""
        if key not in self._builders:
            self._builders[key] = OtfBuilder(key[0], defocus_um, self.step_profiles(group), mirrored=False,
                                             half_rows=True)
        return self._builders[key]

    def step_profiles(self, group: tuple[tuple[tuple, np.ndarray], ...]) -> ProfileBuilder:
        """The diffraction integral shared by the dyes of one depth step: `group` is (key, defocus) per dye."""
        group_key = tuple(k for k, _ in group)
        if group_key not in self._profiles:
            self._profiles[group_key] = ProfileBuilder([(k[0], d) for k, d in group])
            self.trim_profiles(keep=group_key)
        return self._profile_builder(group_key)

    def slab_step_builder(self, key: tuple, plan, max_offset: int) -> SlabStepOptics:
        """The optics of one depth step of a thick specimen (depth_slab.py: its own near window, radial near
        OTFs and haze), in short steps (started on first request). `key` as in `step_builder`."""
        if key not in self._builders:
            self._builders[key] = SlabStepOptics(key[0], plan, max_offset)
        return self._builders[key]

    def _profile_builder(self, group: tuple[tuple, ...]) -> ProfileBuilder:
        if group not in self._profiles:
            self._profiles[group] = ProfileBuilder([(k[0], self._table_defocus_um(k)) for k in group])
            self.trim_profiles(keep=group)
        self._profiles.move_to_end(group)
        return self._profiles[group]

    def drop_profiles_except(self, keep_ids: set[int]) -> None:
        """Drop the profile tables not in `keep_ids` (ids of ProfileBuilders), e.g. those prefetched for
        lenses that are no longer likely; an optics computation still at work keeps its own reference."""
        for key in [k for k, p in self._profiles.items() if id(p) not in keep_ids]:
            del self._profiles[key]

    def trim_profiles(self, keep: tuple | None = None) -> None:
        """Drop the least recently used profile tables beyond PROFILE_CACHE_MB (never `keep`; a table
        grows while it is computed, so this also runs after a prefetch step)."""
        while len(self._profiles) > 1 and self.profiles_mb > self.PROFILE_CACHE_MB:
            oldest = next(iter(self._profiles))
            if oldest == keep:
                self._profiles.move_to_end(oldest)
                continue
            del self._profiles[oldest]

    @staticmethod
    def _table_defocus_um(optics_key: tuple) -> np.ndarray:
        """Defocus values the profile table must hold for one dye: those of its OTF table
        (a thick specimen's near OTFs: every signed defocus, see SlabOptics)."""
        defocus_um = otf_defocus_um(*optics_key)
        return defocus_um if slab_plan(*optics_key) is not None else otf_table_defocus_um(optics_key[0], defocus_um)

    def keep_builders(self, optics_keys: set[tuple]) -> None:
        """Drop unfinished optics computations not in `optics_keys` ((setup, specimen, focus range)),
        e.g. after the student switched on before they finished; this frees their memory.
        Imagers sharing their unfinished OTFs are dropped too."""
        for key in [k for k in self._builders if k not in optics_keys]:
            builder = self._builders.pop(key)
            if not builder.done:
                shared = _shared_optics(builder)
                for k in [k for k, im in self._imagers.items() if im.otfs is shared]:
                    del self._imagers[k]

    def drop_step_builders(self, keep: set[tuple]) -> None:
        """Drop the optics of depth steps (depth.py) not in `keep`: an imager holds a step's tables only
        while its focus needs them, so a deep Z-stack would otherwise pile up every step it crossed."""
        for key in [k for k in self._builders if k[0].depth_travel_waves and k not in keep]:
            del self._builders[key]

    def setups(self) -> list[ImagingSetup]:
        """Setups of all cached imagers and optics computations."""
        return [key[0] for key in self._imagers] + [key[0] for key in self._builders]

    def cached(self, setup, specimen, focus_range_um=None, stage_xy_um=(0.0, 0.0)):
        """The cached imager for exactly these settings, or None (nothing is computed)."""
        return self._imagers.get((setup, specimen, focus_range_um, stage_xy_um))

    def has(self, setup, specimen, focus_range_um=None, stage_xy_um=(0.0, 0.0)) -> bool:
        """True if an imager for exactly these settings is cached (no setup needed)."""
        return (setup, specimen, focus_range_um, stage_xy_um) in self._imagers

    def has_otfs(self, setup, specimen, focus_range_um=None) -> bool:
        """True if all optics for this setup are ready (a new stage position is then fast)."""
        optics = self.optics((setup, specimen, focus_range_um))
        return optics is not None and bool(optics[1].all())

    def has_otfs_at(self, setup, specimen, focus_range_um, z_focus_um: float) -> bool:
        """True if the optics needed for an image at this focus are ready (a thick
        specimen's images all need all of its optics)."""
        optics = self.optics((setup, specimen, focus_range_um))
        if optics is None:
            return False
        if isinstance(optics[0], SlabOptics):
            return bool(optics[1].all())
        start, stop = otf_window(setup, specimen, focus_range_um, z_focus_um)
        return bool(optics[1][start:stop].all())

    @property
    def profiles_mb(self) -> float:
        """Memory of the shared profile tables (diffraction integrals)."""
        return sum(p.nbytes for p in self._profiles.values()) / 1e6

    @property
    def memory_mb(self) -> float:
        """Total memory, counting shared optics once."""
        return self._memory_of(self._imagers.values(), self._builders.values(), self._profiles.values())

    def memory_mb_of(self, keys: list[tuple]) -> float:
        """Memory of the cached imagers with these keys (setup, specimen, focus range, stage
        position), counting shared optics once; keys not cached count nothing."""
        return self._memory_of([self._imagers[k] for k in keys if k in self._imagers], [], [])

    def memory_mb_of_builders(self, optics_keys: set[tuple]) -> float:
        """Memory of the optics being built (or kept as builders) for these keys, shared ones counted once."""
        return self._memory_of([], [self._builders[k] for k in optics_keys if k in self._builders], [])

    @staticmethod
    def light_memory_mb(imagers: list) -> float:
        """Memory of imagers kept outside the cache (e.g. the light preview engines), shared optics once."""
        return ImagerCache._memory_of(imagers, [], [])

    @staticmethod
    def _memory_of(imagers, builders, profile_builders) -> float:
        """Memory in MB, counting optics and specimen spectra that imagers share once."""
        unique_optics = {id(im.otfs): im.otfs.nbytes for im in imagers}
        unique_optics.update({id(_shared_optics(b)): _shared_optics(b).nbytes for b in builders})
        profiles = sum(b.nbytes for b in profile_builders)
        exact = [im for im in imagers if isinstance(im, WidefieldImager)]
        spectra = dict(im.spectra_memory() for im in exact)
        own = sum(im.image_memory_mb for im in exact) * 1e6 + sum(
            im.own_memory_mb * 1e6 for im in imagers if not isinstance(im, WidefieldImager))
        return (own + sum(spectra.values()) + sum(unique_optics.values()) + profiles) / 1e6

    def enforce_budget(self, keep_recent: int = 1) -> None:
        """Drop least recently used imagers until within the memory budget."""
        while len(self._imagers) > max(1, keep_recent) and self.memory_mb > self.memory_budget_mb:
            self._imagers.popitem(last=False)

    def __len__(self) -> int:
        return len(self._imagers)
