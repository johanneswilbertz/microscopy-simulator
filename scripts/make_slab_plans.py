r"""Precompute the thick-specimen plans (slab_imaging.plan_slab) the app asks for at its default settings.

A plan's search is not sliced and takes 0.5-3.6 s per lens and dye (the spinning disk ~5 s per dye in the
browser), so a lens change at a thick specimen froze the app (PROJECT.md U11). The plans depend only on the
optics, so they are computed here once and shipped in src/microscope_sim/slab_plans.py; any setup not in
the table (point-scan zoom or pinhole, laser powers that saturate) is still searched live.

Covered: every microscope x objective x immersion medium x specimen, each channel as the app sets it up
(in each of the microscope's channel modes). Run again after changing the optics, PSF or plan code (the test
tests/test_slab_plans.py recomputes a sample and fails on a stale table). From the repository root:

    .venv\Scripts\python scripts\make_slab_plans.py

Takes ~10-20 min on 8 cores.
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microscope_sim.channels import (  # noqa: E402
    EXCITATION_MODES, LED_SEQUENTIAL, SCAN_MODES, ChannelSetting, channel_acquisitions,
)
from microscope_sim.imager_cache import engine_depth_um  # noqa: E402
from microscope_sim.microscope import (  # noqa: E402
    SPECIMEN_FACTORIES, AcquisitionSettings, VirtualMicroscope, default_light,
)
from microscope_sim.presets import (  # noqa: E402
    CHANNELS, IMMERSION_MEDIA, MICROSCOPES, OBJECTIVES, TRANSMITTED_CHANNEL,
)
from microscope_sim.slab_imaging import exact_fits, plan_key, plan_slab  # noqa: E402

TABLE_PATH = Path(__file__).resolve().parents[1] / "src" / "microscope_sim" / "slab_plans.py"


def default_settings():
    """Every channel's settings at the app's defaults (each specimen's start light, P10), per microscope,
    objective, medium and specimen."""
    for model in MICROSCOPES.values():
        modes = SCAN_MODES if model.scan_head else (LED_SEQUENTIAL,) if model.led_source else EXCITATION_MODES
        for specimen in SPECIMEN_FACTORIES:
            power_mw, led_percent = default_light(specimen, model)
            channels = [ChannelSetting(name, power_mw, 100.0, led_percent)
                        for name in CHANNELS if name != TRANSMITTED_CHANNEL]
            for objective in OBJECTIVES:
                for immersion in [None, *IMMERSION_MEDIA]:
                    base = AcquisitionSettings(specimen, objective, 5.0, power_mw, 100.0, immersion_name=immersion,
                                               microscope_name=model.name, led_intensity_percent=led_percent)
                    for mode in modes:
                        yield from channel_acquisitions(base, channels, mode).values()


def table_setups(microscope: VirtualMicroscope) -> dict[str, tuple]:
    """key -> (setup, specimen depth) of every plan the default settings ask for that needs a search."""
    setups = {}
    for settings in default_settings():
        for label in microscope.exact_dyes(settings):
            setup, specimen, focus_range_um = microscope._optics_key(settings, label)
            depth_um = engine_depth_um(specimen, focus_range_um)
            if not exact_fits(setup, depth_um):
                setups[plan_key(setup, depth_um)] = (setup, depth_um)
    return setups


def _plan(job):
    plan = plan_slab(*job)
    return None if plan is None else [plan.coarse_factor, plan.half_width_um, plan.ramp_um]


def main() -> None:
    started_s = time.perf_counter()
    setups = table_setups(VirtualMicroscope(seed=0))
    print(f"{len(setups)} plans to compute", flush=True)
    keys = sorted(setups)
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as pool:
        plans = dict(zip(keys, pool.map(_plan, [setups[k] for k in keys], chunksize=4)))
    write_table(plans)
    print(f"wrote {TABLE_PATH.name}: {len(plans)} plans in {time.perf_counter() - started_s:.0f} s")


def write_table(plans: dict) -> None:
    """slab_plans.py: one dictionary, key -> [coarse factor, W um, ramp um] or None (a Python module, so it
    is always part of the browser's engine wheel)."""
    lines = ['"""Thick-specimen plans (slab_imaging.plan_slab) at the app\'s default settings, keyed by',
             'slab_imaging.plan_key. Written by scripts/make_slab_plans.py: do not edit."""', "", "PLANS = {"]
    lines += [f"    {key!r}: {plans[key]!r}," for key in sorted(plans)]
    TABLE_PATH.write_text("\n".join(lines + ["}", ""]), encoding="utf-8")


if __name__ == "__main__":
    main()
