"""C0c: the point-scan confocal in the thick-specimen engine (near slab + far haze with its light g(dz)).

CONFOCAL_PLAN technical check 2: g <= 1, the exact and haze plane light agree across the hand-over,
and a uniform thick slab's brightness changes smoothly with focus.
"""

from dataclasses import replace

import numpy as np
import pytest

from microscope_sim.confocal import (
    ConfocalOptics, diffraction_confocal_transfer, diffraction_confocal_transfers, far_confocal_transfer,
    pinhole_radius_nm,
)
from microscope_sim.imaging import ImagingSetup, WidefieldImager
from microscope_sim.presets import OBJECTIVES, WATER
from microscope_sim.slab_imaging import (
    GEOMETRIC_WAVES, SlabImager, SlabOptics, _memory_mb, defocus_waves, near_weight, plan_slab,
)
from microscope_sim.specimens import Bead, Specimen
from test_slab_imaging import _phantom

EXC_NM, DET_NM = 488.0, 520.0
N_WATER = WATER.refractive_index


DISK = 10.0  # spinning disk (C2a): pitch in pinhole diameters, CSU-W1 type


def _setup(lens, pinhole_au=1.0, disk_pitch_ratio=None, **kwargs):
    return ImagingSetup(OBJECTIVES[lens], DET_NM, sample_index=N_WATER,
                        confocal=ConfocalOptics(EXC_NM, pinhole_au, disk_pitch_ratio), **kwargs)


# --- The far haze of a confocal ----------------------------------------------------------------------

@pytest.mark.parametrize("lens,pinhole_au", [("63x / 1.40 Oil", 1.0), ("63x / 1.40 Oil", 5.0),
                                             ("40x / 0.75 Dry", 1.0), ("10x / 0.30 Dry", 2.0)])
def test_geometric_confocal_haze_agrees_with_diffraction_where_it_takes_over(lens, pinhole_au):
    """From GEOMETRIC_WAVES on, pi a^2 I^2 (the pinhole passing pi a^2 of the emission spot) gives the
    light g and the transfer shape of the exact confocal PSF within 2 % of g."""
    setup = _setup(lens, pinhole_au)
    na, n = setup.usable_numerical_aperture, setup.sample_refractive_index
    radius_um = pinhole_radius_nm(pinhole_au, DET_NM, na) / 1000.0
    f_per_um = np.linspace(0.0, 1.0, 100)
    for defocus_um in np.array([1.0, 2.0]) * GEOMETRIC_WAVES / defocus_waves(setup, 1.0):
        exact = diffraction_confocal_transfer(f_per_um, defocus_um, EXC_NM, DET_NM, na, n, pinhole_au)
        far = far_confocal_transfer(f_per_um, defocus_um, na, n, radius_um)
        assert far[0] == pytest.approx(exact[0], rel=0.02)
        assert np.abs(far - exact).max() < 0.02 * exact[0]


def test_the_far_light_falls_as_one_over_z_squared_and_never_exceeds_one():
    na, n = 1.4, 1.518
    radius_um = pinhole_radius_nm(1.0, DET_NM, na) / 1000.0
    g = np.array([far_confocal_transfer(np.zeros(1), d, na, n, radius_um)[0] for d in (10.0, 20.0, 40.0)])
    assert g[0] / g[1] == pytest.approx(4.0, rel=1e-6) and g[1] / g[2] == pytest.approx(4.0, rel=1e-6)
    near = diffraction_confocal_transfers(np.zeros(1), np.array([0.0, 0.3, 1.0]), EXC_NM, DET_NM, na, n, None)
    assert np.all(near[:, 0] <= 1.0)  # an open pinhole: all light, never more


# --- Plan and hand-over (technical check 2) ----------------------------------------------------------------

@pytest.mark.parametrize("lens", ["10x / 0.30 Dry", "40x / 1.20 Water", "63x / 1.40 Oil"])
def test_a_confocal_slab_needs_no_more_memory_than_widefield(lens):
    """The confocal OTF falls faster away from focus (g < 1), so the near slab is never wider."""
    confocal = _setup(lens)
    widefield = replace(confocal, confocal=None)
    n_planes = int(100.0 / confocal.z_step_um) + 5
    plans = [plan_slab(s, 100.0) for s in (widefield, confocal)]
    assert plans[1].half_width_um <= plans[0].half_width_um
    assert _memory_mb(confocal, n_planes, plans[1]) <= _memory_mb(widefield, n_planes, plans[0])


@pytest.fixture(scope="module", params=[("63x / 1.40 Oil", 1.0, None), ("10x / 0.30 Dry", 1.0, None),
                                        ("63x / 1.40 Oil", None, None), ("63x / 1.40 Oil", 1.6, DISK),
                                        ("10x / 0.30 Dry", 2.4, DISK)],
                ids=["63x-1AU", "10x-1AU", "63x-open", "63x-disk", "10x-disk"])
def plane_light(request):
    """(setup, plan, offsets, light per plane offset as the slab engine counts it, exact light) on an app grid."""
    lens, pinhole_au, disk = request.param
    setup = _setup(lens, pinhole_au, disk)
    plan = plan_slab(setup, 100.0)
    dz_um = setup.z_step_um
    reach = int(np.ceil(plan.reach_um / dz_um))
    max_offset = max(3 * reach, int(20.0 / dz_um))
    optics = SlabOptics(setup, plan, max_offset)
    optics.advance()
    offsets = np.arange(max_offset + 1)
    near = optics.near_otfs[:, 0, 0]  # offsets 0..reach (no aberration: stored once for +-dz)
    haze = np.full(offsets.size, np.nan)
    haze[optics.haze_first:] = optics.haze_otfs[:, 0, 0]
    w = near_weight(offsets * dz_um, plan)
    counted = w * np.pad(near, (0, offsets.size - near.size)) + (1 - w) * np.nan_to_num(haze)
    exact = diffraction_confocal_transfers(np.zeros(1), offsets * dz_um, EXC_NM, DET_NM, setup.usable_numerical_aperture,
                                           setup.sample_refractive_index, pinhole_au, disk)[:, 0]
    return setup, plan, offsets, w, near, haze, counted, exact


def test_exact_and_haze_light_agree_across_the_hand_over(plane_light):
    """Technical check 2: within 2 % (measured: <= 0.1 %) wherever both are blended, and g <= 1."""
    *_, w, near, haze, _, _ = plane_light
    ramp = np.flatnonzero((w > 0) & (w < 1) & ~np.isnan(haze[:w.size]))
    assert ramp.size
    np.testing.assert_allclose(haze[ramp], near[ramp], rtol=0.02)
    assert np.nanmax(haze) <= 1.0 + 1e-6


def test_a_uniform_slab_brightens_smoothly_as_the_focus_enters_it(plane_light):
    """Technical check 2: a uniform slab (only its zero frequency: the image is the sum of the planes'
    light) is as bright, at every focus, as with the exact light of every plane, within 0.5 %, and its
    brightness never drops by more than 0.05 % as the focus moves in from outside (the plan allows 0.5 %)."""
    _, _, offsets, _, _, _, counted, exact = plane_light
    thickness = offsets.size // 2  # planes 0 .. thickness - 1; focus from far outside to the middle
    planes = np.arange(thickness)

    def slab_brightness(light):
        # focus k from thickness - size (the farthest plane still covered) to the middle
        return np.array([light[np.abs(planes - k)].sum() for k in range(thickness - offsets.size, thickness // 2 + 1)])

    counted_b, exact_b = slab_brightness(counted), slab_brightness(exact)
    np.testing.assert_allclose(counted_b, exact_b, rtol=0.005)
    assert np.all(np.diff(counted_b) >= -5e-4 * counted_b.max())  # an open pinhole is flat: wiggles < 0.05 %


# --- Images: the slab engine against the exact imager -----------------------------------------------

@pytest.fixture(scope="module", params=[("63x / 1.40 Oil", 512, 12.0, None), ("10x / 0.30 Dry", 256, 150.0, None),
                                        ("63x / 1.40 Oil", 512, 12.0, DISK)],
                ids=["63x", "10x", "63x-disk"])
def confocal_pair(request):
    """(setup, exact images, slab images) through a tissue-like block, confocal at 1 AU (the disk at 1.6 AU)."""
    lens, size_px, thickness_um, disk = request.param
    setup = ImagingSetup(OBJECTIVES[lens], DET_NM, image_size_px=size_px,
                         confocal=ConfocalOptics(EXC_NM, 1.6 if disk else 1.0, disk))
    specimen = _phantom(setup, thickness_um, n_beads=40 if lens.startswith("63x") else 0)
    focus = (0.0, thickness_um)
    exact = WidefieldImager(setup, specimen, focus_range_um=focus)
    slab = SlabImager(setup, specimen, plan_slab(setup, thickness_um, exact_limit_mb=0.0), focus_range_um=focus)
    lattice = np.arange(0, int(thickness_um / setup.z_step_um) + 1, 3)
    return (setup, np.array([exact.image_at(k * setup.z_step_um) for k in lattice]),
            np.array([slab.image_at(k * setup.z_step_um) for k in lattice]))


def test_confocal_slab_images_match_the_exact_engine(confocal_pair):
    """Same bounds as the widefield slab engine (test_slab_imaging): <= 2 % of the peak anywhere."""
    _, exact, slab = confocal_pair
    peak = exact.max(axis=(1, 2))
    assert np.max(np.abs(slab - exact).max(axis=(1, 2)) / peak) < 0.02


def test_a_deep_bead_in_scattering_tissue_keeps_only_its_ballistic_confocal_light():
    """A5 in the slab engine: exp(-z/l_exc - z/l_em) and no glow."""
    setup = ImagingSetup(OBJECTIVES["40x / 1.20 Water"], DET_NM, image_size_px=128, padding_px=32,
                         lens_medium=WATER, sample_index=N_WATER, confocal=ConfocalOptics(EXC_NM, 1.0))
    images = []
    for length_um in (None, 30.0):
        specimen = Specimen("bead", beads=(Bead((0.0, 0.0, 40.0), 2000.0),), medium=WATER,
                            scattering_length_um=length_um)
        plan = plan_slab(setup, 80.0, exact_limit_mb=0.0)
        imager = SlabImager(setup, specimen, plan, focus_range_um=(30.0, 50.0))
        assert imager._glow is None
        images.append(imager.image_at(40.0))
    from microscope_sim.depth import detected_ballistic_fraction
    expected = detected_ballistic_fraction(np.array([40.0]), 30.0, DET_NM, EXC_NM)[0]
    assert images[1].max() / images[0].max() == pytest.approx(expected, rel=0.02)


# --- Depth steps (AUDIT B22d): aberrated planes left to the haze ---------------------------------------

@pytest.mark.parametrize("pinhole", [False, True], ids=["widefield", "confocal"])
def test_deep_aberrated_planes_beyond_the_near_slab_have_no_fine_detail(pinhole):
    """The slab engine's premise (OUT_OF_BAND_CONTRAST): planes handed to the coarse haze keep < 0.005
    contrast beyond the coarse grid's Nyquist frequency. After 60 um of 63x oil into water the symmetric
    slab broke it (~0.18 widefield, ~0.03 confocal); the depth step's own window (B22d) holds the
    aberrated focus and caustic, so every plane beyond it (checked here with an independent exact PSF)
    has none left."""
    from scipy.special import j0
    from microscope_sim.aberrations import depth_pupil_phase
    from microscope_sim.confocal import confocal_rows
    from microscope_sim.depth_slab import SlabStepOptics
    from microscope_sim.presets import OIL
    from microscope_sim.psf import psf_plane_energy_nm2, radial_psf
    from microscope_sim.slab_imaging import OUT_OF_BAND_CONTRAST
    setup = _setup("63x / 1.40 Oil", 1.0 if pinhole else None)
    setup = setup if pinhole else replace(setup, confocal=None)
    plan = plan_slab(setup, 100.0)
    step = SlabStepOptics(replace(setup, depth_travel_waves=60.0 / (DET_NM / 1000.0)), plan, 400)
    step.advance()
    assert step.lo_um < -plan.reach_um or step.hi_um > plan.reach_um  # the window follows the shifted focus
    na, n = setup.usable_numerical_aperture, setup.sample_refractive_index
    step_nm = DET_NM / (8 * na)
    r_nm = np.arange(0.0, 60000.0, step_nm)
    d_um = np.concatenate([step.lo_um - np.linspace(0.0, 4 * plan.reach_um, 6),
                           step.hi_um + np.linspace(0.0, 4 * plan.reach_um, 6)])
    spots = {}
    for lam in (EXC_NM, DET_NM):
        phase, cycles = depth_pupil_phase(setup.objective, OIL, n, 60.0, lam)
        spots[lam] = radial_psf(r_nm, d_um, lam, na, n, 8, phase, cycles)
    h = (confocal_rows(spots[EXC_NM], spots[DET_NM], step_nm, EXC_NM, DET_NM, na, 1.0) if pinhole
         else spots[DET_NM] / psf_plane_energy_nm2(DET_NM, na)) * 1e6
    r_um = r_nm / 1000.0
    f = np.linspace(0.5 / (plan.coarse_factor * setup.internal_pixel_size_nm / 1000.0), 2 * na / (DET_NM / 1000.0), 50)
    contrast = np.abs(j0(2 * np.pi * np.outer(f, r_um)) @ (h * 2 * np.pi * r_um * step_nm / 1000.0).T)
    assert contrast.max() < OUT_OF_BAND_CONTRAST


def test_the_disk_keeps_its_fill_factor_of_the_glow():
    """C2a (user decision): the spinning disk's pinholes pass F of the diffuse light, F (1 - b_exc b_em) per
    plane where widefield keeps (1 - b_em) of it (depth.py): the glow scales by exactly that."""
    from microscope_sim.depth import detected_ballistic_fraction
    from microscope_sim.spinning_disk import fill_factor
    kwargs = dict(image_size_px=128, padding_px=32, lens_medium=WATER, sample_index=N_WATER)
    widefield = ImagingSetup(OBJECTIVES["40x / 1.20 Water"], DET_NM, **kwargs)
    disk = replace(widefield, confocal=ConfocalOptics(EXC_NM, 1.6, DISK))
    specimen = Specimen("bead", beads=(Bead((0.0, 0.0, 40.0), 2000.0),), medium=WATER, scattering_length_um=30.0)
    glows = []
    for setup in (widefield, disk):
        imager = SlabImager(setup, specimen, plan_slab(setup, 80.0, exact_limit_mb=0.0), focus_range_um=(30.0, 50.0))
        glows.append(np.abs(imager._glow).sum())
    z = np.array([40.0])
    lost_wf = 1 - detected_ballistic_fraction(z, 30.0, DET_NM)[0]
    lost_disk = 1 - detected_ballistic_fraction(z, 30.0, DET_NM, EXC_NM)[0]
    assert glows[1] / glows[0] == pytest.approx(fill_factor(DISK) * lost_disk / lost_wf, rel=0.01)
