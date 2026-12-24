"""The spinning-disk microscope (C2a part 2): its optics per dye, light budget, field and metadata.

The PSF engine itself is tested in test_spinning_disk.py; here the microscope must hand it the right
pinhole, pitch and laser line, light the sample as the disk unit does, and say so in its readouts."""

from dataclasses import replace

import numpy as np
import pytest

from microscope_sim import presets
from microscope_sim.confocal import airy_unit_nm, pinhole_au_from_um, pinhole_radius_nm
from microscope_sim.didactic_help import DISK_GREYED_OUT_REASONS, PINHOLE_READOUT
from microscope_sim.imaging import spectra_key
from microscope_sim.microscope import AcquisitionSettings, VirtualMicroscope, disk_pinhole_au
from microscope_sim.presets import CSU_W1, SPINNING_DISK_MICROSCOPE, TEACHING_MICROSCOPE
from microscope_sim.snapshot import SnapshotContext, light_source_info, snapshot_metadata

CELLS = "Fixed cells (DAPI, EGFP, mCherry)"
BLOCK = "Thick bead block, 100 µm gel (DAPI, EGFP, mCherry)"
OIL_63X, OIL_100X, DRY_10X, WATER_40X = "63x / 1.40 Oil", "100x / 1.45 Oil", "10x / 0.30 Dry", "40x / 1.20 Water"


def _settings(objective=OIL_63X, microscope=SPINNING_DISK_MICROSCOPE, specimen=CELLS, power_mw=1.0, **changes):
    settings = AcquisitionSettings(specimen, objective, 3.0, (power_mw,), 100.0, lasers_on_nm=(488.0,),
                                   microscope_name=microscope)
    return replace(settings, **changes)


@pytest.fixture(scope="module")
def microscope():
    return VirtualMicroscope(seed=3)


def test_each_dye_gets_the_disk_pinhole_at_its_physical_size(microscope):
    """The PSF's pinhole is 50 um / M at the sample, whatever NA the lens can use in the sample (an oil lens
    in a watery specimen): pinhole_au is computed with that NA, so the radius in nm comes out right."""
    for objective in (OIL_63X, DRY_10X, WATER_40X):
        settings = _settings(objective)
        setup = microscope._imager_key(settings, "EGFP")[0]
        optics = setup.confocal
        assert optics.disk_pitch_ratio == pytest.approx(CSU_W1.disk.pitch_ratio)
        radius_nm = pinhole_radius_nm(optics.pinhole_au, setup.emission_wavelength_nm, setup.usable_numerical_aperture)
        magnification = presets.OBJECTIVES[objective].magnification
        assert radius_nm == pytest.approx(CSU_W1.disk.pinhole_um * 1000.0 / 2.0 / magnification, rel=1e-9)


def test_the_teaching_microscope_stays_widefield(microscope):
    assert microscope._imager_key(_settings(microscope=TEACHING_MICROSCOPE), "EGFP")[0].confocal is None


def test_the_pinhole_in_airy_units_follows_lambda_over_na(microscope):
    """DESIGN §3.4: the fixed 50 um pinhole is ~1.1 AU at 100x, ~1.7 at 63x, ~2.3 at 10x and 40x W (with the
    lens's own NA, as the microscope's software shows it); redder light makes it fewer AU."""
    sizes = {o: microscope.pinhole_au(_settings(o), "EGFP") for o in (OIL_100X, OIL_63X, DRY_10X, WATER_40X)}
    assert sizes[OIL_100X] == pytest.approx(1.13, abs=0.02)
    assert sizes[OIL_63X] == pytest.approx(1.73, abs=0.03)
    assert sizes[DRY_10X] == pytest.approx(2.34, abs=0.02) and sizes[WATER_40X] == pytest.approx(2.34, abs=0.02)
    red = microscope.pinhole_au(_settings(filter_cube_name="mCherry (561 / 610-60)", lasers_on_nm=(561.0,)), "mCherry")
    assert red < sizes[OIL_63X]
    objective = presets.OBJECTIVES[OIL_63X]
    readout = disk_pinhole_au(presets.MICROSCOPES[SPINNING_DISK_MICROSCOPE], OIL_63X, ["GFP (488 / 525-50)"])
    assert readout == {525.0: pytest.approx(50000.0 / 63.0 / airy_unit_nm(525.0, objective.numerical_aperture))}
    assert disk_pinhole_au(presets.MICROSCOPES[TEACHING_MICROSCOPE], OIL_63X, ["GFP (488 / 525-50)"]) == {}
    assert "1.7 AU at 525 nm" in PINHOLE_READOUT.format(pinhole_um=50, objective=OIL_63X, sizes="1.7 AU at 525 nm")


def test_the_disk_psf_uses_the_line_that_excites_the_dye_most(microscope):
    """DESIGN §3.6: with several lines on, the excitation spot is the one exciting the dye most."""
    quad = next(name for name, cube in presets.LIGHT_PATHS.items() if len(cube.excitation_bands_nm) == 4)
    settings = _settings(filter_cube_name=quad, lasers_on_nm=(488.0, 561.0), laser_power_mw=(1.0, 1.0))
    assert microscope.confocal_excitation_nm(settings, "EGFP") == 488.0
    assert microscope.confocal_excitation_nm(settings, "mCherry") == 561.0
    dark = _settings(lasers_on_nm=(), laser_power_mw=())  # nothing on: the dye's best line keeps optics defined
    assert microscope.confocal_excitation_nm(dark, "EGFP") == 488.0


def test_the_disk_unit_spreads_the_laser_over_its_lit_field(microscope):
    """Mean irradiance on the camera field: P x throughput / A_lit, i.e. the widefield value x throughput x
    A_camera / A_lit; the default power gives about the widefield default's irradiance (the same dose)."""
    disk = microscope.irradiance_w_per_cm2(_settings(power_mw=1.0))[488.0]
    widefield = microscope.irradiance_w_per_cm2(_settings(microscope=TEACHING_MICROSCOPE, power_mw=1.0))[488.0]
    camera_mm2 = (presets.IMAGE_SIZE_PX * presets.CAMERA_PIXEL_SIZE_UM / 1000.0) ** 2
    assert disk / widefield == pytest.approx(CSU_W1.excitation_throughput * camera_mm2 / CSU_W1.lit_area_mm2)
    model = presets.MICROSCOPES[SPINNING_DISK_MICROSCOPE]
    start = microscope.irradiance_w_per_cm2(_settings(power_mw=model.default_laser_power_mw))[488.0]
    widefield_start = microscope.irradiance_w_per_cm2(
        _settings(microscope=TEACHING_MICROSCOPE, power_mw=presets.DEFAULT_LASER_POWER_MW))[488.0]
    assert start == pytest.approx(widefield_start, rel=0.05)


def test_photons_lose_the_units_emission_transmission(microscope):
    """Same irradiance (powers in the ratio of the lit areas): the disk's photons per molecule are the
    widefield's x the unit's emission transmission (the pinholes' loss is in the PSF, not here)."""
    share = microscope._laser_powers_mw(_settings(power_mw=1.0))[0]
    disk = microscope.dye_photons(_settings(power_mw=1.0))["EGFP"]
    widefield = microscope.dye_photons(_settings(microscope=TEACHING_MICROSCOPE, power_mw=share))["EGFP"]
    assert disk == pytest.approx(widefield * CSU_W1.emission_transmission, rel=1e-9)


def test_the_disk_lights_the_camera_field_evenly(microscope):
    """Its lit field (17 x 16 mm on the disk) is far wider than the camera's: even, unlike the laser beam."""
    disk = microscope.illumination(_settings())
    beam = microscope.illumination(_settings(microscope=TEACHING_MICROSCOPE))
    np.testing.assert_allclose(disk, 1.0, rtol=1e-6)
    assert beam.max() / beam.min() > 1.5


def test_the_disk_keeps_its_optics_in_the_spectra_key(microscope):
    """Regression: dropping the pinhole of a disk's ConfocalOptics raised (a disk always has pinholes). A
    scattering specimen keeps the disk (its glow weight is the fill factor); a clear one shares widefield's."""
    settings = _settings(specimen=BLOCK)
    setup = microscope._imager_key(settings, "EGFP")[0]
    specimen = microscope.dye_specimen(BLOCK, "EGFP")
    assert spectra_key(setup, specimen, (0.0, 1.0), (0.0, 0.0))[0] == setup
    clear = replace(specimen, scattering_length_um=None)
    assert spectra_key(setup, clear, (0.0, 1.0), (0.0, 0.0))[0].confocal is None


def test_the_disk_removes_the_haze_of_a_thick_block(microscope):
    """Integration: the 100 um bead block at 10x, focused inside it. Widefield, out-of-focus beads make a
    bright background; the disk passes ~its fill factor of it, so beads stand out far more."""
    def background_per_peak(name, power_mw):
        settings = _settings(DRY_10X, microscope=name, specimen=BLOCK, power_mw=power_mw, focus_um=50.0)
        image = microscope.mean_photon_image(settings)
        return np.median(image) / np.percentile(image, 99.9)
    widefield = background_per_peak(TEACHING_MICROSCOPE, 0.02)
    disk = background_per_peak(SPINNING_DISK_MICROSCOPE, 1.0)
    assert disk < 0.3 * widefield


def test_the_metadata_say_how_the_images_were_formed(microscope):
    settings = _settings()
    frame = np.zeros((8, 8), dtype=np.uint16)
    context = SnapshotContext("2026-12-18T00:00:00", False, "Sequential", 0.1, True, False)
    metadata = snapshot_metadata(microscope, {"Camera": settings}, {"Camera": frame}, {"Camera": (0.0, 1.0)}, context)
    modality = metadata["modality"]
    assert modality["type"] == "spinning disk" and modality["pinhole_um"] == 50.0
    assert modality["pinhole_pitch_um"] == 500.0 and "pinhole_pitch_um" in modality["typical_values"]
    assert modality["fill_factor"] == pytest.approx(CSU_W1.disk.fill_factor, abs=1e-5)
    assert {"excitation_throughput", "emission_transmission"} <= set(modality["typical_values"])
    info = light_source_info(microscope, settings)
    assert info["pinhole_au"]["EGFP"] == pytest.approx(microscope.pinhole_au(settings, "EGFP"), abs=1e-3)
    teaching = snapshot_metadata(microscope, {"Camera": _settings(microscope=TEACHING_MICROSCOPE)},
                                 {"Camera": frame}, {"Camera": (0.0, 1.0)}, context)
    assert teaching["modality"] == {"type": "widefield"}


def test_the_disk_reason_for_no_transmitted_light_names_the_stand():
    reason = DISK_GREYED_OUT_REASONS["illumination"]
    assert "spinning disk" in reason and "widefield" in reason
    assert not presets.MICROSCOPES[SPINNING_DISK_MICROSCOPE].has_transmitted_light


def test_the_placeholders_stay_marked():
    """C2a (PROJECT.md §5): the CSU-W1 pitch and the unit's throughputs are not datasheet values."""
    assert not CSU_W1.disk.pitch_verified and not CSU_W1.losses_verified
    assert CSU_W1.field_mm == (17.0, 16.0)  # Yokogawa brochure
    assert pinhole_au_from_um(50.0, 63.0, 525.0, 1.40) == pytest.approx(1.73, abs=0.01)
