"""Runs the physics checks (checks.py) and draws the paper's validation figures.

Run from the repository root, optionally with an output folder for the figures:
    .venv\\Scripts\\python validation\\make_figures.py [figure folder]

Writes validation/results.json (all numbers, with the engine commit they came from)
and Fig. 2a, 2b, 2d and the supplement photon transfer curve to the figure folder
(default validation/figures/, not tracked by git).
Needs matplotlib (development only: pip install -e ".[validation]").
"""

import json
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checks  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DEFAULT_FIGURES = REPO / "validation" / "figures"


def _short(name: str) -> str:
    """'63x / 1.40 Oil' -> '63x/1.40'."""
    return name.split(" ")[0] + "/" + name.split("/ ")[1].split(" ")[0]


def psf_sections_figure(path: Path) -> None:
    """Fig. 2a: XZ sections of the simulated PSF for each objective (square-root display)."""
    fig, axes = plt.subplots(1, len(checks.PSF_OBJECTIVES), figsize=(12, 3.4))
    for ax, name in zip(axes, checks.PSF_OBJECTIVES):
        x_nm, z_nm, psf = checks.psf_xz_section(name)
        ax.imshow(psf**0.5, extent=[x_nm[0] / 1000, x_nm[-1] / 1000, z_nm[0] / 1000, z_nm[-1] / 1000],
                  aspect="auto", cmap="magma", origin="lower")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("x (µm)")
    axes[0].set_ylabel("z (µm)")
    fig.suptitle(f"Simulated widefield PSF, XZ section (EGFP, {checks.WAVELENGTH_NM:.0f} nm; sqrt display)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def psf_widths_figure(rows: list, path: Path) -> None:
    """Fig. 2b: lateral and axial FWHM, simulator vs theory."""
    fig, (lateral, axial) = plt.subplots(1, 2, figsize=(9, 3.4))
    x = np.arange(len(rows))
    labels = [_short(row["objective"]) for row in rows]
    lateral.plot(x, [row["lat_fwhm_airy_nm"] for row in rows], "k-", label="Theory (Airy, 0.51 λ/NA)")
    lateral.plot(x, [row["lat_fwhm_sim_nm"] for row in rows], "o", color="C1", label="Simulator")
    axial.plot(x, [row["ax_fwhm_exact_nm"] for row in rows], "k-", label="Theory (exact scalar Debye)")
    axial.plot(x, [row["ax_fwhm_paraxial_nm"] for row in rows], "k--", label="Paraxial formula")
    axial.plot(x, [row["ax_fwhm_sim_nm"] for row in rows], "o", color="C1", label="Simulator")
    axial.set_yscale("log")
    for ax, title in ((lateral, "Lateral"), (axial, "Axial")):
        ax.set_xticks(x, labels)
        ax.set_ylabel(f"{title} FWHM (nm)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def immersion_figure(rows: list, path: Path) -> None:
    """Fig. 2d (simulated part): 63x oil lens with oil, water or air, XZ sections."""
    fig, axes = plt.subplots(1, len(checks.IMMERSION_MEDIA), figsize=(10, 3.3))
    for ax, medium, row in zip(axes, checks.IMMERSION_MEDIA, rows):
        x_nm, z_um, psf = checks.immersion_xz_section(medium)
        ax.imshow((psf / psf.max()) ** 0.5, extent=[x_nm[0] / 1000, x_nm[-1] / 1000, z_um[0], z_um[-1]],
                  origin="lower", aspect="auto", cmap="magma")
        ax.set_title(f"{medium.name}: peak = {row['peak_rel_oil']:.3f} x oil (own scale)", fontsize=9)
        ax.set_xlabel("x (µm)")
    axes[0].set_ylabel("z (µm)")
    fig.suptitle("63x/1.40 oil objective with oil, water or nothing "
                 "(each panel scaled to its own peak, sqrt display)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def photon_transfer_figure(result: dict, path: Path) -> None:
    """Supplement: photon transfer curve of the simulated camera with the model line."""
    camera = checks.SCMOS_CAMERA
    mean_adu, variance_adu2 = np.array(result["mean_adu"]), np.array(result["variance_adu2"])
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    ax.loglog(mean_adu, variance_adu2, "o", ms=3, color="C1", label="Simulated flat fields")
    model_adu = np.geomspace(0.1, mean_adu.max(), 100)
    ax.loglog(model_adu, model_adu / camera.gain_e_per_adu + (camera.read_noise_e / camera.gain_e_per_adu) ** 2,
              "k-", label=f"Model: gain {camera.gain_e_per_adu} e⁻/ADU, read {camera.read_noise_e} e⁻")
    ax.set_xlabel("Mean signal (ADU above offset)")
    ax.set_ylabel("Variance (ADU²)")
    ax.set_title("Photon transfer curve", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def _engine_commit() -> str:
    """Short hash of the last commit that changed the engine (src/), marked '+changes' if
    src/ has uncommitted changes: the code version these numbers belong to."""
    run = lambda *args: subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()  # noqa: E731
    return run("log", "-1", "--format=%h", "--", "src") + ("+changes" if run("status", "--porcelain", "--", "src") else "")


def main() -> None:
    figures = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_FIGURES
    results = checks.run_all()
    figures.mkdir(parents=True, exist_ok=True)
    psf_sections_figure(figures / "fig2a_psf_xz.png")
    psf_widths_figure(results["V1"], figures / "fig2b_fwhm.png")
    immersion_figure(results["V3"], figures / "fig2d_immersion_sim.png")
    photon_transfer_figure(results["V4"], figures / "figS_ptc.png")
    summary = {"engine_commit": _engine_commit(), **results}
    summary["V4"] = {k: v for k, v in results["V4"].items() if k not in ("mean_adu", "variance_adu2")}
    (REPO / "validation" / "results.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
