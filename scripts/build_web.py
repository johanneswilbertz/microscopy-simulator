r"""Build the browser (WebAssembly) version of the simulator into site/.

Run from the repository root:

    .venv\Scripts\python scripts\build_web.py

marimo exports the app as static HTML + WebAssembly. Our engine
(src/microscope_sim) is found through [tool.marimo.runtime] pythonpath in
pyproject.toml and bundled as a wheel into site/public/wheels/, so the
browser installs it from the site itself. A "Microscope starting up" screen
(boot_screen.html) is added to the page for the ~30 s download at startup. site/ can be served by any static
web host (e.g. GitHub Pages); students need nothing but a browser.

site/build-info.json records what runs in the browser: the marimo version
(pinned in uv.lock), the Pyodide version it loads, and the package versions
installed there (numpy, scipy and pillow come with Pyodide, so they can differ
from the versions the tests run with).

Preview locally:  .venv\Scripts\python -m http.server -d site 8000
then open http://localhost:8000
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = ROOT / "site"


def startup_tips_json() -> str:
    """didactic_help.STARTUP_TIPS as a JavaScript array literal (help text stays in one place)."""
    sys.path.insert(0, str(ROOT / "src"))
    from microscope_sim.didactic_help import STARTUP_TIPS

    return json.dumps([list(tip) for tip in STARTUP_TIPS], ensure_ascii=False).replace("</", "<\\/")


def add_boot_screen(index_html: Path) -> None:
    """Insert the 'Microscope starting up' screen (boot_screen.html), with the tips, into the page."""
    page = index_html.read_text(encoding="utf-8")
    boot = (Path(__file__).parent / "boot_screen.html").read_text(encoding="utf-8")
    if "/*STARTUP_TIPS*/[]" not in boot:
        sys.exit("boot_screen.html has no /*STARTUP_TIPS*/[] placeholder")
    boot = boot.replace("/*STARTUP_TIPS*/[]", startup_tips_json(), 1)
    if "</body>" not in page:
        sys.exit("Unexpected export: index.html has no </body>")
    index_html.write_text(page.replace("</body>", boot + "</body>", 1), encoding="utf-8")


def pyodide_versions(asset_texts: list[str]) -> list[str]:
    """Pyodide versions the exported JavaScript loads (from its CDN path, e.g. "pyodide/v0.27.7")."""
    return sorted({v for text in asset_texts for v in re.findall(r"pyodide/v([0-9][0-9A-Za-z.]*)", text)})


def browser_packages(index_html: str) -> dict[str, str]:
    """Pinned packages of the exported notebook header ("dependencies = [...]"), name -> version."""
    match = re.search(r"dependencies = \[([^\]]*)\]", index_html)
    return dict(re.findall(r"([A-Za-z0-9_.-]+)==([0-9][^\\\"',\s]*)", match.group(1))) if match else {}


def git_commit() -> str | None:
    """The commit the site was built from (None outside a git checkout)."""
    try:
        result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    except FileNotFoundError:  # git not installed
        return None
    return result.stdout.strip() or None


def write_build_info(site_dir: Path) -> dict:
    """site/build-info.json: the versions that decide how the browser version behaves."""
    import marimo

    sys.path.insert(0, str(ROOT / "src"))
    from microscope_sim import __version__

    assets = [p.read_text(encoding="utf-8", errors="ignore") for p in (site_dir / "assets").glob("*.js")]
    info = {
        "app_version": __version__,
        "git_commit": git_commit(),
        "marimo": marimo.__version__,
        "pyodide": pyodide_versions(assets),
        "browser_packages": browser_packages((site_dir / "index.html").read_text(encoding="utf-8")),
    }
    (site_dir / "build-info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main() -> None:
    if SITE_DIR.exists():
        shutil.rmtree(SITE_DIR)
    command = [sys.executable, "-m", "marimo", "export", "html-wasm", "app/microscope_app.py",
               "-o", str(SITE_DIR), "--mode", "run", "--force", "--no-sandbox"]
    print(">", " ".join(command))
    env = dict(os.environ)  # let marimo find uv next to this Python (e.g. in .venv)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    subprocess.run(command, cwd=ROOT, check=True, env=env)
    wheels = sorted(p.name for p in (SITE_DIR / "public" / "wheels").glob("*.whl"))
    if not any(name.startswith("microscope_sim") for name in wheels):
        sys.exit(f"Engine wheel missing from the export (found: {wheels})")
    add_boot_screen(SITE_DIR / "index.html")
    (SITE_DIR / ".nojekyll").touch()  # GitHub Pages: serve files exactly as they are
    info = write_build_info(SITE_DIR)
    print(f"marimo {info['marimo']}, Pyodide {', '.join(info['pyodide']) or 'unknown'}")
    print(f"Done: {SITE_DIR} (bundled wheels: {', '.join(wheels)})")


if __name__ == "__main__":
    main()
