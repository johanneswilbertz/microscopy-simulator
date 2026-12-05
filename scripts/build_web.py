"""Build the browser (WebAssembly) version of the simulator into site/.

Run from the repository root:

    .venv\Scripts\python scripts\build_web.py

marimo exports the app as static HTML + WebAssembly. Our engine
(src/microscope_sim) is found through [tool.marimo.runtime] pythonpath in
pyproject.toml and bundled as a wheel into site/public/wheels/, so the
browser installs it from the site itself. A "Microscope starting up" screen
(boot_screen.html) is added to the page for the ~30 s download at startup. site/ can be served by any static
web host (e.g. GitHub Pages); students need nothing but a browser.

Preview locally:  .venv\Scripts\python -m http.server -d site 8000
then open http://localhost:8000
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = ROOT / "site"


def add_boot_screen(index_html: Path) -> None:
    """Insert the 'Microscope starting up' screen (boot_screen.html) into the page."""
    page = index_html.read_text(encoding="utf-8")
    boot = (Path(__file__).parent / "boot_screen.html").read_text(encoding="utf-8")
    if "</body>" not in page:
        sys.exit("Unexpected export: index.html has no </body>")
    index_html.write_text(page.replace("</body>", boot + "</body>", 1), encoding="utf-8")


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
    print(f"Done: {SITE_DIR} (bundled wheels: {', '.join(wheels)})")


if __name__ == "__main__":
    main()
