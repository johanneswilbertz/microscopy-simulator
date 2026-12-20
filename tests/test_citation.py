"""CITATION.cff (PROJECT.md R2): GitHub's "Cite this repository" must cite the current version."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _field(text: str, key: str) -> str:
    match = re.search(rf"^{key}\s*[:=]\s*\"?([^\"\n]+)\"?\s*$", text, flags=re.MULTILINE)
    assert match, f"no '{key}' field"
    return match.group(1).strip()


def test_citation_matches_the_package():
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert _field(citation, "cff-version") == "1.2.0"
    assert _field(citation, "version") == _field(project, "version")
    assert _field(citation, "license") == _field(project, "license")
    assert "family-names: Wilbertz" in citation
    for key in ("title", "message", "repository-code", "url"):
        assert _field(citation, key)
