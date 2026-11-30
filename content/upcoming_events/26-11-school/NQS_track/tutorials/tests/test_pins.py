"""All dependencies are pinned exactly, and requirements.txt mirrors pyproject.toml."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _pins(lines):
    return {l.split("==")[0].strip().lower(): l.split("==")[1].strip() for l in lines}


def test_all_pins_exact_and_consistent():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    extras = project["optional-dependencies"]
    deps = project["dependencies"] + [d for group in extras.values() for d in group
                                      if not d.startswith("nqs_tutorial")]
    for d in deps:
        assert "==" in d and not any(c in d for c in "<>~!,"), f"not an exact pin: {d}"

    req = [l for l in (ROOT / "requirements.txt").read_text().splitlines()
           if l.strip() and not l.lstrip().startswith("#")]
    expected = _pins(project["dependencies"] + extras["notebook"])
    assert _pins(req) == expected
