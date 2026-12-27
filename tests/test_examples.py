from __future__ import annotations

import runpy
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_offline_examples_run() -> None:
    scripts = sorted(EXAMPLES.glob("[0-9]*.py"))
    assert scripts, "expected example scripts"
    for script in scripts:
        runpy.run_path(str(script), run_name="__main__")
