"""Run every numbered example in this directory."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    scripts = sorted(path for path in HERE.glob("[0-9]*.py"))
    for script in scripts:
        subprocess.run([sys.executable, str(script)], check=True)


if __name__ == "__main__":
    main()
