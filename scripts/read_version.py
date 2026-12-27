"""Print the project version from pyproject.toml."""

from __future__ import annotations

import tomllib
from pathlib import Path


def main() -> None:
    data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    print(data["project"]["version"])


if __name__ == "__main__":
    main()
