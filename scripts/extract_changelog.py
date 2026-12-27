"""Extract the changelog section for a given version."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

HEADING = re.compile(r"^## \[([^\]]+)\]")


def extract(changelog: str, version: str) -> str:
    lines = changelog.splitlines()
    start: int | None = None
    end = len(lines)
    for index, line in enumerate(lines):
        match = HEADING.match(line)
        if not match:
            continue
        if start is None and match.group(1) == version:
            start = index
            continue
        if start is not None:
            end = index
            break
    if start is None:
        raise SystemExit(f"CHANGELOG.md has no section for version {version}")
    body = "\n".join(lines[start:end]).strip()
    if not body:
        raise SystemExit(f"CHANGELOG.md section for {version} is empty")
    return body + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("--changelog", default="CHANGELOG.md")
    args = parser.parse_args()
    text = Path(args.changelog).read_text(encoding="utf-8")
    print(extract(text, args.version), end="")


if __name__ == "__main__":
    main()
