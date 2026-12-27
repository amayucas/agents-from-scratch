"""Lightweight tracing for agent runs."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Span:
    """One timed unit of work, such as an LLM call or a tool execution."""

    name: str
    attributes: dict[str, Any] = field(default_factory=dict)
    start_ms: float = 0.0
    end_ms: float | None = None
    error: str | None = None

    @property
    def duration_ms(self) -> float | None:
        if self.end_ms is None:
            return None
        return self.end_ms - self.start_ms


class Tracer:
    """Collect spans in memory and render a compact text report."""

    def __init__(self) -> None:
        self.spans: list[Span] = []

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]:
        current = Span(name=name, attributes=dict(attributes), start_ms=_now_ms())
        self.spans.append(current)
        try:
            yield current
        except Exception as exc:
            current.error = str(exc)
            raise
        finally:
            current.end_ms = _now_ms()

    def event(self, name: str, **attributes: Any) -> Span:
        """Record a zero-duration marker."""
        now = _now_ms()
        current = Span(name=name, attributes=dict(attributes), start_ms=now, end_ms=now)
        self.spans.append(current)
        return current

    def report(self) -> str:
        lines = ["Trace:"]
        for item in self.spans:
            duration = item.duration_ms
            timing = f"{duration:.1f}ms" if duration is not None else "open"
            extra = ""
            if item.attributes:
                rendered = ", ".join(f"{key}={value!r}" for key, value in item.attributes.items())
                extra = f" ({rendered})"
            error = f" error={item.error}" if item.error else ""
            lines.append(f"- {item.name} [{timing}]{extra}{error}")
        return "\n".join(lines)


def _now_ms() -> float:
    return time.perf_counter() * 1000
