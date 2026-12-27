"""Basic input and output checks applied around the agent loop."""

from __future__ import annotations

from dataclasses import dataclass, field

from agents_from_scratch.errors import GuardrailError


@dataclass
class Guardrails:
    """Reject empty or oversized text and a small list of blocked phrases.

    This is intentionally simple. Production systems usually add classifiers,
    allow-lists, and policy engines on top of checks like these.
    """

    max_input_chars: int = 8_000
    max_output_chars: int = 8_000
    blocked_phrases: list[str] = field(default_factory=list)
    require_non_empty_output: bool = True

    def check_input(self, text: str) -> str:
        cleaned = text.strip()
        if not cleaned:
            raise GuardrailError("Input is empty.")
        if len(cleaned) > self.max_input_chars:
            raise GuardrailError(
                f"Input is {len(cleaned)} characters; limit is {self.max_input_chars}."
            )
        self._check_blocked(cleaned, where="input")
        return cleaned

    def check_output(self, text: str) -> str:
        cleaned = text.strip()
        if self.require_non_empty_output and not cleaned:
            raise GuardrailError("Output is empty.")
        if len(cleaned) > self.max_output_chars:
            raise GuardrailError(
                f"Output is {len(cleaned)} characters; limit is {self.max_output_chars}."
            )
        self._check_blocked(cleaned, where="output")
        return cleaned

    def _check_blocked(self, text: str, *, where: str) -> None:
        lowered = text.lower()
        for phrase in self.blocked_phrases:
            if phrase.lower() in lowered:
                raise GuardrailError(f"Blocked phrase found in {where}: {phrase!r}")
