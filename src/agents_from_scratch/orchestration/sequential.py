"""Run agents or callables one after another, feeding each output forward."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from agents_from_scratch.agent.core import Agent

Step = Agent | Callable[[str], str]


class SequentialPipeline:
    """A linear chain: the output of step *n* becomes the input of step *n+1*."""

    def __init__(self, steps: Sequence[Step]) -> None:
        if not steps:
            raise ValueError("SequentialPipeline needs at least one step.")
        self.steps = list(steps)

    def run(self, initial: str) -> str:
        current = initial
        for step in self.steps:
            current = _run_step(step, current)
        return current

    def run_with_history(self, initial: str) -> list[str]:
        history = [initial]
        current = initial
        for step in self.steps:
            current = _run_step(step, current)
            history.append(current)
        return history


def _run_step(step: Step, value: str) -> str:
    if isinstance(step, Agent):
        return step.run(value).output
    return step(value)
