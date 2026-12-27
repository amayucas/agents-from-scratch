"""Transfer control between agents with an explicit handoff tool."""

from __future__ import annotations

from collections.abc import Mapping

from agents_from_scratch.agent.core import Agent
from agents_from_scratch.errors import OrchestrationError
from agents_from_scratch.tools.registry import Tool

HANDOFF_MARK = "HANDOFF"


class HandoffNetwork:
    """A set of agents that can pass the conversation to a peer.

    Each agent receives a ``handoff`` tool. When a run finishes with a handoff
    marker, the named peer continues from the transferred task. ``max_handoffs``
    stops cycles.
    """

    def __init__(
        self,
        agents: Mapping[str, Agent],
        *,
        start: str,
        max_handoffs: int = 6,
    ) -> None:
        if start not in agents:
            raise ValueError(f"Unknown start agent: {start}")
        if max_handoffs < 1:
            raise ValueError("max_handoffs must be at least 1.")
        self.agents = dict(agents)
        self.start = start
        self.max_handoffs = max_handoffs
        self._pending: dict[str, str] = {}
        for name, agent in self.agents.items():
            agent.add_tool(self._handoff_tool(name))

    def run(self, task: str) -> str:
        current = self.start
        payload = task
        seen = 0
        while True:
            self._pending.pop(current, None)
            result = self.agents[current].run(payload)
            target = self._pending.pop(current, None)
            if target is None:
                return result.output
            seen += 1
            if seen > self.max_handoffs:
                raise OrchestrationError(
                    f"Exceeded max_handoffs={self.max_handoffs} while routing {task!r}."
                )
            if target not in self.agents:
                raise OrchestrationError(f"Unknown handoff target: {target}")
            payload = (
                f"You received a handoff from {current}.\n"
                f"Original task: {task}\n"
                f"Handoff note: {result.output}\n"
                "Continue and produce the final answer unless you must hand off again."
            )
            current = target

    def _handoff_tool(self, owner: str) -> Tool:
        pending = self._pending
        known = list(self.agents)

        def handoff(target: str, reason: str) -> str:
            """Transfer the current task to another agent in the network."""
            if target not in known:
                raise OrchestrationError(
                    f"Unknown handoff target {target!r}. Known agents: {', '.join(known)}"
                )
            if target == owner:
                raise OrchestrationError("An agent cannot hand off to itself.")
            pending[owner] = target
            return f"{HANDOFF_MARK} to {target}: {reason}"

        return Tool(
            name="handoff",
            description="Transfer the current task to another agent in the network.",
            parameters={
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Agent to continue the task"},
                    "reason": {"type": "string", "description": "Why the handoff is needed"},
                },
                "required": ["target", "reason"],
                "additionalProperties": False,
            },
            func=handoff,
        )
