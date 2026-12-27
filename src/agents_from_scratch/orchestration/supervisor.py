"""Supervisor agent that delegates subtasks to named workers."""

from __future__ import annotations

from collections.abc import Mapping

from agents_from_scratch.agent.core import Agent
from agents_from_scratch.errors import OrchestrationError
from agents_from_scratch.llm.base import LLM
from agents_from_scratch.tools.registry import Tool

SUPERVISOR_PROMPT = """You are a supervisor. Break the user request into subtasks
and delegate each subtask to one worker with the delegate tool.
Workers:
{workers}

When the workers have produced enough information, write the final answer.
Do not invent worker names.
"""


class Supervisor:
    """An agent whose main tool calls a worker agent and returns its answer.

    The supervisor LLM chooses which worker to call. Each worker runs its own
    loop and the result comes back as a tool message.
    """

    def __init__(
        self,
        llm: LLM,
        workers: Mapping[str, Agent],
        *,
        name: str = "supervisor",
        max_steps: int = 8,
        system_prompt: str | None = None,
    ) -> None:
        if not workers:
            raise ValueError("Supervisor needs at least one worker.")
        self.workers = dict(workers)
        catalog = "\n".join(
            f"- {worker_name}: {agent.system_prompt.splitlines()[0]}"
            for worker_name, agent in self.workers.items()
        )
        prompt = system_prompt or SUPERVISOR_PROMPT.format(workers=catalog)
        self.agent = Agent(
            llm,
            name=name,
            system_prompt=prompt,
            tools=[self._delegate_tool()],
            max_steps=max_steps,
        )

    def run(self, task: str) -> str:
        return self.agent.run(task).output

    def _delegate_tool(self) -> Tool:
        workers = self.workers

        def delegate(worker: str, task: str) -> str:
            """Run one named worker on a subtask and return its answer."""
            if worker not in workers:
                known = ", ".join(workers)
                raise OrchestrationError(f"Unknown worker {worker!r}. Known workers: {known}")
            return workers[worker].run(task).output

        return Tool(
            name="delegate",
            description="Run one named worker on a subtask and return its answer.",
            parameters={
                "type": "object",
                "properties": {
                    "worker": {"type": "string", "description": "Worker name"},
                    "task": {"type": "string", "description": "Subtask for that worker"},
                },
                "required": ["worker", "task"],
                "additionalProperties": False,
            },
            func=delegate,
        )
