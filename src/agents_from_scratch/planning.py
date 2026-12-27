"""Plan-then-execute: ask the model for steps, then run each step."""

from __future__ import annotations

import re
from dataclasses import dataclass

from agents_from_scratch.agent.core import Agent
from agents_from_scratch.llm.base import LLM
from agents_from_scratch.llm.types import Message

_STEP = re.compile(r"^\s*(?:\d+[\).\:-]|[-*])\s+(.*\S)\s*$")

PLAN_PROMPT = """Break the goal into a short numbered list of concrete steps.
Return only the list, one step per line.

Goal: {goal}
"""


@dataclass
class Plan:
    goal: str
    steps: list[str]


class Planner:
    """Ask an LLM for a numbered plan and parse the lines."""

    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    def plan(self, goal: str) -> Plan:
        response = self.llm.complete(
            [
                Message(role="system", content="You write short, concrete plans."),
                Message(role="user", content=PLAN_PROMPT.format(goal=goal)),
            ]
        )
        steps = parse_plan(response.message.content)
        if not steps:
            steps = [goal]
        return Plan(goal=goal, steps=steps)


class PlanAndExecute:
    """Create a plan, then run an agent once per step."""

    def __init__(self, planner: Planner, agent: Agent) -> None:
        self.planner = planner
        self.agent = agent

    def run(self, goal: str) -> tuple[Plan, list[str]]:
        plan = self.planner.plan(goal)
        outputs: list[str] = []
        for index, step in enumerate(plan.steps, start=1):
            prompt = (
                f"Goal: {goal}\n"
                f"Step {index}/{len(plan.steps)}: {step}\n"
                "Complete this step and report the result."
            )
            outputs.append(self.agent.run(prompt).output)
        return plan, outputs


def parse_plan(text: str) -> list[str]:
    steps: list[str] = []
    for line in text.splitlines():
        match = _STEP.match(line)
        if match:
            steps.append(match.group(1).strip())
    return steps
