from agents_from_scratch.agent.core import Agent
from agents_from_scratch.llm.fake import FakeLLM
from agents_from_scratch.planning import PlanAndExecute, Planner, parse_plan


def test_parse_plan_reads_numbered_and_bullets() -> None:
    text = "1. Look up the fact\n2) Compute the number\n- Write the answer"
    assert parse_plan(text) == [
        "Look up the fact",
        "Compute the number",
        "Write the answer",
    ]


def test_plan_and_execute_runs_each_step() -> None:
    planner = Planner(FakeLLM(script=["1. Gather notes\n2. Write a summary"]))
    agent = Agent(FakeLLM(script=["notes ready", "summary ready"]))
    plan, outputs = PlanAndExecute(planner, agent).run("Prepare a brief")
    assert plan.steps == ["Gather notes", "Write a summary"]
    assert outputs == ["notes ready", "summary ready"]
