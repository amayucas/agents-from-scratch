from agents_from_scratch.agent.core import Agent
from agents_from_scratch.llm.fake import FakeLLM
from agents_from_scratch.orchestration.handoff import HandoffNetwork
from agents_from_scratch.orchestration.parallel import ParallelFanOut
from agents_from_scratch.orchestration.sequential import SequentialPipeline
from agents_from_scratch.orchestration.supervisor import Supervisor


def test_sequential_pipeline_feeds_outputs_forward() -> None:
    first = Agent(FakeLLM(script=["step-one", "step-one"]), name="first")
    second = Agent(FakeLLM(script=["step-two", "step-two"]), name="second")
    pipeline = SequentialPipeline([first, second, lambda text: text.upper()])
    assert pipeline.run("start") == "STEP-TWO"
    assert pipeline.run_with_history("start")[1] == "step-one"


def test_parallel_fan_out_and_reduce() -> None:
    workers = {
        "a": Agent(FakeLLM(script=["alpha"]), name="a"),
        "b": lambda prompt: f"b:{prompt}",
    }
    fan = ParallelFanOut(workers, reducer=lambda results: ",".join(sorted(results.values())))
    assert fan.run("q") == "alpha,b:q"


def test_supervisor_delegates_to_worker() -> None:
    researcher = Agent(FakeLLM(script=["Paris is the capital."]), name="researcher")
    supervisor_llm = FakeLLM(
        script=[
            FakeLLM.tool_call(
                "delegate",
                {"worker": "researcher", "task": "capital of France"},
                call_id="d1",
            ),
            FakeLLM.text("The researcher said Paris is the capital."),
        ]
    )
    supervisor = Supervisor(supervisor_llm, {"researcher": researcher})
    assert "Paris" in supervisor.run("Where is the capital of France?")


def test_handoff_transfers_control() -> None:
    triage = Agent(
        FakeLLM(
            script=[
                FakeLLM.tool_call(
                    "handoff",
                    {"target": "billing", "reason": "invoice question"},
                    call_id="h1",
                ),
                FakeLLM.text("HANDOFF to billing: invoice question"),
            ]
        ),
        name="triage",
        system_prompt="You triage requests.",
    )
    billing = Agent(
        FakeLLM(script=["Invoice 12 is paid."]),
        name="billing",
        system_prompt="You answer billing questions.",
    )
    network = HandoffNetwork({"triage": triage, "billing": billing}, start="triage")
    assert network.run("Has invoice 12 been paid?") == "Invoice 12 is paid."
