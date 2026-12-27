"""Run a tool-calling agent loop with the offline fake model."""

from agents_from_scratch import Agent, FakeLLM, Tracer, calculator


def main() -> None:
    print("\n=== Agent loop with tool calling ===")
    llm = FakeLLM(
        script=[
            FakeLLM.tool_call("calculator", {"expression": "19 + 23"}, call_id="c1"),
            FakeLLM.text("19 + 23 equals 42."),
        ]
    )
    tracer = Tracer()
    agent = Agent(
        llm,
        name="math-agent",
        system_prompt="You solve arithmetic questions. Use the calculator tool.",
        tools=[calculator],
        tracer=tracer,
        max_steps=4,
    )
    result = agent.run("What is 19 + 23?")
    print(result.output)
    print(f"steps={result.steps}")
    print(tracer.report())


if __name__ == "__main__":
    main()
