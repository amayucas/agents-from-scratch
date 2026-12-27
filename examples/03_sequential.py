"""Chain two agents so the second one rewrites the first one's draft."""

from agents_from_scratch import Agent, FakeLLM, SequentialPipeline


def main() -> None:
    print("\n=== Sequential pipeline ===")
    drafter = Agent(
        FakeLLM(script=["Draft: agents loop over tools until the model stops."]),
        name="drafter",
        system_prompt="Write a short draft.",
    )
    editor = Agent(
        FakeLLM(script=["Agents call tools in a loop until the model returns a final answer."]),
        name="editor",
        system_prompt="Edit the draft for clarity.",
    )
    pipeline = SequentialPipeline([drafter, editor])
    print(pipeline.run("Explain the agent loop in one sentence."))


if __name__ == "__main__":
    main()
