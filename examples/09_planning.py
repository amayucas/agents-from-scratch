"""Create a short plan, then execute each step with an agent."""

from agents_from_scratch import Agent, FakeLLM, PlanAndExecute, Planner


def main() -> None:
    print("\n=== Planning ===")
    planner = Planner(
        FakeLLM(script=["1. Collect the support hours\n2. Write a one-sentence answer"])
    )
    worker = Agent(
        FakeLLM(
            script=[
                "Support hours are 09:00 to 17:00 UTC.",
                "You can reach support from 09:00 to 17:00 UTC on weekdays.",
            ]
        )
    )
    plan, outputs = PlanAndExecute(planner, worker).run("Tell me when support is open.")
    print("plan:")
    for step in plan.steps:
        print(f"- {step}")
    print("outputs:")
    for output in outputs:
        print(f"- {output}")


if __name__ == "__main__":
    main()
