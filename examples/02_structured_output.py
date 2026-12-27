"""Ask the agent for a typed dataclass instead of free-form text."""

from dataclasses import dataclass

from agents_from_scratch import Agent, FakeLLM


@dataclass
class Ticket:
    title: str
    priority: str
    estimate_hours: float


def main() -> None:
    print("\n=== Structured output ===")
    llm = FakeLLM(
        script=[
            FakeLLM.json(
                {
                    "title": "Add cited RAG answers",
                    "priority": "high",
                    "estimate_hours": 3.5,
                }
            )
        ]
    )
    agent = Agent(llm, system_prompt="Turn feature requests into tickets.")
    result = agent.run("We need answers that cite sources.", output_type=Ticket)
    ticket = result.parsed
    print(ticket)
    print(f"priority={ticket.priority}")


if __name__ == "__main__":
    main()
