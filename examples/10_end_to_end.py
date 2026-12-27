"""Combine RAG, memory, tools, guardrails, tracing, and a short plan."""

from pathlib import Path
from tempfile import TemporaryDirectory

from agents_from_scratch import (
    Agent,
    FakeLLM,
    Guardrails,
    LongTermMemory,
    Planner,
    RAGPipeline,
    Tracer,
    calculator,
    tool,
)

DATA_DIR = Path(__file__).resolve().parent / "data"


def main() -> None:
    print("\n=== End-to-end assistant ===")
    rag = RAGPipeline(
        FakeLLM(script=["Domestic trips under 500 USD need no manager approval [1]."]),
        chunk_size=280,
        overlap=40,
        k=3,
    )
    rag.ingest_path(DATA_DIR)

    @tool
    def search_handbook(query: str) -> str:
        """Search the handbook and return cited passages."""
        return rag.query(query).format()

    planner = Planner(FakeLLM(script=["1. Look up the travel policy\n2. Answer with a citation"]))
    plan = planner.plan("Can I book a 200 USD domestic trip without approval?")
    print("plan:", "; ".join(plan.steps))

    with TemporaryDirectory() as tmp:
        memory = LongTermMemory(Path(tmp) / "assistant.db")
        memory.add("The user is asking about travel policy.", tags="topic")
        tracer = Tracer()
        agent = Agent(
            FakeLLM(
                script=[
                    FakeLLM.tool_call(
                        "search_handbook",
                        {"query": "domestic trip approval"},
                        call_id="s1",
                    ),
                    FakeLLM.tool_call(
                        "calculator",
                        {"expression": "500 - 200"},
                        call_id="c1",
                    ),
                    FakeLLM.text(
                        "Yes. Domestic trips under 500 USD can be booked without "
                        "manager approval [1]."
                    ),
                ]
            ),
            tools=[search_handbook, calculator],
            long_term_memory=memory,
            tracer=tracer,
            guardrails=Guardrails(blocked_phrases=["drop table"]),
            max_steps=6,
            system_prompt="Answer policy questions with citations from the handbook.",
        )
        result = agent.run("Can I book a 200 USD domestic trip without approval?")
        print(result.output)
        print(tracer.report())
        memory.close()


if __name__ == "__main__":
    main()
