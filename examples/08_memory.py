"""Use short-term conversation memory and SQLite long-term memory."""

from pathlib import Path
from tempfile import TemporaryDirectory

from agents_from_scratch import Agent, ConversationMemory, FakeLLM, LongTermMemory


def main() -> None:
    print("\n=== Memory ===")
    short_term = ConversationMemory(max_tokens=500, max_messages=12)
    chat = Agent(
        FakeLLM(script=["Nice to meet you, Ada.", "You said your name is Ada."]),
        memory=short_term,
        system_prompt="Remember facts from the conversation.",
    )
    print(chat.run("My name is Ada.").output)
    print(chat.run("What is my name?").output)
    print(f"short_term_messages={len(short_term.messages())}")

    with TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "memory.db"
        long_term = LongTermMemory(db_path)
        long_term.add("Ada prefers concise answers.", tags="preference")
        long_term.add("The project uses SQLite for long-term memory.", tags="stack")
        hits = long_term.search("How should I answer Ada?", k=1)
        print(f"recalled={hits[0].content}")

        agent = Agent(
            FakeLLM(script=["I will keep the answer concise."]),
            long_term_memory=long_term,
            system_prompt="Follow retrieved user preferences.",
        )
        print(agent.run("Please answer briefly.").output)
        long_term.close()


if __name__ == "__main__":
    main()
