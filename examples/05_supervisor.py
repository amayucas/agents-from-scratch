"""A supervisor delegates research to a worker, then writes the answer."""

from agents_from_scratch import Agent, FakeLLM, Supervisor


def main() -> None:
    print("\n=== Supervisor / worker ===")
    researcher = Agent(
        FakeLLM(script=["The handbook says the help desk is open 09:00 to 17:00 UTC."]),
        name="researcher",
        system_prompt="Answer factual questions from the handbook.",
    )
    supervisor = Supervisor(
        FakeLLM(
            script=[
                FakeLLM.tool_call(
                    "delegate",
                    {"worker": "researcher", "task": "When is the help desk open?"},
                    call_id="d1",
                ),
                FakeLLM.text("The help desk is open Monday to Friday, 09:00 to 17:00 UTC."),
            ]
        ),
        {"researcher": researcher},
    )
    print(supervisor.run("When can I reach support?"))


if __name__ == "__main__":
    main()
