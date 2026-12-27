"""Triage hands a billing question to the billing agent."""

from agents_from_scratch import Agent, FakeLLM, HandoffNetwork


def main() -> None:
    print("\n=== Handoffs ===")
    triage = Agent(
        FakeLLM(
            script=[
                FakeLLM.tool_call(
                    "handoff",
                    {"target": "billing", "reason": "invoice status"},
                    call_id="h1",
                ),
                FakeLLM.text("Handing this invoice question to billing."),
            ]
        ),
        name="triage",
        system_prompt="Route billing questions to the billing agent.",
    )
    billing = Agent(
        FakeLLM(script=["Invoice 12 is paid in full."]),
        name="billing",
        system_prompt="Answer billing questions.",
    )
    network = HandoffNetwork({"triage": triage, "billing": billing}, start="triage")
    print(network.run("Has invoice 12 been paid?"))


if __name__ == "__main__":
    main()
