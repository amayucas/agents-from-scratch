"""Fan a question out to two workers and join their answers."""

from agents_from_scratch import Agent, FakeLLM, ParallelFanOut


def main() -> None:
    print("\n=== Parallel fan-out ===")
    workers = {
        "pros": Agent(
            FakeLLM(script=["Pros: tools let the model look up facts and compute."]),
            name="pros",
        ),
        "cons": Agent(
            FakeLLM(script=["Cons: tool loops need step limits and error handling."]),
            name="cons",
        ),
    }

    def join(results: dict[str, str]) -> str:
        return f"{results['pros']} {results['cons']}"

    fan = ParallelFanOut(workers, reducer=join)
    print(fan.run("Should agents use tools?"))


if __name__ == "__main__":
    main()
