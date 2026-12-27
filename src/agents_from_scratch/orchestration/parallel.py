"""Fan a prompt out to several workers and optionally reduce the results."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed

from agents_from_scratch.agent.core import Agent
from agents_from_scratch.errors import OrchestrationError

Worker = Agent | Callable[[str], str]
Reducer = Agent | Callable[[dict[str, str]], str]


class ParallelFanOut:
    """Run named workers concurrently on the same input.

    ``max_workers`` caps the thread pool. A reducer, if given, turns the
    name-to-output map into a single string.
    """

    def __init__(
        self,
        workers: Mapping[str, Worker],
        *,
        reducer: Reducer | None = None,
        max_workers: int | None = None,
    ) -> None:
        if not workers:
            raise ValueError("ParallelFanOut needs at least one worker.")
        self.workers = dict(workers)
        self.reducer = reducer
        self.max_workers = max_workers or len(self.workers)

    def run(self, prompt: str) -> dict[str, str] | str:
        results = self.map(prompt)
        if self.reducer is None:
            return results
        return _reduce(self.reducer, results)

    def map(self, prompt: str) -> dict[str, str]:
        results: dict[str, str] = {}
        errors: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(_run_worker, worker, prompt): name
                for name, worker in self.workers.items()
            }
            for future in as_completed(futures):
                name = futures[future]
                try:
                    results[name] = future.result()
                except Exception as exc:  # noqa: BLE001 - collect worker failures
                    errors[name] = str(exc)
        if errors:
            detail = "; ".join(f"{name}: {message}" for name, message in errors.items())
            raise OrchestrationError(f"Parallel workers failed: {detail}")
        return results


def _run_worker(worker: Worker, prompt: str) -> str:
    if isinstance(worker, Agent):
        return worker.run(prompt).output
    return worker(prompt)


def _reduce(reducer: Reducer, results: dict[str, str]) -> str:
    if isinstance(reducer, Agent):
        rendered = "\n".join(f"{name}: {value}" for name, value in results.items())
        return reducer.run(f"Combine these worker results into one answer:\n{rendered}").output
    return reducer(results)
