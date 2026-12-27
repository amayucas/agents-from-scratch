# agents-from-scratch

Build AI agents from scratch in Python. This repository is an educational, small, and fully readable implementation of the pieces that sit behind modern agent stacks: a tool-calling loop, structured outputs, orchestration, RAG, and memory.

The agent machinery is written here. The project does not depend on LangChain, LangGraph, LlamaIndex, CrewAI, AutoGen, or similar frameworks.

## Purpose

Most agent libraries hide the control flow. This project keeps that flow in ordinary Python so you can read it, test it, and change it:

- how a model turn becomes a tool call
- how tool results re-enter the transcript
- how a supervisor, a pipeline, or a handoff moves work between agents
- how retrieval and memory are just extra context, not magic

Offline tests and examples use a deterministic fake model, so you can run everything without an API key. The same interfaces talk to OpenAI, xAI, Ollama, or any other OpenAI-compatible HTTP server.

## Architecture

```
User input
    │
    ▼
Guardrails ──► Agent loop ──► LLM (fake or OpenAI-compatible)
                  │    ▲
                  │    │ tool results
                  ▼    │
               Tools / RAG / memory / delegate / handoff
                  │
                  ▼
            Final text or structured output
```

| Area | What it does |
| --- | --- |
| `llm` | Provider-agnostic `LLM` protocol, OpenAI-compatible client, offline `FakeLLM` |
| `tools` | `@tool` decorator, JSON Schema from type hints, registry and execution |
| `agent` | Loop with tool calling, structured outputs, step limits, and error handling |
| `orchestration` | Sequential pipelines, parallel fan-out, supervisor/worker, handoffs |
| `rag` | Load, chunk, embed, store, search, and answer with citations |
| `memory` | Conversation window trimming and SQLite long-term retrieval |
| extras | Planning, tracing, and basic guardrails |

The live client reads `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL`. Those three settings are enough for OpenAI, xAI, and Ollama.

## Installation

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/amayucas/agents-from-scratch.git
cd agents-from-scratch
uv sync --group dev
```

Copy `.env.example` to `.env` only if you want live model calls. Tests and examples run offline by default.

## Quickstart

```bash
uv run python examples/01_agent_loop.py
```

A minimal agent looks like this:

```python
from agents_from_scratch import Agent, FakeLLM, calculator

llm = FakeLLM(
    script=[
        FakeLLM.tool_call("calculator", {"expression": "19 + 23"}),
        FakeLLM.text("19 + 23 equals 42."),
    ]
)
agent = Agent(llm, tools=[calculator])
print(agent.run("What is 19 + 23?").output)
```

To call a live model instead:

```python
from agents_from_scratch import Agent, OpenAICompatibleLLM, calculator

llm = OpenAICompatibleLLM.from_env()
agent = Agent(llm, tools=[calculator])
print(agent.run("What is 19 + 23?").output)
```

Provider examples:

| Provider | `LLM_BASE_URL` | `LLM_MODEL` |
| --- | --- | --- |
| OpenAI | `https://api.openai.com/v1` | `gpt-4o-mini` |
| xAI | `https://api.x.ai/v1` | `grok-4` |
| Ollama | `http://localhost:11434/v1` | `llama3.2` |

Ollama accepts a dummy key such as `ollama`.

## Examples

All examples are offline and deterministic:

```bash
uv run python examples/run_all.py
```

| Script | Topic |
| --- | --- |
| `examples/01_agent_loop.py` | Tool-calling loop, step tracing |
| `examples/02_structured_output.py` | Dataclass / JSON structured output |
| `examples/03_sequential.py` | Sequential pipeline |
| `examples/04_parallel.py` | Parallel fan-out and reduce |
| `examples/05_supervisor.py` | Supervisor delegates to a worker |
| `examples/06_handoff.py` | One agent hands off to another |
| `examples/07_rag.py` | Chunk, retrieve, cite |
| `examples/08_memory.py` | Short-term window and SQLite long-term memory |
| `examples/09_planning.py` | Plan, then execute each step |
| `examples/10_end_to_end.py` | RAG, memory, tools, guardrails, tracing, planning |

## Project layout

```
src/agents_from_scratch/
  agent/            Agent loop and result types
  llm/              Protocol, fake model, OpenAI-compatible client
  tools/            Schema generation, registry, built-in tools
  orchestration/    Sequential, parallel, supervisor, handoff
  rag/              Documents, chunking, embeddings, vector store
  memory/           Conversation memory and SQLite long-term memory
  planning.py       Plan-then-execute
  tracing.py        In-memory spans
  guardrails.py     Input/output checks
  structured.py     JSON structured-output parsing
examples/           Runnable offline demos and sample documents
tests/              Unit tests and example smoke tests
scripts/            Version and changelog helpers for releases
```

## Development commands

```bash
uv sync --group dev
uv run ruff check .
uv run ruff format .
uv run mypy
uv run pytest
uv run python examples/run_all.py
```

CI runs lint, format checks, mypy, pytest, and the offline examples on every pull request and on `main`.

## Releases

This project uses [Semantic Versioning](https://semver.org/). The package version lives in `pyproject.toml` and is mirrored in `agents_from_scratch.__version__`. User-facing changes go in `CHANGELOG.md`.

The release workflow runs on every push to `main`. It reads the version from `pyproject.toml`. If `v<version>` is not already a git tag or GitHub Release, the workflow:

1. runs lint, type checks, and tests
2. builds the sdist and wheel
3. creates a GitHub Release named `v<version>` with that version's changelog notes and the build artifacts

The workflow uses the default `GITHUB_TOKEN`. No extra secrets are required.

### How to cut the next version

1. Update `version` in `pyproject.toml` and `__version__` in `src/agents_from_scratch/__init__.py`.
2. Add a matching `## [X.Y.Z] - YYYY-MM-DD` section to `CHANGELOG.md`.
3. Open a pull request, wait for CI, and merge to `main`.
4. The release workflow publishes `vX.Y.Z` if that version has not been released yet.

Do not create the tag by hand unless you are repairing a failed release. The workflow creates the tag as part of the GitHub Release.

## Roadmap

- Async LLM client and concurrent tool execution inside one agent
- Optional streaming of model tokens
- Stronger RAG: hybrid keyword + vector search and document metadata filters
- Memory summarization when the conversation window overflows
- Evaluation harness with golden transcripts for the fake model
- More provider adapters that still sit behind the same `LLM` protocol

## License

MIT. See [LICENSE](LICENSE).
