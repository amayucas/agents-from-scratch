# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-27

### Added

- Agent loop with tool calling, structured outputs, step limits, and error handling.
- Provider-agnostic LLM interface with an OpenAI-compatible HTTP client and a deterministic offline fake model.
- Orchestration helpers for sequential pipelines, parallel fan-out, supervisor/worker delegation, and handoffs.
- RAG pipeline: document loading, chunking, offline embeddings, in-memory vector search, and cited answers.
- Short-term conversation memory with context-window trimming, plus SQLite long-term memory with retrieval.
- Planning, tracing, and basic input/output guardrails.
- Runnable offline examples, tests, CI, and a release workflow for future versions.
