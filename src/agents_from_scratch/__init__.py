"""Build AI agents from scratch: loops, tools, orchestration, RAG, and memory."""

from agents_from_scratch.agent import Agent, AgentResult
from agents_from_scratch.errors import (
    AgentError,
    GuardrailError,
    LLMError,
    OrchestrationError,
    StepLimitError,
    StructuredOutputError,
    ToolError,
)
from agents_from_scratch.guardrails import Guardrails
from agents_from_scratch.llm import LLM, FakeLLM, FakeTurn, Message, OpenAICompatibleLLM, ToolCall
from agents_from_scratch.memory import ConversationMemory, LongTermMemory
from agents_from_scratch.orchestration import (
    HandoffNetwork,
    ParallelFanOut,
    SequentialPipeline,
    Supervisor,
)
from agents_from_scratch.planning import Plan, PlanAndExecute, Planner
from agents_from_scratch.rag import HashingEmbedder, RAGPipeline
from agents_from_scratch.tools import Tool, ToolRegistry, calculator, tool
from agents_from_scratch.tracing import Tracer

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "AgentError",
    "AgentResult",
    "ConversationMemory",
    "FakeLLM",
    "FakeTurn",
    "GuardrailError",
    "Guardrails",
    "HandoffNetwork",
    "HashingEmbedder",
    "LLM",
    "LLMError",
    "LongTermMemory",
    "Message",
    "OpenAICompatibleLLM",
    "OrchestrationError",
    "ParallelFanOut",
    "Plan",
    "PlanAndExecute",
    "Planner",
    "RAGPipeline",
    "SequentialPipeline",
    "StepLimitError",
    "StructuredOutputError",
    "Supervisor",
    "Tool",
    "ToolCall",
    "ToolError",
    "ToolRegistry",
    "Tracer",
    "__version__",
    "calculator",
    "tool",
]
