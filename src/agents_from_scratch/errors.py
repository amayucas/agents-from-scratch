"""Shared exception types for the agent runtime."""


class AgentError(Exception):
    """Base error for agent execution failures."""


class StepLimitError(AgentError):
    """Raised when an agent exceeds its maximum number of loop iterations."""


class StructuredOutputError(AgentError):
    """Raised when a model reply cannot be parsed into the requested type."""


class GuardrailError(AgentError):
    """Raised when input or output fails a guardrail check."""


class ToolError(AgentError):
    """Raised when a tool cannot be executed."""


class LLMError(Exception):
    """Raised when a language-model provider call fails."""


class OrchestrationError(Exception):
    """Raised when a multi-agent workflow cannot complete."""
