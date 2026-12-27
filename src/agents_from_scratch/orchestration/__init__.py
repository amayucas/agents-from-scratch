"""Multi-agent orchestration patterns."""

from agents_from_scratch.orchestration.handoff import HandoffNetwork
from agents_from_scratch.orchestration.parallel import ParallelFanOut
from agents_from_scratch.orchestration.sequential import SequentialPipeline
from agents_from_scratch.orchestration.supervisor import Supervisor

__all__ = [
    "HandoffNetwork",
    "ParallelFanOut",
    "SequentialPipeline",
    "Supervisor",
]
