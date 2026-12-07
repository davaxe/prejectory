"""Execution-first runtime API.

Build an [`ExecutionRequest`][prejectory.runtime.ExecutionRequest], resolve it
into an [`ExecutionPlan`][prejectory.runtime.ExecutionPlan] with
[`plan`][prejectory.runtime.plan], and execute either with
[`run`][prejectory.runtime.run].
"""

from __future__ import annotations

from prejectory.runtime.api import plan, run
from prejectory.runtime.state import (
    CleanupProgress,
    ExecutionStats,
    Progress,
    ScreeningProgress,
    SplitCounts,
)
from prejectory.runtime.types import ExecutionPlan, ExecutionRequest, ExecutionResult

__all__ = [
    "CleanupProgress",
    "ExecutionPlan",
    "ExecutionRequest",
    "ExecutionResult",
    "ExecutionStats",
    "Progress",
    "ScreeningProgress",
    "SplitCounts",
    "plan",
    "run",
]
