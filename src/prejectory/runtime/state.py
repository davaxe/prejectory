# ruff: file-ignore[undocumented-public-method]
"""Runtime progress models and multiprocessing execution state."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import IntEnum, auto
from typing import TYPE_CHECKING, Any, Literal

from typing_extensions import TypedDict

if TYPE_CHECKING:
    from collections.abc import Generator, MutableSequence
    from multiprocessing.context import BaseContext

    from prejectory.core.categories import DatasetSplit


class SplitCounts(TypedDict, total=True):
    unsplit: int
    train: int
    val: int
    test: int


# Keep a direct Literal: ty rejects PEP 695 aliases as writable TypedDict keys.
SplitKey = Literal["unsplit", "train", "val", "test"]


def empty_split_counts() -> SplitCounts:
    """Return zero-initialized split counts."""
    return {"unsplit": 0, "train": 0, "val": 0, "test": 0}


def split_key(split: DatasetSplit | None) -> SplitKey:
    """Return the split-count key for a split assignment."""
    if split is None:
        return "unsplit"
    return split.value  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class ScreeningProgress:
    """Screening counters for candidate scenes."""

    enabled: bool = False
    passed: int = 0
    rejected: int = 0


@dataclass(frozen=True, slots=True)
class CleanupProgress:
    """Lightweight cleanup counters for live progress reporting."""

    rows_total: int = 0
    rows_removed: int = 0
    agents_total: int = 0
    agents_removed: int = 0


@dataclass(frozen=True, slots=True)
class ExecutionStats:
    """Counters shared by live progress snapshots and final execution results."""

    processed_sources: int = 0
    candidate_scenes: int = 0
    written_scenes: int = 0
    split_counts: SplitCounts = field(default_factory=empty_split_counts)
    cleanup: CleanupProgress = field(default_factory=CleanupProgress)
    screening: ScreeningProgress = field(default_factory=ScreeningProgress)


@dataclass(frozen=True, slots=True)
class Progress:
    """Immutable live progress snapshot.

    `stats` is the canonical counter payload. Convenience properties expose the
    same values directly for concise display and API code.
    """

    running: bool = False
    total_sources: int | None = None
    scene_limit: int | None = None
    active_workers: int = 0
    stats: ExecutionStats = field(default_factory=ExecutionStats)

    @property
    def split_counts(self) -> SplitCounts:
        return self.stats.split_counts

    @property
    def cleanup(self) -> CleanupProgress:
        return self.stats.cleanup

    @property
    def screening(self) -> ScreeningProgress:
        return self.stats.screening


class _Counter(IntEnum):
    SOURCES = 0
    CANDIDATES = auto()
    SCREENING_PASSED = auto()
    SCREENING_REJECTED = auto()
    SELECTED = auto()
    WRITTEN = auto()
    CLEANUP_ROWS_TOTAL = auto()
    CLEANUP_ROWS_REMOVED = auto()
    CLEANUP_AGENTS_TOTAL = auto()
    CLEANUP_AGENTS_REMOVED = auto()
    UNSPLIT = auto()
    TRAIN = auto()
    VAL = auto()
    TEST = auto()
    ACTIVE_WORKERS = auto()
    WORKER_IDS = auto()


_SPLIT_COUNTERS: dict[SplitKey, _Counter] = {
    "unsplit": _Counter.UNSPLIT,
    "train": _Counter.TRAIN,
    "val": _Counter.VAL,
    "test": _Counter.TEST,
}


@dataclass(slots=True)
class ProgressState:
    """Mutable run counters, local to one process or shared between processes.

    Create with `local()` for sequential runs or `shared()` for worker pools;
    the shared variant stores counters in one lock-protected 64-bit array.
    Executors expose immutable `Progress` snapshots instead of raw counters.
    """

    values: Any
    """A plain list of counters, or a lock-protected shared `multiprocessing` array."""

    @classmethod
    def local(cls) -> ProgressState:
        return cls([0] * len(_Counter))

    @classmethod
    def shared(cls, ctx: BaseContext) -> ProgressState:
        return cls(ctx.Array("q", len(_Counter)))

    @contextmanager
    def _counters(self) -> Generator[MutableSequence[int], None, None]:
        if isinstance(self.values, list):
            yield self.values
            return
        with self.values.get_lock():
            yield self.values.get_obj()

    def _add(self, *updates: tuple[_Counter, int]) -> None:
        with self._counters() as values:
            for counter, amount in updates:
                values[counter] += amount

    def snapshot(
        self,
        *,
        running: bool,
        total_sources: int | None,
        scene_limit: int | None,
        screening_enabled: bool,
        active_workers: int | None = None,
    ) -> Progress:
        """Return an immutable point-in-time progress snapshot."""
        with self._counters() as values:
            v = list(values)
        return Progress(
            running=running,
            total_sources=total_sources,
            scene_limit=scene_limit,
            active_workers=v[_Counter.ACTIVE_WORKERS] if active_workers is None else active_workers,
            stats=ExecutionStats(
                processed_sources=v[_Counter.SOURCES],
                candidate_scenes=v[_Counter.CANDIDATES],
                written_scenes=v[_Counter.WRITTEN],
                split_counts={
                    "unsplit": v[_Counter.UNSPLIT],
                    "train": v[_Counter.TRAIN],
                    "val": v[_Counter.VAL],
                    "test": v[_Counter.TEST],
                },
                cleanup=CleanupProgress(
                    rows_total=v[_Counter.CLEANUP_ROWS_TOTAL],
                    rows_removed=v[_Counter.CLEANUP_ROWS_REMOVED],
                    agents_total=v[_Counter.CLEANUP_AGENTS_TOTAL],
                    agents_removed=v[_Counter.CLEANUP_AGENTS_REMOVED],
                ),
                screening=ScreeningProgress(
                    enabled=screening_enabled,
                    passed=v[_Counter.SCREENING_PASSED],
                    rejected=v[_Counter.SCREENING_REJECTED],
                ),
            ),
        )

    def record_processed_source(self) -> None:
        self._add((_Counter.SOURCES, 1))

    def record_candidate_scene(self) -> None:
        self._add((_Counter.CANDIDATES, 1))

    def record_screening_result(self, *, passed: bool) -> None:
        self._add((_Counter.SCREENING_PASSED if passed else _Counter.SCREENING_REJECTED, 1))

    def record_cleanup(
        self,
        *,
        rows_total: int,
        rows_removed: int,
        agents_total: int,
        agents_removed: int,
    ) -> None:
        self._add(
            (_Counter.CLEANUP_ROWS_TOTAL, rows_total),
            (_Counter.CLEANUP_ROWS_REMOVED, rows_removed),
            (_Counter.CLEANUP_AGENTS_TOTAL, agents_total),
            (_Counter.CLEANUP_AGENTS_REMOVED, agents_removed),
        )

    def claim_selected_scene(self, limit: int | None) -> int | None:
        """Claim the next selected scene number, respecting the optional limit."""
        with self._counters() as values:
            scene_number = values[_Counter.SELECTED]
            if limit is not None and scene_number >= limit:
                return None
            values[_Counter.SELECTED] = scene_number + 1
        return scene_number

    def selected_scene_limit_reached(self, limit: int | None) -> bool:
        if limit is None:
            return False
        with self._counters() as values:
            return values[_Counter.SELECTED] >= limit

    def record_written_scene(self, split: DatasetSplit | None) -> None:
        self._add((_Counter.WRITTEN, 1), (_SPLIT_COUNTERS[split_key(split)], 1))

    def worker_started(self) -> int:
        """Record one active worker process and return its 1-based identifier."""
        with self._counters() as values:
            values[_Counter.ACTIVE_WORKERS] += 1
            values[_Counter.WORKER_IDS] += 1
            return values[_Counter.WORKER_IDS]

    def worker_stopped(self) -> None:
        self._add((_Counter.ACTIVE_WORKERS, -1))
