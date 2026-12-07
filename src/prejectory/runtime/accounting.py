"""Runtime execution accounting helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator

    from prejectory.core.categories import DatasetSplit
    from prejectory.core.scene import Scene
    from prejectory.processing.loading.models import DatasetSource
    from prejectory.processing.screening.screen import CleanupSceneStats
    from prejectory.runtime.processor import RuntimeProcessor
    from prejectory.runtime.state import ProgressState


@dataclass(slots=True)
class RunAccounting:
    """Bookkeeping for one run, backed by local or shared `ProgressState` counters."""

    progress: ProgressState
    limit: int | None = None

    def finish_source(self) -> None:
        """Record that one source finished processing."""
        self.progress.record_processed_source()

    def record_candidate(self) -> None:
        """Record one generated candidate scene."""
        self.progress.record_candidate_scene()

    def record_cleanup(self, stats: CleanupSceneStats | None) -> None:
        """Record cleanup row and agent totals for one candidate scene."""
        if stats is None:
            return
        self.progress.record_cleanup(
            rows_total=stats.rows_before,
            rows_removed=stats.rows_removed,
            agents_total=stats.agents_before,
            agents_removed=stats.agents_removed,
        )

    def record_screening_result(self, *, passed: bool) -> None:
        """Record one screening decision."""
        self.progress.record_screening_result(passed=passed)

    def claim_scene_number(self) -> int | None:
        """Claim the next scene number, or return `None` at the limit."""
        return self.progress.claim_selected_scene(self.limit)

    def record_written(self, split: DatasetSplit | None) -> None:
        """Record one successfully committed scene and its split."""
        self.progress.record_written_scene(split)

    def limit_reached(self) -> bool:
        """Return whether the output scene limit has been reached."""
        return self.progress.selected_scene_limit_reached(self.limit)


def iter_scenes_from_source(
    processor: RuntimeProcessor,
    source: DatasetSource[Any],
    accounting: RunAccounting,
) -> Iterator[Scene]:
    """Yield materialized scenes for one source while applying bookkeeping.

    Cleanup is recorded for candidates considered before the run stops. Scene
    numbers are claimed only after screening passes. A source is counted as
    processed only after all of its candidates have been extracted.
    """
    for candidate in processor.iter_candidates(source):
        if accounting.limit_reached():
            return

        accounting.record_candidate()
        accounting.record_cleanup(candidate.cleanup_stats)
        accounting.record_screening_result(passed=candidate.passes_screening)
        if not candidate.passes_screening:
            continue

        scene_number = accounting.claim_scene_number()
        if scene_number is None:
            return

        yield processor.materialize(candidate, scene_number)
    accounting.finish_source()
