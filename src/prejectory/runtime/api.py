# ruff: file-ignore[private-member-access] - Internal plan/config consumers.
# pyright: reportPrivateUsage=false
"""Public runtime entry points."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from prejectory.datasets.registry import get_dataset
from prejectory.io.backends.provider import build_writer_factory
from prejectory.io.base import split_directory_name
from prejectory.io.manifest import write_manifest
from prejectory.runtime.executor import open_executor
from prejectory.runtime.observer import observe_execution
from prejectory.runtime.resolve import build_execution_plan
from prejectory.runtime.state import split_key
from prejectory.runtime.types import ExecutionPlan, ExecutionRequest, ExecutionResult

if TYPE_CHECKING:
    from collections.abc import Callable

    from prejectory.runtime.state import Progress

logger = logging.getLogger(__name__)


def plan(request: ExecutionRequest) -> ExecutionPlan:
    """Resolve defaults, configuration and overrides without writing output."""
    descriptor = get_dataset(request.dataset)
    return build_execution_plan(descriptor=descriptor, request=request)


def run(
    request: ExecutionRequest | ExecutionPlan,
    *,
    show_progress: bool = False,
    on_progress: Callable[[Progress], None] | None = None,
) -> ExecutionResult:
    """Run a request, or execute an inspected plan without resolving it again.

    Output is published only on success. Python runs are quiet by default;
    `show_progress` selects a Rich display. `on_progress` receives snapshots on
    one background thread, including a final snapshot. It must be thread-safe
    and should return promptly. Callback errors propagate after execution stops
    and prevent publishing the output. Callbacks report processing progress,
    not successful publication.

    With `overwrite=True`, the old output is retained until the replacement
    is complete. Publication uses same-filesystem renames with rollback if the
    final rename fails; it is not a crash-atomic directory exchange.
    """
    resolved = request if isinstance(request, ExecutionPlan) else plan(request)
    _check_output_directory(resolved.output_dir, overwrite=resolved.overwrite)
    resolved.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=f".{resolved.output_dir.name}-", dir=resolved.output_dir.parent
    ) as temporary:
        staging = Path(temporary) / "output"
        staged_plan = replace(resolved, output_dir=staging)
        writer_factory = build_writer_factory(staged_plan)
        with open_executor(staged_plan) as executor:
            if show_progress:
                from prejectory.runtime.progress import execute_with_rich_progress  # ruff: ignore[import-outside-top-level]

                progress = execute_with_rich_progress(
                    executor,
                    lambda: executor.execute(writer_factory),
                    on_progress=on_progress,
                )
            else:
                progress = observe_execution(
                    executor, lambda: executor.execute(writer_factory), on_progress
                )
        output_splits = resolved._assignment.output_splits(
            input_native_splits=resolved._loader.read.native_splits
        )
        split_counts = {
            split_directory_name(split): progress.stats.split_counts[split_key(split)]
            for split in output_splits or (None,)
        }
        # Splits that received no scenes may never have created a directory.
        for name in split_counts:
            (staging / name).mkdir(parents=True, exist_ok=True)
        write_manifest(staging, replace(resolved.manifest(), split_counts=split_counts))
        _check_output_directory(resolved.output_dir, overwrite=resolved.overwrite)
        previous = Path(temporary) / "previous"
        if resolved.output_dir.exists():
            _ = resolved.output_dir.rename(previous)
        try:
            _ = staging.rename(resolved.output_dir)
        except OSError:
            if previous.exists():
                _ = previous.rename(resolved.output_dir)
            raise

    logger.info(
        "Finished execution",
        extra={"dataset": resolved.dataset, "written_scenes": progress.stats.written_scenes},
    )
    return ExecutionResult(
        dataset=resolved.dataset,
        output_dir=resolved.output_dir,
        storage_backend=resolved.storage_backend,
        stats=progress.stats,
    )


def _check_output_directory(output_dir: Path, *, overwrite: bool) -> None:
    if not output_dir.exists():
        return
    if not output_dir.is_dir():
        raise NotADirectoryError(output_dir)
    if not overwrite and next(output_dir.iterdir(), None) is not None:
        msg = (
            f"Output directory {output_dir} is not empty. "
            "Choose an empty directory or enable overwrite explicitly."
        )
        raise FileExistsError(
            msg,
        )
