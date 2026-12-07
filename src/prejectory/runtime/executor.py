# ruff: file-ignore[private-member-access] - Internal plan/config consumers.
# pyright: reportPrivateUsage=false
"""Internal runtime executors."""

from __future__ import annotations

import logging
import multiprocessing as mp
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from prejectory.runtime.accounting import RunAccounting, iter_scenes_from_source
from prejectory.runtime.processor import RuntimeProcessor
from prejectory.runtime.state import Progress, ProgressState

if TYPE_CHECKING:
    from collections.abc import Generator
    from multiprocessing.context import SpawnContext
    from multiprocessing.pool import Pool
    from multiprocessing.synchronize import Barrier

    from prejectory.io.base import DatasetWriter, WriterFactory
    from prejectory.processing.loading.models import DatasetSource
    from prejectory.runtime.types import ExecutionPlan

_ctx: WorkerRuntime

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class WorkerRuntime:
    """Runtime objects available inside one worker process."""

    progress: ProgressState
    limit: int | None
    processor: RuntimeProcessor
    writer: DatasetWriter | None
    finish_barrier: Barrier


@contextmanager
def open_executor(plan: ExecutionPlan) -> Generator[SequentialExecutor | ParallelExecutor]:
    """Open the executor and dataset resources for one plan."""
    with plan._descriptor.open_resources(plan.input_dir, plan._loader) as map_provider:
        logger.debug("Opening executor", extra={"dataset": plan.dataset})
        loader = plan._descriptor.build_loader(
            root=plan.input_dir,
            request=plan._loader,
            map_provider=map_provider,
        )
        processor = RuntimeProcessor.from_plan(plan, loader)
        if plan.parallel:
            logger.debug("Using parallel executor", extra={"dataset": plan.dataset})
            yield ParallelExecutor(
                processor,
                workers=plan.config.runtime.jobs,
                chunksize=plan.config.runtime.chunksize,
                limit=plan.limit,
            )
        else:
            logger.debug("Using sequential executor", extra={"dataset": plan.dataset})
            yield SequentialExecutor(processor, limit=plan.limit)


class SequentialExecutor:
    """Single-process executor for internal runtime execution."""

    def __init__(self, processor: RuntimeProcessor, *, limit: int | None = None) -> None:
        self._processor: RuntimeProcessor = processor
        self._screening_enabled: bool = processor.screening_enabled()
        self._total_sources: int | None = processor.total_sources()
        self._limit: int | None = limit
        self._progress: ProgressState = ProgressState.local()
        self._running: bool = False

    def execute(self, writer_factory: WriterFactory) -> Progress:
        """Process all selected sources with one writer."""
        accounting = RunAccounting(self._progress, self._limit)
        writer = writer_factory(0)
        self._running = True
        try:
            for source in self._processor.iter_sources():
                if accounting.limit_reached():
                    break
                for scene in iter_scenes_from_source(self._processor, source, accounting):
                    writer.write(scene)
                    accounting.record_written(scene.split_assignment)
        finally:
            self._running = False
            writer.finish_local()

        return self.snapshot()

    def snapshot(self) -> Progress:
        """Return current sequential progress."""
        return self._progress.snapshot(
            running=self._running,
            total_sources=self._total_sources,
            scene_limit=self._limit,
            screening_enabled=self._screening_enabled,
            active_workers=1 if self._running else 0,
        )


class ParallelExecutor:
    """Parallel executor over a spawn-based worker pool.

    Parameters
    ----------
    processor: RuntimeProcessor
        The runtime processor to execute, containing logic and configurations.
    workers: int
        Number of worker processes; must be greater than one.
    chunksize: int | None, optional
        Number of sources per worker batch. If None, it is estimated from the
        number of sources and workers.
    limit: int | None, optional
        Optional limit on the total number of scenes selected across all workers.
    """

    def __init__(
        self,
        processor: RuntimeProcessor,
        *,
        workers: int,
        chunksize: int | None = None,
        limit: int | None = None,
    ) -> None:
        if workers <= 1:
            msg = "number of processes must be greater than 1 for parallel execution."
            raise ValueError(msg)
        self._processor: RuntimeProcessor = processor
        self._num_sources: int | None = processor.total_sources()
        self._workers: int = workers
        self._chunksize: int = chunksize or _optimal_chunksize(self._num_sources, workers)
        self._limit: int | None = limit
        self._screening_enabled: bool = processor.screening_enabled()
        self._running: bool = False
        self._mp_context: SpawnContext = mp.get_context("spawn")
        self._progress: ProgressState = ProgressState.shared(self._mp_context)

    def execute(self, writer_factory: WriterFactory) -> Progress:
        """Process selected sources across the worker pool."""
        finish_barrier = self._mp_context.Barrier(self._workers)
        self._running = True
        pool: Pool | None = None
        completed = False
        try:
            pool = self._mp_context.Pool(
                self._workers,
                initializer=_init_write_worker,
                initargs=(
                    self._progress,
                    self._limit,
                    self._processor,
                    writer_factory,
                    finish_barrier,
                ),
            )
            for _ in pool.imap_unordered(
                _process_source,
                self._processor.iter_sources(),
                self._chunksize,
            ):
                pass
            # Each finish task waits at the barrier, so no worker can take a
            # second task before every worker has closed its own writer.
            _ = pool.map(_finish_write_worker, range(self._workers), chunksize=1)
            completed = True
        finally:
            if pool is not None:
                if completed:
                    pool.close()
                else:
                    pool.terminate()
                pool.join()
            self._running = False
        return self.snapshot()

    def snapshot(self) -> Progress:
        """Return current shared progress."""
        return self._progress.snapshot(
            running=self._running,
            total_sources=self._num_sources,
            scene_limit=self._limit,
            screening_enabled=self._screening_enabled,
        )


def _optimal_chunksize(num_sources: int | None, workers: int) -> int:
    if num_sources is None:
        return 1
    chunksize, extra = divmod(num_sources, workers * 4)
    return max(chunksize + int(extra > 0), 1)


def _init_write_worker(
    progress: ProgressState,
    limit: int | None,
    processor: RuntimeProcessor,
    writer_factory: WriterFactory,
    finish_barrier: Barrier,
) -> None:
    global _ctx  # ruff: ignore[global-statement]
    worker_id = progress.worker_started()
    _ctx = WorkerRuntime(
        progress=progress,
        limit=limit,
        processor=processor,
        writer=None,
        finish_barrier=finish_barrier,
    )
    try:
        _ctx.writer = writer_factory(worker_id)
    except Exception:
        progress.worker_stopped()
        raise


def _process_source(source: DatasetSource[Any]) -> None:
    if _ctx.writer is None:
        msg = "DatasetWriter was not initialized for this worker process."
        raise ValueError(msg)

    accounting = RunAccounting(_ctx.progress, _ctx.limit)
    if accounting.limit_reached():
        return

    try:
        for scene in iter_scenes_from_source(_ctx.processor, source, accounting):
            _ctx.writer.write(scene)
            accounting.record_written(scene.split_assignment)
    finally:
        _ctx.writer.flush_local()


def _finish_write_worker(_task_id: int) -> None:
    try:
        if _ctx.writer is not None:
            _ctx.writer.finish_local()
    finally:
        _ctx.writer = None
        _ctx.progress.worker_stopped()
        _ = _ctx.finish_barrier.wait(timeout=300)
