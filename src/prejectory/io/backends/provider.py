# ruff: file-ignore[private-member-access] - Internal plan/config consumers.
# pyright: reportPrivateUsage=false
"""Registry-driven writer backend resolution.

The runtime keeps backend selection separate from scene encoding. A resolved
`RunPlan` chooses a storage backend name, and this registry maps that name to a
builder that creates a writer provider for one execution run.

The built-in registry entries are:

- `packed` for scene-contiguous part files read through memory maps
- `pickle` for one pickled scene record per file
- `null` for dry-run style execution without persisted scene data
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING

from prejectory.io.base import StorageBackend, WorkerWriterProvider, WriterProvider

if TYPE_CHECKING:
    from pathlib import Path

    from prejectory.config.models import OutputConfig
    from prejectory.core.categories import DatasetSplit
    from prejectory.io.base import DatasetWriter
    from prejectory.io.records import PredictionBounds
    from prejectory.runtime.types import ExecutionPlan

logger = logging.getLogger(__name__)


def build_writer_provider(plan: ExecutionPlan) -> WriterProvider:
    """Build the writer provider for one resolved processing plan."""
    match plan.storage_backend:
        case StorageBackend.PACKED:
            return _build_packed_writer_provider(plan)
        case StorageBackend.PICKLE:
            return _build_pickle_writer_provider(plan)
        case StorageBackend.NULL:
            return WorkerWriterProvider(create_worker=_create_null_writer)


def _create_null_writer(worker_id: int) -> DatasetWriter:
    from prejectory.io.backends.null import NullWriter  # ruff: ignore[import-outside-top-level]

    _ = worker_id
    return NullWriter()


def _build_packed_writer_provider(plan: ExecutionPlan) -> WriterProvider:
    return WorkerWriterProvider(
        create_worker=functools.partial(
            _create_packed_writer,
            output_dir=plan.output_dir,
            config=plan.output_config,
            prediction_bounds=_prediction_bounds(plan),
            splits=_output_splits(plan),
        ),
    )


def _create_packed_writer(
    worker_id: int,
    *,
    output_dir: Path,
    config: OutputConfig,
    prediction_bounds: PredictionBounds | None,
    splits: tuple[DatasetSplit, ...] | None,
) -> DatasetWriter:
    from prejectory.io.backends.packed import PackedDatasetWriter  # ruff: ignore[import-outside-top-level]

    return PackedDatasetWriter(
        output_dir=output_dir,
        identifier=worker_id,
        config=config,
        prediction_bounds=prediction_bounds,
        splits=splits,
    )


def _build_pickle_writer_provider(plan: ExecutionPlan) -> WriterProvider:
    return WorkerWriterProvider(
        create_worker=functools.partial(
            _create_pickle_writer,
            output_dir=plan.output_dir,
            config=plan.output_config,
            prediction_bounds=_prediction_bounds(plan),
            splits=_output_splits(plan),
        ),
    )


def _create_pickle_writer(
    worker_id: int,
    *,
    output_dir: Path,
    config: OutputConfig,
    prediction_bounds: PredictionBounds | None,
    splits: tuple[DatasetSplit, ...] | None,
) -> DatasetWriter:
    from prejectory.io.backends.pickle import PickleWriter  # ruff: ignore[import-outside-top-level]

    _ = worker_id
    return PickleWriter(
        output_dir=output_dir,
        config=config,
        prediction_bounds=prediction_bounds,
        splits=splits,
    )


def _output_splits(plan: ExecutionPlan) -> tuple[DatasetSplit, ...] | None:
    return plan._assignment.output_splits(input_native_splits=plan._loader.read.native_splits)


def _prediction_bounds(plan: ExecutionPlan) -> PredictionBounds | None:
    return plan.effective_prediction_bounds
