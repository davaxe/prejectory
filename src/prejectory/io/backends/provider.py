# ruff: file-ignore[private-member-access] - Internal plan/config consumers.
# pyright: reportPrivateUsage=false
"""Writer factories for the built-in storage backends.

- `packed` writes scene-contiguous part files read through memory maps
- `pickle` writes one pickled scene record per file
- `null` runs the full pipeline but discards scene data (tests, dry runs)
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, final, override

from prejectory.io.base import DatasetWriter, StorageBackend, WriterFactory

if TYPE_CHECKING:
    from pathlib import Path

    from prejectory.config.models import OutputConfig
    from prejectory.core.categories import DatasetSplit
    from prejectory.core.scene import Scene
    from prejectory.io.records import PredictionBounds
    from prejectory.runtime.types import ExecutionPlan


@final
class NullWriter(DatasetWriter):
    """Writer that discards every scene."""

    @override
    def write(self, scene: Scene) -> None:
        _ = scene


def build_writer_factory(plan: ExecutionPlan) -> WriterFactory:
    """Return the picklable per-worker writer factory for one resolved plan."""
    if plan.storage_backend is StorageBackend.NULL:
        return _create_null_writer
    return functools.partial(
        _create_writer,
        backend=plan.storage_backend,
        output_dir=plan.output_dir,
        config=plan.output_config,
        prediction_bounds=plan.effective_prediction_bounds,
        splits=plan._assignment.output_splits(input_native_splits=plan._loader.read.native_splits),
    )


def _create_null_writer(worker_id: int) -> DatasetWriter:
    _ = worker_id
    return NullWriter()


def _create_writer(
    worker_id: int,
    *,
    backend: StorageBackend,
    output_dir: Path,
    config: OutputConfig,
    prediction_bounds: PredictionBounds | None,
    splits: tuple[DatasetSplit, ...] | None,
) -> DatasetWriter:
    if backend is StorageBackend.PACKED:
        from prejectory.io.backends.packed import PackedDatasetWriter  # ruff: ignore[import-outside-top-level]

        return PackedDatasetWriter(
            output_dir=output_dir,
            identifier=worker_id,
            config=config,
            prediction_bounds=prediction_bounds,
            splits=splits,
        )
    from prejectory.io.backends.pickle import PickleWriter  # ruff: ignore[import-outside-top-level]

    return PickleWriter(
        output_dir=output_dir,
        config=config,
        prediction_bounds=prediction_bounds,
        splits=splits,
    )
