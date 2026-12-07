"""Loader implementation for the Argoverse 1 dataset."""

from __future__ import annotations

from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING, override

import polars as pl
from pydantic import Field

from prejectory.core.categories import AgentCategory, DatasetSplit
from prejectory.core.scene import POSITIONS_ONLY
from prejectory.processing.loading.base import SceneLoader
from prejectory.processing.loading.models import (
    DatasetSource,
    LoadedSourceFrame,
    LoaderOptionsModel,
)
from prejectory.processing.maps import MapReference

if TYPE_CHECKING:
    from collections.abc import Iterable

    from prejectory.core.scene import TrajectorySchema


_SPLIT_DIRS: dict[DatasetSplit, Path] = {
    DatasetSplit.TRAIN: Path("forecasting_train_v1.1", "train", "data"),
    DatasetSplit.VAL: Path("forecasting_val_v1.1", "val", "data"),
    DatasetSplit.TEST: Path("forecasting_test_v1.1", "test_obs", "data"),
}
"""Directory (relative to the dataset root) holding the CSV files of each split."""


class Argoverse1LoaderOptions(LoaderOptionsModel):
    """Dataset-owned config for the Argoverse 1 loader."""

    file_batch_size: int = Field(default=10, ge=1)


class Argoverse1Loader(SceneLoader[list[Path], Argoverse1LoaderOptions]):
    """Loader for Argoverse 1 forecasting trajectories."""

    @override
    def iter_sources_for(self, split: DatasetSplit) -> Iterable[DatasetSource[list[Path]]]:
        batch_size = self.loader_options.file_batch_size
        for batch_index, batch in enumerate(batched(self._split_files(split), batch_size)):
            yield DatasetSource(identifier=batch_index * batch_size, payload=list(batch))

    @override
    def load_source(self, source: DatasetSource[list[Path]]) -> Iterable[LoadedSourceFrame]:
        batch_lf = (
            pl
            .scan_csv(source.payload, include_file_paths="file_id", schema=_SCHEMA)
            .with_columns(
                pl
                .when(pl.col("OBJECT_TYPE") == "AV")
                .then(AgentCategory.CAR)
                .otherwise(AgentCategory.UNKNOWN)
                .alias("agent_category"),
                pl
                .col("TRACK_ID")
                .rank(method="dense")
                .over("file_id")
                .sub(1)
                .cast(pl.Int64)
                .alias("id"),
                pl
                .col("TIMESTAMP")
                .rank(method="dense")
                .over("file_id")
                .sub(1)
                .cast(pl.Int64)
                .alias("frame"),
                pl.col("file_id").cast(pl.Categorical).to_physical(),
            )
            .drop("TRACK_ID", "TIMESTAMP")
            .rename({"X": "x", "Y": "y", "CITY_NAME": "map"})
        )

        for _, group in batch_lf.collect().group_by(["file_id"], maintain_order=True):
            ego_vehicle_id = int(
                group
                .filter(pl.col("agent_category") == AgentCategory.CAR)
                .select(pl.col("id").first())
                .item(),
            )
            yield LoadedSourceFrame(
                frame=group.drop("file_id", "OBJECT_TYPE").lazy(),
                map_reference=MapReference(map_key=str(group["map"].first())),
                ego_agent_id=ego_vehicle_id,
            )

    @override
    def count_sources_for(self, split: DatasetSplit) -> int | None:
        return len(range(0, len(self._split_files(split)), self.loader_options.file_batch_size))

    @classmethod
    @override
    def native_trajectory_schema(cls) -> TrajectorySchema:
        return POSITIONS_ONLY

    def _split_files(self, split: DatasetSplit) -> list[Path]:
        data_dir = self.root / _SPLIT_DIRS[split]
        return sorted(data_dir.glob("*.csv")) if data_dir.is_dir() else []


_SCHEMA: pl.Schema = pl.Schema({
    "TIMESTAMP": pl.Float64,
    "TRACK_ID": pl.String,
    "OBJECT_TYPE": pl.Categorical(pl.Categories("AV", "OTHERS")),
    "X": pl.Float64,
    "Y": pl.Float64,
    "CITY_NAME": pl.String,
})
