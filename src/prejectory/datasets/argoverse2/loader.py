"""Loader implementation for the Argoverse 2 dataset."""

from __future__ import annotations

from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING, override

import polars as pl
from pydantic import Field

from prejectory.core.categories import AgentCategory, DatasetSplit
from prejectory.core.scene import POSITIONS_VELOCITY_YAW
from prejectory.datasets.shared.files import sorted_files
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
    from prejectory.processing.maps import MapProvider
    from prejectory.processing.models import LoaderPlan


_OBJECT_TYPE_TO_CATEGORY: dict[str, AgentCategory] = {
    "static": AgentCategory.STATIC_OBJECT,
    "riderless_bicycle": AgentCategory.STATIC_OBJECT,
    "construction": AgentCategory.STATIC_OBJECT,
    "vehicle": AgentCategory.CAR,
    "motorcyclist": AgentCategory.MOTORCYCLE,
    "cyclist": AgentCategory.BICYCLE,
    "bus": AgentCategory.BUS,
    "pedestrian": AgentCategory.PEDESTRIAN,
    "background": AgentCategory.UNIMPORTANT,
    "unknown": AgentCategory.UNKNOWN,
}


class Argoverse2LoaderOptions(LoaderOptionsModel):
    """Dataset-owned config for the Argoverse 2 loader."""

    file_batch_size: int = Field(default=100, ge=1)


class Argoverse2Loader(SceneLoader[list[Path], Argoverse2LoaderOptions]):
    """Loader for Argoverse 2 trajectory data stored in Parquet files."""

    def __init__(
        self,
        *,
        data_root: Path | str,
        request: LoaderPlan,
        map_provider: MapProvider | None = None,
    ) -> None:
        super().__init__(data_root=data_root, request=request, map_provider=map_provider)
        # Listing a split visits every scenario directory (about 200k in train),
        # and both counting and iterating sources need the listing.
        self._split_file_cache: dict[DatasetSplit, list[str]] = {}

    @override
    def __getstate__(self) -> dict[str, object]:
        """Return the pickled state without the file listing; workers only load sources."""
        state = self.__dict__.copy()
        state["_split_file_cache"] = {}
        return state

    @override
    def iter_sources_for(self, split: DatasetSplit) -> Iterable[DatasetSource[list[Path]]]:
        batch_size = self.loader_options.file_batch_size
        for batch_index, batch in enumerate(batched(self._split_files(split), batch_size)):
            yield DatasetSource(
                identifier=batch_index * batch_size, payload=[Path(file) for file in batch]
            )

    @override
    def load_source(self, source: DatasetSource[list[Path]]) -> Iterable[LoadedSourceFrame]:
        # Compare paths as `Path`s: polars reports file paths with forward slashes,
        # which differ from `str(Path)` on Windows.
        file_to_map: dict[Path, str] = {}
        for pq in source.payload:
            json_candidates = list(pq.parent.glob("*.json"))
            if json_candidates:
                file_to_map[Path(pq)] = str(json_candidates[0])

        batch_lf = pl.scan_parquet(
            source.payload,
            include_file_paths="file_id",
            schema=_SCHEMA,
            extra_columns="ignore",
            cast_options=pl.ScanCastOptions(integer_cast="allow-float"),
        ).select(
            pl.col("file_id"),
            pl
            .col("object_type")
            .replace_strict(_OBJECT_TYPE_TO_CATEGORY, return_dtype=pl.Int32)
            .alias("agent_category"),
            pl.col("track_id").str.replace("AV", "0").cast(pl.Int32).alias("id"),
            pl.col("timestep").alias("frame").cast(pl.Int64),
            pl.col("position_x").alias("x"),
            pl.col("position_y").alias("y"),
            pl.col("velocity_x").alias("vx"),
            pl.col("velocity_y").alias("vy"),
            pl.col("heading").alias("yaw"),
        )

        for (file_id,), group in batch_lf.collect().group_by(["file_id"], maintain_order=True):
            yield LoadedSourceFrame(
                frame=group.lazy().drop("file_id"),
                map_reference=MapReference(map_key=file_to_map.get(Path(str(file_id)))),
                ego_agent_id=0,
            )

    @override
    def count_sources_for(self, split: DatasetSplit) -> int | None:
        return len(range(0, len(self._split_files(split)), self.loader_options.file_batch_size))

    @classmethod
    @override
    def native_trajectory_schema(cls) -> TrajectorySchema:
        return POSITIONS_VELOCITY_YAW

    def _split_files(self, split: DatasetSplit) -> list[str]:
        """Return the sorted Parquet files one directory below the split directory."""
        if split not in self._split_file_cache:
            self._split_file_cache[split] = sorted_files(
                self.root / split.value, ".parquet", in_subdirectories=True
            )
        return self._split_file_cache[split]


_SCHEMA: pl.Schema = pl.Schema({
    "object_type": pl.Utf8,
    "track_id": pl.Utf8,
    "timestep": pl.Float64,
    "position_x": pl.Float64,
    "position_y": pl.Float64,
    "velocity_x": pl.Float64,
    "velocity_y": pl.Float64,
    "heading": pl.Float64,
})
