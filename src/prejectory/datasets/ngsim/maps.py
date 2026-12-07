"""Lane-graph builder for the NGSIM highway datasets."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import numpy as np
import polars as pl
from scipy.interpolate import UnivariateSpline

from prejectory.core.categories import EdgeType
from prejectory.processing.maps import FeatureMapBuilder, PathFeature

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

_FEET_TO_METRES = 0.3048
_BIN_SIZE = 10.0
"""Bin length along the road (`y`, metres) for lane centre estimation."""
_SMOOTHING = 3.0
"""`UnivariateSpline` smoothing factor applied to each lane centre line."""


class NGSimLaneMapBuilder(FeatureMapBuilder):
    """Derive a lane graph from the NGSIM trajectory files below `root`.

    The road runs along `y`. Lane centres are the median `x` per lane in `y` bins, smoothed
    with a spline. Borders between adjacent lanes lie halfway between their centres; the two
    outer borders are offset from the outermost lane centres by the mean half lane width.

    Parameters
    ----------
    root
        Directory searched recursively for `trajectories*.csv` files.
    lane_ids
        `Lane_ID` values ordered across the road; adjacent entries are adjacent lanes. Other
        lane ids in the data raise an error.

    """

    def __init__(self, root: Path, lane_ids: Sequence[int]) -> None:
        self._files: list[Path] = list(root.rglob("trajectories*.csv"))
        self._lane_index: dict[int, int] = {lane_id: i for i, lane_id in enumerate(lane_ids)}

    @override
    def iter_features(self) -> Iterable[PathFeature]:
        data = (
            pl
            .scan_csv(source=self._files)
            .select(
                pl.col("Local_X").mul(_FEET_TO_METRES).alias("x"),
                pl.col("Local_Y").mul(_FEET_TO_METRES).alias("y"),
                pl.col("Lane_ID").alias("lane_id"),
            )
            .with_columns(pl.col("lane_id").replace_strict(self._lane_index))
        )
        # Joins and grouped maps do not preserve row order, so sort explicitly wherever
        # order matters: points along each border must follow `y`.
        centers = _smooth_lane_centers(_lane_centers(data)).sort(["lane_id", "y_bin"]).lazy()
        borders = _inner_borders(centers).sort(["left_lane", "y_bin"])
        for _, group in borders.collect().group_by(
            ["left_lane", "right_lane"], maintain_order=True
        ):
            yield PathFeature(points=_points(group), edge_types=EdgeType.LINE_THICK_DASHED)
        outer = _outer_borders(centers, borders).sort(["border_type", "y_bin"]).collect()
        for _, group in outer.group_by("border_type", maintain_order=True):
            yield PathFeature(points=_points(group), edge_types=EdgeType.CURB)


def _points(border: pl.DataFrame) -> tuple[tuple[float, float], ...]:
    return tuple(zip(border["border_x"].to_list(), border["y_bin"].to_list(), strict=True))


def _lane_centers(data: pl.LazyFrame) -> pl.LazyFrame:
    return (
        data
        .with_columns((pl.col("y") // _BIN_SIZE * _BIN_SIZE).alias("y_bin"))
        .group_by(["lane_id", "y_bin"])
        .agg(pl.col("x").median().alias("x_center"))
        .sort(["lane_id", "y_bin"])
    )


def _smooth_lane_centers(centers: pl.LazyFrame) -> pl.DataFrame:
    def smooth(lane: pl.DataFrame) -> pl.DataFrame:
        unique_lane = lane.unique(subset=["y_bin"]).sort("y_bin")
        if len(unique_lane) < 4:
            return lane
        spline = UnivariateSpline(
            unique_lane["y_bin"].to_numpy(),
            unique_lane["x_center"].to_numpy(),
            s=_SMOOTHING,
        )
        smoothed = np.asarray(spline(lane["y_bin"].to_numpy()), dtype=np.float64)
        return lane.with_columns(pl.Series("x_center", smoothed))

    return centers.collect().group_by("lane_id").map_groups(smooth)


def _inner_borders(centers: pl.LazyFrame) -> pl.LazyFrame:
    return (
        centers
        .with_columns((pl.col("lane_id") + 1).alias("next_lane_id"))
        .join(
            centers,
            left_on=["next_lane_id", "y_bin"],
            right_on=["lane_id", "y_bin"],
            suffix="_right",
        )
        .select([
            "y_bin",
            pl.col("lane_id").alias("left_lane"),
            pl.col("next_lane_id").alias("right_lane"),
            ((pl.col("x_center") + pl.col("x_center_right")) / 2.0).alias("border_x"),
        ])
    )


def _outer_borders(centers: pl.LazyFrame, borders: pl.LazyFrame) -> pl.LazyFrame:
    avg_half_width = (
        borders
        .join(centers, left_on=["left_lane", "y_bin"], right_on=["lane_id", "y_bin"])
        .select((pl.col("border_x") - pl.col("x_center")).abs())
        .collect()
        .to_series()
        .mean()
    )
    is_left = pl.col("lane_id") == pl.col("lane_id").min()
    return centers.filter(is_left | (pl.col("lane_id") == pl.col("lane_id").max())).select([
        "y_bin",
        pl
        .when(is_left)
        .then(pl.lit("left_outer"))
        .otherwise(pl.lit("right_outer"))
        .alias("border_type"),
        pl
        .when(is_left)
        .then(pl.col("x_center") - avg_half_width)
        .otherwise(pl.col("x_center") + avg_half_width)
        .alias("border_x"),
    ])
