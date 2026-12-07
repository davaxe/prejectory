"""Backend-independent encoding helpers for scene records."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from prejectory.core.scene.schema import get_trajectory_schema
from prejectory.datasets.registry import dataset_id_for_name
from prejectory.io.records import PredictionBounds, SceneRecord

if TYPE_CHECKING:
    from collections.abc import Callable

    from prejectory.config.models import OutputConfig
    from prejectory.core.scene import Scene, TrajectorySchema


type FloatDType = type[np.float32 | np.float64]


def encode_scene_record(
    scene: Scene,
    *,
    dtype: FloatDType,
    recenter_position: bool = True,
    trajectory_schema: TrajectorySchema | None = None,
    prediction_bounds: PredictionBounds | None = None,
) -> SceneRecord:
    """Encode one scene into the canonical full-horizon `SceneRecord`."""
    if trajectory_schema is not None:
        scene = scene.as_schema(trajectory_schema)

    data = scene.frame
    feature_columns = scene.schema.feature_columns()
    time_steps = scene.horizon_frames
    start_frame = data["frame"].min()
    unique_ids: list[int] = data["id"].unique().to_list()
    sorted_ids = sorted(unique_ids)
    num_agents = len(unique_ids)
    id_to_idx_map = {uid: i for i, uid in enumerate(sorted_ids)}
    df_indexed = data.with_columns([
        (pl.col("frame") - start_frame).alias("col_idx"),
        pl.col("id").replace_strict(id_to_idx_map).alias("row_idx"),
    ])

    if recenter_position:
        mean_x = data["x"].mean()
        mean_y = data["y"].mean()
        offset = np.array([mean_x, mean_y], dtype=np.float64)
    else:
        offset = np.zeros((2,), dtype=np.float64)

    row_indices = df_indexed["row_idx"].to_numpy()
    col_indices = df_indexed["col_idx"].to_numpy()

    features = np.zeros((num_agents, time_steps, len(feature_columns)), dtype=dtype)
    mask = np.zeros((num_agents, time_steps), dtype=bool)

    for feature_idx, column in enumerate(feature_columns):
        values = df_indexed[column].to_numpy(writable=column in {"x", "y"})
        if column == "x":
            values -= offset[0]
        elif column == "y":
            values -= offset[1]
        features[row_indices, col_indices, feature_idx] = values.astype(dtype, copy=False)

    mask[row_indices, col_indices] = True
    type_df = df_indexed.unique(subset="row_idx", keep="first").sort("row_idx")

    agent_types = type_df["agent_category"].to_numpy().astype(np.int32)

    screened_agent_mask = np.ones((num_agents,), dtype=bool)
    if scene.passed_agent_ids is not None:
        screened_agent_mask = np.array(
            [agent_id in scene.passed_agent_ids for agent_id in sorted_ids],
            dtype=bool,
        )

    graph = scene.resolve_map()
    if graph is None:
        map_node_positions = np.empty((0, 2), dtype=dtype)
        map_edge_indices = np.empty((2, 0), dtype=np.int32)
        map_edge_types = np.empty((0,), dtype=np.int32)
    else:
        map_node_positions = (graph.node_positions - offset).astype(dtype, copy=False)
        map_edge_indices = np.ascontiguousarray(graph.edge_indices, dtype=np.int32)
        map_edge_types = graph.edge_types

    return SceneRecord(
        scene_number=scene.scene_number,
        position_offset=offset,
        agent_ids=np.asarray(sorted_ids, dtype=np.int64),
        agent_types=agent_types,
        screened_agent_mask=screened_agent_mask,
        features=features,
        valid_mask=mask,
        map_node_positions=map_node_positions,
        map_edge_indices=map_edge_indices,
        map_edge_types=map_edge_types,
        dataset_id=None if scene.dataset is None else dataset_id_for_name(scene.dataset),
        prediction_origin=(
            None if prediction_bounds is None else prediction_bounds.prediction_origin
        ),
        prediction_end=None if prediction_bounds is None else prediction_bounds.prediction_end,
        ego_agent_id=scene.ego_agent_id,
    )


def scene_encoder(
    config: OutputConfig,
    prediction_bounds: PredictionBounds | None,
) -> Callable[[Scene], SceneRecord]:
    """Return `encode_scene_record` bound to the settings of one output config."""
    return partial(
        encode_scene_record,
        dtype=np.float32 if config.precision == "float32" else np.float64,
        recenter_position=config.recenter_positions,
        trajectory_schema=get_trajectory_schema(config.trajectory_schema),
        prediction_bounds=prediction_bounds,
    )
