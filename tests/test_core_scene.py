from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from prejectory.core import AgentCategory
from prejectory.core.errors import TrajectorySchemaError
from prejectory.core.maps import MapGraph
from prejectory.core.scene import (
    CANONICAL,
    POSITIONS_ONLY,
    POSITIONS_YAW,
    Scene,
    TrajectoryField,
    TrajectorySchema,
)


def test_schema_definition_normalizes_order() -> None:
    schema = TrajectorySchema.define(
        "custom",
        fields=(
            TrajectoryField.Y,
            TrajectoryField.FRAME,
            TrajectoryField.ID,
            TrajectoryField.X,
            TrajectoryField.VY,
            TrajectoryField.VX,
            TrajectoryField.AGENT_CATEGORY,
        ),
    )

    assert schema.semantic_fields() == ("frame", "id", "x", "y", "vx", "vy", "agent_category")
    assert schema.feature_columns() == ("x", "y", "vx", "vy")


def test_schema_rejects_missing_base_fields() -> None:
    with pytest.raises(TrajectorySchemaError, match="base fields"):
        _ = TrajectorySchema.define(
            "invalid",
            fields=(TrajectoryField.FRAME, TrajectoryField.ID, TrajectoryField.X),
        )


def test_as_schema_derives_kinematics() -> None:
    scene = Scene.create(
        frame=pl.DataFrame({
            "frame": [0, 1, 2],
            "id": [1, 1, 1],
            "x": [0.0, 1.0, 2.0],
            "y": [0.0, 0.0, 0.0],
            "agent_category": [AgentCategory.CAR] * 3,
        }),
        scene_number=1,
        horizon_frames=3,
        schema=POSITIONS_ONLY,
        sample_time=1.0,
    )
    converted = scene.as_schema(CANONICAL)
    assert converted.schema == CANONICAL
    np.testing.assert_allclose(converted.frame["vx"].to_numpy(), np.array([1.0, 1.0, 1.0]))
    np.testing.assert_allclose(converted.frame["ax"].to_numpy(), np.array([0.0, 0.0, 0.0]))


def test_as_schema_requires_sample_time() -> None:
    scene = Scene.create(
        frame=pl.DataFrame({
            "frame": [0, 1, 2],
            "id": [1, 1, 1],
            "x": [0.0, 1.0, 2.0],
            "y": [0.0, 0.0, 0.0],
            "agent_category": [AgentCategory.CAR] * 3,
        }),
        scene_number=1,
        horizon_frames=3,
        schema=POSITIONS_ONLY,
        sample_time=None,
    )

    with pytest.raises(TrajectorySchemaError, match="No derivation plan"):
        _ = scene.as_schema(CANONICAL)

    yaw_only = scene.as_schema(POSITIONS_YAW)
    assert yaw_only.schema == POSITIONS_YAW


def test_scene_rejects_missing_schema_column() -> None:
    frame = pl.DataFrame({
        "frame": [0],
        "id": [1],
        "x": [0.0],
        "agent_category": [AgentCategory.CAR],
    })

    with pytest.raises(TrajectorySchemaError, match="Missing fields"):
        _ = Scene.create(frame, 0, horizon_frames=1, schema=POSITIONS_ONLY)


def test_scene_rejects_duplicate_agent_frames() -> None:
    frame = pl.DataFrame({
        "frame": [0, 0],
        "id": [1, 1],
        "x": [0.0, 1.0],
        "y": [0.0, 0.0],
        "agent_category": [AgentCategory.CAR, AgentCategory.CAR],
    })

    with pytest.raises(ValueError, match="duplicate observations"):
        _ = Scene.create(frame, 0, horizon_frames=1, schema=POSITIONS_ONLY)


def test_map_graph_rejects_out_of_bounds_edges() -> None:
    with pytest.raises(ValueError, match="outside the graph"):
        _ = MapGraph(
            node_positions=np.array([[0.0, 0.0]], dtype=np.float64),
            edge_indices=np.array([[0], [1]], dtype=np.int32),
        )
