from __future__ import annotations

import math
from collections import Counter
from typing import TYPE_CHECKING, override

import numpy as np
import polars as pl
import pytest
from scipy.spatial import cKDTree

from prejectory.config.models import (
    LaneChangeConfig,
    MapEdgeTypeRules,
    ScenesConfig,
    ScreeningConfig,
    WindowConfig,
)
from prejectory.core import AgentCategory, EdgeType
from prejectory.core.functional.resample import ResampleSpec, resample
from prejectory.core.maps import MapGraph
from prejectory.processing.loading.assigner import StatelessWeightedAssigner
from prejectory.processing.maps import (
    FeatureMapBuilder,
    PathFeature,
    PointFeature,
    apply_edge_type_config,
    removed_edge_types,
)
from prejectory.processing.models import TrajectoryPipelinePlan
from prejectory.processing.screening import (
    AgentCategorySelector,
    PassingRequirement,
    ScreeningRuleSet,
    Tolerance,
    agent,
    cleanup,
    scene,
)
from prejectory.processing.screening.screen import screen_data
from prejectory.processing.trajectory import build_trajectory_processing_stages

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from prejectory.processing.maps import MapFeature


def _screen_scene(
    df: pl.DataFrame,
    rules: ScreeningRuleSet | None,
    *,
    scene_group_by: str | Sequence[str] | None = None,
) -> pl.DataFrame:
    if rules is None:
        return df

    if scene_group_by is None:
        result = screen_data(df, rules)
        return result.frame if result.passes_scene else df.clear()

    group_columns = [scene_group_by] if isinstance(scene_group_by, str) else list(scene_group_by)
    groups = df.partition_by(group_columns, maintain_order=True, as_dict=False)
    kept = [result.frame for group in groups if (result := screen_data(group, rules)).passes_scene]
    return pl.concat(kept) if kept else df.clear()


def test_exclude_categories_removes_matches() -> None:
    df = pl.DataFrame({
        "scene": [1, 1, 1],
        "id": [1, 2, 3],
        "frame": [0, 0, 0],
        "agent_category": [AgentCategory.CAR, AgentCategory.UNIMPORTANT, AgentCategory.BUS],
    })
    rules = ScreeningRuleSet.define(
        cleanup_rules=[cleanup.ExcludeCategories.define(categories=[AgentCategory.UNIMPORTANT])],
    )

    screened = _screen_scene(
        df,
        rules,
        scene_group_by="scene",
    )

    assert screened["id"].to_list() == [1, 3]


def test_cleanup_stats_capture_removed_rows_and_agents() -> None:
    df = pl.DataFrame({
        "scene": [1, 1, 1, 1, 1, 1],
        "id": [1, 1, 1, 2, 2, 2],
        "frame": [0, 1, 2, 0, 1, 2],
        "agent_category": [
            AgentCategory.CAR,
            AgentCategory.CAR,
            AgentCategory.CAR,
            AgentCategory.UNIMPORTANT,
            AgentCategory.UNIMPORTANT,
            AgentCategory.UNIMPORTANT,
        ],
    })
    rules = ScreeningRuleSet.define(
        cleanup_rules=[cleanup.ExcludeCategories.define(categories=[AgentCategory.UNIMPORTANT])],
    )

    result = screen_data(df, rules)
    cleanup_stats = result.cleanup

    assert cleanup_stats is not None
    assert cleanup_stats.rows_before == 6
    assert cleanup_stats.rows_after == 3
    assert cleanup_stats.rows_removed == 3
    assert cleanup_stats.agents_before == 2
    assert cleanup_stats.agents_after == 1
    assert cleanup_stats.agents_removed == 1
    assert result.frame["id"].to_list() == [1, 1, 1]


def test_screening_result_carries_cleanup_metadata_without_internal_columns() -> None:
    df = pl.DataFrame({
        "id": [1, 1, 1, 2, 2, 2],
        "frame": [0, 1, 2, 0, 1, 2],
        "agent_category": [
            AgentCategory.CAR,
            AgentCategory.CAR,
            AgentCategory.CAR,
            AgentCategory.UNIMPORTANT,
            AgentCategory.UNIMPORTANT,
            AgentCategory.UNIMPORTANT,
        ],
    })
    rules = ScreeningRuleSet.define(
        cleanup_rules=[cleanup.ExcludeCategories.define(categories=[AgentCategory.UNIMPORTANT])],
    )

    result = screen_data(df, rules)

    assert result.passes_scene
    assert result.cleanup is not None
    assert result.cleanup.rows_before == 6
    assert result.cleanup.rows_removed == 3
    assert result.cleanup.agents_before == 2
    assert result.cleanup.agents_removed == 1
    assert not any(column.startswith("_cleanup") for column in result.frame.columns)
    assert not any(column.startswith("_screening") for column in result.frame.columns)


def test_tolerance_marks_failed_agents() -> None:
    df = pl.DataFrame({
        "scene": [1, 1, 1, 1, 1, 1, 1],
        "id": [1, 1, 1, 1, 2, 2, 2],
        "frame": [0, 1, 2, 3, 0, 1, 2],
    })

    strict = ScreeningRuleSet.define(
        scene_rules=[scene.AgentRange(minimum=1)],
        agent_rules=[agent.AgentMaxMissingFrames(maximum=0)],
    )
    tolerant = ScreeningRuleSet.define(
        scene_rules=[scene.AgentRange(minimum=1)],
        agent_rules=[
            agent.AgentMaxMissingFrames(maximum=0, tolerance=Tolerance(absolute=1, relative=0.5)),
        ],
    )

    strict_result = _screen_scene(df, strict, scene_group_by="scene")
    tolerant_result = _screen_scene(
        df,
        tolerant,
        scene_group_by="scene",
    )
    tolerant_metadata = screen_data(df, tolerant)

    assert strict_result.is_empty()
    assert len(tolerant_result) == len(df)
    assert tolerant_metadata.passes_scene
    assert tolerant_metadata.passed_agent_ids == frozenset({1})


def test_require_keeps_scene_with_enough_agents() -> None:
    df = pl.DataFrame({"scene": [1, 1, 1, 1, 1], "id": [1, 1, 2, 2, 3], "frame": [0, 1, 0, 1, 0]})
    rules = ScreeningRuleSet.define(
        agent_rules=[agent.MinObservations(minimum=2, require=PassingRequirement(absolute=2))],
    )

    result = _screen_scene(df, rules, scene_group_by="scene")
    metadata = screen_data(df, rules)

    assert len(result) == len(df)
    assert metadata.passes_scene
    assert metadata.passed_agent_ids == frozenset({1, 2})


def test_require_frames_marks_agents_using_scene_relative_frames() -> None:
    df = pl.DataFrame({
        "scene": [1, 1, 1, 1, 1, 1],
        "id": [1, 1, 1, 2, 2, 2],
        "frame": [0, 1, 2, 1, 2, 3],
    })
    rules = ScreeningRuleSet.define(
        agent_rules=[
            agent.AgentRequireFrames.define(frames={3}, require=PassingRequirement(absolute=1)),
        ],
    )

    result = _screen_scene(df, rules, scene_group_by="scene")
    metadata = screen_data(df, rules)

    assert len(result) == len(df)
    assert metadata.passes_scene
    assert metadata.passed_agent_ids == frozenset({2})


def test_require_frames_uses_pre_cleanup_scene_start() -> None:
    df = pl.DataFrame({"scene": [1, 1, 1, 1], "id": [1, 2, 2, 2], "frame": [0, 1, 2, 3]})
    rules = ScreeningRuleSet.define(
        cleanup_rules=[agent.MinObservations(minimum=2)],
        agent_rules=[
            agent.AgentRequireFrames.define(frames={3}, require=PassingRequirement(absolute=1)),
        ],
    )

    result = _screen_scene(df, rules, scene_group_by="scene")
    metadata = screen_data(df, rules)

    assert result["id"].unique().to_list() == [2]
    assert metadata.passes_scene
    assert metadata.passed_agent_ids == frozenset({2})


def test_require_relative_filters_scene() -> None:
    df = pl.DataFrame({"scene": [1, 1, 1, 1, 1], "id": [1, 1, 2, 2, 3], "frame": [0, 1, 0, 1, 0]})
    rules = ScreeningRuleSet.define(
        agent_rules=[agent.MinObservations(minimum=2, require=PassingRequirement(relative=0.75))],
    )

    result = _screen_scene(df, rules, scene_group_by="scene")

    assert result.is_empty()


def test_require_and_tolerance_both_apply() -> None:
    df = pl.DataFrame({
        "scene": [1, 1, 1, 1, 1, 1, 1, 1],
        "id": [1, 1, 2, 2, 3, 3, 4, 5],
        "frame": [0, 1, 0, 1, 0, 1, 0, 0],
    })
    rule = agent.MinObservations(
        minimum=2,
        require=PassingRequirement(absolute=3),
        tolerance=Tolerance(relative=0.25),
    )

    result = _screen_scene(
        df,
        ScreeningRuleSet.define(agent_rules=[rule]),
        scene_group_by="scene",
    )

    assert result.is_empty()


def test_require_fails_without_matches() -> None:
    df = pl.DataFrame({
        "scene": [1, 1],
        "id": [1, 1],
        "frame": [0, 1],
        "agent_category": [AgentCategory.CAR, AgentCategory.CAR],
    })
    rules = ScreeningRuleSet.define(
        agent_rules=[
            agent.MinObservations(
                minimum=2,
                selector=AgentCategorySelector.include(AgentCategory.PEDESTRIAN),
                require=PassingRequirement(absolute=1),
            ),
        ],
    )

    result = _screen_scene(
        df,
        rules,
        scene_group_by="scene",
    )

    assert result.is_empty()


def test_prune_by_rejects_agent_require() -> None:
    with pytest.raises(ValueError, match="require"):
        _ = cleanup.PruneByRule(
            agent_rule=agent.MinObservations(minimum=2, require=PassingRequirement(absolute=1)),
        )


def test_scene_agent_range_filters_scenes() -> None:
    df = pl.DataFrame({
        "scene": [1, 1, 2, 2, 2],
        "id": [10, 11, 20, 21, 22],
        "frame": [0, 0, 0, 0, 0],
    })

    rules = ScreeningRuleSet.define(scene_rules=[scene.AgentRange(minimum=2, maximum=2)])
    screened = _screen_scene(df, rules, scene_group_by="scene")

    assert screened["scene"].unique().to_list() == [1]


def test_screening_result_reports_scene_pass() -> None:
    df = pl.DataFrame({"id": [20, 21, 22], "frame": [0, 0, 0]})

    rules = ScreeningRuleSet.define(scene_rules=[scene.AgentRange(minimum=2, maximum=2)])
    result = screen_data(df, rules)

    assert not result.passes_scene


def test_agent_min_distance() -> None:
    df = pl.DataFrame({
        "id": [1, 1, 2, 2, 3, 3],
        "frame": [0, 1, 0, 1, 0, 1],
        "x": [0.0, 0.0, 10.0, 10.0, 0, 10.0],
        "y": [0.0, 0.0, 10.0, 10.0, 0, 10.0],
    })

    rules = ScreeningRuleSet.define(cleanup_rules=[agent.MinDistance(minimum=14)])
    screened = _screen_scene(df, rules)
    assert screened["id"].unique().to_list() == [3]

    rules = ScreeningRuleSet.define(
        agent_rules=[agent.MinDistance(minimum=14, tolerance=Tolerance(absolute=2))],
    )
    screened = _screen_scene(df, rules)
    assert screened["id"].unique().to_list() == [1, 2, 3]


def test_weighted_assigner_is_deterministic() -> None:
    assigner_a = StatelessWeightedAssigner(groups=["A", "B", "C"], weights=[0.5, 0.3, 0.2], seed=42)
    assigner_b = StatelessWeightedAssigner(groups=["A", "B", "C"], weights=[0.5, 0.3, 0.2], seed=42)

    values = list(range(200))
    assert [assigner_a.assign(v) for v in values] == [assigner_b.assign(v) for v in values]


def test_weighted_assigner_matches_weights() -> None:
    assigner = StatelessWeightedAssigner(groups=["A", "B", "C"], weights=[0.5, 0.3, 0.2], seed=100)

    counts = Counter(assigner.assign(v) for v in range(10_000))
    total = sum(counts.values())

    assert math.isclose(counts["A"] / total, 0.5, abs_tol=0.02)
    assert math.isclose(counts["B"] / total, 0.3, abs_tol=0.02)
    assert math.isclose(counts["C"] / total, 0.2, abs_tol=0.02)


def test_weighted_assigner_rejects_invalid_weights() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        _ = StatelessWeightedAssigner(groups=["A", "B"], weights=[1.0, -1.0], seed=0)

    with pytest.raises(ValueError, match="At least one weight"):
        _ = StatelessWeightedAssigner(groups=["A", "B"], weights=[0.0, 0.0], seed=0)


@pytest.mark.parametrize("start_frame", [0, 1, 2])
def test_downsampling_uses_relative_frame_origin(start_frame: int) -> None:
    frame = pl.DataFrame({
        "id": [1, 1, 1],
        "frame": [start_frame, start_frame + 1, start_frame + 2],
        "x": [0.0, 1.0, 2.0],
        "y": [0.0, 0.0, 0.0],
    })

    result = resample(frame, ResampleSpec(down=2), group_by="id")

    assert result["frame"].to_list() == [0, 1]
    assert result["x"].to_list() == [0.0, 2.0]


def test_downsampling_can_share_scene_time_origin_across_agents() -> None:
    frame = pl.DataFrame({
        "id": [1, 1, 1, 2, 2],
        "frame": [10, 11, 12, 11, 12],
        "x": [0.0, 1.0, 2.0, 10.0, 11.0],
        "y": [0.0] * 5,
    })

    result = resample(frame, ResampleSpec(down=2), group_by="id", time_origin_by=()).sort(
        "id",
        "frame",
    )

    assert result.filter(pl.col("id") == 1)["frame"].to_list() == [0, 1]
    assert result.filter(pl.col("id") == 2)["frame"].to_list() == [1]


def test_screening_skips_agent_rules_for_rejected_scenes() -> None:
    df = pl.DataFrame({
        "id": [1, 1, 2, 2],
        "frame": [0, 1, 0, 1],
        "x": [0.0, 5.0, 0.0, 0.0],
        "y": [0.0, 0.0, 0.0, 0.0],
    })
    rules = ScreeningRuleSet.define(
        scene_rules=[scene.AgentRange(minimum=3)],
        agent_rules=[agent.MinDistance(minimum=1.0)],
    )

    result = screen_data(df, rules)

    assert not result.passes_scene
    assert result.passed_agent_ids is None


@pytest.mark.parametrize(("agent_ids", "passes"), [([1], True), ([1, 2], False)])
def test_every_scene_rule_must_pass(*, agent_ids: list[int], passes: bool) -> None:
    df = pl.DataFrame({"id": agent_ids, "frame": [0] * len(agent_ids)})
    rules = ScreeningRuleSet.define(
        scene_rules=[
            scene.AgentRange(minimum=1, rule_id="at_least_one"),
            scene.AgentRange(maximum=1, rule_id="at_most_one"),
        ],
    )

    assert screen_data(df, rules).passes_scene is passes


def test_lane_change_candidates_dropped_before_screening_have_no_output() -> None:
    lane_changes = [
        (1, 60, AgentCategory.CAR),
        (2, 130, AgentCategory.TRUCK),  # Removed by cleanup, so only positive before it.
        (3, None, AgentCategory.CAR),
        (4, None, AgentCategory.CAR),
        (5, 100, AgentCategory.CAR),
    ]
    rows = [
        {
            "frame": frame,
            "id": agent_id,
            "x": float(frame),
            "y": 0.0,
            "agent_category": category,
            "lane_id": 1 if change_at is None or frame < change_at else 2,
        }
        for agent_id, change_at, category in lane_changes
        for frame in range(200)
    ]
    scenes = ScenesConfig(
        horizon_frames=40,
        sample_time=0.1,
        window=WindowConfig(step=10),
        lane_change=LaneChangeConfig(persist=5, negative_keep_every=4),
    )
    screening = ScreeningConfig(
        cleanup={"drop_trucks": cleanup.ExcludeCategories.define(AgentCategory.TRUCK)},
        scenes={"min_agents": scene.AgentRange(minimum=2)},
    )
    stages = build_trajectory_processing_stages(
        TrajectoryPipelinePlan(scenes=scenes, screening=screening)
    )

    dropped = kept = 0
    for candidate in stages.iter_prescreen_frames(pl.DataFrame(rows)):
        screened = stages.screen(candidate)
        outputs = list(stages.iter_output_frames(screened.frame)) if screened.passes_scene else []
        if stages.drops_before_screening(candidate):
            dropped += 1
            assert outputs == []
        else:
            kept += len(outputs)

    assert dropped > 0
    assert kept > 0


class _FeatureList(FeatureMapBuilder):
    def __init__(self, features: Sequence[MapFeature]) -> None:
        self._features = features

    @override
    def iter_features(self) -> Iterable[MapFeature]:
        return self._features


_MAP_FEATURES: tuple[MapFeature, ...] = (
    PointFeature(point=(-5.0, -5.0)),
    PathFeature(points=((0.0, 0.0), (10.0, 0.0), (10.0, 0.4)), edge_types=EdgeType.VIRTUAL),
    PathFeature(points=((0.0, 2.0), (12.0, 2.0)), edge_types=EdgeType.LINE_THIN_DOUBLE),
    PathFeature(
        points=((0.0, 4.0), (6.0, 4.0), (12.0, 4.0)),
        edge_types=(EdgeType.VIRTUAL, EdgeType.LINE_THIN),
    ),
    PathFeature(
        points=((0.0, 6.0), (3.0, 6.0), (3.0, 9.0)),
        edge_types=EdgeType.VIRTUAL,
        closed=True,
    ),
    PathFeature(points=((1.0, 1.0),), edge_types=EdgeType.VIRTUAL),
    PathFeature(points=((0.0, 8.0), (7.0, 8.0)), edge_types=EdgeType.ROAD_BORDER),
)


@pytest.mark.parametrize(
    ("features", "rules"),
    [
        (
            _MAP_FEATURES,
            MapEdgeTypeRules(
                exclude=frozenset({EdgeType.VIRTUAL}),
                remap={EdgeType.LINE_THIN_DOUBLE: EdgeType.LINE_THIN},
            ),
        ),
        (
            _MAP_FEATURES,
            MapEdgeTypeRules(include=frozenset({EdgeType.LINE_THIN, EdgeType.ROAD_BORDER})),
        ),
        (_MAP_FEATURES, MapEdgeTypeRules(remap={EdgeType.LINE_THIN_DOUBLE: EdgeType.LINE_THIN})),
        (_MAP_FEATURES, MapEdgeTypeRules(include=frozenset({EdgeType.PEDESTRIAN_MARKING}))),
        (_MAP_FEATURES[:2], MapEdgeTypeRules(exclude=frozenset({EdgeType.VIRTUAL}))),
    ],
)
def test_skipping_removed_edge_types_matches_filtering_after_compile(
    features: tuple[MapFeature, ...], rules: MapEdgeTypeRules
) -> None:
    builder = _FeatureList(features)
    expected = apply_edge_type_config(
        builder.build(min_distance=0.5, interpolation_distance=2.5), rules
    )
    actual = apply_edge_type_config(
        builder.build(
            min_distance=0.5,
            interpolation_distance=2.5,
            skip_edge_types=removed_edge_types(rules),
        ),
        rules,
    )

    np.testing.assert_array_equal(actual.node_positions, expected.node_positions)
    np.testing.assert_array_equal(actual.edge_indices, expected.edge_indices)
    np.testing.assert_array_equal(actual.edge_types, expected.edge_types)
    assert actual.edge_types.dtype == expected.edge_types.dtype


def test_trajectory_buffer_matches_full_tree_search() -> None:
    rng = np.random.default_rng(0)
    positions = rng.uniform(-20.0, 20.0, size=(50, 2))
    radius = 5.0
    # Random nodes over a much larger area, plus nodes exactly `radius` away.
    boundary = positions[:4] + np.array([
        [radius, 0.0],
        [-radius, 0.0],
        [0.0, radius],
        [0.0, -radius],
    ])
    nodes = np.vstack([rng.uniform(-200.0, 200.0, size=(5000, 2)), boundary])
    edges = np.vstack([np.arange(len(nodes) - 1), np.arange(1, len(nodes))]).astype(np.int32)
    graph = MapGraph(node_positions=nodes, edge_indices=edges)

    expected_mask = np.zeros(len(nodes), dtype=bool)
    for indices in cKDTree(nodes).query_ball_point(positions, r=radius):
        expected_mask[indices] = True
    expected = graph._subgraph_from_mask(expected_mask)  # ruff: ignore[private-member-access]
    actual = graph.extract_trajectory_buffer(positions, radius)

    assert expected_mask[-4:].all()
    np.testing.assert_array_equal(actual.node_positions, expected.node_positions)
    np.testing.assert_array_equal(actual.edge_indices, expected.edge_indices)
    np.testing.assert_array_equal(actual.edge_types, expected.edge_types)
