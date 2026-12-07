"""Map-graph builder for the Waymo Open Dataset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from prejectory.core.categories import EdgeType
from prejectory.datasets.waymo.protos import lean_map_pb2
from prejectory.processing.maps import (
    FeatureMapBuilder,
    MapProvider,
    MapReference,
    PathFeature,
    Point,
    PointFeature,
    extract_configured_map,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from prejectory.config import MapConfig
    from prejectory.core.maps import MapGraph
    from prejectory.core.scene.model import Scene


@dataclass(frozen=True, slots=True)
class WaymoEmbeddedMapProvider(MapProvider):
    config: MapConfig

    @override
    def resolve(self, scene: Scene, reference: MapReference) -> MapGraph | None:
        if reference.map_payload is None:
            return None

        map_data = lean_map_pb2.LeanMapContainer.FromString(reference.map_payload)
        map_graph = WaymoMapBuilder(map_data.map_features).build(
            min_distance=self.config.min_distance,
            interpolation_distance=self.config.interpolation_distance,
        )
        return extract_configured_map(map_graph, scene, self.config)


class WaymoMapBuilder(FeatureMapBuilder):
    """A builder for creating a graph representation of a Waymo scenario map."""

    def __init__(self, map_features: Iterable[lean_map_pb2.MapFeature]) -> None:
        self.map_features: Iterable[lean_map_pb2.MapFeature] = map_features

    @override
    def iter_features(self) -> Iterable[PathFeature | PointFeature]:
        # Features are emitted grouped by kind (in `_KIND_ORDER`); within a kind, a later
        # feature with an already-seen id replaces the earlier one in its original position.
        by_kind: dict[str, dict[int, lean_map_pb2.MapFeature]] = {kind: {} for kind in _KIND_ORDER}
        for feature in self.map_features:
            kind = feature.WhichOneof("feature_data")
            if kind is not None:
                by_kind[kind][feature.id] = feature

        for features in by_kind.values():
            for feature in features.values():
                yield _to_map_feature(feature)


def _to_map_feature(feature: lean_map_pb2.MapFeature) -> PathFeature | PointFeature:  # ruff: ignore[too-many-return-statements]
    match feature.WhichOneof("feature_data"):
        case "road_edge":
            return PathFeature(
                points=_xy(feature.road_edge.polyline),
                edge_types=_ROAD_EDGE_TYPE_TO_EDGE_TYPE[feature.road_edge.type],
            )
        case "road_line":
            return PathFeature(
                points=_xy(feature.road_line.polyline),
                edge_types=_ROAD_LINE_TYPE_TO_EDGE_TYPE[feature.road_line.type],
            )
        case "crosswalk":
            return PathFeature(
                points=_xy(feature.crosswalk.polygon),
                edge_types=EdgeType.PEDESTRIAN_MARKING,
                closed=True,
                min_distance=0.5,
            )
        case "driveway":
            return PathFeature(
                points=_xy(feature.driveway.polygon),
                edge_types=EdgeType.VIRTUAL,
                closed=True,
            )
        case "speed_bump":
            return PathFeature(
                points=_xy(feature.speed_bump.polygon),
                edge_types=EdgeType.REGULATORY,
                closed=True,
                min_distance=0.5,
            )
        case "lane":
            return PathFeature(points=_xy(feature.lane.polyline), edge_types=EdgeType.VIRTUAL)
        case "stop_sign":
            position = feature.stop_sign.position
            return PointFeature(point=(position.x, position.y))
        case kind:
            msg = f"Unsupported Waymo map feature kind: {kind}"
            raise ValueError(msg)


def _xy(points: Iterable[lean_map_pb2.MapPoint]) -> tuple[Point, ...]:
    return tuple((point.x, point.y) for point in points)


_KIND_ORDER = (
    "road_edge",
    "road_line",
    "crosswalk",
    "driveway",
    "speed_bump",
    "lane",
    "stop_sign",
)
"""Order in which feature kinds are emitted; it determines node/edge order in the graph."""

_ROAD_LINE_TYPE_TO_EDGE_TYPE: dict[int, EdgeType] = {
    lean_map_pb2.RoadLine.TYPE_UNKNOWN: EdgeType.VIRTUAL,
    lean_map_pb2.RoadLine.TYPE_BROKEN_SINGLE_WHITE: EdgeType.LINE_THIN_DASHED,
    lean_map_pb2.RoadLine.TYPE_SOLID_DOUBLE_WHITE: EdgeType.LINE_THIN_DOUBLE,
    lean_map_pb2.RoadLine.TYPE_SOLID_SINGLE_WHITE: EdgeType.LINE_THIN,
    lean_map_pb2.RoadLine.TYPE_BROKEN_SINGLE_YELLOW: EdgeType.LINE_THIN_DASHED,
    lean_map_pb2.RoadLine.TYPE_BROKEN_DOUBLE_YELLOW: EdgeType.LINE_THIN_DOUBLE_DASHED,
    lean_map_pb2.RoadLine.TYPE_SOLID_SINGLE_YELLOW: EdgeType.LINE_THIN,
    lean_map_pb2.RoadLine.TYPE_SOLID_DOUBLE_YELLOW: EdgeType.LINE_THIN_DOUBLE,
    lean_map_pb2.RoadLine.TYPE_PASSING_DOUBLE_YELLOW: EdgeType.LINE_THIN_DOUBLE,
}

_ROAD_EDGE_TYPE_TO_EDGE_TYPE: dict[int, EdgeType] = {
    lean_map_pb2.RoadEdge.TYPE_UNKNOWN: EdgeType.VIRTUAL,
    lean_map_pb2.RoadEdge.TYPE_ROAD_EDGE_BOUNDARY: EdgeType.ROAD_BORDER,
    lean_map_pb2.RoadEdge.TYPE_ROAD_EDGE_MEDIAN: EdgeType.GUARD_RAIL,
}
