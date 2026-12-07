from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, override

from prejectory.core.categories import EdgeType
from prejectory.processing.maps import FeatureMapBuilder, PathFeature, Point

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path


_BOUNDARY_TO_EDGE_TYPE: dict[str, EdgeType] = {
    "NONE": EdgeType.VIRTUAL,
    "UNKNOWN": EdgeType.VIRTUAL,
    "SOLID_WHITE": EdgeType.LINE_THIN,
    "SOLID_YELLOW": EdgeType.LINE_THIN,
    "DOUBLE_SOLID_WHITE": EdgeType.LINE_THIN_DOUBLE,
    "DOUBLE_SOLID_YELLOW": EdgeType.LINE_THIN_DOUBLE,
    "DASHED_WHITE": EdgeType.LINE_THIN_DASHED,
    "DASHED_YELLOW": EdgeType.LINE_THIN_DASHED,
    "DOUBLE_DASH_WHITE": EdgeType.LINE_THIN_DOUBLE_DASHED,
    "DOUBLE_DASH_YELLOW": EdgeType.LINE_THIN_DOUBLE_DASHED,
    "DASH_SOLID_WHITE": EdgeType.LINE_THIN_DASHED,
    "DASH_SOLID_YELLOW": EdgeType.LINE_THIN_DASHED,
    "SOLID_DASH_WHITE": EdgeType.LINE_THIN_DASHED,
    "SOLID_DASH_YELLOW": EdgeType.LINE_THIN_DASHED,
    "SOLID_BLUE": EdgeType.LINE_THICK,
}
"""Edge type for each Argoverse 2 lane mark type."""


class Argoverse2MapBuilder(FeatureMapBuilder):
    """A builder for creating a graph representation of an Argoverse 2 map.

    Parameters
    ----------
    map_data : dict[str, Any]
        Parsed contents of an Argoverse 2 JSON map file.
    """

    def __init__(self, map_data: dict[str, Any]) -> None:
        self._map_data: dict[str, Any] = map_data

    @classmethod
    def from_json_file(cls, json_file: Path) -> Argoverse2MapBuilder:
        """Create a map builder from an Argoverse 2 JSON file."""
        with json_file.open(encoding="utf-8") as file:
            return cls(json.load(file))

    @override
    def iter_features(self) -> Iterable[PathFeature]:
        """Yield map features from pedestrian crossings and lane boundaries."""
        crossings: dict[str, dict[str, Any]] = self._map_data.get("pedestrian_crossings", {})
        for crossing in crossings.values():
            for edge_key in ("edge1", "edge2"):
                yield PathFeature(
                    points=_points(crossing[edge_key]),
                    edge_types=EdgeType.PEDESTRIAN_MARKING,
                )

        segments: dict[str, dict[str, Any]] = self._map_data.get("lane_segments", {})
        for segment in segments.values():
            for side in ("left", "right"):
                if f"{side}_lane_boundary" in segment:
                    yield PathFeature(
                        points=_points(segment[f"{side}_lane_boundary"]),
                        edge_types=_BOUNDARY_TO_EDGE_TYPE[segment[f"{side}_lane_mark_type"]],
                    )


def _points(nodes: list[dict[str, Any]]) -> tuple[Point, ...]:
    return tuple((node["x"], node["y"]) for node in nodes)
