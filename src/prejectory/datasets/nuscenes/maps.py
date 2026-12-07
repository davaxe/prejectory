"""Map-graph builder for nuScenes map-expansion files.

Reads the JSON map files of the nuScenes map expansion (schema version 1.3) and emits the
map elements that make up the prejectory map graph: road and lane dividers, walkways,
pedestrian crossings, traffic lights, stop lines, lane boundaries and carpark areas.

Only the record fields consumed by the graph conversion are parsed. Records whose consumed
fields have the wrong JSON type are skipped, while unknown enum values (segment or stop-line
types) and dangling references raise a `KeyError`.

For details on the map structure, see:
https://www.nuscenes.org/nuscenes?tutorial=maps
"""

from __future__ import annotations

import json
import operator
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar, Self, override

from prejectory.core.categories import EdgeType
from prejectory.processing.maps import FeatureMapBuilder, PathFeature, Point

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from pathlib import Path

type _Segments = list[tuple[str, EdgeType]]
"""Lane-divider segments as `(node token, edge type of the segment starting there)`."""

_SEGMENT_EDGE_TYPES: dict[str, EdgeType] = {
    "NIL": EdgeType.VIRTUAL,
    "DOUBLE_DASHED_WHITE": EdgeType.LINE_THIN_DOUBLE_DASHED,
    "SINGLE_SOLID_WHITE": EdgeType.LINE_THIN,
    "SINGLE_SOLID_YELLOW": EdgeType.LINE_THIN,
    "SINGLE_ZIGZAG_WHITE": EdgeType.REGULATORY,
    "DOUBLE_SOLID_WHITE": EdgeType.LINE_THIN_DOUBLE,
}
"""Edge type per nuScenes lane-divider `segment_type`; unknown types raise `KeyError`."""

_STOP_LINE_TYPE_KEPT: dict[str, bool] = {
    "TURN_STOP": False,
    "STOP_SIGN": True,
    "PED_CROSSING": False,  # pedestrian-crossing stop lines only clutter the graph
    "TRAFFIC_LIGHT": True,
    "YIELD": True,
}
"""Whether stop lines of each nuScenes `stop_line_type` are kept; unknown types raise."""


@dataclass(frozen=True, slots=True)
class _Lane:
    polygon: str
    left: _Segments
    right: _Segments


@dataclass(frozen=True, slots=True)
class _StopLine:
    polygon: str
    keep: bool


def _parse_table[T](
    records: Iterable[Any],
    parse: Callable[[dict[str, Any]], T],
) -> dict[str, T]:
    """Parse map records into a dict keyed by `str(token)`.

    Records raising `ValueError` or `TypeError` (malformed JSON types) are skipped. A
    duplicate token replaces the earlier record's value but keeps its position.
    """
    table: dict[str, T] = {}
    for record in records:
        try:
            token = str(record["token"])
            table[token] = parse(record)
        except (ValueError, TypeError):
            continue
    return table


def _parse_segments(segments: Iterable[dict[str, Any]]) -> _Segments:
    return [(str(s["node_token"]), _SEGMENT_EDGE_TYPES[s["segment_type"]]) for s in segments]


def _parse_lane(record: dict[str, Any]) -> _Lane:
    return _Lane(
        polygon=str(record["polygon_token"]),
        left=_parse_segments(record.get("left_lane_divider_segments", [])),
        right=_parse_segments(record.get("right_lane_divider_segments", [])),
    )


def _parse_stop_line(record: dict[str, Any]) -> _StopLine:
    polygon = str(record["polygon_token"])
    type_kept = _STOP_LINE_TYPE_KEPT[record.get("stop_line_type", "TURN_STOP")]
    # Both lists are materialised so that a malformed one always skips the record.
    crossings = list(record.get("ped_crossing_tokens", []))
    lights = list(record.get("traffic_light_tokens", []))
    return _StopLine(polygon=polygon, keep=type_kept and bool(lights or crossings))


def _line_token(record: dict[str, Any]) -> str:
    return str(record["line_token"])


def _polygon_token(record: dict[str, Any]) -> str:
    return str(record["polygon_token"])


class NuScenesMapBuilder(FeatureMapBuilder):
    """Build a MapGraph from a parsed nuScenes map-expansion JSON document.

    Parameters
    ----------
    map_data : dict[str, Any]
        The decoded map JSON. Tables are parsed lazily while features are emitted, so
        tables that are never needed may be absent.
    """

    lane_polygon_edge: ClassVar[EdgeType | None] = None
    """Edge type for lane polygon outlines, or `None` to omit lane polygons."""

    include_lane_dividers: ClassVar[bool] = True
    """Whether the `lane_divider` table is read at all."""

    def __init__(self, map_data: dict[str, Any]) -> None:
        self._data: dict[str, Any] = map_data
        self._nodes: dict[str, Point] = _parse_table(
            map_data["node"], operator.itemgetter("x", "y")
        )

    @classmethod
    def from_json_file(cls, path: Path) -> Self:
        """Create a map builder from a map-expansion JSON file."""
        with path.open(encoding="utf-8") as f:
            return cls(json.load(f))

    @cached_property
    def _lines(self) -> dict[str, list[str]]:
        return _parse_table(self._data["line"], lambda r: [str(n) for n in r["node_tokens"]])

    @cached_property
    def _polygons(self) -> dict[str, list[str]]:
        return _parse_table(
            self._data["polygon"],
            lambda r: [str(n) for n in r["exterior_node_tokens"]],
        )

    @override
    def iter_features(self) -> Iterator[PathFeature]:
        data = self._data
        yield from self._line_features(data["road_divider"], EdgeType.LINE_THICK, min_distance=None)
        if self.include_lane_dividers:
            dividers = _parse_table(
                data["lane_divider"],
                lambda r: _parse_segments(r.get("lane_divider_segments", [])),
            )
            yield from map(self._segment_feature, dividers.values())
        yield from self._polygon_features(data["walkway"], EdgeType.CURB)
        yield from self._polygon_features(data["ped_crossing"], EdgeType.PEDESTRIAN_MARKING)
        yield from self._line_features(data["traffic_light"], EdgeType.REGULATORY, min_distance=0.0)
        yield from self._stop_line_features()
        yield from self._lane_features()
        # `carpark_area` is optional in the map schema.
        yield from self._polygon_features(data.get("carpark_area", []), EdgeType.VIRTUAL)

    def _points(self, node_tokens: Iterable[str]) -> tuple[Point, ...]:
        return tuple(self._nodes[token] for token in node_tokens)

    def _line_features(
        self,
        records: Iterable[Any],
        edge_type: EdgeType,
        *,
        min_distance: float | None,
    ) -> Iterator[PathFeature]:
        for line in _parse_table(records, _line_token).values():
            yield PathFeature(
                points=self._points(self._lines[line]),
                edge_types=edge_type,
                min_distance=min_distance,
            )

    def _polygon_features(
        self, records: Iterable[Any], edge_type: EdgeType
    ) -> Iterator[PathFeature]:
        for polygon in _parse_table(records, _polygon_token).values():
            yield self._closed_polygon(polygon, edge_type)

    def _closed_polygon(
        self,
        polygon: str,
        edge_type: EdgeType,
        min_distance: float | None = 0.0,
    ) -> PathFeature:
        return PathFeature(
            points=self._points(self._polygons[polygon]),
            edge_types=edge_type,
            closed=True,
            min_distance=min_distance,
        )

    def _stop_line_features(self) -> Iterator[PathFeature]:
        for stop_line in _parse_table(self._data["stop_line"], _parse_stop_line).values():
            if stop_line.keep:
                yield self._closed_polygon(stop_line.polygon, EdgeType.STOP)

    def _lane_features(self) -> Iterator[PathFeature]:
        for lane in _parse_table(self._data["lane"], _parse_lane).values():
            if lane.left:
                yield self._segment_feature(lane.left)
            if lane.right:
                yield self._segment_feature(lane.right)
            if self.lane_polygon_edge is not None:
                yield self._closed_polygon(lane.polygon, self.lane_polygon_edge, min_distance=None)

    def _segment_feature(self, segments: _Segments) -> PathFeature:
        # A segment's type applies to the edge starting at its node; the last one is unused.
        return PathFeature(
            points=self._points(token for token, _ in segments),
            edge_types=tuple(edge_type for _, edge_type in segments[:-1]),
        )
