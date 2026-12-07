from __future__ import annotations

import xml.etree.ElementTree as ET  # ruff: ignore[suspicious-xml-etree-import]
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, override

import numpy as np
import numpy.typing as npt

from prejectory.core.categories import EdgeType
from prejectory.processing.maps import FeatureMapBuilder, PathFeature, Point

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

_Borders = tuple[tuple[Point, ...], tuple[Point, ...]]
"""Left and right lane border points."""

_MAX_CONNECTION_DISTANCE = 1.0
"""Maximum gap between border endpoints of consecutive lanes for them to be connected."""

_HALF_LANE_WIDTH = 3.8 / 2.0
"""On average, a lane is 3.8 meters wide, so borders are placed 1.9 m from the centerline."""


@dataclass
class LaneSegment:
    """Represents a lane segment (way) in the Argoverse map."""

    id: int
    node_ids: list[int] = field(default_factory=list)
    is_turn: bool = False
    is_intersection: bool = False
    has_traffic_control: bool = False
    successors: list[int] = field(default_factory=list)
    predecessors: list[int] = field(default_factory=list)

    @property
    def is_regulatory(self) -> bool:
        """Whether the lane segment is an intersection lane with traffic control."""
        return self.is_intersection and self.has_traffic_control

    @classmethod
    def from_xml_element(cls, element: ET.Element) -> LaneSegment:
        """Create a `LaneSegment` instance from a `way` XML element."""
        segment = cls(id=int(element.attrib["lane_id"]))
        for sub_element in element:
            # Cast inspired from argoverse1 official code
            way_field: list[tuple[str, str]] = list(sub_element.items())
            if way_field[0][0] == "ref":
                segment.node_ids.append(int(way_field[0][1]))
                continue

            match way_field[0], way_field[1]:
                case ("k", "is_intersection"), ("v", v):
                    segment.is_intersection = v == "True"
                case ("k", "has_traffic_control"), ("v", v):
                    segment.has_traffic_control = v == "True"
                case ("k", "turn_direction"), ("v", v):
                    segment.is_turn = v != "NONE"
                case ("k", "predecessor"), ("v", v):
                    segment.predecessors.append(int(v))
                case ("k", "successor"), ("v", v):
                    segment.successors.append(int(v))
                case _:
                    ...

        return segment


class Argoverse1MapBuilder(FeatureMapBuilder):
    """A builder for creating a graph representation of an Argoverse1 map.

    Parameters
    ----------
    lane_segments : dict[int, LaneSegment]
        Lane segments keyed by lane ID, with `node_ids` indexing into `nodes`.
    nodes : list[Point]
        Map node positions.
    """

    def __init__(self, lane_segments: dict[int, LaneSegment], nodes: list[Point]) -> None:
        self._lane_segments: dict[int, LaneSegment] = lane_segments
        self._nodes: list[Point] = nodes

    @classmethod
    def from_xml_file(cls, path: Path) -> Argoverse1MapBuilder:
        """Create a map builder from an Argoverse 1 XML file."""
        root = ET.parse(path).getroot()  # ruff: ignore[suspicious-xml-element-tree-usage]

        nodes: list[Point] = []
        # Mapping from original node ID in the XML to its index in `nodes`.
        node_index: dict[int, int] = {}
        lane_segments: dict[int, LaneSegment] = {}
        for child in root:
            if child.tag == "node":
                node_index[int(child.attrib["id"])] = len(nodes)
                nodes.append((float(child.attrib["x"]), float(child.attrib["y"])))
            elif child.tag == "way":
                lane_segment = LaneSegment.from_xml_element(child)
                lane_segments[lane_segment.id] = lane_segment
            else:
                msg = f"Unknown XML item: {child.tag} with attributes {child.attrib}"
                raise ValueError(msg)

        # Ways may reference nodes defined later in the file, so remap after parsing.
        for lane_segment in lane_segments.values():
            lane_segment.node_ids = [node_index[node_id] for node_id in lane_segment.node_ids]

        return cls(lane_segments, nodes)

    @override
    def iter_features(self) -> Iterable[PathFeature]:
        borders = {
            lane_id: edge_borders_from_centerline(
                np.array([self._nodes[i] for i in segment.node_ids]),
            )
            for lane_id, segment in self._lane_segments.items()
        }
        for segment in self._lane_segments.values():
            yield from self._segment_features(segment, borders[segment.id])
        yield from self._connection_features(borders)

    def _segment_features(self, segment: LaneSegment, borders: _Borders) -> Iterable[PathFeature]:
        left_points, right_points = borders
        yield PathFeature(points=left_points, edge_types=EdgeType.VIRTUAL)
        yield PathFeature(points=right_points, edge_types=EdgeType.VIRTUAL)

        if (
            segment.is_regulatory
            and not segment.is_turn
            and not any(self._lane_segments[i].is_regulatory for i in segment.successors)
        ):
            yield PathFeature(
                points=(left_points[-1], right_points[-1]),
                edge_types=EdgeType.REGULATORY,
                min_distance=0.0,
            )
            yield PathFeature(
                points=(right_points[0], left_points[0]),
                edge_types=EdgeType.REGULATORY,
                min_distance=0.0,
            )

    def _connection_features(self, borders: dict[int, _Borders]) -> Iterable[PathFeature]:
        connected: set[frozenset[int]] = set()
        for segment in self._lane_segments.values():
            connections = [
                *((predecessor_id, segment.id) for predecessor_id in segment.predecessors),
                *((segment.id, successor_id) for successor_id in segment.successors),
            ]
            for endpoint_from, endpoint_to in connections:
                pair = frozenset((endpoint_from, endpoint_to))
                if pair in connected:
                    continue
                connected.add(pair)
                yield from _connect_endpoints(borders[endpoint_from], borders[endpoint_to])


def _connect_endpoints(borders_from: _Borders, borders_to: _Borders) -> Iterable[PathFeature]:
    """Connect the end of one lane's borders to the start of the next lane's borders."""
    from_left, from_right = borders_from
    to_left, to_right = borders_to
    for src, dst in ((from_right[-1], to_right[0]), (from_left[-1], to_left[0])):
        if (src[0] - dst[0]) ** 2 + (src[1] - dst[1]) ** 2 <= _MAX_CONNECTION_DISTANCE**2:
            yield PathFeature(points=(src, dst), edge_types=EdgeType.VIRTUAL, min_distance=0.0)


# `_swap_where` and `edge_borders_from_centerline` are utility functions that are taken
# (with some modifications) from the original Argoverse 1 codebase. Available at:
# https://github.com/argoverse/argoverse-api
# Note: `edge_borders_from_centerline` was originally named `centerline_to_polygon`.


def _swap_where(
    condition: npt.NDArray[np.bool_],
    a: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
) -> None:
    """Swap the rows of `a` and `b` in place where `condition` is True."""
    a_rows = a[condition]
    a[condition] = b[condition]
    b[condition] = a_rows


def edge_borders_from_centerline(centerline: npt.NDArray[np.float64]) -> _Borders:
    """Convert a lane centerline polyline into left and right lane borders.

    The borders are offset by half the average lane width along the normal of the
    centerline at each point.

    Parameters
    ----------
    centerline : np.ndarray, shape (N, 2)
        The lane centerline polyline.

    Returns
    -------
    left : tuple of Point
        Left border of the lane.
    right : tuple of Point
        Right border of the lane.

    """
    # eliminate duplicates
    _, inds = np.unique(centerline, axis=0, return_index=True)
    # does not return indices in sorted order
    centerline = centerline[np.sort(inds)]

    dx = np.gradient(centerline[:, 0])
    dy = np.gradient(centerline[:, 1])

    # compute the normal at each point
    thetas = np.arctan(-1.0 / (dy / dx))
    displacement = _HALF_LANE_WIDTH * np.column_stack([np.cos(thetas), np.sin(thetas)])
    plus = centerline + displacement
    minus = centerline - displacement

    # which side is which depends on the sign of dx and dy ...
    _swap_where((dx > 0) & ((dy > 0) | (dy < 0)), minus, plus)
    # ... and on whether y was added or subtracted
    _swap_where(displacement[:, 1] > 0, minus, plus)

    left = tuple((float(x), float(y)) for x, y in plus)
    right = tuple((float(x), float(y)) for x, y in minus)
    return left, right
