"""Map-graph builder for the OpenDD dataset."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING, Any, override

from prejectory.core.categories import EdgeType
from prejectory.processing.maps import FeatureMapBuilder, PathFeature, Point

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path


class OpenDDMapBuilder(FeatureMapBuilder):
    """A builder for creating a graph representation of an OpenDD map."""

    def __init__(self, sqlite_map_path: Path) -> None:
        if not sqlite_map_path.exists():
            msg = f"SQLite file {sqlite_map_path} does not exist."
            raise FileNotFoundError(msg)
        self.sqlite_map_path: Path = sqlite_map_path

    @override
    def iter_features(self) -> Iterable[PathFeature]:
        with closing(sqlite3.connect(self.sqlite_map_path)) as connection:
            table_names = connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table';",
            ).fetchall()
            map_table = table_names[0][0]
            rows = connection.execute(
                f"SELECT * FROM {map_table}",  # ruff: ignore[hardcoded-sql-expression]
            ).fetchall()

        for row in rows:
            feature = _feature_from_row(row)
            if feature is not None:
                yield feature


def _feature_from_row(row: tuple[Any, ...]) -> PathFeature | None:
    """Convert one map-table row into a path feature, or `None` if it is skipped.

    Columns are `(index, id, type, geometry, successors, predecessors, marking_type,
    lane_type, area_type)`. Rows with unsupported or malformed geometry, malformed
    successor/predecessor lists, or an excluded `area_type` are skipped.
    """
    try:
        points, closed = _parse_wkt(row[3])
        _validate_id_list(row[4])
        _validate_id_list(row[5])
    except (AttributeError, ValueError):
        return None

    marking_type, area_type = row[6], row[8]
    if area_type in _EXCLUDED_AREA_TYPES:
        return None

    return PathFeature(
        points=points,
        edge_types=(
            EdgeType.VIRTUAL if marking_type is None else _MARKING_TYPE_TO_EDGE_TYPE[marking_type]
        ),
        closed=closed,
    )


def _parse_wkt(geometry: str) -> tuple[tuple[Point, ...], bool]:
    """Parse a WKT `LINESTRING` or `POLYGON` into `(points, closed)`.

    Polygons drop the repeated closing vertex of their outer ring.
    """
    if geometry.startswith("LINESTRING"):
        coords = geometry[len("LINESTRING (") : -1].split(", ")
        closed = False
    elif geometry.startswith("POLYGON"):
        coords = geometry[len("POLYGON ((") : -2].split(", ")[:-1]
        closed = True
    else:
        msg = f"Unsupported geometry type: {geometry}"
        raise ValueError(msg)
    return tuple((float(c.split()[0]), float(c.split()[1])) for c in coords), closed


def _validate_id_list(value: str | None) -> None:
    """Raise if *value* is not a `[id, ...]` list string (the ids themselves are unused)."""
    if value is None or value == "[]":
        return
    for item in value.strip("[]").split(","):
        _ = int(float(item.strip()))


_EXCLUDED_AREA_TYPES = frozenset({"COMPLETE", "NEVER", "EMERGENCY"})

_MARKING_TYPE_TO_EDGE_TYPE: dict[str, EdgeType] = {
    "CURB": EdgeType.CURB,
    "CURB_TRAVERSABLE": EdgeType.CURB,
    "SHORT_DASHED_LINE": EdgeType.LINE_THIN_DASHED,
    "SINGLE_SOLID_LINE": EdgeType.LINE_THIN,
    "LONG_DASHED_LINE": EdgeType.LINE_THIN_DASHED,
    "NO_MARKING": EdgeType.VIRTUAL,
    "SHADED_AREA_MARKING": EdgeType.VIRTUAL,
    "GUARDRAIL": EdgeType.GUARD_RAIL,
}
