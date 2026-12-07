"""Map-graph builder for the View-of-Delft dataset."""

from __future__ import annotations

from typing import ClassVar

from prejectory.core.categories import EdgeType
from prejectory.datasets.nuscenes.maps import NuScenesMapBuilder


class VodMapBuilder(NuScenesMapBuilder):
    """Build a MapGraph from a VoD map, which uses the nuScenes map-expansion schema.

    Lane polygon outlines are emitted as thin lines and the `lane_divider` table is ignored.
    """

    lane_polygon_edge: ClassVar[EdgeType | None] = EdgeType.LINE_THIN
    include_lane_dividers: ClassVar[bool] = False
