"""Public map-processing API and semantic map compilation helpers."""

from __future__ import annotations

import functools
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, override

import numpy as np
import numpy.typing as npt

from prejectory.config.models import (
    BoundingBoxExtraction,
    CircularExtraction,
    FullMapExtraction,
    MapConfig,
    MapEdgeTypeRules,
    MapExtraction,
    SceneExtentExtraction,
    TrajectoryBufferExtraction,
)
from prejectory.core.categories import EdgeType
from prejectory.core.maps import MapGraph
from prejectory.core.scene import Scene

if TYPE_CHECKING:
    from collections.abc import Iterable


type Point = tuple[float, float]
"""A 2-D point as `(x, y)`."""


@dataclass(frozen=True, slots=True)
class PointFeature:
    """A standalone map point."""

    point: Point


@dataclass(frozen=True, slots=True)
class PathFeature:
    """A polyline or polygon map feature."""

    points: tuple[Point, ...]
    edge_types: EdgeType | tuple[EdgeType, ...]
    closed: bool = False
    min_distance: float | None = None
    """Per-feature point-thinning distance; overrides the build-wide `min_distance`."""


type MapFeature = PointFeature | PathFeature
type MapExtractor = Callable[[Scene, MapGraph], MapGraph]


@dataclass(slots=True, frozen=True)
class MapReference:
    """Lightweight scene map reference carried alongside loaded trajectory data."""

    map_key: str | None = None
    """Stable map identifier for the scene, if one is known at ingest time."""
    map_payload: bytes | None = None
    """Serialized map payload already available from trajectory ingestion."""


class MapProvider(Protocol):
    """Resolve map graphs for materialized scenes."""

    def resolve(self, scene: Scene, reference: MapReference) -> MapGraph | None:
        """Resolve the map for *scene* using loader-supplied map reference data."""
        ...


@dataclass(frozen=True, slots=True)
class BoundMapResolver:
    """Scene-compatible resolver bound to one provider/reference pair."""

    provider: MapProvider
    reference: MapReference

    def __call__(self, scene: Scene) -> MapGraph | None:
        """Resolve the map for *scene* using the bound provider and reference."""
        return self.provider.resolve(scene, self.reference)


def bind_map_provider(provider: MapProvider, reference: MapReference) -> BoundMapResolver:
    """Bind a map provider/reference pair into a `Scene` map resolver."""
    return BoundMapResolver(provider=provider, reference=reference)


def resolve_map_key(scene: Scene, reference: MapReference) -> str | None:
    """Return the effective map key for a scene/reference pair."""
    return reference.map_key or scene.map_key


@dataclass(frozen=True, slots=True)
class FileMapProvider(MapProvider):
    """Build the map file named by each scene's map key, caching recent maps.

    `open_builder` must be picklable (a top-level function or class) so the
    provider can be sent to worker processes.
    """

    config: MapConfig
    open_builder: Callable[[Path], FeatureMapBuilder]

    @override
    def resolve(self, scene: Scene, reference: MapReference) -> MapGraph | None:
        key = resolve_map_key(scene, reference)
        if key is None:
            return None
        map_graph = _build_map_file(
            self.open_builder,
            str(key),
            self.config.min_distance,
            self.config.interpolation_distance,
            removed_edge_types(self.config.edge_types),
        )
        return extract_configured_map(map_graph, scene, self.config)


@functools.lru_cache(maxsize=10)
def _build_map_file(
    open_builder: Callable[[Path], FeatureMapBuilder],
    key: str,
    min_distance: float | None,
    interpolation_distance: float | None,
    skip_edge_types: frozenset[EdgeType],
) -> MapGraph:
    return open_builder(Path(key)).build(
        min_distance=min_distance,
        interpolation_distance=interpolation_distance,
        skip_edge_types=skip_edge_types,
    )


@dataclass(frozen=True, slots=True)
class SharedMapProvider(MapProvider):
    """Map provider backed by shared-memory map graph names."""

    shared_names: dict[str | None, str] | str
    extractor: MapExtractor | None = None

    @override
    def resolve(self, scene: Scene, reference: MapReference) -> MapGraph | None:
        key = resolve_map_key(scene, reference)
        name = (
            self.shared_names.get(key) if isinstance(self.shared_names, dict) else self.shared_names
        )
        if name is None:
            return None

        with MapGraph.from_shared(name) as map_graph:
            if self.extractor is None:
                return map_graph.copy()

            extracted = self.extractor(scene, map_graph)
            return extracted.copy() if extracted is map_graph else extracted


@dataclass(frozen=True, slots=True)
class SceneBasedMapExtractor:
    """Scene-aware map extractor bound to one extraction config.

    This is intentionally a top-level callable class so that it is pickleable
    by multiprocessing when using the spawn start method.
    """

    extraction: MapExtraction

    def __call__(self, scene: Scene, graph: MapGraph) -> MapGraph:
        """Extract a scene-local subgraph from *graph*."""
        return extract_based_on_scene(graph, scene, self.extraction)


def full_map_extract(_scene: Scene, graph: MapGraph) -> MapGraph:
    """Return the full map graph unchanged.

    This is intentionally a top-level function so that it is pickleable by
    multiprocessing when using the spawn start method.
    """
    return graph


def extract_fn(extraction: MapExtraction) -> MapExtractor:
    """Create a scene-aware map extraction function from config."""
    if isinstance(extraction, FullMapExtraction):
        return full_map_extract

    return SceneBasedMapExtractor(extraction)


def extract_based_on_scene(
    map_graph: MapGraph,
    scene: Scene,
    extraction: MapExtraction,
) -> MapGraph:
    """Extract a subgraph based on the scene and extraction configuration."""
    center_x = scene.frame.select("x").mean().item()
    center_y = scene.frame.select("y").mean().item()
    return extract(
        map_graph,
        center=(center_x, center_y),
        extraction=extraction,
        relevant_positions=scene,
    )


def apply_map_config(map_graph: MapGraph, config: MapConfig) -> MapGraph:
    """Apply config-wide map transforms that do not depend on a scene."""
    return apply_edge_type_config(map_graph, config.edge_types)


def extract_configured_map(map_graph: MapGraph, scene: Scene, config: MapConfig) -> MapGraph:
    """Apply map config and then extract the scene-local subgraph."""
    return extract_based_on_scene(apply_map_config(map_graph, config), scene, config.extraction)


def extract(
    graph: MapGraph,
    center: tuple[float, float] | npt.NDArray[np.floating[Any]],
    extraction: MapExtraction,
    *,
    relevant_positions: npt.NDArray[np.floating[Any]] | Scene | None = None,
) -> MapGraph:
    """Extract a subgraph from a graph according to a map extraction config."""
    if isinstance(relevant_positions, Scene):
        relevant_positions = relevant_positions.frame.select("x", "y").to_numpy()

    match extraction:
        case BoundingBoxExtraction(width=width, height=height):
            return graph.extract_bounding_box(center, width, height)
        case CircularExtraction(radius=radius):
            return graph.extract_radius(center, radius)
        case TrajectoryBufferExtraction(radius=radius):
            if relevant_positions is None:
                msg = "relevant_positions must be provided for TrajectoryBufferExtraction"
                raise ValueError(msg)
            return graph.extract_trajectory_buffer(relevant_positions, radius)
        case SceneExtentExtraction(padding=padding, shape=shape):
            if relevant_positions is None:
                msg = "relevant_positions must be provided for SceneExtentExtraction"
                raise ValueError(msg)
            return graph.extract_extent_for_positions(
                relevant_positions,
                padding,
                use_bbox=shape == "bounding_box",
            )
        case FullMapExtraction():
            return graph


def removed_edge_types(edge_types: MapEdgeTypeRules | None) -> frozenset[EdgeType]:
    """Return the edge types that `apply_edge_type_config` removes, judged after remapping."""
    if edge_types is None:
        return frozenset()

    def is_removed(edge_type: EdgeType) -> bool:
        target = edge_types.remap.get(edge_type, edge_type)
        excluded = edge_types.include is not None and target not in edge_types.include
        return excluded or target in edge_types.exclude

    return frozenset(edge_type for edge_type in EdgeType if is_removed(edge_type))


def apply_edge_type_config(map_graph: MapGraph, edge_types: MapEdgeTypeRules | None) -> MapGraph:
    """Apply edge-type remapping and filtering to a graph."""
    if edge_types is None or map_graph.num_edges == 0:
        return map_graph

    remapped_edge_types = np.array(map_graph.edge_types, copy=True)
    changed = False
    for source, target in edge_types.remap.items():
        source_value = int(source)
        target_value = int(target)
        matches = remapped_edge_types == source_value
        if matches.any():
            remapped_edge_types[matches] = target_value
            changed = True

    edge_mask = np.ones(map_graph.num_edges, dtype=bool)
    if edge_types.include is not None:
        include_values = np.array([int(t) for t in edge_types.include], dtype=np.int32)
        edge_mask &= np.isin(remapped_edge_types, include_values)
    if edge_types.exclude:
        exclude_values = np.array([int(t) for t in edge_types.exclude], dtype=np.int32)
        edge_mask &= ~np.isin(remapped_edge_types, exclude_values)

    if not edge_mask.all():
        filtered_graph = map_graph.filter_edges(edge_mask)
        filtered_edge_types = remapped_edge_types[edge_mask]
        return MapGraph(
            node_positions=filtered_graph.node_positions,
            edge_indices=filtered_graph.edge_indices,
            edge_types=filtered_edge_types,
        )

    if not changed:
        return map_graph

    return MapGraph(
        node_positions=map_graph.node_positions,
        edge_indices=map_graph.edge_indices,
        edge_types=remapped_edge_types,
    )


@dataclass(frozen=True, slots=True)
class MapBuildOptions:
    """Global sampling options for map compilation."""

    min_distance: float
    interpolation_distance: float

    def __post_init__(self) -> None:
        """Validate distance parameters after initialization."""
        if self.interpolation_distance <= 0.0:
            msg = "interpolation_distance must be greater than 0."
            raise ValueError(msg)
        if not (0.0 <= self.min_distance <= self.interpolation_distance):
            msg = (
                "min_distance must be in the range "
                f"[0, interpolation_distance] ([0, {self.interpolation_distance}])."
            )
            raise ValueError(msg)

    @classmethod
    def from_distances(
        cls,
        min_distance: float | None,
        interpolation_distance: float | None,
    ) -> MapBuildOptions:
        """Create validated options from nullable distance inputs."""
        resolved_min_distance = 0.0 if min_distance is None else min_distance
        resolved_interpolation_distance = (
            np.inf if interpolation_distance is None else interpolation_distance
        )
        return cls(
            min_distance=resolved_min_distance,
            interpolation_distance=resolved_interpolation_distance,
        )


def _intermediate_points(src: Point, dst: Point, target_distance: float) -> list[Point]:
    """Return evenly spaced points strictly between *src* and *dst*.

    Segments no longer than `target_distance` (or an infinite target) get none.
    """
    dx = dst[0] - src[0]
    dy = dst[1] - src[1]
    distance = math.sqrt(dx * dx + dy * dy)
    if target_distance == float("inf") or distance <= target_distance:
        return []

    num_steps = ceil(distance / target_distance)
    step_x = dx / num_steps
    step_y = dy / num_steps
    return [(src[0] + step_x * i, src[1] + step_y * i) for i in range(1, num_steps)]


@dataclass(slots=True)
class MapGraphCompiler:
    """Compile semantic map features into a `MapGraph`."""

    options: MapBuildOptions
    skip_edge_types: frozenset[EdgeType] = frozenset()
    _x: list[float] = field(default_factory=list, init=False)
    _y: list[float] = field(default_factory=list, init=False)
    _edge_src: list[int] = field(default_factory=list, init=False)
    _edge_dst: list[int] = field(default_factory=list, init=False)
    _edge_types: list[int] = field(default_factory=list, init=False)
    _seen_edges: set[tuple[int, int, int]] = field(default_factory=set, init=False)

    def compile(self, features: Iterable[MapFeature]) -> MapGraph:
        """Compile semantic features into a `MapGraph`."""
        skipped_path = False
        for feature in features:
            if isinstance(feature, PointFeature):
                _ = self._add_node(*feature.point)
            elif self._is_skipped(feature):
                skipped_path = True
            else:
                self._compile_path(feature)

        node_positions = np.column_stack([
            np.array(self._x, dtype=np.float64),
            np.array(self._y, dtype=np.float64),
        ])
        edge_indices = np.array([self._edge_src, self._edge_dst], dtype=np.int32)
        edge_types = np.array(self._edge_types, dtype=np.int32)
        graph = MapGraph(
            edge_indices=edge_indices,
            node_positions=node_positions,
            edge_types=edge_types,
        )
        # A skipped path would have added at least one edge, and removing an edge
        # also removes the nodes that no kept edge uses; do the same here.
        return _drop_unreferenced_nodes(graph) if skipped_path else graph

    def _is_skipped(self, feature: PathFeature) -> bool:
        if not self.skip_edge_types or len(feature.points) < 2:
            return False
        edge_types = _normalize_edge_types(
            feature.edge_types,
            len(feature.points) - 1 + int(feature.closed),
        )
        return all(edge_type in self.skip_edge_types for edge_type in edge_types)

    def _compile_path(self, feature: PathFeature) -> None:
        points = list(feature.points)
        if not points:
            return

        edge_types = _normalize_edge_types(
            feature.edge_types,
            len(points) - 1 + int(feature.closed),
        )
        retained_points, retained_edge_types = _filter_path_points(
            points=points,
            edge_types=edge_types,
            closed=feature.closed,
            min_distance=(
                self.options.min_distance if feature.min_distance is None else feature.min_distance
            ),
        )
        if not retained_points:
            return

        first_node = self._add_node(*retained_points[0])
        prev_node = first_node
        prev_point = retained_points[0]
        for segment_index, dst_point in enumerate(retained_points[1:]):
            dst_node = self._add_node(*dst_point)
            self._add_interpolated_edge(
                src_id=prev_node,
                src_point=prev_point,
                dst_id=dst_node,
                dst_point=dst_point,
                interpolation_distance=self.options.interpolation_distance,
                edge_type=retained_edge_types[segment_index],
            )
            prev_node = dst_node
            prev_point = dst_point

        if feature.closed and len(retained_points) > 1:
            self._add_interpolated_edge(
                src_id=prev_node,
                src_point=prev_point,
                dst_id=first_node,
                dst_point=retained_points[0],
                interpolation_distance=self.options.interpolation_distance,
                edge_type=retained_edge_types[-1],
            )

    def _add_interpolated_edge(
        self,
        *,
        src_id: int,
        src_point: Point,
        dst_id: int,
        dst_point: Point,
        interpolation_distance: float,
        edge_type: EdgeType,
    ) -> None:
        prev_id = src_id
        for point in _intermediate_points(src_point, dst_point, interpolation_distance):
            new_id = self._add_node(*point)
            self._add_edge(prev_id, new_id, edge_type)
            prev_id = new_id
        self._add_edge(prev_id, dst_id, edge_type)

    def _add_node(self, x: float, y: float) -> int:
        node_id = len(self._x)
        self._x.append(x)
        self._y.append(y)
        return node_id

    def _add_edge(self, src: int, dst: int, edge_type: EdgeType) -> None:
        edge_key = (src, dst, int(edge_type))
        if edge_key in self._seen_edges:
            return

        self._seen_edges.add(edge_key)
        self._edge_src.append(src)
        self._edge_dst.append(dst)
        self._edge_types.append(int(edge_type))


def _drop_unreferenced_nodes(graph: MapGraph) -> MapGraph:
    """Return `graph` without nodes that no edge references, as `MapGraph.filter_edges` does."""
    if graph.num_edges == 0:
        return MapGraph.empty()
    node_mask = np.zeros(graph.num_nodes, dtype=bool)
    node_mask[np.unique(graph.edge_indices)] = True
    if node_mask.all():
        return graph
    remap = np.full(graph.num_nodes, -1, dtype=np.int32)
    remap[node_mask] = np.arange(node_mask.sum(), dtype=np.int32)
    return MapGraph(
        node_positions=graph.node_positions[node_mask],
        edge_indices=remap[graph.edge_indices],
        edge_types=graph.edge_types,
    )


def _normalize_edge_types(
    edge_types: EdgeType | tuple[EdgeType, ...],
    n_edges: int,
) -> list[EdgeType]:
    if isinstance(edge_types, EdgeType):
        return [edge_types] * n_edges

    normalized = list(edge_types)
    if len(normalized) != n_edges:
        msg = (
            "Length of edge_types must equal the number of edges. "
            f"Got {len(normalized)} for {n_edges} edges."
        )
        raise ValueError(msg)
    return normalized


def _filter_path_points(
    *,
    points: list[Point],
    edge_types: list[EdgeType],
    closed: bool,
    min_distance: float,
) -> tuple[list[Point], list[EdgeType]]:
    if len(points) < 2:
        return points[:1], []

    if min_distance <= 0.0:
        retained_points = list(points)
        retained_edge_types = list(edge_types)
        return retained_points, retained_edge_types

    min_dist_sq = min_distance**2
    retained_points = [points[0]]
    retained_edge_types: list[EdgeType] = []
    prev_point = points[0]

    i, j = 0, 1
    while i < len(points) - 1:
        dst_point = points[j]
        if _distance_sq(prev_point, dst_point) < min_dist_sq and j < len(points) - 1:
            j += 1
            continue

        retained_points.append(dst_point)
        retained_edge_types.append(edge_types[i])
        prev_point = dst_point
        i = j
        j = i + 1

    if closed and len(retained_points) > 1:
        retained_edge_types.append(edge_types[-1])

    return retained_points, retained_edge_types


def _distance_sq(src: Point, dst: Point) -> float:
    return (src[0] - dst[0]) ** 2 + (src[1] - dst[1]) ** 2


class FeatureMapBuilder(ABC):
    """Base class for map builders that emit semantic geometry features."""

    @abstractmethod
    def iter_features(self) -> Iterable[MapFeature]:
        """Yield semantic map features to compile."""
        ...

    def build(
        self,
        min_distance: float | None = None,
        interpolation_distance: float | None = None,
        skip_edge_types: frozenset[EdgeType] = frozenset(),
    ) -> MapGraph:
        """Compile this builder's features into a map graph.

        Paths whose edges all have a type in `skip_edge_types` are left out,
        with the same result as removing those edges after compiling.
        """
        options = MapBuildOptions.from_distances(
            min_distance=min_distance,
            interpolation_distance=interpolation_distance,
        )
        compiler = MapGraphCompiler(options, skip_edge_types=skip_edge_types)
        return compiler.compile(self.iter_features())
