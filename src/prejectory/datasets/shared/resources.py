"""Shared helpers for dataset map-provider factories."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from prejectory.config.models import MapConfig, ScenesConfig
from prejectory.core.maps import MapGraph
from prejectory.processing.maps import MapProvider, SharedMapProvider, apply_map_config, extract_fn

if TYPE_CHECKING:
    from collections.abc import Generator
    from multiprocessing.shared_memory import SharedMemory


type MapBuilder = Callable[[Path, MapConfig], MapGraph]
type MapProviderFactory = Callable[
    [Path, ScenesConfig, MapConfig | None],
    AbstractContextManager[MapProvider | None],
]


@contextmanager
def _open_shared_maps(
    map_config: MapConfig | None,
    paths: Path | Iterable[tuple[str | None, Path]],
    build_map: MapBuilder,
) -> Generator[MapProvider | None]:
    """Build maps into shared memory: one map for every key, or one map per named key."""
    if map_config is None:
        yield None
        return

    named = [(None, paths)] if isinstance(paths, Path) else list(paths)
    handles: list[SharedMemory] = []
    try:
        for _, path in named:
            handles.append(apply_map_config(build_map(path, map_config), map_config).to_shared())
        shared_names = (
            handles[0].name
            if isinstance(paths, Path)
            else {key: handle.name for (key, _), handle in zip(named, handles, strict=True)}
        )
        yield SharedMapProvider(
            shared_names=shared_names,
            extractor=extract_fn(map_config.extraction),
        )
    finally:
        for handle in handles:
            handle.close()
            handle.unlink()


def named_shared_map_resources_factory(
    *,
    named_paths: Callable[[Path], Iterable[tuple[str | None, Path]]],
    build_map: MapBuilder,
) -> MapProviderFactory:
    """Return a registry map-provider factory for named shared maps."""

    def _factory(
        root: Path,
        _scenes: ScenesConfig,
        map_config: MapConfig | None,
    ) -> AbstractContextManager[MapProvider | None]:
        return _open_shared_maps(map_config, named_paths(root), build_map)

    return _factory


def single_shared_map_resource_factory(
    *,
    map_path: Callable[[Path], Path],
    build_map: MapBuilder,
) -> MapProviderFactory:
    """Return a registry map-provider factory for one shared map used by every scene."""

    def _factory(
        root: Path,
        _scenes: ScenesConfig,
        map_config: MapConfig | None,
    ) -> AbstractContextManager[MapProvider | None]:
        return _open_shared_maps(map_config, map_path(root), build_map)

    return _factory


def map_provider_resources_factory(
    *,
    create: Callable[[Path, MapConfig], MapProvider],
) -> MapProviderFactory:
    """Return a map-provider factory that installs a per-run `MapProvider`."""

    @contextmanager
    def _factory(
        root: Path,
        scenes: ScenesConfig,
        map_config: MapConfig | None,
    ) -> Generator[MapProvider | None]:
        _ = scenes

        if map_config is None:
            yield None
            return
        yield create(root, map_config)

    return _factory
