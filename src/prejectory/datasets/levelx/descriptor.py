from __future__ import annotations

from prejectory.config.models import DatasetConfig, FullMapExtraction, MapConfig
from prejectory.datasets.levelx.loader import (
    ExiDLoader,
    HighDLoader,
    LevelXDataLoader,
    StandardLevelXLoader,
)
from prejectory.datasets.levelx.maps import HighDMapProvider
from prejectory.datasets.registry import (
    DatasetDescriptor,
    DatasetFeatureSupport,
    DatasetSplitSupport,
)
from prejectory.datasets.shared.osm_builder import OSMMapBuilder
from prejectory.datasets.shared.presets import (
    benchmark_task,
    lane_change_sampling,
    linear_resample,
    minimum_observations_screening,
    scenes_config,
    temporal_support,
)
from prejectory.datasets.shared.resources import (
    MapProviderFactory,
    map_provider_resources_factory,
    named_shared_map_resources_factory,
)

_open_levelx_osm_resources = named_shared_map_resources_factory(
    named_paths=lambda root: (
        (map_path.stem[len("location") :], map_path)
        for map_path in (root / "maps" / "lanelets").rglob("*.osm")
    ),
    build_map=lambda path, config: OSMMapBuilder(path).build(
        config.min_distance,
        config.interpolation_distance,
    ),
)


_open_highd_resources = map_provider_resources_factory(
    create=lambda _root, map_config: HighDMapProvider(map_config),
)


def _levelx_config(
    *,
    lane_change: bool = False,
    map_config: MapConfig | None = None,
) -> DatasetConfig:
    return DatasetConfig(
        scenes=scenes_config(
            horizon_frames=175,
            sample_time=1 / 25,
            window_step=25,
            resample=linear_resample(up=2, down=5),
            lane_change=lane_change_sampling(required_lane_changes=3, negative_keep_every=3)
            if lane_change
            else None,
        ),
        screening=minimum_observations_screening(2),
        map=map_config or MapConfig(extraction=FullMapExtraction()),
    )


def _levelx_spec(
    name: str,
    loader_cls: type[LevelXDataLoader],
    default_config: DatasetConfig,
    *,
    min_frames: int,
    max_frames: int,
    map_provider_factory: MapProviderFactory = _open_levelx_osm_resources,
    time_block_split: bool = True,
) -> DatasetDescriptor:
    return DatasetDescriptor(
        name=name,
        loader_cls=loader_cls,
        default_config=default_config,
        tasks={"benchmark": benchmark_task(default_config.scenes, prediction_origin=50)},
        default_task="benchmark",
        native_schema=loader_cls.native_trajectory_schema(),
        map_provider_factory=map_provider_factory,
        feature_support=DatasetFeatureSupport(
            map=True,
            lane_change_sampling=default_config.scenes.lane_change is not None,
        ),
        split_support=DatasetSplitSupport(source=True, time_block=time_block_split),
        temporal_support=temporal_support(
            source_unit="recording",
            min_frames=min_frames,
            max_frames=max_frames,
            enabled_by_default=True,
        ),
    )


DATASET_DESCRIPTORS = {
    "highd": _levelx_spec(
        "highd",
        HighDLoader,
        _levelx_config(
            lane_change=True,
            map_config=MapConfig(extraction=FullMapExtraction(), interpolation_distance=10),
        ),
        min_frames=9729,
        max_frames=31274,
        map_provider_factory=_open_highd_resources,
        time_block_split=False,
    ),
    "ind": _levelx_spec(
        "ind",
        StandardLevelXLoader,
        _levelx_config(),
        min_frames=16192,
        max_frames=33207,
    ),
    "exid": _levelx_spec(
        "exid",
        ExiDLoader,
        _levelx_config(lane_change=True),
        min_frames=1332,
        max_frames=43534,
    ),
    "round": _levelx_spec(
        "round",
        StandardLevelXLoader,
        _levelx_config(),
        min_frames=11024,
        max_frames=31240,
    ),
    "unid": _levelx_spec(
        "unid",
        StandardLevelXLoader,
        _levelx_config(),
        min_frames=8095,
        max_frames=28658,
    ),
}
