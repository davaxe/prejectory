from __future__ import annotations

from prejectory.config.models import DatasetConfig, FullMapExtraction, MapConfig
from prejectory.datasets.ngsim.loader import NGSimLoader
from prejectory.datasets.ngsim.maps import NGSimLaneMapBuilder
from prejectory.datasets.registry import (
    DatasetDescriptor,
    DatasetFeatureSupport,
    DatasetSplitSupport,
)
from prejectory.datasets.shared.presets import (
    benchmark_task,
    lane_change_sampling,
    minimum_observations_screening,
    scenes_config,
    temporal_support,
)
from prejectory.datasets.shared.resources import single_shared_map_resource_factory

_DEFAULT_CONFIG = DatasetConfig(
    scenes=scenes_config(
        horizon_frames=70,
        sample_time=0.1,
        window_step=25,
        lane_change=lane_change_sampling(required_lane_changes=3, negative_keep_every=3),
    ),
    screening=minimum_observations_screening(2),
    map=MapConfig(extraction=FullMapExtraction()),
)


def _ngsim_spec(
    name: str, lane_count: int, *, min_frames: int, max_frames: int
) -> DatasetDescriptor:
    lane_ids = range(1, lane_count + 1)
    return DatasetDescriptor(
        name=name,
        loader_cls=NGSimLoader,
        default_config=_DEFAULT_CONFIG,
        tasks={"benchmark": benchmark_task(_DEFAULT_CONFIG.scenes, prediction_origin=20)},
        default_task="benchmark",
        native_schema=NGSimLoader.native_trajectory_schema(),
        map_provider_factory=single_shared_map_resource_factory(
            map_path=lambda root: root,
            build_map=lambda path, config: NGSimLaneMapBuilder(path, lane_ids).build(
                config.min_distance,
                config.interpolation_distance,
            ),
        ),
        feature_support=DatasetFeatureSupport(map=True, lane_change_sampling=True),
        split_support=DatasetSplitSupport(time_block=True),
        temporal_support=temporal_support(
            source_unit="recording",
            min_frames=min_frames,
            max_frames=max_frames,
            enabled_by_default=True,
        ),
    )


DATASET_DESCRIPTORS = {
    "i80": _ngsim_spec("i80", 7, min_frames=7887, max_frames=8738),
    "us101": _ngsim_spec("us101", 8, min_frames=7180, max_frames=8899),
}
