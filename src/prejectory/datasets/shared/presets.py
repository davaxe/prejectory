"""Small helpers for explicit dataset descriptor definitions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from prejectory.config.models import (
    LaneChangeConfig,
    PredictionTaskConfig,
    ResampleConfig,
    ScenesConfig,
    ScreeningConfig,
    WindowConfig,
)
from prejectory.datasets.registry import (
    DatasetTemporalSupport,
    DatasetWindowingSupport,
    FrameBounds,
)
from prejectory.processing.screening.agent import MinObservations
from prejectory.processing.screening.cleanup import PruneByRule

if TYPE_CHECKING:
    from prejectory.datasets.registry import FrameBoundConfidence, SourceTemporalUnit


def minimum_observations_screening(minimum: int) -> ScreeningConfig:
    """Return the standard screening used by built-in dataset descriptors.

    Agents with fewer than `minimum` observations are removed from each scene.
    """
    return ScreeningConfig(
        cleanup={"min_observations": PruneByRule(agent_rule=MinObservations(minimum=minimum))},
    )


def lane_change_sampling(
    *, required_lane_changes: int, negative_keep_every: int
) -> LaneChangeConfig:
    """Return the lane-change sampling config used by highway-style datasets."""
    return LaneChangeConfig(
        persist=2,
        required_lane_changes=required_lane_changes,
        negative_keep_every=negative_keep_every,
    )


def linear_resample(up: int, down: int = 1) -> ResampleConfig:
    """Return a linear resampling config."""
    return ResampleConfig(method="linear", up=up, down=down)


def scenes_config(
    *,
    horizon_frames: int,
    sample_time: float,
    window_step: int | None = None,
    resample: ResampleConfig | None = None,
    lane_change: LaneChangeConfig | None = None,
) -> ScenesConfig:
    """Build an explicit `ScenesConfig` while keeping descriptor defaults concise."""
    return ScenesConfig(
        horizon_frames=horizon_frames,
        sample_time=sample_time,
        window=WindowConfig(step=window_step) if window_step is not None else None,
        resample=resample,
        lane_change=lane_change,
    )


def benchmark_task(
    scenes: ScenesConfig,
    *,
    prediction_origin: int,
) -> PredictionTaskConfig:
    """Build a benchmark prediction task ending at a descriptor's scene horizon."""
    return PredictionTaskConfig(
        prediction_origin=prediction_origin,
        prediction_end=scenes.horizon_frames,
    )


def temporal_support(
    *,
    source_unit: SourceTemporalUnit,
    min_frames: int,
    max_frames: int,
    enabled_by_default: bool,
    confidence: FrameBoundConfidence = "observed",
) -> DatasetTemporalSupport:
    """Build standard temporal-support metadata from known source frame bounds."""
    return DatasetTemporalSupport(
        source_unit=source_unit,
        source_frame_bounds=FrameBounds(
            min_frames=min_frames,
            max_frames=max_frames,
            confidence=confidence,
        ),
        windowing=DatasetWindowingSupport(
            enabled_by_default=enabled_by_default,
            default_policy="strict",
            supported_policies=("strict", "anchored", "partial"),
            max_window_frames=max_frames,
            validation="error",
        ),
    )
