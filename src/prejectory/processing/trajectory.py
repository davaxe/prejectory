"""Trajectory scene preparation around the explicit screening boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from prejectory.config.models import ShuffledTimeBlockAssign, TimeBlockAssign
from prejectory.core import functional as f
from prejectory.core.functional import ResampleMethod, ResampleSpec
from prejectory.processing.columns import AGENT_ID, FRAME
from prejectory.processing.screening.screen import ScreeningRuleSet, screen_data

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from prejectory.config.models import ScenesConfig
    from prejectory.processing.models import SplitAssignmentPlan, TrajectoryPipelinePlan
    from prejectory.processing.screening.screen import ScreeningResult


_SPLIT_PARTITION_COLUMN = "_split_partition"
_SCENE_ID_COLUMN = "_scene_id"
_WINDOW_INDEX_COLUMN = "window_index"

_LANE_ID_COLUMN = "lane_id"
_LANE_CHANGE_EVENT_COLUMN = "valid_lane_change"
_SCENE_LANE_CHANGE_COUNT_COLUMN = "_scene_lane_change_count"

_RAW_SPLIT_ASSIGNMENT_COLUMN = "_split_assignment"
_RAW_SPLIT_PARTITION_COLUMN = "_split_partition_raw"
_RAW_SPLIT_SEGMENT_COLUMN = "_split_segment"


@dataclass(frozen=True, slots=True)
class TrajectoryProcessingStages:
    """Runtime-oriented trajectory processing split around screening."""

    state: _TrajectoryProcessingState
    screening: ScreeningRuleSet | None

    def iter_prescreen_frames(self, frame: pl.LazyFrame | pl.DataFrame) -> Iterator[pl.DataFrame]:
        """Yield candidate scene frames ready for structured screening."""
        current = _as_lazy(frame)
        current = _apply_split_partition(current, self.state)
        current = _mark_lane_changes(current, self.state)
        current = _apply_window(current, self.state)
        current = _attach_scene_id(current, self.state)
        yield from _collect_non_empty(_iter_candidate_frames(current, self.state))

    def drops_before_screening(self, frame: pl.DataFrame) -> bool:
        """Return whether lane-change sampling drops this candidate whatever screening keeps.

        Cleanup only removes rows, so a candidate with too few lane-change
        events before screening cannot become a positive scene after it. If it
        is not a kept negative either, `iter_output_frames` would drop it, and
        screening it is wasted work.
        """
        config = self.state.scenes.lane_change
        scene_id_column = self.state.scene_id_column
        if (
            config is None
            or scene_id_column is None
            or not _uses_lane_change_sampling(self.state.plan)
        ):
            return False
        if frame.is_empty() or frame[scene_id_column][0] % config.negative_keep_every == 0:
            return False
        return frame[_LANE_CHANGE_EVENT_COLUMN].sum() < config.required_lane_changes

    def screen(self, frame: pl.DataFrame) -> ScreeningResult:
        """Screen one candidate scene frame and return structured metadata."""
        return screen_data(frame, scene_screening=self.screening)

    def iter_output_frames(self, frame: pl.DataFrame) -> Iterator[pl.DataFrame]:
        """Yield post-screening frames ready for output routing."""
        current = frame.lazy()
        current = _filter_lane_change_scenes(current, self.state)
        current = _resample_output(current, self.state)

        # Candidates from `iter_prescreen_frames` hold exactly one scene; only
        # regroup frames that really hold several.
        scene_id_column = self.state.scene_id_column
        frames: Iterable[pl.LazyFrame]
        if scene_id_column is None or frame.get_column(scene_id_column).n_unique() <= 1:
            frames = (current,)
        else:
            frames = _iter_grouped_lazyframes(current, scene_id_column)

        if self.state.drop_columns:
            frames = (
                frame.select(pl.all().exclude(list(self.state.drop_columns))) for frame in frames
            )

        yield from _collect_non_empty(frames)


def build_trajectory_processing_stages(
    plan: TrajectoryPipelinePlan,
) -> TrajectoryProcessingStages:
    """Build trajectory-processing stages with screening as a runtime boundary."""
    state = _compile_state(plan)
    screening = (
        ScreeningRuleSet.from_config(state.plan.screening)
        if state.plan.screening is not None
        else None
    )
    return TrajectoryProcessingStages(state=state, screening=screening)


@dataclass(frozen=True, slots=True)
class _TrajectoryProcessingState:
    plan: TrajectoryPipelinePlan
    split_columns: tuple[str, ...]
    window_group_columns: tuple[str, ...]
    scene_key_columns: tuple[str, ...]
    scene_id_column: str | None
    drop_columns: tuple[str, ...]

    @property
    def scenes(self) -> ScenesConfig:
        return self.plan.scenes

    @property
    def assignment_request(self) -> SplitAssignmentPlan | None:
        return self.plan.assignment


def _compile_state(
    plan: TrajectoryPipelinePlan,
) -> _TrajectoryProcessingState:
    if plan.scenes.lane_change is not None and plan.scenes.window is None:
        msg = "Lane-change sampling requires window sampling to be enabled."
        raise ValueError(msg)

    assignment_request = plan.assignment
    split_columns = (
        (_SPLIT_PARTITION_COLUMN,)
        if assignment_request is not None
        and assignment_request.strategy in {"time", "shuffled-time"}
        else ()
    )
    window_group_columns = split_columns
    has_window = plan.scenes.window is not None
    scene_key_columns = (
        (*window_group_columns, _WINDOW_INDEX_COLUMN) if has_window else window_group_columns
    )
    scene_id_column = (
        _SCENE_ID_COLUMN if scene_key_columns or _uses_lane_change_sampling(plan) else None
    )
    drop_columns = (
        *((_WINDOW_INDEX_COLUMN,) if has_window else ()),
        *split_columns,
        *((scene_id_column,) if scene_id_column is not None else ()),
    )

    return _TrajectoryProcessingState(
        plan=plan,
        split_columns=split_columns,
        window_group_columns=window_group_columns,
        scene_key_columns=scene_key_columns,
        scene_id_column=scene_id_column,
        drop_columns=drop_columns,
    )


def _uses_lane_change_sampling(plan: TrajectoryPipelinePlan) -> bool:
    config = plan.scenes.lane_change
    return config is not None and config.negative_keep_every != 1


def _as_lazy(frame: pl.LazyFrame | pl.DataFrame) -> pl.LazyFrame:
    return frame.lazy() if isinstance(frame, pl.DataFrame) else frame


def _collect_non_empty(frames: Iterable[pl.LazyFrame]) -> Iterator[pl.DataFrame]:
    for frame in frames:
        collected = frame.collect()
        if not collected.is_empty():
            yield collected


def _apply_split_partition(frame: pl.LazyFrame, state: _TrajectoryProcessingState) -> pl.LazyFrame:
    if not state.split_columns or state.assignment_request is None:
        return frame

    return _split_partition_frame(
        frame,
        state.assignment_request,
        time_column=FRAME,
        partition_column=state.split_columns[0],
    )


def _mark_lane_changes(frame: pl.LazyFrame, state: _TrajectoryProcessingState) -> pl.LazyFrame:
    config = state.scenes.lane_change
    if config is None or not _uses_lane_change_sampling(state.plan):
        return frame

    return f.valid_lane_change(
        frame,
        persist=config.persist,
        margin_before=config.margin_before,
        margin_after=config.margin_after,
        frame_column=FRAME,
        agent_id_column=AGENT_ID,
        lane_id_column=_LANE_ID_COLUMN,
        group_by=list(state.window_group_columns) or None,
        valid_column=_LANE_CHANGE_EVENT_COLUMN,
    )


def _apply_window(frame: pl.LazyFrame, state: _TrajectoryProcessingState) -> pl.LazyFrame:
    window_spec = state.scenes.window
    if window_spec is None:
        return frame

    return f.sliding_window(
        frame,
        window_size=state.scenes.horizon_frames,
        step_size=window_spec.step,
        policy=window_spec.policy,
        group_by=list(state.window_group_columns) or None,
        sliding_col=FRAME,
    )


def _attach_scene_id(frame: pl.LazyFrame, state: _TrajectoryProcessingState) -> pl.LazyFrame:
    scene_id_column = state.scene_id_column
    if scene_id_column is None:
        return frame

    if not state.scene_key_columns:
        return frame.with_columns(pl.lit(0).cast(pl.UInt32).alias(scene_id_column))

    return (
        frame
        .with_row_index("_scene_row_order")
        .with_columns(
            pl
            .col("_scene_row_order")
            .min()
            .over(list(state.scene_key_columns))
            .alias("_scene_first_row"),
        )
        .with_columns(
            (pl.col("_scene_first_row").rank("dense") - 1).cast(pl.UInt32).alias(scene_id_column),
        )
        .drop("_scene_row_order", "_scene_first_row")
    )


def _iter_candidate_frames(
    frame: pl.LazyFrame,
    state: _TrajectoryProcessingState,
) -> Iterable[pl.LazyFrame]:
    if state.scene_id_column is None:
        return (frame,)
    return _iter_grouped_lazyframes(frame, state.scene_id_column)


def _filter_lane_change_scenes(
    frame: pl.LazyFrame,
    state: _TrajectoryProcessingState,
) -> pl.LazyFrame:
    config = state.scenes.lane_change
    if config is None or not _uses_lane_change_sampling(state.plan):
        return frame

    scene_id_column = state.scene_id_column
    if scene_id_column is None:
        msg = "Lane-change sampling requires scene IDs."
        raise ValueError(msg)

    is_positive = (
        pl.col(_SCENE_LANE_CHANGE_COUNT_COLUMN).fill_null(value=0) >= config.required_lane_changes
    )
    keep_negative = (pl.col(scene_id_column) % config.negative_keep_every) == 0

    return (
        frame
        .with_columns(
            pl
            .col(_LANE_CHANGE_EVENT_COLUMN)
            .sum()
            .over(scene_id_column)
            .alias(_SCENE_LANE_CHANGE_COUNT_COLUMN),
        )
        .filter(is_positive | keep_negative)
        .select(pl.all().exclude(_LANE_CHANGE_EVENT_COLUMN, _SCENE_LANE_CHANGE_COUNT_COLUMN))
    )


def _resample_output(frame: pl.LazyFrame, state: _TrajectoryProcessingState) -> pl.LazyFrame:
    group_by = [AGENT_ID]
    if state.scene_id_column is not None:
        group_by.insert(0, state.scene_id_column)

    return f.resample(
        frame,
        _compile_resample_config(state) or ResampleSpec(),
        frame_column=FRAME,
        group_by=group_by,
        time_origin_by=(state.scene_id_column if state.scene_id_column is not None else ()),
    )


def _compile_resample_config(state: _TrajectoryProcessingState) -> ResampleSpec | None:
    resample_config = state.scenes.resample
    if resample_config is None:
        return None

    return ResampleSpec(
        up=resample_config.up,
        down=resample_config.down,
        sample_time=state.scenes.sample_time,
        coordinates=resample_config.coordinates,
        method=ResampleMethod(resample_config.method),
        max_gap=resample_config.max_gap,
        emit_velocity=resample_config.emit_velocity,
        emit_acceleration=resample_config.emit_acceleration,
    )


def _iter_grouped_lazyframes(
    frame: pl.LazyFrame,
    by: str,
    batch_size: int = 100_000,
) -> Iterator[pl.LazyFrame]:
    """Yield one lazy frame per run of equal `by` values, streaming in batches."""
    pending: pl.DataFrame | None = None
    for collected_batch in frame.collect_batches(chunk_size=batch_size, maintain_order=True):
        batch = collected_batch
        if pending is not None:
            batch = pl.concat([pending, batch], how="vertical")
            pending = None
        if batch.is_empty():
            continue

        last_key_mask = pl.col(by).eq_missing(batch[by][-1])
        complete = batch.filter(~last_key_mask)
        pending = batch.filter(last_key_mask)
        if not complete.is_empty():
            yield from _yield_partitions(complete, by)

    if pending is not None and not pending.is_empty():
        yield from _yield_partitions(pending, by)


def _yield_partitions(frame: pl.DataFrame, by: str) -> Iterator[pl.LazyFrame]:
    for part in frame.partition_by(by, maintain_order=True, as_dict=False):
        yield part.lazy()


def _split_partition_frame(
    frame: pl.LazyFrame,
    request: SplitAssignmentPlan,
    *,
    time_column: str,
    partition_column: str,
) -> pl.LazyFrame:
    split_labels = {i: split.value for i, split in enumerate(request.active_splits())}
    config = request.config
    weights = request.active_weights()

    if isinstance(config, TimeBlockAssign):
        partitioned = f.cumulative_blocks(
            frame,
            weights=weights,
            time_column=time_column,
            gap=config.gap,
            partition_column=_RAW_SPLIT_PARTITION_COLUMN,
        )
        split_source_column = partition_source_column = _RAW_SPLIT_PARTITION_COLUMN
    elif isinstance(config, ShuffledTimeBlockAssign):
        partitioned = f.shuffled_blocks(
            frame,
            weights=weights,
            n_segments=config.segments,
            time_column=time_column,
            gap=config.gap,
            assignment_column=_RAW_SPLIT_ASSIGNMENT_COLUMN,
            segment_column=_RAW_SPLIT_SEGMENT_COLUMN,
            seed=request.seed,
        )
        split_source_column = _RAW_SPLIT_ASSIGNMENT_COLUMN
        partition_source_column = _RAW_SPLIT_SEGMENT_COLUMN
    else:
        return frame

    return partitioned.with_columns(
        pl.col(split_source_column).replace_strict(split_labels).alias("split"),
        pl.col(partition_source_column).alias(partition_column),
    ).select(pl.all().exclude(list({split_source_column, partition_source_column})))
