# ty: ignore[invalid-assignment, invalid-explicit-return]
# Work around lost constrained DataFrameT relationships in ty.
# https://github.com/astral-sh/ty/issues/688

"""Block-oriented transforms used for temporal split assignment."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Sequence


def cumulative_blocks[DataFrameT: (pl.DataFrame, pl.LazyFrame)](
    data: DataFrameT,
    weights: Sequence[float],
    *,
    time_column: str = "frame",
    gap: int = 0,
    partition_column: str = "block",
) -> DataFrameT:
    """Assign contiguous temporal partitions to a DataFrame.

    Rows that fall into a gap are removed and the time column is offset to
    start from zero inside each partition. If the gaps leave no usable frames,
    every row falls into a gap and the result is empty.

    Parameters
    ----------
    data : DataFrameT
        Input DataFrame to partition.
    weights : Sequence[float]
        Relative weights for each partition. The number of partitions is
        determined by the length of this sequence.
    time_column : str, optional
        Name of the time column used for temporal partitioning.
    gap : int, optional
        Number of excluded timesteps inserted between adjacent partitions.
    partition_column : str, optional
        Name of the output partition-id column.

    Returns
    -------
    DataFrameT
        DataFrame with an additional partition-id column indicating the assigned
        partition for each row, and the time column offset to start from zero
        inside each partition.

    Examples
    --------
    >>> df = pl.DataFrame({
    ...     "frame": [0, 1, 2, 3, 4, 5, 6, 7],
    ...     "agent_id": [1, 1, 1, 1, 2, 2, 2, 2],
    ...     "value": [11, 12, 13, 14, 20, 21, 22, 23],
    ... })
    >>> cumulative_blocks(df, weights=[0.5, 0.5], time_column="frame", gap=2)
    shape: (6, 4)
    ┌───────┬──────────┬───────┬───────┐
    │ frame ┆ agent_id ┆ value ┆ block │
    │ ---   ┆ ---      ┆ ---   ┆ ---   │
    │ i64   ┆ i64      ┆ i64   ┆ i64   │
    ╞═══════╪══════════╪═══════╪═══════╡
    │ 0     ┆ 1        ┆ 11    ┆ 0     │
    │ 1     ┆ 1        ┆ 12    ┆ 0     │
    │ 2     ┆ 1        ┆ 13    ┆ 0     │
    │ 0     ┆ 2        ┆ 21    ┆ 1     │
    │ 1     ┆ 2        ┆ 22    ┆ 1     │
    │ 2     ┆ 2        ┆ 23    ┆ 1     │
    └───────┴──────────┴───────┴───────┘
    """
    weight_sum: float = sum(weights)
    weights_n: list[float] = [w / weight_sum for w in weights]

    min_t: pl.Expr = pl.col(time_column).min()
    max_t: pl.Expr = pl.col(time_column).max()
    usable = max_t - min_t + 1 - max(0, len(weights) - 1) * gap
    s: float = 0.0
    cuts: list[pl.Expr] = [pl.lit(0.0)]
    for w in weights_n:
        s += w
        cuts.append((s * usable).round())
    cuts[-1] = usable

    starts = [a + i * gap for i, a in enumerate(cuts[:-1])]
    ends = [b + i * gap for i, b in enumerate(cuts[1:])]

    offset = pl.col(time_column) - min_t
    in_partition = pl.any_horizontal(*[
        ((offset >= start) & (offset < end)) for start, end in zip(starts, ends, strict=True)
    ])

    partition = pl.sum_horizontal(*[(offset >= end).cast(pl.Int64) for end in ends[:-1]])
    data = data.with_columns(
        pl.when(in_partition).then(partition).otherwise(None).alias(partition_column),
    )

    start_expr = pl.coalesce(*[
        pl.when(pl.col(partition_column) == i).then(start) for i, start in enumerate(starts)
    ])
    data = data.with_columns(
        (pl.col(time_column) - min_t - start_expr).cast(pl.Int64).alias(time_column),
    )

    if gap > 0:
        data = data.filter(pl.col(partition_column).is_not_null())

    return data


def shuffled_blocks[DataFrameT: (pl.DataFrame, pl.LazyFrame)](
    data: DataFrameT,
    weights: Sequence[float],
    n_segments: int,
    *,
    time_column: str = "frame",
    gap: int = 0,
    seed: int | None = None,
    assignment_column: str = "block",
    segment_column: str = "unit",
) -> DataFrameT:
    """Assign shuffled split labels to contiguous temporal segments.

    This first creates equally sized contiguous segments, optionally separated
    by gaps, and then deterministically routes each segment to a weighted split
    assignment.

    Parameters
    ----------
    data : DataFrameT
        Input DataFrame to partition and assign.
    weights : Sequence[float]
        Relative weights for each output assignment.
    n_segments : int
        Number of contiguous temporal segments created before shuffling them
        into split assignments.
    time_column : str, optional
        Name of the time column used for temporal partitioning.
    gap : int, optional
        Number of excluded timesteps inserted between adjacent segments.
    seed : int or None, optional
        Random seed used for the deterministic weighted assignment.
    assignment_column : str, optional
        Name of the output assignment column.
    segment_column : str, optional
        Name of the intermediate contiguous segment-id column.

    Returns
    -------
    DataFrameT
        DataFrame with both the contiguous segment id and the shuffled
        assignment column. Split assignments are allocated from a deterministic
        shuffle of the segment ids using rounded cumulative quotas, so each
        split receives a segment count that tracks the requested weights as
        closely as possible.
    """
    data_segments = cumulative_blocks(
        data,
        weights=[1.0] * n_segments,
        time_column=time_column,
        gap=gap,
        partition_column=segment_column,
    )
    return _assign_weighted_groups(
        data_segments,
        group_column=segment_column,
        weights=weights,
        out_col=assignment_column,
        seed=seed,
    )


def _assign_weighted_groups[DataFrameT: (pl.DataFrame, pl.LazyFrame)](
    data: DataFrameT,
    group_column: str,
    weights: Sequence[float],
    *,
    out_col: str,
    seed: int | None = None,
) -> DataFrameT:
    hash_seed = seed if seed is not None else random.randint(0, 2**64 - 1)  # ruff: ignore[suspicious-non-cryptographic-random-usage]
    unique_groups = data.select(group_column).unique()
    if isinstance(unique_groups, pl.LazyFrame):
        # The number of unique groups is needed to allocate the counts.
        unique_groups = unique_groups.collect()

    shuffled_groups = unique_groups.with_columns(
        pl.struct(pl.col(group_column)).hash(seed=hash_seed).alias("_shuffle_key"),
    ).sort("_shuffle_key")
    counts = _allocate_group_counts(shuffled_groups.height, weights)
    values = [group for group, count in enumerate(counts) for _ in range(count)]
    assignments = shuffled_groups.select(group_column).with_columns(
        pl.Series(name=out_col, values=values),
    )
    if isinstance(data, pl.LazyFrame):
        return data.join(assignments.lazy(), on=group_column, how="left")
    return data.join(assignments, on=group_column, how="left")


def _allocate_group_counts(total_items: int, weights: Sequence[float]) -> list[int]:
    if total_items <= 0:
        return [0] * len(weights)

    total_weight = float(sum(weights))
    normalized_weights = [weight / total_weight for weight in weights]
    exact_counts = [weight * total_items for weight in normalized_weights]
    counts = [int(count) for count in exact_counts]
    remaining = total_items - sum(counts)

    fractional_order = sorted(
        range(len(weights)),
        key=lambda index: (-(exact_counts[index] - counts[index]), index),
    )
    for index in fractional_order[:remaining]:
        counts[index] += 1

    return counts
