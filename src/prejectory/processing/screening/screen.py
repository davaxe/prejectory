"""ScreeningRuleSet containers, declarative configs, and application helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import polars as pl

from prejectory.processing.columns import AGENT_ID
from prejectory.processing.screening.agent import (
    AgentCheckRule,
    invalid_agent_tolerance_expr,
    passing_requirement_expr,
)
from prejectory.processing.screening.base import AgentCheckRuleBase, Rule, ScreeningContext
from prejectory.processing.screening.cleanup import CleanupRule, PruneByRule
from prejectory.processing.screening.scene import SceneCheckRule  # ruff: ignore[typing-only-first-party-import]

if TYPE_CHECKING:
    from collections.abc import Iterable

    from prejectory.config.models import ScreeningConfig
    from prejectory.processing.screening.base import CleanupRuleBase


RELATIVE_FRAME_COLUMN: Final[str] = "_screening_relative_frame"


@dataclass(frozen=True, slots=True)
class CleanupSceneStats:
    """Cleanup statistics for one candidate scene across all cleanup rules."""

    rows_before: int
    rows_after: int
    agents_before: int
    agents_after: int

    @property
    def rows_removed(self) -> int:
        """Number of rows removed across all cleanup rules."""
        return self.rows_before - self.rows_after

    @property
    def agents_removed(self) -> int:
        """Number of agents fully removed across all cleanup rules."""
        return self.agents_before - self.agents_after


@dataclass(frozen=True, slots=True)
class ScreeningResult:
    """Structured result from screening one candidate scene."""

    frame: pl.DataFrame
    passes_scene: bool
    cleanup: CleanupSceneStats | None = None
    passed_agent_ids: frozenset[int] | None = None
    """Agents passing every agent rule; not computed (`None`) for rejected scenes."""


@dataclass(slots=True, frozen=True)
class ScreeningRuleSet:
    """Collection of cleanup and check rules used during screening."""

    cleanup_rules: tuple[CleanupRule, ...] = ()
    scene_rules: tuple[SceneCheckRule, ...] = ()
    agent_rules: tuple[AgentCheckRule, ...] = ()

    def __post_init__(self) -> None:
        """Validate that all rules have unique names."""
        seen: set[str] = set()
        for rule in (*self.cleanup_rules, *self.scene_rules, *self.agent_rules):
            name = rule.name()
            if name in seen:
                msg = f"Duplicate rule name: {name}"
                raise ValueError(msg)
            seen.add(name)

    @classmethod
    def define(
        cls,
        cleanup_rules: Iterable[CleanupRule | AgentCheckRule] = (),
        scene_rules: Iterable[SceneCheckRule] = (),
        agent_rules: Iterable[AgentCheckRule] = (),
    ) -> ScreeningRuleSet:
        """Return a new ScreeningRuleSet instance with the given rules, validating uniqueness."""
        rules: list[CleanupRule] = []
        for rule in cleanup_rules:
            if isinstance(rule, AgentCheckRuleBase):
                rules.append(PruneByRule(agent_rule=rule))  # ty: ignore[invalid-argument-type]
            else:
                rules.append(rule)
        return cls(
            cleanup_rules=tuple(rules),
            scene_rules=tuple(scene_rules),
            agent_rules=tuple(agent_rules),
        )

    @classmethod
    def from_config(cls, config: ScreeningConfig) -> ScreeningRuleSet:
        """Return a ScreeningRuleSet instance compiled from a ScreeningConfig."""
        return cls.define(
            cleanup_rules=_named_rules(config.cleanup),
            scene_rules=_named_rules(config.scenes),
            agent_rules=_named_rules(config.agents),
        )


def _named_rules[RuleT: Rule](entries: dict[str, RuleT]) -> tuple[RuleT, ...]:
    return tuple(rule.model_copy(update={"rule_id": name}) for name, rule in entries.items())


def screen_data(
    data: pl.DataFrame,
    scene_screening: ScreeningRuleSet | None,
) -> ScreeningResult:
    """Apply screening to one candidate scene and return structured metadata.

    Cleanup always runs so its statistics cover every candidate. Scene rules
    are then checked together, and agent rules only run for scenes that pass
    them, since most rejected candidates fail a cheap scene-level rule.
    """
    if scene_screening is None:
        return ScreeningResult(frame=data, passes_scene=True)

    relative_frame_column = _temporary_column_name(data, RELATIVE_FRAME_COLUMN)
    ctx = ScreeningContext(relative_frame_column=relative_frame_column)
    frame = data.with_columns(ScreeningContext().relative_frame().alias(relative_frame_column))
    frame, cleanup_stats = _apply_cleanup_result(frame, scene_screening.cleanup_rules, ctx)

    passes_scene = False
    passed_agent_ids: frozenset[int] | None = None
    if not frame.is_empty() and _all_pass(
        frame, [rule.predicate_expr(ctx) for rule in scene_screening.scene_rules]
    ):
        passes_scene, passed_agent_ids = _evaluate_agent_rules(
            frame, scene_screening.agent_rules, ctx
        )
    frame = frame.drop(relative_frame_column, strict=False)
    return ScreeningResult(
        frame=frame,
        passes_scene=passes_scene,
        cleanup=cleanup_stats,
        passed_agent_ids=passed_agent_ids,
    )


def _apply_cleanup_result(
    data: pl.DataFrame,
    rules: tuple[CleanupRuleBase, ...],
    ctx: ScreeningContext,
) -> tuple[pl.DataFrame, CleanupSceneStats | None]:
    if not rules:
        return data, None

    frame = data
    for rule in rules:
        frame = _filter_cleanup_rule(frame, rule, ctx)

    return frame, CleanupSceneStats(
        rows_before=data.height,
        rows_after=frame.height,
        agents_before=_agent_count(data),
        agents_after=_agent_count(frame),
    )


def _filter_cleanup_rule(
    frame: pl.DataFrame,
    rule: CleanupRuleBase,
    ctx: ScreeningContext,
) -> pl.DataFrame:
    if frame.is_empty():
        return frame
    mask = (
        frame
        .lazy()
        .select(rule.predicate_expr(ctx).fill_null(value=False).alias("_cleanup_keep"))
        .collect()
        .get_column("_cleanup_keep")
    )
    return frame.filter(mask)


def _evaluate_agent_rules(
    frame: pl.DataFrame,
    rules: tuple[AgentCheckRuleBase, ...],
    ctx: ScreeningContext,
) -> tuple[bool, frozenset[int] | None]:
    """Return whether a non-empty scene passes all agent rules, and the passing agents."""
    if not rules:
        return True, _agent_ids(frame)

    agent_pass_exprs: list[pl.Expr] = []
    scene_pass_exprs: list[pl.Expr] = []
    for rule in rules:
        agent_pass, scene_pass = _agent_rule_exprs(rule, ctx)
        agent_pass_exprs.append(agent_pass)
        scene_pass_exprs.append(scene_pass)

    if not _all_pass(frame, scene_pass_exprs):
        return False, None

    agent_rule_valid_column = "_prejectory_agent_rule_valid"
    passed_agent_column = "_prejectory_passed_agent"
    passed_frame = (
        frame
        .lazy()
        .with_columns(_and_all(agent_pass_exprs).alias(agent_rule_valid_column))
        .with_columns(
            ctx.over_agent_window(pl.col(agent_rule_valid_column).any()).alias(passed_agent_column),
        )
        .select(pl.col(AGENT_ID), pl.col(passed_agent_column))
        .collect()
        .filter(pl.col(passed_agent_column))
    )
    passed_agent_ids = frozenset(
        int(agent_id) for agent_id in passed_frame.get_column(AGENT_ID).unique()
    )
    return True, passed_agent_ids


def _all_pass(frame: pl.DataFrame, exprs: list[pl.Expr]) -> bool:
    """Return whether the first value of every predicate is true, in one query.

    A predicate with no values or a null first value fails.
    """
    if not exprs:
        return True
    result = frame.select([
        expr.fill_null(value=False).first().alias(f"_prejectory_check_{index}")
        for index, expr in enumerate(exprs)
    ])
    return all(value is True for value in result.row(0))


def _agent_count(frame: pl.DataFrame) -> int:
    if frame.is_empty():
        return 0
    return int(frame.get_column(AGENT_ID).n_unique())


def _agent_ids(frame: pl.DataFrame) -> frozenset[int]:
    return frozenset(int(agent_id) for agent_id in frame.get_column(AGENT_ID).unique())


def _temporary_column_name[DataFrameT: (pl.DataFrame, pl.LazyFrame)](
    data: DataFrameT, base_name: str
) -> str:
    schema_names = (
        data.collect_schema().names() if isinstance(data, pl.LazyFrame) else data.schema.names()
    )
    if base_name not in schema_names:
        return base_name
    index = 1
    while f"{base_name}_{index}" in schema_names:
        index += 1
    return f"{base_name}_{index}"


def _agent_rule_exprs(rule: AgentCheckRuleBase, ctx: ScreeningContext) -> tuple[pl.Expr, pl.Expr]:
    scope = ctx.selector_mask(rule.selector)
    scoped_agent_count = ctx.retained_agent_count(rule.selector)

    agent_pass = pl.when(scope).then(rule.predicate_expr(ctx)).otherwise(pl.lit(value=True))
    invalid_agents = pl.col(AGENT_ID).filter(scope & ~agent_pass).n_unique()
    invalid_fraction = (
        pl.when(scoped_agent_count > 0).then(invalid_agents / scoped_agent_count).otherwise(0.0)
    )
    passing_agents = pl.col(AGENT_ID).filter(scope & agent_pass).n_unique()
    passing_fraction = (
        pl.when(scoped_agent_count > 0).then(passing_agents / scoped_agent_count).otherwise(0.0)
    )
    tolerance_expr = (
        pl.lit(value=True)
        if rule.tolerance is None and rule.require is not None
        else invalid_agent_tolerance_expr(
            rule.tolerance,
            invalid_agents=invalid_agents,
            invalid_fraction=invalid_fraction,
        )
    )
    tolerance_pass = (
        pl.when(scoped_agent_count > 0).then(tolerance_expr).otherwise(pl.lit(value=True))
    )
    scene_pass = pl.all_horizontal(
        tolerance_pass,
        passing_requirement_expr(
            rule.require,
            passing_agents=passing_agents,
            passing_fraction=passing_fraction,
        ),
    )
    return agent_pass, scene_pass


def _and_all(exprs: list[pl.Expr]) -> pl.Expr:
    return pl.lit(value=True) if not exprs else pl.all_horizontal(*exprs)
