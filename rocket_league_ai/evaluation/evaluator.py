"""An evaluation plays a published checkpoint and records what it measured."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from rocket_league_ai.config.models import ExperimentConfig
from rocket_league_ai.evaluation.results import (
    EvaluationError,
    EvaluationResult,
    EvaluationSettings,
    ResultStore,
    evaluate,
)


def results_store(experiment_root: str | Path) -> ResultStore:
    """Where one experiment's evaluation results live."""
    return ResultStore(Path(experiment_root) / "evaluations")


def run_evaluation(
    config: ExperimentConfig,
    checkpoint: str,
    *,
    experiment_root: str | Path,
    settings: EvaluationSettings | None = None,
    environment: Any = None,
    policy: Any = None,
) -> EvaluationResult:
    """Evaluate one checkpoint without training it.

    ``environment`` and ``policy`` are only passed in tests, where the simulation
    and the actor are stood in for; a real run builds both from the experiment and
    the checkpoint.
    """
    from rocket_league_ai.environment.factory import build_env
    from rocket_league_ai.observer.policy import SnapshotPolicy
    from rocket_league_ai.observer.snapshot import (
        checkpoints_directory,
        resolve_checkpoint,
    )
    from rocket_league_ai.rewards.registry import build_reward_function

    settings = settings or EvaluationSettings(
        episodes=config.evaluation.episodes,
        opponent=config.evaluation.opponent,
        seed=config.evaluation.seed,
        team_size=config.environment.team_size,
    )
    problems = settings.issues()
    if problems:
        raise EvaluationError("; ".join(problems))

    metadata = resolve_checkpoint(checkpoints_directory(experiment_root), checkpoint, experiment=config.name)
    built_environment = environment
    built_policy = policy
    try:
        if built_environment is None:
            built_environment = build_env(config.environment, build_reward_function(config.rewards))
        if built_policy is None:
            from rocket_league_ai.environment.factory import probe_spaces

            built_policy = SnapshotPolicy.from_snapshot(config, metadata, probe_spaces(built_environment))
        summary = evaluate(built_environment, built_policy, settings)
    finally:
        if environment is None and built_environment is not None:
            close = getattr(built_environment, "close", None)
            if callable(close):
                close()

    result = EvaluationResult(
        checkpoint=metadata.id,
        experiment=config.name,
        settings=settings,
        summary=summary,
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )
    results_store(experiment_root).save(result)
    return result
