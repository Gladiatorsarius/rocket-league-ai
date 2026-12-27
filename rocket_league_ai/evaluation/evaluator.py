"""An evaluation plays a published checkpoint and records what it measured."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from rocket_league_ai.config.models import EnvironmentConfig, ExperimentConfig
from rocket_league_ai.evaluation.results import (
    EvaluationError,
    EvaluationResult,
    EvaluationSettings,
    EvaluationSummary,
    ResultStore,
    evaluate,
    library_versions,
    utc_now,
)


def results_store(experiment_root: str | Path) -> ResultStore:
    """Where one experiment's evaluation results live."""
    return ResultStore(Path(experiment_root) / "evaluations")


def environment_provenance(config: EnvironmentConfig) -> dict[str, Any]:
    """The environment settings a run was actually built with."""
    return {
        "team_size": config.team_size,
        "spawn_opponents": config.spawn_opponents,
        "tick_skip": config.tick_skip,
        "max_episode_seconds": config.max_episode_seconds,
    }


def run_evaluation(
    config: ExperimentConfig,
    checkpoint: str,
    *,
    experiment_root: str | Path,
    settings: EvaluationSettings | None = None,
    environment: Any = None,
    policy: Any = None,
    on_episode: Callable[[int, EvaluationSummary], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> EvaluationResult:
    """Evaluate one checkpoint without training it.

    ``environment`` and ``policy`` are only passed in tests, where the simulation
    and the actor are stood in for; a real run builds both from the experiment and
    the checkpoint. ``on_episode`` and ``should_stop`` are the evaluation process's
    progress and cancel hooks; a cancelled run raises before anything is recorded.
    """
    from rocket_league_ai.environment.factory import build_env
    from rocket_league_ai.observer.policy import SnapshotPolicy
    from rocket_league_ai.observer.snapshot import (
        checkpoints_directory,
        resolve_checkpoint,
    )
    from rocket_league_ai.rewards.registry import build_reward_function

    if config.environment.spawn_opponents:
        raise EvaluationError(
            "evaluating against spawned opponents is not implemented: nothing would drive the "
            "opponent cars, so the result would not mean anything. Turn spawn_opponents off in "
            "the environment settings to evaluate the learner alone."
        )

    settings = settings or EvaluationSettings(
        episodes=config.evaluation.episodes,
        seed=config.evaluation.seed,
    )
    problems = settings.issues()
    if problems:
        raise EvaluationError("; ".join(problems))

    metadata = resolve_checkpoint(
        checkpoints_directory(experiment_root), checkpoint, experiment=config.name
    )
    built_environment = environment
    built_policy = policy
    try:
        if built_environment is None:
            built_environment = build_env(config.environment, build_reward_function(config.rewards))
        if built_policy is None:
            from rocket_league_ai.environment.factory import probe_spaces

            built_policy = SnapshotPolicy.from_snapshot(
                config, metadata, probe_spaces(built_environment)
            )
        summary = evaluate(
            built_environment,
            built_policy,
            settings,
            on_episode=on_episode,
            should_stop=should_stop,
        )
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
        created_at=utc_now(),
        environment=environment_provenance(config.environment),
        library_versions=library_versions(),
    )
    results_store(experiment_root).save(result)
    return result
