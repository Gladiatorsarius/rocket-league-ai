"""A real evaluation, in its own process, driven by the supervisor.

This is the end-to-end case the review asked for: the supervisor starts the
evaluation module as a subprocess, progress arrives as protocol events, and a
cancel reaches the process and stops the run without recording anything.

It needs torch and the RocketSim engine, so it skips where they are missing.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from rocket_league_ai.communication.messages import Message
from rocket_league_ai.supervisor.supervisor import Supervisor

pytest.importorskip("torch")
pytest.importorskip("rlgym")


def build_experiment(tmp_path: Path) -> Path:
    """An experiment with a published checkpoint, in the spaces a real env has."""
    from rocket_league_ai.config.io import save_config
    from rocket_league_ai.config.models import (
        EnvironmentConfig,
        ExperimentConfig,
        NetworkConfig,
        RewardComponentConfig,
        RewardConfig,
    )
    from rocket_league_ai.environment.factory import build_env, probe_spaces
    from rocket_league_ai.rewards.registry import build_reward_function
    from rocket_league_ai.training.checkpoints import (
        Architecture,
        CheckpointManager,
        new_metadata,
    )

    fixtures = Path(__file__).parent / "fixtures"
    environment = EnvironmentConfig(
        team_size=1,
        spawn_opponents=False,
        tick_skip=8,
        max_episode_seconds=1.0,
        no_touch_timeout_seconds=1.0,
    )
    rewards = RewardConfig(
        components=(RewardComponentConfig(name="constant", weight=1.0, params={"value": 0.5}),),
        search_paths=(str(fixtures),),
    )
    networks = NetworkConfig(
        actor="standins:build_actor",
        critic="standins:build_critic",
        search_paths=(str(fixtures),),
    )
    config = ExperimentConfig(
        name="e2e", environment=environment, networks=networks, rewards=rewards
    )
    root = tmp_path / "e2e"
    root.mkdir(parents=True, exist_ok=True)
    save_config(config, root / "config.json")

    spaces = probe_spaces(build_env(environment, build_reward_function(rewards)))
    architecture = Architecture(
        actor=networks.actor or "",
        critic=networks.critic or "",
        obs_dim=spaces.obs_dim,
        action_dim=spaces.action_dim,
        action_space=spaces.action_space_type,
    )
    # The snapshot has to be the actor's real weights for these spaces, otherwise the
    # evaluation cannot load it: a stand-in weight named after nothing proves nothing.
    from rocket_league_ai.ai.registry import build_network, discover_networks

    entries = discover_networks(networks.search_paths)
    actor = next(entry for entry in entries if entry.key == networks.actor)
    snapshot = build_network(actor, spaces.obs_dim, spaces.action_dim).state_dict()
    assert snapshot, "the actor has weights to publish"
    CheckpointManager(root / "checkpoints").publish(
        new_metadata("ckpt-0001", "e2e", 5, 512, architecture, config_digest="0" * 64),
        state=dict(snapshot),
        snapshot=dict(snapshot),
    )
    return root


def collect_until(
    supervisor: Supervisor,
    arrived,
    *,
    what: str,
    timeout: float = 120.0,
) -> list[Message]:
    """Poll the supervisor until an event matches, or time out saying what came instead."""
    seen: list[Message] = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        seen.extend(supervisor.poll())
        if any(arrived(event) for event in seen):
            return seen
        if any(event.type == "error" for event in seen):
            return seen
        time.sleep(0.05)
    raise AssertionError(f"no {what!r} within {timeout}s; got {[e.type for e in seen]}")


def collect(supervisor: Supervisor, *, until: str, timeout: float = 120.0) -> list[Message]:
    """Poll the supervisor until an event of the given type arrives, or time out."""
    return collect_until(
        supervisor, lambda event: event.type == until, what=until, timeout=timeout
    )


def result_files(root: Path) -> list[Path]:
    directory = root / "evaluations"
    return sorted(directory.glob("*.json")) if directory.is_dir() else []


def test_a_real_evaluation_runs_under_the_supervisor(tmp_path) -> None:
    root = build_experiment(tmp_path)
    supervisor = Supervisor()
    supervisor.start_evaluation(
        "evaluation",
        str(root / "config.json"),
        "ckpt-0001",
        experiment_root=str(root),
        episodes=2,
        seed=5,
    )
    try:
        events = collect(supervisor, until="evaluation_result")
    finally:
        supervisor.stop_all()

    types = [event.type for event in events]
    assert "evaluation_progress" in types, f"progress never arrived: {types}"
    result = next(event for event in events if event.type == "evaluation_result")
    assert result.payload["checkpoint"] == "ckpt-0001"
    assert result.payload["metrics"]["episodes"] == 2
    assert result_files(root), "the result was recorded next to the experiment"


def test_a_real_evaluation_can_be_cancelled(tmp_path) -> None:
    root = build_experiment(tmp_path)
    supervisor = Supervisor()
    supervisor.start_evaluation(
        "evaluation",
        str(root / "config.json"),
        "ckpt-0001",
        experiment_root=str(root),
        episodes=500,
        seed=5,
    )
    def cancelled(event: Message) -> bool:
        return event.type == "log" and "cancelled" in event.payload.get("message", "")

    try:
        assert collect(supervisor, until="evaluation_progress")
        supervisor.cancel_evaluation("evaluation")
        rest = collect_until(supervisor, cancelled, what="the cancel", timeout=60)
        # Let the process end, and take whatever it said on the way out.
        assert supervisor.worker("evaluation").wait_for_exit(timeout=10) == 0
        rest.extend(supervisor.poll())
    finally:
        supervisor.stop_all()

    assert any(cancelled(event) for event in rest), (
        f"the process never said it was cancelled: {[e.payload for e in rest if e.type == 'log']}"
    )
    assert not any(event.type == "evaluation_result" for event in rest)
    assert result_files(root) == [], "a cancelled run records nothing"


def test_a_real_evaluation_plays_against_a_published_checkpoint(tmp_path) -> None:
    """The opponent is another published checkpoint, frozen, and the run records it."""
    from rocket_league_ai.config.io import load_config
    from rocket_league_ai.evaluation.evaluator import run_evaluation
    from rocket_league_ai.evaluation.results import EvaluationSettings
    from rocket_league_ai.training.checkpoints import CheckpointManager, new_metadata

    root = build_experiment(tmp_path)
    config = load_config(root / "config.json")
    published = CheckpointManager(root / "checkpoints")
    metadata = published.load_metadata("ckpt-0001")
    published.publish(
        new_metadata("ckpt-0002", "e2e", 9, 512, metadata.architecture, config_digest="0" * 64),
        state=dict(published.load_snapshot("ckpt-0001")),
        snapshot=dict(published.load_snapshot("ckpt-0001")),
    )

    result = run_evaluation(
        config,
        "ckpt-0001",
        experiment_root=root,
        settings=EvaluationSettings(episodes=2, seed=5, opponent="ckpt-0002"),
    )

    assert result.settings.opponent == "ckpt-0002"
    assert result.environment["opponent"] == "ckpt-0002"
    assert result.environment["spawn_opponents"] is True, "the run spawned the opponent's cars"
    assert result.summary.episodes == 2
