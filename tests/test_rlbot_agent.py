from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from rocket_league_ai.config.io import save_config
from rocket_league_ai.config.models import (
    CheckpointConfig,
    EnvironmentConfig,
    ExperimentConfig,
    NetworkConfig,
    RLBotConfig,
)
from rocket_league_ai.integrations import rlbot_agent
from rocket_league_ai.integrations.rlbot_adapter import ACTION_DIM, DimensionMismatch
from rocket_league_ai.integrations.rlbot_agent import (
    CheckpointIncompatible,
    RLBotUnavailable,
    RLBotVersionMismatch,
    SnapshotPolicy,
    build_agent_class,
    diagnose,
    load_snapshot,
    placement_warning,
    require_rlbot,
    resolve_checkpoint,
    rlbot_status,
    spaces_for,
)

from rlbot_packet_fakes import car, packet

FIXTURES = ("tests/fixtures",)


def config(**overrides) -> ExperimentConfig:
    base = ExperimentConfig(
        name="rlbot test",
        networks=NetworkConfig(actor="standins:build_actor", critic="standins:build_critic", search_paths=FIXTURES),
        checkpoints=CheckpointConfig(directory="checkpoints"),
        rlbot=RLBotConfig(team=0, slot=0),
    )
    return dataclasses.replace(base, **overrides) if overrides else base


def standin_actor(obs_dim: int = 172, action_dim: int = 90):
    from rocket_league_ai.ai.registry import build_network, discover_networks

    entry = next(entry for entry in discover_networks(FIXTURES) if entry.role == "actor")
    return build_network(entry, obs_dim, action_dim)


def write_checkpoint(
    experiment_dir: Path,
    checkpoint_id: str = "cp-0001",
    *,
    obs_dim: int = 172,
    action_dim: int = 90,
    actor: str = "standins:build_actor",
    with_snapshot: bool = True,
    set_latest: bool = True,
    metadata_id: str | None = None,
) -> Path:
    directory = experiment_dir / "checkpoints" / checkpoint_id
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {
        "id": metadata_id or checkpoint_id,
        "experiment": "rlbot test",
        "iteration": 12,
        "environment_steps": 4096,
        "architecture": {
            "actor": actor,
            "critic": "standins:build_critic",
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "action_space": "discrete",
        },
        "created_at": "2026-12-27T12:00:00Z",
        "resumable": True,
        "config_digest": "digest",
        "library_versions": {"torch": torch.__version__},
    }
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    if with_snapshot:
        torch.save(standin_actor(obs_dim, action_dim).state_dict(), directory / "snapshot.pt")
    if set_latest:
        (experiment_dir / "checkpoints" / "LATEST").write_text(checkpoint_id, encoding="utf-8")
    return directory


def test_rlbot_is_installed_and_supported():
    status = rlbot_status()
    assert status.available
    assert status.problem is None
    assert status.version is not None
    assert "BaseAgent" in require_rlbot()


def test_a_missing_rlbot_is_reported_with_a_way_out(monkeypatch):
    monkeypatch.setattr(rlbot_agent.importlib.util, "find_spec", lambda name: None)
    status = rlbot_status()
    assert not status.available
    assert "not installed" in status.describe()
    assert "uv sync" in status.describe()
    with pytest.raises(RLBotUnavailable, match="not installed"):
        require_rlbot()


@pytest.mark.parametrize("version", ["1.20.0", "2.1.0"])
def test_an_unsupported_rlbot_version_is_refused(monkeypatch, version):
    monkeypatch.setattr(rlbot_agent.importlib.metadata, "version", lambda name: version)
    status = rlbot_status()
    assert status.available
    assert status.problem is not None
    assert version in status.describe()
    with pytest.raises(RLBotVersionMismatch, match=version):
        require_rlbot()


def test_an_rlbot_without_the_agent_api_is_a_version_mismatch(monkeypatch):
    import rlbot.agents.base_agent as base_agent

    monkeypatch.setattr(rlbot_agent.importlib.metadata, "version", lambda name: "1.68.0")
    monkeypatch.delattr(base_agent, "SimpleControllerState")
    status = rlbot_status()
    assert status.problem is not None
    assert "SimpleControllerState" in status.describe()


def test_latest_resolves_to_the_newest_published_checkpoint(tmp_path: Path):
    directory = write_checkpoint(tmp_path)
    assert resolve_checkpoint(tmp_path / "checkpoints") == directory
    assert resolve_checkpoint(tmp_path / "checkpoints", "cp-0001") == directory


def test_an_unpublished_checkpoint_is_never_read(tmp_path: Path):
    checkpoints = tmp_path / "checkpoints"
    (checkpoints / ".tmp-cp-0002").mkdir(parents=True)
    (checkpoints / "LATEST").write_text(".tmp-cp-0002", encoding="utf-8")
    with pytest.raises(CheckpointIncompatible, match="unpublished"):
        resolve_checkpoint(checkpoints)


def test_a_missing_latest_says_no_checkpoint_was_published(tmp_path: Path):
    (tmp_path / "checkpoints").mkdir()
    with pytest.raises(CheckpointIncompatible, match="no LATEST"):
        resolve_checkpoint(tmp_path / "checkpoints")


def test_a_snapshot_loads_and_plays(tmp_path: Path):
    directory = write_checkpoint(tmp_path)
    snapshot = load_snapshot(directory, config(), spaces_for(EnvironmentConfig()))
    assert snapshot.id == "cp-0001"
    action = snapshot.act(__import__("numpy").zeros(172, dtype="float32"))
    assert 0 <= action < ACTION_DIM


def test_a_snapshot_trained_for_other_spaces_is_refused(tmp_path: Path):
    directory = write_checkpoint(tmp_path, obs_dim=132, action_dim=90)
    with pytest.raises(CheckpointIncompatible) as error:
        load_snapshot(directory, config(), spaces_for(EnvironmentConfig()))
    message = str(error.value)
    assert "obs 132" in message
    assert "obs 172" in message


def test_an_actor_that_is_not_registered_is_refused_with_the_registered_keys(tmp_path: Path):
    directory = write_checkpoint(tmp_path, actor="missing:build_actor")
    with pytest.raises(CheckpointIncompatible) as error:
        load_snapshot(directory, config(), spaces_for(EnvironmentConfig()))
    assert "standins:build_actor" in str(error.value)


def test_metadata_that_names_another_directory_is_refused(tmp_path: Path):
    directory = write_checkpoint(tmp_path, metadata_id="cp-9999")
    with pytest.raises(CheckpointIncompatible, match="cp-9999"):
        load_snapshot(directory, config(), spaces_for(EnvironmentConfig()))


def test_a_checkpoint_without_a_snapshot_is_refused(tmp_path: Path):
    directory = write_checkpoint(tmp_path, with_snapshot=False)
    with pytest.raises(CheckpointIncompatible, match=r"snapshot\.pt"):
        load_snapshot(directory, config(), spaces_for(EnvironmentConfig()))


def test_metadata_without_dimensions_says_what_the_architecture_must_hold(tmp_path: Path):
    directory = write_checkpoint(tmp_path)
    metadata = json.loads((directory / "metadata.json").read_text())
    metadata["architecture"] = {"actor": "standins:build_actor"}
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(CheckpointIncompatible) as error:
        load_snapshot(directory, config(), spaces_for(EnvironmentConfig()))
    assert "obs_dim" in str(error.value)
    assert "action_dim" in str(error.value)


def test_weights_that_do_not_fit_the_actor_are_refused(tmp_path: Path):
    directory = write_checkpoint(tmp_path, obs_dim=172, action_dim=90)
    torch.save(standin_actor(172, 7).state_dict(), directory / "snapshot.pt")
    with pytest.raises(CheckpointIncompatible, match="do not fit"):
        load_snapshot(directory, config(), spaces_for(EnvironmentConfig()))


def test_a_pickled_module_is_refused_instead_of_unpickled(tmp_path: Path):
    directory = write_checkpoint(tmp_path, with_snapshot=False)
    torch.save(standin_actor(172, 90), directory / "snapshot.pt")
    with pytest.raises(CheckpointIncompatible, match="state dict"):
        load_snapshot(directory, config(), spaces_for(EnvironmentConfig()))


def test_the_policy_plays_and_reloads_when_a_new_checkpoint_is_published(tmp_path: Path):
    write_checkpoint(tmp_path, "cp-0001")
    policy = SnapshotPolicy(config(), tmp_path, poll_seconds=0.0)
    assert policy.load()
    assert policy.loaded_id == "cp-0001"
    command = policy.act(packet(cars=[car(team=0), car(team=1)]), 0)
    assert -1.0 <= command.throttle <= 1.0

    write_checkpoint(tmp_path, "cp-0002")
    assert policy.maybe_reload(now=10.0)
    assert policy.loaded_id == "cp-0002"


def test_a_failed_reload_keeps_the_last_good_snapshot_and_reports_why(tmp_path: Path):
    write_checkpoint(tmp_path, "cp-0001")
    policy = SnapshotPolicy(config(), tmp_path, poll_seconds=0.0)
    assert policy.load()

    write_checkpoint(tmp_path, "cp-0002", obs_dim=132)
    assert not policy.maybe_reload(now=10.0)
    assert policy.loaded_id == "cp-0001"
    assert policy.error is not None
    assert "obs 132" in policy.error


def test_without_a_checkpoint_the_policy_sends_a_neutral_command(tmp_path: Path):
    (tmp_path / "checkpoints").mkdir()
    policy = SnapshotPolicy(config(), tmp_path, poll_seconds=0.0)
    assert not policy.load()
    assert policy.error is not None
    command = policy.act(packet(cars=[car(team=0), car(team=1)]), 0)
    assert (command.throttle, command.steer, command.jump, command.boost) == (0.0, 0.0, False, False)


def test_a_packet_wider_than_the_snapshot_is_refused_while_playing(tmp_path: Path):
    write_checkpoint(tmp_path, "cp-0001")
    policy = SnapshotPolicy(config(), tmp_path, poll_seconds=0.0)
    assert policy.load()
    four_a_side = packet(cars=[car(team=team) for team in (0, 1) for _ in range(4)])
    with pytest.raises(DimensionMismatch):
        policy.act(four_a_side, 0)


def test_being_placed_elsewhere_than_configured_is_reported():
    assert placement_warning(config(), packet(cars=[car(team=0), car(team=1)]), 0) is None
    warning = placement_warning(config(rlbot=RLBotConfig(team=1, slot=0)), packet(cars=[car(team=0), car(team=1)]), 0)
    assert warning is not None
    assert "team 1 slot 0" in warning


def test_diagnostics_cover_rlbot_the_checkpoint_and_the_observation(tmp_path: Path):
    write_checkpoint(tmp_path, "cp-0001")
    checks = {check.name: check for check in diagnose(config(), tmp_path)}
    assert checks["rlbot"].ok
    assert checks["checkpoint"].ok
    assert "cp-0001" in checks["checkpoint"].message
    assert checks["observation"].ok
    assert "is_holding_jump" in checks["observation"].message


def test_diagnostics_report_a_missing_checkpoint_instead_of_raising(tmp_path: Path):
    (tmp_path / "checkpoints").mkdir()
    checks = {check.name: check for check in diagnose(config(), tmp_path)}
    assert not checks["checkpoint"].ok
    assert "LATEST" in checks["checkpoint"].message


def test_the_agent_class_plays_a_snapshot_end_to_end(tmp_path: Path, monkeypatch):
    write_checkpoint(tmp_path, "cp-0001")
    config_path = save_config(config(), tmp_path / "config.json")
    monkeypatch.setenv("RLAI_EXPERIMENT_CONFIG", str(config_path))

    agent_class = build_agent_class()
    agent = agent_class("rlbot test bot", 0, 0)
    output = agent.get_output(packet(cars=[car(team=0), car(team=1)]))
    assert agent.loaded_checkpoint == "cp-0001"
    assert -1.0 <= output.throttle <= 1.0
    assert isinstance(output.jump, bool)
    assert any(check.name == "rlbot" for check in agent.startup_diagnostics)


def test_the_launcher_module_exposes_a_base_agent_subclass():
    from rlbot.agents.base_agent import BaseAgent
    from rocket_league_ai.integrations import rlbot_bot

    assert issubclass(rlbot_bot.SnapshotAgent, BaseAgent)
    assert rlbot_bot.SnapshotAgent.__name__ == "SnapshotAgent"


def test_importing_the_launcher_module_without_rlbot_says_what_is_missing():
    root = Path(__file__).resolve().parents[1]
    code = (
        "import sys\n"
        "sys.modules['rlbot'] = None\n"
        "try:\n"
        "    import rocket_league_ai.integrations.rlbot_bot\n"
        "except Exception as exc:\n"
        "    print(type(exc).__name__, exc)\n"
    )
    environment = dict(os.environ, PYTHONPATH=str(root))
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=str(root), env=environment, check=False
    )
    assert "RLBotUnavailable" in result.stdout, result.stderr
    assert "not installed" in result.stdout
    assert "uv sync" in result.stdout


class RecordingLogger:
    """A logger that keeps what was said, so the tests can count it."""

    def __init__(self) -> None:
        self.records: list[tuple[str, str]] = []

    def debug(self, message: object) -> None:
        self.records.append(("debug", str(message)))

    def info(self, message: object) -> None:
        self.records.append(("info", str(message)))

    def warning(self, message: object) -> None:
        self.records.append(("warning", str(message)))

    def error(self, message: object) -> None:
        self.records.append(("error", str(message)))

    def messages(self, level: str | None = None) -> list[str]:
        return [text for kind, text in self.records if level is None or kind == level]


def agent_playing(tmp_path: Path, monkeypatch, logger: RecordingLogger):
    write_checkpoint(tmp_path, "cp-0001")
    config_path = save_config(config(), tmp_path / "config.json")
    monkeypatch.setenv("RLAI_EXPERIMENT_CONFIG", str(config_path))
    agent = build_agent_class()("rlbot test bot", 0, 0)
    agent.logger = logger
    return agent


def test_the_bot_config_file_route_loads_the_experiment(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("RLAI_EXPERIMENT_CONFIG", raising=False)
    write_checkpoint(tmp_path, "cp-0001")
    save_config(config(), tmp_path / "config.json")
    bot_config = tmp_path / "bot.cfg"
    bot_config.write_text("[Bot Parameters]\nexperiment_config = config.json\n", encoding="utf-8")

    agent_class = build_agent_class()
    config_object = agent_class.base_create_agent_configurations()
    config_object.parse_file(str(bot_config), config_directory=str(tmp_path))

    agent = agent_class("config route bot", 0, 0)
    agent.load_config(config_object.get_header("Bot Parameters"))
    assert agent.config_path is not None
    assert Path(agent.config_path).name == "config.json"
    assert Path(agent.config_path).resolve() == (tmp_path / "config.json").resolve()

    output = agent.get_output(packet(cars=[car(team=0), car(team=1)]))
    assert agent.loaded_checkpoint == "cp-0001"
    assert -1.0 <= output.throttle <= 1.0


def test_the_layout_warnings_are_reported_once_at_startup(tmp_path: Path, monkeypatch):
    logger = RecordingLogger()
    agent = agent_playing(tmp_path, monkeypatch, logger)
    agent.get_output(packet(cars=[car(team=0), car(team=1)]))
    after_first = logger.messages("warning")
    agent.get_output(packet(cars=[car(team=0), car(team=1)]))
    assert logger.messages("warning") == after_first  # nothing logged twice
    assert any("spawn_opponents is off" in warning for warning in after_first)
    assert agent.startup_warnings


def test_a_mapping_error_is_logged_once_per_reason_not_once_per_tick(tmp_path: Path, monkeypatch):
    logger = RecordingLogger()
    agent = agent_playing(tmp_path, monkeypatch, logger)
    eight_cars = packet(cars=[car(team=team) for team in (0, 1) for _ in range(4)])
    agent.get_output(eight_cars)
    agent.get_output(eight_cars)
    agent.get_output(eight_cars)
    errors = [message for message in logger.messages("error") if "cannot map this tick" in message]
    assert len(errors) == 1
    assert "172" in errors[0]


def test_a_missing_configuration_is_reported_once_and_not_retried(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("RLAI_EXPERIMENT_CONFIG", raising=False)
    logger = RecordingLogger()
    agent = build_agent_class()("no config bot", 0, 0)
    agent.logger = logger
    agent.get_output(packet(cars=[car(team=0), car(team=1)]))
    agent.get_output(packet(cars=[car(team=0), car(team=1)]))
    assert len([message for message in logger.messages("error") if "no experiment configuration" in message]) == 1
    assert agent._start_attempted


def test_a_configuration_the_adapter_cannot_map_is_logged_instead_of_raised(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("RLAI_EXPERIMENT_CONFIG", raising=False)
    logger = RecordingLogger()
    config_path = save_config(
        dataclasses.replace(config(), environment=EnvironmentConfig(obs_builder="not_a_builder")),
        tmp_path / "config.json",
    )
    monkeypatch.setenv("RLAI_EXPERIMENT_CONFIG", str(config_path))
    agent = build_agent_class()("unmappable bot", 0, 0)
    agent.logger = logger
    output = agent.get_output(packet(cars=[car(team=0), car(team=1)]))
    assert output.throttle == 0.0
    assert any("cannot map observations" in message for message in logger.messages("error"))
