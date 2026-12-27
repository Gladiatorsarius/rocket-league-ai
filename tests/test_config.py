from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from rocket_league_ai.config.io import (
    ConfigError,
    create_experiment_layout,
    experiment_paths,
    from_dict,
    load_config,
    save_config,
    to_dict,
)
from rocket_league_ai.config.models import (
    CheckpointConfig,
    ExperimentConfig,
    RewardComponentConfig,
    RewardConfig,
    RLBotConfig,
    TrainingConfig,
)


def sample_config() -> ExperimentConfig:
    return ExperimentConfig(
        name="baseline demo",
        description="unit test experiment",
        training=TrainingConfig(target_iterations=10, parallel_envs=2, seed=7),
        rewards=RewardConfig(
            components=(RewardComponentConfig(name="constant", weight=2.0, params={"value": 0.25}),),
            search_paths=("tests/fixtures",),
        ),
        checkpoints=CheckpointConfig(every_iterations=5, keep_latest=3),
    )


def test_round_trip_through_dict():
    config = sample_config()
    assert from_dict(ExperimentConfig, to_dict(config)) == config


def test_save_and_load_json(tmp_path: Path):
    config = sample_config()
    path = save_config(config, tmp_path / "nested" / "config.json")
    assert json.loads(path.read_text())["name"] == "baseline demo"
    assert load_config(path) == config


def test_unknown_field_is_rejected():
    data = to_dict(sample_config())
    data["mystery"] = 1
    with pytest.raises(ConfigError, match="unknown field"):
        from_dict(ExperimentConfig, data)


def test_wrong_type_is_rejected_with_a_path():
    data = to_dict(sample_config())
    data["training"]["parallel_envs"] = "many"
    with pytest.raises(ConfigError, match=r"config\.training\.parallel_envs"):
        from_dict(ExperimentConfig, data)


def test_boolean_is_not_accepted_as_a_number():
    data = to_dict(sample_config())
    data["training"]["target_iterations"] = True
    with pytest.raises(ConfigError, match="not a boolean"):
        from_dict(ExperimentConfig, data)


def test_missing_required_field_is_reported():
    with pytest.raises(ConfigError, match=r"config\.name is required"):
        from_dict(ExperimentConfig, {"description": "no name"})


def test_broken_file_is_reported(tmp_path: Path):
    path = tmp_path / "broken.json"
    path.write_text("{not json")
    with pytest.raises(ConfigError, match="cannot parse"):
        load_config(path)
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "missing.json")


def test_issues_lists_every_problem():
    config = ExperimentConfig(
        name="  ",
        training=TrainingConfig(target_iterations=0, parallel_envs=0, device="tpu"),
        checkpoints=CheckpointConfig(every_iterations=0, keep_latest=-1),
        rewards=RewardConfig(
            components=(
                RewardComponentConfig(name="a", weight=float("nan")),
                RewardComponentConfig(name="a"),
            )
        ),
    )
    issues = "\n".join(config.issues())
    for expected in (
        "experiment name",
        "target_iterations",
        "parallel_envs",
        "device",
        "checkpoint interval",
        "keep_latest",
        "weight must be finite",
        "configured twice",
    ):
        assert expected in issues


def test_experiment_layout_freezes_the_config(tmp_path: Path):
    config = sample_config()
    paths = create_experiment_layout(tmp_path, config)
    assert paths["checkpoints"].is_dir()
    assert paths["evaluations"].is_dir()
    assert load_config(paths["config"]) == config
    create_experiment_layout(tmp_path, config.with_name("baseline demo"))
    assert load_config(paths["config"]) == config, "a started experiment keeps its snapshot"


def test_experiment_slug_is_filesystem_safe():
    assert experiment_paths("/tmp/experiments", "my run / 2")["root"].name == "my_run___2"
    with pytest.raises(ConfigError, match="letter or digit"):
        experiment_paths("/tmp/experiments", "  ")


def test_the_rlbot_section_round_trips_and_validates():
    config = replace(sample_config(), rlbot=RLBotConfig(team=1, slot=2, checkpoint="cp-0007"))
    restored = from_dict(ExperimentConfig, to_dict(config))
    assert restored.rlbot == RLBotConfig(team=1, slot=2, checkpoint="cp-0007")
    assert RLBotConfig(team=2).issues()
    assert RLBotConfig(slot=-1).issues()
    assert RLBotConfig(checkpoint="  ").issues()
    assert not RLBotConfig().issues()


def test_a_configuration_without_the_rlbot_section_still_loads():
    data = to_dict(sample_config())
    data.pop("rlbot")
    assert from_dict(ExperimentConfig, data).rlbot == RLBotConfig()
