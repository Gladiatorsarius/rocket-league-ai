"""The files the owner changes must exist, ship working, and still be empty-able.

Every one of them ships with a working default, so a fresh clone trains. These
tests pin both halves: what ships is usable, and a file the owner empties is
reported as not written instead of breaking the app.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rocket_league_ai.ai.registry import discover_networks
from rocket_league_ai.config.models import RewardComponentConfig, RewardConfig
from rocket_league_ai.rewards.registry import RewardRegistryError, build_reward_function, discover_rewards
from rocket_league_ai.training import ppo

NETWORKS = Path("rocket_league_ai/ai/networks.py")
REWARDS = Path("rocket_league_ai/rewards/defaults.py")
PPO = Path("rocket_league_ai/training/ppo.py")


def test_the_three_author_files_exist_and_say_what_they_are_for() -> None:
    for path, expected in (
        (NETWORKS, "build_actor"),
        (REWARDS, "category"),
        (PPO, "PPO_PARAMETERS"),
    ):
        text = path.read_text()
        assert expected in text, f"{path} does not mention {expected}"
        lower = text.lower()
        assert "yours" in lower or "starting point" in lower, f"{path} does not say it is the owner's to change"


def test_empty_networks_discover_nothing_instead_of_breaking(tmp_path) -> None:
    """An empty file is a valid state: the app reports it rather than inventing a network."""
    (tmp_path / "networks.py").write_text('"""Where you write the actor and critic. Yours."""\n')
    assert discover_networks([str(tmp_path)]) == ()


def test_empty_rewards_discover_nothing_and_training_refuses_rather_than_training_on_zero(tmp_path) -> None:
    (tmp_path / "defaults.py").write_text('"""Where you write the reward components. Yours."""\n')
    assert discover_rewards([str(tmp_path)]) == ()
    with pytest.raises(RewardRegistryError, match="no reward components are registered"):
        build_reward_function(RewardConfig(search_paths=(str(tmp_path),)))


def test_the_shipped_ppo_values_are_ones_the_learner_accepts() -> None:
    assert ppo.PPO_PARAMETERS, "the file ships a working set so a default run trains"
    assert ppo.parameter_problems() == []
    assert ppo.ppo_overrides() == ppo.PPO_PARAMETERS


def test_a_network_written_into_a_copy_of_the_file_is_found_and_built(tmp_path) -> None:
    """The end-to-end promise: write in the file, and the app picks it up."""
    from rocket_league_ai.ai.registry import build_network

    target = tmp_path / "networks.py"
    target.write_text(
        "from torch import nn\n"
        "DESCRIPTION = 'a copy the owner wrote'\n"
        "def build_actor(obs_dim, action_dim):\n"
        "    return nn.Linear(obs_dim, action_dim)\n"
        "def build_critic(obs_dim):\n"
        "    return nn.Linear(obs_dim, 1)\n"
    )

    entries = discover_networks([str(tmp_path)])
    assert {entry.role for entry in entries} == {"actor", "critic"}

    actor = next(entry for entry in entries if entry.role == "actor")
    assert actor.description == "a copy the owner wrote"
    network = build_network(actor, obs_dim=92, action_dim=90)
    assert network.in_features == 92 and network.out_features == 90


def test_a_reward_written_into_a_copy_of_the_file_is_found_and_used(tmp_path) -> None:
    target = tmp_path / "defaults.py"
    target.write_text(
        "class ConstantReward:\n"
        "    name = 'constant'\n"
        "    category = 'test'\n"
        "    def __init__(self, weight: float = 1.0, value: float = 0.5) -> None:\n"
        "        self.weight = weight\n"
        "        self.value = value\n"
        "    def __call__(self, state, shared_info):\n"
        "        return self.weight * self.value\n"
    )

    entries = discover_rewards([str(tmp_path)])
    assert [entry.name for entry in entries] == ["constant"]
    assert "value" in entries[0].params

    reward = build_reward_function(
        RewardConfig(
            components=(RewardComponentConfig(name="constant", weight=2.0, params={"value": 0.5}),),
            search_paths=(str(tmp_path),),
        )
    )
    assert reward.get_rewards(["a"], state=None, is_terminated={}, is_truncated={}, shared_info={}) == {"a": 1.0}


def test_a_file_starting_with_underscore_is_skipped(tmp_path) -> None:
    (tmp_path / "_draft.py").write_text(
        "def build_actor(obs_dim, action_dim):\n    raise AssertionError('not discovered')\n"
    )

    assert discover_networks([str(tmp_path)]) == ()


def test_the_default_search_paths_point_at_the_package_directories() -> None:
    from rocket_league_ai.config.models import NetworkConfig

    assert NetworkConfig().search_paths[0].endswith("rocket_league_ai/ai")
    assert RewardConfig().search_paths[0].endswith("rocket_league_ai/rewards")


def test_a_ppo_value_written_in_the_file_reaches_the_learner_and_a_typo_is_refused() -> None:
    from rocket_league_ai.training import ppo

    original = dict(ppo.PPO_PARAMETERS)
    try:
        ppo.PPO_PARAMETERS["clip_range"] = 0.15
        assert ppo.effective_overrides()["clip_range"] == 0.15
        assert ppo.parameter_problems() == []

        # config.json is more specific, so it wins a shared key.
        assert ppo.effective_overrides({"clip_range": 0.2})["clip_range"] == 0.2

        ppo.PPO_PARAMETERS["clip_rnage"] = 0.2
        assert any("clip_rnage" in problem for problem in ppo.parameter_problems())
    finally:
        ppo.PPO_PARAMETERS.clear()
        ppo.PPO_PARAMETERS.update(original)


def test_a_typo_in_a_ppo_key_is_reported_where_a_config_is_checked() -> None:
    """The guard runs from ExperimentConfig.issues(), which every page already calls."""
    from rocket_league_ai.config.models import ExperimentConfig, PPOConfig, TrainingConfig
    from rocket_league_ai.training import ppo

    original = dict(ppo.PPO_PARAMETERS)
    try:
        config = ExperimentConfig(
            name="baseline", training=TrainingConfig(ppo=PPOConfig(overrides={"clip_rnage": 0.2}))
        )
        assert any("clip_rnage" in problem for problem in config.issues())
    finally:
        ppo.PPO_PARAMETERS.clear()
        ppo.PPO_PARAMETERS.update(original)


def test_the_effective_values_are_what_a_learner_builder_is_handed() -> None:
    from rocket_league_ai.training import ppo

    original = dict(ppo.PPO_PARAMETERS)
    try:
        ppo.PPO_PARAMETERS["n_epochs"] = 10
        expected = dict(ppo.PPO_PARAMETERS)
        expected.update({"clip_range": 0.2})
        assert ppo.learner_parameters({"clip_range": 0.2}) == expected
    finally:
        ppo.PPO_PARAMETERS.clear()
        ppo.PPO_PARAMETERS.update(original)


def test_the_written_out_parameter_names_match_the_installed_learner() -> None:
    """The set is written out to keep torch out of the interface; this holds it true."""
    from rlgym_learn_algos.ppo import PPOLearnerConfigModel
    from rocket_league_ai.training import ppo

    assert frozenset(PPOLearnerConfigModel.model_fields) == ppo.KNOWN_PARAMETERS


def test_an_empty_name_set_never_flags_every_key_as_a_typo() -> None:
    from rocket_league_ai.config.models import PPOConfig

    assert PPOConfig(overrides={"anything": 1}).issues(None) == []


def test_the_written_out_trajectory_names_match_the_installed_processor() -> None:
    from rlgym_learn_algos.ppo.gae_trajectory_processor import GAETrajectoryProcessorConfigModel
    from rocket_league_ai.training import ppo

    assert frozenset(GAETrajectoryProcessorConfigModel.model_fields) == ppo.KNOWN_TRAJECTORY_PARAMETERS


def test_gamma_and_lambda_reach_the_trajectory_processor_and_a_typo_is_refused() -> None:
    from rocket_league_ai.config.models import ExperimentConfig, TrainingConfig
    from rocket_league_ai.training import ppo

    original = dict(ppo.TRAJECTORY_PROCESSOR_PARAMETERS)
    try:
        ppo.TRAJECTORY_PROCESSOR_PARAMETERS.update({"gamma": 0.995, "lmbda": 0.9})
        expected = dict(ppo.TRAJECTORY_PROCESSOR_PARAMETERS)
        assert ppo.trajectory_processor_overrides() == expected
        # config.json is more specific, so it wins a shared key.
        assert ppo.trajectory_processor_overrides({"gamma": 0.99})["gamma"] == 0.99
        assert ppo.trajectory_parameter_problems() == []

        config = ExperimentConfig(name="x", training=TrainingConfig(trajectory={"gammaa": 0.99}))
        assert any("gammaa" in problem for problem in config.issues())
    finally:
        ppo.TRAJECTORY_PROCESSOR_PARAMETERS.clear()
        ppo.TRAJECTORY_PROCESSOR_PARAMETERS.update(original)
