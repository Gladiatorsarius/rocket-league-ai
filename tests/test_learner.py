"""Construction tests for the learner wiring. No training, no environment."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from rocket_league_ai.config.models import ExperimentConfig, NetworkConfig  # noqa: E402
from rocket_league_ai.training.learner import (  # noqa: E402
    LearnerError,
    build_actor_critic_factory,
    build_optimizers_factory,
    selected_networks,
)


def write_networks(directory: Path) -> Path:
    (directory / "networks.py").write_text(
        "from torch import nn\n"
        "def build_actor(obs_dim, action_dim):\n"
        "    return nn.Sequential(nn.Linear(obs_dim, 32), nn.ReLU(), nn.Linear(32, action_dim))\n"
        "def build_critic(obs_dim):\n"
        "    return nn.Sequential(nn.Linear(obs_dim, 32), nn.ReLU(), nn.Linear(32, 1))\n"
    )
    return directory


def config_for(directory: Path) -> ExperimentConfig:
    return ExperimentConfig(name="test", networks=NetworkConfig(search_paths=(str(directory),)))


def test_an_empty_networks_file_says_where_to_write_instead_of_inventing_one(tmp_path) -> None:
    (tmp_path / "networks.py").write_text("DESCRIPTION = ''\n")

    with pytest.raises(LearnerError, match=r"rocket_league_ai/ai/networks\.py"):
        selected_networks(config_for(tmp_path))


def test_the_actor_and_critic_are_found_and_named(tmp_path) -> None:
    write_networks(tmp_path)

    actor, critic = selected_networks(config_for(tmp_path))

    assert actor.role == "actor"
    assert critic.role == "critic"


def test_the_actor_critic_builds_from_his_modules_and_returns_actions_and_log_probs(tmp_path) -> None:
    write_networks(tmp_path)
    factory = build_actor_critic_factory(config_for(tmp_path))

    actor_critic = factory(92, 90, torch.float32, torch.device("cpu"), "test")

    actions, log_probs = actor_critic.get_actions(["blue-0", "orange-0"], [[0.0] * 92, [1.0] * 92])
    assert len(list(actions)) == 2
    assert log_probs.shape == (2,)
    values = actor_critic.get_value_predictions(["blue-0"], [[0.0] * 92])
    assert values.shape == (1,)


def test_the_optimizers_take_their_learning_rate_from_the_ppo_file(tmp_path) -> None:
    write_networks(tmp_path)
    from rocket_league_ai.training import ppo

    original = dict(ppo.PPO_PARAMETERS)
    try:
        ppo.PPO_PARAMETERS["optimizer_named_parameter_group_kwargs"] = {
            "actor": {"lr": 1e-4},
            "critic": {"lr": 1e-3},
        }
        config = config_for(tmp_path)
        actor_critic = build_actor_critic_factory(config)(92, 90, torch.float32, torch.device("cpu"), "test")

        optimizers = build_optimizers_factory(config)(actor_critic, {})

        assert [group["lr"] for optimizer in optimizers for group in optimizer.param_groups] == [1e-4, 1e-3]
    finally:
        ppo.PPO_PARAMETERS.clear()
        ppo.PPO_PARAMETERS.update(original)


def test_a_missing_actor_is_reported_by_role(tmp_path) -> None:
    (tmp_path / "networks.py").write_text(
        "from torch import nn\ndef build_critic(obs_dim):\n    return nn.Linear(obs_dim, 1)\n"
    )

    with pytest.raises(LearnerError, match="no actor is registered"):
        selected_networks(config_for(tmp_path))


def test_a_choice_between_two_actors_is_refused_until_the_experiment_picks_one(tmp_path) -> None:
    (tmp_path / "a.py").write_text(
        "from torch import nn\n"
        "def build_actor(obs_dim, action_dim):\n    return nn.Linear(obs_dim, action_dim)\n"
        "def build_critic(obs_dim):\n    return nn.Linear(obs_dim, 1)\n"
    )
    (tmp_path / "b.py").write_text(
        "from torch import nn\ndef build_actor(obs_dim, action_dim):\n    return nn.Linear(obs_dim, action_dim)\n"
    )

    with pytest.raises(LearnerError, match="selects none"):
        selected_networks(config_for(tmp_path))

    config = ExperimentConfig(
        name="test",
        networks=NetworkConfig(search_paths=(str(tmp_path),), actor="a:build_actor", critic="a:build_critic"),
    )
    actor, critic = selected_networks(config)
    assert actor.module_name == "a"
    assert critic.module_name == "a"


def test_the_adapters_are_real_modules_so_the_learner_sees_the_weights(tmp_path) -> None:
    """The parameter vector, gradient clipping and checkpoints all need this."""
    write_networks(tmp_path)
    actor_critic = build_actor_critic_factory(config_for(tmp_path))(92, 90, torch.float32, torch.device("cpu"), "t")

    assert actor_critic.get_actor_parameter_vector().numel() > 0
    assert actor_critic.get_critic_parameter_vector().numel() > 0

    assert actor_critic.state_dict(), "a checkpoint of this actor-critic would hold no weights"
    assert len(list(actor_critic.parameters())) > 0


def test_the_dtype_and_device_are_applied_to_his_modules(tmp_path) -> None:
    write_networks(tmp_path)
    actor_critic = build_actor_critic_factory(config_for(tmp_path))(92, 90, torch.float64, torch.device("cpu"), "t")

    assert all(parameter.dtype is torch.float64 for parameter in actor_critic.parameters())

    actions, log_probs = actor_critic.get_actions(["blue-0"], [[0.0] * 92])
    assert log_probs.dtype is torch.float64
    assert len(list(actions)) == 1


def test_the_space_forms_this_app_and_the_library_use_are_both_read() -> None:
    from rocket_league_ai.training.learner import _dimension_of

    class Box:
        shape = (92,)

    class Discrete:
        n = 90

    assert _dimension_of(Box()) == 92
    assert _dimension_of(Discrete()) == 90
    assert _dimension_of(("discrete", 90)) == 90
    assert _dimension_of(92) == 92


def test_an_optimizer_group_that_does_not_exist_is_refused(tmp_path) -> None:
    write_networks(tmp_path)
    from rocket_league_ai.training import ppo

    original = dict(ppo.PPO_PARAMETERS)
    try:
        ppo.PPO_PARAMETERS["optimizer_named_parameter_group_kwargs"] = {
            "actor": {"lr": 1e-4},
            "critic": {"lr": 1e-4},
            "value": {"lr": 1e-4},
        }
        config = config_for(tmp_path)
        actor_critic = build_actor_critic_factory(config)(92, 90, torch.float32, torch.device("cpu"), "t")

        with pytest.raises(LearnerError, match="groups for value"):
            build_optimizers_factory(config)(actor_critic, {})
    finally:
        ppo.PPO_PARAMETERS.clear()
        ppo.PPO_PARAMETERS.update(original)


def test_the_adapter_classes_are_built_once() -> None:
    from rocket_league_ai.training.learner import _adapter_classes

    assert _adapter_classes() is _adapter_classes()


def test_the_trajectory_values_reach_the_library_model() -> None:
    from rocket_league_ai.config.models import TrainingConfig
    from rocket_league_ai.training import ppo
    from rocket_league_ai.training.learner import trajectory_processor_config

    original = dict(ppo.TRAJECTORY_PROCESSOR_PARAMETERS)
    try:
        ppo.TRAJECTORY_PROCESSOR_PARAMETERS.update({"gamma": 0.995, "lmbda": 0.9})
        config = ExperimentConfig(name="t", training=TrainingConfig(trajectory={"gamma": 0.99}))

        built = trajectory_processor_config(config)

        assert built.gamma == 0.99  # config.json wins the shared key
        assert built.lmbda == 0.9  # the file's value still applies
    finally:
        ppo.TRAJECTORY_PROCESSOR_PARAMETERS.clear()
        ppo.TRAJECTORY_PROCESSOR_PARAMETERS.update(original)


def test_the_controller_config_carries_his_values() -> None:
    from rocket_league_ai.training import ppo
    from rocket_league_ai.training.learner import build_agent_controller_config

    original = dict(ppo.PPO_PARAMETERS)
    try:
        ppo.PPO_PARAMETERS["clip_range"] = 0.15
        built = build_agent_controller_config(ExperimentConfig(name="test"))

        assert built.learner_config.clip_range == 0.15
        assert built.run_name == "test"
    finally:
        ppo.PPO_PARAMETERS.clear()
        ppo.PPO_PARAMETERS.update(original)


def test_the_buffer_and_metrics_logger_are_the_library_objects() -> None:
    from rlgym_learn_algos.ppo.experience_buffer import ExperienceBuffer
    from rlgym_learn_algos.ppo.ppo_metrics_logger import PPOMetricsLogger
    from rocket_league_ai.training.learner import build_experience_buffer, build_metrics_logger

    assert isinstance(build_experience_buffer(), ExperienceBuffer)
    assert isinstance(build_metrics_logger(), PPOMetricsLogger)


def test_the_controller_config_holds_the_library_models(tmp_path) -> None:
    from rlgym_learn_algos.ppo.experience_buffer import ExperienceBufferConfigModel
    from rlgym_learn_algos.ppo.ppo_agent_controller import PPOAgentControllerConfigModel
    from rocket_league_ai.training.learner import build_agent_controller_config

    built = build_agent_controller_config(config_for(tmp_path))

    assert isinstance(built, PPOAgentControllerConfigModel)
    assert isinstance(built.experience_buffer_config, ExperienceBufferConfigModel)


def test_the_seed_is_passed_only_when_the_experiment_sets_one() -> None:
    from rlgym_learn_algos.ppo.ppo_agent_controller import PPOAgentControllerConfigModel
    from rocket_league_ai.config.models import TrainingConfig
    from rocket_league_ai.training.learner import build_agent_controller_config

    unset = build_agent_controller_config(ExperimentConfig(name="no-seed"))
    seeded = build_agent_controller_config(ExperimentConfig(name="seeded", training=TrainingConfig(seed=7)))

    assert seeded.random_seed == 7
    # No seed in the experiment: the library's own default stands, rather than a
    # number this app chose on his behalf.
    assert unset.random_seed == PPOAgentControllerConfigModel.model_fields["random_seed"].default


def test_an_unknown_optimizer_group_is_reported_before_training_starts() -> None:
    """The Configuration page asks this, so a typo shows up without a run."""
    from rocket_league_ai.config.models import PPOConfig, TrainingConfig
    from rocket_league_ai.training import ppo

    typo = PPOConfig(
        overrides={"optimizer_named_parameter_group_kwargs": {"actor": {"lr": 1e-4}, "value": {"lr": 1e-4}}}
    )

    assert any(
        "unknown optimizer group 'value'" in problem
        for problem in ExperimentConfig(name="typo", training=TrainingConfig(ppo=typo)).issues()
    )
    assert ppo.parameter_problems({"optimizer_named_parameter_group_kwargs": {"actor": {}, "critic": {}}}) == []


def test_the_iteration_size_is_his_setting() -> None:
    from rocket_league_ai.config.models import TrainingConfig
    from rocket_league_ai.training.learner import build_agent_controller_config

    built = build_agent_controller_config(
        ExperimentConfig(name="short", training=TrainingConfig(timesteps_per_iteration=2000))
    )

    assert built.timesteps_per_iteration == 2000


def test_an_iteration_that_collects_nothing_is_reported() -> None:
    from rocket_league_ai.config.models import TrainingConfig

    config = ExperimentConfig(name="x", training=TrainingConfig(timesteps_per_iteration=0))

    assert any("timesteps_per_iteration" in problem for problem in config.issues())


def test_the_buffer_does_not_pin_memory_on_a_machine_without_a_gpu() -> None:
    """The library pins its CPU buffers, and pinning needs a CUDA driver."""
    import tempfile

    from rlgym_learn.basic_config import BaseConfigModel, ProcessConfigModel
    from rocket_league_ai.training.controller import (
        agent_controller_load_config,
        build_agent_controller,
        load_agent_controller,
    )
    from rocket_league_ai.training.session import serde_types

    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        write_networks(tmp)
        config = config_for(tmp)
        controller = build_agent_controller(config)
        controller.set_space_types({0: {"blue-0": (("real", 92), ("discrete", 90))}})
        load_agent_controller(
            controller,
            agent_controller_load_config(
                config,
                base_config=BaseConfigModel(serde_types=serde_types()),
                process_config=ProcessConfigModel(n_proc=1),
                save_folder=str(tmp / "runs"),
            ),
        )

    buffer = controller.experience_buffer
    assert buffer.log_probs.pin_memory is False
    assert buffer.values.pin_memory is False
    assert buffer.advantages.pin_memory is False
