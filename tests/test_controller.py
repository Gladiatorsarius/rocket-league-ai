"""Construction tests for the agent controller. No environment, no training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from rocket_league_ai.config.models import ExperimentConfig, NetworkConfig  # noqa: E402
from rocket_league_ai.training.controller import (  # noqa: E402
    ControllerError,
    agent_controller_load_config,
    build_agent_controller,
    checkpoint_folder,
    load_agent_controller,
    save_agent_controller,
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
    return ExperimentConfig(name="run", networks=NetworkConfig(search_paths=(str(directory),)))


def serde_types(obs_dim: int) -> Any:
    """The serde types a run needs, in the shape the library's own example uses."""
    import numpy as np
    from rlgym_learn.basic_config import SerdeTypesModel
    from rlgym_learn.pyany_serde import NumpySerdeConfig, PyAnySerdeType

    return SerdeTypesModel(
        agent_id_serde_type=PyAnySerdeType.STRING(),
        obs_serde_type=PyAnySerdeType.NUMPY(
            np.float32,
            config=NumpySerdeConfig.STATIC(shape=(obs_dim,), allocation_pool_warning_size=None),
        ),
        action_serde_type=PyAnySerdeType.NUMPY(
            np.int64,
            config=NumpySerdeConfig.STATIC(shape=(1,), allocation_pool_warning_size=None),
        ),
        reward_serde_type=PyAnySerdeType.FLOAT(),
        # rlgym's own space forms are tuples: ('real', dim) and ('discrete', n).
        obs_space_serde_type=PyAnySerdeType.TUPLE((PyAnySerdeType.STRING(), PyAnySerdeType.INT())),
        action_space_serde_type=PyAnySerdeType.TUPLE((PyAnySerdeType.STRING(), PyAnySerdeType.INT())),
    )


def spaces() -> tuple[Any, Any]:
    """The space forms rlgym-rocket-league's obs builder and action parser return."""
    return ("real", 92), ("discrete", 90)


def load_config(config: ExperimentConfig, directory: Path, *, resume_from: str | None = None) -> Any:
    from rlgym_learn.basic_config import BaseConfigModel, ProcessConfigModel

    return agent_controller_load_config(
        config,
        base_config=BaseConfigModel(serde_types=serde_types(92)),
        process_config=ProcessConfigModel(n_proc=1),
        save_folder=str(directory / "runs"),
        checkpoint_load_folder=resume_from,
    )


def test_the_controller_holds_the_learner_the_buffer_and_the_logger(tmp_path) -> None:
    from rlgym_learn_algos.ppo.experience_buffer import ExperienceBuffer
    from rlgym_learn_algos.ppo.ppo_learner import PPOLearner
    from rlgym_learn_algos.ppo.ppo_metrics_logger import PPOMetricsLogger

    controller = build_agent_controller(config_for(write_networks(tmp_path)))

    assert isinstance(controller.learner, PPOLearner)
    assert isinstance(controller.experience_buffer, ExperienceBuffer)
    assert isinstance(controller.metrics_logger, PPOMetricsLogger)


def test_loading_gives_the_controller_a_checkpoint_folder_under_the_run_folder(tmp_path) -> None:
    write_networks(tmp_path)
    controller = build_agent_controller(config_for(tmp_path))
    obs_space, action_space = spaces()
    controller.set_space_types({0: {"blue-0": (obs_space, action_space)}})

    load_agent_controller(controller, load_config(config_for(tmp_path), tmp_path))

    folder = Path(checkpoint_folder(controller))
    assert folder.parent == tmp_path / "runs", "a run writes its checkpoints under the runs folder it was given"


def test_a_resumed_run_reads_the_checkpoint_it_was_given_and_writes_elsewhere(tmp_path) -> None:
    write_networks(tmp_path)
    config = config_for(tmp_path)
    obs_space, action_space = spaces()

    first = build_agent_controller(config)
    first.set_space_types({0: {"blue-0": (obs_space, action_space)}})
    load_agent_controller(first, load_config(config, tmp_path))
    first.cur_iteration = 3
    first.cumulative_timesteps = 1234
    with torch.no_grad():
        for parameter in first.learner.actor_critic.parameters():
            parameter.fill_(0.25)
    save_agent_controller(first)
    checkpoints = sorted(Path(checkpoint_folder(first)).iterdir())
    assert len(checkpoints) == 1, "one save writes one checkpoint folder"
    previous = str(checkpoints[0])

    resumed = build_agent_controller(config)
    resumed.set_space_types({0: {"blue-0": (obs_space, action_space)}})
    load_agent_controller(resumed, load_config(config, tmp_path, resume_from=previous))

    assert resumed.config.subcontroller_config.checkpoint_load_folder == previous
    assert (resumed.cur_iteration, resumed.cumulative_timesteps) == (3, 1234), "the run state came back"
    weights = list(resumed.learner.actor_critic.parameters())
    assert weights and all(bool((parameter == 0.25).all()) for parameter in weights), "the weights came back"
    # The library continues the run it resumed: its next checkpoint lands in the
    # same run folder, next to the one it was given.
    assert checkpoint_folder(resumed) == checkpoint_folder(first)
    save_agent_controller(resumed)
    assert len(list(Path(checkpoint_folder(resumed)).iterdir())) == 2


def test_a_controller_that_has_not_loaded_has_no_checkpoint_folder(tmp_path) -> None:
    controller = build_agent_controller(config_for(write_networks(tmp_path)))

    with pytest.raises(ControllerError, match="not been loaded"):
        checkpoint_folder(controller)


def test_a_checkpoint_with_samples_can_be_resumed_without_a_gpu(tmp_path) -> None:
    """The buffer is read back with its samples, and pinning them needs a driver."""
    write_networks(tmp_path)
    config = config_for(tmp_path)
    obs_space, action_space = spaces()

    first = build_agent_controller(config)
    first.set_space_types({0: {"blue-0": (obs_space, action_space)}})
    load_agent_controller(first, load_config(config, tmp_path))
    buffer = first.experience_buffer
    buffer.log_probs.append(torch.zeros(4, 1))
    buffer.values.append(torch.zeros(4, 1))
    buffer.advantages.append(torch.zeros(4, 1))
    save_agent_controller(first)
    checkpoint = sorted(Path(checkpoint_folder(first)).iterdir())[-1]

    resumed = build_agent_controller(config)
    resumed.set_space_types({0: {"blue-0": (obs_space, action_space)}})
    load_agent_controller(resumed, load_config(config, tmp_path, resume_from=str(checkpoint)))

    assert resumed.experience_buffer.log_probs.length == 4, "the samples came back with the checkpoint"
    assert resumed.experience_buffer.log_probs.pin_memory is False
