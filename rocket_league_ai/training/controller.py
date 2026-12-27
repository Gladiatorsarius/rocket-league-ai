"""The PPO agent controller: what the trainer's rounds feed.

The controller owns the learner, the experience buffer and the metrics logger.
The actor, the critic, the optimizers and every PPO value come from the
experiment and from his code; this module only assembles the library objects
around them and hands the controller its configuration.
"""

from __future__ import annotations

from typing import Any

from rocket_league_ai.config.models import ExperimentConfig
from rocket_league_ai.training.learner import (
    build_actor_critic_factory,
    build_agent_controller_config,
    build_experience_buffer,
    build_metrics_logger,
    build_optimizers_factory,
)


class ControllerError(RuntimeError):
    """The controller cannot be assembled or loaded."""


def build_agent_controller(config: ExperimentConfig) -> Any:
    """The controller the backend drives, with his values inside it."""
    from rlgym_learn_algos.ppo.ppo_agent_controller import PPOAgentController

    return PPOAgentController(
        actor_critic_factory=build_actor_critic_factory(config),
        optimizers_factory=build_optimizers_factory(config),
        experience_buffer=build_experience_buffer(),
        metrics_logger=build_metrics_logger(),
    )


def agent_controller_load_config(
    config: ExperimentConfig,
    *,
    base_config: Any,
    process_config: Any,
    save_folder: str,
    checkpoint_load_folder: str | None = None,
) -> Any:
    """The config the library's ``load`` takes: his values plus the run's folders.

    ``save_folder`` is the folder the run writes its checkpoints under. To resume,
    ``checkpoint_load_folder`` points at one of a previous run's checkpoint
    folders and the save folder stays where the app keeps runs, so a resumed run
    does not write into the folder it is reading.
    """
    from rlgym_learn.api import DerivedAgentControllerConfig

    agent_controller_config = build_agent_controller_config(config)
    if checkpoint_load_folder is not None:
        agent_controller_config = agent_controller_config.model_copy(
            update={"checkpoint_load_folder": checkpoint_load_folder}
        )
    return DerivedAgentControllerConfig(
        agent_controller_config=agent_controller_config,
        base_config=base_config,
        process_config=process_config,
        save_folder=save_folder,
    )


def load_agent_controller(controller: Any, derived_config: Any) -> None:
    """Load the controller, once its spaces are known and before the first round."""
    controller.load(derived_config)


def checkpoint_folder(controller: Any) -> str:
    """The folder the controller writes its own checkpoints into.

    The library picks this folder when the controller loads, so it is read from
    the controller rather than worked out a second time here.
    """
    folder = getattr(controller, "checkpoints_save_folder", None)
    if not folder:
        raise ControllerError("the controller has not been loaded, so it has no checkpoint folder yet")
    return str(folder)
