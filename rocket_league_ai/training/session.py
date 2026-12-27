"""One training run, opened from an experiment.

Everything a run needs is built here in the order the library needs it: the
environment processes, the spaces they report, the controller loaded with those
spaces, and the backend the trainer drives. Nothing is trained here; the trainer
owns the loop and the reporting.

The run's values come from the experiment, and the environment processes build
their environments from plain configuration, so a child process never needs the
app's objects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rocket_league_ai.config.models import ExperimentConfig
from rocket_league_ai.environment.factory import EnvironmentSpaces
from rocket_league_ai.environment.process import environment_builder
from rocket_league_ai.training.backend import RLGymBackend
from rocket_league_ai.training.controller import (
    agent_controller_load_config,
    build_agent_controller,
    load_agent_controller,
)
from rocket_league_ai.training.output import library_output_on_stderr


class RunError(RuntimeError):
    """A run cannot be opened, for a reason worth reporting."""


@dataclass(frozen=True)
class RunParts:
    """What an opened run hands back to whoever drives it."""

    envs: Any
    controller: Any
    backend: RLGymBackend
    spaces: EnvironmentSpaces

    def close(self) -> None:
        with library_output_on_stderr():
            self.backend.close()


def serde_types() -> Any:
    """How the environment processes hand their values back.

    rlgym's own space forms are tuples (``('real', dim)``, ``('discrete', n)``).
    The arrays are dynamic because the observation size follows the team size, and
    the observation dtype is the one the observation builder produces: rlgym's
    ``DefaultObs`` builds float64, and the process boundary refuses any other.
    """
    import numpy as np
    from rlgym_learn.basic_config import SerdeTypesModel
    from rlgym_learn.pyany_serde import NumpySerdeConfig, PyAnySerdeType

    space_serde = PyAnySerdeType.TUPLE((PyAnySerdeType.STRING(), PyAnySerdeType.INT()))
    return SerdeTypesModel(
        agent_id_serde_type=PyAnySerdeType.STRING(),
        obs_serde_type=PyAnySerdeType.NUMPY(np.float64, config=NumpySerdeConfig.DYNAMIC()),
        action_serde_type=PyAnySerdeType.NUMPY(np.int64, config=NumpySerdeConfig.DYNAMIC()),
        reward_serde_type=PyAnySerdeType.FLOAT(),
        obs_space_serde_type=space_serde,
        action_space_serde_type=space_serde,
    )


def base_config(seed: int | None = None) -> Any:
    """The run-wide config: the serde types, and a seed only when one is set."""
    from rlgym_learn.basic_config import BaseConfigModel

    if seed is None:
        return BaseConfigModel(serde_types=serde_types())
    return BaseConfigModel(serde_types=serde_types(), random_seed=seed)


def process_config(processes: int) -> Any:
    """How many environment processes the run asks for."""
    from rlgym_learn.basic_config import ProcessConfigModel

    return ProcessConfigModel(n_proc=processes)


def spaces_from(spaces_data: dict[int, dict[Any, tuple[Any, Any]]]) -> EnvironmentSpaces:
    """The spaces the environment processes reported, as the app describes them."""
    for agents in spaces_data.values():
        for obs_space, action_space in agents.values():
            if not isinstance(obs_space, tuple) or not isinstance(action_space, tuple):
                raise RunError(f"unexpected spaces from the environment: {obs_space!r}, {action_space!r}")
            return EnvironmentSpaces(
                obs_dim=int(obs_space[1]),
                action_dim=int(action_space[1]),
                action_space_type=str(action_space[0]),
            )
    raise RunError("the environment processes reported no agents, so there are no spaces to train on")


def _numbers(values: dict[str, Any], prefix: str = "") -> dict[str, float]:
    flat: dict[str, float] = {}
    for name, value in values.items():
        key = f"{prefix}{name}"
        if isinstance(value, dict):
            flat.update(_numbers(value, f"{key}/"))
            continue
        if isinstance(value, bool):
            continue
        try:
            flat[key] = float(value)
        except (TypeError, ValueError):
            # A metric that is not a single number is left out rather than
            # rounded into one.
            continue
    return flat


def read_metrics(controller: Any) -> dict[str, float]:
    """The metric values the controller's logger holds now, as numbers."""
    logger = getattr(controller, "metrics_logger", None)
    if logger is None:
        return {}
    collected = logger.get_metrics()
    return _numbers(collected) if isinstance(collected, dict) else {}


def environment_interface(
    experiment: ExperimentConfig,
    *,
    processes: int,
    base: Any,
    process: Any,
) -> Any:
    """The environment processes, ready to be started."""
    from rlgym_learn.env_processing.env_process_interface import EnvProcessInterface

    return EnvProcessInterface(
        build_env_fn=environment_builder(experiment.environment, experiment.rewards),
        serde_types=base.serde_types,
        min_frac_process_responses_per_collection=process.min_frac_process_responses_per_collection,
        flinks_folder=base.flinks_folder,
        shm_buffer_size=base.shm_buffer_size,
        seed=base.random_seed,
        recalculate_agent_id_every_step=process.recalculate_agent_id_every_step,
    )


def open_run(
    experiment: ExperimentConfig,
    *,
    runs_folder: str,
    processes: int,
    resume_from: str | None = None,
    render: bool = False,
    envs: Any = None,
) -> RunParts:
    """Start the environment processes and load the controller on the spaces they report.

    ``envs`` is the environment interface; it is only passed in tests, where the
    processes are faked so nothing is spawned.
    """
    base = base_config(experiment.training.seed)
    process = process_config(processes)
    interface = envs if envs is not None else environment_interface(
        experiment, processes=processes, base=base, process=process
    )

    # The environment interface prints its progress as it starts and stops, and a
    # worker's stdout carries protocol lines, so all of it goes to stderr.
    with library_output_on_stderr():
        spaces_data = interface.init_processes(
            processes,
            spawn_delay=process.launch_delay,
            render=render,
            render_delay=process.render_delay,
        )
    try:
        spaces = spaces_from(spaces_data)
        controller = build_agent_controller(experiment)
        controller.set_space_types(spaces_data)
        load_agent_controller(
            controller,
            agent_controller_load_config(
                experiment,
                base_config=base,
                process_config=process,
                save_folder=runs_folder,
                checkpoint_load_folder=resume_from,
            ),
        )
    except BaseException:
        # The environment processes are already running; nothing else will close
        # them if the rest of the run cannot be built.
        with library_output_on_stderr():
            interface.cleanup()
        raise

    backend = RLGymBackend(
        interface,
        controller,
        launch_delay=process.launch_delay or 0.0,
        read_metrics=read_metrics,
    )
    return RunParts(envs=interface, controller=controller, backend=backend, spaces=spaces)
