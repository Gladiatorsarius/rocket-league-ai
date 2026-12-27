"""The RLGym backend behind the trainer worker.

The trainer owns the loop, the state machine and the reporting; this is the half
that actually learns. One call is one collection round, which is the unit the
coordinator in rlgym-learn loops over, in the same order and with the same
checks, minus the keyboard.

Nothing about the algorithm lives here. The environment interface and the agent
controller are passed in, so the actor, the critic, the reward functions and the
PPO parameter values arrive from the configuration and from the code that owns
them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from rocket_league_ai.training.output import library_output_on_stderr
from rocket_league_ai.training.trainer import IterationResult


class BackendError(RuntimeError):
    """The backend cannot continue, for a reason worth reporting."""


class EnvInterface(Protocol):
    """The part of ``rlgym_learn``'s EnvProcessInterface this backend uses."""

    @property
    def n_procs(self) -> int: ...

    def collect_env_responses(self, prev_obs_data: Any, prev_state_info: Any) -> tuple[Any, ...]: ...

    def send_env_actions(self, env_actions: Any) -> None: ...

    def add_processes(self, count: int, spawn_delay: float = ...) -> None: ...

    def cleanup(self) -> None: ...


class AgentController(Protocol):
    """The part of ``PPOAgentController`` this backend uses."""

    def handle_env_closes(self, env_close_reason_dict: Any) -> None: ...

    def process_timestep_data(self, timestep_data: Any) -> None: ...

    def set_space_types(self, env_spaces_data_dict: Any) -> None: ...

    def get_env_actions(self, env_obs_data_dict: Any, env_state_info_dict: Any) -> tuple[int, Any]: ...

    def cleanup(self) -> None: ...


#: Reads the metric values a controller has logged so far.
MetricsReader = Callable[[AgentController], dict[str, float]]


def _empty_metrics(_: AgentController) -> dict[str, float]:
    return {}


def count_finished_episodes(timestep_data: Any) -> int:
    """How many episodes ended in this round.

    A round hands over ``{env_id: (timesteps, shared_info, state)}``. The
    timesteps flagged terminated or truncated are the last timestep of an
    episode, and one environment can end more than one episode in a round, so an
    episode is identified by its environment and its timestep together. Several
    agents in the same environment share that timestep, and their episodes count
    once.
    """
    ended: set[tuple[Any, Any]] = set()
    if not isinstance(timestep_data, dict):
        return 0
    for env_id, entry in timestep_data.items():
        timesteps = entry[0] if isinstance(entry, tuple) else entry
        for timestep in timesteps:
            if getattr(timestep, "terminated", False) or getattr(timestep, "truncated", False):
                ended.add((env_id, getattr(timestep, "timestep_id", id(timestep))))
    return len(ended)


class RLGymBackend:
    """Runs collection rounds on a live RLGym-learn environment set."""

    def __init__(
        self,
        envs: EnvInterface,
        controller: AgentController,
        *,
        launch_delay: float = 0.0,
        read_metrics: MetricsReader | None = None,
    ) -> None:
        self._envs = envs
        self._controller = controller
        self._launch_delay = launch_delay
        self._read_metrics = read_metrics or _empty_metrics
        self._rounds = 0
        self._timesteps = 0
        self._episodes = 0
        self._obs_data: Any = {}
        self._state_info: Any = {}
        self._closed = False

    # -- what the trainer asks about --------------------------------------

    @property
    def iteration(self) -> int:
        return self._rounds

    @property
    def environment_steps(self) -> int:
        return self._timesteps

    @property
    def episodes(self) -> int:
        return self._episodes

    @property
    def environments(self) -> int:
        return self._envs.n_procs

    # -- the round --------------------------------------------------------

    def run_iteration(self) -> IterationResult:
        if self._closed:
            raise BackendError("the backend has been closed")
        (
            collected,
            env_close_reason_dict,
            env_obs_data_dict,
            timestep_data,
            env_state_info_dict,
            env_spaces_data_dict,
        ) = self._envs.collect_env_responses(self._obs_data, self._state_info)

        self._timesteps += collected
        self._episodes += count_finished_episodes(timestep_data)
        # A learning step reports its metrics by printing them.
        with library_output_on_stderr():
            self._controller.handle_env_closes(env_close_reason_dict)
            self._controller.process_timestep_data(timestep_data)
            self._controller.set_space_types(env_spaces_data_dict)
            self._rounds += 1

            procs_to_add, env_actions = self._controller.get_env_actions(env_obs_data_dict, env_state_info_dict)
        if len(env_actions) != len(env_obs_data_dict):
            raise BackendError(
                "the agent controller must answer for every environment it was given: "
                f"{len(env_obs_data_dict)} asked, {len(env_actions)} answered"
            )
        if not env_actions and not procs_to_add:
            # Every environment has closed and the controller wants no more. The
            # coordinator treats this as the end of a run, so the trainer is told
            # the same thing instead of being left to spin.
            return IterationResult(
                iteration=self._rounds,
                metrics=self._read_metrics(self._controller),
                timesteps=collected,
                episodes=count_finished_episodes(timestep_data),
                finished=True,
            )
        if env_actions:
            self._envs.send_env_actions(env_actions)
        if procs_to_add:
            self._envs.add_processes(procs_to_add, self._launch_delay)

        self._obs_data = env_obs_data_dict
        self._state_info = env_state_info_dict

        return IterationResult(
            iteration=self._rounds,
            metrics=self._read_metrics(self._controller),
            timesteps=collected,
            episodes=count_finished_episodes(timestep_data),
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._envs.cleanup()
        self._controller.cleanup()
