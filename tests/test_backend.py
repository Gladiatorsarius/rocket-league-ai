from __future__ import annotations

import pytest
from rlgym_learn._rlgym_learn import Timestep
from rocket_league_ai.training.backend import BackendError, RLGymBackend, count_finished_episodes


def timestep(env_id: int, timestep_id: int, agent: str = "blue-0", *, terminated=False, truncated=False):
    """A real Timestep, built the way the library builds one."""
    return Timestep(
        env_id=env_id,
        timestep_id=timestep_id,
        previous_timestep_id=timestep_id - 1 if timestep_id else None,
        agent_id=agent,
        obs=None,
        next_obs=None,
        action=None,
        reward=0.0,
        terminated=terminated,
        truncated=truncated,
    )


class FakeEnvs:
    """One round of responses in the shapes collect_env_responses returns."""

    def __init__(
        self, timesteps: int = 4, envs: int = 2, timestep_data: dict | None = None, all_closed: bool = False
    ) -> None:
        self.n_procs = envs
        self._timesteps = timesteps
        self._timestep_data = (
            timestep_data
            if timestep_data is not None
            else {0: ([timestep(0, 1, terminated=True)], None, None)}
        )
        self.calls: list[str] = []
        self.sent_actions: list[dict] = []
        self.cleaned = False
        self.all_closed = all_closed

    def collect_env_responses(self, prev_obs_data, prev_state_info):
        self.calls.append("collect")
        if self.all_closed:
            return (0, {}, {}, {}, {}, {})
        return (
            self._timesteps,
            {},
            {0: (["blue-0"], [0.0])},
            self._timestep_data,
            {0: (None, None, None, None)},
            {0: {"blue-0": ("discrete", "discrete")}},
        )

    def send_env_actions(self, env_actions) -> None:
        self.calls.append("send_actions")
        self.sent_actions.append(env_actions)

    def add_processes(self, count: int, spawn_delay: float = 0.0) -> None:
        self.calls.append(f"add_processes:{count}")

    def cleanup(self) -> None:
        self.calls.append("cleanup")
        self.cleaned = True


class FakeController:
    def __init__(self, procs_to_add: int = 0, actions: dict | None = None) -> None:
        self.calls: list[str] = []
        self._procs_to_add = procs_to_add
        self._actions = {0: "action"} if actions is None else actions
        self.cleaned = False

    def handle_env_closes(self, env_close_reason_dict) -> None:
        self.calls.append("handle_env_closes")

    def process_timestep_data(self, timestep_data) -> None:
        self.calls.append("process_timestep_data")

    def set_space_types(self, env_spaces_data_dict) -> None:
        self.calls.append("set_space_types")

    def get_env_actions(self, env_obs_data_dict, env_state_info_dict):
        self.calls.append("get_env_actions")
        return self._procs_to_add, self._actions

    def cleanup(self) -> None:
        self.calls.append("cleanup")
        self.cleaned = True


def test_a_round_calls_the_library_in_the_order_the_coordinator_does() -> None:
    envs, controller = FakeEnvs(), FakeController()
    backend = RLGymBackend(envs, controller)

    result = backend.run_iteration()

    assert controller.calls == [
        "handle_env_closes",
        "process_timestep_data",
        "set_space_types",
        "get_env_actions",
    ]
    assert envs.calls == ["collect", "send_actions"]
    assert result.iteration == 1
    assert result.timesteps == 4
    assert result.episodes == 1
    assert not result.finished
    assert envs.sent_actions == [{0: "action"}]


def test_episodes_are_counted_from_the_real_timestep_shape() -> None:
    """One environment can end two episodes in a round, and each agent shares one."""
    data = {
        0: (
            [
                timestep(0, 10, "blue-0", terminated=True),
                timestep(0, 10, "orange-0", terminated=True),
                timestep(0, 11, "blue-0", terminated=True),
                timestep(0, 11, "orange-0", terminated=True),
            ],
            None,
            None,
        ),
        1: ([timestep(1, 4, "blue-0", truncated=True)], None, None),
    }

    assert count_finished_episodes(data) == 3
    assert count_finished_episodes({}) == 0


def test_a_round_without_episode_ends_counts_none() -> None:
    data = {0: ([timestep(0, 10, "blue-0"), timestep(0, 10, "orange-0")], None, None)}
    assert count_finished_episodes(data) == 0


def test_the_backend_counts_rounds_and_environment_steps_separately() -> None:
    envs, controller = FakeEnvs(), FakeController()
    backend = RLGymBackend(envs, controller)

    for _ in range(3):
        backend.run_iteration()

    assert backend.iteration == 3
    assert backend.environment_steps == 12
    assert backend.environments == 2


def test_a_controller_that_asks_for_processes_gets_them() -> None:
    envs, controller = FakeEnvs(), FakeController(procs_to_add=2)
    backend = RLGymBackend(envs, controller, launch_delay=0.5)

    backend.run_iteration()

    assert "add_processes:2" in envs.calls


def test_an_answer_for_every_environment_is_required() -> None:
    envs, controller = FakeEnvs(), FakeController(actions={})
    backend = RLGymBackend(envs, controller)

    with pytest.raises(BackendError, match="answer for every environment"):
        backend.run_iteration()


def test_every_environment_closing_is_a_clean_finish_not_a_failure() -> None:
    envs, controller = FakeEnvs(all_closed=True), FakeController(actions={})
    backend = RLGymBackend(envs, controller)

    result = backend.run_iteration()

    assert result.finished
    assert envs.calls == ["collect"]


def test_metrics_come_from_the_controller_and_are_absent_when_it_logs_none() -> None:
    envs, controller = FakeEnvs(), FakeController()
    logged: dict[str, float] = {}

    backend = RLGymBackend(envs, controller, read_metrics=lambda _: dict(logged))
    assert backend.run_iteration().metrics == {}

    logged["policy_loss"] = -0.3
    assert backend.run_iteration().metrics == {"policy_loss": -0.3}


def test_close_cleans_the_environments_and_the_controller_once() -> None:
    envs, controller = FakeEnvs(), FakeController()
    backend = RLGymBackend(envs, controller)

    backend.close()
    backend.close()

    assert envs.cleaned
    assert controller.cleaned
    assert envs.calls.count("cleanup") == 1
    assert controller.calls.count("cleanup") == 1
    with pytest.raises(BackendError, match="closed"):
        backend.run_iteration()


def test_a_finished_round_completes_the_trainer_without_a_failure() -> None:
    from rocket_league_ai.training.trainer import Trainer, TrainerState

    envs, controller = FakeEnvs(all_closed=True), FakeController(actions={})
    trainer = Trainer(RLGymBackend(envs, controller), target_iterations=100)

    trainer.start()
    trainer.run()

    assert trainer.state is TrainerState.COMPLETED
    assert trainer.detail == "every environment has closed"


def test_a_learning_step_that_prints_keeps_the_protocol_stream_clean(capsys) -> None:
    """A learn reports its metrics by printing them, and stdout carries protocol lines."""

    class PrintingController(FakeController):
        def process_timestep_data(self, timestep_data) -> None:
            print("PPO Metrics/Average Reward: 0.5")
            super().process_timestep_data(timestep_data)

    envs, controller = FakeEnvs(), PrintingController()
    backend = RLGymBackend(envs, controller)

    backend.run_iteration()

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Average Reward" in captured.err
