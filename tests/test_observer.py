"""What the observer does, proven with stand-ins.

Every test here runs without RLViser, without RocketSim and without a display:
the environment, the policy and the viewer are the stand-ins from
``tests/fixtures/standins.py`` and pacing uses a fake clock. The properties under
test are the ones the brief names: the observer ticks a snapshot without touching
a trainer, closing it leaves training alone, playback speed changes only the
observer's cadence, and a missing viewer is a clear error instead of a crash.
"""

from __future__ import annotations

import ast
import hashlib
from dataclasses import replace
from pathlib import Path

import pytest
from rocket_league_ai.config.models import EnvironmentConfig, ExperimentConfig, ObserverConfig
from rocket_league_ai.integrations.rlviser import RLViserUnavailable
from rocket_league_ai.observer.models import ObserverState
from rocket_league_ai.observer.observer import Observer, ObserverError, ObserverSettings, Pacer
from tests.fixtures.standins import StandInEnvironment, StandInPolicy, StandInViewer

PACKAGE = Path(__file__).resolve().parents[1] / "rocket_league_ai" / "observer"


class FakeClock:
    """A clock the test drives, so pacing is checked without sleeping."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def tree_digest(root: Path) -> dict[str, str]:
    """Every file under ``root`` with its bytes, so a write cannot hide."""
    digest: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


def build_observer(experiment, *, render: bool = False, speed: float = 1.0, viewer=None, clock=None):
    settings = ObserverSettings(
        experiment_root=experiment.root,
        config=experiment.config,
        playback_speed=speed,
        render=render,
    )
    fake = clock or FakeClock()
    observer = Observer(
        settings,
        environment=StandInEnvironment(obs_dim=experiment.obs_dim),
        policy=StandInPolicy(),
        viewer=viewer,
        clock=fake.clock,
        sleep=fake.sleep,
    )
    return observer, fake


def test_the_observer_ticks_the_snapshot_without_writing_anything(make_experiment):
    experiment = make_experiment()
    experiment.write_checkpoint("ckpt-0001", iteration=42)
    before = tree_digest(experiment.root)
    observer, _clock = build_observer(experiment)

    observer.prepare()
    for _ in range(25):
        status = observer.tick()

    assert status.state is ObserverState.RUNNING
    assert status.environment_steps == 25
    assert status.checkpoint_id == "ckpt-0001"
    assert status.checkpoint_iteration == 42
    # No weights written, no training state read or rewritten, no new files.
    assert tree_digest(experiment.root) == before
    assert observer._policy.observations  # the policy really saw observations


def test_episode_boundaries_are_counted_and_the_environment_resets(make_experiment):
    experiment = make_experiment()
    experiment.write_checkpoint("ckpt-0001")
    observer, _clock = build_observer(experiment)
    environment = observer._environment
    observer.prepare()

    for _ in range(7):
        observer.tick()

    # The stand-in ends an episode every three steps: two finished episodes, and
    # the environment was reset twice by the space probe and the start plus twice
    # at the episode boundaries.
    assert observer.status().episodes == 2
    assert environment.resets == 4


def test_playback_speed_changes_only_the_observers_cadence(make_experiment):
    experiment = make_experiment(environment=EnvironmentConfig(tick_skip=8, game_speed=100.0))
    experiment.write_checkpoint("ckpt-0001")
    config_before = (experiment.root / "config.json").read_bytes()
    observer, clock = build_observer(experiment)
    observer.prepare()

    # The stand-in advances one tick per step, so real time is the physics rate.
    assert observer.target_steps_per_second == pytest.approx(120.0)
    observer.tick()  # the first step anchors the cadence and runs immediately
    observer.tick()
    observer.set_playback_speed(2.0)
    assert observer.target_steps_per_second == pytest.approx(240.0)
    observer.tick()  # a new speed re-anchors, so this step runs immediately
    observer.tick()
    observer.set_playback_speed(0.5)
    assert observer.target_steps_per_second == pytest.approx(60.0)
    observer.tick()
    observer.tick()

    assert clock.sleeps[0] == pytest.approx(1 / 120, rel=1e-6)
    assert clock.sleeps[1] == pytest.approx(1 / 240, rel=1e-6)
    assert clock.sleeps[2] == pytest.approx(1 / 60, rel=1e-6)
    # The environment the observer plays, and the frozen configuration on disk,
    # are exactly as they were: speed is a cadence, not a setting.
    assert observer.settings.config.environment.tick_skip == 8
    assert observer.settings.config.environment.game_speed == 100.0
    assert (experiment.root / "config.json").read_bytes() == config_before


@pytest.mark.parametrize("speed", [0.05, 0.0, -1.0, 10.5, float("nan"), float("inf")])
def test_a_speed_outside_the_configured_range_is_refused(make_experiment, speed):
    experiment = make_experiment()
    experiment.write_checkpoint("ckpt-0001")
    observer, _clock = build_observer(experiment)

    with pytest.raises(ObserverError, match="playback speed"):
        observer.set_playback_speed(speed)
    assert observer.playback_speed == 1.0


def test_the_allowed_range_comes_from_the_configuration_model():
    assert ObserverConfig(playback_speed=0.1).issues() == []
    assert ObserverConfig(playback_speed=10.0).issues() == []
    assert ObserverConfig(playback_speed=10.1).issues()


def test_pacing_reanchors_instead_of_bursting_when_it_is_behind():
    clock = FakeClock()
    pacer = Pacer(10.0, clock=clock.clock, sleep=clock.sleep)

    assert pacer.wait() == 0.0  # first call only anchors
    clock.now += 5.0  # the process was busy for five seconds
    assert pacer.wait() == 0.0
    assert clock.sleeps == []
    assert pacer.wait() == pytest.approx(0.1)


def test_a_missing_checkpoint_is_an_actionable_error(make_experiment):
    experiment = make_experiment()
    observer, _clock = build_observer(experiment)

    with pytest.raises(ObserverError, match="no checkpoint has been published"):
        observer.prepare()
    assert observer.status().state is ObserverState.FAILED


def test_the_viewer_is_attached_before_the_first_render_and_gets_the_speed(make_experiment):
    experiment = make_experiment()
    experiment.write_checkpoint("ckpt-0001")
    viewer = StandInViewer()
    observer, _clock = build_observer(experiment, render=True, viewer=viewer, speed=2.0)
    observer.prepare()

    assert viewer.events[0] == "attach"
    assert viewer.speeds == [2.0]
    assert observer.status().viewer_state == "running"

    observer.tick()
    assert observer._environment.renders == 1
    observer.set_playback_speed(4.0)
    assert viewer.speeds[-1] == 4.0


def test_no_rendering_means_no_viewer_calls(make_experiment):
    experiment = make_experiment()
    experiment.write_checkpoint("ckpt-0001")
    observer, _clock = build_observer(experiment, render=False)
    observer.prepare()
    observer.tick()

    assert observer._environment.renders == 0
    assert observer.status().viewer_state == "not_launched"


def test_a_missing_viewer_fails_the_observer_with_its_message(make_experiment):
    experiment = make_experiment()
    experiment.write_checkpoint("ckpt-0001")
    viewer = StandInViewer(fail_attach=RLViserUnavailable("No executable named 'rlviser' was found"))
    observer, _clock = build_observer(experiment, render=True, viewer=viewer)

    with pytest.raises(ObserverError, match="rlviser"):
        observer.prepare()
    status = observer.status()
    assert status.state is ObserverState.FAILED
    assert "rlviser" in status.message


def test_a_render_failure_is_reported_instead_of_raised(make_experiment):
    experiment = make_experiment()
    experiment.write_checkpoint("ckpt-0001")
    observer, _clock = build_observer(experiment, render=True, viewer=StandInViewer())
    observer.prepare()
    observer._environment.fail_render = True

    status = observer.tick()

    assert status.state is ObserverState.FAILED
    assert "simulation failed" in status.message


def test_a_speed_set_in_the_viewer_window_is_adopted_once(make_experiment):
    experiment = make_experiment()
    experiment.write_checkpoint("ckpt-0001")
    viewer = StandInViewer(viewer_speed=1.0)
    observer, _clock = build_observer(experiment, render=True, viewer=viewer)
    observer.prepare()
    observer.tick()
    assert observer.playback_speed == 1.0

    viewer._viewer_speed = 3.0  # the user pressed '+' in the RLViser window
    observer.tick()

    assert observer.playback_speed == 3.0
    assert viewer.speeds[-1] == 3.0


def test_closing_the_observer_closes_its_own_environment_and_viewer(make_experiment):
    experiment = make_experiment()
    experiment.write_checkpoint("ckpt-0001")
    viewer = StandInViewer()
    observer, _clock = build_observer(experiment, render=True, viewer=viewer)
    observer.prepare()
    environment = observer._environment

    observer.close()

    assert environment.closed is True
    assert viewer.events[-1] == "close"
    assert observer.status().state is ObserverState.STOPPED


def test_the_measured_rate_comes_from_the_clock(make_experiment):
    experiment = make_experiment()
    experiment.write_checkpoint("ckpt-0001")
    observer, clock = build_observer(experiment)
    observer.prepare()
    for _ in range(5):
        observer.tick()

    measured = observer.measured_steps_per_second()
    assert measured == pytest.approx(120.0, rel=1e-3)
    assert clock.now > 0.0


def test_settings_can_be_read_from_an_experiment_directory(make_experiment):
    experiment = make_experiment()
    settings = ObserverSettings.from_experiment(experiment.root, playback_speed=2.0, render=False)

    assert settings.config.name == experiment.config.name
    assert settings.playback_speed == 2.0
    assert settings.render is False
    # One tick per step for a plain parser, so 2x is 240 steps per second.
    assert settings.target_steps_per_second(1) == pytest.approx(240.0)


def test_a_directory_without_a_configuration_says_what_is_missing(tmp_path):
    with pytest.raises(ObserverError, match="cannot be read"):
        ObserverSettings.from_experiment(tmp_path)


def test_the_observer_package_never_imports_training():
    """The separation is structural, not a promise in a comment."""
    forbidden = "rocket_league_ai.training"
    offenders: list[str] = []
    for path in sorted(PACKAGE.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                offenders.extend(
                    f"{path.name}: {alias.name}" for alias in node.names if alias.name.startswith(forbidden)
                )
            elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith(forbidden):
                offenders.append(f"{path.name}: {node.module}")
    assert offenders == []


def test_the_observer_never_writes_the_training_state_file(make_experiment):
    experiment = make_experiment()
    directory = experiment.write_checkpoint("ckpt-0001")
    state_before = (directory / "state.pt").read_bytes()
    snapshot_before = (directory / "snapshot.pt").read_bytes()
    observer, _clock = build_observer(experiment)
    observer.prepare()
    for _ in range(5):
        observer.tick()
    observer.close()

    assert (directory / "state.pt").read_bytes() == state_before
    assert (directory / "snapshot.pt").read_bytes() == snapshot_before


def test_a_status_can_be_replaced_for_reporting(make_experiment):
    experiment = make_experiment()
    experiment.write_checkpoint("ckpt-0001")
    observer, _clock = build_observer(experiment)
    observer.prepare()

    status = replace(observer.status(), message="custom")

    assert status.message == "custom"
    assert status.checkpoint_id == "ckpt-0001"


def test_the_cadence_is_pinned_by_ticks_advanced_on_a_real_environment(make_experiment):
    """Real time means 120 physics ticks per second, whatever a step costs.

    The observer measures how many ticks one step advances instead of assuming it,
    so this test drives a real RocketSim environment and pins both numbers.
    """
    from rocket_league_ai.config.models import EnvironmentConfig, RewardComponentConfig, RewardConfig
    from rocket_league_ai.environment.factory import build_env
    from rocket_league_ai.observer.observer import TICKS_PER_SECOND, measure_ticks_per_step
    from rocket_league_ai.rewards.registry import build_reward_function

    config = EnvironmentConfig(tick_skip=8, game_speed=100.0)
    environment = build_env(
        config,
        build_reward_function(
            RewardConfig(
                components=(RewardComponentConfig(name="constant"),),
                search_paths=("tests/fixtures",),
            )
        ),
    )
    environment.reset()
    engine = environment.transition_engine
    arena = getattr(engine, "arena", None) or getattr(engine, "_arena", None)

    before = arena.tick_count
    ticks_per_step = measure_ticks_per_step(environment)  # the observer's calibration step
    after = arena.tick_count
    assert ticks_per_step == after - before
    assert ticks_per_step >= 1

    settings = ObserverSettings(
        experiment_root=make_experiment().root,
        config=ExperimentConfig(name="cadence", environment=config),
        render=False,
    )
    steps_per_second = settings.base_steps_per_second(ticks_per_step)

    # Whatever a step costs in ticks, one second of playback is one second of
    # physics at 1x.
    assert steps_per_second * ticks_per_step == pytest.approx(TICKS_PER_SECOND)
    environment.close()
