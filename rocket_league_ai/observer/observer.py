"""The observer: a snapshot played back in its own simulation.

The observer owns a RocketSim environment of its own, built from the experiment's
frozen configuration, and reads only published snapshots. It never writes
weights, never reads ``state.pt``, and never talks to the training process: the
only thing it shares with training is the experiment directory, and it only
reads from it.

Playback speed is the observer's own cadence. It changes how many simulation
steps the observer performs per wall-clock second; it does not touch the
environment configuration, the snapshot, or anything training uses.
"""

from __future__ import annotations

import contextlib
import math
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from rocket_league_ai.config.io import ConfigError, load_config
from rocket_league_ai.config.models import ExperimentConfig, ObserverConfig
from rocket_league_ai.environment.factory import (
    EnvironmentError,
    EnvironmentSpaces,
    build_env,
    probe_spaces,
)
from rocket_league_ai.integrations.rlviser import RLViserError, RLViserViewer
from rocket_league_ai.observer.models import ObserverState, ObserverStatus
from rocket_league_ai.observer.policy import SnapshotError, SnapshotPolicy
from rocket_league_ai.observer.snapshot import (
    CheckpointError,
    CheckpointMetadata,
    checkpoints_directory,
    resolve_checkpoint,
)
from rocket_league_ai.rewards.registry import RewardRegistryError, build_reward_function

#: RocketSim's physics tick rate at the normal game speed.
TICKS_PER_SECOND = 120.0
#: ``EnvironmentConfig.game_speed`` value that means "normal speed".
NORMAL_GAME_SPEED = 100.0
#: How many tick timestamps the measured steps-per-second is taken over.
RATE_WINDOW = 30


class ObserverError(RuntimeError):
    """The observer cannot start or continue, with a reason worth showing."""


class ObserverEnvironment(Protocol):
    """The part of an RLGym environment the observer uses."""

    @property
    def agents(self) -> Sequence[Any]: ...

    def reset(self) -> dict[Any, Any]: ...

    def step(self, actions: dict[Any, Any]) -> tuple[dict[Any, Any], Any, dict[Any, bool], dict[Any, bool]]: ...

    def render(self) -> Any: ...

    def close(self) -> None: ...


class ObserverPolicy(Protocol):
    """Whatever turns an observation into an action."""

    def act(self, observation: Any) -> Any: ...


class ObserverViewer(Protocol):
    """The viewer the observer draws into."""

    def attach(self) -> None: ...

    def state(self) -> str: ...

    def detail(self) -> str: ...

    def set_speed(self, speed: float) -> None: ...

    def viewer_speed(self) -> float | None: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class ObserverSettings:
    """Everything the observer needs, frozen before it starts."""

    experiment_root: Path
    config: ExperimentConfig
    checkpoint: str | None = None
    playback_speed: float = 1.0
    render: bool = True

    @classmethod
    def from_experiment(
        cls,
        experiment_root: str | Path,
        *,
        checkpoint: str | None = None,
        playback_speed: float = 1.0,
        render: bool = True,
    ) -> ObserverSettings:
        """Read the frozen configuration an experiment directory holds."""
        root = Path(experiment_root).expanduser().resolve()
        config_path = root / "config.json"
        try:
            config = load_config(config_path)
        except ConfigError as exc:
            raise ObserverError(
                f"the experiment configuration {config_path} cannot be read: {exc}"
            ) from exc
        return cls(
            experiment_root=root,
            config=config,
            checkpoint=checkpoint if checkpoint is not None else config.observer.checkpoint,
            playback_speed=playback_speed,
            render=render,
        )

    def base_steps_per_second(self, ticks_per_step: int) -> float:
        """Steps per second that play back at real time.

        ``ticks_per_step`` is how many physics ticks one step advances, which
        depends on the action parser (a plain lookup table advances one tick, a
        tick-skipping wrapper advances ``tick_skip``). It is measured on the real
        environment rather than assumed, so real-time playback stays real time.
        """
        environment = self.config.environment
        ticks_per_second = TICKS_PER_SECOND * (environment.game_speed / NORMAL_GAME_SPEED)
        return ticks_per_second / max(1, ticks_per_step)

    def target_steps_per_second(self, ticks_per_step: int) -> float:
        return self.base_steps_per_second(ticks_per_step) * self.playback_speed


def measure_ticks_per_step(environment: ObserverEnvironment) -> int:
    """How many physics ticks one step advances, read from the running engine.

    RLGym's lookup table turns the agent's choice into per-tick controls, so a
    plain parser advances one tick per step while a tick-skipping parser advances
    ``tick_skip``. Measuring it keeps playback at real speed either way instead of
    trusting a formula that only holds for one of them.
    """
    engine = getattr(environment, "transition_engine", None)
    arena = getattr(engine, "arena", None) or getattr(engine, "_arena", None)
    before = getattr(arena, "tick_count", None)
    agents = list(environment.agents)
    if before is None or not agents:
        return 1
    import numpy as np

    environment.step({agent: np.zeros(1, dtype=np.int64) for agent in agents})
    after = getattr(arena, "tick_count", None)
    if after is None:
        return 1
    return max(1, int(after) - int(before))


class Pacer:
    """Real-time pacing for the observer's own steps.

    Only the observer's cadence depends on this. Nothing here reaches the
    training process, the experiment configuration or the snapshot.
    """

    def __init__(
        self,
        steps_per_second: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._clock = clock
        self._sleep = sleep
        self._deadline: float | None = None
        self._steps_per_second = 0.0
        self.set_rate(steps_per_second)

    @property
    def steps_per_second(self) -> float:
        return self._steps_per_second

    def set_rate(self, steps_per_second: float) -> None:
        if not math.isfinite(steps_per_second) or steps_per_second <= 0.0:
            raise ValueError(f"steps per second must be a positive number, not {steps_per_second!r}")
        self._steps_per_second = steps_per_second
        # Re-anchor, so a speed change takes effect immediately instead of after
        # the interval the old speed had already queued up.
        self._deadline = None

    def wait(self) -> float:
        """Sleep until the next step is due; returns the seconds slept."""
        now = self._clock()
        interval = 1.0 / self._steps_per_second
        if self._deadline is None:
            # The first step happens immediately; the cadence starts after it.
            self._deadline = now
            return 0.0
        self._deadline += interval
        delay = self._deadline - now
        if delay <= 0.0:
            # Behind schedule: re-anchor instead of bursting to catch up.
            self._deadline = now
            return 0.0
        self._sleep(delay)
        return delay


class LateRenderer:
    """An RLGym renderer that does nothing until a viewer is attached.

    The environment needs its renderer when it is built, but RLViser is only
    started once the snapshot has been validated. This lets both be true without
    launching a window for a checkpoint that cannot be played.
    """

    def __init__(self) -> None:
        self._target: Any = None

    def attach(self, target: Any) -> None:
        self._target = target

    def render(self, state: Any, shared_info: Any) -> None:
        if self._target is not None:
            self._target.render(state, shared_info)

    def close(self) -> None:
        # The viewer owns its own lifecycle; closing the environment must not
        # quit a window the viewer still reports on.
        return None


class Observer:
    """One snapshot, played back in the observer's own environment."""

    def __init__(
        self,
        settings: ObserverSettings,
        *,
        environment: ObserverEnvironment | None = None,
        policy: ObserverPolicy | None = None,
        viewer: ObserverViewer | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self._clock = clock
        self._environment = environment
        self._policy = policy
        self._viewer = viewer
        self._renderer = LateRenderer()
        self._spaces: EnvironmentSpaces | None = None
        self._metadata: CheckpointMetadata | None = None
        self._observation: dict[Any, Any] = {}
        self._state = ObserverState.IDLE
        self._message = "The observer has not started."
        self._steps = 0
        self._episodes = 0
        self._tick_times: deque[float] = deque(maxlen=RATE_WINDOW)
        self._playback_speed = 1.0
        self._ticks_per_step = max(1, settings.config.environment.tick_skip)
        self._pacer = Pacer(
            settings.base_steps_per_second(self._ticks_per_step), clock=clock, sleep=sleep
        )
        self._last_reported_speed: float | None = None
        self.set_playback_speed(settings.playback_speed)

    # -- configuration ----------------------------------------------------------
    @property
    def state(self) -> ObserverState:
        return self._state

    @property
    def playback_speed(self) -> float:
        return self._playback_speed

    @property
    def target_steps_per_second(self) -> float:
        return self._pacer.steps_per_second

    @property
    def ticks_per_step(self) -> int:
        return self._ticks_per_step

    def set_playback_speed(self, speed: float) -> None:
        """Change how fast the observer plays, and nothing else."""
        value = float(speed)
        issues = ObserverConfig(playback_speed=value).issues()
        if issues:
            raise ObserverError(issues[0])
        self._playback_speed = value
        self._pacer.set_rate(self.settings.base_steps_per_second(self._ticks_per_step) * value)
        if self._viewer is not None and self._state is ObserverState.RUNNING:
            try:
                self._viewer.set_speed(value)
                self._last_reported_speed = value
            except RLViserError as exc:
                self._message = f"The playback speed changed to {value:g}x, but RLViser did not accept it: {exc}"

    # -- lifecycle --------------------------------------------------------------
    def prepare(self) -> None:
        """Resolve the checkpoint, build the environment, load the snapshot."""
        if self._state is ObserverState.RUNNING:
            return
        settings = self.settings
        try:
            metadata = resolve_checkpoint(
                checkpoints_directory(settings.experiment_root),
                settings.checkpoint,
                experiment=settings.config.name,
            )
            self._metadata = metadata
            if self._environment is None:
                self._environment = self._build_environment(settings.config)
            self._spaces = probe_spaces(self._environment)
            self._ticks_per_step = measure_ticks_per_step(self._environment)
            self._pacer.set_rate(
                settings.base_steps_per_second(self._ticks_per_step) * self._playback_speed
            )
            if self._policy is None:
                self._policy = SnapshotPolicy.from_snapshot(settings.config, metadata, self._spaces)
            if settings.render and self._viewer is None:
                # One packet per step, so the viewer is told how many steps make a
                # second at 1x.
                self._viewer = RLViserViewer(
                    tick_rate=settings.base_steps_per_second(self._ticks_per_step)
                )
            if self._viewer is not None:
                self._viewer.attach()
                self._renderer.attach(self._viewer_renderer())
                self._viewer.set_speed(self._playback_speed)
                self._last_reported_speed = self._playback_speed
            self._observation = self._environment.reset()
        except (
            CheckpointError,
            SnapshotError,
            EnvironmentError,
            RewardRegistryError,
            RLViserError,
            ObserverError,
        ) as exc:
            # A half-built environment would keep its RocketSim engine alive for
            # the life of the process, so close whatever exists before failing.
            self._release_environment()
            self._state = ObserverState.FAILED
            self._message = str(exc)
            raise ObserverError(str(exc)) from exc

        self._steps = 0
        self._episodes = 0
        self._tick_times.clear()
        self._state = ObserverState.RUNNING
        self._message = f"Observing checkpoint {metadata.describe()}."

    def _release_environment(self) -> None:
        if self._environment is not None:
            with contextlib.suppress(Exception):
                self._environment.close()
            self._environment = None

    def _build_environment(self, config: ExperimentConfig) -> ObserverEnvironment:
        reward = build_reward_function(config.rewards)
        environment: ObserverEnvironment = build_env(config.environment, reward, renderer=self._renderer)
        return environment

    def _viewer_renderer(self) -> Any:
        renderer = getattr(self._viewer, "renderer", None)
        if not callable(renderer):
            return None
        return renderer()

    def tick(self) -> ObserverStatus:
        """Advance the observer by one paced simulation step."""
        if self._state is not ObserverState.RUNNING or self._environment is None or self._policy is None:
            return self.status()
        self._pacer.wait()
        self._sync_viewer_speed()
        try:
            actions = {
                agent: self._policy.act(observation) for agent, observation in self._observation.items()
            }
            observations, _rewards, terminated, truncated = self._environment.step(actions)
            self._steps += 1
            if any(terminated.values()) or any(truncated.values()):
                self._episodes += 1
                observations = self._environment.reset()
            self._observation = observations
            if self.settings.render:
                self._environment.render()
        except RLViserError as exc:
            self._fail(f"RLViser stopped: {exc}")
        except Exception as exc:  # the observer must report, not crash the process
            self._fail(f"the observer simulation failed: {exc}")
        self._tick_times.append(self._clock())
        return self.status()

    def _sync_viewer_speed(self) -> None:
        """Adopt a speed the user changed in the RLViser window itself."""
        if self._viewer is None or self._last_reported_speed is None:
            return
        reported = self._viewer.viewer_speed()
        if reported is None or not math.isfinite(reported):
            return
        if abs(reported - self._last_reported_speed) <= 1e-6:
            return
        try:
            self.set_playback_speed(reported)
        except ObserverError:
            # The viewer's keys step past the allowed range; keep playing at the
            # last speed the observer accepted.
            return

    def _fail(self, message: str) -> None:
        self._state = ObserverState.FAILED
        self._message = message

    def close(self) -> None:
        self._release_environment()
        if self._viewer is not None:
            with contextlib.suppress(RLViserError):
                self._viewer.close()
            self._viewer = None
        if self._state is not ObserverState.FAILED:
            self._state = ObserverState.STOPPED
            self._message = "The observer is stopped."

    # -- reporting --------------------------------------------------------------
    def measured_steps_per_second(self) -> float:
        if len(self._tick_times) < 2:
            return 0.0
        elapsed = self._tick_times[-1] - self._tick_times[0]
        if elapsed <= 0.0:
            return 0.0
        return (len(self._tick_times) - 1) / elapsed

    def status(self) -> ObserverStatus:
        viewer_state = "not_launched"
        viewer_detail = ""
        if self._viewer is not None:
            try:
                viewer_state = self._viewer.state()
                viewer_detail = self._viewer.detail()
            except Exception as exc:  # a viewer that cannot report is a viewer problem
                viewer_state = "failed"
                viewer_detail = str(exc)
        metadata = self._metadata
        return ObserverStatus(
            state=self._state,
            checkpoint_id=metadata.id if metadata is not None else None,
            checkpoint_iteration=metadata.iteration if metadata is not None else None,
            environment_steps=self._steps,
            episodes=self._episodes,
            playback_speed=self._playback_speed,
            steps_per_second=self.measured_steps_per_second(),
            target_steps_per_second=self.settings.base_steps_per_second(self._ticks_per_step)
            * self._playback_speed,
            viewer_state=viewer_state,
            viewer_detail=viewer_detail,
            message=self._message,
            updated_at=datetime.now(),
        )

    def with_status(self, **changes: Any) -> ObserverStatus:
        """A copy of the current status with a few fields replaced."""
        return replace(self.status(), **changes)
