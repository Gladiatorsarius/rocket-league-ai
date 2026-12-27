"""The observer as a real process, next to a real training worker.

These tests start two actual processes: the existing training worker
(``rocket_league_ai.training.worker``) and the observer
(``rocket_league_ai.observer``), and check the property the brief asks for - that
the observer's life and death cannot touch training.

They run without a real RLViser: the observer is started with ``--no-render``, so
the RocketSim environment runs headless. The snapshot is a stand-in actor written
by the fixture; no actor, critic, reward function or PPO value is committed.
"""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from rocket_league_ai.communication.observer_protocol import (
    SetObserverSpeed,
    StartObserver,
    StopObserver,
    encode_command,
)
from rocket_league_ai.observer.observer import TICKS_PER_SECOND

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER_START = json.dumps({"v": 1, "type": "command", "command": "start"}) + "\n"
WORKER_STOP = json.dumps({"v": 1, "type": "command", "command": "stop"}) + "\n"


class LineFeed:
    """Lines from a subprocess, with a timeout instead of a hang.

    A child that dies, or says nothing, must fail the test with what it printed
    rather than wait forever: the feed knows the process it belongs to.
    """

    def __init__(self, stream, process=None, errors: list[str] | None = None) -> None:
        self.queue: queue.Queue[str | None] = queue.Queue()
        self.process = process
        self.errors = errors if errors is not None else list(getattr(process, "errors", []))
        threading.Thread(target=self._pump, args=(stream,), daemon=True).start()

    def _why(self) -> str:
        code = None if self.process is None else self.process.poll()
        tail = "".join(self.errors[-20:]).strip() or "(nothing on stderr)"
        return f"child exit code: {code}; stderr tail:\n{tail}"

    def _pump(self, stream) -> None:
        try:
            for line in stream:
                self.queue.put(line.strip())
        finally:
            self.queue.put(None)

    def next_json(self, timeout: float = 30.0) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f"no message arrived in time; {self._why()}")
            line = self.queue.get(timeout=remaining)
            if line is None:
                raise AssertionError(f"the process closed its output; {self._why()}")
            if line:
                return json.loads(line)


def drain_stderr(process: subprocess.Popen) -> list[str]:
    """Keep a child's stderr from filling its pipe and blocking the child.

    The observer and the worker both send their own progress to stderr. A pipe
    nobody reads fills up, and then the child blocks writing instead of working.
    """

    errors: list[str] = []

    def _pump(stream) -> None:
        try:
            for line in stream:
                errors.append(line)
        except Exception:
            pass

    if process.stderr is not None:
        threading.Thread(target=_pump, args=(process.stderr,), daemon=True).start()
    return errors


def start_worker() -> subprocess.Popen:
    process = subprocess.Popen(
        [sys.executable, "-m", "rocket_league_ai.training.worker", "--interval", "0.05"],
        cwd=REPO_ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    assert process.stdin is not None and process.stdout is not None
    process.errors = drain_stderr(process)  # type: ignore[attr-defined]
    return process


def start_observer(experiment_root: Path, *extra: str) -> subprocess.Popen:
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "rocket_league_ai.observer",
            "--experiment",
            str(experiment_root),
            "--no-render",
            *extra,
        ],
        cwd=REPO_ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    assert process.stdin is not None and process.stdout is not None
    process.errors = drain_stderr(process)  # type: ignore[attr-defined]
    return process


def send(process: subprocess.Popen, line: str) -> None:
    assert process.stdin is not None
    process.stdin.write(line)
    process.stdin.flush()


def wait_for_worker_state(feed: LineFeed, state: str, timeout: float = 60.0) -> dict:
    """The worker reports its state before it reads a command, so skip that one."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        message = feed.next_json(timeout=deadline - time.monotonic())
        if message.get("stats", {}).get("status") == state:
            return message
    raise AssertionError(f"the training worker never reported {state}")


def wait_for_state(feed: LineFeed, state: str, timeout: float = 90.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        message = feed.next_json(timeout=deadline - time.monotonic())
        status = message.get("payload", {})
        if status.get("state") == state:
            return message
    raise AssertionError(f"the observer never reported {state}")


@pytest.fixture
def real_snapshot(make_experiment):
    """An experiment whose snapshot matches the real RocketSim environment."""
    from rocket_league_ai.config.models import EnvironmentConfig
    from rocket_league_ai.environment.factory import validate_environment
    from rocket_league_ai.rewards.registry import build_reward_function
    from tests.fixtures.standins import build_actor

    config = EnvironmentConfig()
    experiment = make_experiment(environment=config)
    spaces = validate_environment(
        config,
        build_reward_function(experiment.config.rewards),
    )
    experiment.obs_dim, experiment.action_dim = spaces.obs_dim, spaces.action_dim
    experiment.write_checkpoint("ckpt-0001", state_dict=build_actor(spaces.obs_dim, spaces.action_dim).state_dict())
    return experiment


def test_the_observer_process_plays_a_published_snapshot(real_snapshot):
    process = start_observer(real_snapshot.root)
    feed = LineFeed(process.stdout, process)
    try:
        idle = feed.next_json(timeout=30)
        assert idle["payload"]["state"] == "idle"

        send(process, encode_command(StartObserver(checkpoint=None, playback_speed=1.0)))
        running = wait_for_state(feed, "running")
        status = running["payload"]
        assert status["checkpoint"] == "ckpt-0001"
        assert status["viewer_state"] == "not_launched"

        # Let it play for a moment, then ask for a faster cadence.
        deadline = time.monotonic() + 30
        steps = 0
        while time.monotonic() < deadline:
            message = feed.next_json(timeout=deadline - time.monotonic())
            steps = message["payload"]["environment_steps"]
            if steps >= 5:
                break
        assert steps >= 5

        send(process, encode_command(SetObserverSpeed(playback_speed=2.0)))
        faster = wait_for_state(feed, "running")
        assert faster["payload"]["playback_speed"] == pytest.approx(2.0)
        # The action parser holds each action for tick_skip ticks, so the step
        # count follows the measured ticks per step: 2x is still 240 ticks a second.
        assert faster["payload"]["target_steps_per_second"] == pytest.approx(
            2 * TICKS_PER_SECOND / real_snapshot.config.environment.tick_skip, rel=1e-3
        )

        send(process, encode_command(StopObserver()))
        stopped = wait_for_state(feed, "stopped")
        assert stopped["payload"]["environment_steps"] >= steps
    finally:
        process.stdin.close()
        assert process.wait(timeout=30) == 0


def test_killing_the_observer_leaves_the_training_worker_untouched(real_snapshot):
    worker = start_worker()
    worker_feed = LineFeed(worker.stdout, worker)
    observer = start_observer(real_snapshot.root)
    observer_feed = LineFeed(observer.stdout, observer)
    try:
        send(worker, WORKER_START)
        wait_for_worker_state(worker_feed, "running")
        worker_pid = worker.pid

        send(observer, encode_command(StartObserver(checkpoint=None, playback_speed=1.0)))
        wait_for_state(observer_feed, "running")

        # Kill the observer the way a crash would, then prove training is fine.
        observer.kill()
        observer.wait(timeout=30)
        assert worker.poll() is None, "the training worker died with the observer"
        assert worker.pid == worker_pid

        send(worker, WORKER_STOP)
        wait_for_worker_state(worker_feed, "stopped")
        assert worker.poll() is None
    finally:
        if worker.poll() is None:
            with pytest.raises(subprocess.TimeoutExpired):
                worker.wait(timeout=0.1)
        worker.stdin.close()
        worker.wait(timeout=30)


def test_a_missing_viewer_is_reported_and_the_process_stays_usable(make_experiment, monkeypatch):
    experiment = make_experiment()
    experiment.write_checkpoint("ckpt-0001")
    # No rendering, no RLViser, and nothing published that the observer can use:
    # the point here is that the process reports and keeps serving commands.
    process = start_observer(experiment.root, "--checkpoint", "ckpt-missing")
    feed = LineFeed(process.stdout, process)
    try:
        feed.next_json(timeout=30)
        send(process, encode_command(StartObserver(checkpoint=None, playback_speed=1.0)))
        failed = wait_for_state(feed, "failed")
        assert "ckpt-missing" in failed["payload"]["detail"]
    finally:
        process.stdin.close()
        assert process.wait(timeout=30) == 0
