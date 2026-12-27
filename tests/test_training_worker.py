from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

import pytest
from rocket_league_ai.communication.protocol import (
    PROTOCOL_VERSION,
    ChartPoint,
    Command,
    ProtocolError,
    StatsUpdate,
    TrainingStats,
    WorkerStatus,
    decode_command,
    decode_stats,
    encode_command,
    encode_stats,
)
from rocket_league_ai.dashboard.models import ProcessState, SourceNotReady, TrainingStatus
from rocket_league_ai.gui.main import MainWindow
from rocket_league_ai.training.process_source import WorkerProcessSource


def _stats_line(**overrides) -> str:
    values = {
        "status": WorkerStatus.RUNNING,
        "ppo_iteration": 12,
        "total_environment_steps": 39936,
        "total_episodes": 100,
        "elapsed_seconds": 2.5,
        "eta_seconds": 10.0,
        "steps_per_second": 15974.4,
        "average_training_reward": -0.25,
        "parallel_environments": 16,
    }
    values.update(overrides)
    chart = {"iteration": values["ppo_iteration"], "average_reward": values["average_training_reward"]}
    return json.dumps({"v": PROTOCOL_VERSION, "type": "stats", "stats": values, "chart": chart})


def test_protocol_round_trip_and_validation():
    assert decode_command(encode_command(Command.START)) is Command.START
    assert decode_command(encode_command(Command.STOP)) is Command.STOP
    assert json.loads(encode_command(Command.START))["v"] == PROTOCOL_VERSION

    update = StatsUpdate(
        stats=TrainingStats(
            status=WorkerStatus.RUNNING,
            ppo_iteration=12,
            total_environment_steps=39936,
            total_episodes=100,
            elapsed_seconds=2.5,
            eta_seconds=None,
            steps_per_second=15974.4,
            average_training_reward=-0.25,
            parallel_environments=16,
        ),
        chart=ChartPoint(iteration=12, average_reward=-0.25),
    )
    encoded = encode_stats(update)
    assert encoded.endswith("\n")
    assert decode_stats(encoded) == update

    # A message without the version field is still readable (older peer).
    legacy = json.loads(encoded)
    legacy.pop("v")
    assert decode_stats(json.dumps(legacy)) == update

    for bad in (
        "{not json",
        "[]",
        '{"type":"command","command":"pause"}',
        '{"type":"command","command":"start","extra":1}',
    ):
        with pytest.raises(ProtocolError):
            decode_command(bad)

    for bad in (
        "{not json",
        _stats_line(status="paused"),
        _stats_line(ppo_iteration=-1),
        _stats_line(ppo_iteration=True),
        _stats_line(elapsed_seconds=float("nan")),
        _stats_line(unexpected="field"),
    ):
        with pytest.raises(ProtocolError):
            decode_stats(bad)


def test_protocol_refuses_a_newer_version_instead_of_guessing():
    newer_command = json.dumps({"v": PROTOCOL_VERSION + 1, "type": "command", "command": "start"})
    with pytest.raises(ProtocolError, match="newer than this build supports"):
        decode_command(newer_command)
    newer_stats = json.loads(_stats_line())
    newer_stats["v"] = PROTOCOL_VERSION + 1
    with pytest.raises(ProtocolError, match="newer than this build supports"):
        decode_stats(json.dumps(newer_stats))


def test_worker_process_reaches_completed_status():
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "rocket_league_ai.training.worker",
            "--start-iteration",
            "3",
            "--target-iterations",
            "5",
            "--interval",
            "0.01",
            "--environments",
            "2",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdin is not None and process.stdout is not None
    try:
        initial = decode_stats(process.stdout.readline())
        assert initial.stats.status is WorkerStatus.STOPPED
        process.stdin.write(encode_command(Command.START))
        process.stdin.flush()
        updates = []
        for line in process.stdout:
            update = decode_stats(line)
            updates.append(update)
            if update.stats.status is WorkerStatus.COMPLETED:
                break
        assert any(update.stats.status is WorkerStatus.RUNNING for update in updates)
        completed = updates[-1]
        assert completed.stats.status is WorkerStatus.COMPLETED
        assert completed.stats.ppo_iteration == 5
        process.stdin.close()
        assert process.wait(timeout=3) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=3)


def test_worker_numbers_are_consistent_with_each_other():
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "rocket_league_ai.training.worker",
            "--target-iterations",
            "50",
            "--interval",
            "0.02",
            "--environments",
            "4",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdin is not None and process.stdout is not None
    try:
        decode_stats(process.stdout.readline())
        process.stdin.write(encode_command(Command.START))
        process.stdin.flush()
        last = None
        for _ in range(6):
            last = decode_stats(process.stdout.readline())
        assert last is not None
        stats = last.stats
        assert stats.ppo_iteration > 0
        assert stats.total_environment_steps == stats.ppo_iteration * 4 * 208
        assert stats.steps_per_second == pytest.approx(
            stats.total_environment_steps / stats.elapsed_seconds, rel=0.2
        )
        assert stats.eta_seconds == pytest.approx((50 - stats.ppo_iteration) * 0.02)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=3)


def _wait_until(qapp, predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    qapp.processEvents()
    return predicate()


@pytest.fixture
def windows(qapp):
    opened: list[MainWindow] = []
    sources: list[WorkerProcessSource] = []

    def _open(source: WorkerProcessSource) -> MainWindow:
        window = MainWindow(data_source=source)
        window.resize(1400, 950)
        window.show()
        qapp.processEvents()
        opened.append(window)
        sources.append(source)
        return window

    yield _open

    for window in opened:
        window.close()
        window.deleteLater()
    for source in sources:
        source.close()
    qapp.processEvents()


def test_source_reports_not_ready_until_the_worker_speaks(qapp, windows):
    # A worker that never speaks. The ready window is long here and closed by hand below,
    # so the test says what the source does rather than how fast the machine built a window:
    # a short window raced the setup on a loaded CI runner and failed once in a while.
    source = WorkerProcessSource(
        worker_command=[sys.executable, "-c", "import time; time.sleep(5)"], ready_timeout=30.0
    )
    started = time.monotonic()
    window = windows(source)
    assert time.monotonic() - started < 2.0, "building the window must not block on the worker"

    with pytest.raises(SourceNotReady):
        source.snapshot()
    assert not window.dashboard.action_start.isEnabled()

    source.ready_timeout = 0.0
    assert _wait_until(qapp, lambda: isinstance(window.last_refresh_error, RuntimeError), timeout=3)
    assert "did not report within" in str(window.last_refresh_error)
    assert window.dashboard.error_banner.isVisible()


def test_gui_controls_separate_worker_process_and_streams_updates(qapp, windows):
    source = WorkerProcessSource(worker_arguments=("--interval", "0.02", "--target-iterations", "200000"))
    window = windows(source)
    dashboard = window.dashboard

    assert source.pid != os.getpid()
    assert source.process.poll() is None
    assert _wait_until(qapp, lambda: dashboard.snapshot is not None)
    initial = source.snapshot()
    assert initial.is_demo is False
    assert initial.unimplemented_sections == (
        "checkpoints",
        "evaluations",
        "networks",
        "rewards",
        "resources",
    )
    assert initial.training_status is TrainingStatus.IDLE
    assert initial.ppo_iteration == 0
    assert initial.training_process.pid == source.pid
    assert initial.training_process.state is ProcessState.STOPPED
    assert initial.observer_process.state is ProcessState.UNAVAILABLE
    assert dashboard.action_start.isEnabled()
    assert not dashboard.action_pause.isEnabled()
    assert not dashboard.action_resume.isEnabled()
    assert not dashboard.action_stop.isEnabled()

    # The worker protocol cannot pause, so the control is not offered at all.
    assert "not supported" in dashboard.action_pause.toolTip()
    dashboard.command_requested.emit("pause")
    assert "only supports Start and Stop" in window.statusBar().currentMessage()

    dashboard.action_start.click()
    assert "Start command sent to the training worker" in window.statusBar().currentMessage()
    assert _wait_until(
        qapp,
        lambda: dashboard.snapshot is not None
        and dashboard.snapshot.training_status is TrainingStatus.RUNNING
        and dashboard.snapshot.ppo_iteration > 0
        and len(dashboard.reward_chart.points) > 1,
    )
    assert dashboard.action_stop.isEnabled()
    assert not dashboard.action_start.isEnabled()
    running = source.snapshot()
    assert running.training_process.pid == source.pid != os.getpid()
    assert running.training_process.state is ProcessState.RUNNING
    assert "Training started in worker process." in [event.message for event in running.recent_events]

    dashboard.action_stop.click()
    assert _wait_until(
        qapp,
        lambda: dashboard.snapshot is not None
        and dashboard.snapshot.training_status is TrainingStatus.IDLE
        and dashboard.action_start.isEnabled()
        and not dashboard.action_stop.isEnabled(),
    )
    stopped = source.snapshot()
    assert "Training stopped in worker process." in [event.message for event in stopped.recent_events]

    window.close()
    assert source.process.poll() is not None


def test_restart_continues_the_run_instead_of_rewinding_the_chart(qapp, windows):
    source = WorkerProcessSource(worker_arguments=("--interval", "0.02", "--target-iterations", "200000"))
    window = windows(source)
    dashboard = window.dashboard
    assert _wait_until(qapp, lambda: dashboard.snapshot is not None)

    dashboard.action_start.click()
    assert _wait_until(qapp, lambda: len(dashboard.reward_chart.points) > 4)
    dashboard.action_stop.click()
    assert _wait_until(
        qapp,
        lambda: dashboard.snapshot is not None
        and dashboard.snapshot.training_status is TrainingStatus.IDLE,
    )
    stopped_iteration = dashboard.snapshot.ppo_iteration
    points_before = len(dashboard.reward_chart.points)

    dashboard.action_start.click()
    assert _wait_until(
        qapp,
        lambda: dashboard.snapshot is not None
        and dashboard.snapshot.ppo_iteration > stopped_iteration,
    )
    assert len(dashboard.reward_chart.points) > points_before
    iterations = [iteration for iteration, _ in dashboard.reward_chart.points]
    assert iterations == sorted(iterations)


def test_initial_worker_failure_disables_controls_and_gui_stays_usable(qapp, windows):
    source = WorkerProcessSource(
        worker_command=[
            sys.executable,
            "-c",
            "import sys; sys.stderr.write('worker exploded\\n'); sys.exit(3)",
        ]
    )
    window = windows(source)
    dashboard = window.dashboard

    assert _wait_until(qapp, lambda: isinstance(window.last_refresh_error, RuntimeError))
    assert "exited with code 3" in str(window.last_refresh_error)
    assert "worker exploded" in str(window.last_refresh_error)
    assert "Dashboard refresh failed" in window.statusBar().currentMessage()
    assert dashboard.error_banner.isVisible()
    assert not any(
        button.isEnabled()
        for button in (
            dashboard.action_start,
            dashboard.action_pause,
            dashboard.action_resume,
            dashboard.action_stop,
        )
    )
    assert window.isVisible()
    window.show_page("Rewards")
    assert window.current_page_name == "Rewards"
    window.show_page("Dashboard")
    assert dashboard.isVisible()


def test_worker_crash_after_start_disables_controls(qapp, windows):
    source = WorkerProcessSource(worker_arguments=("--interval", "0.02", "--target-iterations", "200000"))
    window = windows(source)
    dashboard = window.dashboard
    assert _wait_until(qapp, lambda: dashboard.snapshot is not None)

    os.kill(source.pid, signal.SIGKILL)
    source.process.wait(timeout=3)
    assert _wait_until(qapp, lambda: _snapshot_failed(source))
    window.refresh_dashboard()

    assert isinstance(window.last_refresh_error, RuntimeError)
    assert "exited with code -9" in str(window.last_refresh_error)
    assert "Dashboard refresh failed" in window.statusBar().currentMessage()
    assert dashboard.error_banner.isVisible()
    assert not dashboard.action_start.isEnabled()
    assert not dashboard.action_pause.isEnabled()
    assert not dashboard.action_resume.isEnabled()
    assert not dashboard.action_stop.isEnabled()
    dashboard.action_start.click()
    assert not dashboard.action_start.isEnabled()
    assert window.isVisible()


def test_a_giant_protocol_line_is_refused_instead_of_buffered(qapp, windows):
    script = (
        "import sys, json\n"
        "sys.stdout.write(json.dumps({'v': 1, 'type': 'stats', 'stats': {'status': 'running'}, "
        "'chart': {'iteration': 1, 'average_reward': 1.0}, 'pad': 'x' * 400000}) + '\\n')\n"
        "sys.stdout.flush()\n"
        "import time; time.sleep(5)\n"
    )
    source = WorkerProcessSource(worker_command=[sys.executable, "-c", script])
    source.max_line_characters = 1000
    window = windows(source)

    assert _wait_until(qapp, lambda: isinstance(window.last_refresh_error, RuntimeError))
    assert "exceeded" in str(window.last_refresh_error)


def _snapshot_failed(source: WorkerProcessSource) -> bool:
    try:
        source.snapshot()
    except SourceNotReady:
        return False
    except RuntimeError:
        return True
    return False


def test_the_real_worker_reports_only_measured_numbers():
    from io import StringIO

    from rocket_league_ai.communication.protocol import Command, WorkerStatus, decode_stats, encode_command
    from rocket_league_ai.training.worker import RealTrainingWorker

    class FakeTrainer:
        def __init__(self) -> None:
            self.iteration = 0
            self.started = False
            self.stopped = False

        def start(self) -> None:
            self.started = True

        def stop(self) -> None:
            self.stopped = True

        def run(self, max_iterations=None) -> int:
            self.iteration += 1
            return 1

    trainer = FakeTrainer()
    worker = RealTrainingWorker(
        trainer,
        target_iterations=2,
        environment_steps=lambda: trainer.iteration * 10,
        average_reward=lambda: None,
        environments=1,
        total_episodes=lambda: 0,
    )
    output = StringIO()

    worker.run(input_stream=StringIO(encode_command(Command.START)), output_stream=output)

    updates = [decode_stats(line) for line in output.getvalue().splitlines() if line.strip()]
    assert updates[0].stats.status is WorkerStatus.STOPPED
    assert updates[0].stats.average_training_reward is None, "nothing has been measured yet"
    assert updates[-1].stats.status is WorkerStatus.COMPLETED
    assert updates[-1].stats.total_environment_steps == 20
    assert trainer.started


def test_an_unmeasured_reward_has_no_chart_point():
    from io import StringIO

    from rocket_league_ai.communication.protocol import Command, decode_stats, encode_command
    from rocket_league_ai.training.worker import RealTrainingWorker

    class FakeTrainer:
        iteration = 0

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def run(self, max_iterations=None) -> int:
            self.iteration += 1
            return 1

    worker = RealTrainingWorker(
        FakeTrainer(),
        target_iterations=1,
        environment_steps=lambda: 5,
        average_reward=lambda: None,
        environments=1,
        total_episodes=lambda: 2,
    )
    output = StringIO()

    worker.run(input_stream=StringIO(encode_command(Command.START)), output_stream=output)

    updates = [decode_stats(line) for line in output.getvalue().splitlines() if line.strip()]
    assert all(update.chart is None for update in updates), "no point is charted without a measurement"
    assert updates[-1].stats.total_episodes == 2


def test_a_line_the_library_printed_on_the_stream_does_not_stop_the_run():
    """The learn extension writes to fd 1 from C++; that must not kill the dashboard."""
    import time

    from rocket_league_ai.communication.protocol import StatsUpdate, TrainingStats, WorkerStatus, encode_stats
    from rocket_league_ai.training.process_source import WorkerProcessSource

    class FakeProcess:
        pid = 4242

        def __init__(self) -> None:
            import io

            self.stdin = io.StringIO()
            self.stderr = io.StringIO("")
            self._lines = (
                [
                    "PPO Metrics/Average Reward: 0.5\n",
                    encode_stats(
                        StatsUpdate(
                            stats=TrainingStats(
                                status=WorkerStatus.RUNNING,
                                ppo_iteration=3,
                                total_environment_steps=90,
                                total_episodes=1,
                                elapsed_seconds=1.0,
                                eta_seconds=2.0,
                                steps_per_second=90.0,
                                average_training_reward=0.5,
                                parallel_environments=1,
                            ),
                            chart=None,
                        )
                    ),
                ]
            )
            self.stdout = io.StringIO("".join(self._lines))

        def poll(self) -> int:
            return 0

        def wait(self, timeout=None) -> int:
            return 0

    source = WorkerProcessSource(
        worker_command=["fake-worker"],
        process_factory=lambda *args, **kwargs: FakeProcess(),
    )
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and source._update is None:
        time.sleep(0.02)

    assert source._update is not None, "the message after the printed line was read"
    assert source._update.stats.ppo_iteration == 3
    warnings = [event for event in source._events if event.severity.value == "warning"]
    assert any("not a message" in event.message for event in warnings)
    source.close()
