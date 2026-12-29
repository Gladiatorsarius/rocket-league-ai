from __future__ import annotations

from dataclasses import replace
from datetime import datetime

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QLabel
from rocket_league_ai.dashboard.fake_data import FakeDashboardSource, build_fake_snapshot
from rocket_league_ai.dashboard.models import (
    DashboardEvent,
    DashboardSnapshot,
    ProcessInfo,
    ProcessState,
    ResourceUsage,
    RewardComponent,
    Severity,
    TrainingStatus,
)
from rocket_league_ai.gui.main import PAGE_NAMES, MainWindow
from rocket_league_ai.gui.pages.rlbot import RLBotPage


@pytest.fixture
def make_window(qapp):
    windows: list[MainWindow] = []

    def _make(data_source) -> MainWindow:
        window = MainWindow(data_source=data_source)
        window.resize(1400, 950)
        window.show()
        qapp.processEvents()
        windows.append(window)
        return window

    yield _make

    for window in windows:
        window.close()
        window.deleteLater()
    qapp.processEvents()


def visible_label_texts(widget) -> list[str]:
    return [label.text() for label in widget.findChildren(QLabel) if label.isVisible()]


def table_cells(table) -> list[list[str]]:
    return [
        [table.item(row, column).text() for column in range(table.columnCount())]
        for row in range(table.rowCount())
    ]


def test_complete_fake_snapshot_contains_rewards_and_networks():
    snapshot = build_fake_snapshot()

    assert snapshot.is_demo is True
    assert snapshot.experiment_name == "baseline-demo"
    assert snapshot.experiment_description
    assert snapshot.reward_configuration == "Soccar Baseline v2"
    assert snapshot.latest_log_path.endswith(".log")

    assert snapshot.training_status is TrainingStatus.RUNNING
    assert snapshot.ppo_iteration == 1280
    assert snapshot.target_iterations == 2000
    assert snapshot.total_environment_steps == 8_512_000
    assert snapshot.total_episodes == 21_480
    assert snapshot.parallel_environments == 32
    assert snapshot.average_training_reward == pytest.approx(1.84)
    assert len(snapshot.reward_history) == 17
    assert [point.iteration for point in snapshot.reward_history] == sorted(
        point.iteration for point in snapshot.reward_history
    )
    assert snapshot.reward_history[-1].average_reward == pytest.approx(1.84)

    rewards = snapshot.rewards
    assert rewards
    assert {"Offensive", "Defensive", "Movement", "Ball interaction", "Mechanics"} <= {
        reward.category for reward in rewards
    }
    assert any(reward.enabled for reward in rewards)
    assert any(not reward.enabled for reward in rewards)
    assert all(reward.description for reward in rewards)
    assert all(reward.weight > 0 for reward in rewards)
    assert sum(reward.contribution for reward in rewards if reward.enabled) == pytest.approx(
        snapshot.average_training_reward
    )
    goal_reward = next(reward for reward in rewards if reward.name == "Goal Reward")
    assert goal_reward.contribution / snapshot.average_training_reward > 0.6

    networks = snapshot.networks
    assert {network.role for network in networks} == {"Actor", "Critic"}
    assert all(network.name for network in networks)
    assert all(":" in network.module_path for network in networks)
    assert all(network.parameter_count > 0 for network in networks)
    assert all(network.observation_dimension == 89 for network in networks)
    assert all(network.output_dimension > 0 for network in networks)
    assert all(network.action_space for network in networks)
    assert all(network.compatible for network in networks)
    assert all(network.notes for network in networks)

    assert snapshot.latest_checkpoint is not None
    assert snapshot.best_checkpoint is not None
    assert snapshot.latest_checkpoint.identifier == "baseline-demo-iter-01250"
    assert snapshot.best_checkpoint.identifier == "baseline-demo-iter-01000"
    assert snapshot.best_checkpoint.is_best is True
    assert snapshot.latest_checkpoint.resumable is True
    assert snapshot.latest_checkpoint.path
    assert snapshot.latest_checkpoint.architecture

    assert snapshot.latest_evaluation is not None
    assert snapshot.best_evaluation is not None
    assert snapshot.latest_evaluation.checkpoint_id == snapshot.latest_checkpoint.identifier
    assert snapshot.best_evaluation.checkpoint_id == snapshot.best_checkpoint.identifier
    assert snapshot.latest_evaluation.episodes == 32
    assert snapshot.best_evaluation.episodes == 32
    assert 0.0 <= snapshot.latest_evaluation.win_rate <= 1.0
    assert snapshot.latest_evaluation.goal_difference == 16
    assert snapshot.best_evaluation.goal_difference == 25

    resources = snapshot.resources
    assert resources.cpu_percent > 0
    assert resources.ram_percent == pytest.approx(58.4375)
    assert resources.gpu_percent is not None
    assert resources.vram_percent is not None
    assert snapshot.training_process.state is ProcessState.RUNNING
    assert snapshot.training_process.pid is not None
    assert snapshot.observer_process.state is ProcessState.RUNNING
    assert snapshot.observer_process.pid is not None

    assert {event.severity for event in snapshot.recent_events} == {
        Severity.INFO,
        Severity.WARNING,
        Severity.ERROR,
    }


def test_dashboard_renders_complete_fake_data(qapp, make_window):
    source = FakeDashboardSource()
    window = make_window(source)
    dashboard = window.dashboard
    snapshot = source.snapshot()

    assert window.current_page_name == "Dashboard"
    assert tuple(window.nav_buttons) == PAGE_NAMES
    assert len(window.nav_buttons) == 13

    texts = "\n".join(visible_label_texts(dashboard))
    for expected in (
        "baseline-demo",
        "Demo experiment with simulated values for dashboard development.",
        "DEMO DATA · simulated values",
        "Running",
        "PPO iteration 1,280 of 2,000",
        "Elapsed: 3h 22m",
        "Estimated remaining: 1h 54m",
        "1,280",
        "8,512,000",
        "21,480",
        "724.5",
        "32",
        "1.840",
        "65.6%",
        "Win rate over 32 games",
        "Checkpoint: baseline-demo-iter-01250",
        "41 / 25 (+16)",
        "1.720",
        "2026-12-27 00:09",
        "Checkpoint baseline-demo-iter-01000",
        "71.9% win rate over 32 games",
        "baseline-demo-iter-01250",
        "1,250 PPO iterations · 8,320,000 environment steps",
        "Full resumable checkpoint · 48.6 MB",
        "DemoActorMLP + DemoCriticMLP",
        "experiments/baseline-demo/checkpoints/iter_01250.pt",
        "baseline-demo-iter-01000 · iteration 1,000 · best evaluated",
        "Best evaluated win rate: 71.9%",
        "Training process",
        "Observer process",
        "PID 48213 · 32 worker environments · 1 learner",
        "PID 48277 · Independent RocketSim observer",
        "63.2%",
        "18.7 / 32.0 GiB (58%)",
        "78.0%",
        "5.4 / 12.0 GiB (45%)",
        "Actor network",
        "Critic network",
        "DemoActorMLP",
        "DemoCriticMLP",
        "1,284,352",
        "463,745",
        "89",
        "Discrete / LookupTable (8)",
        "Value estimate (1)",
        "Compatible",
        "Active configuration: Soccar Baseline v2",
        "Goal Reward accounts for 62.5% of the signed total reward",
        "One component dominates the reward signal",
        "Checkpoint baseline-demo-iter-01250 evaluated: 65.6% win rate over 32 games.",
        "Checkpoint baseline-demo-iter-01250 saved and published.",
        "Observer connection timed out; observer restarted independently (training unaffected).",
    ):
        assert expected in texts, f"Missing dashboard text: {expected!r}"

    assert dashboard.demo_badge.isVisible()
    assert window.statusBar().currentMessage() == "Dashboard updated · demo data (fake values)"

    actor_card = dashboard.actor_network_card
    critic_card = dashboard.critic_network_card
    assert (
        actor_card.details.values["module"].text().replace("\n", "")
        == "rocket_league_ai.ai.networks:build_demo_actor"
    )
    assert (
        critic_card.details.values["module"].text().replace("\n", "")
        == "rocket_league_ai.ai.networks:build_demo_critic"
    )
    assert actor_card.details.values["observation"].text() == "89"
    assert actor_card.details.values["output"].text() == "8"
    assert critic_card.details.values["output"].text() == "1"
    assert actor_card.compatibility_badge.text() == "Compatible"
    assert critic_card.compatibility_badge.text() == "Compatible"

    assert len(dashboard.reward_chart.points) == len(snapshot.reward_history)
    assert dashboard.reward_chart.points[-1] == (1280, 1.84)
    assert "17 points" in dashboard.reward_chart.accessibleDescription()
    qapp.processEvents()
    assert not dashboard.reward_chart.grab().isNull()
    assert not window.grab().isNull()

    assert dashboard.reward_table.rowCount() == 6
    cells = table_cells(dashboard.reward_table)
    assert cells[0] == ["Goal Reward", "Offensive", "10", "Yes", "+1.150", "62.5%"]
    assert cells[1] == ["Ball Touch", "Ball interaction", "1", "Yes", "+0.310", "16.8%"]
    assert cells[4] == ["Aerial Touch", "Mechanics", "1", "Yes", "+0.070", "3.8%"]
    assert cells[5] == ["Boost Efficiency", "Movement", "0.5", "No", "—", "—"]
    assert dashboard.dominant_reward_warning.isVisible()

    event_rows = dashboard.findChildren(QFrame, "eventRow")
    assert len(event_rows) == 5
    event_texts = "\n".join(visible_label_texts(dashboard))
    for severity_label in ("Info", "Warning", "Error"):
        assert severity_label in event_texts

    assert {
        "start": dashboard.action_start.isEnabled(),
        "pause": dashboard.action_pause.isEnabled(),
        "resume": dashboard.action_resume.isEnabled(),
        "stop": dashboard.action_stop.isEnabled(),
    } == {"start": False, "pause": True, "resume": False, "stop": True}

    layout_texts = "\n".join(visible_label_texts(dashboard))
    assert "Training metric: average episode reward per PPO update." in layout_texts
    assert "Separate from training metrics." in layout_texts

    window.resize(1024, 700)
    qapp.processEvents()
    assert dashboard.minimumSizeHint().width() <= dashboard.width()
    content = dashboard.scroll_area.widget()
    assert content.minimumSizeHint().width() <= content.width()
    for name, button in window.nav_buttons.items():
        assert button.fontMetrics().horizontalAdvance(name) <= button.width() - 24


def test_dashboard_controls_refresh_and_navigation(qapp, make_window):
    source = FakeDashboardSource()
    window = make_window(source)
    dashboard = window.dashboard

    commands: list[str] = []
    dashboard.command_requested.connect(commands.append)

    dashboard.action_pause.click()
    dashboard.action_stop.click()
    assert commands == ["pause", "stop"]
    assert "not connected" in window.statusBar().currentMessage()
    dashboard.action_start.click()  # disabled while running
    dashboard.action_resume.click()  # disabled while running
    assert commands == ["pause", "stop"]

    updated = replace(
        source.snapshot(),
        training_status=TrainingStatus.PAUSED,
        ppo_iteration=1300,
        total_environment_steps=8_704_000,
        elapsed_seconds=3 * 3600 + 40 * 60,
        eta_seconds=1 * 3600 + 30 * 60,
        is_demo=False,
    )
    source.publish(updated)
    dashboard.refresh_button.click()
    qapp.processEvents()

    texts = "\n".join(visible_label_texts(dashboard))
    assert "PPO iteration 1,300 of 2,000" in texts
    assert "8,704,000" in texts
    assert "Paused" in texts
    assert "Elapsed: 3h 40m" in texts
    assert "Estimated remaining: 1h 30m" in texts
    assert not dashboard.demo_badge.isVisible()
    assert window.statusBar().currentMessage() == "Dashboard updated"
    assert {
        "start": dashboard.action_start.isEnabled(),
        "pause": dashboard.action_pause.isEnabled(),
        "resume": dashboard.action_resume.isEnabled(),
        "stop": dashboard.action_stop.isEnabled(),
    } == {"start": False, "pause": False, "resume": True, "stop": True}

    dashboard.open_viewer_button.click()
    assert window.current_page_name == "Simulation Viewer / RLViser"
    # The viewer page is implemented now, so it is a real page rather than a
    # placeholder; it still has to be honest about having no experiment open.
    assert "Simulation Viewer / RLViser" not in window.placeholder_pages
    assert window.viewer.experiment_label.text() == "No experiment open"
    assert window.viewer.availability_badge.text() == "No experiment"

    window.nav_buttons["Rewards"].click()
    assert window.current_page_name == "Rewards"
    assert window.rewards_page.isVisible()
    assert "Rewards" not in window.placeholder_pages

    window.show_page("Dashboard")
    dashboard.open_logs_button.click()
    assert window.current_page_name == "Logs and Diagnostics"
    assert window.logs_page.isVisible()
    assert "Logs and Diagnostics" not in window.placeholder_pages

    window.nav_buttons["Dashboard"].click()
    assert window.current_page_name == "Dashboard"
    assert dashboard.isVisible()


def test_dashboard_shows_unavailable_and_empty_states_honestly(qapp, make_window):
    snapshot = replace(
        build_fake_snapshot(),
        experiment_description="",
        training_status=TrainingStatus.IDLE,
        ppo_iteration=0,
        target_iterations=0,
        total_environment_steps=0,
        total_episodes=0,
        elapsed_seconds=0,
        eta_seconds=None,
        steps_per_second=0.0,
        parallel_environments=0,
        average_training_reward=0.0,
        reward_history=(),
        latest_checkpoint=None,
        best_checkpoint=None,
        latest_evaluation=None,
        best_evaluation=None,
        resources=ResourceUsage(
            cpu_percent=0.0,
            ram_used_gb=0.0,
            ram_total_gb=0.0,
            gpu_percent=None,
            vram_used_gb=None,
            vram_total_gb=None,
        ),
        training_process=ProcessInfo(role="Training", state=ProcessState.STOPPED),
        observer_process=ProcessInfo(role="Observer", state=ProcessState.UNAVAILABLE),
        recent_events=(),
        reward_configuration="",
        rewards=(),
        networks=(),
        latest_log_path="",
        is_demo=False,
    )
    window = make_window(FakeDashboardSource(snapshot))
    dashboard = window.dashboard
    texts = "\n".join(visible_label_texts(dashboard))

    assert not dashboard.demo_badge.isVisible()
    assert "PPO iteration 0 (no target set)" in texts
    assert "Estimated remaining: Unavailable" in texts
    assert "No checkpoints saved yet" in texts
    assert "No checkpoint marked as best" in texts
    assert "No evaluation results yet" in texts
    assert "No best checkpoint yet" in texts
    assert dashboard.reward_table.rowCount() == 0
    assert dashboard.reward_empty_label.isVisible()
    assert not dashboard.dominant_reward_warning.isVisible()
    assert dashboard.reward_chart.points == []
    assert "No reward history available" in dashboard.reward_chart.accessibleDescription()
    assert not dashboard.reward_chart.grab().isNull()
    assert "Stopped" in texts
    assert "Unavailable" in texts
    assert "No events recorded." in texts
    assert dashboard.actor_network_card.compatibility_badge.text() == "Unavailable"
    assert dashboard.critic_network_card.compatibility_badge.text() == "Unavailable"
    assert dashboard.action_start.isEnabled()
    assert not dashboard.action_pause.isEnabled()
    assert not dashboard.action_resume.isEnabled()
    assert not dashboard.action_stop.isEnabled()
    qapp.processEvents()
    assert not window.grab().isNull()


def test_dashboard_refresh_failure_is_surfaced(qapp, make_window):
    class BrokenSource:
        def snapshot(self) -> DashboardSnapshot:
            raise RuntimeError("simulated source failure")

    window = make_window(BrokenSource())
    assert isinstance(window.last_refresh_error, RuntimeError)
    assert "Dashboard refresh failed: simulated source failure" in window.statusBar().currentMessage()
    assert window.isVisible()
    dashboard = window.dashboard
    assert {
        "start": dashboard.action_start.isEnabled(),
        "pause": dashboard.action_pause.isEnabled(),
        "resume": dashboard.action_resume.isEnabled(),
        "stop": dashboard.action_stop.isEnabled(),
    } == {"start": False, "pause": False, "resume": False, "stop": False}


def test_initial_source_failure_disables_controls_and_recovers(qapp, make_window):
    class FlakySource:
        def __init__(self, snapshot: DashboardSnapshot) -> None:
            self._snapshot = snapshot
            self.fail = True

        def snapshot(self) -> DashboardSnapshot:
            if self.fail:
                raise RuntimeError("initial dashboard load failed")
            return self._snapshot

    source = FlakySource(build_fake_snapshot())
    window = make_window(source)
    dashboard = window.dashboard

    assert isinstance(window.last_refresh_error, RuntimeError)
    assert "Dashboard refresh failed: initial dashboard load failed" in window.statusBar().currentMessage()
    assert {
        "start": dashboard.action_start.isEnabled(),
        "pause": dashboard.action_pause.isEnabled(),
        "resume": dashboard.action_resume.isEnabled(),
        "stop": dashboard.action_stop.isEnabled(),
    } == {"start": False, "pause": False, "resume": False, "stop": False}
    assert "No experiment loaded" in "\n".join(visible_label_texts(dashboard))
    assert dashboard.error_banner.isVisible()
    assert "stale" in dashboard.error_banner.text()
    assert "initial dashboard load failed" in dashboard.error_banner.text()

    source.fail = False
    dashboard.refresh_button.click()
    qapp.processEvents()

    assert window.last_refresh_error is None
    assert window.statusBar().currentMessage() == "Dashboard updated · demo data (fake values)"
    assert not dashboard.error_banner.isVisible()
    assert "baseline-demo" in "\n".join(visible_label_texts(dashboard))
    assert {
        "start": dashboard.action_start.isEnabled(),
        "pause": dashboard.action_pause.isEnabled(),
        "resume": dashboard.action_resume.isEnabled(),
        "stop": dashboard.action_stop.isEnabled(),
    } == {"start": False, "pause": True, "resume": False, "stop": True}


def test_reward_share_handles_mixed_zero_and_penalty_only_components(qapp, make_window):
    base = build_fake_snapshot()
    mixed = replace(
        base,
        average_training_reward=0.5,
        rewards=(
            RewardComponent("Goal Reward", "Offensive", 10.0, True, 0.8, "Goal"),
            RewardComponent("Own Goal Penalty", "Defensive", 1.0, True, -0.3, "Penalty"),
            RewardComponent("Idle Penalty", "Movement", 0.5, True, 0.0, "Zero"),
            RewardComponent("Disabled Reward", "Offensive", 5.0, False, -2.0, "Disabled"),
        ),
    )
    window = make_window(FakeDashboardSource(mixed))
    dashboard = window.dashboard

    assert table_cells(dashboard.reward_table) == [
        ["Goal Reward", "Offensive", "10", "Yes", "+0.800", "160.0%"],
        ["Own Goal Penalty", "Defensive", "1", "Yes", "-0.300", "-60.0%"],
        ["Idle Penalty", "Movement", "0.5", "Yes", "+0.000", "0.0%"],
        ["Disabled Reward", "Offensive", "5", "No", "—", "—"],
    ]
    assert dashboard.dominant_reward_warning.isVisible()
    assert "Goal Reward accounts for 160.0% of the signed total reward" in (
        dashboard.dominant_reward_warning.text()
    )
    assert "across enabled components" in dashboard.dominant_reward_warning.text()

    penalty_only = replace(
        base,
        average_training_reward=-1.0,
        rewards=(
            RewardComponent("Own Goal Penalty", "Defensive", 1.0, True, -0.9, "Penalty"),
            RewardComponent("Boost Waste Penalty", "Movement", 0.5, True, -0.1, "Penalty"),
            RewardComponent("Zero Penalty", "Team play", 0.2, True, 0.0, "Zero"),
        ),
    )
    dashboard.update_snapshot(penalty_only)
    qapp.processEvents()

    assert table_cells(dashboard.reward_table) == [
        ["Own Goal Penalty", "Defensive", "1", "Yes", "-0.900", "90.0%"],
        ["Boost Waste Penalty", "Movement", "0.5", "Yes", "-0.100", "10.0%"],
        ["Zero Penalty", "Team play", "0.2", "Yes", "+0.000", "0.0%"],
    ]
    assert dashboard.dominant_reward_warning.isVisible()
    assert "Own Goal Penalty accounts for 90.0% of the signed total reward" in (
        dashboard.dominant_reward_warning.text()
    )

    zero_total = replace(
        base,
        average_training_reward=0.0,
        rewards=(
            RewardComponent("Goal Reward", "Offensive", 10.0, True, 1.0, "Goal"),
            RewardComponent("Own Goal Penalty", "Defensive", 1.0, True, -1.0, "Penalty"),
        ),
    )
    dashboard.update_snapshot(zero_total)
    qapp.processEvents()

    assert table_cells(dashboard.reward_table) == [
        ["Goal Reward", "Offensive", "10", "Yes", "+1.000", "n/a"],
        ["Own Goal Penalty", "Defensive", "1", "Yes", "-1.000", "n/a"],
    ]
    assert not dashboard.dominant_reward_warning.isVisible()


def test_controls_only_offer_commands_the_source_supports(qapp, make_window):
    class WorkerLikeSource:
        live_updates = True
        supported_commands = frozenset({"start", "stop"})

        def __init__(self, snapshot: DashboardSnapshot) -> None:
            self._snapshot = snapshot

        def snapshot(self) -> DashboardSnapshot:
            return self._snapshot

    window = make_window(WorkerLikeSource(build_fake_snapshot()))
    dashboard = window.dashboard

    # The snapshot says RUNNING, so pause/stop would normally be offered.
    assert not dashboard.action_start.isEnabled()
    assert not dashboard.action_pause.isEnabled()
    assert not dashboard.action_resume.isEnabled()
    assert dashboard.action_stop.isEnabled()
    assert "not supported" in dashboard.action_pause.toolTip()

    # A disabled button cannot be clicked, so the guard is exercised through the signal.
    dashboard.command_requested.emit("pause")
    assert "only supports Start and Stop" in window.statusBar().currentMessage()
    dashboard.command_requested.emit("stop")
    assert "not connected to a training process" in window.statusBar().currentMessage()


def test_unimplemented_chips_mark_only_the_panels_the_source_declares(qapp, make_window):
    snapshot = replace(build_fake_snapshot(), unimplemented_sections=("checkpoints", "events"))
    window = make_window(FakeDashboardSource(snapshot))
    chips = window.dashboard.unimplemented_chips

    assert chips["checkpoints"].isVisible()
    assert chips["events"].isVisible()
    assert not chips["networks"].isVisible()
    assert not chips["rewards"].isVisible()
    assert not chips["evaluations"].isVisible()
    assert not chips["resources"].isVisible()


def test_demo_events_are_marked_and_rendered_as_plain_text(qapp, make_window):
    snapshot = replace(
        build_fake_snapshot(),
        recent_events=(
            DashboardEvent(
                datetime(2026, 12, 27, 12, 0, 0), Severity.INFO, "Worker", "live worker event"
            ),
            DashboardEvent(
                datetime(2026, 12, 27, 11, 0, 0),
                Severity.WARNING,
                "Rewards",
                "<b>template</b> event",
                is_demo=True,
            ),
        ),
    )
    window = make_window(FakeDashboardSource(snapshot))
    dashboard = window.dashboard

    rows = dashboard.findChildren(QFrame, "eventRow")
    assert len(rows) == 2
    chips = [chip for row in rows for chip in row.findChildren(QLabel, "demoChip")]
    assert len(chips) == 1
    messages = dashboard.findChildren(QLabel, "eventMessage")
    assert all(message.textFormat() == Qt.TextFormat.PlainText for message in messages)
    assert {message.text() for message in messages} == {"live worker event", "<b>template</b> event"}


def test_the_window_builds_every_page_in_nav_order(qapp, make_window):
    """Every sidebar entry owns a real page in the stack, the viewer included.

    The sidebar and the stack are built from the same tuple, so a page that is
    registered in one and not the other would put every later page at the wrong
    index. This pins the whole list rather than one page.
    """
    window = make_window(FakeDashboardSource())

    assert tuple(window.nav_buttons) == PAGE_NAMES
    assert window.pages_stack.count() == len(PAGE_NAMES)
    for index, name in enumerate(PAGE_NAMES):
        assert window.pages_stack.widget(index) is not None, name

    # Only the lane that has not landed yet is still a placeholder; the viewer is
    # a real page and sits at its own slot.
    # Every page in the sidebar is a real page now, so none is a placeholder.
    assert set(window.placeholder_pages) == set()
    assert isinstance(window.rlbot_page, RLBotPage)
    viewer_index = PAGE_NAMES.index("Simulation Viewer / RLViser")
    assert window.pages_stack.widget(viewer_index) is window.viewer
    assert "Simulation Viewer / RLViser" not in window.placeholder_pages


def test_a_real_run_source_is_built_from_an_experiment(tmp_path, monkeypatch) -> None:
    from rocket_league_ai.config.io import save_config
    from rocket_league_ai.config.models import ExperimentConfig
    from rocket_league_ai.gui.services import ExperimentRepository, ServiceError, training_source

    started: dict[str, object] = {}

    def fake_for_real_run(config_path, **kwargs):
        started["config"] = config_path
        started["kwargs"] = kwargs
        raise ServiceError("the test does not start a real worker")

    monkeypatch.setattr(
        "rocket_league_ai.training.process_source.WorkerProcessSource.for_real_run",
        staticmethod(fake_for_real_run),
    )
    experiments = tmp_path / "experiments"
    (experiments / "demo").mkdir(parents=True)
    save_config(ExperimentConfig(name="demo"), experiments / "demo" / "config.json")
    entry = ExperimentRepository(experiments).entry("demo")

    with pytest.raises(ServiceError):
        training_source(entry, processes=2, iterations=10)

    assert str(started["config"]).endswith("demo/config.json")
    assert started["kwargs"]["processes"] == 2
    assert started["kwargs"]["iterations"] == 10
    assert started["kwargs"]["experiment_name"] == "demo"


def test_launching_the_app_starts_no_training_run(qapp, tmp_path, monkeypatch) -> None:
    """A window is built, nothing is spawned, and the pages say so."""
    from rocket_league_ai.config.io import save_config
    from rocket_league_ai.config.models import ExperimentConfig
    from rocket_league_ai.gui.main import MainWindow

    def forbidden(*args, **kwargs):
        raise AssertionError("the app must not start a training run by itself")

    monkeypatch.setattr(
        "rocket_league_ai.training.process_source.WorkerProcessSource.for_real_run", forbidden
    )
    experiments = tmp_path / "experiments"
    (experiments / "demo").mkdir(parents=True)
    save_config(ExperimentConfig(name="demo"), experiments / "demo" / "config.json")

    window = MainWindow(experiments_root=experiments)
    window.show()
    qapp.processEvents()
    window.refresh_dashboard()
    qapp.processEvents()

    snapshot = window.data_source.snapshot()
    assert snapshot.training_status.value == "idle"
    assert snapshot.average_training_reward is None
    assert any("No run has been started" in event.message for event in snapshot.recent_events)
    assert window.data_source.running is False
    window.close()


def test_the_start_control_starts_the_selected_experiment(qapp, tmp_path, monkeypatch) -> None:
    from rocket_league_ai.config.io import save_config
    from rocket_league_ai.config.models import ExperimentConfig
    from rocket_league_ai.gui.main import MainWindow
    from rocket_league_ai.gui.services import ServiceError

    started: dict[str, object] = {}

    def fake_for_real_run(config_path, **kwargs):
        started["config"] = config_path
        started["kwargs"] = kwargs
        raise ServiceError("the test does not start a real worker")

    monkeypatch.setattr(
        "rocket_league_ai.training.process_source.WorkerProcessSource.for_real_run",
        staticmethod(fake_for_real_run),
    )
    experiments = tmp_path / "experiments"
    (experiments / "demo").mkdir(parents=True)
    save_config(ExperimentConfig(name="demo"), experiments / "demo" / "config.json")

    window = MainWindow(experiments_root=experiments)
    window.show()
    qapp.processEvents()
    window.training_page.selector.combo.setCurrentText("demo")
    qapp.processEvents()

    with pytest.raises(ServiceError):
        window.data_source.send_command("start")

    assert str(started["config"]).endswith("demo/config.json")
    assert started["kwargs"]["experiment_name"] == "demo"
    window.close()


def test_a_failed_start_leaves_no_half_built_run_behind(qapp, tmp_path, monkeypatch) -> None:
    """After a Start that failed, the next refresh re-enables the control and clears the banner."""
    from rocket_league_ai.config.io import save_config
    from rocket_league_ai.config.models import ExperimentConfig
    from rocket_league_ai.gui.main import MainWindow
    from rocket_league_ai.gui.services import ServiceError

    attempts: list[str] = []

    def failing_for_real_run(config_path, **kwargs):
        attempts.append(str(config_path))
        raise ServiceError("the machine has no CUDA driver")

    monkeypatch.setattr(
        "rocket_league_ai.training.process_source.WorkerProcessSource.for_real_run",
        staticmethod(failing_for_real_run),
    )
    experiments = tmp_path / "experiments"
    (experiments / "demo").mkdir(parents=True)
    save_config(ExperimentConfig(name="demo"), experiments / "demo" / "config.json")

    window = MainWindow(experiments_root=experiments)
    window.show()
    qapp.processEvents()
    window.training_page.selector.combo.setCurrentText("demo")
    qapp.processEvents()

    window._on_command_requested("start")
    qapp.processEvents()
    assert len(attempts) == 1
    assert window.data_source.running is False
    assert window.dashboard.error_banner.isVisible()

    window.refresh_dashboard()
    qapp.processEvents()
    assert window.dashboard.action_start.isEnabled()
    assert not window.dashboard.error_banner.isVisible()

    window._on_command_requested("start")
    qapp.processEvents()
    assert len(attempts) == 2
    window.close()


def test_a_run_that_fails_while_starting_is_dropped(qapp) -> None:
    from rocket_league_ai.gui.on_demand import OnDemandTrainingSource

    class BrokenRun:
        def __init__(self) -> None:
            self.closed = False

        def send_command(self, command) -> None:
            raise RuntimeError("the worker exited before it said hello")

        def snapshot(self):
            raise AssertionError("a dropped run is never asked for a snapshot")

        def close(self) -> None:
            self.closed = True

    built: list[BrokenRun] = []

    def factory() -> BrokenRun:
        run = BrokenRun()
        built.append(run)
        return run

    source = OnDemandTrainingSource(factory, experiment_name="demo")
    with pytest.raises(RuntimeError, match="exited before it said hello"):
        source.send_command("start")

    assert built[0].closed is True
    assert source.running is False
    with pytest.raises(RuntimeError, match="exited before it said hello"):
        source.send_command("start")
    assert len(built) == 2
