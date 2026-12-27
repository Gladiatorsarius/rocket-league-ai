"""The viewer page and its wiring, headless.

No RLViser, no RocketSim and no observer process: the page is given statuses and
its signals are recorded. The tests assert the states the page has to be honest
about - no experiment, no checkpoint, viewer missing, running, failed - and that a
speed change is a request about the observer, never a training setting.
"""

from __future__ import annotations

from datetime import datetime

import pytest
from PyQt6.QtWidgets import QLabel
from rocket_league_ai.dashboard.fake_data import FakeDashboardSource
from rocket_league_ai.gui.main import VIEWER_PAGE, MainWindow
from rocket_league_ai.gui.pages.viewer import ViewerPage
from rocket_league_ai.integrations.rlviser import DOWNLOAD_COMMAND
from rocket_league_ai.observer.models import (
    ObserverState,
    ObserverStatus,
    ViewerAvailability,
    ViewerStatus,
)


def running_status(**changes) -> ObserverStatus:
    values = {
        "state": ObserverState.RUNNING,
        "checkpoint_id": "ckpt-0007",
        "checkpoint_iteration": 1280,
        "environment_steps": 4096,
        "episodes": 12,
        "playback_speed": 2.0,
        "steps_per_second": 29.4,
        "target_steps_per_second": 30.0,
        "viewer_state": "running",
        "viewer_detail": "RLViser is running from /opt/rlviser.",
        "message": "Observing checkpoint ckpt-0007 · iteration 1,280",
        "updated_at": datetime(2026, 12, 27, 12, 0, 0),
    }
    values.update(changes)
    return ObserverStatus(**values)


@pytest.fixture
def page(qapp):
    widget = ViewerPage()
    widget.resize(1000, 640)
    widget.show()
    qapp.processEvents()
    yield widget
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


def visible_texts(widget) -> str:
    return "\n".join(label.text() for label in widget.findChildren(QLabel) if label.isVisible())


def test_no_experiment_disables_start_and_says_why(page):
    page.update_status(
        ViewerStatus(
            availability=ViewerAvailability.NO_EXPERIMENT,
            message="No experiment is open. Start the app with --experiment <path>.",
        )
    )

    assert page.start_button.isEnabled() is False
    assert page.stop_button.isEnabled() is False
    assert "No experiment" in visible_texts(page)
    assert "--experiment" in visible_texts(page)


def test_an_open_experiment_with_a_checkpoint_can_be_started(page):
    page.update_status(
        ViewerStatus(
            availability=ViewerAvailability.IDLE,
            message="The observer is not running.",
            experiment="/experiments/baseline",
            latest_checkpoint="ckpt-0007",
            rlviser_binary="/opt/rlviser",
        )
    )

    assert page.start_button.isEnabled() is True
    assert page.stop_button.isEnabled() is False
    assert "Checkpoint watched yet" not in visible_texts(page)


def test_an_idle_page_shows_no_invented_numbers(page):
    page.update_status(
        ViewerStatus(
            availability=ViewerAvailability.IDLE,
            message="The observer is not running.",
            latest_checkpoint="ckpt-0007",
        )
    )

    texts = visible_texts(page)
    assert "No checkpoint watched yet" in texts
    assert page.speed_card.value_label.text() == "—"
    assert page.rate_card.value_label.text() == "—"
    assert page.steps_card.value_label.text() == "—"


def test_a_running_observer_shows_its_real_numbers(page):
    page.update_status(
        ViewerStatus(
            availability=ViewerAvailability.RUNNING,
            message="Observing checkpoint ckpt-0007.",
            experiment="/experiments/baseline",
            observer=running_status(),
            latest_checkpoint="ckpt-0007",
            rlviser_binary="/opt/rlviser",
        )
    )

    assert page.availability_badge.text() == "Running"
    assert page.details.values["checkpoint"].text() == "ckpt-0007"
    assert page.details.values["steps"].text() == "4,096"
    assert page.details.values["rate"].text() == "29.4"
    assert page.speed_card.value_label.text() == "2x"
    assert page.speed_input.value() == pytest.approx(2.0)
    assert page.start_button.isEnabled() is False
    assert page.stop_button.isEnabled() is True
    assert page.viewer_badge.text() == "Running"


def test_a_missing_viewer_binary_shows_the_download_command(page):
    page.update_status(
        ViewerStatus(
            availability=ViewerAvailability.FAILED,
            message="No executable named 'rlviser' was found.",
            experiment="/experiments/baseline",
            observer=running_status(
                state=ObserverState.FAILED,
                viewer_state="missing_binary",
                viewer_detail="No executable named 'rlviser' was found in /work or on PATH.",
                message="No executable named 'rlviser' was found.",
            ),
            rlviser_hint="Download it into the project root.",
        )
    )

    texts = visible_texts(page)
    assert page.viewer_badge.text() == "Binary missing"
    assert "no executable named" in texts.lower()
    assert page.install_hint_label.isVisible() is True
    assert "project root" in page.install_hint_label.text()


def test_the_download_command_is_offered_when_rlviser_is_unavailable(page):
    page.update_status(
        ViewerStatus(
            availability=ViewerAvailability.IDLE,
            message="The observer is not running.",
            observer=running_status(state=ObserverState.IDLE, viewer_state="unavailable"),
        )
    )

    assert page.install_hint_label.isVisible() is True
    assert DOWNLOAD_COMMAND in page.install_hint_label.text()


def test_a_failed_observer_shows_its_message_and_can_be_restarted(page):
    page.update_status(
        ViewerStatus(
            availability=ViewerAvailability.FAILED,
            message="no checkpoint has been published in this experiment yet",
            experiment="/experiments/baseline",
            observer=running_status(state=ObserverState.FAILED, checkpoint_id=None, message="no checkpoint"),
        )
    )

    assert page.availability_badge.text() == "Failed"
    assert "no checkpoint has been published" in visible_texts(page)
    # A failed observer has to be restartable from the page, or the only way back
    # is restarting the whole app.
    assert page.start_button.isEnabled() is True
    assert page.stop_button.isEnabled() is False


def test_changing_the_speed_is_a_request_about_the_observer(page):
    received: list[float] = []
    page.speed_changed.connect(received.append)

    page.speed_input.setValue(2.5)

    assert received == [pytest.approx(2.5)]


def test_a_speed_typed_while_idle_is_not_overwritten_by_the_next_poll(page):
    page.update_status(
        ViewerStatus(
            availability=ViewerAvailability.IDLE,
            message="The observer is not running.",
            latest_checkpoint="ckpt-0007",
            observer=running_status(state=ObserverState.STOPPED, playback_speed=1.0),
        )
    )

    page.speed_input.setValue(3.5)
    page.update_status(
        ViewerStatus(
            availability=ViewerAvailability.IDLE,
            message="The observer is not running.",
            latest_checkpoint="ckpt-0007",
            observer=running_status(state=ObserverState.STOPPED, playback_speed=1.0),
        )
    )

    assert page.speed_input.value() == pytest.approx(3.5)


def test_showing_a_speed_does_not_emit_a_request(page):
    received: list[float] = []
    page.speed_changed.connect(received.append)

    page.set_speed(3.0)

    assert received == []
    assert page.speed_input.value() == pytest.approx(3.0)


def test_start_and_stop_are_requests_not_actions(page):
    started: list[int] = []
    stopped: list[int] = []
    page.start_requested.connect(lambda: started.append(1))
    page.stop_requested.connect(lambda: stopped.append(1))
    page.update_status(
        ViewerStatus(
            availability=ViewerAvailability.IDLE,
            message="The observer is not running.",
            latest_checkpoint="ckpt-0007",
        )
    )

    page.start_button.click()
    assert started == [1]
    assert stopped == []

    page.update_status(
        ViewerStatus(
            availability=ViewerAvailability.RUNNING,
            message="Observing.",
            observer=running_status(),
        )
    )
    page.stop_button.click()
    assert stopped == [1]


def test_an_error_is_shown_and_can_be_cleared(page):
    page.show_error("the observer service is closed")
    assert page.error_banner.isVisible() is True
    assert "observer service is closed" in page.error_banner.text()

    page.clear_error()
    assert page.error_banner.isVisible() is False


def test_the_page_fits_the_minimum_window_size(page, qapp):
    page.resize(1024, 700)
    qapp.processEvents()

    assert page.minimumSizeHint().width() <= page.width()
    assert page.scroll_area.widget().minimumSizeHint().width() <= page.scroll_area.viewport().width()


class FakeObserverService:
    """A stand-in for the GUI's handle on the observer process."""

    live_updates = True

    def __init__(self) -> None:
        self.started = 0
        self.stopped = 0
        self.speeds: list[float] = []
        self.closed = 0
        self.status_value = ViewerStatus(
            availability=ViewerAvailability.IDLE,
            message="The observer is not running.",
            latest_checkpoint="ckpt-0007",
        )
        self.error: Exception | None = None

    def status(self) -> ViewerStatus:
        if self.error is not None:
            raise self.error
        return self.status_value

    def start(self) -> None:
        self.started += 1

    def stop(self) -> None:
        self.stopped += 1

    def set_speed(self, speed: float) -> None:
        self.speeds.append(speed)

    def close(self) -> None:
        self.closed += 1


@pytest.fixture
def window(qapp):
    service = FakeObserverService()
    widget = MainWindow(data_source=FakeDashboardSource(), observer_service=service)
    widget.resize(1400, 950)
    widget.show()
    qapp.processEvents()
    widget.service = service
    yield widget
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


def test_the_viewer_page_is_reachable_and_is_not_a_placeholder(window):
    assert VIEWER_PAGE in window.nav_buttons
    assert VIEWER_PAGE not in window.placeholder_pages

    window.show_page(VIEWER_PAGE)
    assert window.current_page_name == VIEWER_PAGE
    assert isinstance(window.viewer, ViewerPage)


def test_the_window_routes_viewer_requests_to_the_service(window, qapp):
    window.viewer.start_button.click()
    assert window.service.started == 1

    window.service.status_value = ViewerStatus(
        availability=ViewerAvailability.RUNNING,
        message="Observing.",
        observer=running_status(),
    )
    window.refresh_viewer()
    window.viewer.stop_button.click()
    window.viewer.speed_input.setValue(4.0)
    qapp.processEvents()

    assert window.service.stopped == 1
    assert window.service.speeds == [pytest.approx(4.0)]


def test_a_broken_service_keeps_the_window_alive(window, qapp):
    window.service.error = RuntimeError("the observer service is closed")

    window.refresh_viewer()
    qapp.processEvents()

    # The page is not the current page here, so ask whether it was hidden by the
    # page itself rather than by its ancestor.
    assert window.viewer.error_banner.isHidden() is False
    assert "observer service is closed" in window.viewer.error_banner.text()


def test_closing_the_window_closes_the_observer_service(window, qapp):
    window.close()
    qapp.processEvents()

    assert window.service.closed == 1
