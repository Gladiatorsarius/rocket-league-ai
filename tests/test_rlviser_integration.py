"""The RLViser integration, without a real RLViser.

No test here starts a viewer, imports the compiled ``rlviser_py`` module or needs
a display: the module is replaced by a fake that records calls, the renderer
factory is a stand-in, and the process check is a lambda. What is under test is
the part the project owns - finding the binary, noticing a launch that did not
happen, translating failures into messages a user can act on, and keeping the
viewer's speed and the observer's speed in step.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rocket_league_ai.integrations.rlviser import (
    DOWNLOAD_COMMAND,
    RLViserError,
    RLViserState,
    RLViserUnavailable,
    RLViserViewer,
    find_binary,
    missing_binary_message,
    process_running,
)


@pytest.fixture(autouse=True)
def a_working_directory_without_a_binary(tmp_path, monkeypatch):
    """Keep these tests off the project root.

    The README tells a person to put the RLViser binary in the project root, and
    ``find_binary`` looks in the working directory, so a developer who followed the
    README would otherwise fail the tests that prove a missing binary is reported.
    Each test runs in its own empty directory instead.
    """
    empty = tmp_path / "working-directory"
    empty.mkdir()
    monkeypatch.chdir(empty)


class FakeRLViserPy:
    """Stands in for the compiled rlviser_py module."""

    def __init__(self) -> None:
        self.calls: list = []
        self.speed = 1.0
        self.launch_directory: Path | None = None
        self.fail_launch = False
        self.fail_speed = False

    def launch(self) -> None:
        self.calls.append("launch")
        self.launch_directory = Path.cwd()
        if self.fail_launch:
            raise OSError("cannot execute ./rlviser")

    def report_game_speed(self, speed: float) -> None:
        if self.fail_speed:
            raise RuntimeError("the viewer is gone")
        self.calls.append(("report_speed", speed))
        self.speed = speed

    def get_game_speed(self) -> float:
        self.calls.append("get_speed")
        return self.speed

    def quit(self) -> None:
        self.calls.append("quit")


@pytest.fixture
def fake_module(monkeypatch):
    fake = FakeRLViserPy()
    monkeypatch.setattr("rocket_league_ai.integrations.rlviser._rlviser_py", lambda: fake)
    return fake


@pytest.fixture
def binary(tmp_path):
    path = tmp_path / "rlviser"
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def make_viewer(binary_path, *, processes=(False, True), renderer=None, **kwargs):
    """A viewer whose process check answers with the given sequence.

    The default ``(False, True)`` is the normal case: nothing is running before the
    launch, and the spawned process is there afterwards.
    """
    answers = list(processes)
    created: list = []

    def factory():
        created.append(True)
        if isinstance(renderer, Exception):
            raise renderer
        return renderer if renderer is not None else object()

    def check() -> bool:
        return answers.pop(0) if len(answers) > 1 else answers[0]

    viewer = RLViserViewer(
        binary=binary_path,
        renderer_factory=factory,
        process_check=check,
        start_timeout=kwargs.pop("start_timeout", 0.0),
        poll_interval=0.01,
        **kwargs,
    )
    viewer.created = created
    return viewer


def test_a_binary_in_the_search_path_is_found(tmp_path, binary):
    assert find_binary(search_paths=(tmp_path,)) == binary.resolve()


def test_a_configured_binary_that_does_not_exist_is_an_error_with_the_download_command(tmp_path):
    with pytest.raises(RLViserUnavailable) as error:
        find_binary(tmp_path / "nope")
    assert DOWNLOAD_COMMAND in str(error.value)


def test_a_configured_binary_that_is_not_executable_says_how_to_fix_it(tmp_path):
    path = tmp_path / "rlviser"
    path.write_text("", encoding="utf-8")
    path.chmod(0o644)

    with pytest.raises(RLViserUnavailable, match="chmod"):
        find_binary(path)


def test_the_path_is_used_when_the_binary_is_not_in_the_project(tmp_path, binary, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: str(binary))

    assert find_binary(search_paths=(tmp_path / "empty",)) == binary.resolve()


def test_a_missing_binary_is_reported_rather_than_guessed(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)

    assert find_binary(search_paths=(tmp_path,)) is None
    message = missing_binary_message((tmp_path,))
    assert "rlviser" in message
    assert DOWNLOAD_COMMAND in message


def test_attaching_without_a_binary_is_a_clear_error(fake_module, tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    viewer = RLViserViewer(search_paths=(tmp_path,), renderer_factory=object, process_check=lambda: True)

    with pytest.raises(RLViserUnavailable) as error:
        viewer.attach()

    status = viewer.status()
    assert status.state is RLViserState.MISSING_BINARY
    assert DOWNLOAD_COMMAND in str(error.value)
    assert DOWNLOAD_COMMAND in status.detail
    assert fake_module.calls == []


def test_attaching_starts_the_viewer_from_its_own_directory(fake_module, binary):
    viewer = make_viewer(binary)

    viewer.attach()

    assert fake_module.calls == ["launch"]
    # rlviser_py spawns ./rlviser, so the launch happens where the binary is.
    assert fake_module.launch_directory == binary.parent
    assert Path.cwd() != binary.parent
    assert viewer.status().state is RLViserState.RUNNING
    assert viewer.status().binary == str(binary.resolve())


def test_a_viewer_that_is_already_running_is_reused_instead_of_spawned_twice(fake_module, binary):
    viewer = make_viewer(binary, processes=(True,))

    viewer.attach()

    assert fake_module.calls == []
    assert viewer.status().state is RLViserState.RUNNING


def test_a_launch_that_starts_nothing_is_not_reported_as_success(fake_module, binary):
    viewer = make_viewer(binary, processes=(False, False))

    with pytest.raises(RLViserError, match="no rlviser process appeared"):
        viewer.attach()
    assert viewer.status().state is RLViserState.FAILED


def test_a_launch_that_raises_becomes_an_actionable_error(fake_module, binary):
    fake_module.fail_launch = True
    viewer = make_viewer(binary)

    with pytest.raises(RLViserError, match="could not be started"):
        viewer.attach()
    assert viewer.status().state is RLViserState.FAILED


def test_a_renderer_that_cannot_connect_is_reported(fake_module, binary):
    viewer = make_viewer(binary, renderer=RuntimeError("no display"))

    with pytest.raises(RLViserError, match="did not accept the connection"):
        viewer.attach()
    assert viewer.status().state is RLViserState.FAILED


def test_the_speed_is_pushed_to_the_viewer(fake_module, binary):
    viewer = make_viewer(binary)
    viewer.attach()

    viewer.set_speed(2.5)

    assert ("report_speed", 2.5) in fake_module.calls
    assert fake_module.speed == 2.5


def test_a_speed_the_viewer_refuses_is_an_error_not_a_silent_no_op(fake_module, binary):
    viewer = make_viewer(binary)
    viewer.attach()
    fake_module.fail_speed = True

    with pytest.raises(RLViserError, match="did not accept playback speed"):
        viewer.set_speed(3.0)


def test_the_viewers_own_speed_is_read_back(fake_module, binary):
    viewer = make_viewer(binary)
    viewer.attach()
    fake_module.speed = 4.0

    assert viewer.viewer_speed() == 4.0


def test_a_broken_speed_read_is_not_a_crash(fake_module, binary):
    viewer = make_viewer(binary)
    viewer.attach()

    def broken() -> float:
        raise RuntimeError("socket closed")

    fake_module.get_game_speed = broken  # type: ignore[method-assign]
    assert viewer.viewer_speed() is None


def test_the_renderer_is_only_available_once_attached(binary):
    viewer = RLViserViewer(binary=binary, process_check=lambda: True)

    with pytest.raises(RLViserError, match="not been attached"):
        viewer.renderer()


def test_closing_quits_the_viewer(fake_module, binary):
    viewer = make_viewer(binary)
    viewer.attach()

    viewer.close()

    assert fake_module.calls[-1] == "quit"
    assert viewer.status().state is RLViserState.NOT_LAUNCHED


def test_process_running_reports_a_name_that_cannot_be_running():
    assert process_running("rlviser-does-not-exist-anywhere") in (False, None)


def test_the_install_hint_matches_the_readme_command():
    assert DOWNLOAD_COMMAND.startswith("curl -fL -o rlviser https://github.com/VirxEC/rlviser/releases/")
