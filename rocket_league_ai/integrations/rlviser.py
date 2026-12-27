"""Finding, starting and driving RLViser.

``rlviser_py`` owns the UDP protocol itself. This module owns everything around
it that the project has to be honest about:

* where the binary is, because ``rlviser_py`` spawns ``./rlviser`` relative to the
  working directory and only prints a line when that fails;
* whether it actually started, because a failed spawn leaves the library running
  silently;
* how the viewer's own speed keys relate to the observer's cadence;
* what to do when it is missing, in words the user can act on.

Nothing here imports ``rlviser_py`` at module import time, so the GUI and the
tests work on machines without it.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

RLVISER_BINARY_NAME = "rlviser"
RLVISER_DOWNLOAD_URL = (
    "https://github.com/VirxEC/rlviser/releases/latest/download/rlviser-x86_64-unknown-linux-gnu"
)
DOWNLOAD_COMMAND = f"curl -fL -o {RLVISER_BINARY_NAME} {RLVISER_DOWNLOAD_URL} && chmod +x {RLVISER_BINARY_NAME}"
INSTALL_HINT = (
    "RLViser is the window that draws the observer's simulation. Download it into the project root:\n"
    f"  {DOWNLOAD_COMMAND}\n"
    "It needs a graphical desktop session."
)


class RLViserError(RuntimeError):
    """RLViser could not be found, started or driven."""


class RLViserUnavailable(RLViserError):
    """The RLViser binary or the ``rlviser_py`` module is not installed."""


class RLViserState(StrEnum):
    NOT_LAUNCHED = "not_launched"
    RUNNING = "running"
    MISSING_BINARY = "missing_binary"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


@dataclass(frozen=True)
class RLViserStatus:
    state: RLViserState
    binary: str | None = None
    detail: str = ""


def _rlviser_py() -> Any:
    """The ``rlviser_py`` module, or an error that says how to get it."""
    try:
        import rlviser_py
    except Exception as exc:  # pragma: no cover - depends on the install
        raise RLViserUnavailable(
            f"the rlviser_py module is not installed ({exc}); install the project dependencies again "
            "(uv sync) so the viewer can be driven"
        ) from exc
    return rlviser_py


def _binary_names() -> tuple[str, ...]:
    return (RLVISER_BINARY_NAME, f"{RLVISER_BINARY_NAME}.exe")


def find_binary(
    binary: str | Path | None = None,
    search_paths: Sequence[str | Path] = (),
) -> Path | None:
    """The RLViser executable, or ``None`` when it is not installed.

    An explicitly configured binary that is missing or not executable is an error
    rather than a fallback, so a wrong setting is reported instead of silently
    starting a different copy.
    """
    if binary is not None:
        path = Path(binary).expanduser()
        if not path.is_file():
            raise RLViserUnavailable(f"the configured RLViser binary {path} does not exist.\n{INSTALL_HINT}")
        if not os.access(path, os.X_OK):
            raise RLViserUnavailable(f"the RLViser binary {path} is not executable; run: chmod +x {path}")
        return path.resolve()

    directories = [Path(candidate).expanduser() for candidate in search_paths]
    directories.append(Path.cwd())
    for directory in directories:
        for name in _binary_names():
            candidate = directory / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate.resolve()
    found = shutil.which(RLVISER_BINARY_NAME)
    return Path(found).resolve() if found else None


def missing_binary_message(search_paths: Sequence[str | Path] = ()) -> str:
    """What to show when no RLViser binary could be found."""
    searched = ", ".join(str(Path(candidate)) for candidate in search_paths) or str(Path.cwd())
    return f"No executable named {RLVISER_BINARY_NAME!r} was found in {searched} or on PATH.\n{INSTALL_HINT}"


def process_running(name: str = RLVISER_BINARY_NAME) -> bool | None:
    """Whether a process with this name is running, or ``None`` when unknowable.

    ``rlviser_py`` decides whether to spawn the binary by looking for a process of
    the same name, so the same check tells us whether a launch worked.
    """
    proc = Path("/proc")
    if not proc.is_dir():
        return None
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "comm").read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if command in (name, f"{name}.exe"):
            return True
    return False


@contextlib.contextmanager
def _working_directory(path: Path) -> Iterator[None]:
    """Run inside ``path``, because ``rlviser_py`` spawns ``./rlviser``.

    Only the observer process uses this, and it resolves its own paths before
    launching, so the working directory cannot leak into anything else.
    """
    previous = Path.cwd()
    if previous == path:
        yield
        return
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class RLViserViewer:
    """One RLViser window, and the honest status of it."""

    def __init__(
        self,
        *,
        binary: str | Path | None = None,
        search_paths: Sequence[str | Path] = (),
        renderer_factory: Callable[[], Any] | None = None,
        process_check: Callable[[], bool | None] = process_running,
        start_timeout: float = 5.0,
        poll_interval: float = 0.1,
        tick_rate: float = 120.0,
    ) -> None:
        self._configured_binary = binary
        self._search_paths = tuple(search_paths)
        self._tick_rate = tick_rate
        self._renderer_factory = renderer_factory or self._default_renderer
        self._process_check = process_check
        self._start_timeout = max(0.0, start_timeout)
        self._poll_interval = max(0.01, poll_interval)
        self._state = RLViserState.NOT_LAUNCHED
        self._binary: Path | None = None
        self._detail = ""
        self._renderer: Any = None
        self._last_reported_speed: float | None = None

    def _default_renderer(self) -> Any:
        """RLGym's RLViser renderer, told how many ticks one packet covers."""
        return _rlgym_renderer(self._tick_rate)

    # -- status -----------------------------------------------------------------
    def status(self) -> RLViserStatus:
        return RLViserStatus(
            state=self._state,
            binary=str(self._binary) if self._binary is not None else None,
            detail=self._detail,
        )

    def state(self) -> str:
        return self._state.value

    def detail(self) -> str:
        return self._detail

    # -- lifecycle --------------------------------------------------------------
    def attach(self) -> None:
        """Find the binary, start it, and connect the renderer."""
        try:
            module = _rlviser_py()
        except RLViserUnavailable as exc:
            self._fail(RLViserState.UNAVAILABLE, str(exc))
            raise
        try:
            self._binary = find_binary(self._configured_binary, self._search_paths)
        except RLViserUnavailable as exc:
            self._fail(RLViserState.MISSING_BINARY, str(exc))
            raise
        if self._binary is None:
            self._fail(RLViserState.MISSING_BINARY, missing_binary_message(self._search_paths))
            raise RLViserUnavailable(self._detail)

        if self._process_check() is not True:
            with _working_directory(self._binary.parent):
                try:
                    module.launch()
                except Exception as exc:
                    self._fail(RLViserState.FAILED, f"RLViser could not be started from {self._binary}: {exc}")
                    raise RLViserError(self._detail) from exc
            if not self._wait_for_process():
                self._fail(
                    RLViserState.FAILED,
                    f"RLViser was started from {self._binary} but no rlviser process appeared within "
                    f"{self._start_timeout:.0f}s. Check that the file is the RLViser executable for this system "
                    "and that a desktop session is available.",
                )
                raise RLViserError(self._detail)

        try:
            self._renderer = self._renderer_factory()
        except Exception as exc:
            self._fail(RLViserState.FAILED, f"RLViser did not accept the connection: {exc}")
            raise RLViserError(self._detail) from exc

        self._state = RLViserState.RUNNING
        self._detail = f"RLViser is running from {self._binary}."

    def _wait_for_process(self) -> bool:
        deadline = time.monotonic() + self._start_timeout
        while True:
            running = self._process_check()
            if running is None:
                # No way to check on this system; trust the spawn and let the
                # first render report a real failure.
                return True
            if running:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(self._poll_interval)

    def renderer(self) -> Any:
        """The RLGym renderer to hand to the environment."""
        if self._renderer is None:
            raise RLViserError("RLViser has not been attached yet")
        return self._renderer

    def set_speed(self, speed: float) -> None:
        """Tell the viewer which speed the observer is playing at."""
        module = _rlviser_py()
        try:
            module.report_game_speed(float(speed))
        except Exception as exc:
            raise RLViserError(f"RLViser did not accept playback speed {speed}: {exc}") from exc
        self._last_reported_speed = float(speed)

    def viewer_speed(self) -> float | None:
        """The speed the viewer itself reports, if it reports one."""
        module = _rlviser_py()
        try:
            value = module.get_game_speed()
        except Exception:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value)

    def close(self) -> None:
        if self._state is RLViserState.RUNNING:
            with contextlib.suppress(Exception):
                _rlviser_py().quit()
        self._renderer = None
        self._state = RLViserState.NOT_LAUNCHED
        self._detail = "RLViser is closed."

    def _fail(self, state: RLViserState, detail: str) -> None:
        self._state = state
        self._detail = detail


def _rlgym_renderer(tick_rate: float) -> Any:
    """The renderer RLGym ships for RLViser, created on demand.

    ``tick_rate`` is how many physics ticks one rendered packet covers. The
    observer renders one packet per tick, so it is the physics rate; RLGym's own
    default assumes a packet per ``tick_skip``.
    """
    try:
        from rlgym.rocket_league.rlviser import RLViserRenderer
    except Exception as exc:  # pragma: no cover - depends on the install
        raise RLViserError(f"the RLGym RLViser renderer is not available: {exc}") from exc
    return RLViserRenderer(tick_rate=tick_rate)
