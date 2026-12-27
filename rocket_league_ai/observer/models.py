"""What the observer reports, and what the viewer page shows.

The observer runs in its own process, so everything here is plain data that can
cross a process boundary and be rendered by the GUI without either side knowing
how the other works.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum


class ObserverState(StrEnum):
    """The observer's own state. It says nothing about the training process."""

    IDLE = "idle"
    RUNNING = "running"
    STOPPED = "stopped"
    FAILED = "failed"


class ViewerAvailability(StrEnum):
    """What the viewer page can offer right now."""

    #: No experiment directory is open, so there is nothing to observe.
    NO_EXPERIMENT = "no_experiment"
    #: An experiment is open and the observer is not running.
    IDLE = "idle"
    #: The observer process reports a running observer.
    RUNNING = "running"
    #: The observer could not start or stopped with an error.
    FAILED = "failed"


@dataclass(frozen=True)
class ObserverStatus:
    """One observer report, whether it came from this process or over the wire."""

    state: ObserverState
    checkpoint_id: str | None = None
    checkpoint_iteration: int | None = None
    environment_steps: int = 0
    episodes: int = 0
    playback_speed: float = 1.0
    #: Measured steps per wall-clock second, not the configured target.
    steps_per_second: float = 0.0
    #: The steps per second the playback speed asks for.
    target_steps_per_second: float = 0.0
    viewer_state: str = "not_launched"
    viewer_detail: str = ""
    message: str = ""
    updated_at: datetime | None = None


@dataclass(frozen=True)
class ViewerStatus:
    """The viewer page's whole input: availability, a sentence, and the report."""

    availability: ViewerAvailability
    message: str = ""
    experiment: str = ""
    observer: ObserverStatus | None = None
    #: The newest published checkpoint in the open experiment, if there is one.
    latest_checkpoint: str | None = None
    #: Where the RLViser binary was found, when it was found at all.
    rlviser_binary: str | None = None
    #: An actionable hint about RLViser, shown when the viewer cannot start.
    rlviser_hint: str = ""
