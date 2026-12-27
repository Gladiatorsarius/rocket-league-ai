"""The observer's messages, on the canonical v2 protocol.

The envelope, the version and the field checking all come from
``rocket_league_ai.communication.messages``; this module only knows which of those
messages the observer speaks and how to translate them into its own objects:

* GUI -> observer: ``start_observer`` (checkpoint, playback_speed),
  ``stop_observer``, ``set_observer_speed`` (playback_speed)
* observer -> GUI: ``observer_status``, whose payload carries the observer's full
  report - the canonical ``state`` and ``detail`` plus the numbers the viewer page
  shows - so there is one dialect numbered 2 and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from rocket_league_ai.communication import messages
from rocket_league_ai.config.models import ObserverConfig
from rocket_league_ai.observer.models import ObserverState, ObserverStatus

START_OBSERVER = "start_observer"
STOP_OBSERVER = "stop_observer"
SET_OBSERVER_SPEED = "set_observer_speed"
OBSERVER_STATUS = "observer_status"

#: The exact payload of one ``observer_status`` event.
STATUS_FIELDS = (
    "state",
    "detail",
    "checkpoint",
    "iteration",
    "environment_steps",
    "episodes",
    "playback_speed",
    "steps_per_second",
    "target_steps_per_second",
    "viewer_state",
    "viewer_detail",
)


class ObserverProtocolError(ValueError):
    """A message that is not a valid observer message."""


@dataclass(frozen=True)
class StartObserver:
    checkpoint: str | None = None
    playback_speed: float = 1.0


@dataclass(frozen=True)
class StopObserver:
    pass


@dataclass(frozen=True)
class SetObserverSpeed:
    playback_speed: float


ObserverCommand = StartObserver | StopObserver | SetObserverSpeed


def _speed(value: object) -> float:
    issues = ObserverConfig(playback_speed=float(value)).issues()  # type: ignore[arg-type]
    if issues:
        raise ObserverProtocolError(issues[0])
    return float(value)  # type: ignore[arg-type]


def encode_command(command: ObserverCommand) -> str:
    if isinstance(command, StartObserver):
        return messages.encode(
            START_OBSERVER,
            {"checkpoint": command.checkpoint, "playback_speed": command.playback_speed},
        )
    if isinstance(command, StopObserver):
        return messages.encode(STOP_OBSERVER, {})
    if isinstance(command, SetObserverSpeed):
        return messages.encode(SET_OBSERVER_SPEED, {"playback_speed": command.playback_speed})
    raise ObserverProtocolError(f"unknown observer command {command!r}")  # pragma: no cover


def decode_command(line: str) -> ObserverCommand:
    try:
        message = messages.decode(line)
    except messages.MessageError as exc:
        raise ObserverProtocolError(str(exc)) from exc
    if message.type == START_OBSERVER:
        return StartObserver(
            checkpoint=message.payload["checkpoint"],
            playback_speed=_speed(message.payload["playback_speed"]),
        )
    if message.type == STOP_OBSERVER:
        return StopObserver()
    if message.type == SET_OBSERVER_SPEED:
        return SetObserverSpeed(playback_speed=_speed(message.payload["playback_speed"]))
    raise ObserverProtocolError(f"{message.type} is not an observer command")


def encode_status(status: ObserverStatus) -> str:
    return messages.encode(
        OBSERVER_STATUS,
        {
            "state": status.state.value,
            "detail": status.message,
            "checkpoint": status.checkpoint_id,
            "iteration": status.checkpoint_iteration,
            "environment_steps": status.environment_steps,
            "episodes": status.episodes,
            "playback_speed": status.playback_speed,
            "steps_per_second": status.steps_per_second,
            "target_steps_per_second": status.target_steps_per_second,
            "viewer_state": status.viewer_state,
            "viewer_detail": status.viewer_detail,
        },
    )


def decode_status(line: str) -> ObserverStatus:
    try:
        message = messages.decode(line)
    except messages.MessageError as exc:
        raise ObserverProtocolError(str(exc)) from exc
    if message.type != OBSERVER_STATUS:
        raise ObserverProtocolError(f"{message.type} is not an observer status")
    payload = message.payload
    updated_at = datetime.now()
    return ObserverStatus(
        state=ObserverState(payload["state"]),
        checkpoint_id=payload["checkpoint"],
        checkpoint_iteration=payload["iteration"],
        environment_steps=payload["environment_steps"],
        episodes=payload["episodes"],
        playback_speed=payload["playback_speed"],
        steps_per_second=payload["steps_per_second"],
        target_steps_per_second=payload["target_steps_per_second"],
        viewer_state=payload["viewer_state"],
        viewer_detail=payload["viewer_detail"],
        message=payload["detail"],
        updated_at=updated_at,
    )
