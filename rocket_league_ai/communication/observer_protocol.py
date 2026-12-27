"""The observer's messages, newline-delimited JSON over stdin/stdout.

The training worker's protocol (``protocol.py``) carries ``start`` and ``stop``
for the trainer only. The observer is a separate process with its own job, so its
messages live here under their own names and version:

* GUI -> observer: ``start_observer`` (with the checkpoint to watch and the
  playback speed), ``stop_observer``, ``set_observer_speed``
* observer -> GUI: ``observer_status``

Both sides validate strictly. A message that cannot be executed is refused with a
clear error instead of being half-applied.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from rocket_league_ai.config.models import ObserverConfig
from rocket_league_ai.observer.models import ObserverState, ObserverStatus

OBSERVER_PROTOCOL_VERSION = 2

START_OBSERVER = "start_observer"
STOP_OBSERVER = "stop_observer"
SET_OBSERVER_SPEED = "set_observer_speed"
OBSERVER_STATUS = "observer_status"

_STATUS_KEYS = {
    "state",
    "checkpoint_id",
    "checkpoint_iteration",
    "environment_steps",
    "episodes",
    "playback_speed",
    "steps_per_second",
    "target_steps_per_second",
    "viewer_state",
    "viewer_detail",
    "message",
    "updated_at",
}


class ObserverProtocolError(ValueError):
    """A message that is not a valid observer message."""


@dataclass(frozen=True)
class StartObserver:
    checkpoint: str | None = None
    speed: float = 1.0


@dataclass(frozen=True)
class StopObserver:
    pass


@dataclass(frozen=True)
class SetObserverSpeed:
    speed: float


ObserverCommand = StartObserver | StopObserver | SetObserverSpeed


def _speed(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ObserverProtocolError(f"playback speed must be a finite number, not {value!r}")
    issues = ObserverConfig(playback_speed=float(value)).issues()
    if issues:
        raise ObserverProtocolError(issues[0])
    return float(value)


def _load_object(line: str) -> dict[str, Any]:
    try:
        message = json.loads(line)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ObserverProtocolError(f"invalid JSON message: {exc}") from exc
    if not isinstance(message, dict):
        raise ObserverProtocolError("message must be a JSON object")
    version = message.get("v", OBSERVER_PROTOCOL_VERSION)
    if isinstance(version, bool) or not isinstance(version, int):
        raise ObserverProtocolError("message version must be an integer")
    if version > OBSERVER_PROTOCOL_VERSION:
        raise ObserverProtocolError(
            f"protocol version {version} is newer than this build supports "
            f"({OBSERVER_PROTOCOL_VERSION}); update the other side"
        )
    return message


def encode_command(command: ObserverCommand) -> str:
    payload: dict[str, Any] = {"v": OBSERVER_PROTOCOL_VERSION, "type": "command"}
    if isinstance(command, StartObserver):
        payload["command"] = START_OBSERVER
        payload["checkpoint"] = command.checkpoint
        payload["speed"] = command.speed
    elif isinstance(command, StopObserver):
        payload["command"] = STOP_OBSERVER
    elif isinstance(command, SetObserverSpeed):
        payload["command"] = SET_OBSERVER_SPEED
        payload["speed"] = command.speed
    else:  # pragma: no cover - exhaustive over ObserverCommand
        raise ObserverProtocolError(f"unknown observer command {command!r}")
    return json.dumps(payload, separators=(",", ":")) + "\n"


def decode_command(line: str) -> ObserverCommand:
    message = _load_object(line)
    if message.get("type") != "command":
        raise ObserverProtocolError("expected a command message")
    name = message.get("command")
    if name == START_OBSERVER:
        if set(message) != {"v", "type", "command", "checkpoint", "speed"}:
            raise ObserverProtocolError("start_observer needs exactly a checkpoint and a speed")
        checkpoint = message.get("checkpoint")
        if checkpoint is not None and not isinstance(checkpoint, str):
            raise ObserverProtocolError("checkpoint must be a string or null")
        return StartObserver(checkpoint=checkpoint, speed=_speed(message.get("speed")))
    if name == STOP_OBSERVER:
        if set(message) != {"v", "type", "command"}:
            raise ObserverProtocolError("stop_observer takes no arguments")
        return StopObserver()
    if name == SET_OBSERVER_SPEED:
        if set(message) != {"v", "type", "command", "speed"}:
            raise ObserverProtocolError("set_observer_speed needs exactly a speed")
        return SetObserverSpeed(speed=_speed(message.get("speed")))
    raise ObserverProtocolError(f"unknown observer command: {name!r}")


def encode_status(status: ObserverStatus) -> str:
    payload = {
        "v": OBSERVER_PROTOCOL_VERSION,
        "type": OBSERVER_STATUS,
        "status": {
            "state": status.state.value,
            "checkpoint_id": status.checkpoint_id,
            "checkpoint_iteration": status.checkpoint_iteration,
            "environment_steps": status.environment_steps,
            "episodes": status.episodes,
            "playback_speed": status.playback_speed,
            "steps_per_second": status.steps_per_second,
            "target_steps_per_second": status.target_steps_per_second,
            "viewer_state": status.viewer_state,
            "viewer_detail": status.viewer_detail,
            "message": status.message,
            "updated_at": status.updated_at.isoformat() if status.updated_at is not None else None,
        },
    }
    return json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"


def _count(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ObserverProtocolError(f"{field} must be a non-negative integer")
    return value


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ObserverProtocolError(f"{field} must be a finite number")
    return float(value)


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ObserverProtocolError(f"{field} must be a string")
    return value


def decode_status(line: str) -> ObserverStatus:
    message = _load_object(line)
    if message.get("type") != OBSERVER_STATUS:
        raise ObserverProtocolError("expected an observer_status message")
    raw = message.get("status")
    if not isinstance(raw, dict) or set(raw) != _STATUS_KEYS:
        raise ObserverProtocolError("observer_status payload has missing or unexpected fields")
    state = raw.get("state")
    if state not in tuple(candidate.value for candidate in ObserverState):
        raise ObserverProtocolError(f"unknown observer state: {state!r}")
    checkpoint_id = raw.get("checkpoint_id")
    if checkpoint_id is not None and not isinstance(checkpoint_id, str):
        raise ObserverProtocolError("checkpoint_id must be a string or null")
    iteration = raw.get("checkpoint_iteration")
    if iteration is not None:
        iteration = _count(iteration, "checkpoint_iteration")
    updated_raw = raw.get("updated_at")
    if updated_raw is not None:
        try:
            updated_at: datetime | None = datetime.fromisoformat(_text(updated_raw, "updated_at"))
        except ValueError as exc:
            raise ObserverProtocolError("updated_at must be an ISO-8601 timestamp") from exc
    else:
        updated_at = None
    return ObserverStatus(
        state=ObserverState(state),
        checkpoint_id=checkpoint_id,
        checkpoint_iteration=iteration,
        environment_steps=_count(raw.get("environment_steps"), "environment_steps"),
        episodes=_count(raw.get("episodes"), "episodes"),
        playback_speed=_number(raw.get("playback_speed"), "playback_speed"),
        steps_per_second=_number(raw.get("steps_per_second"), "steps_per_second"),
        target_steps_per_second=_number(raw.get("target_steps_per_second"), "target_steps_per_second"),
        viewer_state=_text(raw.get("viewer_state"), "viewer_state"),
        viewer_detail=_text(raw.get("viewer_detail"), "viewer_detail"),
        message=_text(raw.get("message"), "message"),
        updated_at=updated_at,
    )
