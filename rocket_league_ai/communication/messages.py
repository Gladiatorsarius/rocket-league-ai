"""Typed message schema for the supervisor protocol.

Version 1 of the protocol carries start and stop between the GUI and one worker.
Version 2 is what the supervisor speaks: the full command and event set from the
specification, each with an exact field set, so a typo on either side is an
error instead of a silent no-op.

A message is one JSON object per line:

    {"v": 2, "type": "start_training", "id": "req-1", "payload": {...}}

Commands travel GUI -> supervisor and answer with an event carrying the same
``id``. Events travel supervisor -> GUI and may be unsolicited.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

PROTOCOL_VERSION = 2

#: A field's expected type, or a tuple of acceptable types including None.
FieldType = type | tuple[type, ...]

#: Commands, with their exact payload fields and types.
COMMANDS: dict[str, dict[str, FieldType]] = {
    "start_training": {},
    "pause_training": {},
    "resume_training": {},
    "stop_training": {},
    "save_checkpoint": {"note": str},
    "update_runtime": {"key": str, "value": object},
    "request_metrics": {},
    "start_observer": {"checkpoint": (str, type(None)), "playback_speed": float},
    "stop_observer": {},
    "set_observer_speed": {"playback_speed": float},
    "start_evaluation": {"checkpoint": str, "episodes": int, "seed": (int, type(None))},
    "cancel_evaluation": {},
    "publish_snapshot": {"checkpoint": str},
    "reload_checkpoint": {"checkpoint": str},
}

#: Events, with their exact payload fields and types.
EVENTS: dict[str, dict[str, FieldType]] = {
    "status": {"status": str, "detail": str},
    "metrics": {"metrics": dict},
    "checkpoint_saved": {"checkpoint": str, "iteration": int, "path": str},
    "evaluation_progress": {"checkpoint": str, "completed": int, "total": int},
    "evaluation_result": {"checkpoint": str, "metrics": dict},
    "observer_status": {
        "state": str,
        "detail": str,
        "checkpoint": (str, type(None)),
        "iteration": (int, type(None)),
        "environment_steps": int,
        "episodes": int,
        "playback_speed": float,
        "steps_per_second": float,
        "target_steps_per_second": float,
        "viewer_state": str,
        "viewer_detail": str,
    },
    "log": {"level": str, "source": str, "message": str},
    "error": {"message": str, "source": str},
}


class MessageError(ValueError):
    """A message that is not valid for this protocol version."""


@dataclass(frozen=True)
class Message:
    """One decoded message."""

    type: str
    payload: dict[str, Any]
    request_id: str | None = None

    @property
    def is_command(self) -> bool:
        return self.type in COMMANDS

    @property
    def is_event(self) -> bool:
        return self.type in EVENTS


def _spec(message_type: str) -> dict[str, FieldType]:
    if message_type in COMMANDS:
        return COMMANDS[message_type]
    if message_type in EVENTS:
        return EVENTS[message_type]
    raise MessageError(f"unknown message type {message_type!r}")


def _check_value(message_type: str, field: str, value: Any, expected: Any) -> None:
    if expected is object:
        return
    if isinstance(expected, tuple):
        if value is None and type(None) in expected:
            return
        expected = next(item for item in expected if item is not type(None))
    if expected is int and isinstance(value, bool):
        raise MessageError(f"{message_type}.{field} must be an int, not a boolean")
    if not isinstance(value, expected):
        raise MessageError(f"{message_type}.{field} must be a {expected.__name__}")


def encode(message_type: str, payload: dict[str, Any] | None = None, request_id: str | None = None) -> str:
    """Serialise one message, validating it exactly as a receiver would."""
    payload = {} if payload is None else dict(payload)
    spec = _spec(message_type)
    missing = sorted(set(spec) - set(payload))
    unknown = sorted(set(payload) - set(spec))
    if missing:
        raise MessageError(f"{message_type} is missing {', '.join(missing)}")
    if unknown:
        raise MessageError(f"{message_type} does not accept {', '.join(unknown)}")
    for field, expected in spec.items():
        _check_value(message_type, field, payload[field], expected)
    document = {"v": PROTOCOL_VERSION, "type": message_type, "payload": payload}
    if request_id is not None:
        document["id"] = request_id
    return json.dumps(document, separators=(",", ":"), allow_nan=False) + "\n"


def decode(line: str) -> Message:
    """Parse and validate one message."""
    try:
        document = json.loads(line)
    except json.JSONDecodeError as exc:
        raise MessageError(f"invalid JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise MessageError("a message must be a JSON object")
    version = document.get("v")
    if version != PROTOCOL_VERSION:
        raise MessageError(f"unsupported protocol version {version!r}; this build speaks {PROTOCOL_VERSION}")
    message_type = document.get("type")
    if not isinstance(message_type, str):
        raise MessageError("a message needs a string type")
    spec = _spec(message_type)
    payload = document.get("payload", {})
    if not isinstance(payload, dict):
        raise MessageError("payload must be an object")
    missing = sorted(set(spec) - set(payload))
    unknown = sorted(set(payload) - set(spec))
    if missing:
        raise MessageError(f"{message_type} is missing {', '.join(missing)}")
    if unknown:
        raise MessageError(f"{message_type} does not accept {', '.join(unknown)}")
    for field, expected in spec.items():
        _check_value(message_type, field, payload[field], expected)
    request_id = document.get("id")
    if request_id is not None and not isinstance(request_id, str):
        raise MessageError("id must be a string")
    return Message(type=message_type, payload=payload, request_id=request_id)


def command(message_type: str, **payload: Any) -> str:
    """Shorthand for encoding a command."""
    return encode(message_type, payload)


def event(message_type: str, **payload: Any) -> str:
    """Shorthand for encoding an event."""
    return encode(message_type, payload)
