from __future__ import annotations

import json

import pytest
from rocket_league_ai.communication.messages import (
    COMMANDS,
    EVENTS,
    PROTOCOL_VERSION,
    MessageError,
    command,
    decode,
    encode,
    event,
)


def test_every_command_and_event_round_trips():
    samples = {
        "start_training": {},
        "save_checkpoint": {"note": "manual"},
        "update_runtime": {"key": "rewards.constant.weight", "value": 2.0},
        "start_observer": {"checkpoint": None, "playback_speed": 0.5},
        "start_evaluation": {"checkpoint": "ckpt-1", "episodes": 10, "seed": 7},
        "status": {"status": "running", "detail": "iteration 3"},
        "metrics": {"metrics": {"ppo_iteration": 3}},
        "evaluation_result": {"checkpoint": "ckpt-1", "metrics": {"win_rate": 0.5}},
        "log": {"level": "info", "source": "trainer", "message": "started"},
    }
    assert set(samples) <= set(COMMANDS) | set(EVENTS)
    for message_type, payload in samples.items():
        encoded = encode(message_type, payload)
        decoded = decode(encoded)
        assert decoded.type == message_type
        assert decoded.payload == payload


def test_messages_carry_the_protocol_version_and_optional_id():
    document = json.loads(command("start_training"))
    assert document["v"] == PROTOCOL_VERSION
    decoded = decode(encode("status", {"status": "idle", "detail": ""}, request_id="req-1"))
    assert decoded.request_id == "req-1"
    assert decoded.is_event and not decoded.is_command


def test_a_newer_version_is_refused_by_name():
    with pytest.raises(MessageError, match="unsupported protocol version"):
        decode('{"v": 99, "type": "start_training", "payload": {}}')


def test_unknown_types_and_fields_are_refused():
    with pytest.raises(MessageError, match="unknown message type"):
        decode('{"v": 2, "type": "launch_rocket", "payload": {}}')
    with pytest.raises(MessageError, match="does not accept"):
        command("start_training", force=True)
    with pytest.raises(MessageError, match="does not accept"):
        event("status", status="running", detail="ok", extra=1)


def test_missing_fields_are_refused():
    with pytest.raises(MessageError, match="missing detail"):
        event("status", status="running")


def test_wrong_types_are_refused_including_bool_as_int():
    with pytest.raises(MessageError, match="episodes must be a int"):
        command("start_evaluation", checkpoint="c", episodes="ten", seed=1)
    with pytest.raises(MessageError, match="not a boolean"):
        command("start_evaluation", checkpoint="c", episodes=True, seed=1)
    with pytest.raises(MessageError, match="playback_speed must be a float"):
        command("set_observer_speed", playback_speed="fast")


def test_optional_fields_accept_none_only_where_declared():
    assert decode(command("start_evaluation", checkpoint="c", episodes=1, seed=None)).payload["seed"] is None
    with pytest.raises(MessageError, match="checkpoint must be a str"):
        command("start_evaluation", checkpoint=None, episodes=1, seed=1)


def test_broken_json_is_reported():
    with pytest.raises(MessageError, match="invalid JSON"):
        decode("{not json")
    with pytest.raises(MessageError, match="must be a JSON object"):
        decode("[]")
