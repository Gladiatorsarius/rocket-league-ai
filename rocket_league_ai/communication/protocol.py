from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

# One JSON line per message over the worker's stdin/stdout.
# GUI -> worker: {"type": "command", "command": "start" | "stop"}
# worker -> GUI: {"type": "stats", "stats": {...}, "chart": {"iteration": int, "average_reward": float}}


class ProtocolError(ValueError):
    pass


class Command(str, Enum):
    START = "start"
    STOP = "stop"


class WorkerStatus(str, Enum):
    RUNNING = "running"
    STOPPED = "stopped"
    COMPLETED = "completed"


@dataclass(frozen=True)
class ChartPoint:
    iteration: int
    average_reward: float


@dataclass(frozen=True)
class TrainingStats:
    status: WorkerStatus
    ppo_iteration: int
    total_environment_steps: int
    total_episodes: int
    elapsed_seconds: float
    eta_seconds: float | None
    steps_per_second: float
    average_training_reward: float
    parallel_environments: int


@dataclass(frozen=True)
class StatsUpdate:
    stats: TrainingStats
    chart: ChartPoint


_STATS_KEYS = {
    "status",
    "ppo_iteration",
    "total_environment_steps",
    "total_episodes",
    "elapsed_seconds",
    "eta_seconds",
    "steps_per_second",
    "average_training_reward",
    "parallel_environments",
}


def _load_object(line: str) -> dict[str, Any]:
    try:
        message = json.loads(line)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ProtocolError(f"invalid JSON message: {exc}") from exc
    if not isinstance(message, dict):
        raise ProtocolError("message must be a JSON object")
    return message


def encode_command(command: Command) -> str:
    try:
        value = Command(command).value
    except ValueError as exc:
        raise ProtocolError(f"unknown command: {command!r}") from exc
    return json.dumps({"type": "command", "command": value}, separators=(",", ":")) + "\n"


def decode_command(line: str) -> Command:
    message = _load_object(line)
    if set(message) != {"type", "command"} or message.get("type") != "command":
        raise ProtocolError("expected a command message with type and command")
    value = message.get("command")
    if value not in (Command.START.value, Command.STOP.value):
        raise ProtocolError(f"unknown command: {value!r}")
    return Command(value)


def encode_stats(update: StatsUpdate) -> str:
    payload = {
        "type": "stats",
        "stats": {
            "status": update.stats.status.value,
            "ppo_iteration": update.stats.ppo_iteration,
            "total_environment_steps": update.stats.total_environment_steps,
            "total_episodes": update.stats.total_episodes,
            "elapsed_seconds": update.stats.elapsed_seconds,
            "eta_seconds": update.stats.eta_seconds,
            "steps_per_second": update.stats.steps_per_second,
            "average_training_reward": update.stats.average_training_reward,
            "parallel_environments": update.stats.parallel_environments,
        },
        "chart": {
            "iteration": update.chart.iteration,
            "average_reward": update.chart.average_reward,
        },
    }
    return json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"


def _require_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ProtocolError(f"{field} must be a non-negative integer")
    return value


def _require_number(value: Any, field: str, *, non_negative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ProtocolError(f"{field} must be a finite number")
    number = float(value)
    if non_negative and number < 0:
        raise ProtocolError(f"{field} must be non-negative")
    return number


def decode_stats(line: str) -> StatsUpdate:
    message = _load_object(line)
    if set(message) != {"type", "stats", "chart"} or message.get("type") != "stats":
        raise ProtocolError("expected a stats message with stats and chart fields")

    raw_stats = message.get("stats")
    raw_chart = message.get("chart")
    if not isinstance(raw_stats, dict) or set(raw_stats) != _STATS_KEYS:
        raise ProtocolError("stats payload has missing or unexpected fields")
    if not isinstance(raw_chart, dict) or set(raw_chart) != {"iteration", "average_reward"}:
        raise ProtocolError("chart payload has missing or unexpected fields")

    raw_status = raw_stats.get("status")
    if raw_status not in tuple(status.value for status in WorkerStatus):
        raise ProtocolError(f"unknown worker status: {raw_status!r}")

    raw_eta = raw_stats.get("eta_seconds")
    eta_seconds = None if raw_eta is None else _require_number(raw_eta, "eta_seconds", non_negative=True)

    stats = TrainingStats(
        status=WorkerStatus(raw_status),
        ppo_iteration=_require_int(raw_stats.get("ppo_iteration"), "ppo_iteration"),
        total_environment_steps=_require_int(
            raw_stats.get("total_environment_steps"), "total_environment_steps"
        ),
        total_episodes=_require_int(raw_stats.get("total_episodes"), "total_episodes"),
        elapsed_seconds=_require_number(
            raw_stats.get("elapsed_seconds"), "elapsed_seconds", non_negative=True
        ),
        eta_seconds=eta_seconds,
        steps_per_second=_require_number(
            raw_stats.get("steps_per_second"), "steps_per_second", non_negative=True
        ),
        average_training_reward=_require_number(
            raw_stats.get("average_training_reward"), "average_training_reward"
        ),
        parallel_environments=_require_int(
            raw_stats.get("parallel_environments"), "parallel_environments"
        ),
    )
    chart = ChartPoint(
        iteration=_require_int(raw_chart.get("iteration"), "chart.iteration"),
        average_reward=_require_number(raw_chart.get("average_reward"), "chart.average_reward"),
    )
    return StatsUpdate(stats=stats, chart=chart)
