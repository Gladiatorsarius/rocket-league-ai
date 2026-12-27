"""The bridge between a training worker's protocol and the supervisor's.

A training worker speaks version 1 of the protocol: one stats line per iteration,
on stdout. The supervisor speaks version 2, whose events are typed and whose
metrics travel as a dictionary. This module is the one place the translation
happens, so neither side has to learn the other's dialect.

A number the worker has not measured is left out of the metrics rather than
reported as zero.
"""

from __future__ import annotations

from rocket_league_ai.communication.messages import MessageError, decode, encode
from rocket_league_ai.communication.protocol import ProtocolError, StatsUpdate, decode_stats

#: The metric names the supervisor's pages read, in the order they are reported.
METRIC_FIELDS = (
    "ppo_iteration",
    "total_environment_steps",
    "total_episodes",
    "elapsed_seconds",
    "steps_per_second",
    "average_training_reward",
    "parallel_environments",
)


def _detail(update: StatsUpdate) -> str:
    stats = update.stats
    return (
        f"iteration {stats.ppo_iteration}, {stats.total_environment_steps} environment steps, "
        f"{stats.total_episodes} episodes"
    )


def metrics_of(update: StatsUpdate) -> dict[str, float]:
    """The measured numbers of one stats line, with the unmeasured ones left out."""
    values = update.stats
    measured: dict[str, float] = {}
    for name in METRIC_FIELDS:
        value = getattr(values, name)
        if value is None:
            continue
        measured[name] = float(value)
    return measured


def to_events(update: StatsUpdate) -> list[str]:
    """The version 2 events one worker stats line becomes."""
    events = [
        encode(
            "status",
            {"status": update.stats.status.value, "detail": _detail(update)},
        )
    ]
    metrics = metrics_of(update)
    if metrics:
        events.append(encode("metrics", {"metrics": metrics}))
    return events


def translate_line(line: str) -> list[str]:
    """Translate one line of worker output, or raise ``ProtocolError`` for a bad one."""
    return to_events(decode_stats(line))


def error_event(message: str, *, source: str = "trainer") -> str:
    """A version 2 error event for a worker line that could not be read."""
    return encode("error", {"message": message, "source": source})


def describe_failure(exc: Exception) -> str:
    """A short account of a worker line that could not be read."""
    if isinstance(exc, ProtocolError):
        return f"the worker sent a line the supervisor could not read: {exc}"
    return f"the worker sent a line the supervisor could not read: {type(exc).__name__}: {exc}"


class WorkerBridge:
    """One worker's lines, read as the supervisor's own protocol.

    A line that is already the supervisor's protocol passes through. A line in the
    worker's older dialect is translated, and the counts a run accumulates are
    turned into the per-message steps the supervisor adds up.
    """

    def __init__(self) -> None:
        self._steps = 0
        self._episodes = 0

    def events(self, line: str) -> list[str]:
        """The supervisor events one worker line becomes, or raise ``ProtocolError``."""
        try:
            decode(line)
        except MessageError:
            return self._translate(line)
        return [line]

    def _translate(self, line: str) -> list[str]:
        update = decode_stats(line)
        steps = max(0, update.stats.total_environment_steps - self._steps)
        episodes = max(0, update.stats.total_episodes - self._episodes)
        self._steps = update.stats.total_environment_steps
        self._episodes = update.stats.total_episodes

        events = [
            encode("status", {"status": update.stats.status.value, "detail": _detail(update)}),
        ]
        metrics: dict[str, float] = {
            "iteration": float(update.stats.ppo_iteration),
            "timesteps": float(steps),
            "episodes": float(episodes),
        }
        if update.stats.average_training_reward is not None:
            metrics["average_reward"] = float(update.stats.average_training_reward)
        events.append(encode("metrics", {"metrics": metrics}))
        return events
