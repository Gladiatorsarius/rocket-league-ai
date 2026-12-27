"""The bridge between a training worker's protocol and the supervisor's.

A training worker speaks version 1 of the protocol: one stats line per iteration
on stdout, and one command line per instruction on stdin. The supervisor speaks
version 2, whose events are typed and whose metrics travel as a dictionary. This
module is the one place the two are translated, so neither side has to learn the
other's dialect.

A number the worker has not measured is left out of the metrics rather than
reported as zero.
"""

from __future__ import annotations

from rocket_league_ai.communication.messages import MessageError, decode, encode
from rocket_league_ai.communication.protocol import (
    Command,
    ProtocolError,
    StatsUpdate,
    decode_stats,
    encode_command,
)

#: The supervisor commands a worker understands, and the command each one means.
WORKER_COMMANDS = {
    "start_training": Command.START,
    "stop_training": Command.STOP,
}


class UnsupportedCommand(ProtocolError):
    """A supervisor command this worker has no instruction for."""


def worker_command(message_type: str) -> str:
    """The worker's own command line for a supervisor command."""
    try:
        command = WORKER_COMMANDS[message_type]
    except KeyError:
        known = ", ".join(sorted(WORKER_COMMANDS))
        raise UnsupportedCommand(
            f"the worker has no instruction for {message_type!r}; it understands {known}"
        ) from None
    return encode_command(command)


def _detail(update: StatsUpdate) -> str:
    stats = update.stats
    return (
        f"iteration {stats.ppo_iteration}, {stats.total_environment_steps} environment steps, "
        f"{stats.total_episodes} episodes"
    )


class WorkerBridge:
    """One worker's conversation, read and written as the supervisor's protocol.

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

    def command(self, message_type: str, payload: dict | None = None, request_id: str | None = None) -> str:
        """The line to send the worker for one supervisor command.

        A command the worker has no instruction for is refused rather than sent
        in a dialect it would ignore.
        """
        return worker_command(message_type)

    def _translate(self, line: str) -> list[str]:
        update = decode_stats(line)
        steps = max(0, update.stats.total_environment_steps - self._steps)
        episodes = max(0, update.stats.total_episodes - self._episodes)
        self._steps = update.stats.total_environment_steps
        self._episodes = update.stats.total_episodes

        events = [encode("status", {"status": update.stats.status.value, "detail": _detail(update)})]
        metrics: dict[str, float] = {
            "iteration": float(update.stats.ppo_iteration),
            "timesteps": float(steps),
            "episodes": float(episodes),
        }
        if update.stats.average_training_reward is not None:
            metrics["average_reward"] = float(update.stats.average_training_reward)
        events.append(encode("metrics", {"metrics": metrics}))
        return events
