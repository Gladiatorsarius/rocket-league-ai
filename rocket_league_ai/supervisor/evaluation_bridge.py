"""The bridge between an evaluation process's events and the supervisor's.

An evaluation process writes one JSON object per line: how far the run has got,
then what it measured or why it stopped. The supervisor speaks typed protocol v2
events, so this module is the one place the two are translated.

A line that is not JSON at all is a warning in the log, not the end of the run:
the simulation underneath can print to the same stream, and a run that is going
well must not be reported as broken because something else wrote to stdout.
"""

from __future__ import annotations

import json

from rocket_league_ai.communication.messages import MessageError, decode, encode
from rocket_league_ai.supervisor.worker_bridge import UnsupportedCommand

#: What the evaluation process is told when someone cancels the run.
CANCEL_COMMAND = "cancel"


class EvaluationBridge:
    """One evaluation process's events, read as the supervisor's protocol."""

    def __init__(self, checkpoint: str = "") -> None:
        self.checkpoint = checkpoint

    def events(self, line: str) -> list[str]:
        """The supervisor events one evaluation line becomes, or raise ``ProtocolError``."""
        try:
            decode(line)
        except MessageError:
            return self._translate(line)
        return [line]

    def command(
        self, message_type: str, payload: dict | None = None, request_id: str | None = None
    ) -> str:
        """The line to send the evaluation process for one supervisor command."""
        if message_type == "cancel_evaluation":
            # The worker reads whole lines, so the command ends with a newline like every
            # other line in this protocol.
            return json.dumps({"command": CANCEL_COMMAND}) + "\n"
        raise UnsupportedCommand(
            f"an evaluation process has no instruction for {message_type!r}; it understands "
            "cancel_evaluation, and a run is started by starting the process"
        )

    def _translate(self, line: str) -> list[str]:
        try:
            event = json.loads(line)
        except ValueError:
            return [self._warning(line)]
        if not isinstance(event, dict):
            return [self._warning(line)]
        kind = event.get("type")
        if kind == "evaluation_started":
            # A log line, not a status event: the training snapshot has its own set of
            # statuses, and an evaluation is not one of them.
            return [
                encode(
                    "log",
                    {
                        "level": "info",
                        "source": "evaluation",
                        "message": (
                            f"evaluating {self._checkpoint(event)}: "
                            f"{event.get('episodes', 0)} episodes"
                        ),
                    },
                )
            ]
        if kind == "evaluation_progress":
            completed = int(event.get("episodes_done") or 0)
            total = int(event.get("episodes_total") or 0)
            return [
                encode(
                    "evaluation_progress",
                    {
                        "checkpoint": self._checkpoint(event),
                        "completed": completed,
                        "total": total,
                    },
                )
            ]
        if kind == "evaluation_finished":
            result = event.get("result") or {}
            metrics = result.get("metrics") if isinstance(result, dict) else None
            return [
                encode(
                    "evaluation_result",
                    {
                        "checkpoint": self._checkpoint(event),
                        "metrics": metrics if isinstance(metrics, dict) else {},
                    },
                )
            ]
        if kind == "evaluation_cancelled":
            return [
                encode(
                    "log",
                    {
                        "level": "info",
                        "source": "evaluation",
                        "message": str(event.get("message") or "the evaluation was cancelled"),
                    },
                )
            ]
        if kind == "evaluation_error":
            return [
                encode(
                    "error",
                    {
                        "message": str(event.get("message") or "the evaluation failed"),
                        "source": "evaluation",
                    },
                )
            ]
        return [self._warning(line)]

    def _checkpoint(self, event: dict) -> str:
        value = event.get("checkpoint")
        return str(value) if value else self.checkpoint

    @staticmethod
    def _warning(line: str) -> str:
        shown = line if len(line) <= 200 else line[:200] + "..."
        return encode(
            "log",
            {
                "level": "warning",
                "source": "evaluation",
                "message": f"the evaluation process printed a line that is not an event: {shown}",
            },
        )
