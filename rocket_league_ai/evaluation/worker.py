"""One evaluation, in its own process, saying how far it has got.

The window never plays a checkpoint itself: a run that lasts minutes would freeze
it, and a cancel could not reach a run that lives inside the event loop. This
module is that process. It reads commands on stdin, writes one JSON object per
line on stdout, and records a result only when the run finished its episodes.

The protocol is deliberately small:

    {"type": "evaluation_progress", "checkpoint": ..., "episodes_done": 3, ...}
    {"type": "evaluation_finished", "checkpoint": ..., "result": {...}}
    {"type": "evaluation_cancelled", "message": ...}
    {"type": "evaluation_error", "message": ...}

and the one command it accepts on stdin is ``{"command": "cancel"}``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from typing import Any, TextIO

from rocket_league_ai.evaluation.results import (
    EvaluationCancelled,
    EvaluationSettings,
    EvaluationSummary,
)


def _encode(event: dict[str, Any]) -> str:
    return json.dumps(event, sort_keys=True)


def _read_commands(input_stream: TextIO, on_command: Any) -> None:
    """Hand every command on the input stream to ``on_command`` until it closes."""
    try:
        for line in input_stream:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if isinstance(message, dict) and message.get("command"):
                on_command(str(message["command"]))
    except Exception:  # a closed stream is how the supervisor says goodbye
        pass


class EvaluationWorker:
    """Runs one evaluation and reports it, without a window in the way."""

    def __init__(
        self,
        *,
        config: Any,
        checkpoint: str,
        experiment_root: Any,
        settings: EvaluationSettings,
        output: TextIO,
        environment: Any = None,
        policy: Any = None,
    ) -> None:
        self._config = config
        self._checkpoint = checkpoint
        self._experiment_root = experiment_root
        self._settings = settings
        self._output = output
        self._environment = environment
        self._policy = policy
        self._cancelled = threading.Event()

    def cancel(self) -> None:
        """Ask the run to stop at the end of the episode it is playing."""
        self._cancelled.set()

    def _say(self, event: dict[str, Any]) -> None:
        self._output.write(_encode(event) + "\n")
        self._output.flush()

    def run(self) -> int:
        from rocket_league_ai.evaluation.evaluator import run_evaluation

        self._say(
            {
                "type": "evaluation_started",
                "checkpoint": self._checkpoint,
                "episodes": self._settings.episodes,
                "seed": self._settings.seed,
                "opponent": self._settings.opponent,
            }
        )

        def progress(done: int, summary: EvaluationSummary) -> None:
            self._say(
                {
                    "type": "evaluation_progress",
                    "checkpoint": self._checkpoint,
                    "episodes_done": done,
                    "episodes_total": self._settings.episodes,
                    "average_return": summary.average_return,
                    "win_rate": summary.win_rate,
                }
            )

        try:
            from rocket_league_ai.training.output import library_output_on_stderr

            with library_output_on_stderr():
                result = run_evaluation(
                    self._config,
                    self._checkpoint,
                    experiment_root=self._experiment_root,
                    settings=self._settings,
                    environment=self._environment,
                    policy=self._policy,
                    on_episode=progress,
                    should_stop=self._cancelled.is_set,
                )
        except EvaluationCancelled as exc:
            self._say({"type": "evaluation_cancelled", "message": str(exc)})
            return 0
        except Exception as exc:  # the reason the run could not finish belongs in the log
            self._say(
                {
                    "type": "evaluation_error",
                    "message": f"{type(exc).__name__}: {exc}",
                }
            )
            return 1

        self._say(
            {
                "type": "evaluation_finished",
                "checkpoint": result.checkpoint,
                "result": result.to_dict(),
            }
        )
        return 0


def run_worker(worker: EvaluationWorker, input_stream: TextIO) -> int:
    """Run the worker while reading cancel commands from ``input_stream``."""

    def handle(command: str) -> None:
        if command == "cancel":
            worker.cancel()

    reader = threading.Thread(
        target=_read_commands, args=(input_stream, handle), daemon=True, name="evaluation-commands"
    )
    reader.start()
    return worker.run()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m rocket_league_ai.evaluation.worker",
        description="Evaluate one published checkpoint and record what it measured.",
    )
    parser.add_argument("--config", required=True, help="path to the experiment's config.json")
    parser.add_argument("--checkpoint", required=True, help="the checkpoint to play")
    parser.add_argument(
        "--experiment-root",
        default=None,
        help="the experiment folder the results are written under (default: the config's folder)",
    )
    parser.add_argument("--episodes", type=int, default=None, help="episodes to play")
    parser.add_argument("--seed", type=int, default=None, help="seed the run, so it can be repeated")
    parser.add_argument(
        "--opponent",
        default=None,
        help="a published checkpoint to play against (default: play alone)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from pathlib import Path

    from rocket_league_ai.config.io import load_config

    arguments = parse_args(argv)
    config_path = Path(arguments.config)
    try:
        config = load_config(config_path)
    except Exception as exc:
        print(_encode({"type": "evaluation_error", "message": f"{type(exc).__name__}: {exc}"}), flush=True)
        return 1

    opponent = arguments.opponent
    if opponent is None:
        opponent = config.evaluation.opponent_checkpoint
    settings = EvaluationSettings(
        episodes=arguments.episodes if arguments.episodes is not None else config.evaluation.episodes,
        seed=arguments.seed if arguments.seed is not None else config.evaluation.seed,
        opponent=(opponent or "").strip() or None,
    )
    root = Path(arguments.experiment_root) if arguments.experiment_root else config_path.parent
    # The protocol needs its own descriptor. The run moves file descriptor 1 to stderr so
    # the library's C++ printing cannot land in the stream, so hold a duplicate of the real
    # stdout: progress written through this handle reaches the supervisor whatever the run
    # does with fd 1.
    protocol = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    worker = EvaluationWorker(
        config=config,
        checkpoint=arguments.checkpoint,
        experiment_root=root,
        settings=settings,
        output=protocol,
    )
    return run_worker(worker, sys.stdin)


if __name__ == "__main__":
    raise SystemExit(main())
