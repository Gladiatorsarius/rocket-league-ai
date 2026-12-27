"""Metrics service: the metric logs a run writes, read back for the Analytics page.

The format is the one ``training/metrics.py`` writes: a CSV per kind with a
``kind,iteration,<metric...>`` header. Nothing here invents a series: a file that
is missing reads as empty, and a row that cannot be parsed is reported.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from rocket_league_ai.training.metrics import EVALUATION, TRAINING, MetricsError, MetricsLog


@dataclass(frozen=True)
class MetricsView:
    """What could be read for one experiment."""

    training: MetricsLog = field(default_factory=lambda: MetricsLog(TRAINING))
    evaluation: MetricsLog = field(default_factory=lambda: MetricsLog(EVALUATION))
    files: tuple[Path, ...] = ()
    training_error: str | None = None
    evaluation_error: str | None = None

    def log(self, kind: str) -> MetricsLog:
        return self.training if kind == TRAINING else self.evaluation

    def error(self, kind: str) -> str | None:
        return self.training_error if kind == TRAINING else self.evaluation_error

    @property
    def first_error(self) -> str | None:
        """The first problem found, for a page that reports one banner at a time."""
        return self.training_error or self.evaluation_error

    @property
    def has_data(self) -> bool:
        return len(self.training) > 0 or len(self.evaluation) > 0


class MetricsService:
    """Reads ``<root>/<experiment>/metrics/*.csv``."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def load(self, experiment: str) -> MetricsView:
        """Read both logs. A broken training log never hides a good evaluation log."""
        directory = self.root / experiment / "metrics"
        training = MetricsLog(TRAINING)
        evaluation = MetricsLog(EVALUATION)
        files: list[Path] = []
        errors: dict[str, str | None] = {TRAINING: None, EVALUATION: None}
        for kind, log in ((TRAINING, training), (EVALUATION, evaluation)):
            path = directory / f"{kind}_metrics.csv"
            if not path.is_file():
                continue
            files.append(path)
            errors[kind] = _read_into(log, path)
        return MetricsView(
            training=training,
            evaluation=evaluation,
            files=tuple(files),
            training_error=errors[TRAINING],
            evaluation_error=errors[EVALUATION],
        )


def _read_into(log: MetricsLog, path: Path) -> str | None:
    """Fill a log from one CSV file, returning the first problem instead of guessing."""
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                return f"{path} has no header row"
            missing = {"kind", "iteration"} - set(reader.fieldnames)
            if missing:
                return f"{path} is missing the {', '.join(sorted(missing))} column"
            for line_number, row in enumerate(reader, start=2):
                try:
                    iteration = int(str(row["iteration"]).strip())
                except (TypeError, ValueError):
                    return f"{path} line {line_number}: iteration is not a whole number"
                values: dict[str, float] = {}
                for name, raw in row.items():
                    if name in (None, "kind", "iteration"):
                        continue
                    text = "" if raw is None else str(raw).strip()
                    if not text:
                        continue
                    try:
                        values[name] = float(text)
                    except ValueError:
                        return f"{path} line {line_number}: {name} is not a number"
                try:
                    log.append(iteration, values)
                except MetricsError as exc:
                    return f"{path} line {line_number}: {exc}"
    except OSError as exc:
        return f"cannot read {path}: {exc}"
    return None
