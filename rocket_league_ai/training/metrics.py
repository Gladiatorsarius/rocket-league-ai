"""Training and evaluation metrics, kept apart on purpose.

The specification requires training metrics and evaluation metrics to stay
distinct, requires missing metrics to be shown as unavailable rather than
invented, and requires an export. This module is the storage half of that: two
kinds of log, a summary per metric, and a CSV writer that writes an empty cell
for a metric that was never recorded.
"""

from __future__ import annotations

import csv
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TRAINING = "training"
EVALUATION = "evaluation"
KINDS = (TRAINING, EVALUATION)


class MetricsError(ValueError):
    """A metric log that cannot be written or read."""


@dataclass(frozen=True)
class MetricSample:
    """One point of one kind: an iteration number and the values recorded with it."""

    iteration: int
    values: dict[str, float]


@dataclass(frozen=True)
class MetricSummary:
    """What a chart legend or a tooltip needs, with no invented numbers."""

    name: str
    count: int
    first: float | None
    last: float | None
    minimum: float | None
    maximum: float | None
    mean: float | None

    @property
    def available(self) -> bool:
        return self.count > 0


class MetricsLog:
    """An ordered log of samples for one kind of metric."""

    def __init__(self, kind: str) -> None:
        if kind not in KINDS:
            raise MetricsError(f"unknown metric kind {kind!r}; use {TRAINING} or {EVALUATION}")
        self.kind = kind
        self._samples: list[MetricSample] = []

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def samples(self) -> tuple[MetricSample, ...]:
        return tuple(self._samples)

    def append(self, iteration: int, values: dict[str, float]) -> MetricSample:
        """Record one sample, keeping the log ordered by iteration.

        The next iteration is the common case and costs nothing to append. A
        sample that arrives out of order is placed with a binary search, so
        reading a log of n rows back costs n placements rather than n sorts.
        A repeated iteration replaces the sample already there.
        """
        if iteration < 0:
            raise MetricsError("iteration must not be negative")
        clean = {name: float(value) for name, value in values.items()}
        sample = MetricSample(iteration=iteration, values=clean)
        if not self._samples or iteration > self._samples[-1].iteration:
            self._samples.append(sample)
            return sample
        index = bisect_left(self._samples, iteration, key=lambda item: item.iteration)
        if index < len(self._samples) and self._samples[index].iteration == iteration:
            self._samples[index] = sample
        else:
            self._samples.insert(index, sample)
        return sample

    def names(self) -> tuple[str, ...]:
        seen: list[str] = []
        for sample in self._samples:
            for name in sample.values:
                if name not in seen:
                    seen.append(name)
        return tuple(seen)

    def series(self, name: str) -> tuple[tuple[int, float], ...]:
        """Every recorded point for one metric, in iteration order."""
        return tuple(
            (sample.iteration, sample.values[name])
            for sample in self._samples
            if name in sample.values
        )

    def summary(self, name: str) -> MetricSummary:
        points = [value for _, value in self.series(name)]
        if not points:
            return MetricSummary(name=name, count=0, first=None, last=None, minimum=None, maximum=None, mean=None)
        return MetricSummary(
            name=name,
            count=len(points),
            first=points[0],
            last=points[-1],
            minimum=min(points),
            maximum=max(points),
            mean=sum(points) / len(points),
        )

    def to_csv(self, path: str | Path, columns: tuple[str, ...] | None = None) -> Path:
        """Write the log as CSV. A metric a row did not record becomes an empty cell."""
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        names = columns if columns is not None else self.names()
        with file_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["kind", "iteration", *names])
            for sample in self._samples:
                row: list[Any] = [self.kind, sample.iteration]
                row.extend(sample.values.get(name, "") for name in names)
                writer.writerow(row)
        return file_path


class MetricsRecorder:
    """The two logs a run keeps, training and evaluation, side by side."""

    def __init__(self) -> None:
        self.training = MetricsLog(TRAINING)
        self.evaluation = MetricsLog(EVALUATION)

    def log(self, kind: str) -> MetricsLog:
        if kind == TRAINING:
            return self.training
        if kind == EVALUATION:
            return self.evaluation
        raise MetricsError(f"unknown metric kind {kind!r}")

    def to_csv(self, directory: str | Path) -> tuple[Path, Path]:
        """Write both logs next to each other and return the two paths."""
        base = Path(directory)
        return (
            self.training.to_csv(base / "training_metrics.csv"),
            self.evaluation.to_csv(base / "evaluation_metrics.csv"),
        )
