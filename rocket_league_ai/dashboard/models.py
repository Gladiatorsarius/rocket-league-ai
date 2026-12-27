from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Protocol


class TrainingStatus(StrEnum):
    IDLE = "idle"
    STARTING = "starting"
    RUNNING = "running"
    PAUSING = "pausing"
    PAUSED = "paused"
    STOPPING = "stopping"
    COMPLETED = "completed"
    FAILED = "failed"


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class ProcessState(StrEnum):
    RUNNING = "running"
    STOPPED = "stopped"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


@dataclass(frozen=True)
class RewardComponent:
    name: str
    category: str
    weight: float
    enabled: bool
    contribution: float
    description: str = ""


@dataclass(frozen=True)
class NetworkSummary:
    role: str
    name: str
    module_path: str
    parameter_count: int
    observation_dimension: int
    output_dimension: int
    action_space: str
    compatible: bool
    notes: str = ""


@dataclass(frozen=True)
class CheckpointSummary:
    identifier: str
    experiment_name: str
    iteration: int
    environment_steps: int
    saved_at: datetime
    architecture: str
    path: str
    file_size_mb: float
    resumable: bool
    is_best: bool = False
    notes: str = ""


@dataclass(frozen=True)
class EvaluationSummary:
    checkpoint_id: str
    evaluated_at: datetime
    episodes: int
    win_rate: float
    goals_for: int
    goals_against: int
    average_reward: float

    @property
    def goal_difference(self) -> int:
        return self.goals_for - self.goals_against


@dataclass(frozen=True)
class ResourceUsage:
    #: Absent when nothing measured them; a panel says so rather than showing zero.
    cpu_percent: float | None = None
    ram_used_gb: float | None = None
    ram_total_gb: float | None = None
    gpu_percent: float | None = None
    vram_used_gb: float | None = None
    vram_total_gb: float | None = None

    @property
    def ram_percent(self) -> float | None:
        if self.ram_used_gb is None or self.ram_total_gb is None or self.ram_total_gb <= 0:
            return None
        return self.ram_used_gb / self.ram_total_gb * 100.0

    @property
    def vram_percent(self) -> float | None:
        if self.vram_used_gb is None or self.vram_total_gb is None or self.vram_total_gb <= 0:
            return None
        return self.vram_used_gb / self.vram_total_gb * 100.0


@dataclass(frozen=True)
class ProcessInfo:
    role: str
    state: ProcessState
    pid: int | None = None
    detail: str = ""


@dataclass(frozen=True)
class DashboardEvent:
    timestamp: datetime
    severity: Severity
    source: str
    message: str
    #: True when the row comes from the demo template instead of a live process.
    is_demo: bool = False


@dataclass(frozen=True)
class RewardPoint:
    iteration: int
    average_reward: float


@dataclass(frozen=True)
class DashboardSnapshot:
    experiment_name: str
    experiment_description: str
    training_status: TrainingStatus
    ppo_iteration: int
    target_iterations: int
    total_environment_steps: int
    total_episodes: int
    elapsed_seconds: float
    eta_seconds: float | None
    steps_per_second: float
    parallel_environments: int
    #: Absent until a run has measured one; never a stand-in zero.
    average_training_reward: float | None
    reward_history: tuple[RewardPoint, ...]
    latest_checkpoint: CheckpointSummary | None
    best_checkpoint: CheckpointSummary | None
    latest_evaluation: EvaluationSummary | None
    best_evaluation: EvaluationSummary | None
    resources: ResourceUsage
    training_process: ProcessInfo
    observer_process: ProcessInfo
    recent_events: tuple[DashboardEvent, ...]
    reward_configuration: str
    rewards: tuple[RewardComponent, ...]
    networks: tuple[NetworkSummary, ...]
    latest_log_path: str
    is_demo: bool = False
    #: Panels nothing measures yet. They say so instead of showing a stand-in value.
    unimplemented_sections: tuple[str, ...] = ()


class SourceNotReady(RuntimeError):
    """Raised while a live source has not produced its first snapshot yet."""


class DashboardDataSource(Protocol):
    """Everything the GUI is allowed to assume about a dashboard source."""

    #: True when the source produces new snapshots that the GUI should poll for.
    live_updates: bool

    #: Commands the source can actually execute; controls outside it stay disabled.
    supported_commands: frozenset[str]

    def snapshot(self) -> DashboardSnapshot:
        ...
