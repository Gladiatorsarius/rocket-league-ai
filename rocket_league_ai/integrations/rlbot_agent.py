"""An RLBot agent that plays a published checkpoint snapshot.

The agent loads `snapshot.pt` from a published checkpoint directory, rebuilds the
actor through the network registry, and maps each game tick through
`rlbot_adapter`. It never trains, never writes a checkpoint and never touches the
RocketSim training path: the snapshot it reads is inference-only and the only
thing it shares with training is the observation and action definition.

RLBot is imported lazily. Without it the module still imports, so the diagnostics
can say what is missing instead of failing with an ImportError.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rocket_league_ai.ai.registry import NetworkEntry, build_network, discover_networks
from rocket_league_ai.config.io import ConfigError, load_config
from rocket_league_ai.config.models import ExperimentConfig
from rocket_league_ai.integrations.rlbot_adapter import (
    AdapterError,
    AdapterSpaces,
    ControllerCommand,
    DimensionMismatch,
    PacketObserver,
    controller_for,
    spaces_for,
)

MINIMUM_RLBOT = (1, 68, 0)
EXCLUSIVE_MAXIMUM_RLBOT = (2, 0, 0)

ARCHITECTURE_SHAPE = (
    'architecture must be an object with "actor" (the registry key of build_actor), '
    '"obs_dim" and "action_dim", for example '
    '{"actor": "networks:build_actor", "critic": "networks:build_critic", "obs_dim": 92, "action_dim": 90}'
)


class RLBotUnavailable(RuntimeError):
    """The rlbot package is not installed."""


class RLBotVersionMismatch(RuntimeError):
    """rlbot is installed but not the version or API this agent is written against."""


class CheckpointIncompatible(RuntimeError):
    """A checkpoint cannot be played by this adapter."""


@dataclass(frozen=True)
class RLBotStatus:
    available: bool
    version: str | None
    problem: str | None = None
    hint: str | None = None

    def describe(self) -> str:
        if not self.available:
            return f"RLBot unavailable: {self.problem}. {self.hint or ''}".strip()
        if self.problem:
            return f"RLBot {self.version}: {self.problem}. {self.hint or ''}".strip()
        return f"RLBot {self.version}"


@dataclass(frozen=True)
class Diagnostic:
    """One check the agent can make before a match starts."""

    name: str
    ok: bool
    message: str
    hint: str = ""

    def describe(self) -> str:
        text = f"{self.name}: {'ok' if self.ok else 'failed'} - {self.message}"
        return f"{text} ({self.hint})" if self.hint else text


def _version_tuple(raw: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in raw.split("."):
        digits = "".join(character for character in piece if character.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def rlbot_status() -> RLBotStatus:
    """Whether RLBot is installed, at a version this agent can drive."""
    try:
        spec = importlib.util.find_spec("rlbot")
    except (ImportError, ValueError):  # a half-imported or blocked module
        spec = None
    if spec is None:
        return RLBotStatus(
            available=False,
            version=None,
            problem="the rlbot package is not installed",
            hint="install the project environment with `uv sync`, or `uv add rlbot`",
        )
    try:
        raw_version = importlib.metadata.version("rlbot")
    except importlib.metadata.PackageNotFoundError:
        return RLBotStatus(
            available=False,
            version=None,
            problem="rlbot is importable but has no installed package metadata",
            hint="reinstall it with `uv sync --reinstall-package rlbot`",
        )
    version = _version_tuple(raw_version)
    if version < MINIMUM_RLBOT:
        return RLBotStatus(
            available=True,
            version=raw_version,
            problem=(
                f"rlbot {raw_version} is older than the {'.'.join(map(str, MINIMUM_RLBOT))} "
                "this agent is written against"
            ),
            hint="install the pinned version with `uv sync`",
        )
    if version >= EXCLUSIVE_MAXIMUM_RLBOT:
        return RLBotStatus(
            available=True,
            version=raw_version,
            problem=f"rlbot {raw_version} is a major version this agent has not been checked against",
            hint="pin rlbot below 2.0, the version the project's lock file uses",
        )
    try:
        from rlbot.agents import base_agent
    except Exception as exc:  # a broken install, reported instead of raised
        return RLBotStatus(
            available=False,
            version=raw_version,
            problem=f"rlbot imports but its agent module does not: {exc}",
            hint="reinstall it with `uv sync --reinstall-package rlbot`",
        )
    missing = [name for name in ("BaseAgent", "SimpleControllerState") if not hasattr(base_agent, name)]
    if missing:
        return RLBotStatus(
            available=True,
            version=raw_version,
            problem=f"the installed rlbot has no {', '.join(missing)} in rlbot.agents.base_agent",
            hint="the agent API changed; install rlbot below 2.0",
        )
    return RLBotStatus(available=True, version=raw_version)


def require_rlbot() -> dict[str, Any]:
    """The rlbot pieces the agent needs, or a clear error saying what is wrong."""
    status = rlbot_status()
    if not status.available:
        raise RLBotUnavailable(status.describe())
    if status.problem:
        raise RLBotVersionMismatch(status.describe())
    from rlbot.agents.base_agent import BaseAgent, SimpleControllerState

    return {"BaseAgent": BaseAgent, "SimpleControllerState": SimpleControllerState}


@dataclass(frozen=True)
class Architecture:
    """What a snapshot was trained as, as far as the adapter needs to know."""

    actor: str
    obs_dim: int
    action_dim: int
    action_space: str = "discrete"

    @classmethod
    def from_metadata(cls, raw: Any, path: Path) -> Architecture:
        if isinstance(raw, str):
            raise CheckpointIncompatible(
                f"{path}: architecture names only {raw!r}, which does not say what observation and action "
                f"dimensions it was trained for. {ARCHITECTURE_SHAPE}"
            )
        if not isinstance(raw, dict):
            raise CheckpointIncompatible(
                f"{path}: architecture is {type(raw).__name__}, not an object. {ARCHITECTURE_SHAPE}"
            )
        missing = [key for key in ("actor", "obs_dim", "action_dim") if key not in raw]
        if missing:
            raise CheckpointIncompatible(f"{path}: architecture is missing {', '.join(missing)}. {ARCHITECTURE_SHAPE}")
        actor = raw["actor"]
        if not isinstance(actor, str) or not actor.strip():
            raise CheckpointIncompatible(
                f"{path}: architecture.actor must be the registry key of build_actor. {ARCHITECTURE_SHAPE}"
            )
        for key in ("obs_dim", "action_dim"):
            value = raw[key]
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise CheckpointIncompatible(
                    f"{path}: architecture.{key} must be a positive integer, not {value!r}"
                )
        action_space = str(raw.get("action_space", "discrete"))
        return Architecture(
            actor=actor,
            obs_dim=int(raw["obs_dim"]),
            action_dim=int(raw["action_dim"]),
            action_space=action_space,
        )


@dataclass(frozen=True)
class SnapshotMetadata:
    """The validated contents of a checkpoint's metadata.json."""

    id: str
    path: Path
    architecture: Architecture
    iteration: int | None = None
    experiment: str | None = None

    @classmethod
    def read(cls, checkpoint_dir: Path) -> SnapshotMetadata:
        import json

        metadata_path = checkpoint_dir / "metadata.json"
        if not checkpoint_dir.is_dir():
            raise CheckpointIncompatible(f"checkpoint directory {checkpoint_dir} does not exist")
        if not metadata_path.is_file():
            raise CheckpointIncompatible(f"checkpoint {checkpoint_dir.name} has no metadata.json")
        try:
            raw = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CheckpointIncompatible(f"cannot read {metadata_path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise CheckpointIncompatible(f"{metadata_path} does not contain an object")
        identifier = raw.get("id")
        if not isinstance(identifier, str) or not identifier:
            raise CheckpointIncompatible(f"{metadata_path} has no checkpoint id")
        if identifier != checkpoint_dir.name:
            raise CheckpointIncompatible(
                f"{metadata_path} says id {identifier!r} but it sits in {checkpoint_dir.name!r}; "
                "the checkpoint directory was moved or renamed"
            )
        iteration = raw.get("iteration")
        experiment = raw.get("experiment")
        return SnapshotMetadata(
            id=identifier,
            path=checkpoint_dir,
            architecture=Architecture.from_metadata(raw.get("architecture"), metadata_path),
            iteration=int(iteration) if isinstance(iteration, int) and not isinstance(iteration, bool) else None,
            experiment=experiment if isinstance(experiment, str) else None,
        )


def resolve_checkpoint(checkpoints_dir: Path, checkpoint_id: str | None = None) -> Path:
    """The published checkpoint directory to play.

    No id means the newest published one, from LATEST. A publication in progress
    lives in a .tmp- directory and is never read.
    """
    if checkpoint_id and checkpoint_id != "LATEST":
        candidate = checkpoints_dir / checkpoint_id
        if not candidate.is_dir():
            raise CheckpointIncompatible(f"checkpoint {checkpoint_id!r} is not in {checkpoints_dir}")
        return candidate
    latest = checkpoints_dir / "LATEST"
    if not latest.is_file():
        raise CheckpointIncompatible(
            f"{checkpoints_dir} has no LATEST file, so no checkpoint has been published yet"
        )
    try:
        identifier = latest.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise CheckpointIncompatible(f"cannot read {latest}: {exc}") from exc
    if not identifier:
        raise CheckpointIncompatible(f"{latest} is empty")
    if identifier.startswith(".tmp-"):
        raise CheckpointIncompatible(f"{latest} points at the unpublished {identifier!r}")
    candidate = checkpoints_dir / identifier
    if not candidate.is_dir():
        raise CheckpointIncompatible(f"{latest} points at {identifier!r}, which is not a directory")
    return candidate


def _state_dict(path: Path) -> dict[str, Any]:
    import torch

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointIncompatible(
            f"cannot load {path}: {exc}. snapshot.pt must hold a state dict of tensors, not a pickled module"
        ) from exc
    if isinstance(payload, dict) and "actor" in payload and isinstance(payload["actor"], dict):
        payload = payload["actor"]
    if not isinstance(payload, dict) or not payload:
        raise CheckpointIncompatible(f"{path} does not contain a state dict")
    if not all(isinstance(value, torch.Tensor) for value in payload.values()):
        raise CheckpointIncompatible(f"{path} contains something other than tensors, so it is not a state dict")
    return payload


def _find_actor(config: ExperimentConfig, key: str) -> NetworkEntry:
    entries = discover_networks(config.networks.search_paths)
    actors = [entry for entry in entries if entry.role == "actor"]
    for entry in actors:
        if entry.key == key:
            return entry
    available = ", ".join(entry.key for entry in actors) or "none"
    raise CheckpointIncompatible(
        f"the snapshot was trained with actor {key!r}, which is not in the network search paths "
        f"{list(config.networks.search_paths)}; registered actors: {available}. "
        "Point networks.search_paths at the directory holding the implementation the checkpoint names"
    )


@dataclass(frozen=True)
class LoadedSnapshot:
    """A snapshot rebuilt as a network, ready to act."""

    metadata: SnapshotMetadata
    network: Any
    spaces: AdapterSpaces

    @property
    def id(self) -> str:
        return self.metadata.id

    def act(self, observation: np.ndarray) -> int:
        """The action index the snapshot chooses for one observation."""
        import torch

        with torch.no_grad():
            tensor = torch.as_tensor(np.asarray(observation, dtype=np.float32)).reshape(1, -1)
            output = self.network(tensor)
            values = np.asarray(output).reshape(-1)
        if values.shape[0] != self.spaces.action_dim:
            raise DimensionMismatch(
                f"the snapshot produced {values.shape[0]} action values but its action space has "
                f"{self.spaces.action_dim}"
            )
        return int(np.argmax(values))


def load_snapshot(
    checkpoint_dir: Path, config: ExperimentConfig, expected: AdapterSpaces | None = None
) -> LoadedSnapshot:
    """Build the network a checkpoint describes and load its inference weights."""
    spaces = expected if expected is not None else spaces_for(config.environment)
    metadata = SnapshotMetadata.read(checkpoint_dir)
    architecture = metadata.architecture
    if architecture.action_space != spaces.action_space_type:
        raise CheckpointIncompatible(
            f"checkpoint {metadata.id} was trained for a {architecture.action_space} action space, "
            f"the adapter maps {spaces.action_space_type}"
        )
    if architecture.obs_dim != spaces.obs_dim or architecture.action_dim != spaces.action_dim:
        raise CheckpointIncompatible(
            f"checkpoint {metadata.id} was trained for obs {architecture.obs_dim} / "
            f"action {architecture.action_dim}, "
            f"the adapter's spaces are {spaces.describe()}. The environment configuration the checkpoint was "
            "trained with is the one this experiment has to use"
        )
    snapshot_path = checkpoint_dir / "snapshot.pt"
    if not snapshot_path.is_file():
        raise CheckpointIncompatible(f"checkpoint {metadata.id} has no snapshot.pt")
    entry = _find_actor(config, architecture.actor)
    network = build_network(entry, architecture.obs_dim, architecture.action_dim)
    state = _state_dict(snapshot_path)
    try:
        network.load_state_dict(state, strict=True)
    except Exception as exc:
        raise CheckpointIncompatible(
            f"the weights in {snapshot_path} do not fit the actor {architecture.actor!r} built for "
            f"obs {architecture.obs_dim} / action {architecture.action_dim}: {exc}"
        ) from exc
    network.eval()
    return LoadedSnapshot(metadata=metadata, network=network, spaces=spaces)


class SnapshotPolicy:
    """Loads a snapshot, reloads when a newer one is published, and plays it.

    A load failure never fabricates play: the policy reports the reason and sends
    a neutral command, keeping the last good snapshot if it had one.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        experiment_dir: str | Path,
        poll_seconds: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.experiment_dir = Path(experiment_dir)
        self.checkpoints_dir = self.experiment_dir / config.checkpoints.directory
        self.poll_seconds = poll_seconds
        self._clock = clock
        self._last_check = 0.0
        self._reload_requested = False
        self.observer = PacketObserver(config.environment)
        self.spaces = self.observer.spaces
        self.loaded: LoadedSnapshot | None = None
        self.error: str | None = None

    @property
    def loaded_id(self) -> str | None:
        return self.loaded.id if self.loaded is not None else None

    def checkpoint_dir(self) -> Path:
        return resolve_checkpoint(self.checkpoints_dir, self.config.rlbot.checkpoint)

    def load(self) -> bool:
        """Load the checkpoint the configuration selects. Returns whether it worked."""
        try:
            snapshot = load_snapshot(self.checkpoint_dir(), self.config, self.spaces)
        except (CheckpointIncompatible, DimensionMismatch) as exc:
            self.error = str(exc)
            return False
        self.loaded = snapshot
        self.error = None
        return True

    def request_reload(self) -> None:
        self._reload_requested = True

    def maybe_reload(self, now: float | None = None) -> bool:
        """Reload when asked to, or when LATEST points at a newer checkpoint."""
        current = self._clock() if now is None else now
        if not self._reload_requested and current - self._last_check < self.poll_seconds:
            return False
        self._last_check = current
        self._reload_requested = False
        try:
            newest = self.checkpoint_dir().name
        except CheckpointIncompatible as exc:
            self.error = str(exc)
            return False
        if newest == self.loaded_id:
            return False
        return self.load()

    def act(self, packet: Any, index: int) -> ControllerCommand:
        if self.loaded is None:
            return ControllerCommand.neutral()
        observation = self.observer.observe(packet, index)
        return controller_for(self.loaded.act(observation))


def placement_warning(config: ExperimentConfig, packet: Any, index: int) -> str | None:
    """Whether the bot sits where the configuration says it should."""
    if not 0 <= index < int(packet.num_cars):
        return f"this agent was given car index {index}, but the packet has {int(packet.num_cars)} cars"
    team = int(packet.game_cars[index].team)
    slot = sum(1 for position in range(index) if int(packet.game_cars[position].team) == team)
    if team != config.rlbot.team or slot != config.rlbot.slot:
        return (
            f"the experiment config expects team {config.rlbot.team} slot {config.rlbot.slot}, "
            f"but this bot is team {team} slot {slot}; playing where the game put it"
        )
    return None


def diagnose(
    config: ExperimentConfig | None = None,
    experiment_dir: str | Path | None = None,
    policy: SnapshotPolicy | None = None,
) -> tuple[Diagnostic, ...]:
    """The checks worth running before a match: RLBot, the checkpoint, the spaces."""
    checks: list[Diagnostic] = []
    status = rlbot_status()
    checks.append(
        Diagnostic(
            name="rlbot",
            ok=status.available and not status.problem,
            message=status.describe(),
            hint="run `uv sync` in the project to install the pinned rlbot",
        )
    )
    if config is None or experiment_dir is None:
        return tuple(checks)
    policy = policy if policy is not None else SnapshotPolicy(config, experiment_dir)
    try:
        checkpoint = policy.checkpoint_dir()
    except CheckpointIncompatible as exc:
        checks.append(
            Diagnostic(name="checkpoint", ok=False, message=str(exc), hint="train and publish a checkpoint first")
        )
        return tuple(checks)
    try:
        snapshot = load_snapshot(checkpoint, config, policy.spaces)
    except (CheckpointIncompatible, DimensionMismatch) as exc:
        checks.append(
            Diagnostic(
                name="checkpoint",
                ok=False,
                message=str(exc),
                hint="publish a snapshot trained for this configuration",
            )
        )
        return tuple(checks)
    checks.append(
        Diagnostic(
            name="checkpoint",
            ok=True,
            message=f"checkpoint {snapshot.id} loads: {snapshot.spaces.describe()}",
        )
    )
    checks.append(
        Diagnostic(
            name="observation",
            ok=True,
            message="; ".join(policy.observer.unavailable_features) or "every observation feature is available",
            hint="these features are not in an RLBot packet and are filled with documented defaults",
        )
    )
    return tuple(checks)


def build_agent_class() -> type:
    """The RLBot agent class, built against the installed rlbot."""
    rlbot = require_rlbot()
    base_agent: Any = rlbot["BaseAgent"]
    simple_controller_state: Any = rlbot["SimpleControllerState"]

    class SnapshotAgent(base_agent):
        """Plays the newest published snapshot of one experiment."""

        def __init__(self, name: str, team: int, index: int) -> None:
            super().__init__(name, team, index)
            self.config: ExperimentConfig | None = None
            self.config_path: str | None = None
            self.policy: SnapshotPolicy | None = None
            self.loaded_checkpoint: str | None = None
            self.startup_diagnostics: tuple[Diagnostic, ...] = ()
            self.startup_warnings: tuple[str, ...] = ()
            self._placement_checked = False
            self._start_attempted = False
            self._last_mapping_error: str | None = None

        @staticmethod
        def create_agent_configurations(config: Any) -> None:
            """Register the keys this bot reads, so RLBot parses them."""
            params = config.get_header("Bot Parameters")
            params.add_value(
                "experiment_config",
                str,
                default=None,
                description="Path to the experiment config.json this bot plays, relative to the bot config file",
            )

        def load_config(self, config_object_header: Any) -> None:
            # RLBot hands over the parsed [Bot Parameters] header, whose getpath
            # resolves a relative value against the bot config's own directory.
            self.config_path = config_object_header.getpath("experiment_config")

        def initialize_agent(self) -> None:
            self._start()

        def _start(self) -> None:
            self._start_attempted = True
            path = self.config_path or os.environ.get("RLAI_EXPERIMENT_CONFIG")
            if not path:
                self.logger.error(
                    "no experiment configuration: set experiment_config in the bot's [Bot Parameters] "
                    "or the RLAI_EXPERIMENT_CONFIG environment variable"
                )
                return
            try:
                self.config = load_config(path)
            except ConfigError as exc:
                self.logger.error(f"cannot read the experiment configuration {path}: {exc}")
                return
            try:
                self.policy = SnapshotPolicy(self.config, Path(path).parent)
            except AdapterError as exc:
                self.logger.error(f"cannot map observations for this configuration: {exc}")
                return
            self.startup_diagnostics = diagnose(self.config, Path(path).parent, self.policy)
            for diagnostic in self.startup_diagnostics:
                self.logger.info(diagnostic.describe())
            if not self.policy.load():
                self.logger.error(f"no snapshot loaded: {self.policy.error}")
                return
            self.loaded_checkpoint = self.policy.loaded_id
            self.logger.info(f"playing checkpoint {self.loaded_checkpoint}")
            self._bind_field_info()

        def _report_startup_warnings(self, game_tick_packet: Any) -> None:
            if self.config is None or self.policy is None:
                return
            warnings: list[str] = []
            placement = placement_warning(self.config, game_tick_packet, self.index)
            if placement:
                warnings.append(placement)
            warnings.extend(self.policy.observer.layout_warnings(game_tick_packet))
            self.startup_warnings = tuple(warnings)
            for warning in warnings:
                self.logger.warning(warning)

        def _bind_field_info(self) -> None:
            if self.policy is None:
                return
            try:
                unmatched = self.policy.observer.bind_field_info(self.get_field_info())
            except Exception as exc:  # standalone runs have no field info
                self.logger.warning(f"no field info, boost pad order unverified: {exc}")
                return
            if unmatched:
                self.logger.warning(f"{unmatched} boost pads did not match a standard position")

        def get_output(self, game_tick_packet: Any) -> Any:
            if self.policy is None and not self._start_attempted:
                self._start()
            if self.policy is None:
                return simple_controller_state()
            if self.policy.maybe_reload():
                if self.policy.loaded is not None:
                    self.loaded_checkpoint = self.policy.loaded_id
                    self.logger.info(f"reloaded checkpoint {self.loaded_checkpoint}")
                else:
                    self.logger.error(f"reload failed, keeping {self.loaded_checkpoint}: {self.policy.error}")
            if not self._placement_checked:
                self._placement_checked = True
                self._report_startup_warnings(game_tick_packet)
            try:
                command = self.policy.act(game_tick_packet, self.index)
            except AdapterError as exc:
                reason = str(exc)
                if reason != self._last_mapping_error:  # once per distinct reason, not per tick
                    self._last_mapping_error = reason
                    self.logger.error(f"cannot map this tick: {reason}")
                return simple_controller_state()
            return simple_controller_state(
                steer=command.steer,
                throttle=command.throttle,
                pitch=command.pitch,
                yaw=command.yaw,
                roll=command.roll,
                jump=command.jump,
                boost=command.boost,
                handbrake=command.handbrake,
            )

    return SnapshotAgent


def bot_module_class() -> type:
    """The class RLBot's launcher picks up from the module it is pointed at."""
    return build_agent_class()
