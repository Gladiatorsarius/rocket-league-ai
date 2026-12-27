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
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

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
from rocket_league_ai.observer.policy import SnapshotError
from rocket_league_ai.observer.policy import SnapshotPolicy as ObserverSnapshotPolicy
from rocket_league_ai.observer.snapshot import CheckpointError, CheckpointMetadata, read_metadata
from rocket_league_ai.observer.snapshot import resolve_checkpoint as resolve_checkpoint_metadata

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


class CheckpointIncompatible(CheckpointError, SnapshotError):
    """A checkpoint cannot be played by this adapter.

    It subclasses the observer's checkpoint and snapshot errors, so a caller that
    catches either of those also catches this one: there is one reader and one set
    of error types for the whole project.
    """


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
class LoadedSnapshot:
    """A snapshot rebuilt as a network, ready to act.

    The reading, the metadata validation and the policy come from
    ``rocket_league_ai.observer``; this only adds what RLBot needs - the adapter's
    spaces and an integer action index.
    """

    metadata: CheckpointMetadata
    policy: ObserverSnapshotPolicy
    spaces: AdapterSpaces

    @property
    def id(self) -> str:
        return self.metadata.id

    def act(self, observation: np.ndarray) -> int:
        """The action index the snapshot chooses for one observation."""
        action = np.asarray(self.policy.act(observation)).reshape(-1)
        if action.shape[0] < 1:
            raise DimensionMismatch("the snapshot produced no action")
        return int(action[0])


def resolve_checkpoint(checkpoints_dir: Path, checkpoint_id: str | None = None) -> Path:
    """The published checkpoint directory to play.

    The resolution rules (LATEST, never a publication in progress, no paths as
    ids) live in ``observer.snapshot``; this returns the directory the RLBot lane
    needs and reports failures as :class:`CheckpointIncompatible`.
    """
    try:
        return resolve_checkpoint_metadata(checkpoints_dir, checkpoint_id).directory
    except (CheckpointError, SnapshotError) as exc:
        raise CheckpointIncompatible(str(exc)) from exc


def load_snapshot(
    checkpoint_dir: Path, config: ExperimentConfig, expected: AdapterSpaces | None = None
) -> LoadedSnapshot:
    """Build the network a checkpoint describes and load its inference weights."""
    spaces = expected if expected is not None else spaces_for(config.environment)
    try:
        metadata = read_metadata(checkpoint_dir)
    except CheckpointError as exc:
        raise CheckpointIncompatible(str(exc)) from exc
    if metadata.obs_dim is None or metadata.action_dim is None:
        raise CheckpointIncompatible(
            f"checkpoint {metadata.id} does not record the dimensions it was trained for. {ARCHITECTURE_SHAPE}"
        )
    if metadata.obs_dim != spaces.obs_dim or metadata.action_dim != spaces.action_dim:
        raise CheckpointIncompatible(
            f"checkpoint {metadata.id} was trained for obs {metadata.obs_dim} / action {metadata.action_dim}, "
            f"the adapter's spaces are {spaces.describe()}. The environment configuration the checkpoint was "
            "trained with is the one this experiment has to use"
        )
    if metadata.action_space is not None and metadata.action_space != spaces.action_space_type:
        raise CheckpointIncompatible(
            f"checkpoint {metadata.id} was trained for a {metadata.action_space} action space, "
            f"the adapter maps {spaces.action_space_type}"
        )
    # The checkpoint names the actor it was trained with; play that one.
    actor = metadata.actor
    if actor is not None and actor != config.networks.actor:
        config = replace(config, networks=replace(config.networks, actor=actor))
    try:
        policy = ObserverSnapshotPolicy.from_snapshot(config, metadata, spaces)
    except (SnapshotError, CheckpointError) as exc:
        # Keep this lane's wording for the one failure its own docs describe.
        raise CheckpointIncompatible(str(exc).replace("does not fit the actor", "do not fit the actor")) from exc
    return LoadedSnapshot(metadata=metadata, policy=policy, spaces=spaces)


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


#: The bot configuration this project ships, relative to the repository root.
BOT_CONFIG_PATH = Path("bot") / "rlbot.toml"


def bot_config_check(bot_config: str | Path | None = None) -> Diagnostic:
    """Parse the shipped bot config with RLBot's own loader, or say why it cannot."""
    path = Path(bot_config) if bot_config is not None else Path.cwd() / BOT_CONFIG_PATH
    if not path.is_file():
        return Diagnostic(
            name="bot config",
            ok=False,
            message=f"{path} does not exist",
            hint="the bot config is bot/rlbot.toml in the project",
        )
    try:
        from rlbot.parsing.bot_config_bundle import get_bot_config_bundle
    except ImportError as exc:
        # RLBot's loader imports pkg_resources, which newer setuptools no longer ships.
        return Diagnostic(
            name="bot config",
            ok=False,
            message=f"RLBot's config loader could not be imported: {exc}",
            hint="install setuptools<81 so RLBot's loader finds pkg_resources, then refresh",
        )
    try:
        bundle = get_bot_config_bundle(str(path))
    except Exception as exc:  # RLBot raises its own errors for a malformed config
        return Diagnostic(
            name="bot config",
            ok=False,
            message=f"{path} does not load: {exc}",
            hint="fix the [Locations] section: name, python_file and looks_config are required",
        )
    return Diagnostic(
        name="bot config",
        ok=True,
        message=f"{path.name} loads: {bundle.name}, python_file {Path(bundle.python_file).name}",
    )


def diagnose(
    config: ExperimentConfig | None = None,
    experiment_dir: str | Path | None = None,
    policy: SnapshotPolicy | None = None,
) -> tuple[Diagnostic, ...]:
    """The checks worth running before a match: RLBot, the checkpoint, the spaces."""
    checks: list[Diagnostic] = []
    checks.append(bot_config_check())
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
