"""Mapping between RLBot game packets and the spaces a snapshot was trained on.

This module is the only place where the in-game protocol meets the model. It is
deliberately separate from the RocketSim training path: it builds no
environment, ticks no engine and writes no checkpoint. It reads a game tick
packet, produces the observation vector the configured observation builder
produces during training, and turns a discrete action index into controller
values.

The observation layout is not reimplemented here. It is the observation builder
from rlgym-rocket-league, called on a game state assembled from the packet, so
the vector cannot drift from the one the network was trained on. The action
table is the lookup table of the training action parser; a test checks it
against the library entry for entry.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any

import numpy as np

from rocket_league_ai.config.models import EnvironmentConfig
from rocket_league_ai.environment.factory import OBSERVATION_CARS_PER_TEAM

# The cooldown of the largest boost pad, used when a pad's timer is unknown.
MAX_PAD_TIMER = 10.0
# Two pads closer than this are the same pad. Positions are exact in both
# sources, so the tolerance only has to absorb float printing.
PAD_MATCH_TOLERANCE = 1.0


class AdapterError(RuntimeError):
    """The adapter cannot map what it was given."""


class DimensionMismatch(AdapterError):
    """An observation or an action does not have the size the snapshot expects."""


class ActionOutOfRange(AdapterError):
    """A discrete action index outside the action table."""


# Features the observation builder reads that an RLBot game tick packet does not
# carry. They are filled with the documented default instead of a guess, and
# reported by PacketObserver.unavailable_features so nobody has to discover the
# gap from a bad game.
MISSING_OBS_FEATURES = (
    "is_holding_jump (jump pressed this tick)",
    "is_jumping (jump currently held)",
    "has_flipped and is_flipping (flip state)",
    "air_time_since_jump (time since the jump ended)",
    "handbrake magnitude (every car, our own included)",
    "demo_respawn_timer (only is_demolished is known)",
    "is_boosting (every car, our own included)",
)


def _library_lookup_table() -> tuple[tuple[float, ...], ...]:
    """The training action parser's own lookup table, as rows of controller values.

    Row layout is (throttle, steer, pitch, yaw, roll, jump, boost, handbrake),
    the same order the training environment receives. The table is the library's,
    not a copy, so the two cannot disagree.
    """
    try:
        from rlgym.rocket_league.action_parsers import LookupTableAction
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise AdapterError(f"rlgym-rocket-league is not available: {exc}") from exc
    return tuple(tuple(float(value) for value in row) for row in LookupTableAction.make_lookup_table())


ACTION_TABLE = _library_lookup_table()
ACTION_DIM = len(ACTION_TABLE)


@dataclass(frozen=True)
class ControllerCommand:
    """What the agent sends to the game for one tick."""

    throttle: float = 0.0
    steer: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    jump: bool = False
    boost: bool = False
    handbrake: bool = False

    @classmethod
    def neutral(cls) -> ControllerCommand:
        return cls()


@dataclass(frozen=True)
class AdapterSpaces:
    """The observation and action sizes a snapshot has to have been trained for."""

    obs_dim: int
    action_dim: int
    action_space_type: str = "discrete"

    def describe(self) -> str:
        return f"obs {self.obs_dim}, action {self.action_dim} ({self.action_space_type})"


def controller_for(action_index: int) -> ControllerCommand:
    """Turn one discrete action index into controller values."""
    if not 0 <= action_index < ACTION_DIM:
        raise ActionOutOfRange(f"action index {action_index} is outside the {ACTION_DIM}-entry action table")
    throttle, steer, pitch, yaw, roll, jump, boost, handbrake = ACTION_TABLE[action_index]
    return ControllerCommand(
        throttle=float(throttle),
        steer=float(steer),
        pitch=float(pitch),
        yaw=float(yaw),
        roll=float(roll),
        jump=bool(jump),
        boost=bool(boost),
        handbrake=bool(handbrake),
    )


@functools.lru_cache(maxsize=1)
def _rlgym_api() -> dict[str, Any]:
    try:
        from rlgym.rocket_league.api import Car, GameConfig, GameState, PhysicsObject
        from rlgym.rocket_league.common_values import BOOST_LOCATIONS, FLIP_TORQUE_TIME
        from rlgym.rocket_league.obs_builders import DefaultObs
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise AdapterError(f"rlgym-rocket-league is not available: {exc}") from exc
    return {
        "Car": Car,
        "GameConfig": GameConfig,
        "GameState": GameState,
        "PhysicsObject": PhysicsObject,
        "BOOST_LOCATIONS": BOOST_LOCATIONS,
        "FLIP_TORQUE_TIME": FLIP_TORQUE_TIME,
        "DefaultObs": DefaultObs,
    }


def build_obs_builder(config: EnvironmentConfig) -> Any:
    """The observation builder the training environment uses for this config."""
    api = _rlgym_api()
    if config.obs_builder != "default_obs":
        raise AdapterError(f"the RLBot adapter only maps the default_obs layout, not {config.obs_builder!r}")
    return api["DefaultObs"](zero_padding=OBSERVATION_CARS_PER_TEAM)


def _empty_car(team: int, api: dict[str, Any]) -> Any:
    """A car with every field the observation builder reads set to a value."""
    car = api["Car"]()
    car.team_num = team
    car.hitbox_type = 0
    car.ball_touches = 0
    car.bump_victim_id = None
    car.demo_respawn_timer = 0.0
    car.wheels_with_contact = (True, True, True, True)
    car.supersonic_time = 0.0
    car.boost_amount = 0.0
    car.boost_active_time = 0.0
    car.handbrake = 0.0
    car.is_jumping = False
    car.has_jumped = False
    car.is_holding_jump = False
    car.jump_time = 0.0
    car.has_flipped = False
    car.has_double_jumped = False
    car.air_time_since_jump = 0.0
    car.flip_time = api["FLIP_TORQUE_TIME"]
    car.flip_torque = np.zeros(3, dtype=np.float32)
    car.is_autoflipping = False
    car.autoflip_timer = 0.0
    car.autoflip_direction = 1.0
    car.physics = api["PhysicsObject"]()
    car.physics.position = np.zeros(3, dtype=np.float32)
    car.physics.linear_velocity = np.zeros(3, dtype=np.float32)
    car.physics.angular_velocity = np.zeros(3, dtype=np.float32)
    car.physics.rotation_mtx = np.eye(3, dtype=np.float32)
    car._inverted_physics = None
    return car


def spaces_for(config: EnvironmentConfig) -> AdapterSpaces:
    """The spaces this configuration trains, read from the builder itself."""
    builder = build_obs_builder(config)
    api = _rlgym_api()
    opponents = config.team_size if config.spawn_opponents else 0
    state = api["GameState"]()
    state.tick_count = 0
    state.goal_scored = False
    state.config = api["GameConfig"]()
    car_count = config.team_size + opponents
    state.cars = {index: _empty_car(0 if index < config.team_size else 1, api) for index in range(car_count)}
    state.ball = api["PhysicsObject"]()
    state.ball.position = np.zeros(3, dtype=np.float32)
    state.ball.linear_velocity = np.zeros(3, dtype=np.float32)
    state.ball.angular_velocity = np.zeros(3, dtype=np.float32)
    state.ball.rotation_mtx = np.eye(3, dtype=np.float32)
    state._inverted_ball = None
    state.boost_pad_timers = np.zeros(len(api["BOOST_LOCATIONS"]), dtype=np.float32)
    state._inverted_boost_pad_timers = None
    observation = builder.build_obs([0], state, {})[0]
    return AdapterSpaces(obs_dim=int(np.asarray(observation).shape[-1]), action_dim=ACTION_DIM)


def _vector(x: Any) -> np.ndarray:
    return np.array([float(x.x), float(x.y), float(x.z)], dtype=np.float32)


def _rotation(rotator: Any) -> np.ndarray:
    """Pitch, yaw, roll in radians, the order rlgym builds a rotation matrix from."""
    return np.radians([float(rotator.pitch), float(rotator.yaw), float(rotator.roll)])


def _physics_object(physics: Any, api: dict[str, Any]) -> Any:
    """Convert an RLBot rigid body to the engine-free physics object rlgym uses.

    Rotation is read as pitch/yaw/roll degrees and turned into rlgym's rotation
    matrix. That the two conventions agree has not been checked against a real
    packet; docs/rlbot.md lists it as an assumption with a sanity step.
    """
    obj = api["PhysicsObject"]()
    obj.position = _vector(physics.location)
    obj.linear_velocity = _vector(physics.velocity)
    obj.angular_velocity = _vector(physics.angular_velocity)
    obj.euler_angles = _rotation(physics.rotation)
    return obj


def _boost_amount(raw: Any) -> float:
    """Boost as 0..100.

    The legacy packet carries an integer; a value above 100 can only be the
    0..255 scale older versions used, and is converted instead of trusted.
    """
    value = float(raw)
    if value > 100.0:
        value = value * 100.0 / 255.0
    return max(0.0, min(100.0, value))


def _car_from_info(info: Any, api: dict[str, Any]) -> Any:
    car = _empty_car(int(info.team), api)
    car.physics = _physics_object(info.physics, api)
    car.boost_amount = _boost_amount(info.boost)
    car.has_jumped = bool(getattr(info, "jumped", False))
    car.has_double_jumped = bool(getattr(info, "double_jumped", False))
    car.wheels_with_contact = (bool(info.has_wheel_contact),) * 4
    car.supersonic_time = 1.0 if bool(info.is_super_sonic) else 0.0
    return car


def _pad_timers(packet: Any, order: np.ndarray, api: dict[str, Any]) -> tuple[np.ndarray, int]:
    """Boost pad timers in the standard pad order, plus the number of unmatched pads."""
    locations = api["BOOST_LOCATIONS"]
    timers = np.full(len(locations), MAX_PAD_TIMER, dtype=np.float32)
    pads = list(packet.game_boosts)[: int(packet.num_boost)]
    unmatched = 0
    for packet_index, pad in enumerate(pads):
        if packet_index >= len(order):
            unmatched += 1
            continue
        timers[int(order[packet_index])] = float(pad.timer)
    if len(pads) < len(locations):
        unmatched += len(locations) - len(pads)
    return timers, unmatched


def identity_pad_order(count: int) -> np.ndarray:
    return np.arange(count, dtype=np.int64)


def pad_order_from_field_info(field_info: Any, api: dict[str, Any]) -> tuple[np.ndarray, int]:
    """Map each packet pad index onto the standard pad order by position.

    The game tick packet carries pad state without positions, so the order can
    only be established from the field info packet. Pads that match nothing keep
    their index and are counted, never guessed into another slot.
    """
    locations = np.asarray(api["BOOST_LOCATIONS"], dtype=np.float64)
    pads = list(field_info.boost_pads)[: int(field_info.num_boosts)]
    order = identity_pad_order(len(pads))
    unmatched = 0
    for packet_index, pad in enumerate(pads):
        distance = np.linalg.norm(locations - _vector(pad.location).astype(np.float64), axis=1)
        nearest = int(np.argmin(distance))
        if distance[nearest] <= PAD_MATCH_TOLERANCE:
            order[packet_index] = nearest
        else:
            unmatched += 1
    return order, unmatched


@dataclass(frozen=True)
class MappedPacket:
    """The state a packet describes, the cars in it, and the pads left unmatched."""

    state: Any
    car_ids: list[int]
    unmatched_pads: int


def game_state_from_packet(packet: Any, pad_order: np.ndarray | None = None) -> MappedPacket:
    """Assemble the training-side game state a game tick packet describes.

    The car ids are the packet car indices. The pad order is the packet's own
    order unless the field info packet has established it.
    """
    api = _rlgym_api()
    count = int(packet.num_cars)
    order = identity_pad_order(len(api["BOOST_LOCATIONS"])) if pad_order is None else pad_order
    state = api["GameState"]()
    state.tick_count = int(getattr(packet.game_info, "frame_num", 0))
    state.goal_scored = False
    state.config = api["GameConfig"]()
    state.cars = {index: _car_from_info(packet.game_cars[index], api) for index in range(count)}
    state.ball = _physics_object(packet.game_ball.physics, api)
    state._inverted_ball = None
    state.boost_pad_timers, unmatched = _pad_timers(packet, order, api)
    state._inverted_boost_pad_timers = None
    return MappedPacket(state=state, car_ids=sorted(state.cars), unmatched_pads=unmatched)


class PacketObserver:
    """Turns game tick packets into the observation vector a snapshot expects."""

    def __init__(self, config: EnvironmentConfig, spaces: AdapterSpaces | None = None) -> None:
        self.config = config
        self.spaces = spaces if spaces is not None else spaces_for(config)
        self._builder = build_obs_builder(config)
        self._pad_order: np.ndarray | None = None
        self._pad_order_verified = False
        self._unmatched_pads = 0

    @property
    def unavailable_features(self) -> tuple[str, ...]:
        return MISSING_OBS_FEATURES

    @property
    def pad_order_verified(self) -> bool:
        return self._pad_order_verified

    @property
    def unmatched_pads(self) -> int:
        return self._unmatched_pads

    def bind_field_info(self, field_info: Any) -> int:
        """Establish the boost pad order from the field info packet."""
        api = _rlgym_api()
        order, unmatched = pad_order_from_field_info(field_info, api)
        self._pad_order = order
        self._pad_order_verified = unmatched == 0
        self._unmatched_pads = unmatched
        return unmatched

    def layout_warnings(self, packet: Any) -> tuple[str, ...]:
        """Where the packet's shape disagrees with the configuration it is read as."""
        warnings: list[str] = []
        opponents = self.config.team_size if self.config.spawn_opponents else 0
        expected = self.config.team_size + opponents
        if int(packet.num_cars) != expected:
            warnings.append(
                f"the match has {int(packet.num_cars)} cars but the configuration describes {expected} "
                f"(team_size {self.config.team_size}, spawn_opponents {self.config.spawn_opponents})"
            )
        if not self.config.spawn_opponents:
            warnings.append(
                "spawn_opponents is off, so the opponent slots were always zeros during training; "
                "train with spawn_opponents on before playing against a real opponent"
            )
        if not self._pad_order_verified:
            warnings.append(
                "the boost pad order has not been checked against the field info packet; pad timers may be "
                "in the wrong slots"
            )
        return tuple(warnings)

    def observe(self, packet: Any, index: int) -> np.ndarray:
        """The observation for one car, checked against the snapshot's size."""
        mapped = game_state_from_packet(packet, self._pad_order)
        state, cars = mapped.state, mapped.car_ids
        self._unmatched_pads = mapped.unmatched_pads
        if index not in cars:
            raise AdapterError(f"car index {index} is not in the packet, which has {len(cars)} cars")
        observation = np.asarray(self._builder.build_obs([index], state, {})[index], dtype=np.float32)
        if observation.shape[-1] != self.spaces.obs_dim:
            raise DimensionMismatch(
                f"the match produced a {observation.shape[-1]}-dimension observation but the snapshot expects "
                f"{self.spaces.obs_dim}: the configuration is team_size {self.config.team_size} with "
                f"spawn_opponents {self.config.spawn_opponents}, and the packet has {int(packet.num_cars)} cars. "
                "Train for the layout you play in, or change environment.team_size and environment.spawn_opponents"
            )
        if not np.all(np.isfinite(observation)):
            raise AdapterError(
                "the observation contains a value that is not finite; the packet has a position, velocity or "
                "rotation the game would not produce"
            )
        return observation
