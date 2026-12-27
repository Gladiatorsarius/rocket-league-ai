"""Test-only stand-ins for RLBot game tick packets.

They mimic the attribute layout of rlbot's GameTickPacket closely enough for the
adapter to read them, so the adapter's mapping can be tested without RLBot and
without a running game.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Vector3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


@dataclass
class Rotator:
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0


@dataclass
class Physics:
    location: Vector3 = field(default_factory=Vector3)
    rotation: Rotator = field(default_factory=Rotator)
    velocity: Vector3 = field(default_factory=Vector3)
    angular_velocity: Vector3 = field(default_factory=Vector3)


@dataclass
class CarInfo:
    physics: Physics = field(default_factory=Physics)
    team: int = 0
    boost: int = 33
    has_wheel_contact: bool = True
    is_super_sonic: bool = False
    jumped: bool = False
    double_jumped: bool = False
    is_demolished: bool = False


@dataclass
class BallInfo:
    physics: Physics = field(default_factory=Physics)


@dataclass
class BoostPadState:
    is_active: bool = True
    timer: float = 0.0


@dataclass
class BoostPadLocation:
    location: Vector3 = field(default_factory=Vector3)


@dataclass
class GameInfo:
    frame_num: int = 0
    seconds_elapsed: float = 0.0


@dataclass
class FakePacket:
    """A packet shaped like rlbot's GameTickPacket, with only the fields used."""

    game_cars: list[CarInfo] = field(default_factory=list)
    game_ball: BallInfo = field(default_factory=BallInfo)
    game_boosts: list[BoostPadState] = field(default_factory=list)
    game_info: GameInfo = field(default_factory=GameInfo)

    @property
    def num_cars(self) -> int:
        return len(self.game_cars)

    @property
    def num_boost(self) -> int:
        return len(self.game_boosts)


@dataclass
class FakeFieldInfo:
    boost_pads: list[BoostPadLocation] = field(default_factory=list)

    @property
    def num_boosts(self) -> int:
        return len(self.boost_pads)


def car(
    team: int = 0,
    position: tuple[float, float, float] = (0.0, 0.0, 17.0),
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw_degrees: float = 0.0,
    boost: int = 33,
    on_ground: bool = True,
) -> CarInfo:
    return CarInfo(
        physics=Physics(
            location=Vector3(*position),
            rotation=Rotator(0.0, yaw_degrees, 0.0),
            velocity=Vector3(*velocity),
        ),
        team=team,
        boost=boost,
        has_wheel_contact=on_ground,
    )


def packet(
    cars: list[CarInfo] | None = None,
    ball_position: tuple[float, float, float] = (0.0, 0.0, 93.0),
    pads: list[BoostPadState] | None = None,
) -> FakePacket:
    return FakePacket(
        game_cars=list(cars if cars is not None else [car(team=0)]),
        game_ball=BallInfo(physics=Physics(location=Vector3(*ball_position))),
        game_boosts=list(pads if pads is not None else [BoostPadState() for _ in range(34)]),
    )


def field_info_in_standard_order() -> FakeFieldInfo:
    """A field info packet whose pads are in the standard order."""
    from rlgym.rocket_league.common_values import BOOST_LOCATIONS

    return FakeFieldInfo(boost_pads=[BoostPadLocation(location=Vector3(*location)) for location in BOOST_LOCATIONS])


def field_info_reversed() -> FakeFieldInfo:
    """A field info packet in reverse order, to prove pads are matched by position."""
    standard = field_info_in_standard_order()
    return FakeFieldInfo(boost_pads=list(reversed(standard.boost_pads)))


def uniform_observation(size: int) -> np.ndarray:
    return np.linspace(-0.5, 0.5, size, dtype=np.float32)
