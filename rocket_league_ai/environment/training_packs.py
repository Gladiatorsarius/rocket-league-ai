"""Training packs: the start of an episode, written down.

An episode has to start somewhere. Without packs every episode starts at a
kickoff: the same ball in the middle and the same spawn points. That is one
situation out of the many a bot has to learn, and the ones that are hard - a ball
rolling away from you, a ball in the air, an open goal - never come up at all.

A training pack is one starting setup: where the ball is, how fast it moves,
where your car starts, how many teammates and opponents there are, where they
start, and how often the pack comes up. Every episode picks one pack by weight,
so a run mixes the setups the packs describe.

The packs themselves live in ``rocket_league_ai/environment/packs.py``, which is
the owner's file. This module only reads, checks and applies them.
"""

from __future__ import annotations

import importlib.util
import math
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

#: Where the ball rests on the ground. The library's own constant, repeated so
#: this module needs no rlgym import; a test compares the two.
BALL_RESTING_HEIGHT = 93.15
#: How many cars one team can have. Every observation is sized for this many, so
#: a pack can field fewer without changing the network's input.
MAX_TEAM_SIZE = 3

Vector = tuple[float, float, float]


class PackError(ValueError):
    """The packs a run would start from cannot be used."""


@dataclass(frozen=True)
class TrainingPack:
    """One starting setup, and how often it comes up.

    Positions are ``(x, y, z)`` in Rocket League units. Blue defends the goal at
    negative ``y``, so a ball moving towards positive ``y`` is moving towards the
    orange goal. Every car starts facing the ball.
    """

    name: str
    #: How often this pack comes up, relative to the others. 1 is normal.
    weight: float = 1.0
    #: Where your car starts.
    car: Vector = (-2048.0, -2560.0, 17.0)
    #: Where your teammates start, one position per car. Empty means you play alone.
    teammates: tuple[Vector, ...] = ()
    #: Where the other team's cars start. Empty means an empty field.
    opponents: tuple[Vector, ...] = ((2048.0, 2560.0, 17.0),)
    #: Where the ball starts.
    ball: Vector = (0.0, 0.0, BALL_RESTING_HEIGHT)
    #: How fast the ball moves at the start, as a velocity.
    ball_velocity: Vector = (0.0, 0.0, 0.0)
    #: Randomness added to every start position, this many units per axis.
    spread: float = 0.0
    #: Randomness added to the ball's starting velocity, per axis.
    velocity_spread: float = 0.0
    #: How much boost your cars start with.
    boost: float = 33.3

    @property
    def blue_cars(self) -> int:
        """Your team's cars, your own included."""
        return 1 + len(self.teammates)

    @property
    def orange_cars(self) -> int:
        return len(self.opponents)

    def issues(self) -> list[str]:
        """Everything that makes this pack unusable, in words."""
        label = f"pack {self.name!r}" if self.name.strip() else "a pack without a name"
        problems: list[str] = []
        if not self.name.strip():
            problems.append("a training pack needs a name")
        if not math.isfinite(self.weight) or self.weight <= 0.0:
            problems.append(f"{label}: weight must be a number greater than zero")
        if len(self.teammates) > MAX_TEAM_SIZE - 1:
            problems.append(f"{label}: at most {MAX_TEAM_SIZE - 1} teammates, {len(self.teammates)} given")
        if len(self.opponents) > MAX_TEAM_SIZE:
            problems.append(f"{label}: at most {MAX_TEAM_SIZE} opponents, {len(self.opponents)} given")
        if not math.isfinite(self.spread) or self.spread < 0.0:
            problems.append(f"{label}: spread must be zero or more")
        if not math.isfinite(self.velocity_spread) or self.velocity_spread < 0.0:
            problems.append(f"{label}: velocity_spread must be zero or more")
        if not math.isfinite(self.boost) or not 0.0 <= self.boost <= 100.0:
            problems.append(f"{label}: boost must be between 0 and 100")
        for field_name in ("car", "ball", "ball_velocity"):
            if not _is_vector(getattr(self, field_name)):
                problems.append(f"{label}: {field_name} must be three numbers, (x, y, z)")
        for field_name in ("teammates", "opponents"):
            for index, position in enumerate(getattr(self, field_name)):
                if not _is_vector(position):
                    problems.append(f"{label}: {field_name}[{index}] must be three numbers, (x, y, z)")
        return problems


def _is_vector(value: Any) -> bool:
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        return False
    return all(isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item) for item in value)


def check_packs(packs: Sequence[TrainingPack]) -> tuple[TrainingPack, ...]:
    """The packs, or an error naming every problem with them."""
    problems: list[str] = []
    seen: set[str] = set()
    for pack in packs:
        problems.extend(pack.issues())
        name = pack.name.strip().lower()
        if name and name in seen:
            problems.append(f"two packs are both called {pack.name!r}")
        seen.add(name)
    if problems:
        raise PackError("; ".join(problems))
    return tuple(packs)


def packs_file() -> Path:
    """The file the owner writes the packs in."""
    return Path(__file__).with_name("packs.py")


def load_packs(path: str | Path | None = None) -> tuple[TrainingPack, ...]:
    """The packs in the owner's file, checked.

    No packs is a valid answer: the run then starts every episode at a kickoff,
    which is what the environment did before packs existed.
    """
    module = _import_packs_file(Path(path) if path is not None else packs_file())
    packs = getattr(module, "PACKS", None)
    if packs is None:
        raise PackError(f"{module.__file__} has no PACKS list")
    if not isinstance(packs, (list, tuple)):
        raise PackError(f"PACKS in {module.__file__} must be a list of TrainingPack, not a {type(packs).__name__}")
    for index, pack in enumerate(packs):
        if not isinstance(pack, TrainingPack):
            raise PackError(f"PACKS[{index}] in {module.__file__} is a {type(pack).__name__}, not a TrainingPack")
    return check_packs(packs)


def _import_packs_file(path: Path) -> ModuleType:
    module_name = f"rocket_league_ai_packs_{abs(hash(str(path))) % 1000000}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise PackError(f"cannot read the training packs from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(module_name, None)
        raise PackError(f"cannot read the training packs from {path}: {exc}") from exc
    return module


class TrainingPackMutator:
    """Starts every episode from one of the packs, chosen by weight.

    It builds the cars itself, through the library's own team-size mutator, so a
    pack that fields no teammates or no opponents really fields fewer cars
    instead of empty ones standing on the field.
    """

    def __init__(self, packs: Sequence[TrainingPack], sizes_mutator: Any) -> None:
        self.packs = check_packs(packs)
        if not self.packs:
            raise PackError("a training pack mutator needs at least one pack")
        self._sizes_mutator = sizes_mutator
        cumulative: list[float] = []
        total = 0.0
        for pack in self.packs:
            total += pack.weight
            cumulative.append(total)
        self._cumulative = cumulative

    def pick(self) -> TrainingPack:
        """One pack, chosen by weight. Uses the process-wide random state."""
        return random.choices(self.packs, cum_weights=self._cumulative)[0]

    def apply(self, state: Any, shared_info: dict[str, Any]) -> None:
        pack = self.pick()
        self._sizes_mutator(blue_size=pack.blue_cars, orange_size=pack.orange_cars).apply(state, shared_info)
        self._place_ball(state.ball, pack)
        self._place_cars(state.cars, pack, state.ball.position)

    @staticmethod
    def _place_ball(ball: Any, pack: TrainingPack) -> None:
        ball.position = _jittered(pack.ball, pack.spread)
        ball.linear_velocity = _jittered(pack.ball_velocity, pack.velocity_spread)
        ball.angular_velocity = np.zeros(3, dtype=np.float32)

    @staticmethod
    def _place_cars(cars: dict[Any, Any], pack: TrainingPack, ball: Any) -> None:
        starts: dict[int, tuple[Vector, ...]] = {0: (pack.car, *pack.teammates), 1: pack.opponents}
        used = {0: 0, 1: 0}
        for car in cars.values():
            team = int(car.team_num)
            positions = starts[team]
            index = min(used[team], len(positions) - 1)
            used[team] += 1
            x, y, z = (float(value) for value in _jittered(positions[index], pack.spread))
            car.physics.position = np.array([x, y, z], dtype=np.float32)
            car.physics.linear_velocity = np.zeros(3, dtype=np.float32)
            car.physics.angular_velocity = np.zeros(3, dtype=np.float32)
            yaw = math.atan2(float(ball[1]) - y, float(ball[0]) - x)
            car.physics.euler_angles = np.array([0.0, yaw, 0.0], dtype=np.float32)
            car.boost_amount = float(pack.boost)


def _jittered(position: Sequence[float], spread: float) -> np.ndarray:
    """A position with the pack's randomness added, per axis."""
    values = [float(value) + (random.uniform(-spread, spread) if spread else 0.0) for value in position]
    return np.array(values, dtype=np.float32)
