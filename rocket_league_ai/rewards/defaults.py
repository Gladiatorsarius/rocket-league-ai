"""The reward components a run trains on.

This file ships with three components, so a run trains out of the box. Every
number in it is a starting point, and the comment on each one says what it does
and what raising or lowering it changes.

A component is a class in this file that carries `name` and `category` and is
callable with the current state. The composite reward sums what the configured
components return, each multiplied by the weight the experiment gives it, so a
component returns `self.weight * something` and never hard-codes its own weight.

The three components here are the smallest set that gives a bot something to
learn from on the way to its first goal:

    GoalReward              +1 for scoring, -1 for conceding. Rare, and the only
                            reward that says what winning is.
    BallTouchReward         a small +0.05 for each new touch of the ball.
                            Common, and the earliest feedback there is.
    BallTowardsGoalReward   a small amount every step, for how fast the ball
                            moves towards the other goal.

Why three and not one: a goal-only reward is what the game itself pays, and a
fresh policy almost never scores, so it learns nothing for a long time. A
shaping reward alone is what a bot learns to farm instead of playing (nudging
the ball towards the goal and never shooting is a local optimum). The mix gives
a signal at the touch, at the push, and at the goal, and the goal is worth far
more than the other two together, so they cannot outvote it.

Whose reward it is: the cars this app trains are blue, which defends the goal at
negative y, so "towards the goal" always means towards positive y. A component
is asked once per step and its answer is paid to every car on your team, which
is what a shared team reward is: teammates get the same number for the same
event.

The state is RocketSim's game state, the same object the environment steps:

    state.cars   maps each agent to a car: .physics.position,
                 .physics.linear_velocity, .team_num, .ball_hit_info
    state.ball   .position, .linear_velocity

Positions are Rocket League units (1 unit is about 1 cm). The field is 8192
wide and 10240 long, your goal is at y = -5120 and the other at y = +5120, the
ball is 92.75 in radius, and a car's hitbox is about 118 long by 84 wide.
"""

from __future__ import annotations

import math
from typing import Any

#: The ball's radius in Rocket League units. RocketSim's own number, repeated
#: here so a reward that measures a distance to the ball needs no import.
BALL_RADIUS = 92.75

#: How far a car's centre can be from the ball's surface and still count as
#: touching it, in units. A car's hitbox is 118 long and 84 wide, so its centre
#: reaches about 60 units past the ball's surface; 100 leaves room for the car
#: being at an angle and for the 8 physics ticks each action is repeated over.
#: Only used when the engine's own hit record is missing.
TOUCH_DISTANCE = 100.0

#: The goal line, in units. The ball is past it when |y| is greater than this.
GOAL_LINE = 5120.0

#: The ball's top speed in units per second, about 6000 (230 km/h). A ball at
#: that speed is what the shaping reward is measured against.
MAX_BALL_SPEED = 6000.0


def _any_flag(flags: Any) -> bool:
    """Whether a per-agent flag mapping has any true entry, or the flag itself."""
    if isinstance(flags, dict):
        return any(bool(value) for value in flags.values())
    return bool(flags)


def _our_cars(state: Any) -> list[Any]:
    """The cars on the team this app trains: blue, which attacks positive y."""
    return [car for car in state.cars.values() if int(getattr(car, "team_num", 0)) == 0]


def _hit_tick(car: Any) -> int:
    """When this car last hit the ball, or -1 if it never has.

    The engine records every hit with the tick it happened on, which is the same
    event the game counts as a touch, and is more reliable than a distance.
    """
    info = getattr(car, "ball_hit_info", None)
    if info is None or not getattr(info, "is_valid", False):
        return -1
    return int(getattr(info, "tick_count_when_hit", -1))


def _distance(a: Any, b: Any) -> float:
    return math.dist([float(value) for value in a], [float(value) for value in b])


class GoalReward:
    """+1 for a goal you scored, -1 for one you conceded."""

    name = "goal"
    category = "goal"
    description = "Paid once, when a goal is scored: positive for yours, negative for theirs."

    def __init__(self, weight: float = 10.0) -> None:
        # 10 is the weight the experiment configuration gives this component,
        # not a fixed amount: ten times what a whole game of touching the ball
        # pays, which is what makes the goal the thing the bot optimises for.
        # Raising it (50) makes a goal dominate everything and the bot plays for
        # goals from the first update, at the price of a much noisier signal,
        # because goals are rare. Lowering it (1) makes the small rewards matter
        # as much as scoring, and the bot learns to keep the ball moving rather
        # than to score.
        self.weight = weight

    def __call__(self, state: Any, is_terminated: Any, is_truncated: Any, shared_info: Any) -> float:
        # The composite hands a component the whole per-agent mapping, not one
        # agent's flag, so a step counts as terminated when any agent's episode
        # ended on it. A goal is the only way this environment terminates, so
        # that step is the step to pay on. A truncated step (the time limit)
        # ends the episode with no goal and pays nothing.
        if not _any_flag(is_terminated):
            return 0.0
        # The ball's side of the field decides it, not who touched it last: an
        # own goal is still a goal for the other team.
        y = float(state.ball.position[1])
        if y > GOAL_LINE:
            return self.weight
        if y < -GOAL_LINE:
            return -self.weight
        # Terminated without the ball past a goal line: the engine ended the
        # episode for another reason, and nothing is paid for it.
        return 0.0


class BallTouchReward:
    """A small amount for each new touch of the ball by one of your cars."""

    name = "ball_touch"
    category = "ball"
    description = "Paid on each new touch, so a fresh policy gets feedback long before it scores."

    def __init__(self, weight: float = 1.0, per_touch: float = 0.05) -> None:
        # per_touch is what one touch pays before the weight multiplies it. 0.05
        # is small on purpose: a game holds about 40 touches, so a whole game of
        # touching is worth about 2, a fifth of a goal. Raising it (0.2) makes
        # touching the ball the goal in itself, and the bot learns to bump the
        # ball around; lowering it (0.01) makes it invisible next to the shaping
        # reward, and the early feedback it exists for is lost.
        self.weight = weight
        self.per_touch = per_touch
        #: The last hit tick seen for each car, so one touch pays once.
        self._last_hit: dict[Any, int] = {}

    def reset(self, agents: Any, initial_state: Any, shared_info: Any) -> None:
        """A new episode has no touches in it yet."""
        self._last_hit = {}

    def __call__(self, state: Any, shared_info: Any) -> float:
        total = 0.0
        for car in _our_cars(state):
            hit = _hit_tick(car)
            key = id(car)
            if hit < 0:
                # No recorded hit: fall back to measuring the distance, which is
                # the same event seen a little less precisely. A car that is in
                # contact on two steps in a row pays once, because the recorded
                # tick only changes when the engine records a new hit.
                touching = _distance(car.physics.position, state.ball.position) <= BALL_RADIUS + TOUCH_DISTANCE
                if touching and key not in self._last_hit:
                    self._last_hit[key] = -1
                    total += self.weight * self.per_touch
                continue
            if hit != self._last_hit.get(key, -1):
                self._last_hit[key] = hit
                total += self.weight * self.per_touch
        return total


class BallTowardsGoalReward:
    """A small amount for how fast the ball moves towards the goal you attack."""

    name = "ball_towards_goal"
    category = "ball"
    description = "Paid every step, proportional to the ball's speed towards the other goal."

    def __init__(self, weight: float = 1.0, per_step: float = 0.002) -> None:
        # per_step is what a ball at full speed towards the goal pays for one
        # step, before the weight multiplies it. A game is about 900 steps at the
        # default 8 ticks per action, so a ball kept moving at half speed towards
        # the goal for a whole game is worth about 0.9, a tenth of a goal. That
        # is the point: it is a hint about direction, not a prize. Raising it
        # (0.01) makes the bot farm ball speed (hit it anywhere, as long as it is
        # forward); lowering it (0.0005) leaves it too weak to steer the first
        # exploration at all.
        self.weight = weight
        self.per_step = per_step

    def __call__(self, state: Any, shared_info: Any) -> float:
        velocity_y = float(state.ball.linear_velocity[1])
        # Clamped to the ball's top speed, so a ball flung by a collision cannot
        # pay more than the scale this reward is defined on, and negative when
        # the ball moves towards your own goal.
        fraction = max(-1.0, min(1.0, velocity_y / MAX_BALL_SPEED))
        return self.weight * self.per_step * fraction
