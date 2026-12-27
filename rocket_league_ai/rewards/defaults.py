"""Where you write the reward components.

This file is yours. Nothing in it is implemented, and the app runs without it.
While it is empty the rewards page reads "An empty registry is a valid state:
the project commits no reward implementation.", and training refuses to start
rather than training on zero.

The app searches `rocket_league_ai/rewards` by default, so a component written
here is found without editing any configuration. It imports every `.py` file in
that directory, so the class has to be defined in this file, not imported into
it, and a file whose name starts with `_` is skipped.

A component is a class in this file that carries two strings, `name` and
`category`, and is callable with the current state:

    class TouchReward:
        name = "touch"
        category = "ball"

        def __init__(self, weight: float = 1.0) -> None:
            self.weight = weight

        def __call__(self, state, shared_info) -> float:
            \"\"\"The reward for one agent on one step.\"\"\"

Two call shapes are accepted: the simple one above, and one that also takes the
termination flags, which is what a win or loss reward needs:

        def __call__(self, state, is_terminated, is_truncated, shared_info) -> float:

If a component needs to remember something across a game, also define
`reset(self, agents, initial_state, shared_info)`; it is called at every kickoff.

`weight` is set from the configuration, so it is not yours to hard-code, and it
is yours to apply: the composite sums what your component returns, so a
component that ignores its weight silently ignores it. Return
`self.weight * something`, as the examples below do. Every
other constructor parameter you declare is accepted by the experiments page as
a value in `config.json`, under the component's `params`, so keep the names
meaningful: a component that takes `radius` is configured with
`{"radius": 300}` there. The interface shows which parameters a component
accepts; the value itself is set in config.json, not typed into the page.

The state is RocketSim's game state: `state.cars` maps each agent to a car with
`physics.position`, `physics.linear_velocity` and `boost_amount`, and
`state.ball` is the ball. `shared_info` carries what the environment shares with
every step.
"""

from __future__ import annotations

# Write your components above. Until one exists, discovering rewards in this
# directory finds nothing, and the app says so instead of inventing a reward.
