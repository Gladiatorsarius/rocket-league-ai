"""The actor and the critic: the two networks a training run learns.

This file ships with a working pair, so a run trains out of the box. Every
number in it is a starting point, and the comment on each one says what it does
and what raising or lowering it changes, so you can pick a different value on
purpose instead of copying one.

What the trainer calls, and nothing else:

    build_actor(obs_dim, action_dim) -> nn.Module   observations -> action logits
    build_critic(obs_dim)            -> nn.Module   observations -> one value

The trainer reads the sizes from the environment it built, so the two numbers
below are only the ones this project's default setup produces:

    172 observation numbers. Every car is 46 numbers of its own (position,
    velocity, rotation, wheels, boost, and what it is holding), and the
    observation always holds three cars per team so one network can play 1v1,
    2v2 and 3v3. 46 x 3 + 34 shared numbers (ball position and velocity, the
    game state) = 172. It is 172 for a 1v1 too: the empty car slots are zero
    padded, which is why a checkpoint does not break when the layout changes.

    90 actions. The action parser is the lookup table: throttle, steer, pitch,
    yaw, roll, jump, boost and handbrake, each at its own resolution, 90
    combinations in total. The actor returns one logit per action and the
    policy turns them into a probability.

One thing that saves an hour later: the actor returns logits, not
probabilities. The softmax belongs in the policy that samples from them, and
putting it in the network makes the log-probability of the update wrong.
"""

from __future__ import annotations

import math

import torch
from torch import nn

#: Shown next to the network in the interface.
DESCRIPTION = "two hidden layers of 512, tanh"

HIDDEN = 512
# Width of both hidden layers, in both networks.
#
# 512 is the size the Rocket League community's own RLGym examples start at for
# an observation of this width, and it is the point where the network is big
# enough to see the whole field (172 numbers in, 90 actions out) without making
# a CPU run wait on the network instead of on the physics.
#
# The cost of one step is about linear in this number: 512 wide is roughly 1.4
# million weights in the actor, and on a CPU one collection round of 2048 steps
# spends more time in the simulator than in the forward pass, so the network is
# not the bottleneck. Raising it (1024, 2048) gives the policy more room for the
# fine judgement a real match needs (how hard to hit the ball, how early to
# jump) but every step costs proportionally more, and with a reward this simple
# it mostly learns the same thing more slowly. Lowering it (256, 128) trains
# faster per step and is a good way to check the whole pipeline learns at all,
# but a small network saturates: it cannot represent "boost towards the ball,
# then jump at the right moment" with the precision a match needs. Changing this
# after a run has started means starting over, because the checkpoint's weights
# no longer fit the layer shapes.

LOGIT_GAIN = 0.01
# Orthogonal initialization gain on the actor's output layer.
#
# With a gain of 0.01 the 90 logits start within about +-0.02 of each other, so
# the starting policy is close to uniform over the 90 actions: every action is
# about as likely as every other, and PPO's probability ratio starts at exactly
# 1, which is what its clipped objective assumes. With the usual gain of 1 the
# network would start with strong random preferences (some actions near 0, some
# near 1), and the first updates would be spent unlearning that randomness
# instead of learning the game. Lowering it further (0.001) makes the policy so
# uniform that the first updates carry almost no signal; raising it (0.1) starts
# the policy opinionated.

TANH_GAIN = math.sqrt(2.0)
# Orthogonal gain on the hidden layers, 1.414. It is the gain that keeps the
# size of the signal roughly constant through a tanh layer, so the second hidden
# layer still sees numbers of order 1 instead of shrinking towards 0 (a gain of
# 1 does that a little more with every layer) or saturating tanh at +-1, where
# the gradient is nearly 0 and nothing learns. There is rarely a reason to
# change it; it is a property of tanh, not a tuning knob.

VALUE_GAIN = 1.0
# Orthogonal gain on the critic's output layer, 1.0 rather than the actor's
# 0.01, because the critic predicts a return in reward units (a goal is worth a
# few points), not a probability. At gain 1 the critic starts near 0, which is
# the right scale for a return that averages around 0, and it reaches the right
# magnitude within the first few updates. A smaller gain would start it at
# essentially 0 for every state and spend many updates climbing to the right
# scale, and until it gets there the advantages are dominated by that error.


def _mlp(obs_dim: int, hidden: int, output_dim: int) -> nn.Sequential:
    """Two tanh layers and a linear head, with the initialization above."""
    body = nn.Sequential(
        nn.Linear(obs_dim, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
        nn.Linear(hidden, output_dim),
    )
    nn.init.orthogonal_(body[0].weight, TANH_GAIN)  # type: ignore[arg-type]
    nn.init.orthogonal_(body[2].weight, TANH_GAIN)  # type: ignore[arg-type]
    return body


class Actor(nn.Module):
    """172 -> 512 -> 512 -> 90: one logit per action in the lookup table."""

    def __init__(self, obs_dim: int, action_dim: int, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.body = _mlp(obs_dim, hidden, action_dim)
        # Gain 0.01 on the head, 1.0 on the two tanh layers: see LOGIT_GAIN and
        # TANH_GAIN above for what each one does.
        nn.init.orthogonal_(self.body[4].weight, LOGIT_GAIN)  # type: ignore[arg-type]
        if self.body[4].bias is not None:  # type: ignore[attr-defined]
            nn.init.zeros_(self.body[4].bias)  # type: ignore[attr-defined]

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.body(obs)


class Critic(nn.Module):
    """172 -> 512 -> 512 -> 1: the value of the state, in reward units."""

    def __init__(self, obs_dim: int, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.body = _mlp(obs_dim, hidden, 1)
        nn.init.orthogonal_(self.body[4].weight, VALUE_GAIN)  # type: ignore[arg-type]
        if self.body[4].bias is not None:  # type: ignore[attr-defined]
            nn.init.zeros_(self.body[4].bias)  # type: ignore[attr-defined]

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # [B, 1] -> [B]: the trainer and the PPO update both want one number per
        # observation, and the library reshapes what it gets.
        return self.body(obs).squeeze(-1)


def build_actor(obs_dim: int, action_dim: int) -> nn.Module:
    """The policy network: observations in, one logit per action out."""
    return Actor(obs_dim, action_dim)


def build_critic(obs_dim: int) -> nn.Module:
    """The value network: observations in, one value estimate out."""
    return Critic(obs_dim)
