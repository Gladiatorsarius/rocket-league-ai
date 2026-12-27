"""Where you write the actor and the critic.

This file is yours. Nothing in it is implemented, and the app runs without it.
While it is empty the models page reads "Nothing registered under
.../rocket_league_ai/ai. An empty registry is a valid state: the project
commits no network implementation."

The app searches `rocket_league_ai/ai` by default, so what you write here is
found without editing any configuration. It imports every `.py` file in that
directory and looks for two function names in it, so:

- the functions have to be defined in this file, not imported into it, or they
  are not seen;
- a file whose name starts with `_` is skipped, which is how you park a draft.

Write them with these names and these signatures:

    def build_actor(obs_dim: int, action_dim: int):
        \"\"\"Return an nn.Module: observations -> action logits.\"\"\"

    def build_critic(obs_dim: int):
        \"\"\"Return an nn.Module: observations -> one value estimate.\"\"\"

Both take the sizes the environment reports (obs 92, 90 discrete actions for
the default RocketSim setup) and return a torch Module. Everything the trainer
calls on it is torch's own interface, so a plain nn.Sequential is fine to start
with, and a deeper network is a drop-in replacement.

Optional, and only used to label it in the interface:

    DESCRIPTION = "two-layer MLP, 256 wide"

Example, uncomment and make it yours:

    import torch
    from torch import nn

    DESCRIPTION = "two hidden layers of 256"

    def build_actor(obs_dim: int, action_dim: int) -> nn.Module:
        return nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, action_dim),
        )

    def build_critic(obs_dim: int) -> nn.Module:
        return nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1),
        )

One thing that saves an hour later: the actor returns logits, not
probabilities. The softmax belongs in the policy that samples from them, and
putting it in the network makes the log-probability of the update wrong.
"""

from __future__ import annotations

#: Shown next to the network in the interface. Fill it in if you like.
DESCRIPTION = ""

# Write build_actor and build_critic above when you are ready. Until then the
# app reports the networks as not written, which is the truth, and nothing
# downstream pretends otherwise.
