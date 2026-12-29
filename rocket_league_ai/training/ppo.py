"""Where you write the PPO parameter values.

This file is yours. It is empty on purpose: with nothing set here the trainer
uses the installed learner's own defaults, which are the ones its author chose,
rather than values invented by this app.

Two sets of values live here, because the library keeps them in two places.

## The optimiser and the update: the learner's parameters

The learning rate is `optimizer_named_parameter_group_kwargs`, with one entry for
the actor and one for the critic, which is how this library separates them:

    "optimizer_named_parameter_group_kwargs": {"actor": {"lr": 3e-4}, "critic": {"lr": 1e-3}}

Set only what you want to change, by its name in the learner's config model:

    PPO_PARAMETERS = {
        "n_epochs": 10,
        "batch_size": 2048,
        "n_minibatches": 32,
        "ent_coef": 0.01,
        "clip_range": 0.2,
        "max_grad_norm": 0.5,
        "advantage_standardization": True,
        "device": "cuda",
        "optimizer_named_parameter_group_kwargs": {
            "actor": {"lr": 3e-4},
            "critic": {"lr": 1e-3},
        },
    }

A key the learner does not know is refused by name, so a typo cannot quietly do
nothing. An empty dict is a valid setting and means the library's defaults,
which is what this file ships with.

Where the values go: `training.ppo.effective_overrides(config.ppo.overrides)`
merges this dict with what the experiment sets in `config.json` and hands the
result to the learner. When both name the same key, config.json wins, because an
experiment naming a value is being specific about that experiment; a key only
this file sets still applies, so writing here is enough on its own.

A name the learner does not know is reported by `parameter_problems()` with the
name in it, so a typo shows up instead of doing nothing.

## Gamma and GAE lambda: the trajectory processor's parameters

These are not learner parameters. They belong to the trajectory processor, which
turns rewards into returns, so they change the training signal rather than the
optimiser:

    TRAJECTORY_PROCESSOR_PARAMETERS = {
        "gamma": 0.99,          # how far the return looks ahead
        "lmbda": 0.95,          # GAE's mixing between one step and the full return
        "standardize_rewards": True,
        "reward_clip": 10.0,
    }

Same rules: set only what you want to change, a name the processor does not know
is reported by name, and an empty dict means the library's defaults.

## The value coefficient

There is none in this library. `PPOLearner` adds the critic loss to the policy
loss at a fixed weight of 1 (`total_loss = ppo_loss + value_loss`), with no
parameter to change it. Offering `value_coef` here would give a knob that does
nothing, so this file does not.
"""

from __future__ import annotations

from typing import Any

from rocket_league_ai.config.models import PPOConfig

#: PPO parameter values, by the learner's own names.
#:
#: These ship with a working set, chosen so that a default run actually updates
#: its weights. Every number is explained below it, including what raising or
#: lowering it changes. An empty dict would be valid too, and would mean the
#: library's own defaults.
PPO_PARAMETERS: dict[str, Any] = {
    # How many collected steps one gradient step sees. It has to be at or below
    # `timesteps_per_iteration` (2048 by default), or the learner collects a
    # round, finds less than a full batch of samples and never updates: the run
    # then looks like it trains and reports no PPO numbers at all. 1024 is half
    # a round, so every round yields exactly two full batches. Raising it
    # towards 2048 halves the number of gradient steps per round and makes each
    # one quieter; lowering it (256, 512) gives more, noisier steps per round.
    "batch_size": 1024,
    # How many passes over the same batch each round makes. Every pass is more
    # gradient steps on data already collected, so more epochs means more
    # learning per step of game time. 2 is conservative: with a batch of 1024
    # from a policy that is still bad, a third pass starts fitting the batch's
    # noise. Raising it (4, 10) learns faster per round and risks the policy
    # drifting away from the one that collected the data; lowering it to 1 makes
    # each round almost a single policy-gradient step.
    "n_epochs": 2,
    # How many pieces a batch is split into for the gradient steps. 2 means two
    # steps of 512 per epoch. More minibatches (4, 8) is more, smaller steps and
    # a quieter gradient; fewer (1) is one big step per epoch.
    "n_minibatches": 2,
    # Weight on the entropy bonus, which pushes the policy away from being
    # certain. 0.01 keeps a little exploration going: at 0 the policy can become
    # deterministic early, before it has found the goal, and never recover.
    # Raising it (0.05) explores longer and never quite commits; 0 removes it.
    "ent_coef": 0.01,
    # PPO's leash: a step whose action probability moved by more than a factor of
    # 1.2 (or less than 1/1.2) contributes nothing to the policy loss, so one
    # update cannot wreck the policy. Raising it (0.3) allows bigger changes per
    # update and can fall off a cliff; lowering it (0.1) is very conservative.
    "clip_range": 0.2,
    # Gradients are clipped to this length before each optimizer step. 0.5 is the
    # usual value for PPO: it stops a single surprising batch from taking a huge
    # step. Raising it (1.0) lets big steps through; lowering it (0.1) slows
    # learning down.
    "max_grad_norm": 0.5,
    # Whether advantages are normalized to mean 0 and spread 1 before the update.
    # True makes the step size independent of how big the rewards happen to be,
    # which is what lets the reward weights be changed without retuning the
    # learning rate. False leaves the raw scale in, and then a goal worth 10 is
    # ten times the gradient of a goal worth 1.
    "advantage_standardization": True,
    # A separate learning rate per network, which is how this library separates
    # them. The actor at 3e-4 is the standard PPO value for a small MLP. The
    # critic at 1e-3 is faster because its job (predicting the return) is easier
    # and it is useful sooner when it is right. Raising the actor's rate (1e-3)
    # learns faster until the policy collapses to one action; lowering it (1e-4)
    # is safer and needs proportionally more steps.
    "optimizer_named_parameter_group_kwargs": {
        "actor": {"lr": 3e-4},
        "critic": {"lr": 1e-3},
    },
}

#: Trajectory processor values: gamma, lmbda and what shapes the returns.
TRAJECTORY_PROCESSOR_PARAMETERS: dict[str, Any] = {
    # The discount: a reward one step later is worth gamma times as much as one
    # now. 0.99 means the bot still cares about roughly the next 100 steps
    # (1/(1-gamma)). Raising it (0.997) makes it value a goal that is seconds
    # away, which is what a real match needs, at the price of much noisier
    # advantages; lowering it (0.95) makes it short sighted and it trades a
    # conceded goal for an immediate touch.
    "gamma": 0.99,
    # How much GAE trusts the critic's later estimates over the rewards actually
    # seen: 1.0 is plain Monte-Carlo returns (unbiased, high variance), 0.0 is
    # one-step TD (low variance, biased by the critic's errors). 0.95 is the
    # usual middle. Raising it makes the advantages noisier; lowering it makes
    # them depend more on a critic that is still bad early in training.
    "lmbda": 0.95,
    # Whether returns are normalized across the batch before the update. True for
    # the same reason as advantage_standardization: it keeps the step size
    # independent of the reward scale.
    "standardize_rewards": True,
    # Returns are clipped to this magnitude. 10 is one goal's weight: it stops a
    # single long episode with several goals from producing a return the critic
    # spends the rest of the run chasing. Raising it (100) removes most of the
    # clipping; lowering it (1) flattens the difference between one goal and
    # five.
    "reward_clip": 10.0,
}

#: The trajectory processor's accepted names, written out for the same reason as
#: KNOWN_PARAMETERS: importing it pulls torch into whichever process asks.
KNOWN_TRAJECTORY_PARAMETERS: frozenset[str] = frozenset(
    {"gamma", "lmbda", "max_returns_per_stats_increment", "reward_clip", "standardize_rewards"}
)


def ppo_overrides() -> dict[str, Any]:
    """The values to apply over the learner's defaults. Empty is valid."""
    return dict(PPO_PARAMETERS)


#: The parameter names the learner accepts, from its own config model.
#:
#: Written out rather than imported, because importing the learner pulls torch
#: into whichever process asks, and the interface asks on every page refresh. A
#: test compares this set against the installed model's fields, so it cannot
#: drift from the version that is actually installed.
KNOWN_PARAMETERS: frozenset[str] = frozenset(
    {
        "advantage_standardization",
        "batch_size",
        "clip_range",
        "cudnn_benchmark_mode",
        "device",
        "dtype",
        "ent_coef",
        "max_grad_norm",
        "n_epochs",
        "n_minibatches",
        "optimizer_named_parameter_group_kwargs",
    }
)


def known_parameter_names() -> frozenset[str]:
    """The parameter names the learner accepts, without importing it."""
    return KNOWN_PARAMETERS


def known_parameter_names_or_none() -> frozenset[str] | None:
    """The names, or None when there are none, which means do not validate.

    An empty set would report every key as a typo, so it is never used as a
    validation set.
    """
    return KNOWN_PARAMETERS or None


def effective_overrides(config_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """The values that reach the learner, with config.json winning a shared key.

    An experiment that names a value in config.json is being specific about that
    experiment, so it beats the value in this file. Anything only this file sets
    still applies, which is why writing here is enough on its own.
    """
    merged = dict(PPO_PARAMETERS)
    merged.update(config_overrides or {})
    return merged


def parameter_problems(config_overrides: dict[str, Any] | None = None) -> list[str]:
    """Report a parameter name the learner does not know, by name.

    Also reports an optimizer group the learner has no component for, since that
    is a value it would otherwise accept and never use.
    """
    overrides = effective_overrides(config_overrides)
    problems = PPOConfig(overrides=overrides).issues(known_parameter_names())
    problems.extend(optimizer_group_problems(overrides))
    return problems


def optimizer_group_problems(config_overrides: dict[str, Any] | None = None) -> list[str]:
    """Report an optimizer group the learner has no component for, by name.

    The optimizers factory refuses one when training starts, which is late: the
    Configuration page asks this while the experiment is still a file.
    """
    groups = effective_overrides(config_overrides).get("optimizer_named_parameter_group_kwargs") or {}
    if not isinstance(groups, dict):
        return []
    return [
        f"unknown optimizer group {name!r}; this learner has an actor and a critic"
        for name in sorted(set(groups) - {"actor", "critic"})
    ]


def trajectory_processor_overrides(config_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """The trajectory processor values that reach it, config.json winning a key."""
    merged = dict(TRAJECTORY_PROCESSOR_PARAMETERS)
    merged.update(config_overrides or {})
    return merged


def trajectory_parameter_problems(config_overrides: dict[str, Any] | None = None) -> list[str]:
    """Report a trajectory processor name the library does not know, by name."""
    known = KNOWN_TRAJECTORY_PARAMETERS or None
    if known is None:
        return []
    return [
        f"unknown trajectory processor parameter {key!r}"
        for key in trajectory_processor_overrides(config_overrides)
        if key not in known
    ]


def learner_parameters(config_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """The parameter values to build the learner with.

    This is the one call a learner builder needs: the file's values with the
    experiment's applied over them, and nothing else in the app holds a second
    copy. `ExperimentConfig.issues()` reports a name in this dict that the
    learner would not accept, so the builder never has to guess.
    """
    return effective_overrides(config_overrides)
