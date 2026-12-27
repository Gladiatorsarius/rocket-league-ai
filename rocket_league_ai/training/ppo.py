"""Where you write the PPO parameter values.

This file is yours. It is empty on purpose: with nothing set here the trainer
uses the installed learner's own defaults, which are the ones its author chose,
rather than values invented by this app.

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
"""

from __future__ import annotations

from typing import Any

from rocket_league_ai.config.models import PPOConfig

#: PPO parameter values, by the learner's own names. Empty means library defaults.
PPO_PARAMETERS: dict[str, Any] = {}


def ppo_overrides() -> dict[str, Any]:
    """The values to apply over the learner's defaults. Empty is valid."""
    return dict(PPO_PARAMETERS)


def known_parameter_names() -> frozenset[str]:
    """The parameter names the installed learner accepts.

    Read from the learner's own config model, so this list cannot drift from the
    version that is actually installed.
    """
    try:
        from rlgym_learn_algos.ppo import PPOLearnerConfigModel
    except ImportError:  # pragma: no cover - depends on the install
        return frozenset()
    return frozenset(PPOLearnerConfigModel.model_fields)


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
    """Report a parameter name the learner does not know, by name."""
    return PPOConfig(overrides=effective_overrides(config_overrides)).issues(known_parameter_names())


def learner_parameters(config_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """The parameter values to build the learner with.

    This is the one call a learner builder needs: the file's values with the
    experiment's applied over them, and nothing else in the app holds a second
    copy. `ExperimentConfig.issues()` reports a name in this dict that the
    learner would not accept, so the builder never has to guess.
    """
    return effective_overrides(config_overrides)
