"""Building a real learner out of the owner's files.

The library wants an `Actor` and a `Critic`; the owner writes two plain torch
modules. This module is the join: it wraps his modules in the interfaces the
learner calls, then builds the agent controller, the trajectory processor, the
experience buffer, the metrics logger and the optimizers around them.

Nothing here defines a network, a reward or a parameter value. If his files are
empty, this raises a clear error instead of inventing a stand-in.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from rocket_league_ai.ai.registry import NetworkEntry, build_network, discover_networks
from rocket_league_ai.config.models import ExperimentConfig
from rocket_league_ai.training import ppo


class LearnerError(RuntimeError):
    """The learner cannot be built from this configuration."""


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise LearnerError(f"torch is not available: {exc}") from exc
    return torch


def _obs_tensor(obs_list: Any, *, dtype: Any, device: Any) -> Any:
    torch = _torch()
    if isinstance(obs_list, torch.Tensor):
        return obs_list.to(dtype=dtype, device=device)
    return torch.as_tensor(obs_list, dtype=dtype, device=device)


class ModuleActor:
    """The library's actor interface over the owner's network.

    His module returns logits for the observation it is given; everything else a
    policy needs is here: sampling, the log-probability of a chosen action, and
    the entropy the update uses. Logits in, logits out, with the softmax inside
    the distribution rather than in his network.
    """

    def __init__(self, module: Any, *, dtype: Any, device: Any) -> None:
        self.module = module
        self._dtype = dtype
        self._device = device

    def get_actions(self, agent_id_list: list[Any], obs_list: Any, **_kwargs: Any) -> tuple[Any, Any]:
        torch = _torch()
        logits = self.module(_obs_tensor(obs_list, dtype=self._dtype, device=self._device))
        distribution = torch.distributions.Categorical(logits=logits)
        actions = distribution.sample()
        return actions, distribution.log_prob(actions)

    def get_backprop_data(
        self, agent_id_list: Sequence[Any], obs_list: Any, action_list: Any, **_kwargs: Any
    ) -> tuple[Any, Any]:
        torch = _torch()
        logits = self.module(_obs_tensor(obs_list, dtype=self._dtype, device=self._device))
        distribution = torch.distributions.Categorical(logits=logits)
        actions = torch.as_tensor(action_list, device=self._device).reshape(-1).long()
        return distribution.log_prob(actions), distribution.entropy().mean()


class ModuleCritic:
    """The library's critic interface over the owner's network."""

    def __init__(self, module: Any, *, dtype: Any, device: Any) -> None:
        self.module = module
        self._dtype = dtype
        self._device = device

    def __call__(self, agent_id_list: Sequence[Any], obs_list: Any) -> Any:
        return self.forward(agent_id_list, obs_list)

    def forward(self, agent_id_list: Sequence[Any], obs_list: Any) -> Any:
        values = self.module(_obs_tensor(obs_list, dtype=self._dtype, device=self._device))
        return values.reshape(-1)


def selected_networks(config: ExperimentConfig) -> tuple[NetworkEntry, NetworkEntry]:
    """The actor and critic entries the experiment selects, or the only ones there."""
    entries = discover_networks(config.networks.search_paths)
    if not entries:
        raise LearnerError(
            "no network is registered; write build_actor and build_critic in "
            "rocket_league_ai/ai/networks.py, which is where the owner's networks go"
        )
    chosen: list[NetworkEntry] = []
    for role, wanted in (("actor", config.networks.actor), ("critic", config.networks.critic)):
        candidates = [entry for entry in entries if entry.role == role]
        if not candidates:
            raise LearnerError(f"no {role} is registered; the {role} builder is missing")
        if wanted is None:
            if len(candidates) > 1:
                raise LearnerError(
                    f"{len(candidates)} {role} implementations are registered and the experiment "
                    f"selects none; set networks.{role} to one of "
                    + ", ".join(entry.key for entry in candidates)
                )
            chosen.append(candidates[0])
            continue
        match = [entry for entry in candidates if entry.key == wanted or entry.module_name == wanted]
        if not match:
            raise LearnerError(f"no {role} matches {wanted!r}")
        chosen.append(match[0])
    return chosen[0], chosen[1]


def build_actor_critic_factory(config: ExperimentConfig) -> Callable[..., Any]:
    """The factory the library calls to make an actor-critic for its spaces."""
    actor_entry, critic_entry = selected_networks(config)

    def factory(obs_space: Any, action_space: Any, dtype: Any, device: Any, _name: str | None = None) -> Any:
        from rlgym_learn_algos.ppo.actor_critic.separate_actor_critic import SeparateActorCritic

        obs_dim = _dimension_of(obs_space)
        action_dim = _dimension_of(action_space)
        actor = ModuleActor(
            build_network(actor_entry, obs_dim=obs_dim, action_dim=action_dim), dtype=dtype, device=device
        )
        critic = ModuleCritic(
            build_network(critic_entry, obs_dim=obs_dim, action_dim=action_dim), dtype=dtype, device=device
        )
        # The adapters implement the Actor and Critic interfaces the learner
        # calls; they are not subclasses of its ABCs, which would mean importing
        # torch whenever this module is imported.
        return SeparateActorCritic(actor=actor, critic=critic, agent_controller_name=_name)  # type: ignore[arg-type]

    return factory


def _dimension_of(space: Any) -> int:
    """The width of a space, whether it reports a shape or a count."""
    for attribute in ("shape", "n"):
        value = getattr(space, attribute, None)
        if value is None:
            continue
        if isinstance(value, int):
            return value
        try:
            return int(value[0])
        except (TypeError, IndexError):
            continue
    if isinstance(space, int):
        return space
    raise LearnerError(f"cannot read a dimension from space {space!r}")


def build_optimizers_factory(config: ExperimentConfig) -> Callable[..., list[Any]]:
    """The factory the library calls to make the actor and critic optimizers."""
    parameters = ppo.learner_parameters(config.training.ppo.overrides)
    groups = parameters.get("optimizer_named_parameter_group_kwargs", {}) or {}

    def factory(actor_critic: Any, _shared_info: dict, _name: str | None = None) -> list[Any]:
        torch = _torch()
        built = []
        for role, component in (("actor", actor_critic.actor), ("critic", actor_critic.critic)):
            settings = dict(groups.get(role, {}))
            learning_rate = settings.pop("lr", 3e-4)
            # The component is the adapter; the parameters belong to the owner's
            # module inside it.
            module = getattr(component, "module", component)
            built.append(torch.optim.Adam(module.parameters(), lr=learning_rate, **settings))
        return built

    return factory
