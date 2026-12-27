"""Discovery and assembly of reward components.

Reward mathematics belong to whoever writes the reward modules. This module
finds them, describes them for the GUI, and sums the configured ones into an
RLGym reward function. Nothing is committed here; an empty registry is a valid
state, and training refuses to start until at least one component is registered.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rocket_league_ai.ai.registry import load_modules
from rocket_league_ai.config.models import RewardComponentConfig, RewardConfig


@dataclass(frozen=True)
class RewardEntry:
    """One discovered reward component class."""

    key: str
    name: str
    category: str
    description: str
    default_weight: float
    params: tuple[str, ...]

    @property
    def label(self) -> str:
        return f"{self.name} ({self.category})"


class RewardRegistryError(ValueError):
    """A configured reward component that cannot be resolved or built."""


def discover_rewards(search_paths: tuple[str, ...] | list[str] = ()) -> tuple[RewardEntry, ...]:
    """Find reward component classes in the search paths.

    A component is a class defined in the module that carries ``name`` and
    ``category`` and is callable with ``(state, shared_info)``.
    """
    entries: list[RewardEntry] = []
    for module in load_modules(search_paths):
        module_path = str(module.__file__ or "")
        for attribute_name in dir(module):
            candidate = getattr(module, attribute_name)
            if not inspect.isclass(candidate) or getattr(candidate, "__module__", None) != module.__name__:
                continue
            name = getattr(candidate, "name", None)
            category = getattr(candidate, "category", None)
            if not isinstance(name, str) or not isinstance(category, str):
                continue
            try:
                signature = inspect.signature(candidate.__init__)
            except (TypeError, ValueError):
                continue
            params = tuple(p for p in signature.parameters if p not in ("self", "weight"))
            entries.append(
                RewardEntry(
                    key=f"{module_path}:{attribute_name}",
                    name=name,
                    category=category,
                    description=str(getattr(candidate, "description", "") or ""),
                    default_weight=float(getattr(candidate, "weight", 1.0)),
                    params=params,
                )
            )
    return tuple(sorted(entries, key=lambda entry: (entry.category, entry.name)))


def _find_entry(entries: tuple[RewardEntry, ...], name: str) -> RewardEntry:
    for entry in entries:
        if entry.name == name:
            return entry
    raise RewardRegistryError(f"no reward component named {name!r} is registered")


def _load_entry_class(entry: RewardEntry) -> type:
    module_path, _, class_name = entry.key.rpartition(":")
    for module in load_modules([str(Path(module_path).parent)]):
        if str(module.__file__ or "") == module_path:
            return getattr(module, class_name)
    raise RewardRegistryError(f"reward module for {entry.name!r} is no longer importable")


def _build_component(entry: RewardEntry, config: RewardComponentConfig) -> Any:
    component_class = _load_entry_class(entry)
    unknown = sorted(set(config.params) - set(entry.params))
    if unknown:
        raise RewardRegistryError(
            f"reward {entry.name!r} does not accept {', '.join(unknown)}; it accepts "
            f"{', '.join(entry.params) or 'no parameters'}"
        )
    return component_class(weight=config.weight, **config.params)


def _accepts_flags(component: Any) -> bool:
    """Whether a component's call signature takes the termination flags."""
    try:
        parameters = inspect.signature(component).parameters
    except (TypeError, ValueError):  # a builtin or a C callable: assume the simple shape
        return False
    return "is_terminated" in parameters and "is_truncated" in parameters


class CompositeReward:
    """Sums the weighted contributions of the configured components.

    Implements the RLGym 2.0 reward function protocol without importing RLGym,
    so it can be unit tested on its own. The signature matters: RLGym calls
    ``get_rewards(agents, state, is_terminated, is_truncated, shared_info)``, and
    a reward function with the older three-argument shape raises TypeError on
    the first environment step.

    A component is called ``component(state, shared_info)``. A component that
    needs the termination flags declares them as ``component(state, is_terminated,
    is_truncated, shared_info)`` and receives them; the flags are inspected once
    when the composite is built, so the call is decided ahead of time rather than
    guessed per step.
    """

    def __init__(self, components: list[tuple[str, Any]]) -> None:
        self._components = components
        self._wants_flags = {id(component): _accepts_flags(component) for _, component in components}

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self._components]

    def reset(self, agents: list[Any], initial_state: Any, shared_info: dict[str, Any]) -> None:
        for _, component in self._components:
            reset = getattr(component, "reset", None)
            if callable(reset):
                reset(agents, initial_state, shared_info)

    def get_rewards(
        self,
        agents: list[Any],
        state: Any,
        is_terminated: dict[Any, bool],
        is_truncated: dict[Any, bool],
        shared_info: dict[str, Any],
    ) -> dict[Any, float]:
        rewards = dict.fromkeys(agents, 0.0)
        for name, component in self._components:
            wants_flags = self._wants_flags[id(component)]
            for agent in agents:
                if wants_flags:
                    value = float(component(state, is_terminated, is_truncated, shared_info))
                else:
                    value = float(component(state, shared_info))
                if not math.isfinite(value):
                    raise RewardRegistryError(
                        f"reward component {name!r} returned a non-finite value for agent {agent!r}"
                    )
                rewards[agent] += value
        return rewards


def build_reward_function(config: RewardConfig) -> CompositeReward:
    """Build the RLGym reward function from the configured components."""
    entries = discover_rewards(config.search_paths)
    if not entries:
        raise RewardRegistryError(
            "no reward components are registered; add reward modules and point "
            "rewards.search_paths at them"
        )
    enabled = config.enabled_components()
    if not enabled:
        raise RewardRegistryError("every configured reward component is disabled")
    built = [
        (component_config.name, _build_component(_find_entry(entries, component_config.name), component_config))
        for component_config in enabled
    ]
    return CompositeReward(built)
