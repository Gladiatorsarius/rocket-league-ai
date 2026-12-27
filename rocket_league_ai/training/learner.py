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
    import numpy as np

    # The observations arrive as one array per agent. Stacking them once in numpy
    # is far cheaper than letting torch build the batch element by element.
    return torch.as_tensor(np.array(obs_list), dtype=dtype, device=device)


_ADAPTER_CACHE: tuple[type, type] | None = None


def _adapter_classes() -> tuple[type, type]:
    """The two adapter classes, built on the library's own ABCs.

    They are created here rather than at module scope because they subclass
    `torch.nn.Module`, and importing torch whenever this module is imported would
    slow every page that never trains anything.
    """
    global _ADAPTER_CACHE
    if _ADAPTER_CACHE is not None:
        return _ADAPTER_CACHE
    import torch
    from rlgym_learn_algos.ppo.actor_critic.actor import Actor
    from rlgym_learn_algos.ppo.actor_critic.critic import Critic

    class ModuleActor(Actor):
        """The library's actor interface over the owner's network.

        His module returns logits; everything else a policy needs is here:
        sampling, the log-probability of a chosen action, and the entropy the
        update uses. The softmax stays inside the distribution rather than in his
        network, which keeps the update's log-probability right.

        It is a real module holding his module, so the learner's parameter vector
        and gradient clipping see his weights, and a checkpoint's state dict
        contains them.
        """

        def __init__(self, module: Any, *, dtype: Any, device: Any) -> None:
            super().__init__()
            self.module = module.to(device=device, dtype=dtype)
            self._dtype = dtype
            self._device = device

        def get_actions(self, agent_id_list: list[Any], obs_list: Any, **_kwargs: Any) -> tuple[Any, Any]:
            logits = self.module(_obs_tensor(obs_list, dtype=self._dtype, device=self._device))
            distribution = torch.distributions.Categorical(logits=logits)
            sampled = distribution.sample()
            # The library hands the chosen actions to the environment processes as
            # one array per agent, in the shape its own discrete actor produces.
            actions = sampled.cpu().numpy().reshape(-1, 1)
            return actions, distribution.log_prob(sampled)

        def get_backprop_data(
            self, agent_id_list: Sequence[Any], obs_list: Any, action_list: Any, **_kwargs: Any
        ) -> tuple[Any, Any]:
            logits = self.module(_obs_tensor(obs_list, dtype=self._dtype, device=self._device))
            distribution = torch.distributions.Categorical(logits=logits)
            actions = torch.as_tensor(action_list, device=self._device).reshape(-1).long()
            return distribution.log_prob(actions), distribution.entropy().mean()

    class ModuleCritic(Critic):
        """The library's critic interface over the owner's network."""

        def __init__(self, module: Any, *, dtype: Any, device: Any) -> None:
            super().__init__()
            self.module = module.to(device=device, dtype=dtype)
            self._dtype = dtype
            self._device = device

        def forward(self, agent_id_list: Sequence[Any], obs_list: Any) -> Any:
            values = self.module(_obs_tensor(obs_list, dtype=self._dtype, device=self._device))
            return values.reshape(-1)

    _ADAPTER_CACHE = (ModuleActor, ModuleCritic)
    return _ADAPTER_CACHE


def selected_networks(config: ExperimentConfig) -> tuple[NetworkEntry, NetworkEntry]:
    """The actor and critic entries the experiment selects, or the only ones there."""
    entries = discover_networks(config.networks.search_paths)
    if not entries:
        raise LearnerError(
            "no network is registered; write build_actor and build_critic in "
            "rocket_league_ai/ai/networks.py, the file searched by default. "
            f"The search paths are {', '.join(config.networks.search_paths) or 'empty'}"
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

        ModuleActor, ModuleCritic = _adapter_classes()
        obs_dim = _dimension_of(obs_space)
        action_dim = _dimension_of(action_space)
        actor = ModuleActor(
            build_network(actor_entry, obs_dim=obs_dim, action_dim=action_dim), dtype=dtype, device=device
        )
        critic = ModuleCritic(
            build_network(critic_entry, obs_dim=obs_dim, action_dim=action_dim), dtype=dtype, device=device
        )
        return SeparateActorCritic(actor=actor, critic=critic, agent_controller_name=_name)

    return factory


def _dimension_of(space: Any) -> int:
    """The width of a space, in any of the forms it reaches this code in.

    The library passes the space objects its own builders and parsers create: a
    discrete space reports `n`, a box space reports a `shape`, and for the
    one-dimensional observations and actions here the first entry of that shape
    is the width the network needs. The `(kind, size)` pair is what this app's
    own environment factory reports, so it is accepted too.
    """
    if isinstance(space, tuple) and len(space) == 2 and isinstance(space[1], int):
        return space[1]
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
        unknown = sorted(set(groups) - {"actor", "critic"})
        if unknown:
            raise LearnerError(
                f"optimizer_named_parameter_group_kwargs has groups for {', '.join(unknown)}; "
                "this learner has an actor and a critic, so only those two can be set"
            )
        for role, component in (("actor", actor_critic.actor), ("critic", actor_critic.critic)):
            settings = dict(groups.get(role, {}))
            learning_rate = settings.pop("lr", 3e-4)
            # Adam, chosen here rather than by the library: the owner's file sets
            # the rate, and the optimizer itself is not something it offers.
            built.append(torch.optim.Adam(component.parameters(), lr=learning_rate, **settings))
        return built

    return factory


def build_metrics_logger() -> Any:
    """The metrics logger the controller writes its numbers into.

    `DictMetricsLogger` is the base class and is abstract; `PPOMetricsLogger` is
    the concrete one that collects what the PPO controller produces, and
    `get_metrics()` is what the pages read.
    """
    from rlgym_learn_algos.ppo.ppo_metrics_logger import PPOMetricsLogger

    return PPOMetricsLogger()


#: Set once the library's tensor buffers have been made CPU-safe.
_BUFFERS_PATCHED = False


def _buffers_need_no_pinning() -> None:
    """Stop the library pinning its CPU tensor buffers on a machine with no GPU.

    The library pins the memory of every CPU tensor buffer it builds, in
    ``load``, in ``clear`` (which runs after each learn) and when it reads a
    buffer back from a checkpoint. Pinned memory needs a CUDA driver, so on a
    machine without one the first append fails. Pinning only speeds up a copy to
    a GPU, so leaving it off changes nothing that is learned. The library passes
    it by keyword everywhere it builds a buffer.
    """
    global _BUFFERS_PATCHED
    if _BUFFERS_PATCHED:
        return
    import torch
    from rlgym_learn_algos.util.circular_buffers import TensorCircularBuffer

    _BUFFERS_PATCHED = True
    if torch.cuda.is_available():
        return
    original = TensorCircularBuffer.__init__

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        kwargs["pin_memory"] = False
        original(self, *args, **kwargs)

    TensorCircularBuffer.__init__ = __init__  # type: ignore[method-assign]


def build_experience_buffer() -> Any:
    """The buffer the learner collects trajectories into, over GAE."""
    from rlgym_learn_algos.ppo.experience_buffer import ExperienceBuffer
    from rlgym_learn_algos.ppo.gae_trajectory_processor import GAETrajectoryProcessor

    _buffers_need_no_pinning()
    return ExperienceBuffer(GAETrajectoryProcessor())


def trajectory_processor_config(config: ExperimentConfig) -> Any:
    """The trajectory processor's config, built from his values.

    The library wants its own model here, not a dict: passing the dict raises, so
    the values from `ppo.py` are validated into the model the library declares.
    """
    from rlgym_learn_algos.ppo.gae_trajectory_processor import GAETrajectoryProcessorConfigModel

    return GAETrajectoryProcessorConfigModel(**ppo.trajectory_processor_overrides(config.training.trajectory))


def build_agent_controller_config(config: ExperimentConfig) -> Any:
    """The controller's config, with his PPO values and trajectory values in it."""
    from rlgym_learn_algos.ppo.experience_buffer import ExperienceBufferConfigModel
    from rlgym_learn_algos.ppo.ppo_agent_controller import PPOAgentControllerConfigModel
    from rlgym_learn_algos.ppo.ppo_learner import PPOLearnerConfigModel

    device = _torch().device(config.training.device)
    settings: dict[str, Any] = {
        "run_name": config.name,
        "timesteps_per_iteration": config.training.timesteps_per_iteration,
        "learner_config": PPOLearnerConfigModel(
            device=device, **ppo.learner_parameters(config.training.ppo.overrides)
        ),
        "experience_buffer_config": ExperienceBufferConfigModel(
            trajectory_processor_config=trajectory_processor_config(config),
            # The library defaults this to a GPU; the experiment says which device
            # the run has, and a machine without one must not be asked for it.
            device=device,
        ),
    }
    if config.training.seed is not None:
        # Passed only when the experiment sets one, so a run without a seed gets
        # the library's own default rather than a number this app made up.
        settings["random_seed"] = config.training.seed
    return PPOAgentControllerConfigModel(**settings)
