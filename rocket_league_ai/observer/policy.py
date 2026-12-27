"""Playing a published snapshot.

No network architecture is defined here. The experiment's configuration names an
actor implementation, the network registry builds it, and this module loads the
published weights into it. That keeps the observer on the same actor the trainer
uses without committing one.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

from rocket_league_ai.ai.registry import DiscoveryError, build_network, discover_networks
from rocket_league_ai.config.models import ExperimentConfig
from rocket_league_ai.observer.snapshot import CheckpointMetadata, load_snapshot

#: Keys a snapshot may wrap the actor's state dict in.
ACTOR_STATE_KEYS = ("actor", "policy")


class Spaces(Protocol):
    """The dimensions a network has to match, as the environment reports them."""

    @property
    def obs_dim(self) -> int: ...

    @property
    def action_dim(self) -> int: ...

    @property
    def action_space_type(self) -> str: ...

    def describe(self) -> str: ...


class SnapshotError(RuntimeError):
    """A snapshot that cannot be turned into the actor this environment needs."""


def _is_tensor_mapping(value: Any) -> bool:
    import torch

    return isinstance(value, Mapping) and bool(value) and all(torch.is_tensor(item) for item in value.values())


def extract_actor_state(payload: Any) -> Mapping[str, Any]:
    """The actor's state dict inside a loaded snapshot, or a clear error."""
    import torch

    if isinstance(payload, torch.nn.Module):
        raise SnapshotError(
            "the snapshot holds a pickled module; publish the actor's state dict instead so it can be loaded "
            "without executing code from a checkpoint"
        )
    if _is_tensor_mapping(payload):
        return payload
    if isinstance(payload, Mapping):
        for key in ACTOR_STATE_KEYS:
            if _is_tensor_mapping(payload.get(key)):
                return payload[key]
        raise SnapshotError(
            f"the snapshot holds a mapping with keys {sorted(map(str, payload))}; the observer expects the "
            f"actor's state dict, either at the top level or under one of {', '.join(ACTOR_STATE_KEYS)}"
        )
    raise SnapshotError(
        f"the snapshot holds {type(payload).__name__}; the observer expects the actor's state dict"
    )


class SnapshotPolicy:
    """Greedy actions from the actor a published snapshot holds."""

    def __init__(self, actor: Any, *, checkpoint_id: str, obs_dim: int, action_dim: int) -> None:
        self.actor = actor
        self.checkpoint_id = checkpoint_id
        self.obs_dim = obs_dim
        self.action_dim = action_dim

    @classmethod
    def from_snapshot(
        cls,
        config: ExperimentConfig,
        metadata: CheckpointMetadata,
        spaces: Spaces,
    ) -> SnapshotPolicy:
        """Build the configured actor and load the checkpoint's weights into it."""
        if metadata.obs_dim is not None and metadata.obs_dim != spaces.obs_dim:
            raise SnapshotError(
                f"checkpoint {metadata.id} was trained for {metadata.obs_dim} observations but this "
                f"environment produces {spaces.obs_dim}"
            )
        if metadata.action_dim is not None and metadata.action_dim != spaces.action_dim:
            raise SnapshotError(
                f"checkpoint {metadata.id} was trained for {metadata.action_dim} actions but this "
                f"environment has {spaces.action_dim}"
            )
        key = config.networks.actor
        if key is None or not key.strip():
            raise SnapshotError(
                "the experiment configuration does not select an actor network (networks.actor is empty), "
                "so the observer cannot build the network the snapshot belongs to"
            )
        try:
            entries = discover_networks(config.networks.search_paths)
        except DiscoveryError as exc:
            raise SnapshotError(f"the actor search paths could not be loaded: {exc}") from exc
        actors = [entry for entry in entries if entry.role == "actor"]
        entry = next((candidate for candidate in actors if candidate.key == key), None)
        if entry is None:
            available = ", ".join(candidate.key for candidate in actors) or "none"
            raise SnapshotError(
                f"the configured actor {key!r} was not found in the network search paths; available actors: {available}"
            )

        import torch

        actor = build_network(entry, spaces.obs_dim, spaces.action_dim)
        state = extract_actor_state(load_snapshot(metadata))
        try:
            actor.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise SnapshotError(
                f"checkpoint {metadata.id} does not fit the actor {key!r} for {spaces.describe()}: {exc}"
            ) from exc
        actor.eval()
        for parameter in actor.parameters():
            parameter.requires_grad_(False)
        with torch.no_grad():
            probe = actor(torch.zeros(1, spaces.obs_dim))
        output_dimension = int(probe.shape[-1])
        if output_dimension != spaces.action_dim:
            raise SnapshotError(
                f"checkpoint {metadata.id} produces {output_dimension} outputs but the environment has "
                f"{spaces.action_dim} actions"
            )
        return cls(actor, checkpoint_id=metadata.id, obs_dim=spaces.obs_dim, action_dim=spaces.action_dim)

    def act(self, observation: Any) -> Any:
        """The action the actor prefers for one observation.

        RLGym's lookup table takes one index per agent as an array, not a bare
        int, so the choice is returned in that shape.
        """
        import numpy as np
        import torch

        with torch.no_grad():
            tensor = torch.as_tensor(observation, dtype=torch.float32).reshape(1, self.obs_dim)
            output = self.actor(tensor)
            index = int(output.argmax(dim=-1).item())
        return np.asarray([index], dtype=np.int64)
