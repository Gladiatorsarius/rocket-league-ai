"""State mutators that carry configuration the environment would otherwise ignore.

``GameConfig`` on the state holds the gravity multiplier the engine applies to
the arena, and nothing in a plain mutator chain sets it, so a configured gravity
was validated and then dropped. This mutator puts it on the state before the
engine reads it.
"""

from __future__ import annotations

from typing import Any

#: The engine's own gravity in Rocket League units, which a multiplier of 1 means.
DEFAULT_GRAVITY = 650.0


class GravityMutator:
    """Sets the state's gravity multiplier from a configured gravity."""

    def __init__(self, gravity: float = DEFAULT_GRAVITY) -> None:
        if gravity <= 0:
            raise ValueError("gravity must be positive")
        self.gravity = gravity
        self.multiplier = gravity / DEFAULT_GRAVITY

    def apply(self, state: Any, shared_info: dict[str, Any]) -> None:
        state.config.gravity = self.multiplier
