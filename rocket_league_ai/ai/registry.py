"""Discovery of Actor and Critic implementations.

The network code belongs to whoever writes the models: this module only finds
it, describes it and builds it. Nothing is committed here, and an empty search
path is a normal, valid state.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

ROLE_BUILDERS = {"actor": "build_actor", "critic": "build_critic"}


@dataclass(frozen=True)
class NetworkEntry:
    """One discovered network implementation."""

    key: str
    role: str
    module_name: str
    path: str
    description: str = ""

    @property
    def label(self) -> str:
        return f"{self.module_name} ({self.role})"


class DiscoveryError(RuntimeError):
    """A module in a search path could not be imported."""


def _import_file(file_path: Path) -> ModuleType:
    module_name = f"rocket_league_ai_discovered_{file_path.stem}_{abs(hash(str(file_path))) % 1000000}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise DiscoveryError(f"cannot load {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(module_name, None)
        raise DiscoveryError(f"cannot import {file_path.name}: {exc}") from exc
    return module


def load_modules(search_paths: tuple[str, ...] | list[str]) -> list[ModuleType]:
    """Import every Python module in the given directories, in a stable order."""
    modules: list[ModuleType] = []
    for raw_path in search_paths:
        directory = Path(raw_path).expanduser().resolve()
        if not directory.is_dir():
            continue
        for file_path in sorted(directory.glob("*.py")):
            if file_path.name.startswith("_"):
                continue
            modules.append(_import_file(file_path))
    return modules


def discover_networks(search_paths: tuple[str, ...] | list[str] = ()) -> tuple[NetworkEntry, ...]:
    """Find every build_actor / build_critic function in the search paths."""
    entries: list[NetworkEntry] = []
    for module in load_modules(search_paths):
        module_path = Path(module.__file__) if module.__file__ else None
        for role, function_name in ROLE_BUILDERS.items():
            builder = getattr(module, function_name, None)
            if not callable(builder) or getattr(builder, "__module__", None) != module.__name__:
                continue
            entries.append(
                NetworkEntry(
                    key=f"{module_path.stem}:{function_name}" if module_path else f"{module.__name__}:{function_name}",
                    role=role,
                    module_name=module_path.stem if module_path else module.__name__,
                    path=str(module_path or ""),
                    description=str(getattr(module, "DESCRIPTION", "") or ""),
                )
            )
    return tuple(sorted(entries, key=lambda entry: (entry.role, entry.key)))


def build_network(entry: NetworkEntry, obs_dim: int, action_dim: int) -> Any:
    """Build the network an entry points at, for the given observation and action size."""
    if not entry.path:
        raise LookupError(f"network entry {entry.key} has no module path")
    module = _import_file(Path(entry.path))
    builder = getattr(module, ROLE_BUILDERS[entry.role], None)
    if not callable(builder):
        raise LookupError(f"{entry.key} has no {ROLE_BUILDERS[entry.role]} function")
    return builder(obs_dim, action_dim) if entry.role == "actor" else builder(obs_dim)


def describe_network(network: Any, obs_dim: int, action_dim: int) -> dict[str, Any]:
    """Metadata the GUI and the compatibility check need, without guessing."""
    info: dict[str, Any] = {
        "parameter_count": None,
        "output_dimension": None,
        "compatible": False,
        "notes": "",
    }
    parameters = getattr(network, "parameters", None)
    if callable(parameters):
        try:
            info["parameter_count"] = int(sum(parameter.numel() for parameter in parameters()))
        except Exception as exc:  # a broken module's own error
            info["notes"] = f"could not count parameters: {exc}"
    try:
        import torch

        with torch.no_grad():
            probe = network(torch.zeros(1, obs_dim))
        info["output_dimension"] = int(probe.shape[-1])
        info["compatible"] = info["output_dimension"] in (action_dim, 1)
    except Exception as exc:
        info["notes"] = f"could not run a forward pass: {exc}"
    return info
