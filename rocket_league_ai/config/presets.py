"""Named configuration presets.

A preset is a validated piece of configuration stored as JSON: a training setup, a
PPO set, a reward configuration, an environment, an evaluation or an observer
setup. Saving validates against the dataclass it belongs to, so a preset that
cannot be used cannot be saved either.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rocket_league_ai.config.io import ConfigError, from_dict, to_dict
from rocket_league_ai.config.models import (
    EnvironmentConfig,
    EvaluationConfig,
    ObserverConfig,
    PPOConfig,
    RewardConfig,
    TrainingConfig,
)

PRESET_TYPES: dict[str, type] = {
    "training": TrainingConfig,
    "ppo": PPOConfig,
    "rewards": RewardConfig,
    "environment": EnvironmentConfig,
    "evaluation": EvaluationConfig,
    "observer": ObserverConfig,
}


@dataclass(frozen=True)
class PresetInfo:
    """One stored preset."""

    kind: str
    name: str
    path: Path


class PresetStore:
    """Presets on disk, one directory per kind."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _directory(self, kind: str) -> Path:
        if kind not in PRESET_TYPES:
            raise ConfigError(
                f"unknown preset type {kind!r}; known types are {', '.join(PRESET_TYPES)}"
            )
        return self.root / kind

    @staticmethod
    def _slug(name: str) -> str:
        slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in name.strip()).strip("_")
        if not slug:
            raise ConfigError("preset name must contain at least one letter or digit")
        return slug

    def list(self, kind: str) -> tuple[PresetInfo, ...]:
        directory = self._directory(kind)
        if not directory.is_dir():
            return ()
        return tuple(
            PresetInfo(kind=kind, name=path.stem, path=path)
            for path in sorted(directory.glob("*.json"))
        )

    def save(self, kind: str, name: str, data: dict[str, Any] | Any) -> PresetInfo:
        self._directory(kind)
        config_type = PRESET_TYPES[kind]
        payload = data if isinstance(data, dict) else to_dict(data)
        parsed = from_dict(config_type, payload, path=f"preset {kind}/{name}")
        issues = parsed.issues() if hasattr(parsed, "issues") else []
        if issues:
            raise ConfigError(f"preset {kind}/{name} is not usable: {'; '.join(issues)}")
        directory = self._directory(kind)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self._slug(name)}.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(path)
        return PresetInfo(kind=kind, name=path.stem, path=path)

    def load(self, kind: str, name: str) -> dict[str, Any]:
        path = self._directory(kind) / f"{self._slug(name)}.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise ConfigError(f"cannot read preset {kind}/{name}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise ConfigError(f"cannot parse preset {kind}/{name}: {exc}") from exc

    def duplicate(self, kind: str, name: str, new_name: str) -> PresetInfo:
        return self.save(kind, new_name, self.load(kind, name))

    def rename(self, kind: str, name: str, new_name: str) -> PresetInfo:
        info = self.duplicate(kind, name, new_name)
        self.delete(kind, name)
        return info

    def delete(self, kind: str, name: str) -> None:
        path = self._directory(kind) / f"{self._slug(name)}.json"
        try:
            path.unlink()
        except OSError as exc:
            raise ConfigError(f"cannot delete preset {kind}/{name}: {exc}") from exc
