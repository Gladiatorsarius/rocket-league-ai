"""Reading, writing and validating experiment configuration files."""

from __future__ import annotations

import json
from dataclasses import MISSING, fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

from rocket_league_ai.config.models import ExperimentConfig


class ConfigError(ValueError):
    """A configuration file that cannot be read, parsed or understood."""


def to_dict(value: Any) -> Any:
    """Turn a configuration dataclass into plain JSON-serialisable data."""
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: to_dict(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, (tuple, list)):
        return [to_dict(item) for item in value]
    if isinstance(value, dict):
        return {str(key): to_dict(item) for key, item in value.items()}
    return value


def _convert(annotation: Any, raw: Any, path: str) -> Any:
    origin = get_origin(annotation)
    if origin is tuple:
        args = get_args(annotation)
        item_type = args[0] if args else Any
        if not isinstance(raw, list):
            raise ConfigError(f"{path} must be a list")
        return tuple(_convert(item_type, item, f"{path}[{index}]") for index, item in enumerate(raw))
    if origin is dict:
        if not isinstance(raw, dict):
            raise ConfigError(f"{path} must be an object")
        args = get_args(annotation)
        value_type = args[1] if len(args) == 2 else Any
        return {str(key): _convert(value_type, item, f"{path}.{key}") for key, item in raw.items()}
    if origin is not None and type(None) in get_args(annotation):  # Optional[X]
        if raw is None:
            return None
        inner = [arg for arg in get_args(annotation) if arg is not type(None)]
        return _convert(inner[0], raw, path) if inner else raw
    if isinstance(annotation, type) and is_dataclass(annotation):
        return from_dict(annotation, raw, path)
    if annotation in (str, int, float, bool):
        if isinstance(raw, bool) and annotation is not bool:
            raise ConfigError(f"{path} must be a {annotation.__name__}, not a boolean")
        if not isinstance(raw, annotation):
            raise ConfigError(f"{path} must be a {annotation.__name__}")
        return raw
    return raw


def from_dict(config_type: type, data: Any, path: str = "config") -> Any:
    """Build a configuration dataclass from parsed data, rejecting bad shapes."""
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must be an object")
    hints = get_type_hints(config_type)
    known = {field.name for field in fields(config_type)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(f"{path}: unknown field(s) {', '.join(unknown)}")
    kwargs: dict[str, Any] = {}
    for field in fields(config_type):
        if field.name not in data:
            if field.default is MISSING and field.default_factory is MISSING:
                raise ConfigError(f"{path}.{field.name} is required")
            continue
        kwargs[field.name] = _convert(hints[field.name], data[field.name], f"{path}.{field.name}")
    return config_type(**kwargs)


def load_config(path: str | Path) -> ExperimentConfig:
    """Read an experiment configuration from JSON (or YAML when PyYAML is installed)."""
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read {file_path}: {exc}") from exc
    data: Any
    if file_path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ConfigError("YAML configuration needs PyYAML installed") from exc
        try:
            data = yaml.safe_load(text)
        except Exception as exc:  # pragma: no cover - PyYAML's error types vary
            raise ConfigError(f"cannot parse {file_path}: {exc}") from exc
    else:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"cannot parse {file_path}: {exc}") from exc
    return from_dict(ExperimentConfig, data)


def save_config(config: ExperimentConfig, path: str | Path) -> Path:
    """Write a configuration as JSON, replacing the file atomically."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(to_dict(config), indent=2, sort_keys=True) + "\n"
    tmp_path = file_path.with_suffix(file_path.suffix + ".tmp")
    tmp_path.write_text(payload, encoding="utf-8")
    tmp_path.replace(file_path)
    return file_path


def _slug(name: str) -> str:
    cleaned = [character if character.isalnum() or character in "-_" else "_" for character in name.strip()]
    slug = "".join(cleaned).strip("_")
    if not slug:
        raise ConfigError("experiment name must contain at least one letter or digit")
    return slug


def experiment_paths(root: str | Path, name: str) -> dict[str, Path]:
    """The standard layout for one experiment inside the experiments directory."""
    base = Path(root) / _slug(name)
    return {
        "root": base,
        "config": base / "config.json",
        "metadata": base / "metadata.json",
        "checkpoints": base / "checkpoints",
        "metrics": base / "metrics",
        "evaluations": base / "evaluations",
        "logs": base / "logs",
    }


def create_experiment_layout(root: str | Path, config: ExperimentConfig) -> dict[str, Path]:
    """Create the experiment directories and freeze the configuration snapshot."""
    paths = experiment_paths(root, config.name)
    for key in ("checkpoints", "metrics", "evaluations", "logs"):
        paths[key].mkdir(parents=True, exist_ok=True)
    if not paths["config"].exists():
        save_config(config, paths["config"])
    return paths
