from __future__ import annotations

from pathlib import Path

import pytest
from rocket_league_ai.config.io import ConfigError
from rocket_league_ai.config.models import TrainingConfig
from rocket_league_ai.config.presets import PRESET_TYPES, PresetStore


def test_save_list_load_round_trip(tmp_path: Path):
    store = PresetStore(tmp_path)
    info = store.save("training", "short run", TrainingConfig(target_iterations=10, parallel_envs=2))
    assert info.path.name == "short_run.json"
    assert [preset.name for preset in store.list("training")] == ["short_run"]
    assert store.load("training", "short run")["target_iterations"] == 10


def test_every_preset_type_accepts_its_own_defaults(tmp_path: Path):
    store = PresetStore(tmp_path)
    for kind, config_type in PRESET_TYPES.items():
        assert store.save(kind, "defaults", config_type()).path.exists()


def test_an_unusable_preset_is_refused(tmp_path: Path):
    store = PresetStore(tmp_path)
    with pytest.raises(ConfigError, match="not usable"):
        store.save("training", "bad", {"target_iterations": 0, "parallel_envs": 0})


def test_unknown_fields_and_types_are_refused(tmp_path: Path):
    store = PresetStore(tmp_path)
    with pytest.raises(ConfigError, match="unknown field"):
        store.save("training", "typo", {"target_iterations": 10, "parallel_env": 2})
    with pytest.raises(ConfigError, match="must be a int"):
        store.save("training", "wrong", {"target_iterations": "ten"})


def test_unknown_kind_is_refused(tmp_path: Path):
    store = PresetStore(tmp_path)
    with pytest.raises(ConfigError, match="unknown preset type"):
        store.list("nonsense")


def test_duplicate_rename_and_delete(tmp_path: Path):
    store = PresetStore(tmp_path)
    store.save("environment", "soccar", {"team_size": 1})
    store.duplicate("environment", "soccar", "soccar copy")
    assert {preset.name for preset in store.list("environment")} == {"soccar", "soccar_copy"}
    store.rename("environment", "soccar copy", "doubles")
    assert {preset.name for preset in store.list("environment")} == {"soccar", "doubles"}
    store.delete("environment", "soccar")
    assert [preset.name for preset in store.list("environment")] == ["doubles"]


def test_missing_preset_reports_the_name(tmp_path: Path):
    store = PresetStore(tmp_path)
    with pytest.raises(ConfigError, match="cannot read preset training/missing"):
        store.load("training", "missing")
