from __future__ import annotations

from pathlib import Path

import pytest
from rocket_league_ai.environment.training_packs import (
    PackError,
    TrainingPack,
    load_packs,
    pack_from_dict,
    pack_to_dict,
    packs_from_json,
    packs_json_file,
    packs_to_json,
    save_packs,
)


def test_a_pack_survives_a_round_trip_through_json():
    pack = TrainingPack(
        name="wall shot",
        weight=2.5,
        car=(-512.0, -2048.0, 17.0),
        teammates=((1024.0, -3072.0, 17.0),),
        opponents=((2048.0, 2560.0, 17.0), (-2048.0, 2560.0, 17.0)),
        ball=(-256.0, 3072.0, 93.15),
        ball_velocity=(0.0, -1200.0, 0.0),
        spread=64.0,
        velocity_spread=120.0,
        boost=50.0,
    )
    restored = pack_from_dict(pack_to_dict(pack))
    assert restored == pack


def test_a_pack_field_that_is_misspelled_is_refused_by_name():
    with pytest.raises(PackError, match=r"unknown field.*wieght"):
        pack_from_dict({"name": "x", "wieght": 2})


def test_a_pack_without_a_name_is_refused():
    with pytest.raises(PackError, match="no name"):
        pack_from_dict({"weight": 1.0})


def test_a_position_that_is_not_three_numbers_is_refused():
    with pytest.raises(PackError, match="three numbers"):
        pack_from_dict({"name": "x", "ball": [0, 0]})


def test_the_document_refuses_a_version_it_does_not_read():
    with pytest.raises(PackError, match="version 1"):
        packs_from_json({"version": 2, "packs": []})


def test_the_document_needs_a_packs_list():
    with pytest.raises(PackError, match="'packs' list"):
        packs_from_json({"version": 1})


def test_saving_and_loading_a_file_keeps_every_pack(tmp_path: Path):
    packs = [TrainingPack(name="one"), TrainingPack(name="two", weight=3.0)]
    path = save_packs(packs, tmp_path / "packs.json")
    assert load_packs(path) == tuple(packs)


def test_a_built_file_is_what_a_run_reads_when_it_exists(tmp_path: Path, monkeypatch):
    built = tmp_path / "packs.json"
    save_packs([TrainingPack(name="only this one")], built)
    monkeypatch.setattr(
        "rocket_league_ai.environment.training_packs.packs_json_file", lambda: built
    )
    assert [pack.name for pack in load_packs()] == ["only this one"]


def test_without_a_built_file_a_run_reads_the_owner_s_python(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "rocket_league_ai.environment.training_packs.packs_json_file", lambda: tmp_path / "missing.json"
    )
    assert [pack.name for pack in load_packs()] == ["kickoff", "ground shot", "empty goal", "air ball"]


def test_a_broken_built_file_names_the_file_and_the_reason(tmp_path: Path):
    path = tmp_path / "packs.json"
    path.write_text('{"version": 1, "packs": [{"name": "x", "ball": [0, 0]}]}', encoding="utf-8")
    with pytest.raises(PackError, match="three numbers"):
        load_packs(path)


def test_the_builder_writes_next_to_the_owner_s_packs_file():
    assert packs_json_file().name == "packs.json"
    assert packs_json_file().parent == packs_json_file().with_name("packs.py").parent


def test_two_packs_with_one_name_are_refused_before_anything_is_saved(tmp_path: Path):
    with pytest.raises(PackError, match="both called"):
        save_packs([TrainingPack(name="same"), TrainingPack(name="same")], tmp_path / "packs.json")
    assert not (tmp_path / "packs.json").exists()


def test_an_empty_list_is_a_valid_document():
    assert packs_to_json([]) == {"version": 1, "packs": []}
    assert packs_from_json({"version": 1, "packs": []}) == ()
