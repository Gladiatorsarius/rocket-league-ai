from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from rocket_league_ai.training.checkpoints import (
    ARCHITECTURE_FIELDS,
    LATEST_FILE,
    METADATA_FILE,
    SNAPSHOT_FILE,
    STATE_FILE,
    Architecture,
    CheckpointError,
    CheckpointManager,
    CheckpointMetadata,
    new_metadata,
)

ARCH = Architecture(
    actor="standins:build_actor",
    critic="standins:build_critic",
    obs_dim=92,
    action_dim=90,
    action_space="discrete",
)


def weights(value: float = 0.0) -> dict[str, object]:
    return {"actor.weight": torch.full((2, 3), value), "iteration": torch.tensor(1)}


def publish(manager: CheckpointManager, checkpoint_id: str, iteration: int, best: bool = False) -> None:
    metadata = new_metadata(checkpoint_id, "baseline", iteration, iteration * 1024, ARCH, is_best=best)
    manager.publish(metadata, state=weights(iteration), snapshot=weights(iteration))


def test_publish_then_list_and_latest(tmp_path: Path):
    manager = CheckpointManager(tmp_path)
    publish(manager, "iter-0001", 1)
    publish(manager, "iter-0002", 2)

    assert manager.ids() == ("iter-0002", "iter-0001")
    assert manager.latest_id() == "iter-0002"
    directory = manager.path("iter-0002")
    assert (directory / STATE_FILE).is_file()
    assert (directory / SNAPSHOT_FILE).is_file()
    assert (directory / METADATA_FILE).is_file()


def test_metadata_is_written_in_the_shape_readers_expect(tmp_path: Path):
    manager = CheckpointManager(tmp_path)
    publish(manager, "iter-0001", 1)
    document = json.loads((manager.path("iter-0001") / METADATA_FILE).read_text())

    architecture = document["architecture"]
    assert isinstance(architecture, dict), "the architecture field must be an object, not a string"
    assert set(architecture) == set(ARCHITECTURE_FIELDS)
    assert architecture == {
        "actor": "standins:build_actor",
        "critic": "standins:build_critic",
        "obs_dim": 92,
        "action_dim": 90,
        "action_space": "discrete",
    }
    assert CheckpointMetadata.from_dict(document).architecture == ARCH


def test_a_bare_string_architecture_is_refused_by_name():
    with pytest.raises(CheckpointError, match="architecture must be an object"):
        Architecture.from_dict("standins:build_actor")
    with pytest.raises(CheckpointError, match="missing action_space"):
        Architecture.from_dict({"actor": "a", "critic": "c", "obs_dim": 1, "action_dim": 2})


def test_publishing_over_an_existing_checkpoint_is_refused(tmp_path: Path):
    manager = CheckpointManager(tmp_path)
    publish(manager, "iter-0001", 1)
    with pytest.raises(CheckpointError, match="already exists"):
        publish(manager, "iter-0001", 1)


def test_an_id_that_escapes_the_directory_is_refused(tmp_path: Path):
    manager = CheckpointManager(tmp_path)
    with pytest.raises(CheckpointError, match="not a plain name"):
        publish(manager, "../escape", 1)
    with pytest.raises(CheckpointError, match="not a plain name"):
        manager.load_metadata("a/b")


def test_a_failed_publish_leaves_nothing_visible(tmp_path: Path):
    manager = CheckpointManager(tmp_path)
    publish(manager, "iter-0001", 1)
    metadata = new_metadata("iter-0002", "baseline", 2, 2048, ARCH)

    class Unserialisable:
        pass

    with pytest.raises((RuntimeError, TypeError, AttributeError, CheckpointError)):
        manager.publish(metadata, state={"bad": Unserialisable()}, snapshot=weights())
    assert manager.ids() == ("iter-0001",)
    assert manager.latest_id() == "iter-0001"
    assert not (tmp_path / ".tmp-iter-0002").exists()


def test_validate_catches_a_missing_or_empty_file(tmp_path: Path):
    manager = CheckpointManager(tmp_path)
    publish(manager, "iter-0001", 1)
    (manager.path("iter-0001") / SNAPSHOT_FILE).unlink()
    with pytest.raises(CheckpointError, match=r"missing snapshot\.pt"):
        manager.validate("iter-0001")


def test_validate_catches_an_architecture_mismatch(tmp_path: Path):
    manager = CheckpointManager(tmp_path)
    publish(manager, "iter-0001", 1)
    other = Architecture(
        actor="other:build_actor",
        critic="other:build_critic",
        obs_dim=89,
        action_dim=8,
        action_space="discrete",
    )
    with pytest.raises(CheckpointError, match=r"does not match this reader") as error:
        manager.validate("iter-0001", expected=other)
    message = str(error.value)
    assert "actor" in message and "obs_dim 92 != 89" in message
    assert manager.validate("iter-0001", expected=ARCH).iteration == 1


def test_prune_keeps_the_newest_and_the_best(tmp_path: Path):
    manager = CheckpointManager(tmp_path)
    for iteration in range(1, 6):
        publish(manager, f"iter-{iteration:04d}", iteration)
    manager.mark_best("iter-0002")

    deleted = manager.prune(keep_latest=2)
    # the newest two are kept by count, and the best one is kept on top of that
    assert set(deleted) == {"iter-0001", "iter-0003"}
    assert set(manager.ids()) == {"iter-0002", "iter-0004", "iter-0005"}
    assert manager.best_id() == "iter-0002"


def test_mark_best_persists_and_can_be_cleared(tmp_path: Path):
    manager = CheckpointManager(tmp_path)
    publish(manager, "iter-0001", 1)
    assert manager.best_id() is None
    manager.mark_best("iter-0001")
    assert manager.best_id() == "iter-0001"
    manager.mark_best("iter-0001", best=False)
    assert manager.best_id() is None


def test_snapshot_loads_without_optimiser_state(tmp_path: Path):
    manager = CheckpointManager(tmp_path)
    publish(manager, "iter-0001", 3)
    snapshot = manager.load_snapshot("iter-0001")
    assert set(snapshot) == {"actor.weight", "iteration"}
    assert torch.equal(snapshot["iteration"], torch.tensor(1))


def test_unknown_checkpoint_names_the_id(tmp_path: Path):
    manager = CheckpointManager(tmp_path)
    with pytest.raises(CheckpointError, match="ghost"):
        manager.load_metadata("ghost")


def test_latest_pointer_is_a_plain_id(tmp_path: Path):
    manager = CheckpointManager(tmp_path)
    publish(manager, "iter-0007", 7)
    assert (tmp_path / LATEST_FILE).read_text().strip() == "iter-0007"
