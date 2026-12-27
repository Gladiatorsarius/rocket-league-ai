"""Published checkpoints and the policy built from one.

These tests run without RLViser, without RocketSim and without a GPU: a snapshot
is a small state dict of a stand-in actor, and the experiment directory is a
throwaway one built by the ``make_experiment`` fixture.
"""

from __future__ import annotations

import json

import pytest
from rocket_league_ai.environment.factory import EnvironmentSpaces
from rocket_league_ai.observer.policy import SnapshotError, SnapshotPolicy, extract_actor_state
from rocket_league_ai.observer.snapshot import (
    CheckpointError,
    list_published,
    load_snapshot,
    read_metadata,
    resolve_checkpoint,
)
from tests.fixtures.standins import build_actor


def state_dict(obs_dim: int = 4, action_dim: int = 3):
    return build_actor(obs_dim, action_dim).state_dict()


def test_the_newest_published_checkpoint_is_resolved_from_latest(make_experiment):
    experiment = make_experiment()
    experiment.write_checkpoint("ckpt-0001", iteration=10)
    experiment.write_checkpoint("ckpt-0002", iteration=20)

    metadata = resolve_checkpoint(experiment.checkpoints, experiment=experiment.config.name)

    assert metadata.id == "ckpt-0002"
    assert metadata.iteration == 20
    assert metadata.experiment == experiment.config.name
    assert metadata.snapshot_path.name == "snapshot.pt"


def test_a_named_checkpoint_wins_over_latest(make_experiment):
    experiment = make_experiment()
    experiment.write_checkpoint("ckpt-0001", iteration=10)
    experiment.write_checkpoint("ckpt-0002", iteration=20)

    metadata = resolve_checkpoint(experiment.checkpoints, "ckpt-0001", experiment=experiment.config.name)

    assert metadata.id == "ckpt-0001"


def test_no_published_checkpoint_is_an_explained_error(make_experiment):
    experiment = make_experiment()

    with pytest.raises(CheckpointError, match="no checkpoint has been published"):
        resolve_checkpoint(experiment.checkpoints)


def test_latest_naming_a_missing_directory_is_explained(make_experiment):
    experiment = make_experiment()
    experiment.write_checkpoint("ckpt-0001", publish=False)
    (experiment.checkpoints / "LATEST").write_text("ckpt-0009\n", encoding="utf-8")

    with pytest.raises(CheckpointError, match="ckpt-0009"):
        resolve_checkpoint(experiment.checkpoints)


def test_a_checkpoint_still_being_written_is_never_read(make_experiment):
    experiment = make_experiment()
    directory = experiment.write_checkpoint(".tmp-ckpt-0003", publish=False)

    assert list_published(experiment.checkpoints) == ()
    with pytest.raises(CheckpointError, match=r"still being written"):
        read_metadata(directory)


def test_metadata_validation_names_what_is_missing(make_experiment):
    experiment = make_experiment()
    directory = experiment.write_checkpoint("ckpt-0001")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    del metadata["architecture"]
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(CheckpointError, match="architecture"):
        read_metadata(directory)


def test_a_metadata_id_that_disagrees_with_its_directory_is_refused(make_experiment):
    experiment = make_experiment()
    directory = experiment.write_checkpoint("ckpt-0001", metadata_overrides={"id": "ckpt-0007"})

    with pytest.raises(CheckpointError, match="must agree"):
        read_metadata(directory)


def test_a_checkpoint_from_another_experiment_is_refused(make_experiment):
    experiment = make_experiment()
    directory = experiment.write_checkpoint("ckpt-0001")

    with pytest.raises(CheckpointError, match="belongs to experiment"):
        read_metadata(directory, experiment="some-other-experiment")


def test_a_checkpoint_without_a_snapshot_is_refused_before_anything_is_built(make_experiment):
    experiment = make_experiment()
    directory = experiment.write_checkpoint("ckpt-0001")
    (directory / "snapshot.pt").unlink()

    with pytest.raises(CheckpointError, match=r"snapshot\.pt"):
        read_metadata(directory)


def test_the_snapshot_loads_as_plain_tensors(make_experiment):
    experiment = make_experiment()
    weights = state_dict()
    directory = experiment.write_checkpoint("ckpt-0001", state_dict=weights)

    payload = load_snapshot(read_metadata(directory))

    assert set(payload) == set(weights)
    assert all(hasattr(value, "shape") for value in payload.values())


def test_a_pickled_module_is_refused_instead_of_executed(make_experiment, tmp_path):
    import torch

    experiment = make_experiment()
    module = build_actor(4, 3)
    pickled = tmp_path / "module.pt"
    torch.save(module, pickled)
    directory = experiment.write_checkpoint("ckpt-0001", snapshot_bytes=pickled.read_bytes())

    with pytest.raises(CheckpointError, match="plain tensors"):
        load_snapshot(read_metadata(directory))


def test_an_actor_state_dict_under_a_named_key_is_accepted():
    state = state_dict()

    assert extract_actor_state({"actor": state}) is state
    assert extract_actor_state(state) is state


def test_an_unexpected_snapshot_shape_names_what_it_found():
    with pytest.raises(SnapshotError, match="keys"):
        extract_actor_state({"critic": {"weight": 1}, "extra": 2})


def test_the_policy_plays_the_configured_actor(make_experiment):
    experiment = make_experiment()
    weights = state_dict(4, 3)
    directory = experiment.write_checkpoint("ckpt-0001", state_dict=weights)
    metadata = read_metadata(directory)

    policy = SnapshotPolicy.from_snapshot(
        experiment.config, metadata, EnvironmentSpaces(obs_dim=4, action_dim=3, action_space_type="discrete")
    )

    action = policy.act([0.1, 0.2, 0.3, 0.4])
    # RLGym's lookup table wants one index per agent as an array.
    assert action.shape == (1,)
    assert 0 <= int(action[0]) < 3
    assert policy.checkpoint_id == "ckpt-0001"


def test_the_architecture_object_the_contract_publishes_is_understood(make_experiment):
    experiment = make_experiment()
    directory = experiment.write_checkpoint(
        "ckpt-0001",
        metadata_overrides={
            "architecture": {
                "actor": "standins:build_actor",
                "critic": "standins:build_critic",
                "obs_dim": 4,
                "action_dim": 3,
                "action_space": "discrete",
            }
        },
    )

    metadata = read_metadata(directory)

    assert metadata.obs_dim == 4
    assert metadata.action_dim == 3
    assert "obs 4, action 3" in metadata.architecture
    assert "discrete" in metadata.architecture


def test_a_checkpoint_for_other_dimensions_is_refused_before_the_actor_is_built(make_experiment):
    experiment = make_experiment()
    directory = experiment.write_checkpoint(
        "ckpt-0001",
        metadata_overrides={
            "architecture": {
                "actor": "standins:build_actor",
                "obs_dim": 92,
                "action_dim": 90,
                "action_space": "discrete",
            }
        },
    )

    with pytest.raises(SnapshotError, match="92 observations"):
        SnapshotPolicy.from_snapshot(
            experiment.config,
            read_metadata(directory),
            EnvironmentSpaces(obs_dim=4, action_dim=3, action_space_type="discrete"),
        )


def test_a_snapshot_that_does_not_fit_the_actor_is_refused(make_experiment):
    experiment = make_experiment()
    directory = experiment.write_checkpoint("ckpt-0001", state_dict=state_dict(4, 3))
    metadata = read_metadata(directory)

    with pytest.raises(SnapshotError, match="does not fit the actor"):
        SnapshotPolicy.from_snapshot(
            experiment.config, metadata, EnvironmentSpaces(obs_dim=8, action_dim=3, action_space_type="discrete")
        )


def test_an_experiment_without_an_actor_selection_says_so(make_experiment):
    experiment = make_experiment(actor=None)
    directory = experiment.write_checkpoint("ckpt-0001", state_dict=state_dict())

    with pytest.raises(SnapshotError, match="does not select an actor"):
        SnapshotPolicy.from_snapshot(
            experiment.config,
            read_metadata(directory),
            EnvironmentSpaces(obs_dim=4, action_dim=3, action_space_type="discrete"),
        )


def test_an_unknown_actor_key_lists_what_was_discovered(make_experiment):
    experiment = make_experiment(actor="standins:build_actor_v2")
    directory = experiment.write_checkpoint("ckpt-0001", state_dict=state_dict())

    with pytest.raises(SnapshotError, match="standins:build_actor"):
        SnapshotPolicy.from_snapshot(
            experiment.config,
            read_metadata(directory),
            EnvironmentSpaces(obs_dim=4, action_dim=3, action_space_type="discrete"),
        )
