from __future__ import annotations

import inspect

import pytest
from rocket_league_ai.ai.registry import (
    DiscoveryError,
    build_network,
    describe_network,
    discover_networks,
)
from rocket_league_ai.config.models import RewardComponentConfig, RewardConfig
from rocket_league_ai.rewards.registry import (
    CompositeReward,
    RewardRegistryError,
    build_reward_function,
    discover_rewards,
)

FIXTURES = ("tests/fixtures",)


def test_networks_are_discovered_with_metadata():
    entries = discover_networks(FIXTURES)
    assert {entry.role for entry in entries} == {"actor", "critic"}
    assert all(entry.module_name == "standins" for entry in entries)
    assert all(entry.description for entry in entries)


def test_empty_registry_is_a_valid_state(tmp_path):
    assert discover_networks((str(tmp_path),)) == ()
    assert discover_rewards((str(tmp_path),)) == ()


def test_missing_directory_is_ignored():
    assert discover_networks(("does/not/exist",)) == ()


def test_a_module_that_cannot_import_is_reported_not_swallowed(tmp_path):
    broken = tmp_path / "broken_module.py"
    broken.write_text("raise RuntimeError('boom')\n")
    with pytest.raises(DiscoveryError, match="cannot import broken_module"):
        discover_networks((str(tmp_path),))


def test_built_actor_reports_its_shape():
    entry = next(entry for entry in discover_networks(FIXTURES) if entry.role == "actor")
    actor = build_network(entry, obs_dim=8, action_dim=5)
    info = describe_network(actor, obs_dim=8, action_dim=5)
    assert info["output_dimension"] == 5
    assert info["compatible"] is True
    assert info["parameter_count"] and info["parameter_count"] > 0


def test_rewards_are_discovered_with_parameters():
    by_name = {entry.name: entry for entry in discover_rewards(FIXTURES)}
    assert set(by_name) == {"constant", "zero"}
    assert by_name["constant"].category == "test"
    assert by_name["constant"].params == ("value",)
    assert by_name["constant"].default_weight == 1.0


def test_reward_function_sums_weighted_components():
    config = RewardConfig(
        components=(
            RewardComponentConfig(name="constant", weight=2.0, params={"value": 0.5}),
            RewardComponentConfig(name="zero", weight=10.0),
        ),
        search_paths=FIXTURES,
    )
    reward = build_reward_function(config)
    assert isinstance(reward, CompositeReward)
    assert reward.names == ["constant", "zero"]
    assert reward.get_rewards(["a", "b"], state=None, is_terminated={}, is_truncated={}, shared_info={}) == {
        "a": 1.0,
        "b": 1.0,
    }


def test_disabled_components_are_not_built():
    config = RewardConfig(
        components=(
            RewardComponentConfig(name="constant", weight=2.0, params={"value": 0.5}),
            RewardComponentConfig(name="zero", enabled=False),
        ),
        search_paths=FIXTURES,
    )
    assert build_reward_function(config).names == ["constant"]


def test_unknown_component_or_parameter_is_refused():
    with pytest.raises(RewardRegistryError, match="no reward component named"):
        build_reward_function(
            RewardConfig(components=(RewardComponentConfig(name="nope"),), search_paths=FIXTURES)
        )
    with pytest.raises(RewardRegistryError, match="does not accept value"):
        build_reward_function(
            RewardConfig(
                components=(RewardComponentConfig(name="zero", params={"value": 1.0}),),
                search_paths=FIXTURES,
            )
        )


def test_empty_registry_refuses_to_train_instead_of_training_on_zero(tmp_path):
    with pytest.raises(RewardRegistryError, match="no reward components are registered"):
        build_reward_function(RewardConfig(search_paths=(str(tmp_path),)))


def test_all_disabled_refuses_to_train():
    config = RewardConfig(
        components=(RewardComponentConfig(name="constant", enabled=False),), search_paths=FIXTURES
    )
    with pytest.raises(RewardRegistryError, match="every configured reward component is disabled"):
        build_reward_function(config)


def test_non_finite_component_value_is_refused():
    class Broken:
        def __call__(self, state, shared_info):
            return float("nan")

    with pytest.raises(RewardRegistryError, match="non-finite"):
        CompositeReward([("broken", Broken())]).get_rewards(
            ["a"], state=None, is_terminated={}, is_truncated={}, shared_info={}
        )


def test_reward_signature_matches_rlgym_two():
    from rlgym.api import RewardFunction

    ours = inspect.signature(CompositeReward.get_rewards).parameters
    theirs = inspect.signature(RewardFunction.get_rewards).parameters
    assert list(ours) == list(theirs)
    assert list(ours) == ["self", "agents", "state", "is_terminated", "is_truncated", "shared_info"]


def test_component_that_declares_the_flags_receives_them():
    seen: dict[str, object] = {}

    class FlagAware:
        def __call__(self, state, is_terminated, is_truncated, shared_info):
            seen["terminated"] = is_terminated
            seen["truncated"] = is_truncated
            return 0.25

    class Simple:
        def __call__(self, state, shared_info):
            return 0.5

    reward = CompositeReward([("flag_aware", FlagAware()), ("simple", Simple())])
    result = reward.get_rewards(
        ["a"], state=None, is_terminated={"a": True}, is_truncated={"a": False}, shared_info={}
    )

    assert result == {"a": 0.75}
    assert seen == {"terminated": {"a": True}, "truncated": {"a": False}}
