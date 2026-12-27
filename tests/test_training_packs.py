from __future__ import annotations

import random

import numpy as np
import pytest
from rocket_league_ai.config.models import EnvironmentConfig, RewardComponentConfig, RewardConfig
from rocket_league_ai.environment.factory import OBSERVATION_CARS_PER_TEAM, build_env, probe_spaces
from rocket_league_ai.environment.process import environment_builder
from rocket_league_ai.environment.training_packs import (
    BALL_RESTING_HEIGHT,
    MAX_TEAM_SIZE,
    PackError,
    TrainingPack,
    TrainingPackMutator,
    check_packs,
    load_packs,
)
from rocket_league_ai.rewards.registry import build_reward_function

FIXTURES = ("tests/fixtures",)


def reward_function():
    return build_reward_function(
        RewardConfig(
            components=(RewardComponentConfig(name="constant", weight=1.0, params={"value": 0.5}),),
            search_paths=FIXTURES,
        )
    )


def training_env(*packs: TrainingPack):
    return build_env(EnvironmentConfig(), reward_function(), packs=packs)


def agent_of(env):
    return next(iter(env.reset()))


def test_the_packs_the_repository_ships_with_are_usable():
    packs = load_packs()
    names = [pack.name for pack in packs]
    assert names == ["kickoff", "ground shot", "empty goal", "air ball"]
    assert all(pack.weight > 0 for pack in packs)


def test_the_ball_resting_height_is_the_library_s_own():
    from rlgym.rocket_league.common_values import BALL_RESTING_HEIGHT as LIBRARY_HEIGHT

    assert BALL_RESTING_HEIGHT == LIBRARY_HEIGHT


def test_a_pack_is_refused_for_a_reason_it_names():
    problems = TrainingPack(name="", weight=0).issues()
    assert any("needs a name" in problem for problem in problems)
    assert any("weight" in problem for problem in problems)
    with pytest.raises(PackError, match="three numbers"):
        check_packs([TrainingPack(name="bad ball", ball=(0, 0))])  # type: ignore[arg-type]


def test_a_pack_cannot_field_more_cars_than_the_observation_has_room_for():
    too_many_teammates = TrainingPack(name="crowded", teammates=((0, 0, 17),) * MAX_TEAM_SIZE)
    assert any("teammates" in problem for problem in too_many_teammates.issues())
    too_many_opponents = TrainingPack(name="crowded", opponents=((0, 0, 17),) * (MAX_TEAM_SIZE + 1))
    assert any("opponents" in problem for problem in too_many_opponents.issues())


def test_two_packs_with_one_name_are_refused():
    with pytest.raises(PackError, match="both called"):
        check_packs([TrainingPack(name="same"), TrainingPack(name="same")])


def test_a_broken_packs_file_is_reported_with_its_reason(tmp_path):
    broken = tmp_path / "packs.py"
    broken.write_text("PACKS = [\n", encoding="utf-8")
    with pytest.raises(PackError, match="cannot read the training packs"):
        load_packs(broken)
    empty = tmp_path / "empty.py"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(PackError, match="no PACKS list"):
        load_packs(empty)


def test_a_packs_file_with_no_packs_is_valid_and_means_kickoff_only(tmp_path):
    path = tmp_path / "packs.py"
    path.write_text("PACKS = []\n", encoding="utf-8")
    assert load_packs(path) == ()


def test_a_pack_puts_the_ball_and_the_cars_where_it_says():
    pack = TrainingPack(
        name="exact",
        car=(-256.0, -3072.0, 17.0),
        opponents=(),
        ball=(0.0, -2048.0, BALL_RESTING_HEIGHT),
        ball_velocity=(0.0, 1000.0, 0.0),
    )
    env = training_env(pack)
    agent = agent_of(env)
    assert env.state.ball.position[:2] == pytest.approx([0.0, -2048.0], abs=1.0)
    assert env.state.ball.linear_velocity[1] == pytest.approx(1000.0, abs=1e-3)
    assert len(env.agents) == 1, "a pack with no opponents fields one car"
    car = env.state.cars[agent]
    assert car.physics.position[:2] == pytest.approx([-256.0, -3072.0], abs=1.0)
    assert car.boost_amount == pytest.approx(33.3)
    env.close()


def test_every_car_starts_facing_the_ball():
    pack = TrainingPack(
        name="facing",
        car=(-2048.0, -2560.0, 17.0),
        teammates=((2048.0, -2560.0, 17.0),),
        opponents=((2048.0, 2560.0, 17.0),),
        ball=(0.0, 0.0, BALL_RESTING_HEIGHT),
    )
    env = training_env(pack)
    agent_of(env)
    ball = env.state.ball.position
    for car in env.state.cars.values():
        to_ball = ball - car.physics.position
        to_ball = to_ball / np.linalg.norm(to_ball)
        forward = car.physics.rotation_mtx[:, 0]
        assert float(np.dot(forward, to_ball)) > 0.99
    env.close()


def test_the_observation_is_the_same_size_whatever_layout_a_pack_fields():
    packs = (
        TrainingPack(name="alone", opponents=()),
        TrainingPack(name="two", teammates=((2048.0, -2560.0, 17.0),), opponents=((2048.0, 2560.0, 17.0),)),
        TrainingPack(
            name="three",
            teammates=((2048.0, -2560.0, 17.0), (-256.0, -3840.0, 17.0)),
            opponents=((2048.0, 2560.0, 17.0), (-2048.0, 2560.0, 17.0), (256.0, 3840.0, 17.0)),
        ),
    )
    env = training_env(*packs)
    spaces = probe_spaces(env)
    assert spaces.obs_dim == 52 + 20 * OBSERVATION_CARS_PER_TEAM * 2
    seen = set()
    for seed in range(30):
        random.seed(seed)
        observations = env.reset()
        seen.add(len(observations))
        assert {tuple(np.asarray(observation).shape) for observation in observations.values()} == {
            (spaces.obs_dim,)
        }
    assert seen == {1, 3, 6}, "the packs field one, 1v1 plus a teammate, and a full 3v3"
    env.close()


def test_a_pack_is_chosen_by_its_weight():
    packs = (TrainingPack(name="rare", weight=1.0), TrainingPack(name="common", weight=3.0))
    mutator = TrainingPackMutator(packs, sizes_mutator=None)
    random.seed(7)
    picks = [mutator.pick().name for _ in range(4000)]
    assert 0.70 < picks.count("common") / len(picks) < 0.80


def test_a_mutator_needs_a_pack():
    with pytest.raises(PackError, match="at least one pack"):
        TrainingPackMutator((), sizes_mutator=None)


def test_training_starts_from_the_packs_and_evaluation_does_not():
    """A run mixes the packs; evaluation keeps the one start it compares against."""
    pack = TrainingPack(name="far", car=(-2048.0, -3072.0, 17.0), opponents=(), ball=(0.0, -2048.0, 93.15))
    training = training_env(pack)
    agent_of(training)
    assert training.state.ball.position[1] == pytest.approx(-2048.0, abs=1.0)
    training.close()

    evaluating = build_env(EnvironmentConfig(), reward_function())
    agent_of(evaluating)
    assert evaluating.state.ball.position[:2] == pytest.approx([0.0, 0.0], abs=1.0), "a kickoff"
    evaluating.close()


def test_the_environment_builder_carries_the_packs_into_the_process():
    import pickle

    rewards = RewardConfig(
        components=(RewardComponentConfig(name="constant", weight=1.0, params={"value": 0.5}),),
        search_paths=FIXTURES,
    )
    builder = environment_builder(EnvironmentConfig(), rewards)
    restored = pickle.loads(pickle.dumps(builder))
    assert len(restored.args) == 3, "the packs travel with the configuration"
    assert [pack.name for pack in restored.args[2]] == [pack.name for pack in load_packs()]
    spaces = probe_spaces(restored())
    assert spaces.obs_dim == 52 + 20 * OBSERVATION_CARS_PER_TEAM * 2


def test_a_pack_that_cannot_be_used_stops_the_run_before_any_process_starts(monkeypatch):
    from rocket_league_ai.environment import process
    from rocket_league_ai.environment.factory import EnvironmentError

    def broken():
        raise PackError("pack 'x': weight must be a number greater than zero")

    monkeypatch.setattr(process, "load_packs", broken)
    with pytest.raises(EnvironmentError, match="weight must be a number greater than zero"):
        process.environment_builder(EnvironmentConfig(), RewardConfig())
