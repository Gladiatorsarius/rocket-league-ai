from __future__ import annotations

from pathlib import Path

import pytest
from rocket_league_ai.ai.registry import build_network, discover_networks
from rocket_league_ai.config.models import RewardComponentConfig, RewardConfig, TrainingConfig
from rocket_league_ai.rewards.registry import build_reward_function, discover_rewards
from rocket_league_ai.training import ppo

AI_DIR = str(Path("rocket_league_ai/ai").resolve())
REWARDS_DIR = str(Path("rocket_league_ai/rewards").resolve())


class Body:
    def __init__(self, position, velocity=(0.0, 0.0, 0.0)):
        self.position = position
        self.linear_velocity = velocity


class HitInfo:
    def __init__(self, tick: int, valid: bool = True):
        self.tick_count_when_hit = tick
        self.is_valid = valid


class Car:
    def __init__(self, position, team=0, hit_tick=-1):
        self.physics = Body(position)
        self.team_num = team
        self.ball_hit_info = HitInfo(hit_tick, valid=hit_tick >= 0)


class Ball:
    def __init__(self, position=(0.0, 0.0, 93.15), velocity=(0.0, 0.0, 0.0)):
        self.position = position
        self.linear_velocity = velocity


class State:
    def __init__(self, cars, ball):
        self.cars = cars
        self.ball = ball


def reward_function(*names: str, weights: dict[str, float] | None = None):
    weights = weights or {}
    return build_reward_function(
        RewardConfig(
            components=tuple(
                RewardComponentConfig(name=name, weight=weights.get(name, 1.0)) for name in names
            ),
            search_paths=(REWARDS_DIR,),
        )
    )


def test_the_repository_ships_three_reward_components():
    entries = discover_rewards((REWARDS_DIR,))
    assert [entry.name for entry in entries] == ["ball_touch", "ball_towards_goal", "goal"]


def test_a_goal_pays_the_goal_weight_and_a_conceded_goal_pays_it_back():
    function = reward_function("goal", weights={"goal": 10.0})
    agent = 0
    scored = State({agent: Car((0.0, 0.0, 17.0))}, Ball(position=(0.0, 5300.0, 93.15)))
    conceded = State({agent: Car((0.0, 0.0, 17.0))}, Ball(position=(0.0, -5300.0, 93.15)))
    assert function.get_rewards([agent], scored, {agent: True}, {agent: False}, {})[agent] == 10.0
    assert function.get_rewards([agent], conceded, {agent: True}, {agent: False}, {})[agent] == -10.0


def test_nothing_is_paid_when_the_episode_ends_on_the_time_limit():
    function = reward_function("goal", weights={"goal": 10.0})
    agent = 0
    state = State({agent: Car((0.0, 0.0, 17.0))}, Ball(position=(0.0, 5300.0, 93.15)))
    assert function.get_rewards([agent], state, {agent: False}, {agent: True}, {})[agent] == 0.0


def test_a_goal_is_not_paid_when_the_ball_never_reached_a_goal_line():
    function = reward_function("goal", weights={"goal": 10.0})
    agent = 0
    state = State({agent: Car((0.0, 0.0, 17.0))}, Ball(position=(0.0, 5000.0, 93.15)))
    assert function.get_rewards([agent], state, {agent: True}, {agent: False}, {})[agent] == 0.0


def test_one_touch_pays_once_however_many_steps_it_lasts():
    function = reward_function("ball_touch")
    agent = 0
    car = Car((0.0, 0.0, 17.0), hit_tick=7)
    state = State({agent: car}, Ball())
    function.reset([agent], state, {})
    first = function.get_rewards([agent], state, {agent: False}, {agent: False}, {})[agent]
    again = function.get_rewards([agent], state, {agent: False}, {agent: False}, {})[agent]
    car.ball_hit_info = HitInfo(8)
    third = function.get_rewards([agent], state, {agent: False}, {agent: False}, {})[agent]
    assert first == pytest.approx(0.05)
    assert again == 0.0
    assert third == pytest.approx(0.05)


def test_the_ball_moving_towards_the_goal_pays_more_than_it_moving_away():
    function = reward_function("ball_towards_goal")
    agent = 0
    towards = State({agent: Car((0.0, 0.0, 17.0))}, Ball(velocity=(0.0, 6000.0, 0.0)))
    away = State({agent: Car((0.0, 0.0, 17.0))}, Ball(velocity=(0.0, -6000.0, 0.0)))
    still = State({agent: Car((0.0, 0.0, 17.0))}, Ball())
    assert function.get_rewards([agent], towards, {}, {}, {})[agent] == pytest.approx(0.002)
    assert function.get_rewards([agent], away, {}, {}, {})[agent] == pytest.approx(-0.002)
    assert function.get_rewards([agent], still, {}, {}, {})[agent] == 0.0


def test_the_shipped_ppo_values_are_names_the_learner_knows():
    assert ppo.parameter_problems() == []
    assert ppo.trajectory_parameter_problems() == []


def test_the_shipped_batch_fits_inside_one_collection_round():
    defaults = TrainingConfig()
    assert ppo.PPO_PARAMETERS["batch_size"] <= defaults.timesteps_per_iteration


def test_the_shipped_network_pair_is_discoverable_and_has_the_right_shapes():
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "__version__"):
        pytest.skip("this install of torch is incomplete")
    entries = {entry.role: entry for entry in discover_networks((AI_DIR,))}
    assert set(entries) == {"actor", "critic"}
    actor = build_network(entries["actor"], obs_dim=172, action_dim=90)
    critic = build_network(entries["critic"], obs_dim=172, action_dim=90)
    assert actor(torch.zeros(2, 172)).shape == (2, 90)
    assert critic(torch.zeros(2, 172)).shape == (2,)
