from __future__ import annotations

import numpy as np
import pytest
from rocket_league_ai.config.models import EnvironmentConfig, RewardComponentConfig, RewardConfig
from rocket_league_ai.environment.factory import build_env, probe_spaces
from rocket_league_ai.integrations.rlbot_adapter import (
    ACTION_DIM,
    ACTION_TABLE,
    MISSING_OBS_FEATURES,
    ActionOutOfRange,
    AdapterError,
    DimensionMismatch,
    PacketObserver,
    controller_for,
    spaces_for,
)
from rocket_league_ai.rewards.registry import build_reward_function

from rlbot_packet_fakes import BoostPadState, car, field_info_in_standard_order, field_info_reversed, packet

FIXTURES = ("tests/fixtures",)
POS_COEF = 1 / 2300


def reward_function():
    return build_reward_function(
        RewardConfig(
            components=(RewardComponentConfig(name="constant", weight=1.0, params={"value": 0.5}),),
            search_paths=FIXTURES,
        )
    )


def test_the_action_table_is_the_training_parser_s_table():
    from rlgym.rocket_league.action_parsers import LookupTableAction

    library_table = LookupTableAction.make_lookup_table()
    assert ACTION_DIM == 90
    assert np.array_equal(np.asarray(ACTION_TABLE, dtype=np.float64), library_table.astype(np.float64))


def test_the_spaces_come_out_the_same_as_the_training_environment():
    trained = probe_spaces(build_env(EnvironmentConfig(), reward_function()))
    adapted = spaces_for(EnvironmentConfig())
    assert (adapted.obs_dim, adapted.action_dim) == (trained.obs_dim, trained.action_dim)
    assert (adapted.obs_dim, adapted.action_dim) == (172, 90)
    assert adapted.describe() == "obs 172, action 90 (discrete)"


def test_an_unknown_observation_builder_is_named_not_defaulted():
    with pytest.raises(AdapterError, match="not_a_builder"):
        spaces_for(EnvironmentConfig(obs_builder="not_a_builder"))


def test_a_one_against_one_packet_maps_to_the_trained_layout():
    observer = PacketObserver(EnvironmentConfig())
    observation = observer.observe(packet(cars=[car(team=0), car(team=1)], ball_position=(230.0, -460.0, 93.0)), 0)
    assert observation.shape == (172,)
    assert np.allclose(observation[0:3], np.array([230.0, -460.0, 93.0]) * POS_COEF, atol=1e-6)
    assert np.allclose(observation[3:6], np.zeros(3))


def test_an_orange_car_sees_the_field_inverted():
    cars = [car(team=0), car(team=1)]
    ball = (230.0, -460.0, 93.0)
    blue = PacketObserver(EnvironmentConfig()).observe(packet(cars=cars, ball_position=ball), 0)
    orange = PacketObserver(EnvironmentConfig()).observe(packet(cars=cars, ball_position=ball), 1)
    assert np.allclose(orange[0:2], -blue[0:2], atol=1e-6)
    assert np.allclose(orange[2], blue[2], atol=1e-6)


def test_a_match_wider_than_the_observation_has_room_for_is_refused_with_both_sizes():
    observer = PacketObserver(EnvironmentConfig())
    four_a_side = [car(team=team) for team in (0, 1) for _ in range(4)]
    with pytest.raises(DimensionMismatch) as error:
        observer.observe(packet(cars=four_a_side), 0)
    message = str(error.value)
    assert "172" in message
    assert "team_size 1" in message


def test_a_car_index_outside_the_packet_is_refused():
    with pytest.raises(AdapterError, match="car index 3"):
        PacketObserver(EnvironmentConfig()).observe(packet(cars=[car(team=0), car(team=1)]), 3)


def test_boost_pads_are_matched_by_position_not_by_packet_order():
    observer = PacketObserver(EnvironmentConfig())
    assert observer.bind_field_info(field_info_reversed()) == 0
    assert observer.pad_order_verified

    # Every pad gets its own timer. The field info is reversed, so packet pad 0
    # is the last standard pad: a timer may only appear in the slot its position
    # maps to.
    pads = [BoostPadState(is_active=False, timer=index * 0.25) for index in range(34)]
    observation = observer.observe(packet(cars=[car(team=0), car(team=1)], pads=pads), 0)
    pad_block = observation[9:43]
    assert np.isclose(pad_block[33], 0.0)
    assert np.isclose(pad_block[1], 32 * 0.25 / 10, atol=1e-6)
    assert np.isclose(pad_block[17], 16 * 0.25 / 10, atol=1e-6)
    assert np.isclose(pad_block[0], 33 * 0.25 / 10, atol=1e-6)


def test_without_field_info_every_pad_timer_is_still_written():
    observer = PacketObserver(EnvironmentConfig())
    assert not observer.pad_order_verified
    pads = [BoostPadState(is_active=False, timer=index * 0.25) for index in range(34)]
    observation = observer.observe(packet(cars=[car(team=0), car(team=1)], pads=pads), 0)
    pad_block = observation[9:43]
    assert np.isclose(pad_block[0], 0.0)
    assert np.isclose(pad_block[33], 33 * 0.25 / 10, atol=1e-6)
    assert not np.any(np.isclose(pad_block, 10.0 / 10))


def test_without_field_info_the_pad_order_is_reported_as_unverified():
    observer = PacketObserver(EnvironmentConfig())
    assert not observer.pad_order_verified
    warnings = observer.layout_warnings(packet(cars=[car(team=0), car(team=1)]))
    assert any("boost pad order" in warning for warning in warnings)


def test_field_info_in_standard_order_is_verified_and_matches():
    observer = PacketObserver(EnvironmentConfig())
    assert observer.bind_field_info(field_info_in_standard_order()) == 0
    assert observer.pad_order_verified


def test_a_layout_without_opponents_says_the_enemy_slots_were_zeros_in_training():
    warnings = PacketObserver(EnvironmentConfig()).layout_warnings(packet(cars=[car(team=0), car(team=1)]))
    assert any("spawn_opponents" in warning for warning in warnings)


def test_controller_values_come_from_the_action_table():
    command = controller_for(0)
    assert (command.throttle, command.steer, command.yaw, command.boost) == (-1.0, -1.0, -1.0, False)
    boosting = next(index for index, row in enumerate(ACTION_TABLE) if row[6] == 1 and row[0] == 1)
    assert controller_for(boosting).boost


def test_an_action_index_outside_the_table_is_refused():
    with pytest.raises(ActionOutOfRange, match="outside"):
        controller_for(ACTION_DIM)
    with pytest.raises(ActionOutOfRange, match="outside"):
        controller_for(-1)


def test_the_features_a_packet_cannot_carry_are_named():
    assert MISSING_OBS_FEATURES
    assert all(isinstance(feature, str) and feature for feature in MISSING_OBS_FEATURES)
    assert "is_holding_jump (jump pressed this tick)" in MISSING_OBS_FEATURES


def test_boost_above_one_hundred_is_read_as_the_old_scale():
    observer = PacketObserver(EnvironmentConfig())
    packet_old_scale = packet(cars=[car(team=0, boost=255), car(team=1)])
    observation = observer.observe(packet_old_scale, 0)
    # The own-car block ends with boost, demo timer, on_ground, boosting, supersonic.
    own_car = observation[52:72]
    assert np.isclose(own_car[15], 1.0, atol=1e-6)
