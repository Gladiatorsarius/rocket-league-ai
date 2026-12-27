from __future__ import annotations

import pytest
from rocket_league_ai.dashboard.models import RewardComponent
from rocket_league_ai.dashboard.rewards import (
    DOMINANT_REWARD_SHARE,
    dominant_reward_share,
    share_rows,
    signed_total,
)


def reward(name: str, contribution: float, enabled: bool = True) -> RewardComponent:
    return RewardComponent(name, "Offensive", 1.0, enabled, contribution, name)


def test_shares_use_the_signed_total_of_enabled_components():
    rewards = (
        reward("goal", 0.8),
        reward("penalty", -0.3),
        reward("disabled", 5.0, enabled=False),
    )

    assert signed_total(rewards) == pytest.approx(0.5)
    rows = share_rows(rewards)
    assert rows[0] is not None and rows[0].percent_text == "160.0%"
    assert rows[1] is not None and rows[1].percent_text == "-60.0%"
    assert rows[2] is None


def test_zero_total_makes_shares_undefined_instead_of_dividing_by_zero():
    rows = share_rows((reward("idle", 0.0), reward("other", 0.0)))
    assert [row.percent_text if row else None for row in rows] == ["n/a", "n/a"]
    assert dominant_reward_share((reward("idle", 0.0),)) is None


def test_negative_total_picks_the_most_negative_component():
    rewards = (reward("small penalty", -0.1), reward("big penalty", -0.9))
    dominant = dominant_reward_share(rewards)
    assert dominant is not None
    assert dominant.component.name == "big penalty"
    assert dominant.percent_text == "90.0%"


def test_no_dominant_below_the_threshold():
    rewards = (reward("a", 0.5), reward("b", 0.5))
    assert dominant_reward_share(rewards) is None


def test_dominant_threshold_is_documented_and_used():
    just_below = DOMINANT_REWARD_SHARE - 0.01
    rewards = (reward("big", just_below), reward("rest", 1 - just_below))
    assert dominant_reward_share(rewards) is None
    over = (reward("big", DOMINANT_REWARD_SHARE + 0.01), reward("rest", 0.4))
    assert dominant_reward_share(over) is not None


def test_disabled_components_are_ignored_when_looking_for_a_dominant_one():
    rewards = (reward("huge but disabled", 100.0, enabled=False), reward("small", 1.0))
    dominant = dominant_reward_share(rewards)
    assert dominant is not None
    assert dominant.component.name == "small"
    assert dominant.percent_text == "100.0%"
