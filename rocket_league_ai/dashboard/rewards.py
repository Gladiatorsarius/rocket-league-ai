"""Reward component analysis.

Kept out of the widgets so the arithmetic can be unit tested without a Qt app,
and so the dashboard view only has to render what this module returns.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from rocket_league_ai.dashboard.models import RewardComponent

#: Share of the signed enabled total at which one component is called dominant.
DOMINANT_REWARD_SHARE = 0.55


@dataclass(frozen=True)
class RewardShare:
    """One enabled component's share of the signed total reward."""

    component: RewardComponent
    #: ``None`` when the signed total is zero, which makes a share undefined.
    share: float | None

    @property
    def percent_text(self) -> str:
        if self.share is None:
            return "n/a"
        if self.share == 0:
            return "0.0%"
        return f"{self.share * 100:.1f}%"


def signed_total(rewards: Sequence[RewardComponent]) -> float:
    """Sum of the contributions of the enabled components, signs included."""
    return sum(reward.contribution for reward in rewards if reward.enabled)


def share_rows(rewards: Sequence[RewardComponent]) -> tuple[RewardShare | None, ...]:
    """One entry per component, in input order; ``None`` for disabled components."""
    total = signed_total(rewards)
    rows: list[RewardShare | None] = []
    for reward in rewards:
        if not reward.enabled:
            rows.append(None)
        elif total == 0:
            rows.append(RewardShare(reward, None))
        else:
            rows.append(RewardShare(reward, reward.contribution / total))
    return tuple(rows)


def dominant_reward_share(rewards: Sequence[RewardComponent]) -> RewardShare | None:
    """The component that dominates the signed total, if one is above the threshold."""
    total = signed_total(rewards)
    if total == 0:
        return None
    enabled = [reward for reward in rewards if reward.enabled]
    if not enabled:
        return None
    candidate = (
        max(enabled, key=lambda reward: reward.contribution)
        if total > 0
        else min(enabled, key=lambda reward: reward.contribution)
    )
    share = candidate.contribution / total
    if share > DOMINANT_REWARD_SHARE:
        return RewardShare(candidate, share)
    return None
