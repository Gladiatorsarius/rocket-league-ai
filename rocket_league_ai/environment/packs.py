"""Where you write your training packs.

Every episode starts from one of the packs below. A pack says where the ball is,
how fast it moves, where your car starts, how many teammates and opponents there
are and where they start, and how often it comes up.

The fields, all optional except `name`, in Rocket League units:

    name             what the pack is called, shown on the training page
    weight           how often it comes up: 1 is normal, 3 is three times as often
    car              where your car starts, (x, y, z)
    teammates        where your teammates start, one (x, y, z) per car;
                     leave it empty to play alone
    opponents        where the other team's cars start; leave it empty for an
                     empty field
    ball             where the ball starts
    ball_velocity    how fast and which way the ball moves at the start
    spread           randomness added to every start position, this many units
                     per axis, so no two episodes start identically
    velocity_spread  randomness added to the ball's starting speed, per axis
    boost            how much boost your cars start with

Every car starts facing the ball, so a pack is written from the ball outwards.

The field is 8192 units wide (x, -4096 to 4096) and 10240 long (y, -5120 to
5120). Your goal is at -5120 and the other one at +5120, so a ball moving towards
positive y is moving towards the goal you want to score in.

The observation is always sized for 3v3, so a pack can field 1, 2 or 3 cars per
team and the same network plays all of them. A 2v2 kickoff, for example, is the
kickoff below with one teammate:

    TrainingPack(
        name="kickoff 2v2",
        car=(-2048, -2560, 17),
        teammates=((2048, -2560, 17),),
        opponents=((2048, 2560, 17), (-2048, 2560, 17)),
    ),
"""

from __future__ import annotations

from rocket_league_ai.environment.training_packs import TrainingPack

#: The packs a run starts episodes from. Empty means every episode starts at a
#: kickoff, which is what the app did before packs existed.
PACKS: list[TrainingPack] = [
    # The real game situation, and the one the bot plays in Rocket League.
    TrainingPack(
        name="kickoff",
        weight=1.0,
        car=(-2048, -2560, 17),
        opponents=((2048, 2560, 17),),
        ball=(0, 0, 93.15),
    ),
    # A ball rolling towards the goal in front of you: drive up and hit it.
    TrainingPack(
        name="ground shot",
        weight=1.0,
        car=(-256, -3072, 17),
        opponents=(),
        ball=(0, -2048, 93.15),
        ball_velocity=(0, 1000, 0),
        spread=128,
        velocity_spread=200,
    ),
    # The ball in front of an open goal: the last touch before it goes in.
    TrainingPack(
        name="empty goal",
        weight=1.0,
        car=(-1024, 3072, 17),
        opponents=(),
        ball=(-256, 3584, 93.15),
        spread=64,
    ),
    # A ball in the air above you: drive under it and jump.
    TrainingPack(
        name="air ball",
        weight=1.0,
        car=(0, -1792, 17),
        opponents=(),
        ball=(0, -1024, 1024),
        spread=128,
        velocity_spread=150,
    ),
]
