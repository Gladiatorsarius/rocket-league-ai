# RLBot adapter

The adapter plays a published checkpoint snapshot in the real game through
RLBot. It is separate from the RocketSim training path: it builds no
environment, ticks no engine, and never writes a checkpoint. What it shares with
training is the definition of the spaces, and only that.

```
rocket_league_ai/integrations/rlbot_adapter.py   packets <-> observation and action spaces
rocket_league_ai/integrations/rlbot_agent.py     the BaseAgent, snapshot loading and reloading
```

## What it maps

- **Observation.** The packet is assembled into the game state the training
  observation builder expects, and that builder produces the vector. The layout
  is therefore the training layout by construction, not a reimplementation. The
  vector is checked against the size the snapshot was trained for; a match with
  a different number of cars is refused with both sizes in the message.
- **Action.** The 90-entry lookup table of the training action parser, mapped
  back to throttle, steer, pitch, yaw, roll, jump, boost and handbrake. A test
  compares the table with the library entry for entry.
- **Boost pads.** The game tick packet carries pad timers without positions, so
  the pad order is established once from the field info packet by matching
  positions. Without field info the order is assumed to be the packet's own and
  reported as unverified.

## Observation features the packet does not carry

These are filled with the documented default and reported by
`PacketObserver.unavailable_features`, the diagnostics and the startup log:

| Feature | What the adapter does |
| --- | --- |
| `is_holding_jump`, `is_jumping` | false; the packet only says whether the car has jumped |
| `has_flipped`, `is_flipping`, `can_flip`, `air_time_since_jump` | false / 0; the packet has `double_jumped` but no flip state |
| handbrake magnitude | 0 for every car |
| `demo_respawn_timer` | 0; the packet only says `is_demolished` |
| `is_boosting` | false for every car |
| `is_super_sonic`, `has_jumped`, `has_double_jumped`, `on_ground`, boost amount | taken from the packet |

Two consequences worth knowing before a match:

1. Train with a pack that fields opponents; the kickoff pack does. A pack with no
   opponents leaves their slots as zeros during training, and the adapter fills
   them with a real car.
2. The jump and flip block is partly unavailable, so a policy that leans on it
   will behave differently in game than in training.

## Configuration

The experiment configuration carries the placement and the checkpoint to play:

```json
"rlbot": {"team": 0, "slot": 0, "checkpoint": null}
```

`team` is 0 for blue and 1 for orange, `slot` is the index inside that team, and
`checkpoint` is a checkpoint id or `null` for the newest published one. The agent
reports being placed somewhere else instead of refusing to play.

The agent reads `experiment_config` from its `[Bot Parameters]`. The key is
registered by the agent (`create_agent_configurations`), so RLBot parses it, and
the value is resolved relative to the bot's own config file:

```ini
[Locations]
python_file = rocket_league_ai/integrations/rlbot_bot.py

[Bot Parameters]
experiment_config = ../experiments/baseline/config.json
```

`RLAI_EXPERIMENT_CONFIG`, an absolute path to an experiment's `config.json`, is
the fallback when the bot config sets no value. Without either, the agent logs
once that it has no configuration and sends a neutral command.

## Diagnostics

`diagnose(config, experiment_dir)` returns one check per failure that actually
happens:

- **RLBot missing** - the package is not installed, with the command that installs it.
- **Version mismatch** - rlbot is outside `>=1.68,<2`, or its agent module lost
  `BaseAgent` / `SimpleControllerState`.
- **Checkpoint incompatible** - no published checkpoint, metadata that does not
  say which actor and dimensions it was trained for, an actor key that is not in
  the network search paths, dimensions that differ from the adapter's spaces, or
  weights that do not fit the rebuilt actor.

A load failure never produces plausible-looking play: the agent logs the reason
and sends a neutral command, and keeps the last good snapshot if it had one.

## Assumptions not yet checked against the game

Two conventions are taken from the sources and have not been compared with a
real packet. Both are cheap to check in game (steps 6 and 7 below) and both would
show up as a car that turns or aims wrongly rather than as an error:

- **Angular velocity frame.** RLBot's angular velocity is passed through
  unchanged; rlgym's convention for the same field is assumed to match.
- **Rotation.** RLBot's pitch/yaw/roll degrees are turned into rlgym's rotation
  matrix directly, assuming the two use the same order and sign.

Boost amount is read as 0..100. A value above 100 is treated as the old 0..255
scale and converted, so an older packet format cannot produce an out-of-range
boost input.

## Manual in-game checklist

**Not run.** Nothing in this list has been executed: the sandbox has no Rocket
League, no game, and no RLBot launcher with a real match. Everything above the
line is covered by tests against fake packets and a stand-in network.

Run these in order, on a machine with the game installed:

1. `uv sync` in the project, then `uv run python -c "from rocket_league_ai.integrations.rlbot_agent import rlbot_status; print(rlbot_status().describe())"` - it must print `RLBot 1.68.0` or another supported version, with no problem.
2. Train a short run with a pack that fields opponents (the kickoff pack does) until at least one checkpoint is published. The observation is sized for 3v3, so the layout you play does not have to be the one a pack fields. Check `checkpoints/LATEST` names a directory and that directory has `state.pt`, `snapshot.pt` and `metadata.json`.
3. Print the diagnostics for the experiment (`experiments/<name>` is the experiment directory):
   ```
   uv run python -c "from rocket_league_ai.config.io import load_config; from rocket_league_ai.integrations.rlbot_agent import diagnose; c = load_config('experiments/<name>/config.json'); print(*(d.describe() for d in diagnose(c, 'experiments/<name>')), sep='\n')"
   ```
   Every line must be `ok`, and the checkpoint line must name the checkpoint id.
4. Start RLBot with this bot in a private match against one bot: team 0, slot 0. In the RLBot console the agent must log `playing checkpoint <id>` and no `no snapshot loaded` line.
5. At kickoff the car must drive, jump and boost. If it does nothing, the log says which check failed; report the line rather than the behaviour.
6. Boost pad sanity: drive over a small pad and confirm the car's behaviour changes in the same tick the pad disappears - this is the one place where a wrong pad order would show up silently.
7. Rotation sanity: drive in a circle and confirm the car turns the way the model intends. If the car turns the wrong way, the angular velocity convention is the first suspect.
8. Publish a second checkpoint while the match runs. Within about a second the console must log `reloaded checkpoint <id>`, and the car's behaviour should change without restarting the agent.
9. Kill the training process and let the match continue. The agent must keep playing the last loaded snapshot and must not crash.
10. Point the bot at an experiment with no published checkpoint. The agent must log the reason once and send a neutral command; the car must stand still, not twitch.
11. Set `rlbot.team` to the other team in the config while keeping the bot on team 0. The agent must log the placement warning once and keep playing.

Report the outcome of each step back with the log lines. Steps 6, 7 and 8 are
the ones a unit test cannot stand in for.
