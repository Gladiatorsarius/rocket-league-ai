# Where you write your code

Four files are yours, and the app runs with all four as they ship:

| What | File | What to define |
| --- | --- | --- |
| Actor and critic | `rocket_league_ai/ai/networks.py` | `build_actor(obs_dim, action_dim)` and `build_critic(obs_dim)`, each returning a torch `nn.Module` |
| Reward components | `rocket_league_ai/rewards/defaults.py` | classes carrying `name` and `category`, callable with `(state, shared_info)` |
| PPO parameter values | `rocket_league_ai/training/ppo.py` | the `PPO_PARAMETERS` dict, by the learner's own parameter names |
| Training packs | `rocket_league_ai/environment/packs.py` | `PACKS`, the starting setups a run mixes: kickoff, ground shot, empty goal and air ball ship as examples |

Each file explains the exact signature, how it is found, and what the app does
while it is empty: the networks and rewards pages say not written yet, training
refuses to start without a reward, and the learner's own defaults apply until
you set a PPO value.

# Rocket League AI

Rocket League AI project for:

- RLBot bots inside Rocket League.
- RLGym Rocket League physics simulation.
- RLViser live physics rendering.
- ML/AI learning is planned; no training implementation is included yet.

## Training packs

Every episode starts from one of the packs in
`rocket_league_ai/environment/packs.py`, picked by that pack's `weight`, so a run
mixes a kickoff with a ball rolling towards an open goal and a ball in the air
instead of only ever seeing a kickoff. A pack says where the ball is, how fast it
moves, where your car starts, how many teammates and opponents there are and
where they start, how much randomness each start gets, and how often the pack
comes up. The file explains every field and has a 2v2 example in its docstring.

The observation is always sized for 3v3, so a pack can field one, two or three
cars per team and the same network plays all of them. Evaluation and the observer
still start at a kickoff, so checkpoints are compared and watched from the same
start every time.

A checkpoint trained before this (an observation of 92 for 1v1) no longer
matches: the input is now 172 wide whatever the layout.

## Development

```bash
uv run pytest        # headless GUI integration tests
uv run ruff check .  # lint
uv run mypy          # type check
```

CI runs the same three commands on every push to `main` and on every pull
request (`.github/workflows/ci.yml`).

## Dashboard GUI (milestone 2)

```bash
uv run python -m rocket_league_ai          # live simulated worker process
uv run python -m rocket_league_ai --demo   # static fake demo snapshot
```

Only the Dashboard page is implemented in this milestone. The GUI runs in one
Python process and starts a separate simulated training worker process
(`uv run python -m rocket_league_ai.training.worker`). The GUI never trains
in-process: it sends commands to the worker and displays streamed stats.

There is exactly one protocol between GUI and worker: newline-delimited JSON
over stdin/stdout, defined in `rocket_league_ai/communication/protocol.py`.

- GUI -> worker: `{"v":1,"type":"command","command":"start"}` or
  `{"v":1,"type":"command","command":"stop"}`
- worker -> GUI: `{"v":1,"type":"stats","stats":{...},"chart":{...}}`

The version field is part of the wire format. A peer that receives a newer
version refuses it with a clear error instead of guessing, so adding or renaming
a field is a deliberate protocol bump (`PROTOCOL_VERSION`).

The protocol carries `start` and `stop` only. Pause and resume are not in it, so
the GUI does not offer those controls while a worker process is connected rather
than showing buttons that cannot do anything.

The worker reports elapsed time from a real clock, throughput as total steps
over that elapsed time, and the remaining time from the configured iteration
interval, so the dashboard numbers agree with each other.

The worker is simulated/demo training, not real RLGym learning yet. Rewards,
networks, checkpoints, evaluations, and resources still come from
`rocket_league_ai/dashboard/fake_data.py`; those panels carry a `DEMO` chip, and
so does every event row that comes from the template rather than from the live
worker. The fake in-memory source (`FakeDashboardSource`) is still used by the
demo flag and by tests. All other sidebar pages are honest "not implemented"
placeholders.

The integration tests run headless (`QT_QPA_PLATFORM=offscreen`) and exercise
the full dashboard with the complete fake rewards/networks snapshot plus the
real GUI/worker process boundary. On minimal Linux systems PyQt6 also needs the
system EGL library (for example `sudo apt install libegl1`).

## Physics viewer

```bash
uv run python smoke_test.py --frames 120
```

This opens RLViser and runs a two-car RocketSim simulation through RLGym.

Download the RLViser Linux executable into the project root before starting the viewer:

```bash
curl -fL -o rlviser https://github.com/VirxEC/rlviser/releases/latest/download/rlviser-x86_64-unknown-linux-gnu
chmod +x rlviser
```

The viewer needs access to a graphical desktop display.

## RLBot

The RLBot adapter plays a published checkpoint snapshot in the real game, kept
separate from the RocketSim training path: it builds no environment and never
writes a checkpoint.

```
rocket_league_ai/integrations/rlbot_bot.py      the module RLBot's launcher loads
rocket_league_ai/integrations/rlbot_agent.py    snapshot loading, reloading, diagnostics
rocket_league_ai/integrations/rlbot_adapter.py  packet <-> observation and action spaces
```

Point the bot's `python_file` at `rocket_league_ai/integrations/rlbot_bot.py` and
set `experiment_config` in its `[Bot Parameters]` to an experiment's
`config.json`, or set `RLAI_EXPERIMENT_CONFIG` in the environment. The
experiment's `rlbot` section carries the team, the slot and the checkpoint to
play (empty means the newest published one).

`docs/rlbot.md` documents the mapping, the observation features an RLBot packet
cannot carry, the diagnostics and the manual in-game checklist. That checklist
has not been run: the adapter is covered by tests against fake packets and a
stand-in network, not by a match.
