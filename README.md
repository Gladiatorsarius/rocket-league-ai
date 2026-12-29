# Where you change the bot

Four files decide what the bot learns and how. All four ship working, so a run
trains out of the box, and every number in them is commented with what it does
and what raising or lowering it changes:

| What | File | What to define |
| --- | --- | --- |
| Actor and critic | `rocket_league_ai/ai/networks.py` | `build_actor(obs_dim, action_dim)` and `build_critic(obs_dim)`, each returning a torch `nn.Module`. Ships a 172 -> 512 -> 512 -> 90 actor and a 172 -> 512 -> 512 -> 1 critic |
| Reward components | `rocket_league_ai/rewards/defaults.py` | classes carrying `name` and `category`, callable with `(state, shared_info)`. Ships a goal reward, a ball-touch reward and a ball-towards-goal reward |
| PPO parameter values | `rocket_league_ai/training/ppo.py` | the `PPO_PARAMETERS` dict, by the learner's own parameter names, and the trajectory processor's gamma and lambda |
| Training packs | `rocket_league_ai/environment/packs.py` | `PACKS`, the starting setups a run mixes: kickoff, ground shot, empty goal and air ball ship as examples. The Training Packs page builds these by dragging instead of typing coordinates |

A file you empty is not a broken app: the networks and rewards pages say not
written yet, training refuses to start without a reward, and the learner's own
defaults apply until you set a PPO value.

## The numbers, in one place

Every value below is also commented where it lives, with the trade-off in both
directions. They are starting points, not a recipe: change one at a time and
watch the run.

| Number | Value | What it decides |
| --- | --- | --- |
| Observation width | 172 | Three cars per team at 46 numbers each, plus 34 shared numbers. The same width for 1v1 and 3v3, so a checkpoint survives a layout change |
| Action count | 90 | The lookup table's 90 combinations of throttle, steer, pitch, yaw, roll, jump, boost and handbrake |
| Hidden width | 512 | Two tanh layers in each network. Bigger sees finer judgement and costs proportionally more per step |
| Logit gain | 0.01 | Starts the policy near uniform over the 90 actions, so PPO's ratio starts at 1 |
| `timesteps_per_iteration` | 2048 | Agent-timesteps one collection round must reach before the learner updates. The first wall: too big and a run reports no PPO numbers at all |
| `batch_size` | 1024 | Samples per gradient step. Has to be at or below `timesteps_per_iteration` or the learner never has a full batch |
| `n_epochs` / `n_minibatches` | 2 / 2 | Two passes over the batch, two pieces each: four gradient steps per round |
| `gamma` / `lmbda` | 0.99 / 0.95 | How far the return looks ahead (about 100 steps) and how much GAE trusts the critic |
| `clip_range` | 0.2 | PPO's leash: a step that moves an action's probability by more than 1.2x contributes nothing |
| `max_grad_norm` | 0.5 | Gradients are clipped to this length before each optimizer step |
| Learning rate | 3e-4 actor, 1e-3 critic | Adam's step size, per network |
| Reward weights | 10 goal, 1 touch (0.05 per touch), 1 shaping (0.002 per step at top speed) | A goal is worth ten games of touching the ball, which is what keeps the shaping rewards from outvoting it |
| `parallel_envs` | 8 | Physics processes collecting at once. Each is a separate RocketSim process, bounded by cores and memory |

# Rocket League AI

Rocket League AI project for:

- RLBot bots inside Rocket League.
- RLGym Rocket League physics simulation.
- RLViser live physics rendering.
- Training through RLGym and rlgym-learn, with the actor, critic, rewards and PPO values in the four files above.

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

A checkpoint trained before packs existed (an observation of 92 for 1v1) no
longer matches: the input is now 172 wide whatever the layout.

### Building a pack on the field

The Training Packs page in the app draws the field from above. Drag the ball,
your car, teammates and opponents; drag the green arrow tip to set the ball's
starting speed; set weight, spread and boost on the right. Every pack is checked
before it is saved, so a pack the trainer cannot use cannot be written.

Saving writes `rocket_league_ai/environment/packs.json`, and a run prefers that
file over `packs.py` when it exists. Delete it and the run goes back to the
Python list. The page loads whichever of the two a run would use, so the first
save is an edit of what is already there rather than a blank field.

## Development

```bash
uv run pytest        # headless GUI integration tests
uv run ruff check .  # lint
uv run mypy          # type check
```

CI runs the same three commands on every push to `main` and on every pull
request (`.github/workflows/ci.yml`).

## The app

```bash
uv run python -m rocket_league_ai          # the training control center
uv run python -m rocket_league_ai --demo   # static demo data, no worker
```

The window has one page per job: Dashboard (live run), Training (start, stop,
resume), Training Packs (the builder above), Rewards, Models / Networks,
Checkpoints, Analytics, Simulation Viewer / RLViser, Evaluation, Play vs AI /
RLBot, Experiments, Configuration, and Logs and Diagnostics.

The GUI runs in one process and never trains in it. Training, evaluation and the
observer each run in their own process, driven over one versioned JSON-lines
protocol (`rocket_league_ai/communication/protocol.py`); the version field is
part of the wire format, so a peer that receives a newer version refuses it
instead of guessing.

Every page reports what it actually has: a page that cannot read something says
so with the error, and a value that is demo data is marked `DEMO`. The
integration tests run headless (`QT_QPA_PLATFORM=offscreen`). On minimal Linux
systems PyQt6 also needs the system EGL library (for example
`sudo apt install libegl1`).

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
