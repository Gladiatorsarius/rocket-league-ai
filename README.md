# Rocket League AI

Rocket League AI project for:

- RLBot bots inside Rocket League.
- RLGym Rocket League physics simulation.
- RLViser live physics rendering.
- ML/AI learning is planned; no training implementation is included yet.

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

- GUI → worker: `{"type":"command","command":"start"}` or
  `{"type":"command","command":"stop"}`
- worker → GUI: `{"type":"stats","stats":{...},"chart":{...}}`

The worker is simulated/demo training, not real RLGym learning yet. Rewards,
networks, checkpoints, evaluations, resources, and events remain demo data from
`rocket_league_ai/dashboard/fake_data.py`, and the UI marks the snapshot as demo
data. The fake in-memory source (`FakeDashboardSource`) is still used by tests.
All other sidebar pages are honest "not implemented" placeholders.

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

The project includes the RLBot Python framework. Point its launcher/configuration at your local Rocket League install.
