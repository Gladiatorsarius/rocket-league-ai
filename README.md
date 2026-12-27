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

## Dashboard GUI (milestone 1)

```bash
uv run python -m rocket_league_ai
```

Only the Dashboard page is implemented in this milestone. It runs on a complete
fake demo snapshot (`rocket_league_ai/dashboard/fake_data.py`) covering training
metrics, rewards, networks, checkpoints, evaluations, resources, and events.
The UI clearly marks demo data; all other sidebar pages are honest
"not implemented" placeholders. No training backend is connected yet.

The integration tests run headless (`QT_QPA_PLATFORM=offscreen`) and exercise
the full dashboard with the complete fake rewards/networks snapshot. On minimal
Linux systems PyQt6 also needs the system EGL library (for example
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

The project includes the RLBot Python framework. Point its launcher/configuration at your local Rocket League install.
