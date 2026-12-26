# Rocket League AI

Rocket League AI project for:

- RLBot bots inside Rocket League.
- RLGym Rocket League physics simulation.
- RLViser live physics rendering.
- ML/AI learning is planned; no training implementation is included yet.

## Test

```bash
uv run pytest
```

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
