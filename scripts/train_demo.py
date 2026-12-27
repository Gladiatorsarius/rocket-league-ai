"""A short real training run and a resume, for trying the backend by hand.

This is a manual script, not part of the test suite and not part of CI. It writes
a small experiment that uses the test stand-ins for the networks and the reward,
trains a few iterations, writes a checkpoint, then resumes from that checkpoint
and trains one more iteration. Everything it prints comes from the learner.

    python scripts/train_demo.py [--iterations 3]

The library learns once `timesteps_per_iteration` (50000 by default) of a round
are collected, so the first iterations of a short run measure nothing and the run
says so. Metrics appear once a round fills.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STANDINS = ROOT / "tests" / "fixtures"
RUNS = ROOT / "runs" / "demo"


def write_config(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "name": "demo",
                "environment": {"team_size": 1, "spawn_opponents": True, "tick_skip": 8},
                "training": {"seed": 7},
                "networks": {
                    "search_paths": [str(STANDINS)],
                    "actor": "standins:build_actor",
                    "critic": "standins:build_critic",
                },
                "rewards": {
                    "search_paths": [str(STANDINS)],
                    "components": [{"name": "constant", "weight": 1.0, "params": {"value": 0.5}}],
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def run(*args: str) -> int:
    command = [sys.executable, "-m", "rocket_league_ai.training", *args]
    print("$ " + " ".join(command), flush=True)
    return subprocess.call(command, cwd=ROOT)


def latest_checkpoint() -> str | None:
    run_folder = next((folder for folder in sorted(RUNS.glob("demo-*")) if folder.is_dir()), None)
    if run_folder is None:
        return None
    checkpoints = sorted(folder for folder in run_folder.iterdir() if folder.is_dir())
    return str(checkpoints[-1]) if checkpoints else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=3, help="iterations to train before the resume")
    parser.add_argument("--processes", type=int, default=1, help="environment processes")
    parser.add_argument("--keep", action="store_true", help="keep the runs folder from an earlier try")
    args = parser.parse_args()

    if not args.keep and RUNS.exists():
        shutil.rmtree(RUNS)
    config = write_config(ROOT / "runs" / "demo-config.json")

    trained = run(
        "--config", str(config), "--runs", str(RUNS), "--processes", str(args.processes),
        "--iterations", str(args.iterations), "--save-every", "1",
    )
    if trained != 0:
        print("the first run did not complete", file=sys.stderr)
        return trained

    checkpoint = latest_checkpoint()
    if checkpoint is None:
        print("no checkpoint was written, so there is nothing to resume", file=sys.stderr)
        return 1

    print(f"resuming from {checkpoint}", flush=True)
    return run(
        "--config", str(config), "--runs", str(RUNS), "--processes", str(args.processes),
        "--iterations", "1", "--resume", checkpoint,
    )


if __name__ == "__main__":
    raise SystemExit(main())
