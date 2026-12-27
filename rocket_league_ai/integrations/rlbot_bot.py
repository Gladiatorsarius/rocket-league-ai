"""The module RLBot's launcher points at.

`python_file` in the bot's configuration names this file, and RLBot looks for a
class here that inherits its BaseAgent. The class is built by
`rlbot_agent.build_agent_class`, so importing this module without RLBot fails
with the same clear message the diagnostics give.
"""

from __future__ import annotations

from rocket_league_ai.integrations.rlbot_agent import build_agent_class

SnapshotAgent = build_agent_class()
