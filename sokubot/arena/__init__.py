"""The 20-character arena: BC -> PPO vs the COM -> self-play (2026-11-27)."""

# The actor <-> coordinator wire version. Here, not in scripts/arena_server.py: that module needs
# trueskill, which only the coordinator's job has on its path (the first smoke test, 2026-11-27).
PROTOCOL = 1
