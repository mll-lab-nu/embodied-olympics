"""A built-in team of soccer_ssl (builtin_players.make names: reference, shootonly, allchase, fixed, random, idle) as a
seat program over HTTP, the same TeamPlayer the task's oracle is (solution/oracle_play.py = reference): for screening
cells such as shoot-on-sight against an evaluation opponent. TEAM_NAME names the team (run_game.py --A team:NAME)."""
import os

import builtin_players as BP  # the task package's solution/builtin_players.py


def factory(spec, seat, seed=0):
    return BP.TeamPlayer(os.environ.get("TEAM_NAME", "reference"), spec=spec, seat=seat, seed=seed)
