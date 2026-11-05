"""A built-in team of soccer_ssl (builtin_players.make names: reference, shootonly, allchase, fixed, random, idle) as a
seat program over HTTP, the same TeamPlayer the task's oracle is (solution/oracle_play.py = reference): for screening
cells such as shoot-on-sight against an evaluation opponent. TEAM_NAME names the team (run_game.py --A team:NAME);
NAME:k=v,k=v passes options to the team (numbers, true / false, else text), e.g. team:reference:ball_noise=0.05 (the
5 cm ball-noise cell of the capability ablations on the served path)."""
import os

import builtin_players as BP  # the task package's solution/builtin_players.py


def _value(v):
    if v in ("true", "false"):
        return v == "true"
    try:
        return float(v)
    except ValueError:
        return v


def parse(spec):
    """'NAME[:k=v,k=v]' -> (NAME, {k: v})."""
    name, _, rest = spec.partition(":")
    opts = {}
    for kv in filter(None, rest.split(",")):
        k, _, v = kv.partition("=")
        opts[k.strip()] = _value(v.strip())
    return name, opts


def factory(spec, seat, seed=0):
    name, opts = parse(os.environ.get("TEAM_NAME", "reference"))
    return BP.TeamPlayer(name, spec=spec, seat=seat, seed=seed, **opts)
