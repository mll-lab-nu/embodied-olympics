"""End-to-end matches for the termination bound (sport.toml [termination]: a half-inning's time limit and the
slowdown): format single, the truth reference (builtin_players.Reference with the ball's true position, the high
level, as screen/opponents.py plays it) on seat A against the official opponent at LEVEL; or a duel of two truth
references. In process, the match's time only (no slowdown).

    python3 sports/baseball/screen/e2e.py single LEVEL SEED OUT.json
    python3 sports/baseball/screen/e2e.py duel SEED OUT.json
    python3 sports/baseball/screen/e2e.py table OUT.json ...

OUT.json: per half-inning its match time from its first pitch's placing to its end and how it ended (3 outs, the run
cap, the time limit, the game over), the score, the steps, the wall time; table: the halves' lengths and the bound
each option gives (1800 + units x 120 + units x T x slowdown).
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
REPO = SPORT.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "framework")]
from core.episode import load_plugin  # noqa: E402

load_plugin(str(SPORT / "plugin.py"))
import numpy as np  # noqa: E402

import builtin_players as BP  # noqa: E402
import match as M  # noqa: E402
import plugin as P  # noqa: E402
import reference_check as RC  # noqa: E402
from core import local  # noqa: E402
from core.sport import MatchConfig  # noqa: E402
from world import DT  # noqa: E402

PLUGIN = str(SPORT / "plugin.py")


class Watched:
    """The sport with each match's half-innings' starts recorded (Match.half_k0 at each change)."""

    def __init__(self, sport):
        self.sport, self.match, self.starts = sport, None, []

    def __getattr__(self, name):
        return getattr(self.sport, name)

    def build(self, cfg):
        m = self.sport.build(cfg)
        step, starts = m.step, self.starts

        def watched():
            out = step()
            key = (m.game.inning, m.game.top)
            if m.ump is not None and m.ump.released is not None and (not starts or starts[-1][0] != key):
                starts.append((key, round(m.half_k0 * DT, 2)))
            return out
        m.step = watched
        self.match = m
        return m


def play(fmt: str, level: int | None, seed: int) -> dict:
    seats = ("A",) if fmt == "single" else ("A", "B")
    cfg = MatchConfig(sport="baseball", format=fmt, seats=seats, seed=seed, first="A", action_level="high",
                      level=level)
    sport = Watched(P.SPORT)
    players = {}
    for s in seats:
        spec = local.seat_spec(P.SPORT, cfg, s, plugin=PLUGIN)
        players[s] = BP.Reference(spec, s, seed, eye=RC.TruthEye(lambda: sport.match.W.ball_pos()))
    t0 = time.time()
    r = local.play(sport, cfg, players, render=False, plugin=PLUGIN)
    m = sport.match
    try:
        return summary(fmt, level, seed, r, m, sport.starts, t0)
    except Exception as e:                                          # noqa: BLE001  (the raw record, not the hours)
        return {"error": repr(e), "starts": sport.starts, "log": m.game.log, "k": m.k,
                "r": {k: v for k, v in r.items() if k != "final_fields"}}


def summary(fmt, level, seed, r, m, starts, t0) -> dict:
    ends = [d for d in m.game.log if d["kind"] in ("half_over", "game_over")]
    halves = []
    for (key, t_start) in starts:
        end = next((d for d in ends if (d["inning"], d["top"]) == key), None)
        halves.append({"inning": key[0], "top": key[1], "start_s": t_start, "end_s": None if end is None else end["t"],
                       "length_s": None if end is None else round(end["t"] - t_start, 2),
                       "how": None if end is None else end["text"]})
    return {"format": fmt, "level": level, "seed": seed, "finished": r["finished"], "scores": r["scores"],
            "winner": r["winner"], "decided_by": r["decided_by"], "k": r["k"], "match_s": round(r["k"] * DT, 1),
            "halves": halves, "half_s_limit": M.HALF_S, "stats": r["final_fields"]["stats"],
            "umpire_errors": len(r["final_fields"]["umpire_errors"]), "wall_s": round(time.time() - t0, 1)}


def table(paths) -> str:
    rows = [json.load(open(p)) for p in paths]
    out = ["| match | match s | halves (s, how) | score |", "|---|---|---|---|"]
    lengths, limited = [], 0
    for r in rows:
        hs = ", ".join(f"{h['length_s']:.0f} {'limit' if h['how'] == 'time limit' else h['how']}" for h in r["halves"]
                       if h["length_s"] is not None)
        lengths += [h["length_s"] for h in r["halves"] if h["length_s"] is not None]
        limited += sum(h["how"] == "time limit" for h in r["halves"])
        name = f"{r['format']} L{r['level']} s{r['seed']}" if r["format"] == "single" else f"duel s{r['seed']}"
        out.append(f"| {name} | {r['match_s']} | {hs} | {r['scores']} |")
    L = np.asarray(lengths, float)
    if len(L):
        out.append(f"\nhalves {len(L)}: median {np.median(L):.0f} s, p90 {np.percentile(L, 90):.0f} s, max {L.max():.0f}"
                   f" s; ended by the time limit {limited}")
        for T in (142.0, 286.0):
            out.append(f"cap {T:.0f} s: {np.mean(L >= T - 1):.0%} of the halves would reach it")
    return "\n".join(out)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "table":
        print(table(a[1:]))
        sys.exit()
    if a[0] == "single":
        res = play("single", int(a[1]), int(a[2]))
        path = a[3]
    else:
        res = play("duel", None, int(a[1]))
        path = a[2]
    with open(path, "w") as f:
        json.dump(res, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != "stats"}, default=str))
