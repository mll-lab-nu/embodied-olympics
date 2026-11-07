"""The official levels' ladder (the unified level rule of 2026-11-06: three official levels, L2 beats L1 and L3 beats L2
with confidence intervals, the reference's wins fall with the level, the practice player against each level): format
match matches in process, as stage 5 plays them (reference_check.py), one JSON per match.

    python3 sports/baseball/screen/ladder.py match A LEVEL SEED FIRST OUT.json
    python3 sports/baseball/screen/ladder.py table DIR [DIR ...]

A, on seat A (the match's first side):
  L<n>   the official opponent's level n (scripted.PeerTeam; a peer level only: the privileged top level reads the
         other side's commands and plays only the opponent's side) on seat A at the low level, no seat program
  truth  the reference with the ball's true position (stage 5's truth reference, the high level)
  pp     the practice player (practice_player/partner.py, mode strong) at the low level, observing every control step,
         with its own side's truth of the ball (game.practice_truth) as in a practice world
LEVEL: the official opponent (the match's other side). FIRST: A or B, the side that bats first (the top of every
inning; the format's default is A). table: per pairing the wins of the stronger side with Wilson 95 % intervals and
the share of runs with a match-bootstrap 95 % interval.
"""
from __future__ import annotations

import glob
import json
import math
import os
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
import plugin as P  # noqa: E402
import reference_check as RC  # noqa: E402
import robots as R  # noqa: E402
import scripted  # noqa: E402
from core import local  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = str(SPORT / "plugin.py")


class Idle:
    def act(self, view):
        return None


class Sport:
    """The sport with each match kept; a peer level's team on side A (Match.extra, screening only) or the practice
    player's truth on seat A's observation."""

    def __init__(self, team_level=None, truth_for=None):
        self.sport, self.match, self.team_level, self.truth_for = P.SPORT, None, team_level, truth_for

    def __getattr__(self, name):
        return getattr(self.sport, name)

    def build(self, cfg):
        m = self.sport.build(cfg)
        if self.team_level is not None:
            m.extra.append(scripted.PeerTeam(m, m.sides[0], self.team_level))
            m.reset()
        if self.truth_for is not None:
            seat, observe = self.truth_for, m.observe

            def observed(s, query=None):           # plugin.pp_truth's field, on the practice player's seat
                out = observe(s, query)
                if s == seat:
                    W, h = m.W, m.W.hands.holder
                    held = None if h is None else {"side": m.fielding() if h[0] in R.DEFENCE else m.batting(),
                                                   "entity": m.entity_of(h[0])}
                    out["game"] = {**out["game"], "practice_truth": {
                        "ball": {"pos": [round(float(x), 4) for x in W.ball_pos()],
                                 "vel": [round(float(x), 4) for x in W.ball_vel()], "held_by": held}}}
                return out
            m.observe = observed
        self.match = m
        return m


def play(a: str, level: int, seed: int, first: str) -> dict:
    team = int(a[1:]) if a[:1] == "L" else None
    low = a != "truth"
    cfg = MatchConfig(sport="baseball", format="match", seats=("A",), seed=seed, first=first,
                      action_level="low" if low else "high", level=level)
    sport = Sport(team, "A" if a == "pp" else None)
    every = 5
    if team is not None:
        players = {"A": Idle()}
    else:
        spec = local.seat_spec(P.SPORT, cfg, "A", plugin=PLUGIN)
        if a == "truth":
            players = {"A": BP.Reference(spec, "A", seed, eye=RC.TruthEye(lambda: sport.match.W.ball_pos()))}
        elif a == "pp":
            sys.path.insert(0, str(SPORT / "practice_player"))
            import partner
            players, every = {"A": partner.Partner(spec, "A", seed)}, 1
        else:
            raise SystemExit(f"unknown player {a!r}")
    t0 = time.time()
    r = local.play(sport, cfg, players, render=False, plugin=PLUGIN, every=every)
    ff = r["final_fields"]
    return {"a": a, "level": level, "seed": seed, "first": first, "finished": r["finished"],
            "winner": r["winner"], "won": r["winner"] == "A", "scores": [r["scores"]["A"], r["scores"]["opponent"]],
            "decided_by": r.get("decided_by"), "k": r["k"], "stats": ff.get("stats"),
            "opponent": ff.get("opponent"), "revision": P.REVISION, "wall_s": round(time.time() - t0, 1)}


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (0.0, 1.0)
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


def boot_share(pairs, n_boot: int = 4000, seed: int = 0) -> tuple:
    """The share of runs (x : y summed over matches) and its match-bootstrap 95 % interval."""
    a = np.asarray(pairs, float)
    tot = a.sum()
    share = a[:, 0].sum() / tot if tot else 0.5
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        s = a[rng.integers(0, len(a), len(a))]
        t = s.sum()
        bs.append(s[:, 0].sum() / t if t else 0.5)
    return round(float(share), 3), (round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3))


def load(dirs) -> list:
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "**", "*.json"), recursive=True)):
            try:
                x = json.load(open(f))
            except (OSError, ValueError):
                continue
            if isinstance(x, dict) and "a" in x and "level" in x:
                rows.append(x)
    return rows


def pairing(rows: list) -> dict:
    """{(x, y): [(x's runs, y's runs, x won)]}: a peer-vs-level pairing keyed by its two levels, the lower first;
    truth / pp against a level keyed (player, level)."""
    out: dict = {}
    for r in rows:
        if not r.get("finished"):
            continue
        a, lv = r["a"], r["level"]
        sa, sb = r["scores"]
        if a[:1] == "L":
            x = int(a[1:])
            if x < lv:
                out.setdefault((x, lv), []).append((sa, sb, r["won"]))
            else:
                out.setdefault((lv, x), []).append((sb, sa, not r["won"]))
        else:
            out.setdefault((a, lv), []).append((sa, sb, r["won"]))
    return out


def table(dirs) -> str:
    g = pairing(load(dirs))
    lines = ["| pairing | matches | wins of the second | Wilson 95 % | share of runs of the second | bootstrap 95 % |",
             "|---|---|---|---|---|---|"]
    for key in sorted(g, key=lambda k: (isinstance(k[0], str), str(k))):
        rs = g[key]
        n = len(rs)
        if isinstance(key[0], int):          # level x vs level y (x < y): y's wins
            k = sum(not w for _, _, w in rs)
            share, ci = boot_share([(b, a) for a, b, _ in rs])
            name = f"L{key[1]} vs L{key[0]}"
        else:                                # a player vs a level: the player's wins
            k = sum(w for _, _, w in rs)
            share, ci = boot_share([(a, b) for a, b, _ in rs])
            name = f"{key[0]} vs L{key[1]}"
        lines.append(f"| {name} | {n} | {k} | {wilson(k, n)} | {share} | {ci} |")
    return "\n".join(lines)


def main(argv) -> int:
    if argv[:1] == ["match"] and len(argv) == 6:
        a, level, seed, first, out = argv[1], int(argv[2]), int(argv[3]), argv[4], argv[5]
        res = play(a, level, seed, first)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res))
        print(json.dumps({k: res[k] for k in ("a", "level", "seed", "first", "winner", "scores", "wall_s")}))
        return 0
    if argv[:1] == ["table"]:
        print(table(argv[1:]))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
