"""Step 4 (docs/ARCHITECTURE.md §7, "step 4: model-free validation"): format match matches of one player against the scripted
team at one level, true-state perception, no images, commands at once (tools/screen/play.py's delay 0; a swing is
timed by its own t); you bat first, as the format has it. One JSON per match in OUT (a seed already there is
skipped); screen/to_results.py turns them into tools/screen's results for tools/screen/gates.py. (tools/screen/play.py
plays one seat only in a format named "match" and builds view players: these matches are played here.)

    run_matches.py PLAYER LEVEL SEED0 SEED1 OUT
PLAYER (hooks.py lists them):
  reference        the scripted team's logic with the reference's parameters (REFERENCE: level 2's), true state
  replica          the reference with its own random stream renamed (the same play: the noise floor)
  baselines        nop (does nothing); fixed_swing (swings at every pitch FIXED_T after its release at the zone's
                   middle: no perception); random_swing (swings at half the pitches at a random time, height and place);
                   both pitch and field as the reference (construction: baselines use the reference's serve)
  skill necessity  never_swing, never_pitch, never_field: the reference without that skill (same decisions otherwise)
  capability       <cap>_<1|2> (1 weaker, 2 much weaker): the reference with one capability weakened
                   a1 perception: the ball's state at the release with noise (0.03 / 0.10 m, 0.3 / 1.0 m/s)
                   a2 physics: its flight predicted halfway to / with gravity only (no drag, no lift)
                   a3 embodiment: every walk capped at 0.5 / 0.3 m/s (0.8)
                   a4 real time: the batter decides 0.05 / 0.15 s after the release
                   b1 rules: swings at 0.5 / 1.0 of the balls (the zone ignored)
                   b2 strategy: pitches without learning the batter / always the zone's middle at 7 m/s
"""
import json
import math
import os
import sys
import time

SPORT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.dirname(os.path.dirname(SPORT)), SPORT]       # the repository, the sport

import numpy as np  # noqa: E402

import ball as BL  # noqa: E402
import batting  # noqa: E402
import field as F  # noqa: E402
import hands  # noqa: E402
from innings import ON_BASE  # noqa: E402
import match as M  # noqa: E402
import scripted  # noqa: E402
import tactics  # noqa: E402
from core.rng import stream  # noqa: E402
from core.sport import MatchConfig  # noqa: E402
from world import DT  # noqa: E402

BASE = ("reference", "replica", "nop", "fixed_swing", "random_swing", "never_swing", "never_pitch", "never_field")
FIXED_T, MID = 0.55, 0.53                        # s after the release (a 7 m/s pitch's flight); m (the zone's middle)
CAPS = {"a1": ((0.03, 0.3), (0.10, 1.0)), "a2": (0.5, 1.0), "a3": (0.5, 0.3), "a4": (0.05, 0.15), "b1": (0.5, 1.0),
        "b2": ("no_learning", "middle")}
PLAYERS = BASE + tuple(f"{c}_{k}" for c in CAPS for k in (1, 2))
# the reference's parameters (the scripted logic's: level 2's)
REFERENCE = {"delay": 1.0, "speeds": (7.0, 8.5), "spots": "quadrants", "chase": 0.0, "spread": 0.06, "dt": 0.005,
             "dh": 0.01, "swing": (0.95, 0.1), "learn": 1}


def ballistic(p, v, x_stop):
    """The flight under gravity alone to x = x_stop: (t, position, velocity) or None."""
    if v[0] >= 0:
        return None
    t = (x_stop - p[0]) / v[0]
    q = p + v * t + np.array([0.0, 0.0, -0.5 * 9.81 * t * t])
    return t, q, v + np.array([0.0, 0.0, -9.81 * t])


class Player(scripted.Team):
    """The scripted team (true state) with the reference's parameters and one change (PLAYER)."""

    def __init__(self, m, name: str, seed: int):
        super().__init__(m, "A", 3)
        self.name, self.cap = name, name[:2] if name[:2] in CAPS else None
        self.k = int(name[-1]) - 1 if self.cap else None
        self.noise = np.random.default_rng(10_000 + seed)
        if name == "replica":
            self.rng = stream(m.cfg, "scripted/A-replica")
        lv = dict(REFERENCE)
        if name == "never_swing":
            lv["swing"] = (0.0, 0.0)
        elif self.cap == "b2" and self.k == 1:
            lv.update(speeds=(7.0,), spots="middle", chase=0.0, spread=0.0, learn=0)
        elif self.cap == "b2":
            lv["learn"] = 0
        elif self.cap == "b1":
            lv["swing"] = (lv["swing"][0], CAPS["b1"][self.k])
        self.lv = lv

    def send(self, cmd):
        if self.cap == "a3" and cmd["type"] == "move":
            cmd = {**cmd, "speed": min(cmd.get("speed", 0.8), CAPS["a3"][self.k])}
        return super().send(cmd)

    def pitch(self):
        if self.name != "never_pitch":
            super().pitch()

    def field(self):
        if self.name != "never_field":
            super().field()

    def bat(self):
        if self.name in ("fixed_swing", "random_swing"):
            return self.blind_bat()
        if self.cap not in ("a1", "a2", "a4"):
            return super().bat()
        m, W = self.m, self.m.W
        if m.stage == "pitch" and "swing" not in self.done and (m.k - m.play.released) * DT > hands.CLEAR_S:
            if self.cap == "a4" and (m.k - m.play.released) * DT < CAPS["a4"][self.k]:
                return                                         # decides later
            self.done.add("swing")
            p, v, w = W.ball_pos(), W.ball_vel(), W.ball_spin()
            if self.cap == "a1":
                sp, sv = CAPS["a1"][self.k]
                p, v = p + self.noise.normal(0.0, sp, 3), v + self.noise.normal(0.0, sv, 3)
            q = self.predict(p, v, w)
            if q is None:
                return
            t, q = q
            strike = F.in_zone(q[1], q[2], BL.RADIUS)
            if self.rng.random() > self.lv["swing"][0 if strike else 1]:
                return
            self.send({"type": "swing", "t": m.k * DT + t + float(self.rng.normal(0.0, self.lv["dt"])),
                       "height": float(np.clip(q[2] + self.rng.normal(0.0, self.lv["dh"]), 0.3, 0.8)),
                       "y": float(np.clip(q[1] + self.rng.normal(0.0, self.lv["dh"]), -0.4, 0.4))})
        if m.stage == "play" and "run" not in self.done:
            self.done.add("run")
            _, (x, y) = tactics.first_base_spots(self.geo)
            self.send({"type": "move", "entity": "batter", "x": x, "y": y, "face": -math.pi / 4, "speed": 0.8})

    def blind_bat(self):
        """The simple baselines' batting: a swing at the release, without looking at the ball."""
        m = self.m
        if m.stage == "pitch" and "swing" not in self.done:
            self.done.add("swing")
            t, h, y = m.play.released * DT + FIXED_T, MID, 0.0
            if self.name == "random_swing":
                if self.noise.random() < 0.5:
                    return
                t = m.play.released * DT + float(self.noise.uniform(0.45, 0.65))
                h, y = float(self.noise.uniform(F.ZONE_LO, F.ZONE_HI)), float(self.noise.uniform(-0.2, 0.2))
            self.send({"type": "swing", "t": t, "height": h, "y": y})
        if m.stage == "play" and "run" not in self.done:
            self.done.add("run")
            _, (x, y) = tactics.first_base_spots(self.geo)
            self.send({"type": "move", "entity": "batter", "x": x, "y": y, "face": -math.pi / 4, "speed": 0.8})

    def predict(self, p, v, w):
        """The ball's crossing of the swing's contact plane: (time, point), the flight model weakened for a2."""
        x0 = batting.contact(0.5 * (F.ZONE_LO + F.ZONE_HI))["x"]
        full = BL.fly_to_x(p, v, w, x_stop=x0)
        if full is not None:
            full = BL.fly_to_x(p, v, w, x_stop=batting.contact(full[1][2], full[1][1])["x"])
        if self.cap != "a2":
            return None if full is None else (full[0], full[1])
        crude = ballistic(np.asarray(p, float), np.asarray(v, float), x0)
        if crude is None or full is None:
            return None if crude is None else (crude[0], crude[1])
        f = CAPS["a2"][self.k]
        return (1 - f) * full[0] + f * crude[0], (1 - f) * full[1] + f * crude[1]


def winner(m):
    """(the winner, the tie-break that decided: runs, hits or lot)"""
    for name, rule in m.tiebreaks():
        w = rule(m)
        if w is not None:
            return w, name
    return None, None


def run(name: str, level: int, seed: int) -> dict:
    t0 = time.time()
    m = M.Baseball(MatchConfig(sport="baseball", format="match", seats=("A",), seed=seed, level=level))
    team = None if name == "nop" else Player(m, name, seed)
    pitches, told = 0, 0
    while m.stage != "over":
        if team is not None:
            team.act()
        n = m.n_unit
        m.step()
        pitches += m.n_unit != n
        if team is not None:            # a plate appearance's end when it fields: what the match tells its own
            for e in m.log[told:]:      # scripted team (level 3's memory: Baseball.decide)
                if e["result"] and e["batting"] != team.side:
                    team.learned(e["result"] in ON_BASE)
            told = len(m.log)
        if m.review:
            m.resume()
    won, by = winner(m)
    return {"player": name, "level": level, "seed": seed, "scores": m.scores(), "winner": won, "decided_by": by,
            "pitches": pitches, "digest": str(m.state_digest())[:64], "wall_s": round(time.time() - t0),
            "log": m.log}


def main():
    name, level, s0, s1, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    assert name in PLAYERS, PLAYERS
    os.makedirs(out, exist_ok=True)
    for seed in range(s0, s1):
        path = os.path.join(out, f"{name}_L{level}_s{seed}.json")
        if os.path.exists(path):
            continue
        r = run(name, level, seed)
        with open(path, "w") as f:
            json.dump(r, f)
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
