"""Stress test of a throwing event (after the implementation, before the checks): random matches (any seed, any level,
either action level) where the athlete sends random legal and illegal commands at random moments (before the stance,
during a plan, after the release, between trials, after the final), in bursts of several per step, and odd motions
(the hand and the implement into the ground or the body, a release at once, no release for the whole minute), the
reference's own throws mixed in so that trials land. Checked:

  every step   no exception but a refusal (core.sport.Refused); every state finite; MuJoCo never resets the model;
               no robot part deeper than PEN_ROBOT into anything (the implement's dent in the ground: reported)
  every trial  a mark xor a foul; a mark is non-negative, its landing beyond the circle (arc) inside the sector
  every match  it ends within K_MAX control steps; the same commands at the same steps in a fresh match give the same
               state digest and final fields (determinism)

    python3 -m kit.throwing.stress sports/<event>/plugin.py [--matches N] [--seed S] [--out FILE]
"""
from __future__ import annotations

import argparse
import json
import math
import traceback

import numpy as np

from core.sport import FINISHED, UNIT_OVER, MatchConfig, Refused, parse_action
from kit.throwing import venue as rules

PEN_ROBOT = 0.03               # m: a robot geom this deep into anything is a finding
K_MAX = 80_000                 # control steps: 6 trials x (60 s + 1 s settle) at 100 Hz, with margin
SEEDS = (0, 1, 2, 7, 12345, 2 ** 31 - 1, 2 ** 40, -5)


class Junk:
    """Random command bodies for one event, legal and illegal (rng: numpy Generator)."""

    def __init__(self, ev, spec, rng):
        self.ev, self.spec, self.g = ev, spec, rng
        self.joints = spec["robot"]["joints"]
        self.stand = np.asarray(spec["robot"]["stand"], float)
        self.groups = list(spec["robot"]["groups"])

    def num(self, lo, hi, odd=0.08):
        r = self.g.uniform()
        if r < odd / 4:
            return float("nan")
        if r < odd / 2:
            return float(self.g.choice([1e9, -1e9, float("inf")]))
        if r < 3 * odd / 4:
            return str(self.g.uniform(lo, hi))
        if r < odd:
            return None
        return round(float(self.g.uniform(lo, hi)), 4)

    def stance(self):
        b = {"type": "stance", "x": self.num(-2.0, 2.0), "y": self.num(-1.5, 1.5), "facing": self.num(-400, 400)}
        if self.ev.venue.kind == "arc":
            b["x"] = self.num(-40.0, 2.0)
        return self.drop(b)

    def rows(self, cols, n):
        kind = self.g.integers(4)
        q = np.tile(self.stand[cols], (n, 1))
        if kind == 0:                                             # a slow wander inside the ranges
            q += np.cumsum(self.g.normal(0, 0.01, q.shape), axis=0)
        elif kind == 1:                                           # straight to a random legal pose (too fast, often)
            lo = np.array([self.joints[c]["range"][0] for c in cols])
            hi = np.array([self.joints[c]["range"][1] for c in cols])
            q += np.linspace(0, 1, n)[:, None] * (self.g.uniform(lo, hi) - q[0])
        elif kind == 2:                                           # out of range
            q += self.g.normal(0, 3.0, q.shape)
        else:                                                     # bow to the ground: the hand and the implement down
            names = [self.joints[c]["name"] for c in cols]
            for k, nm in enumerate(names):
                if nm.endswith("hip_pitch_joint"):
                    q[:, k] = np.linspace(q[0, k], -1.6, n)
                if nm.endswith("knee_joint"):
                    q[:, k] = np.linspace(q[0, k], 2.0, n)
        if self.g.uniform() < 0.03:
            q[self.g.integers(n), self.g.integers(len(cols))] = float("nan")
        return np.round(q, 4).tolist()

    def plan(self, k):
        gs = str(self.g.choice(["legs,waist,arms", "arms", "waist,arms", "legs", "arms,legs", "wings", ""]))
        cols = [i for g in gs.split(",") if g in self.spec["robot"]["groups"]
                for i in self.spec["robot"]["groups"][g]] or list(range(len(self.joints)))
        n = int(self.g.choice([0, 1, 5, 40, 150, 300, 301]))
        b = {"type": "plan", "groups": gs, "rows": self.rows(cols, max(n, 1))[:n] if n else [],
             "release_s": self.num(-1.0, 3.0) if self.g.uniform() < 0.7 else -1.0}
        if self.g.uniform() < 0.4:
            b["k0"] = int(k + self.g.integers(-50, 400)) if self.g.uniform() < 0.9 else self.num(-1e6, 1e6)
        if self.g.uniform() < 0.3:
            b["qd"] = np.round(self.g.normal(0, 2.0, (max(n, 1) + int(self.g.integers(-1, 2)), len(cols))), 3).tolist()
        if self.g.uniform() < 0.2:
            b["kp"] = [self.num(0, 1500) for _ in cols]
            if self.g.uniform() < 0.8:
                b["kd"] = [self.num(0, 60) for _ in cols]
        return self.drop(b)

    def walk(self):
        return self.drop({"type": "walk", "vx": self.num(-2, 2), "vy": self.num(-2, 2), "wz": self.num(-3, 3)})

    def handback(self):
        return {"type": "handback", "group": str(self.g.choice(["legs", "waist", "arms", "head", ""]))}

    def throw(self):
        lib = self.spec.get("throws") or []
        if lib and self.g.uniform() < 0.6:
            e = lib[int(self.g.integers(len(lib)))]
            return {"type": "throw", "speed": e["speed"], "angle": e["angle"],
                    "heading": round(e["heading"] + e["stance"]["facing"] + float(self.g.normal(0, 8)), 3)}
        return self.drop({"type": "throw", "speed": self.num(-5, 60), "angle": self.num(-90, 120),
                          "heading": self.num(-400, 400)})

    def junk(self):
        bad = [None, [], "throw", {}, {"type": "jump"}, {"type": "plan", "entity": "1"},
               {"type": "stance", "x": 0, "y": 0, "facing": 0, "extra": 1}]
        return bad[int(self.g.integers(len(bad)))]

    def drop(self, b):
        if self.g.uniform() < 0.05:
            b.pop(str(self.g.choice([k for k in b if k != "type"] or ["type"])), None)
        return b

    def one(self, level, k):
        r = self.g.uniform()
        if r < 0.05:
            return self.junk()
        if level == "high":
            return self.throw() if r < 0.8 else self.g.choice([self.stance, self.walk])()
        return (self.stance() if r < 0.2 else self.plan(k) if r < 0.8 else self.walk() if r < 0.9
                else self.handback())


def reference_bodies(ev, spec, level):
    """The reference technique's commands (its stance and its plan; high level: its library entry as a throw)."""
    stance, plan = ev.techniques["standing"].commands(ev.robot)
    if level == "high":
        e = next((e for e in spec.get("throws") or [] if e["technique"] == "standing" and e["shift_ms"] == 0), None)
        return [] if e is None else [{"type": "throw", "speed": e["speed"], "angle": e["angle"],
                                      "heading": round(e["heading"] + e["stance"]["facing"], 3)}]
    return [stance, {k: v for k, v in plan.items()}]


def deepest(m, d, robot) -> tuple[float, str]:
    """The deepest contact of a robot geom (m) and its pair (one that pushes: not a let-go implement's, world.OFF)."""
    worst, what = 0.0, ""
    for i in range(d.ncon):
        c = d.contact[i]
        if (c.geom1 in robot or c.geom2 in robot) and not c.exclude and -c.dist > worst:
            worst = -float(c.dist)
            what = f"{m.geom(c.geom1).name or c.geom1} x {m.geom(c.geom2).name or c.geom2}"
    return worst, what


def play(sport, ev, cfg, script=None, rng=None):
    """One match. With rng: random commands, logged as the script [(k, body)]; with a script: those commands at those
    steps. Returns (report, script, digest, final fields)."""
    m = sport.build(cfg)
    seat = cfg.seats[0]
    layer = sport.action_layer(cfg.action_level)
    spec = sport.spec(cfg, seat, m)
    junk = Junk(ev, spec, rng) if rng is not None else None
    log, todo = [], list(script or [])
    rep = {"commands": 0, "refused": 0, "rejected": 0, "crashes": [], "nonfinite": 0, "unstable": 0,
           "robot_pen_m": 0.0, "robot_pen": "", "implement_ground_pen_m": 0.0}
    robot = set(m.W.robot_geoms)
    imp = set(m.W.mine)
    queue = []
    while m.phase().state != FINISHED and m.k < K_MAX:
        if m.phase().state == UNIT_OVER:
            m.resume()
        if junk is not None:
            if m.on_turn(seat) and not m.W.moving and rng.uniform() < 0.05:
                queue += reference_bodies(ev, spec, cfg.action_level)        # a real throw now and then
            n = int(rng.choice([0] * 12 + [1] * 3 + [3, 8]))                 # mostly quiet, sometimes bursts
            bodies = queue[:1] + [junk.one(cfg.action_level, m.k) for _ in range(n)]
            queue = queue[1:]
        else:
            bodies = []
            while todo and todo[0][0] == m.k:
                bodies.append(todo.pop(0)[1])
        for body in bodies:
            log.append((m.k, body))
            rep["commands"] += 1
            try:
                cmd = parse_action(layer, seat, body, m, {})
                low, _ = layer.lower(seat, cmd, None, m)
                out = m.apply(seat, low) or {}
                rep["rejected"] += "rejected" in out
            except Refused:
                rep["refused"] += 1
            except Exception:                                         # a crash: what and with what
                rep["crashes"].append({"k": m.k, "body": json.dumps(body, default=str)[:400],
                                       "error": traceback.format_exc().strip().splitlines()[-1]})
        m.step()
        d = m.W.data
        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
            rep["nonfinite"] += 1
        p, what = deepest(m.W.model, d, robot)
        if p > rep["robot_pen_m"]:
            rep["robot_pen_m"], rep["robot_pen"] = round(p, 4), what
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 in imp or c.geom2 in imp) and m.W.ground_id in (c.geom1, c.geom2):
                rep["implement_ground_pen_m"] = max(rep["implement_ground_pen_m"], round(-float(c.dist), 4))
    rep["unstable"] = sum(1 for t in m.trials if t.get("foul") and "unstable" in str(t.get("foul")))
    rep["k"], rep["finished"] = m.k, m.phase().state == FINISHED
    rep["verdicts"] = verdict_problems(ev, m.trials)
    return rep, log, m.state_digest(), json.loads(json.dumps(m.final_fields(), default=str))


def verdict_problems(ev, trials) -> list[str]:
    out = []
    for t in trials:
        if (t["mark"] is None) == (t["foul"] is None):
            out.append(f"round {t['round']} bib {t['bib']}: mark {t['mark']} and foul {t['foul']}")
        elif t["mark"] is not None:
            p = t["landing"]
            if t["mark"] < 0 or p is None or not rules.in_sector(ev.venue, p) or not rules.beyond(ev.venue, p):
                out.append(f"round {t['round']} bib {t['bib']}: mark {t['mark']} landing {p}")
            elif not math.isfinite(t["mark"]):
                out.append(f"round {t['round']} bib {t['bib']}: mark {t['mark']}")
    return out


def run(plugin: str, matches: int, seed: int) -> dict:
    from core.episode import load_plugin
    sport = load_plugin(plugin)
    ev = sport.ev
    rng = np.random.default_rng(seed)
    out = []
    for i in range(matches):
        level = ("low", "high")[i % 2]
        cfg = MatchConfig(sport=ev.name, format="single", seats=("A",), seed=int(SEEDS[i % len(SEEDS)]), first="A",
                          action_level=level, level=int(1 + i % 3))
        rep, log, dig, fin = play(sport, ev, cfg, rng=rng)
        rep2, _, dig2, fin2 = play(sport, ev, cfg, script=log)
        rep.update(match=i, seed=cfg.seed, level=level, field=cfg.level, replay_same=dig == dig2 and fin == fin2)
        out.append(rep)
        print(json.dumps({k: rep[k] for k in ("match", "seed", "level", "commands", "refused", "rejected", "k",
                                              "finished", "replay_same", "nonfinite", "robot_pen_m",
                                              "implement_ground_pen_m")}), "crashes", len(rep["crashes"]),
              "verdicts", len(rep["verdicts"]), flush=True)
    return {"event": ev.name, "matches": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("plugin")
    ap.add_argument("--matches", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    rep = run(a.plugin, a.matches, a.seed)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rep, f, indent=1, default=str)


if __name__ == "__main__":
    main()
