#!/usr/bin/env python3
"""The goal trace of a soccer Run (OWNGOAL, Chi 11-03): every goal's touch chain with the ball's recorded state just
before each touch, for the goal attribution (framework/analyze/goal_attribution.py: an on-target shot that a defender
touches on its way in is the shooter's goal; an own goal only when the defending touch turned the ball in).

The worlds record these chains during the match since OWNGOAL (soccer_ssl-world-3, soccer-rc-22: final.json
goal_chains, the same format); this tool is the fallback for older matches. Their episode records no ball state, so
this replays the match (core.episode.replay, the recorded commands only) with an
observer that reads, after every control step, the ball (position, velocity, spin in the world frame) and who touched
it, and at each goal writes the touch spells since the last restart. Nothing of the match changes (the observer only
reads; the replay's state_sha is checked against the Run's replay_check.json).

    python3 tools/goal_trace.py RUN_DIR [--out FILE] [--world-seed N] [--plugin PLUGIN]

Run it where the sport's world runs (its image, cwd = a repository tree at the Run's source: the replay refuses
another float mode and a different source gives another game); the Run's world/episode.jsonl is read, the trace goes
to RUN_DIR/goal_trace.json (or --out). A hidden-seed episode needs RO_SEED / RO_SEED_SALT in the environment (as
python -m core.episode), or --world-seed (the world seed a series feed's replay header names). Sports: soccer_ssl,
soccer_hsl (ADAPTERS)."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCHEMA = "eo-goal-trace/1"
KEEP_STEPS = 6000              # the rows kept since the last restart (60 s SSL, 120 s HSL)
TOUCHES_KEEP = 12              # touch spells written per goal (the newest)


def _quat_rot(q, v):
    """v (body frame) rotated by the unit quaternion q = (w, x, y, z) into the world frame."""
    w, x, y, z = (float(c) for c in q)
    vx, vy, vz = (float(c) for c in v)
    # t = 2 q_vec x v; v' = v + w t + q_vec x t
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return [vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx)]


def _r(v, n=4):
    return [round(float(x), n) for x in v]


class _Adapter:
    """What the tracer reads of one sport's world after a control step."""
    sport = ""
    gap_steps = 10                       # a robot's new touch spell: after this many steps without touching

    def __init__(self, match):
        self.m = match

    def k(self) -> int: ...
    def ball(self) -> dict: ...                  # {"p", "v", "w"} world frame
    def touched(self) -> list: ...               # robots that touched the ball in the last step, the last toucher last
    def last_touch(self): ...                    # the referee's last touch (None after a restart)
    def new_goals(self) -> list: ...             # the goals since the previous call: [{k, team, robot, sign, ...}]
    def phys(self) -> dict: ...
    def team_of(self, robot) -> str | None: ...


class SSLAdapter(_Adapter):
    sport = "soccer_ssl"

    def __init__(self, match):
        super().__init__(match)
        self.w = match.w
        self.ref = self.w.referee
        self.n_ev = len(self.ref.events)
        self.lt_prev = None

    def k(self):
        return int(self.w.k)

    def ball(self):
        b = self.w.ball
        q = b.d.qpos[b.qa + 3:b.qa + 7]
        return {"p": _r(b.pos), "v": _r(b.vel), "w": _r(_quat_rot(q, b.spin), 2)}

    def touched(self):
        lt = self.ref.last_touch
        out = sorted(f"{t}{i}" for t, i in (getattr(self.ref, "_touching", None) or ()))
        key = (lt[0], lt[1]) if lt else None
        if lt is not None and key != self.lt_prev:
            name = f"{lt[0][0]}{lt[0][1]}"
            out = [x for x in out if x != name] + [name]
        self.lt_prev = key
        return out

    def last_touch(self):
        lt = self.ref.last_touch
        return f"{lt[0][0]}{lt[0][1]}" if lt else None

    def new_goals(self):
        evs = self.ref.events
        new, self.n_ev = evs[self.n_ev:], len(evs)
        out = []
        for e in new:
            if e.get("type") != "GOAL":
                continue
            team = e.get("team")
            out.append({"t": e.get("t"), "team": team, "robot": e.get("robot"), "sign": int(self.ref.sign(team)),
                        "penalty": bool(e.get("penalty")), "half": e.get("half")})
        return out

    def team_of(self, robot):
        for t in ("yellow", "blue"):
            if isinstance(robot, str) and robot.startswith(t):
                return t
        return None

    def phys(self):
        from sim import ball as B   # noqa: PLC0415  (the world's own modules: the plugin's directory is on sys.path)
        from sim import field as F  # noqa: PLC0415
        return dict(g=B.G, r=B.RADIUS, k=0.4, mu_slide=B.MU_SLIDE, roll_decel=B.ROLL_DECEL, restitution=0.54,
                    air_eps=0.003, line_x=F.OUT_X, half_w=F.GOAL_W / 2, h=F.GOAL_H, touch_y=F.OUT_Y,
                    source="sports/soccer_ssl/sim/ball.py, sim/field.py (restitution 0.54: ball.py)")


class HSLAdapter(_Adapter):
    sport = "soccer_hsl"

    def __init__(self, match):
        super().__init__(match)
        self.w = match.w
        self.n_goals = len(self.w.goals)
        self.contact = dict(self.w.ball_contact)

    def k(self):
        return int(self.w.k)

    def ball(self):
        w = self.w
        q = w.d.qpos[w._bq + 3:w._bq + 7]
        return {"p": _r(w.d.qpos[w._bq:w._bq + 3]), "v": _r(w.d.qvel[w._bv:w._bv + 3]),
                "w": _r(_quat_rot(q, w.d.qvel[w._bv + 3:w._bv + 6]), 2)}

    def touched(self):
        cur = self.w.ball_contact
        out = sorted(r for r, k in cur.items() if k != self.contact.get(r) and k >= 0)
        self.contact = dict(cur)
        lt = self.w.last_touch
        if lt in out:
            out = [x for x in out if x != lt] + [lt]
        return out

    def last_touch(self):
        return self.w.last_touch

    def new_goals(self):
        g = self.w.goals
        new, self.n_goals = g[self.n_goals:], len(g)
        return [{"t": round(x["k"] * 0.02, 2), "team": x.get("team"), "robot": x.get("robot"),
                 "sign": 1 if x.get("team") == "A" else -1, "own_goal_world": bool(x.get("own_goal")),
                 "penalty": bool(x.get("penalty_kick")), "awarded": x.get("why"), "period": x.get("period"),
                 "k_goal": x.get("k")} for x in new]

    def team_of(self, robot):
        return robot[0] if isinstance(robot, str) and robot[:1] in ("A", "B") else None

    def phys(self):
        import soccer as S              # noqa: PLC0415  (sports/soccer_hsl on sys.path)
        import soccer_scene as SC       # noqa: PLC0415
        k = 2.0 / 3.0 if getattr(SC, "BALL_SHELL", False) else 0.4
        return dict(g=9.81, r=SC.BALL_R, k=k, mu_slide=1.0, roll_decel=S.ROLL_DECEL, restitution=0.64,
                    air_eps=0.02, line_x=SC.HALF_L + SC.BALL_R, half_w=SC.GOAL_W / 2, h=SC.GOAL_H,
                    touch_y=SC.HALF_W + SC.BALL_R,
                    source="sports/soccer_hsl/soccer_scene.py, soccer.py (ROLL_DECEL; turf skid mu 1.0, vertical "
                           "restitution 0.64: soccer_scene.py BALL_SOLREF notes)")


ADAPTERS = {"soccer_ssl": SSLAdapter, "soccer_hsl": HSLAdapter}


class GoalTracer:
    """observer(match) for core.episode.replay: keeps the rows since the last restart, writes a goal's chain."""

    def __init__(self, sport):
        self.cls = ADAPTERS[sport]
        self.a = None
        self.rows = []                   # (k, ball, touched)
        self.goals = []
        self.phys = None

    def __call__(self, match):
        if self.a is None:
            self.a = self.cls(match)
            self.phys = self.a.phys()
        a = self.a
        row = (a.k(), a.ball(), a.touched())
        goals = a.new_goals()
        if goals:
            chain = self._spells(self.rows + [row])
            for g in goals:
                g.update(k=row[0], touches=chain[-TOUCHES_KEEP:],
                         teams={s["robot"]: a.team_of(s["robot"]) for s in chain})
                if g.get("robot") and g["robot"] not in g["teams"]:
                    g["teams"][g["robot"]] = a.team_of(g["robot"])
                self.goals.append(g)
        if a.last_touch() is None:       # play stopped / restarted: a new chain
            self.rows = [row]
        else:
            self.rows.append(row)
            if len(self.rows) > KEEP_STEPS:
                del self.rows[:len(self.rows) - KEEP_STEPS]

    def _spells(self, rows):
        gap = self.a.gap_steps
        spells = []
        for i, (k, _ball, touched) in enumerate(rows):
            for rob in touched:
                cur = spells[-1] if spells else None
                if cur and cur["robot"] == rob and k - cur["k1"] <= gap:
                    cur["k1"] = k
                    continue
                pre = rows[i - 1][1] if i > 0 else None
                spells.append({"robot": rob, "k0": k, "k1": k, "pre": pre, "at": rows[i][1]})
        return spells


def episode_rows(path, world_seed=None):
    from core.episode import EpisodeRows  # noqa: PLC0415
    rows = EpisodeRows(path)
    if world_seed is None:
        return rows

    class Patched:
        def __iter__(self):
            for r in rows:
                if r.get("ev") == "header":
                    r = dict(r, cfg=dict(r["cfg"], seed=int(world_seed)))
                    r.pop("seed_hidden", None)
                yield r
    return Patched()


def trace(run_dir, plugin=None, world_seed=None) -> dict:
    run_dir = Path(run_dir)
    ep = run_dir / "world" / "episode.jsonl"
    sys.path.insert(0, str(Path.cwd()))
    from core import episode as E, floatmode  # noqa: PLC0415
    head = E.read_header(ep)
    floatmode.ensure(floatmode.wanted("auto", head, ep.parent), "goal_trace")   # the match's float mode (re-exec)
    sport = head.get("sport") or head["cfg"]["sport"]
    if sport not in ADAPTERS:
        raise SystemExit(f"goal_trace: no adapter for {sport} (sports: {', '.join(ADAPTERS)})")
    plugin = plugin or str(Path.cwd() / "sports" / sport / "plugin.py")
    S = E.load_plugin(plugin)
    tracer = GoalTracer(sport)
    t0 = time.time()
    out = E.replay(S, episode_rows(ep, world_seed), observer=tracer, float_check=True)
    want = {}
    try:
        want = json.loads((run_dir / "world" / "replay_check.json").read_text())
    except (OSError, ValueError):
        pass
    return {"schema": SCHEMA, "sport": sport, "run_dir": str(run_dir), "revision": head.get("revision"),
            "source_sha": head.get("source_sha"), "phys": tracer.phys,
            "replay": {"state_sha": out["state_sha"], "scores": out["scores"], "k": out["k"],
                       "state_sha_match": (out["state_sha"] == want.get("state_sha")) if want else None,
                       "wall_s": round(time.time() - t0, 1)},
            "goals": tracer.goals}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--out")
    ap.add_argument("--plugin")
    ap.add_argument("--world-seed", type=int)
    a = ap.parse_args(argv)
    tr = trace(a.run_dir, a.plugin, a.world_seed)
    out = Path(a.out) if a.out else Path(a.run_dir) / "goal_trace.json"
    out.write_text(json.dumps(tr, indent=1) + "\n")
    print(json.dumps({"out": str(out), "goals": len(tr["goals"]), **tr["replay"]}))
    return 0 if tr["replay"]["state_sha_match"] is not False else 1


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    sys.exit(main())
