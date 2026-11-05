"""Training-ground drills ("training-ground tests", the user's decision of 2026-10-18; the drills specification, internal design notes): a capability
diagnostic run with the agent's FINAL program (the one it played the match with), reported apart from the match
result. Never part of a match. Format match only (your seat commands both robots of side A).

The program runs unchanged (black box): the same API, observation, cameras, clock and the same review after every
unit; only what happens on the other side of the net changes. The opponents' two robots stand parked beside their
court (PARK), out of every ball's way; nobody plays the ball back. The hall is calm (no wind: the windsocks hang).
Every unit is judged by the match's referee (referee.py) and ends as a rally does; the side switches and the set's end
are off; the drill ends after its last unit.

Drill `receive` (the ball machine): each unit one machine ball of a fixed set (drill_feeds.json, built by
`python3 drill.py build`, seed BUILD_SEED): your robots stand where the match's receivers stand (WAIT: plugin
RECEIVERS_X, RECEIVERS_Y), the ball rests on the palm of a parked opponent robot (the observation reads as the
opponent's service: situation "service", serving false); LAUNCH_S after the whistle the machine puts the ball in flight from its launch
point (plugin.Volley.launch, the practice world's launcher: the world's ball let go at p0 with velocity v0) towards your
half: an opponent's ball in play (situation "rally"); you play it as in the match: up to three hits, then over the net. Ball
set: easy / medium / hard x 10 (TIERS: services at the receivers, services anywhere and free balls, the L2 / L3
scripted pair's drives), interleaved; each ball checked to cross the net inside the crossing space with room to spare,
to land in your court clear of the lines, and to be received by the upper-bound receivers of b9.py (the scripted pair
at BEST, true state, waiting where your robots stand) without wind.

Drill `serve`: SERVES units; your robots serve in turn (robot 1 first) as in the match (12.4: a toss, the hit within
5 s, from the service zone; over the net inside the antennae, in the court); nobody receives; a fault ends the unit (no
second service: each attempt is a unit).

Seeds: the ball set is the same for every program; RCB_SEED only draws the machine's scatter (each launch's speed off by
SCATTER[0] (relative, sd) and its direction by SCATTER[1] rad (sd); the world has no other randomness once the wind is
off), so three seeds are three runs of the same balls.

Per unit (final.json `drill` rows) the ladder, black box (what any way of playing must reach; no target point):
  receive  received (the first touch of yours lifted the ball at least RISE m above where it met it: b9's good
           receive; a ball dropping onto a robot that stands still does not rise so), over_net (it then crossed the net
           inside the crossing space: within three hits, since a fourth ends the unit), landed_in (it came down in the
           opponents' court: your point by 8.3); besides: touched (any touch, palm or body: a standing robot is met by
           many balls aimed at it), palm_first, hits (yours before it went over), the rule that ended the unit, falls
           of your robots, the program's first command after the launch (sim time).
  serve    served (a service hit after a toss), over_net, legal (it landed in the opponents' court: 8.3), the fault's
           rule otherwise.
Summary per tier and overall (rates). Selected by the sim's environment: RCB_DRILL=receive|serve
(tools/offline_eval.py --drill NAME); RCB_DRILL_N limits the number of units.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from court import SCALE

HERE = Path(__file__).resolve().parent
FEEDS_FILE = HERE / "drill_feeds.json"
DRILLS = ("receive", "serve")
LAUNCH_S = 2.0                 # the machine launches this long after the whistle (a match's server takes 1-3 s)
SERVES = 10                    # units of drill `serve`
PARK = (2.0, 4.5)              # the opponents' robots: this far behind their end line, y = +-this (out of the way)
SCATTER = (0.01, 0.005)        # the machine's scatter: speed (relative sd), direction (rad sd, about z)
BUILD_SEED = 20261018
RISE = 0.5                     # m: a first touch that lifts the ball at least this far is a reception (b9.RISE)
NET_ROOM = 0.15                # m: every ball's bottom passes this far over the net's top (and inside the antennae)
LINE_ROOM = 0.15               # m: every ball lands this far inside the lines
WAIT = (3.6 * SCALE, 1.5 * SCALE)   # where the receivers stand (plugin.setup: RECEIVERS_X, RECEIVERS_Y)

# The ball set, for the receiving side on the half x < 0 (the launch from x > 0; mirrored for the other half). A tier
# draws its balls from its kinds: (share, launch point ranges x0 (m from the net), y0, z0, apex range, landing: depth
# (m from the net) and |y| range). serve: from behind the far end line, rising past 4 m as a match's services (the
# scripted pair's 4.3-4.8 m); free: the L1 scripted pair's ball over (from its contact 1.6 m off the net at 1.3 m,
# apex 3.2 m); drive: the L2 / L3 pair's (apex 2.9 m), faster and flatter. (Set at the 2.24 m net of revisions 8-14;
# the net_clearance of drill_feeds.json is over today's net. Lengths: set on the 12 x 6 m court, times
# court.SCALE: TIERS.)
_TIERS_12M = {
    "easy":   [dict(kind="serve", n=10, x0=(6.3, 6.7), y0=(-2.0, 2.0), z0=(0.7, 1.0), apex=(4.3, 4.8),
                    depth=(3.2, 4.2), y=(0.9, 2.1))],
    "medium": [dict(kind="serve", n=5, x0=(6.3, 6.7), y0=(-2.4, 2.4), z0=(0.7, 1.0), apex=(4.0, 4.6),
                    depth=(3.0, 5.7), y=(0.0, 2.76)),
               dict(kind="free", n=5, x0=(1.2, 2.4), y0=(-1.6, 1.6), z0=(1.2, 1.4), apex=(3.0, 3.4),
                    depth=(3.0, 5.7), y=(0.0, 2.76))],
    "hard":   [dict(kind="drive", n=10, x0=(1.2, 2.4), y0=(-1.6, 1.6), z0=(1.2, 1.4), apex=(2.75, 3.1),
                    depth=(2.6, 5.7), y=(0.0, 2.76))],
}
TIERS = {tier: [dict(c, **{k: tuple(SCALE * v for v in c[k]) for k in ("x0", "y0", "depth", "y")}) for c in kinds]
         for tier, kinds in _TIERS_12M.items()}


# ---------------------------------------------------------------------------------------------- the ball set
def _spec():
    from core.spec import load
    S = load(str(HERE))["spec"]
    return S["ball"] | {"air_density_kg_m3": S["air_density_kg_m3"]}


def check_flight(fl, p0, v0) -> dict | None:
    """The ball's flight from the launch without wind: None unless it crosses the net once inside the crossing space
    with NET_ROOM to spare and lands in the receiving court (x < 0) LINE_ROOM inside the lines; else its facts."""
    import court
    path = fl.path(p0, v0, t_max=6.0)
    cross = None
    for (_, a, _), (_, b, _) in zip(path, path[1:]):
        c = court.crossing(a, b)
        if c is not None:
            if cross is not None or c[2] - fl.r < court.NET_TOP + NET_ROOM or abs(c[1]) + fl.r > court.ANTENNA_Y - 0.1:
                return None
            cross = c
    t, end = path[-1][0], path[-1][1]
    if cross is None or not (-court.HALF_L + LINE_ROOM <= end[0] <= -LINE_ROOM) or abs(end[1]) > court.HALF_W - LINE_ROOM:
        return None
    return {"t_land": round(float(t), 3), "land": [round(float(end[0]), 3), round(float(end[1]), 3)],
            "net_clearance": round(float(cross[2] - fl.r - court.NET_TOP), 3),
            "apex": round(float(max(q[1][2] for q in path)), 3),
            }


def feasible(sport, p0, v0, seed: int) -> tuple[bool, str]:
    """The upper-bound receivers (b9.py: the scripted pair at BEST, the ball's true state, waiting at WAIT) receive
    this ball in a calm hall: (good, why). The ball as the drill launches it: an opponent's ball in play."""
    import b9
    import referee as R
    from core.sport import MatchConfig
    from plugin import PIN, SERVER_ARMS
    cfg = MatchConfig(sport="beachvolleyball", format="match", seats=("A",), seed=seed, first="A",
                      action_level="high", level=3, params=PIN)
    m = sport.build(cfg)
    m.W.wind = np.zeros(3)
    T = m.scripted
    T.lead = 0                                                   # (the robots' bound: every play at once)
    for i, y in zip((0, 1), (3.5, -3.5)):                       # the other pair out of the ball's way (its server
        m.W.place(i, -b9.court.HALF_L - 2.0, y, 0.0, SERVER_ARMS if i == m.server else None)   # holding it: b9)
    h = m.side_of_robot(T.robots[0])                             # +1: the ball set mirrored (x, y -> -x, -y)
    for i, y in zip(T.robots, (-WAIT[1], WAIT[1])):
        m.W.place(i, h * WAIT[0], y, 0.0 if h < 0 else math.pi)
    for _ in range(30):
        m.step()
    T.tech = dict(b9.BEST)
    T.flight.wind = np.zeros(3)
    T.wait = 1
    rot = np.array([-h, -h, 1.0])
    launch(m, rot * np.asarray(p0, float), rot * np.asarray(v0, float), -h)
    for _ in range(b9.STEPS):
        events = m.step()
        touch = next((e for e in events if e["kind"] == "touch"), None)
        land = next((e for e in events if e["kind"] == "land"), None)
        if touch is not None:
            if touch["robot"] not in T.robots:
                return False, f"first touch: robot {touch['robot']}"
            for _ in range(5):
                m.step()
            return b9.judge(T.flight, m.W.ball.p, m.W.ball.v, h)
        if land is not None:
            return False, f"not reached (landed at {land['point'][0]:.2f}, {land['point'][1]:.2f})"
        if m.waiting:
            return False, "the rally ended: " + (m.points[-1]["why"] if m.points else "?")
    return False, "timeout"


def launch(m, p, v, from_side: int) -> None:
    """The feasibility check's launch (the ball towards the scripted pair, from side A's half): plugin.Volley.launch
    (the drill's and the practice world's launcher, always towards side A) mirrored: the world's ball let go at p with
    velocity v, the rally as after an attack hit of the side on half from_side (one hit, its attack made; the
    receiving side's first touch is a new possession), so the match's referee judges the rest."""
    W, r = m.W, m.rally
    W.ball.held, W.ball.p, W.ball.v = None, np.array(p, float), np.array(v, float)
    W.ball.top = W.ball.top_before = float(W.ball.p[2])
    t = float(W.data.time)
    r.tossed, r.served, r.received = True, True, True
    r.owner, r.hits, r.last_side, r.attack_done, r.blocked = from_side, 1, from_side, True, False
    r.last = {"kind": "launch", "robot": None, "t": t, "side": from_side}


_SPORT = None                                                     # (build: the plugin, inherited by its workers)


def _feasible(job):
    return feasible(_SPORT, *job)


def build(path=FEEDS_FILE, seed=BUILD_SEED, check=True, jobs=1) -> list:
    """Draw the ball set (deterministic in seed, whatever jobs): per kind 40 x n draws from its ranges in order, each
    ball's launch velocity solved for the landing and apex (tactics.Flight.launch, no wind); of those whose flight
    passes check_flight, the first n that (check) the upper-bound receivers receive (feasible, `jobs` processes, the
    candidates checked in order)."""
    global _SPORT
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    from core.episode import load_plugin
    from tactics import Flight
    fl = Flight(_spec())
    _SPORT = load_plugin(str(HERE / "plugin.py")) if check else None
    ex = ProcessPoolExecutor(jobs, mp_context=get_context("fork")) if check and jobs > 1 else None
    rng = np.random.default_rng(seed)
    feeds, rejected = [], {"flight": 0, "receive": 0}
    kind_no = 0
    for tier, kinds in TIERS.items():
        for c in kinds:
            cands = []                                            # (draw, p0, v0, target, facts): flight-valid
            for draw in range(40 * c["n"]):
                p0 = np.array([rng.uniform(*c["x0"]), rng.uniform(*c["y0"]), rng.uniform(*c["z0"])])
                ty = rng.uniform(*c["y"]) * rng.choice([-1.0, 1.0])
                target = np.array([-rng.uniform(*c["depth"]), ty, fl.r])
                apex = rng.uniform(*c["apex"])
                v0 = fl.launch(p0, target, apex)
                facts = None if v0 is None else check_flight(fl, p0, v0)
                if facts is not None:
                    cands.append((draw, p0, v0, target, facts))
            n_ok, i, last = 0, 0, -1
            while n_ok < c["n"]:
                if i >= len(cands):
                    raise SystemExit(f"tier {tier} / {c['kind']}: could not draw {c['n']} valid balls")
                batch = cands[i:i + max(jobs, 1)]
                jobs_ = [(p0, v0, 1000 + 1000 * kind_no + i + k) for k, (_, p0, v0, _, _) in enumerate(batch)]
                verdicts = ([(True, "")] * len(batch) if not check else
                            list(ex.map(_feasible, jobs_)) if ex else [_feasible(j) for j in jobs_])
                for (draw, p0, v0, target, facts), (good, why) in zip(batch, verdicts):
                    if n_ok == c["n"]:
                        break
                    last = draw
                    if not good:
                        rejected["receive"] += 1
                        print(f"  {tier}/{c['kind']}: rejected ({why})", file=sys.stderr, flush=True)
                        continue
                    feeds.append({"tier": tier, "kind": c["kind"], "p0": [round(float(x), 4) for x in p0],
                                  "v0": [round(float(x), 5) for x in v0], "speed": round(float(np.linalg.norm(v0)), 3),
                                  "target": [round(float(x), 3) for x in target[:2]], **facts,
                                  "depth": round(float(-facts["land"][0]), 3)})
                    n_ok += 1
                    print(f"  {tier}/{c['kind']}: ball {n_ok} ok", file=sys.stderr, flush=True)
                i += len(batch)
            rejected["flight"] += last + 1 - sum(1 for cd in cands if cd[0] <= last)   # draws up to the last used
            kind_no += 1
    if ex:
        ex.shutdown()
    by = {t: [f for f in feeds if f["tier"] == t] for t in TIERS}
    order = [f for trio in zip(*by.values()) for f in trio]       # easy, medium, hard, easy, ...: a run cut short
    for i, f in enumerate(order):                                 # still covers every tier
        f["ball"] = i
    out = {"drill": "receive", "seed": seed, "n": len(order), "tiers": TIERS, "rejected": rejected,
           "checked": "b9 upper-bound receivers (BEST, truth, no wind) at WAIT" if check else "flight only",
           "note": "built by `python3 drill.py build` (sports/beachvolleyball; the repository on the path); for the "
                   "receiving side on the half x < 0, mirrored (x, y -> -x, -y) for the other half",
           "balls": order}
    Path(path).write_text(json.dumps(out, indent=1) + "\n")
    return order


def load(path=FEEDS_FILE) -> list:
    return json.loads(Path(path).read_text())["balls"]


# ---------------------------------------------------------------------------------------------- the drill match
def make(name: str, cfg, base):
    """The drill `name` as a match of the plugin's class `base` (plugin.Volley)."""
    import mujoco

    import referee as R
    from core.rng import stream

    if name not in DRILLS:
        raise ValueError(f"RCB_DRILL={name!r}: the beach volleyball drills are {DRILLS}")
    if len(cfg.side_list()) != 1:
        raise ValueError(f"RCB_DRILL={name}: the drills are for the match format (one seat, both robots of side A)")
    P = SimpleNamespace(**base.setup.__globals__)                 # the plugin's constants (its module's globals)
    units = load() if name == "receive" else [{"ball": i, "tier": "serve"} for i in range(SERVES)]
    n = int(os.environ.get("RCB_DRILL_N") or len(units))
    units = units[:n]

    class Drill(base):
        drill_name = name

        def __init__(self, c):
            self.units, self.rows, self.cur = units, [], None
            self.scatter = stream(c, f"drill/{name}/scatter")
            super().__init__(c)
            self.scripted = None                                  # nobody plays the opponents' side (nor a
            self.seat_mode, self.feed = False, None               # platform seat: platform_seats() is empty)
            self.W.wind = np.zeros(3)                             # a calm hall: the windsocks hang

        # ------------------------------------------------------------------ units
        def me(self):
            return self.order[0]

        def mine(self):
            return [i for i in range(4) if self.team[i] == self.me()]

        def setup(self):
            me, W = self.me(), self.W
            h = self.half[me]
            mine, others = self.mine(), [i for i in range(4) if self.team[i] != me]
            u = len(self.rows)
            for k, i in enumerate(others):                        # parked beside the opponents' court
                W.place(i, -h * (P.HALF_L + PARK[0]), (PARK[1], -PARK[1])[k], math.pi if h < 0 else 0.0,
                        P.SERVER_ARMS if k == 0 and name == "receive" else None)
            yaw = 0.0 if h < 0 else math.pi
            if name == "serve":                                   # robot 1, robot 2, robot 1 ...
                server = mine[u % 2]
                mate = mine[1 - u % 2]
                W.place(server, h * (P.HALF_L + 0.6), 0.0, yaw, P.SERVER_ARMS)
                W.place(mate, h * P.MATE[0], P.MATE[1], yaw)
                self.serving, self.server = me, server
                side = h
            else:                                                 # where the match's receivers stand
                for k, i in enumerate(mine):
                    W.place(i, h * P.RECEIVERS_X, (-WAIT[1], WAIT[1])[k], yaw)
                self.serving, self.server = self.order[1], others[0]
                side = -h
            self.fall.reset()
            mujoco.mj_forward(W.model, W.data)
            W.hold(self.server)
            W.ball.v = np.zeros(3)
            W.ball_step()
            self.rally = R.Rally(self.server, side, float(W.data.time))
            f = self.units[u] if u < len(self.units) else self.units[-1]
            self.cur = {"unit": u, "feed": f, "launch_k": self.k + int(round(LAUNCH_S / P.DT)) if name == "receive"
                        else None, "launched_k": None, "first_cmd_k": None, "n_cmds": 0, "touches": [],
                        "over_net": False, "land": None, "falls": 0, "down": set(), "result": None,
                        "served": False, "whistle_k": self.k, "z_first": None, "z_max": None, "rise_open": False}

        def step(self):
            if self.over or self.waiting:
                return []
            c = self.cur
            if name == "receive" and c["launched_k"] is None and self.k >= c["launch_k"]:
                self.fire(c)
            events = super().step()
            self.watch(events or [])
            if c["result"] is not None and not c.get("closed"):
                self.close(c)
            return events

        def fire(self, c):
            """The machine's ball of this unit, mirrored to your half and scattered by the seed."""
            h = self.half[self.me()]
            f = c["feed"]
            rot = np.array([-h, -h, 1.0])                         # the set is for the receiver on x < 0 (h = -1)
            p0, v0 = rot * np.asarray(f["p0"], float), rot * np.asarray(f["v0"], float)
            a = float(self.scatter.normal(0.0, SCATTER[1]))
            s = 1.0 + float(self.scatter.normal(0.0, SCATTER[0]))
            ca, sa = math.cos(a), math.sin(a)
            v0 = s * np.array([ca * v0[0] - sa * v0[1], sa * v0[0] + ca * v0[1], v0[2]])
            self.launch(p0, v0)                                   # the world's launcher (plugin.Volley.launch)
            c["launched_k"] = self.k
            c["launch"] = {"p0": [round(float(x), 4) for x in p0], "v0": [round(float(x), 4) for x in v0]}

        def watch(self, events):
            c, mine, z = self.cur, set(self.mine()), float(self.W.ball.p[2])
            if c["rise_open"]:                                    # how high the first touch sent the ball
                c["z_max"] = max(c["z_max"], z)
            for ev in events:
                if ev["kind"] == "touch" and ev["robot"] in mine:
                    first = not c["touches"]
                    last = c["touches"][-1] if c["touches"] else None
                    c["touches"].append({"robot": ev["robot"], "part": ev["part"], "t": ev["t"]})
                    if name == "serve" and ev["robot"] == self.server and self.rally.served:
                        c["served"] = True
                    if first:
                        c["z_first"] = c["z_max"] = z
                        c["rise_open"] = True
                    elif ev["robot"] != last["robot"] or ev["t"] - last["t"] >= R.ONE_ACTION_S:
                        c["rise_open"] = False                    # the next hit
                elif ev["kind"] == "cross" and ev.get("inside") and c["touches"]:
                    c["over_net"] = True
                elif ev["kind"] == "land" and c["land"] is None:
                    c["land"] = [round(float(x), 3) for x in ev["point"]]
                    c["rise_open"] = False
            for i in mine:                                        # falls of your robots this unit
                down = self.W.fallen(i)
                if down and i not in c["down"]:
                    c["falls"] += 1
                c["down"] = (c["down"] | {i}) if down else (c["down"] - {i})

        def apply(self, seat, cmd):
            c = self.cur
            if c is not None and cmd.get("type") != "noop" and not self.waiting and (
                    name == "serve" or c["launched_k"] is not None):
                c["n_cmds"] += 1
                if c["first_cmd_k"] is None:
                    c["first_cmd_k"] = int(self.k)
            return super().apply(seat, cmd)

        def end_rally(self, winner_half, rule, why):
            """The unit is over: no side switch, no set; the drill ends after its last unit."""
            me = self.me()
            winner = me if winner_half == self.half[me] else self.order[1]
            self.score[winner] += 1
            self.points.append({"winner": winner, "rule": rule, "why": why, "server": self.server,
                                "service_fault": False, "score": dict(self.score),
                                "t": round(float(self.W.data.time), 3), "drill_unit": len(self.rows)})
            self.cur["result"] = {"winner": "you" if winner == me else "machine", "rule": rule, "why": why}
            self.scored = True
            if len(self.points) >= len(self.units):
                self.over = True
            else:
                self.waiting = True

        def resume(self):
            if self.waiting and not self.over:
                self.waiting = False
                self.setup()

        def close(self, c):
            c["closed"] = True
            res, f = c["result"], c["feed"]
            hits, last = 0, None                                  # touches of one robot within 0.08 s: one hit
            for x in c["touches"]:
                if last is None or x["robot"] != last["robot"] or x["t"] - last["t"] >= R.ONE_ACTION_S:
                    hits += 1
                last = x
            dt = P.DT
            start = c["launched_k"] if name == "receive" else c["whistle_k"]
            row = {"unit": c["unit"], "tier": f.get("tier"), "rule": res["rule"], "why": res["why"],
                   "winner": res["winner"], "land": c["land"], "falls": c["falls"], "n_cmds": c["n_cmds"],
                   "first_cmd_s": None if c["first_cmd_k"] is None or start is None
                   else round((c["first_cmd_k"] - start) * dt, 3)}
            if name == "receive":
                row.update(ball=f["ball"], kind=f["kind"], speed=f["speed"], apex=f["apex"], target_land=f["land"],
                           launched=c["launched_k"] is not None, launch=c.get("launch"),
                           touched=bool(c["touches"]), palm_first=bool(c["touches"]) and c["touches"][0]["part"] == "palm",
                           rise=None if c["z_first"] is None else round(c["z_max"] - c["z_first"], 3),
                           received=c["z_first"] is not None and c["z_max"] - c["z_first"] >= RISE,
                           over_net=c["over_net"], hits=hits if c["over_net"] else None, touches=hits,
                           landed_in=res["winner"] == "you" and res["rule"] == "8.3")
            else:
                row.update(server=self.mine().index(self.server) + 1 if self.server in self.mine() else None,
                           served=c["served"], over_net=c["over_net"],
                           legal=res["winner"] == "you" and res["rule"] == "8.3")
            self.rows.append(row)

        def final_fields(self):
            return {**super().final_fields(), "drill": self.drill_summary()}

        def drill_summary(self) -> dict:
            return {"drill": name, "units": len(self.units), "played": len(self.rows), "seed": int(self.cfg.seed),
                    "rows": self.rows, "summary": summarize(name, self.rows)}

    return Drill(cfg)


def summarize(name: str, rows: list) -> dict:
    """Pooled rates per tier and overall (receive: the ladder received / over_net / landed_in, touched, the hits
    of the balls that went over, the first command; serve: served / over_net / legal and the faults' rules)."""
    def rate(rs, k):
        return round(sum(bool(r.get(k)) for r in rs) / len(rs), 3) if rs else None

    def pool(rs):
        out = {"n": len(rs)}
        if name == "receive":
            out.update({f"{k}_rate": rate(rs, k) for k in ("received", "over_net", "landed_in", "touched", "palm_first")})
            hs = [r["hits"] for r in rs if r.get("hits")]
            out["hits_over_mean"] = round(float(np.mean(hs)), 2) if hs else None
        else:
            out.update({f"{k}_rate": rate(rs, k) for k in ("served", "over_net", "legal")})
            faults: dict = {}
            for r in rs:
                if not r.get("legal"):
                    faults[r["rule"]] = faults.get(r["rule"], 0) + 1
            out["faults"] = faults
        fc = [r["first_cmd_s"] for r in rs if r.get("first_cmd_s") is not None]
        out["first_cmd_s_median"] = round(float(np.median(fc)), 3) if fc else None
        out["no_command"] = sum(1 for r in rs if r.get("first_cmd_s") is None)
        out["falls"] = sum(r.get("falls", 0) for r in rs)
        return out
    tiers = list(TIERS) if name == "receive" else []
    return {"all": pool(rows), **{t: pool([r for r in rows if r.get("tier") == t]) for t in tiers}}


if __name__ == "__main__":
    sys.path[:0] = [str(HERE), str(HERE.parents[1])]
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        b = build(check="--no-check" not in sys.argv,
                  jobs=int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--jobs=")), "1")))
        print(json.dumps({"n": len(b), "by_tier": {t: sum(1 for f in b if f["tier"] == t) for t in TIERS}}))
    else:
        print(__doc__)
