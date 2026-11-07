"""The receiver policy on task 41's seat bench (bv_rx_seat.py): the same services (b9.services, seed SEED), the same
match (the level's pair placed where the level waits, the serving pair out of the way, the ball put in flight as a
service just hit), the same judging (b9.judge 5 control steps after the first touch, a receiver's fall within
b9.AFTER spoils it); the receiving pair played by the policy (receiver.py) instead of the level's planner: its legs on
the runner (World.give), what it reads L control steps old (the seat's camera latency), its commands in force `lead`
steps after (the seat's act path, as core/local.py runs a platform seat). Both receivers run the policy from PRE s
before the service (as in training: the policy holds its ready stance while no ball is seen); once the ball is seen
the receiver nearer its predicted landing gets it, the other goes on seeing none.

    python receiver/bench.py WHO SIGHT N SEED LO HI OUT.jsonl     (in sports/beachvolleyball, the repository on the path)
WHO: L1 | L2 | L3 (the level's match and waiting spots; L3 the privileged level, level 4 before revision 35). SIGHT:
truth (the ball's true state, L steps old: L3's) | eyes:S (peer.Eyes at scale S: the levels' fitted flights; the
windsocks read by it) | level (the level's own: eyes at scripted.LEVELS' scale, the truth for L3) | rule1102 (the
user's rule of 11-02, task 41's branch 046fdd6de: every level waits staggered (READY_STAGGER), the peer levels see
alike (eyes 0.25), L3 the truth; they differ in reaction: the policy sees the ball REACT control steps after the
service, L1 25, L2 15 (level 3 up to revision 34), L3 5; the peer level 2 of then, dropped in 35, 20).
BV_X1=F: a virtual clock at x1: each decision takes effect ceil(F x its compute seconds x 100) steps later on top of the
lead (0 or unset: on time). RX_WEIGHTS: the policy's npz (default receiver/receiver_g1.npz).
One JSON line per service (bv_rx_seat's fields: good, why, part, toucher, ...; plus compute_ms, refused, who).
"""
import json
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
sys.path[:0] = [str(SPORT), str(HERE)]
import b9  # noqa: E402
import court  # noqa: E402
import peer  # noqa: E402
import plugin  # noqa: E402
import referee as R  # noqa: E402
import scripted  # noqa: E402
from core import parity  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402
from receiver import Receiver  # noqa: E402
from tactics import Flight  # noqa: E402

X1 = float(os.environ.get("BV_X1") or 0)
PRE = 0.4                                                       # s: the policy runs this long before the service
REACT = {1: 25, 2: 15, scripted.TOP: 5}                 # rule1102: control steps
JOINTS = [f"{s}_{j}_joint" for s in ("left", "right") for j in
          ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")] + \
         ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"] + \
         [f"{s}_{j}_joint" for s in ("left", "right") for j in
          ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]


class Body:
    """A robot's indices in the match's model (for Receiver.robot_state)."""

    def __init__(self, W, i):
        import robot as RB
        m = W.model
        self.pelvis = W.pelvis[i]
        jnt = m.body_jntadr[self.pelvis]
        self.qfree, self.dfree = int(m.jnt_qposadr[jnt]), int(m.jnt_dofadr[jnt])
        ids = [m.joint(RB.prefix(i) + j).id for j in JOINTS]
        self.qj = np.array([m.jnt_qposadr[j] for j in ids])
        self.dj = np.array([m.jnt_dofadr[j] for j in ids])

    def state(self, W):
        return Receiver.robot_state(W.data, self.pelvis, self.qfree, self.dfree, self.qj, self.dj)


def receive(sport, cfg, service, level, sight, L, lead, rxs, ball_spec, react=0, ready=None):
    p0, v0, wind, depth, apex = service
    m = sport.build(cfg)
    m.W.wind = wind.copy()
    them = [i for i in range(4) if m.team[i] == "scripted"]
    m.scripted.act = lambda *a, **k: None                       # (the level's planner does not play: the policy does)
    for i in them:
        m.W.give(i, "runner")
    for i, y in zip((0, 1), (4.5, -4.5)):                       # the serving pair out of the ball's way
        m.W.place(i, -court.HALF_L - 2.0, y, 0.0, plugin.SERVER_ARMS if i == m.server else None)
    h = m.side_of_robot(them[0])
    ready = ready or scripted.tech_of(level).get("ready", scripted.READY)
    for i, y in zip(them, (-1.0, 1.0)):                          # where the level waits (y < 0: the first of two)
        x, yy = ready[y > 0] if isinstance(ready[0], tuple) else ready
        m.W.place(i, h * x, math.copysign(yy, y), 0.0 if h < 0 else math.pi)
    for _ in range(10):
        m.step()
    bodies = {i: Body(m.W, i) for i in them}
    rxs = dict(zip(them, rxs))
    for i in them:
        rxs[i].reset(m.W.arbs[i].q_b[12:29])
    eyes = None
    if sight.startswith("eyes"):
        eyes = peer.Eyes(float(sight.split(":")[1]), np.random.default_rng(cfg.seed), latency=L)
        flight = Flight(ball_spec, eyes.socks(wind))
    else:
        flight = Flight(ball_spec, wind[:2])
    judge_flight = Flight(ball_spec, wind[:2])
    out = {"depth": round(float(depth), 2), "apex": round(float(apex), 2),
           "wind": round(float(np.linalg.norm(wind)), 2), "good": False, "lag": L, "lead": lead}
    hist, pending, who, compute, refused = [], {}, None, [], []
    served, k_serve = False, 0

    def sense():
        hist.append((m.k, float(m.W.data.time), {i: b.state(m.W) for i, b in bodies.items()},
                     m.W.ball.p.copy(), m.W.ball.v.copy(), served and m.k >= k_serve + react))
        del hist[:-(L + 2)]

    def ball_seen(t_obs, bp, bv, live):
        if not live:
            return None
        if eyes is None:
            return bp, bv
        return eyes.state(flight, t_obs, steady=scripted.STEADY)

    def decide(live=True):
        """A policy tick on the state L steps old: both receivers' commands, in force at k + lead (+ the x1 clock);
        the ball only for the receiver it is given to."""
        nonlocal who
        k_obs, t_obs, states, bp, bv, was_served = hist[max(0, len(hist) - 1 - L)]
        ball = ball_seen(t_obs, bp, bv, live and was_served)
        if ball is not None and "seen" not in out:
            out["seen"] = m.k - k_serve                         # control steps from the service to the first sight
        if who is None and ball is not None:
            land, _, _ = flight.fly(ball[0], [ball[1]], t_max=6.0)
            target = land[0, :2] if np.all(np.isfinite(land[0, :2])) else ball[0][:2]
            who = min(them, key=lambda i: np.hypot(*(states[i]["pos"][:2] - target)))
            out["who"] = who
        c0 = time.perf_counter()
        cmds = []
        for i in them:
            walk, rows = rxs[i].act(rxs[i].observe(states[i], ball if i == who else None, h))
            cmds += [(i, c) for c in rxs[i].commands(walk, rows)]
        dt = time.perf_counter() - c0
        compute.append(dt * 1000)
        at = m.k + lead + (math.ceil(X1 * dt * 100) if X1 else 0)
        pending.setdefault(at, []).extend(cmds)

    def tick(live=True):
        for i, cmd in pending.pop(m.k, []):
            why = m.W.command(i, cmd)
            if why:
                refused.append(why[:80])
        events = m.step()
        sense()
        if m.k % 2 == 0:
            decide(live)
        return events

    sense()
    for _ in range(int(round(PRE / 0.01))):                     # the policy's ready stance before the service
        tick()
    m.W.ball.held, m.W.ball.p, m.W.ball.v = None, np.array(p0, float), np.array(v0, float)
    r = m.rally
    r.tossed = True
    t_serve = float(m.W.data.time)
    R.start_play(r, {"robot": r.server, "t": t_serve, "part": "palm", "side": r.serving_side})
    seen_c = b9.contacts(m.W)
    served, k_serve = True, m.k
    for _ in range(b9.STEPS):
        events = tick()
        if eyes is not None and m.k % peer.EVERY == 0:
            eyes.look(float(m.W.data.time), m.W.ball.p.copy(), h, float(m.W.data.time) - t_serve)
        touch = next((e for e in events if e["kind"] == "touch"), None)
        land = next((e for e in events if e["kind"] == "land"), None)
        if touch is not None:
            if touch["robot"] not in them:
                out["why"] = f"first touch: robot {touch['robot']}"
                break
            out["part"], out["toucher"] = touch["part"], touch["robot"]
            i, g, m_eff, local = seen_c[0]
            out.update(geom=m.W.model.geom(g).name[3:], m_eff=round(float(m_eff), 2))
            for _ in range(5):
                tick()
            good, why = b9.judge(judge_flight, m.W.ball.p, m.W.ball.v, h)
            out.update(good=good, why=why, t=round(float(m.W.data.time), 2))
            fell = []
            for _ in range(b9.AFTER):                           # the policy goes on (the ball no longer its)
                tick(live=False)
                fell += [j for j in them if j not in fell and m.W.fallen(j)]
            if fell:
                out.update(good=False, why=f"fell: robot {fell[0]} ({why})", fell=fell)
            break
        if land is not None:
            out["why"] = f"not reached (landed at {land['point'][0]:.2f}, {land['point'][1]:.2f})"
            break
    else:
        out["why"] = "timeout"
    if who is not None:
        st = bodies[who].state(m.W)
        out["end_xy"] = [round(float(x), 2) for x in st["pos"][:2]]
    out["compute_ms"] = round(float(np.median(compute)), 3) if compute else None
    out["compute_ms_max"] = round(float(np.max(compute)), 3) if compute else None
    out["refused"] = len(refused)
    if refused:
        out["refused_first"] = refused[0]
    return out


def setting(level, sight):
    """(sight, react, ready) for receive() from a SIGHT argument (see the module's doc)."""
    if sight == "level":
        e = scripted.tech_of(level).get("eyes")
        return (f"eyes:{e:g}" if e else "truth"), 0, None
    if sight == "rule1102":
        return ("truth" if level == scripted.TOP else "eyes:0.25"), REACT[level], scripted.READY_STAGGER
    return sight, 0, None


def main():
    who, sight = sys.argv[1], sys.argv[2]
    n, seed, lo, hi, path = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
    level = {"L1": 1, "L2": 2, "L3": scripted.TOP}[who]
    sight, react, ready = setting(level, sight)
    sport = load_plugin(str(SPORT / "plugin.py"))
    base = MatchConfig(sport="beachvolleyball", format="match", seats=("A",), seed=1, first="A", action_level="low",
                       level=level, params=plugin.PIN)
    tm = parity.seat_timing(base, plugin.DECL)
    L, lead = max(1, tm.latency("camera") or 0), tm.lead()
    S = sport.build(base).W.spec
    ball = S["ball"] | {"air_density_kg_m3": S["air_density_kg_m3"]}
    svs = b9.services(n, seed, ball, S["wind_max_m_s"], b9.DEPTH, b9.APEX)
    w = os.environ.get("RX_WEIGHTS") or HERE / "receiver_g1.npz"
    rxs = [Receiver(w), Receiver(w)]
    with open(path, "a") as f:
        for j in range(lo, min(hi, n)):
            p0, v0, wind, d, a = svs[j]
            t_land, land, _ = b9.Flight(ball, wind[:2]).path(p0, v0, t_max=6.0)[-1]
            cfg = replace(base, seed=1000 + j)
            r = receive(sport, cfg, svs[j], level, sight, L, lead, rxs, ball, react, ready)
            row = {**{k: v for k, v in r.items() if k not in ("depth", "apex")}, "rx": who, "sight": sight, "react": react,
                   "variant": "policy" + (f"-x1:{X1:g}" if X1 else ""), "j": j, "seed": seed,
                   "x": round(float(land[0]), 2), "y": round(float(land[1]), 2), "apex": round(float(a), 2),
                   "t_land": round(float(t_land), 2), "v0": round(float(np.linalg.norm(v0)), 1)}
            f.write(json.dumps(row, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
