"""LEVELS-A (11-06), platform diagnostics: in-process games between two of the platform's programs in the official
world (the match's simulator, referee and rules; plugin.BadmintonG1 with both robots built for their programs), each
at the Engineer task's timing and information as format match's opponent plays it:

    S1   opponent.Opponent("safe") (the reference G1, the official opponent until 11-06: the skill layer on FALCON, the
         camera model, its decisions at the skill layer's L = 11 steps after the state they answer)
    L1   opponent.PartnerOpponent(1) (the Engineer track's level 1: the joint layer, the camera model's fit; L = 0)
    L2   opponent.PartnerOpponent(2) (level 2: as L1, the Engineer reference with its receive library)
    L3   opponent.PartnerOpponent(3) (level 3: as L2, its own rally controller)
    pp   the practice player (sport.toml [devworld.practice_player] player: twinstroke, the shuttle's true state) as it
         plays in its practice world (also level 22's program)
    L21  the truth practice player (truthpartner, the shuttle's true state; level 21's program)
    L1W  retest-only level 11 (BADL1 11-15: level 1's program weakened, practice_player/weakpartner.py; the truth)
    Rt   the [reference] hook's truth variant: S1 reading the shuttle's true state (screen/reference.py)

The joint-layer players run in this process (as the synchronous worlds run them: no computing latency), every
`every` control steps; their acts take effect at the next step. Side A plays the lower half of the hall, side B the
other; FIRST is the side that serves first (no coin toss). One game to 11 by the match's rules.
LADDER_X1=1: in real time at x1 (level 1's plans against the wall clock, as in the Engineer task; give the process
3+ CPUs). Without it level 1 plans with no time limit (the world waits): far stronger than at x1. BMFIX 11-13: at x1
the joint-layer players (L1-L3, pp, L21) also run in a process of their own each, as the real-time world runs the
opponent (opponent.PartnerOpponent.warm_up; an official level's camera fit in that process): their computing time is
their latency, a decision taking effect at the first step after it is back (give each game 4+ CPUs).
LADDER_JOINT_L=11: the joint-layer players' commands held to their decision step + 11 (the Athlete task's L).

    python3 screen/ladder.py A B SEED FIRST OUT.json      (e.g. L1 L2 61101 0 out.json)
"""
from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
for p in (SPORT, ROOT, os.path.join(ROOT, "framework"), os.path.join(SPORT, "practice_player")):
    if p not in sys.path:
        sys.path.insert(0, p)
X1 = os.environ.get("LADDER_X1") == "1"   # real time at x1 (the Engineer task): the world paced at 10 ms a step, level 1
#                                           planning in its two worker processes against its wall-clock budget (a plan
#                                           not back by its effect step is dropped, a serve put off: opponent.py),
#                                           as the official world runs it; else everything in place, the world waiting
if not X1:
    os.environ.setdefault("RO_INLINE_PLATFORM", "1")

from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = os.path.join(SPORT, "plugin.py")
SP = load_plugin(PLUGIN)

import match as M  # noqa: E402
import opponent as OPP  # noqa: E402
import plugin as P  # noqa: E402
import rally as RL  # noqa: E402
from core import parity  # noqa: E402

PP_REF = P.DECL["devworld"]["practice_player"]["player"]
JOINT_L = int(os.environ.get("LADDER_JOINT_L", "0"))   # the joint-layer players' L (the Athlete task: the skill
#                                                         layer's L, 11); default the Engineer task's 0
KINDS = {"L1W": "joint", "S1": "falcon", "L1": "joint", "L1b": "joint", "Rt": "falcon", "L2": "joint", "L3": "joint", "pp": "joint", "L21": "joint"}


class Shim:
    """What PartnerOpponent needs of the match for one seat: its view (with the true shuttle for a truth player), its
    /spec at the joint layer and the joint layer's parse."""

    def __init__(self, m, seat, truth):
        self.m, self.seat, self.truth = m, seat, truth

    @property
    def reviewed(self):
        return self.m.reviewed

    def partner_view(self):
        from core.observe import filter_fields
        m, s = self.m, self.m.side_of[self.seat]
        st, _ = filter_fields(m.observe(self.seat), P.spec_mod.whitelist(P.DECL))
        if self.truth:
            g = m.g
            st.setdefault("robot", {})["practice_truth"] = {
                "shuttle_pos": [round(float(x), 4) for x in RL.to_side(s, g.sh.p)],
                "shuttle_vel": [round(float(x), 4) for x in RL.to_side(s, g.sh.v)], "live": bool(g.sh.live),
                "step": int(g.k)}
        core = {"seat": self.seat, "phase": "running", "done": False, "world": "running", "step": int(m.g.k),
                "t_sim": m.g.k * P.DT}
        return json.loads(json.dumps({"state": {**core, **st}, "observation": {}}, default=float))

    def partner_spec(self):
        return json.loads(json.dumps({"seat": self.seat, "side": self.m.side_of[self.seat], "protocol": "realtime",
                                      "action_level": "low", "format": "duel",
                                      **SP.spec(self.m.cfg, self.seat, self.m), "action": {"layer_delay_steps": 0}},
                                     default=float))

    def partner_parse(self, body):
        return P.JointLayer().parse(self.seat, body, self.m, {})


def player(kind, m, seat, seed):
    s = m.side_of[seat]
    if kind in ("S1", "Rt"):
        tm = parity.SeatTiming(plan=0, camera=OPP.CAMERA_LAT, state=0)
        return OPP.Opponent("safe", seed + 7919 * s, side=s, court=m.court, timing=tm, lead=OPP.SKILL_L,
                            sense="truth" if kind == "Rt" else "camera")
    tm = parity.SeatTiming(plan=0, camera=OPP.CAMERA_LAT, state=0)
    if kind in ("L1", "L2", "L3", "L1b"):
        o = OPP.PartnerOpponent(int(kind[1]), seed + 7919 * s, Shim(m, seat, OPP.ENGINEER_LEVELS_READ == "truth"),
                                side=s, timing=tm)   # BMFIX: the truth under OP3
        if kind == "L1b":                           # a candidate: level 1 fitting from a later frame
            o.fit_frames = int(os.environ.get("LADDER_L1B_FRAMES", "9"))
        return o
    if kind == "L1W":                               # BADL1 11-15: the weaker first level (level 11, the truth)
        return OPP.PartnerOpponent(11, seed + 7919 * s, Shim(m, seat, True), side=s, timing=tm)
    lv = 22 if kind == "pp" else 21
    o = OPP.PartnerOpponent(lv, seed + 7919 * s, Shim(m, seat, True), side=s, timing=tm)
    if kind == "pp":
        o.ref = PP_REF
    return o


def play(ka, kb, seed, first, max_steps=400000):
    cfg = MatchConfig(sport="badminton_g1", format="duel", seats=("A", "B"), seed=seed, first="A",
                      action_level="low")
    m = SP.build(cfg)
    m.g = M.G1Match(first=int(first), court=m.court, modes=(KINDS[ka], KINDS[kb]), toss_winner=None)
    sides = [player(ka, m, "A", seed), player(kb, m, "B", seed)]
    if X1:
        for b in sides:
            if isinstance(b, OPP.Opponent):
                b.wall_step = P.DT
                b.warm_up()
            elif isinstance(b, OPP.PartnerOpponent):  # BMFIX 11-13: its own process, as in the real-time world
                b.warm_up()
    held = []                                       # L1: [effect_k, seq, side, cmd]
    seq = 0
    t0 = time.time()
    late = [0]
    g = m.g
    while not g.done and g.k < max_steps:
        for s, b in enumerate(sides):
            for c in b.due(g.k, not X1):
                if isinstance(b, OPP.Opponent):
                    seq += 1
                    held.append([int(c["decided_step"]) + b.timing.lead(), seq, s, c])   # = k_eff
                elif JOINT_L:                       # the Athlete task's timing: held to decided + L
                    seq += 1
                    held.append([int(c["decided_step"]) + JOINT_L, seq, s, c])
                else:
                    m.apply("AB"[s], {k: v for k, v in c.items() if k not in ("decided_step", "info_steps")})
        held.sort(key=lambda x: (x[0], x[1]))
        while held and held[0][0] <= g.k:
            _e, _q, s, c = held.pop(0)
            if isinstance(sides[s], OPP.Opponent):
                OPP.install(g, s, c)
            else:
                m.apply("AB"[s], {k: v for k, v in c.items() if k not in ("decided_step", "info_steps")})
        if X1:                                      # pace: step k no sooner than t0 + k x 10 ms
            lag = t0 + g.k * P.DT - time.time()
            if lag > 0:
                time.sleep(lag)
            else:
                late[0] += 1
        m.step()
        for b in sides:
            if not g.done:
                b.tick(g)
        if len(g.points) > m.reviewed and not g.done:
            held = []
            for b in sides:
                b.unit_over()
            m.resume()
    for b in sides:
        if hasattr(b, "close"):
            b.close()
    pts = g.points
    rally = {}
    for sh in g.shots:
        rally[sh["point"]] = rally.get(sh["point"], 0) + 1
    rep = []
    for b in sides:
        r = b.report()
        rep.append({k: r[k] for k in ("partner", "acts", "refused", "faults", "camera_fits", "act_ms", "fit_ms",
                                      "fit_in_player_process", "decisions", "effect_after_decision_steps") if k in r})
    return {"a": ka, "b": kb, "seed": seed, "first": int(first), "score": list(g.score), "winner": g.winner,
            "hits": int(g.hits), "steps": int(g.k), "falls": list(g.falls),
            "points": [{"winner": p["winner"], "how": p["how"], "server": p.get("server")} for p in pts],
            "hits_per_point": [rally.get(i, 0) for i in range(len(pts))], "players": rep,
            "x1": X1, "late_steps": late[0], "wall_s": round(time.time() - t0, 1)}


if __name__ == "__main__":
    a = sys.argv
    r = play(a[1], a[2], int(a[3]), int(a[4]))
    os.makedirs(os.path.dirname(os.path.abspath(a[5])), exist_ok=True)
    open(a[5], "w").write(json.dumps(r, default=float))
    print(r["a"], r["b"], r["seed"], r["first"], r["score"], "winner", r["winner"], "hits", r["hits"], "falls",
          r["falls"], "wall", r["wall_s"])
