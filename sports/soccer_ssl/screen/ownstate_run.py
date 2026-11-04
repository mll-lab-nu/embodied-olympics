"""SSLS14 (Chi 11-04): one match through the plugin (SSLMatch, the match format, SSL-Vision perception) with the own
robots' state "exact" (S14, the release) or "vision" (the option: no own pose or velocity, the teams track their robots
from SSL-Vision's detections, builtin_players.OwnTracker). In-process, as fast as the CPU goes (no real-time service).

    seat A (blue)   a scripted level "L1".."L3" (opponents.ScriptedTeam on the seat's observation, the skill level), or
                    "ref_low" (the Engineer reference: builtin_players.TeamPlayer on the low level, RobotControl) or
                    "ref" (the Athlete reference: TeamPlayer on the skill level)
    yellow          the match's scripted level (--level; in-world, plugin.SSLMatch.opponent_view: the real path)

Seat A's timing mirrors screen/worldrun.py's service model: an act decided on the observation of step k takes effect at
k + L (the task's command delay, parity.seat_timing), and the team observes again `wait` steps later (the Engineer
reference 2, a skill team 1: the scripted levels decide every second step as in the world). With --own-state vision
every team of the match is under the option (the plugin's).

Tracker accuracy (--own-state vision): every 5 control steps of play, each on-field robot of both teams whose team
has an estimate: position / heading / velocity error of the team's estimate against the truth, binned by the robot's
true speed; and the newest raw detection's error against the truth now (no filter, no latency compensation).

    python3 sports/soccer_ssl/screen/ownstate_run.py --A ref_low --level 3 --seed 1 --own-state vision --out R.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SPORT))
for p in (os.path.join(ROOT, "framework"), SPORT, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

SPEED_BINS = ((0.0, 0.5), (0.5, 1.5), (1.5, 2.5), (2.5, 9.0))


class Acc:
    """tracker error accumulators per speed bin."""

    def __init__(self):
        self.b = {f"{a}-{b}": dict(n=0, pos=[], vel=[], yaw=[], raw=[]) for a, b in SPEED_BINS}

    def add(self, speed, ep, ev, ey, er):
        for a, b in SPEED_BINS:
            if a <= speed < b:
                d = self.b[f"{a}-{b}"]
                d["n"] += 1
                d["pos"].append(ep)
                d["vel"].append(ev)
                d["yaw"].append(ey)
                if er is not None:
                    d["raw"].append(er)
                return

    def summary(self):
        import numpy as np  # noqa: PLC0415

        out = {}
        for k, d in self.b.items():
            if not d["n"]:
                continue
            q = lambda v: None if not v else dict(mean=round(float(np.mean(v)), 5), p50=round(float(np.median(v)), 5),  # noqa: E731
                                                   p95=round(float(np.percentile(v, 95)), 5),
                                                   max=round(float(np.max(v)), 4))
            out[k] = dict(n=d["n"], pos_m=q(d["pos"]), vel_m_s=q(d["vel"]), yaw_rad=q(d["yaw"]), raw_pos_m=q(d["raw"]))
        return out


def scripted_view(obs):
    """the seat's observation (plugin observe_vision) in the shape of plugin.SSLMatch.opponent_view (what
    opponents.ScriptedTeam reads)."""
    us = {}
    for k, r in obs["robots"].items():
        us[int(k)] = r
    out = {"t": obs["_t"], "step": obs["_k"], "team": obs["team"]["colour"], "sign": obs["frame"]["attack_sign"],
           "us": us, "referee": obs["referee"], "vision": obs["vision"]["packets"]}
    if any(r.get("on_field") and "pose" not in r for r in us.values()):
        out["own_state"] = "vision"
    return out


def run(a):
    import numpy as np  # noqa: PLC0415

    import plugin as P  # noqa: PLC0415
    from core import parity  # noqa: PLC0415
    from core.sport import FINISHED, UNIT_OVER, MatchConfig  # noqa: PLC0415
    from sim.frames import to_team, vec_to_team  # noqa: PLC0415

    low = a.A == "ref_low"
    cfg = MatchConfig(sport="soccer_ssl", format="match", seats=("A",), seed=int(a.seed), first=a.first, level=a.level,
                      action_level="low" if low else "high", params={"own_state": a.own_state})
    m = P.SPORT.build(cfg)
    opp_mode = a.opp_own_state or a.own_state
    if opp_mode != a.own_state:
        # a mixed match (an experiment only; the option is the whole match's): the in-world level under its own mode
        inner = m.opponent_view

        def opponent_view():
            saved, m.own_state = m.own_state, opp_mode
            try:
                return inner()
            finally:
                m.own_state = saved

        m.opponent_view = opponent_view
    L = max(1, parity.seat_timing(cfg, P.DECL).lead())
    team = m.team_of_seat("A")
    import builtin_players as BP  # noqa: PLC0415

    if a.A.startswith("L"):
        from opponents import ScriptedTeam  # noqa: PLC0415
        from sim import field as F  # noqa: PLC0415

        from core.rng import stream  # noqa: PLC0415

        seat_team = ScriptedTeam(int(a.A[1:]), team=team, rng=stream(cfg, "seatA:scripted"), field=F.geometry())
        seat_team.every = 1          # it decides at every observation, one every 2 control steps (as in the world)
        player, wait = None, 1
    else:
        spec = P.SPORT.spec(cfg, "A", m)
        player = BP.TeamPlayer("reference", spec=spec, seat="A", seed=int(a.seed))
        seat_team, wait = None, (2 if low else 6)
    layer_schema = P.LOW_SCHEMA if low else P.SCHEMA
    acc = {"A": Acc(), "opp": Acc()}
    t0 = time.time()
    inflight = None          # (k_effect, [bodies]): the scripted team's commands one by one, as the world takes its own
    next_obs = 0
    acts = refused = 0
    max_k = int(a.max_world / m.dt)
    while m.phase().state != FINISHED and m.k < max_k:
        R = m.w.referee
        if R.stage == "SHOOTOUT" and not a.shootout:
            break
        if m.phase().state == UNIT_OVER:
            m.resume()
        if inflight is not None and inflight[0] <= m.k:
            for body in inflight[1]:
                try:
                    cmd = P.check_act(layer_schema, body, P.robots_of("A"), m.on_field_fn(team))
                    r = m.apply("A", cmd)
                    if isinstance(r, dict) and "rejected" in r:
                        refused += 1
                except P.Refused:
                    refused += 1
            inflight = None
            next_obs = m.k + wait
        if inflight is None and m.k >= next_obs:
            obs = m.observe("A")
            if seat_team is not None:
                obs = dict(obs, _t=float(m.w.data.time), _k=m.k)
                body = list(seat_team.act(scripted_view(obs)) or []) or None
            else:
                body = player.act({"state": {"seat": "A", "t_sim": float(m.w.data.time), "step": m.k, **obs},
                                   "observation": {}})
            if body is not None:
                acts += 1
                inflight = (m.k + L, body if isinstance(body, list) else [body])
            else:
                next_obs = m.k + wait
        # tracker accuracy: both teams' estimates against the truth (vision mode)
        if "vision" in (a.own_state, opp_mode) and m.k % 5 == 0 and R.state == "RUNNING":
            ests = []
            if seat_team is not None and getattr(seat_team, "own_trk", None) is not None:
                ests.append(("A", team, seat_team.own_trk))
            if player is not None and getattr(player, "own_trk", None) is not None:
                ests.append(("A", team, player.own_trk))
            ot = getattr(m.opp, "own_trk", None) if m.opp is not None and not isinstance(m.opp, int) else None
            if ot is not None:
                ests.append(("opp", "yellow", ot))
            t_now = float(m.w.data.time)
            for who, tm, trk in ests:
                s = m.w.sign(tm)
                for n in range(P.N):
                    rid = (tm, n)
                    if not m.w.on_field.get(rid):
                        continue
                    e = trk.estimate(n, t_now)
                    if e is None:
                        continue
                    p, v = m.w.robot_pose(rid)
                    x, y, yaw = to_team(s, p[0], p[1], p[2])
                    vx, vy = vec_to_team(s, v[0], v[1])
                    raw = trk.raw.get(n)
                    er = None if raw is None else math.hypot(raw[1] - x, raw[2] - y)
                    acc[who].add(math.hypot(vx, vy), math.hypot(e[0] - x, e[1] - y), math.hypot(e[3] - vx, e[4] - vy),
                            abs(BP.wrap(e[2] - yaw)), er)
        m.step()
    R = m.w.referee
    ev = R.events
    score = dict(R.score)
    us, them = score[team], score["yellow"]
    res = dict(A=a.A, level=a.level, seed=a.seed, own_state=a.own_state, opp_own_state=opp_mode, first=a.first, score=score, us=us, them=them,
               net=us - them, stage=R.stage, world_s=round(float(m.w.data.time), 1), play_time=round(R.play_time, 1),
               wall_s=round(time.time() - t0, 1), acts=acts, refused=refused, opp_refused=m.opp_refused,
               fouls=dict(R.fouls), cards={t: dict(R.cards_given[t]) for t in R.cards_given},
               event_types=dict(Counter(e.get("type") for e in ev)), tracker={k: v.summary() for k, v in acc.items()})
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--A", required=True, help="L1 | L2 | L3 | ref_low | ref")
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--first", default=None, help="A | B (default: A on odd seeds)")
    ap.add_argument("--own-state", default="exact", choices=("exact", "vision"))
    ap.add_argument("--opp-own-state", default=None, choices=("exact", "vision"),
                    help="the in-world level's own mode (default: --own-state; a mixed match is an experiment only)")
    ap.add_argument("--shootout", action="store_true")
    ap.add_argument("--max-world", type=float, default=3600.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    a.first = a.first or ("A" if a.seed % 2 else "B")
    res = run(a)
    txt = json.dumps(res, indent=1)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out + ".part", "w") as f:
            f.write(txt)
        os.replace(a.out + ".part", a.out)
    else:
        print(txt)


if __name__ == "__main__":
    main()
