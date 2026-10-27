"""The scripted opponents of format match: a peer, the same G1 with the same racket and the same skill layer as yours
(act / move / toss, lowered by act.py on a copy of its robot), deciding from the shuttle's true state plus noise.

Brain(level): what a side does, from its own world and the shuttle (both in its own frame):
  serve    at the serve's opening + SERVE_DELAY: a target in the receiver's diagonal service court (high and deep or
           short, by level), the toss and the stroke (strokes.serve_options), planned like an act
  return   (each candidate stroke rehearsed on a copy of its robot with the shuttle as it estimates it: the platform's
           privilege) REACTION s after the other side's hit (and a second look ADJUST_BEFORE + PLAN_BUDGET steps before the
           planned contact, with ADJUST_NOISE of the noise: the new stroke replaces the first): the shuttle's state
           (truth + the level's noise), the contacts on its
           flight the robot reaches in time (strokes.candidates: the walk predicted, the arm's reach with the stroke's
           face), the aim (by level: deep and central, or away from the other robot, short or deep), the first
           candidate whose act the platform can lower (act.lower), up to PLANS of them
  recover  RECOVER s after its own hit: walk back to WAIT (its frame)
Levels (LEVELS): reaction, noise, the aims, how many candidates it plans, where it waits. All three are beatable: the
noise and the reaction delay make it miss contacts, and L1 plays safe, central shots.

Opponent: the platform side of format match (core 0.4.1, Match.platform_commands): Brain's decisions are made at the
world step (from the match's state), planned off the world thread (a worker process in real time; in place when the
Host waits, so a match without a wall clock is a function of its inputs), and handed over at their effect step
(PLAN_BUDGET steps after the decision) as the side's low-level commands; the replay applies the recorded commands and
never plans.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

import act as ACT
import court as C
import plan as PL
import rally as RL
import strokes as SK
import world as W

SERVE_DELAY = 50                    # control steps after the serve opens
RECOVER = 35                        # control steps after its hit before it walks back
SCREEN = 30                         # candidates screened (strokes.screen) for the ones worth lowering
ADJUST_BEFORE = 50                  # control steps before the planned contact the second look's stroke takes effect
ADJUST_NOISE = 0.2                  # its noise, as a share of the first look's (the shuttle is closer)
ADJUST_SPAN = 15                    # control steps: the second look's contacts within this of the first plan's
PLAN_BUDGET = 50                    # control steps from a decision to its effect (the planning's budget: its stroke
                                    # search, ~1-2 s of CPU, and up to `plans` lowered and rehearsed strokes, ~1.6 s each;
                                    # x20: 10 s of wall time for at most ~8.5 s of planning at level 3)
LEVELS = {
    1: dict(reaction=0.15, noise=0.01, noise_v=0.10, aims=((0.0, 0.70), (-0.35, 0.75), (0.35, 0.75), (0.0, 0.5),
                                                         (-0.5, 0.6), (0.5, 0.6)), away=False,
            plans=3, wait=(0.0, -0.45), serve_high=0.8),
    2: dict(reaction=0.10, noise=0.006, noise_v=0.06, aims=((-0.8, 0.85), (0.8, 0.85), (0.0, 0.67), (-0.8, 0.40),
                                                         (0.8, 0.40), (0.0, 0.5)), away=True, plans=4, wait=(0.0, -0.45),
            serve_high=0.6),
    3: dict(reaction=0.05, noise=0.003, noise_v=0.03, aims=SK.AIMS, away=True, plans=4, wait=(0.0, -0.42),
            serve_high=0.5),
}


class Brain:
    def __init__(self, level: int, court: C.Court = C.COURT):
        self.level = int(level)
        self.lv = LEVELS[self.level]
        self.court = court

    def aims(self, other_xy, rng):
        """The aims in this side's frame (the far half), ordered: away from the other robot first when the level
        plays away (other_xy: the other robot in this side's frame)."""
        c = self.court
        aims = [(x * c.X, y * c.Y) for x, y in self.lv["aims"]]
        if self.lv["away"] and other_xy is not None:
            aims.sort(key=lambda a: -float(np.hypot(a[0] - other_xy[0], a[1] - other_xy[1])) + rng.uniform(0, 0.4))
        return aims

    def serve_target(self, right: bool, rng):
        """A serve target in the receiver's diagonal service court, in the server's frame (the far half): the
        receiver's right court is x < 0 in the server's frame when the server serves from its right court."""
        c = self.court
        sx = -1.0 if right else 1.0
        if rng.uniform() < self.lv["serve_high"]:
            return np.array([sx * rng.uniform(0.3, 0.7) * c.X, rng.uniform(0.80, 0.92) * c.Y])
        return np.array([sx * rng.uniform(0.25, 0.6) * c.X, c.SHORT + rng.uniform(0.1, 0.3)])


def rehearse(w, stroke, sh, court) -> dict:
    """A lowered stroke played on a copy of the robot (World w at its effect step) against the shuttle as estimated
    (sh = (p, v) in the robot's frame at that step): {hit, lands_in, land, speed} (the platform's privilege: its
    scripted players rehearse their strokes with the shuttle; a seat rehearses only the robot, through the act's
    preview)."""
    w2 = w.copy()
    for c in ACT.stroke_commands(stroke, w2.k):
        w2.command(0, c)
    shut = RL.Shuttle(court)
    shut.launch(sh[0], sh[1], hitter=0)
    hit = None
    for _ in range(400):
        RL.step_all([w2], shut)
        hit = next((e for e in shut.events if e["kind"] == "hit"), None)
        if hit or not shut.live:
            break
    if hit is None:
        return {"hit": False, "lands_in": False}
    P, V, how = C.predict(hit["pos"], hit["v_out"], court)
    L = P[-1]
    return {"hit": True, "lands_in": bool(how == "floor" and court.in_court(L[0], L[1], +1)),
            "land": [round(float(L[0]), 2), round(float(L[1]), 2)], "speed": round(hit["speed"], 2)}


def plan_return(w, body, brain, sh, other_xy, rng_seed, maxplans=None, window=None):
    """The return's act for a robot (World w at the effect step) and a shuttle state sh = (p, v) at that step in its
    frame: (lowered stroke or None, info). Each candidate is lowered (act.lower) and rehearsed with the shuttle as
    estimated (rehearse); the first that lands in is taken, else the closest preview."""
    rng = np.random.default_rng(rng_seed)
    n_try = brain.lv["plans"] if maxplans is None else maxplans
    lo, hi = window if window else (None, None)
    cands, info = SK.candidates(w, brain.court, body, sh, aims=brain.aims(other_xy, rng), aim_major=True,
                                maxpairs=8, maxtries=SCREEN, first_step=lo, last_step=hi, every=4)
    tried, best, n = [], None, 0
    for cand in cands:
        if n >= n_try:
            break
        why = SK.screen(w, body, cand)                  # the cheap check first (no preview)
        if why:
            tried.append("screened: " + str(why)[:40])
            continue
        j, q, qv, stance, off, err, (hs, aim, th, sp, nrm, vel) = cand
        a = {"t": j * W.DT, "pos": q.tolist(), "normal": nrm.tolist(), "vel": vel.tolist(), "base": stance.tolist()}
        got = ACT.lower(w.copy(), body, a, np.random.default_rng([*rng_seed, len(tried)]))
        if got["status"] != "ok":
            tried.append(got.get("why"))
            continue
        n += 1
        reh = rehearse(w, got["stroke"], sh, brain.court)
        tried.append({"miss": round(got["info"]["preview_miss"], 2), **reh})
        out = (got, dict(info, act=a, tried=tried, aim=list(aim)))
        if reh["lands_in"]:
            return out
        if best is None or got["info"]["preview_miss"] < best[0]["info"]["preview_miss"]:
            best = out
    return best if best is not None else (None, dict(info, tried=tried))


REPERTOIRE = Path(__file__).resolve().parent / "opp_serves.json"
_REP = {}


def repertoire():
    """The serves a G1 server delivered legally from its spots in the feasibility gate (diag/gate.py serves): per
    court, each the act relative to the pelvis, the toss and its time, the target kind (high: deep, else short)."""
    if "r" not in _REP:
        _REP["r"] = json.loads(REPERTOIRE.read_text()) if REPERTOIRE.is_file() else []
    return _REP["r"]


def plan_serve(w, body, brain, right, rng_seed):
    """The serve from the server's spot (World w at the decision's effect step): (lowered stroke, the toss (pos, its
    step offset from the effect step), info) or (None, None, info). From the repertoire (its legal serves for this
    court, high or short by the level's share, in a seeded order), else searched (strokes.serve_options)."""
    rng = np.random.default_rng(rng_seed)
    base = w.ground_xy(0)
    rep = [r for r in repertoire() if bool(r["right"]) == bool(right)]
    if rep:
        high = rng.uniform() < brain.lv["serve_high"]
        pick = [r for r in rep if r["high"] == high] or rep
        tried, best = [], None
        for i in rng.permutation(len(pick))[:6]:
            r = pick[int(i)]
            a = {"t": r["act"]["t"], "pos": (np.r_[base, 0.0] + np.array(r["act"]["pos"])).tolist(),
                 "normal": r["act"]["normal"], "vel": r["act"]["vel"], "base": None}
            w2 = w.copy()
            w2.command(0, {"type": "walk", "v": [0.0, 0.0, 0.0]})
            got = ACT.lower(w2, body, a, np.random.default_rng([*rng_seed, len(tried)]))
            tried.append(got.get("why") or round(got["info"]["preview_miss"], 2))
            if got["status"] == "ok":
                toss = (np.array(a["pos"]) + np.array(r["act"]["toss_rel"])).tolist()
                k_toss = int(round(r["act"]["toss_after_s"] / W.DT))
                out = (got, (toss, k_toss), dict(serve=r["i"], high=r["high"], tried=tried))
                if got["info"]["preview_miss"] <= 2.0:
                    return out
                if best is None or got["info"]["preview_miss"] < best[0]["info"]["preview_miss"]:
                    best = out
        if best is not None:                    # none within its tolerances: the closest (a serve beats a fault)
            return best
    rng = np.random.default_rng(rng_seed)
    target = brain.serve_target(right, rng)
    tried = []
    for off, pc, ptoss, t_fall, n, vh, hs, th in SK.serve_options(base, target, court=brain.court):
        T = 0.9
        a = {"t": T, "pos": pc.tolist(), "normal": n.tolist(), "vel": vh.tolist(), "base": None}
        w2 = w.copy()
        w2.command(0, {"type": "walk", "v": [0.0, 0.0, 0.0]})
        got = ACT.lower(w2, body, a, np.random.default_rng([rng_seed, len(tried)]))
        tried.append(got.get("why") or round(got["info"]["preview_miss"], 2))
        if got["status"] == "ok" and got["info"]["preview_miss"] <= 2.0:
            k_toss = int(round(T / W.DT)) - int(round(t_fall / W.DT))
            return got, (ptoss.tolist(), k_toss), dict(target=target.tolist(), tried=tried, head=round(hs, 2))
        if len(tried) >= 8:
            break
    return None, None, dict(target=target.tolist(), tried=tried)


# ---------------------------------------------------------------------------------------------- the worker side
_CTX = {}


def _ctx():
    if "w" not in _CTX:
        import match as M
        spec = M.robot_spec()
        _CTX["w"], _CTX["body"] = W.World(spec), PL.Body(spec)
    return _CTX["w"], _CTX["body"]


def run_job(job) -> dict:
    """A decision planned from its snapshot (any process): the robot's world restored, stepped to the effect step with
    the commands in force, then the serve or the return planned there."""
    t0 = time.monotonic()
    w, body = _ctx()
    w.restore(job["snap"])
    for _ in range(int(job["k_eff"]) - int(job["snap"]["k"])):
        w.step()
    brain = Brain(job["level"], C.Court(job["scale"], job["net"]))
    out = {"kind": job["kind"]}
    if job["kind"] == "serve":
        got, toss, info = plan_serve(w, body, brain, job["right"], job["seed"])
        out.update(stroke=got and got.get("stroke"), toss=toss, info=info)
    else:
        p, v = (np.asarray(x, float) for x in job["sh"])
        n_ahead = int(job["k_eff"]) - int(job["k_sh"])
        pp, vv = SK.flight(p, v, n_max=max(1, 10 * n_ahead))
        sh = (pp[-1], vv[-1]) if n_ahead > 0 else (p, v)
        win = None
        if job.get("near") is not None:                 # the second look: contacts near the first plan's
            c = int(job["near"]) - int(job["k_eff"])
            win = (max(SK.FIRST_STEP, c - ADJUST_SPAN), c + ADJUST_SPAN)
        got, info = plan_return(w, body, brain, sh, job.get("other"), job["seed"], window=win)
        out.update(stroke=got and got.get("stroke"), info=info)
    out["plan_s"] = round(time.monotonic() - t0, 3)
    return out


class Opponent:
    """The platform side (side 1) of format match: decisions at the world step, planned off the world thread."""

    def __init__(self, level: int, seed: int, side: int = 1, court: C.Court = C.COURT):
        self.brain = Brain(level, court)
        self.level, self.seed, self.side, self.court = int(level), int(seed), side, court
        self.rng = np.random.default_rng([int(seed), 7, int(level)])
        self.jobs: list[dict] = []
        self.n_jobs = 0
        self.seen: set = set()
        self.planned: dict = {}                # a return's planned contact step (its second look)
        self.pool = None
        self.planning = False
        self.log: list[dict] = []

    # decisions (the world thread: cheap)
    def tick(self, m) -> None:
        leg, k, s = m.leg, m.k, self.side
        if leg.get("state") == "held" and leg["server"] == s and ("serve", leg["point"]) not in self.seen and \
                k >= leg["ready"] + SERVE_DELAY:
            self.seen.add(("serve", leg["point"]))
            self._job(m, "serve", right=leg["right"])
        if leg.get("state") in ("served", "rally") and leg.get("turn") == s and leg.get("last_k") is not None:
            key = ("hit", leg["point"], leg["last_k"])
            if key not in self.seen and k >= leg["last_k"] + int(round(self.brain.lv["reaction"] / W.DT)):
                self.seen.add(key)
                self._return(m, key, 1.0)
            kc = self.planned.get(key)                  # the second look: the shuttle seen closer, the stroke planned
            if kc is not None and ("adjust",) + key not in self.seen and \
                    k >= kc - PLAN_BUDGET - ADJUST_BEFORE:    # again (it replaces the first)
                self.seen.add(("adjust",) + key)
                self._return(m, key, ADJUST_NOISE, near=kc)
        if leg.get("last_hitter") == s and leg.get("state") == "rally" and ("recover", leg["point"], leg["last_k"]) \
                not in self.seen and k >= leg["last_k"] + RECOVER:
            self.seen.add(("recover", leg["point"], leg["last_k"]))
            wx, wy = self.brain.lv["wait"]
            self.jobs.append({"id": self._id(), "k_eff": k + 1, "kind": "move", "fut": None,
                              "result": {"kind": "move", "cmd": ACT.move_command((wx * self.court.X,
                                                                                   wy * self.court.Y))}})

    def _id(self):
        self.n_jobs += 1
        return self.n_jobs

    def _return(self, m, key, scale, near=None):
        s = self.side
        p = RL.to_side(s, m.sh.p) + self.rng.normal(0.0, self.brain.lv["noise"] * scale, 3)
        v = RL.to_side(s, m.sh.v) + self.rng.normal(0.0, self.brain.lv["noise_v"] * scale, 3)
        other = RL.to_side(s, np.r_[RL.to_side(1 - s, np.r_[m.worlds[1 - s].ground_xy(0), 0.0])])[:2]
        self._job(m, "return", sh=(p.tolist(), v.tolist()), k_sh=m.k, other=other.tolist(), key=list(key),
                  adjust=scale < 1.0, near=near)

    def _job(self, m, kind, **kw):
        k_eff = m.k + PLAN_BUDGET
        job = {"id": self._id(), "kind": kind, "k_eff": k_eff, "level": self.level, "scale": self.court.scale,
               "net": self.court.NET_TOP, "seed": [self.seed, self.n_jobs], "snap": m.worlds[self.side].snapshot(),
               "fut": None, "result": None, **kw}
        self.jobs.append(job)

    # planning (off the world thread)
    def _start(self, job):
        if job["fut"] is not None or job["result"] is not None:
            return
        if os.environ.get("RO_INLINE_PLATFORM") == "1" or self.pool is False:
            return
        if self.pool is None:
            import concurrent.futures as cf
            import multiprocessing as mp
            self.pool = cf.ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
        payload = {k: v for k, v in job.items() if k not in ("fut", "result")}
        job["fut"] = self.pool.submit(run_job, payload)

    def due(self, k: int, wait: bool) -> list:
        """The commands that take effect at the boundary before step k: [(cmd)] (install() applies them)."""
        self.planning = True
        if not wait:                                    # real time: plan in the worker process; else in place
            for j in self.jobs:
                if j["result"] is None and j["fut"] is None:
                    self._start(j)
        out = []
        for j in list(self.jobs):
            if j["k_eff"] > k:
                continue
            if j["result"] is None:
                if j["fut"] is None:
                    j["result"] = run_job({kk: v for kk, v in j.items() if kk not in ("fut", "result")})
                elif j["fut"].done() or wait:
                    j["result"] = j["fut"].result()
                else:
                    continue
            r = j["result"]
            self.jobs.remove(j)
            if r["kind"] == "return" and r.get("stroke") and not j.get("adjust") and j.get("key"):
                a = (r.get("info") or {}).get("act") or {}
                if a.get("t") is not None:
                    self.planned[tuple(j["key"])] = int(j["k_eff"]) + int(round(float(a["t"]) / W.DT))
            late = int(k - j["k_eff"])
            self.log.append({"k": int(j["k_eff"]), "kind": r["kind"], "ok": bool(r.get("stroke") or r.get("cmd")),
                             "plan_s": r.get("plan_s"), "info": _short(r.get("info"))})
            cmd = {"type": "platform", "job": int(j["id"]), "kind": r["kind"], "k_eff": int(j["k_eff"])}
            if r.get("stroke"):
                cmd["stroke"] = r["stroke"]
            if r.get("toss"):
                cmd["toss"] = r["toss"]
            if r.get("cmd"):
                cmd["cmd"] = r["cmd"]
            if late > 0:
                cmd["late_steps"] = late
            out.append(cmd)
        return out

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)
            self.pool = None


def install(m, side: int, cmd: dict) -> dict:
    """A platform command takes effect now (live or replayed): the stroke's world commands from its effect step
    (rows of steps already passed skipped by the world), the toss at its step (pending), a move."""
    out = {}
    k_eff = int(cmd.get("k_eff", m.k))
    if cmd.get("stroke"):
        for c in ACT.stroke_commands(cmd["stroke"], k_eff):
            why = m.command(side, c)
            if why:
                out.setdefault("refused", []).append(why)
    if cmd.get("cmd"):
        why = m.command(side, cmd["cmd"])
        if why:
            out.setdefault("refused", []).append(why)
    if cmd.get("toss"):
        pos, rel = cmd["toss"]
        m.pending_toss[side] = (k_eff + int(rel), pos)
    return out


def _short(info):
    if not isinstance(info, dict):
        return info
    return {k: info[k] for k in ("n_contacts", "n_pairs", "tried", "aim", "target", "head") if k in info}
