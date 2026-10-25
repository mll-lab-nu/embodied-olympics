"""Capability diagnostics of wheeled robot soccer (Division A 11 v 11, B 5 v 5) (DIAG, 2026-10-14; framework review-notes/
capability_measurement_zh.md §1-§2, §7; the shared interface of handoff/diag_common.md). Analysis only: nothing in
the match path imports this file, nothing here changes a match, writes into an episode or enters a replay hash.

Everything is read from the seat's COMMANDS (the episode's cmd rows: move targets, kicks) and compared with the TRUTH
of the deterministic replay (the world without any intervention of ours). The player is never asked to report
anything. All positions are in the commanding team's frame (it attacks +x), as its commands are.

    units(rep)            decision units: `approach` (one robot going for one free ball: the commands it sends between
                          two touches of the ball), `kick` (one kick of one robot), `phase` (one stretch of play: who
                          has the ball, sampled formation numbers)
    implied(rep, units)   claims read from the commands: the implied ball meeting point of each move that addresses the
                          ball (the target pose's dribbler point) vs the true ball path; the implied pass (kick heading
                          vs the receiver's target) vs where the ball really went
    metrics(units, claims) per seat {metric_id: {"value", "capability", "status"}}; `status` from STATUS below (the
                          validity matrix of review screening/diag_ssl_zh.md)

`rep` is core.diagnose.load(run_dir) when core has it (DIAG core PR), else load() below (a shim of the same shape
from today's episode files: rows, header, final, world()). trace(rep) replays once and caches the truth the claims
need (diag_trace.npz next to the episode).

    python3 sports/soccer_ssl/diagnose.py RUN_DIR [--seat A] [--out DIR]   -> DIR/units.jsonl, claims.jsonl, metrics.json
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

VALIDITY_REPORT = "http://host-1.example.org:8042/read/?doc=diagssl"   # screening/diag_ssl_zh.md
def _d_steps():
    import tomllib
    with open(os.path.join(HERE, "sport.toml"), "rb") as f:
        return int((tomllib.load(f).get("timing") or {}).get("reaction_delay_steps", 0))


D_STEPS = _d_steps()     # sport.toml [timing] reaction_delay_steps (local episodes: an act takes effect exactly D after)
DT = 0.01                # control step (s)
REACH = 0.09             # robot centre -> the ball at its dribbler (bodies/ssl_robot; builtin_players.KICK_REACH)
HALF_L, GOAL_HW = 6.0, 0.9      # the field of the replayed match (trace() sets them: Division A 6.0 / 0.9, B 4.5 / 0.5)
OWN_GOAL = (-HALF_L, 0.0)
NT = 11                         # robots per team of the replayed match (trace() sets it: A 11, B 5)


def _field(half_l, goal_hw, nt):
    global HALF_L, GOAL_HW, OWN_GOAL, NT
    HALF_L, GOAL_HW, NT = float(half_l), float(goal_hw), int(nt)
    OWN_GOAL = (-HALF_L, 0.0)

# The validity of every metric on the frozen sport (screening/diag_ssl_zh.md §0.1, the matrix of 10-14: camera
# reference, L2 and L3, 40 seeds per main row): official = both strengths of the target impairment |g| >= 0.8 with the
# CI excluding 0, selectivity (smallest own |g| / largest |g| of any row impairing another ability) >= 3 on both
# levels, above the noise floor, AND impairing the ability lowers the outcome; conditional = |g| >= 0.5 with the CI
# excluding 0 and selectivity >= 1 but not official; unvalidated = failed (selectivity < 1: another ability moves it
# more) or not tested.
# Reporting rule (user, 10-15; the same for the four diagnosed sports):
#   official    = ✅ (above): a capability score
#   conditional = △: never reported alone, only inside the combined judgement (the per-match combined classification)
#   behaviour   = describes play, not a capability score (prerequisite failed, or a team / opponent behaviour)
#   unvalidated = cannot be measured: ❌ in the matrix, or not tested
# Wheeled soccer: official A1 (four metrics) and A4 a4_bearing_lag (assuming a correct camera calibration); combined
# a4_bearing_slope; behaviour B2 (passing against the opponent) and B3 (swarming, roles); not measurable A2 (not
# rewarded either), A3, B1, C1, C2.
STATUS = {
    "a1_jitter": "official",            # random seeing error only (a camera calibration tilt does not raise it)
    "a1_jitter_static": "official",     # random seeing error only
    "a1_jitter_share": "official",      # random seeing error only
    "a1_static_bias": "official",       # random and systematic (calibration) seeing error
    "a4_bearing_lag": "official",       # delay compensation; assumes a correct camera calibration (1.2 deg: -40 ms)
    "a4_bearing_slope": "conditional",  # L2 selectivity 3.0 (A1 noise moves it)
    # B2 / B3: △ in the matrix (selectivity < 3, or one kind of "no roles" only); 10-15: behaviour, no score
    "b2_intercepted_set": "behaviour",
    "b2_lane_rank_set": "behaviour",
    "b2_intercepted": "behaviour",
    "b2_lane_rank": "behaviour",
    "b2_pass_lane": "behaviour",
    "b3_swarm": "behaviour",            # detects "everybody chases the ball", not a random division of roles
    "b3_getters": "behaviour",
    "b3_spread": "behaviour",
    "b3_pass_miss": "behaviour",
}
CAPABILITY = {
    "a1_jitter": "A1", "a1_jitter_static": "A1", "a1_jitter_share": "A1",
    "a4_time_offset": "A4", "a4_aim_error": "A4", "a4_shot_miss": "A4", "a4_bearing_lag": "A4", "a4_bearing_slope": "A4",
    "a1_bearing_jitter": "A1",
    "a2_pass_pace": "A2", "a2_feasible_margin": "A2", "a2_pass_reach": "A2",
    "b2_marking": "B2", "b2_pass_lane": "B2", "b2_intercepted": "B2", "b2_lane_rank": "B2", "b2_lane_rank_set": "B2", "b2_intercepted_set": "B2",
    "a1_static_bias": "A1", "b3_coord_passes": "B3", "b3_coord_share": "B3",
    "b3_passes": "B3", "b3_pass_completion": "B3", "b3_pass_miss": "B3", "b3_swarm": "B3", "b3_getters": "B3",
    "b3_spread": "B3", "b3_behind_ball": "B3", "b3_pairs": "B3",
}


# ------------------------------------------------------------------------------------------------------------ loading
def load(run_dir) -> dict:
    """core.diagnose.load (DIAG core, interface diag/1, PR #141) with this sport's plugin. The impaired rows of the
    validity matrix are player-side (screen/diag_variants.py: no world change), so no build= is needed."""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from core.diagnose import load as core_load  # noqa: PLC0415

    return core_load(run_dir, os.path.join(HERE, "plugin.py"))


# ------------------------------------------------------------------------------------------------------------ truth
TEAM_OF_SEAT = {"A": "blue", "B": "yellow"}


def trace(rep, cache=True) -> dict:
    """The truth of the replayed match, every control step, in the BLUE team's frame (flip with `sign` for yellow):
    t, running (referee state RUNNING), sign (blue's attack sign in the world), ball (x, y, z, vx, vy), robots
    (10, 5: x, y, yaw, vx, vy; blue 0-4 then yellow 0-4), on (10), touch (bitmask of robots touching the ball), kicks
    [(k, robot index)]. Index i of an array = the state after control step i + 1 (the step a cmd row with k = i + 1
    acts on comes after it)."""
    cpath = Path(rep["run_dir"]) / "diag_trace.npz"
    if cache and cpath.exists():
        z = np.load(cpath)
        out = {k: z[k] for k in z.files}
        if "field" in out:
            _field(*out["field"])
        return out
    T, RUN, SG, BALL, ROB, ON, TOUCH, KICKS = [], [], [], [], [], [], [], []
    st = {"m": None, "touch": 0, "kicks": []}

    def observer(m):
        w = m.w
        if st["m"] is None:
            st["m"] = m
            st["ids"] = list(w.ids)
            st["idx"] = {rid: i for i, rid in enumerate(w.ids)}
            upd = w.referee.update

            def update(snap, _upd=upd):            # pass-through: only reads the step's contacts and kicks
                mask = 0
                for tk in snap.get("touches") or []:
                    for rid in tk:
                        mask |= 1 << st["idx"][rid]
                for _t, rid in snap.get("kicks") or []:
                    st["kicks"].append((w.k, st["idx"][rid]))
                    mask |= 1 << st["idx"][rid]
                st["touch"] = mask
                return _upd(snap)

            w.referee.update = update
            return                                 # the initial state is not a step
        s = w.sign("blue")
        bp, bv = w.ball.pos, w.ball.vel
        T.append(float(w.data.time))
        RUN.append(w.referee.state == "RUNNING" and w.referee.stage in ("FIRST_HALF", "SECOND_HALF"))
        SG.append(s)
        BALL.append((s * bp[0], s * bp[1], bp[2], s * bv[0], s * bv[1]))
        r = []
        on = []
        for rid in st["ids"]:
            p, v = w.robot_pose(rid)
            yaw = p[2] if s > 0 else p[2] + math.pi
            r.append((s * p[0], s * p[1], math.atan2(math.sin(yaw), math.cos(yaw)), s * v[0], s * v[1]))
            on.append(bool(w.on_field[rid]))
        ROB.append(r)
        ON.append(on)
        TOUCH.append(st["touch"])
        st["touch"] = 0

    w = rep["world"]()
    observer(w.at(0))                              # hook the referee before the first step
    from sim import field as F                     # noqa: PLC0415 (the division the replayed match configured)
    _field(F.HALF_L, F.GOAL_W / 2, len(st["ids"]) // 2)
    m = w.run(observer)
    out = dict(t=np.array(T), running=np.array(RUN, bool), sign=np.array(SG, np.int8),
               ball=np.array(BALL, np.float32), robots=np.array(ROB, np.float32), on=np.array(ON, bool),
               touch=np.array(TOUCH, np.int32), kicks=np.array(st["kicks"] or np.zeros((0, 2)), np.int32).reshape(-1, 2),
               k_end=np.array(int(m.k)), field=np.array([HALF_L, GOAL_HW, NT], float))
    if cache:
        np.savez_compressed(cpath, **out)
    return out


# ------------------------------------------------------------------------------------------------------------ commands
def commands(rep, seat="A") -> list:
    """the seat's commands that took effect, one per robot command: {k (effect step), k_obs (the step of the
    observation the act answered: core 0.2.25 act -> obs linkage; older episodes: k - D, exact for core/local.py),
    act_id, type, n (robot), args}."""
    out = []
    acts = (rep.get("acts") or {}).get(seat) if (rep.get("has") or {}).get("effect") else None
    if acts:
        src = [(int(a["k_effect"]), a.get("k_obs"), a["act_id"], a["cmd"]) for a in acts
               if a.get("k_effect") is not None and a.get("cmd") and not a.get("rejected")]
    else:
        src = [(int(r["k"]), r.get("seen"), None, r["cmd"]) for r in rep["rows"]
               if r.get("ev") == "cmd" and r.get("seat") == seat]
    for k, k_obs, act_id, c in src:
        k_obs = int(k_obs) if k_obs is not None else k - D_STEPS
        for cc in (c.get("commands") or []) if c.get("type") == "batch" else [c]:
            if "entity" not in cc:
                continue
            out.append(dict(k=k, k_obs=k_obs, act_id=act_id, type=cc["type"], n=int(cc["entity"]),
                            args={x: y for x, y in cc.items() if x not in ("type", "entity")}))
    return out


def _flip_for(seat, tr):
    """the truth arrays in `seat`'s team frame (blue: as recorded; yellow: mirrored, robots reordered us-first)."""
    if TEAM_OF_SEAT.get(seat[:1], "blue") == "blue":
        return tr
    out = dict(tr)
    b = tr["ball"].copy()
    b[:, [0, 1, 3, 4]] *= -1
    r = tr["robots"].copy()
    r[:, :, [0, 1, 3, 4]] *= -1
    r[:, :, 2] = np.arctan2(np.sin(r[:, :, 2] + np.pi), np.cos(r[:, :, 2] + np.pi))
    n = r.shape[1] // 2
    order = list(range(n, 2 * n)) + list(range(n))
    out.update(ball=b, robots=r[:, order], on=tr["on"][:, order])
    tm = tr["touch"]
    mask = (1 << n) - 1
    out["touch"] = ((tm >> n) & mask) | ((tm & mask) << n)
    kk = tr["kicks"].copy()
    if len(kk):
        kk[:, 1] = (kk[:, 1] + n) % (2 * n)
    out["kicks"] = kk
    return out


# ------------------------------------------------------------------------------------------------------------ helpers
def _touch_steps(tr):
    """per robot index: sorted array of step indices with a touch."""
    tm = tr["touch"]
    return {i: np.nonzero((tm >> i) & 1)[0] for i in range(10)}


def _next_touch(tr, i0):
    """the first step index >= i0 with any touch (len if none)."""
    nz = tr["_any_touch"]
    j = np.searchsorted(nz, i0)
    return int(nz[j]) if j < len(nz) else len(tr["t"])


def _last_toucher(tr, i):
    """(robot index, step index) of the last touch at or before step index i, or (None, None)."""
    nz = tr["_any_touch"]
    j = np.searchsorted(nz, i, side="right") - 1
    if j < 0:
        return None, None
    s = int(nz[j])
    m = int(tr["touch"][s])
    who = [r for r in range(10) if (m >> r) & 1]
    return who[0], s


def _seg_point(p, a, b):
    ax, ay = b[0] - a[0], b[1] - a[1]
    L2 = ax * ax + ay * ay
    u = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((p[0] - a[0]) * ax + (p[1] - a[1]) * ay) / L2))
    q = (a[0] + u * ax, a[1] + u * ay)
    return math.hypot(p[0] - q[0], p[1] - q[1]), u


def _prep(tr):
    if "_any_touch" not in tr:
        tr["_any_touch"] = np.nonzero(tr["touch"])[0]
        tr["_touch"] = _touch_steps(tr)
    return tr


# ------------------------------------------------------------------------------------------------------------ units
def _units_seat(rep, seat, tr) -> list:
    """decision units of `seat`'s team: approach (robot, free-ball stretch), kick (one kick), phase (a stretch of play
    with one team in possession, sampled formation numbers every 0.1 s)."""
    tr = _prep(_flip_for(seat, tr))
    cmds = commands(rep, seat)
    out = []
    K = len(tr["t"])
    # kicks of our robots (index 0-4)
    for (k, i) in tr["kicks"]:
        if i < 5:
            idx = int(k) - 1
            out.append(dict(id=f"kick-{idx}-{i}", kind="kick", seat=seat, robot=int(i), k0=int(k), k1=int(k)))
    # phases: possession stretches (by the last toucher's team), running only, sampled every 10 steps
    run = tr["running"]
    lt_team = np.full(K, -1, np.int8)
    last = -1
    tm = tr["touch"]
    for i in range(K):
        m = int(tm[i])
        if m:
            last = 0 if (m & 31) else 1
        lt_team[i] = last
        if not run[i]:
            last = -1 if not run[i] else last
    i = 0
    while i < K:
        if not run[i]:
            i += 1
            continue
        j = i
        while j < K and run[j] and lt_team[j] == lt_team[i]:
            j += 1
        if j - i >= 20:
            out.append(dict(id=f"phase-{i}", kind="phase", seat=seat, k0=i + 1, k1=j,
                            possession={0: "us", 1: "them", -1: "loose"}[int(lt_team[i])],
                            **_phase_numbers(tr, cmds, i, j, int(lt_team[i]))))
        i = j
    out.sort(key=lambda u: u["k0"])
    tr["_lt_team"] = lt_team
    return out


def _latest_targets(cmds):
    """step-indexed latest move target per robot: list of (k, n, x, y, theta) sorted by k."""
    return [(c["k"], c["n"], c["args"].get("x"), c["args"].get("y"), c["args"].get("theta")) for c in cmds
            if c["type"] == "move" and c["args"].get("x") is not None]


def _phase_numbers(tr, cmds, i0, i1, team):
    """formation numbers of a phase, sampled every 10 steps: swarm (>= 2 of our field robots within 0.8 m of the
    ball), spread (mean distance of our on-field field robots to their centroid), behind (our field robots goal-side of
    the ball), marked (the most dangerous free opponent has one of ours within 0.7 m goal-side; only when they have the
    ball), getters (our field robots whose latest move target puts the dribbler within 0.5 m of the ball)."""
    S = dict(n=0, swarm=0, spread=0.0, behind=0.0, mark_n=0, marked=0, getters=0.0)
    tg = {}
    mv = [c for c in cmds if c["type"] == "move" and c["args"].get("x") is not None]
    ks = np.array([c["k"] for c in mv]) if mv else np.zeros(0)
    for i in range(i0, i1, 10):
        b = tr["ball"][i]
        R = tr["robots"][i]
        on = tr["on"][i]
        ours = [n for n in range(1, 5) if on[n]]
        if not ours:
            continue
        S["n"] += 1
        d = [math.hypot(R[n, 0] - b[0], R[n, 1] - b[1]) for n in ours]
        S["swarm"] += int(sum(1 for x in d if x < 0.8) >= 2)
        cx = sum(R[n, 0] for n in ours) / len(ours)
        cy = sum(R[n, 1] for n in ours) / len(ours)
        S["spread"] += sum(math.hypot(R[n, 0] - cx, R[n, 1] - cy) for n in ours) / len(ours)
        S["behind"] += sum(1 for n in ours if R[n, 0] < b[0])
        # latest targets up to this step (k = i + 1 is the step the next command acts on)
        j = int(np.searchsorted(ks, i + 1, side="right"))
        for c in mv[len(tg.get("_done", [])) if False else 0: 0]:
            pass
        lat = {}
        for c in mv[max(0, j - 60): j]:
            lat[c["n"]] = c["args"]
        g = 0
        for n in ours:
            a = lat.get(n)
            if a is None:
                continue
            mx = a["x"] + REACH * math.cos(a.get("theta") or 0.0)
            my = a["y"] + REACH * math.sin(a.get("theta") or 0.0)
            g += int(math.hypot(mx - b[0], my - b[1]) < 0.5)
        S["getters"] += g
        if team == 1:
            them = [m for m in range(NT, 2 * NT) if on[m] and m != NT]
            free = [m for m in them if math.hypot(R[m, 0] - b[0], R[m, 1] - b[1]) > 0.5 and R[m, 0] < 1.5]
            if free:
                th = min(free, key=lambda m: math.hypot(R[m, 0] - OWN_GOAL[0], R[m, 1] - OWN_GOAL[1]))
                S["mark_n"] += 1
                tx, ty = R[th, 0], R[th, 1]
                dg = math.hypot(tx - OWN_GOAL[0], ty - OWN_GOAL[1])
                S["marked"] += int(any(math.hypot(R[n, 0] - tx, R[n, 1] - ty) < 0.7 and
                                       math.hypot(R[n, 0] - OWN_GOAL[0], R[n, 1] - OWN_GOAL[1]) < dg for n in ours))
    return S


# ------------------------------------------------------------------------------------------------------------ claims
H_STEPS = 300            # the future ball path a meeting claim is checked against (3 s, cut at the next touch)
NEAR = 0.25              # a move "addresses the ball" when its dribbler point comes this close to the true path


def _implied_seat(rep, us, seat, tr):
    """claims read from the commands. quantity:
      meet   a move whose target pose's dribbler point (target + 0.09 m along theta) comes within 0.25 m of the
             ball's true path (from the command's effect over the next 3 s, up to the next touch) while the robot is
             within 2.5 m of the ball and does not have it: implied = that point, truth = the nearest point of the true
             path; err_space = the offset vector's length, err_time = when the true ball was / will be nearest to the
             implied point minus the effect time (searched over the last 0.6 s too: a point the ball already passed
             gives a negative time); extra: the offset (dx, dy), ball speed, robot-ball distance, the time the robot
             needs to get there at the platform's limits (3 m/s, 3 m/s^2) vs the ball's true arrival
      pass   a kick of ours whose true heading points within 0.6 m of a teammate's latest move target (>= 0.8 m ahead):
             implied = that target, truth = the true ball path's nearest point to it; err_space = the miss distance;
             extra: the ball's true speed there, the lane's openness (nearest opponent to the kick-target segment at
             the kick), outcome (complete / intercepted / out), receiver
      shot   a kick of ours heading at the opponent goal (crossing the goal line within 0.3 m of the posts)
    """
    tr = _prep(_flip_for(seat, tr))
    cmds = commands(rep, seat)
    K = len(tr["t"])
    ball, R, on = tr["ball"], tr["robots"], tr["on"]
    tt = _touch_steps(tr)
    claims = []
    appr = {}
    # --- meet claims
    for c in cmds:
        if c["type"] != "move" or c["args"].get("x") is None:
            continue
        n, a = c["n"], c["args"]
        i0 = c["k"] - 1                       # the state the command acts on
        if i0 < 1 or i0 >= K or not tr["running"][i0]:
            continue
        th = float(a.get("theta") or 0.0)
        m = (a["x"] + REACH * math.cos(th), a["y"] + REACH * math.sin(th))
        b0 = ball[i0]
        if math.hypot(R[i0, n, 0] - b0[0], R[i0, n, 1] - b0[1]) > 2.5:
            continue
        ts = tt[n]
        j = np.searchsorted(ts, i0 - 10)
        if j < len(ts) and ts[j] <= i0:       # the robot has (just had) the ball: carrying, not a claim on it
            continue
        i_end = min(K, i0 + H_STEPS, _next_touch(tr, i0 + 1) + 1)
        seg = ball[i0:i_end, :2]
        dd = np.hypot(seg[:, 0] - m[0], seg[:, 1] - m[1])
        jn = int(np.argmin(dd))
        if dd[jn] > NEAR:
            continue
        # past search for the time offset (the ball already passed the point)
        ip = max(0, i0 - 60)
        segp = ball[ip:i_end, :2]
        ddp = np.hypot(segp[:, 0] - m[0], segp[:, 1] - m[1])
        jp = int(np.argmin(ddp))
        q = seg[jn]
        sp = float(math.hypot(b0[3], b0[4]))
        rb = float(math.hypot(R[i0, n, 0] - b0[0], R[i0, n, 1] - b0[1]))
        reach = _reach_time((R[i0, n, 0], R[i0, n, 1]), (R[i0, n, 3], R[i0, n, 4]), (a["x"], a["y"]))
        seg_id = int(np.searchsorted(tr["_any_touch"], i0, side="right"))
        uid = f"appr-{n}-{seg_id}"
        if uid not in appr:
            appr[uid] = dict(id=uid, kind="approach", seat=seat, robot=n, k0=c["k"], k1=c["k"], n_claims=0)
        appr[uid]["k1"] = c["k"]
        appr[uid]["n_claims"] += 1
        claims.append(dict(unit=uid, seat=seat, k_cmd=c["k"], k_obs=c["k_obs"], act_id=c["act_id"], quantity="meet",
                           implied=[round(m[0], 4), round(m[1], 4)], truth=[round(float(q[0]), 4), round(float(q[1]), 4)],
                           err_space=round(float(dd[jn]), 4), err_time=round((ip + jp - i0) * DT, 3),
                           dx=round(float(m[0] - q[0]), 4), dy=round(float(m[1] - q[1]), 4),
                           lat=round(float(-(m[0] - q[0]) * math.sin(th) + (m[1] - q[1]) * math.cos(th)), 4),
                           along=round(float((m[0] - q[0]) * math.cos(th) + (m[1] - q[1]) * math.sin(th)), 4),
                           speed=round(sp, 3),
                           dist=round(rb, 3), t_meet=round(jn * DT, 3), margin=round(jn * DT - reach, 3),
                           robot=n))
    us = list(us) + sorted(appr.values(), key=lambda u: u["k0"])
    # --- bearing claims: a move target whose heading points at the ball (within 20 deg of the true bearing at the
    # observation, the ball 1-5 m away) claims the ball's bearing from the target point; with the true bearing turning
    # at omega rad/s, the angular error / omega is the claim's time offset (the world it acted on was that much old,
    # negative, or predicted ahead, positive). Perception noise scatters it symmetrically; latency shifts it.
    for c in cmds:
        if c["type"] != "move" or c["args"].get("x") is None or c["args"].get("theta") is None:
            continue
        io = c["k_obs"] - 1
        if io < 10 or io + 10 >= K or not tr["running"][io]:
            continue
        a = c["args"]
        tx, ty, th = a["x"], a["y"], float(a["theta"])
        bo = ball[io]
        d0 = math.hypot(bo[0] - tx, bo[1] - ty)
        if not 1.0 <= d0 <= 5.0:
            continue
        beta = math.atan2(bo[1] - ty, bo[0] - tx)
        eps = math.atan2(math.sin(th - beta), math.cos(th - beta))
        if abs(eps) > 0.35:
            continue
        b1, b2_ = ball[io + 5], ball[io - 5]
        om = math.atan2(math.sin(math.atan2(b1[1] - ty, b1[0] - tx) - math.atan2(b2_[1] - ty, b2_[0] - tx)),
                        math.cos(math.atan2(b1[1] - ty, b1[0] - tx) - math.atan2(b2_[1] - ty, b2_[0] - tx))) / 0.1
        if abs(om) < 0.3:
            continue
        tau = max(-0.5, min(0.5, eps / om))
        claims.append(dict(unit=f"bear-{c['n']}", seat=seat, k_cmd=c["k"], k_obs=c["k_obs"], act_id=c["act_id"],
                           quantity="bearing", implied=round(th, 4), truth=round(beta, 4),
                           err_space=round(eps, 4), err_time=round(tau, 4), omega=round(om, 3), dist=round(d0, 3),
                           robot=c["n"]))
    # --- kicks: passes and shots
    mv = [c for c in cmds if c["type"] == "move" and c["args"].get("x") is not None]
    ks = np.array([c["k"] for c in mv]) if mv else np.zeros(0, int)
    for u in us:
        if u["kind"] != "kick":
            continue
        n, i = u["robot"], u["k0"] - 1
        if i + 3 >= K:
            continue
        b = ball[min(K - 1, i + 3)]
        v = (float(b[3]), float(b[4]))
        sp = math.hypot(*v)
        if sp < 0.5:
            continue
        d = (v[0] / sp, v[1] / sp)
        p0 = (float(ball[i, 0]), float(ball[i, 1]))
        # the outcome: the next touch by another robot (the kicker itself after 0.3 s)
        nxt, who = None, None
        for s_ in tr["_any_touch"][np.searchsorted(tr["_any_touch"], i + 1):]:
            m_ = int(tr["touch"][s_])
            ws = [r for r in range(10) if (m_ >> r) & 1 and (r != n or s_ - i > 30)]
            if ws:
                nxt, who = int(s_), ws[0]
                break
            if s_ - i > 600:
                break
        stop = next((s_ for s_ in range(i + 1, min(K, i + 600)) if not tr["running"][s_]), None)
        if nxt is not None and stop is not None and stop < nxt:
            nxt, who = None, None
        # shot?
        if d[0] > 0.05:
            yc = p0[1] + d[1] * (HALF_L - p0[0]) / d[0]
            if abs(yc) < GOAL_HW + 0.3 and HALF_L - p0[0] < 7.0:
                claims.append(dict(unit=u["id"], seat=seat, k_cmd=u["k0"], k_obs=None, act_id=None, quantity="shot",
                                   implied=None, truth=[HALF_L, round(yc, 3)], err_space=round(abs(yc), 3),
                                   err_time=None, speed=round(sp, 3), outcome=_who(who), robot=n))
                continue
        # pass: a teammate's latest target ahead on the heading
        j = int(np.searchsorted(ks, i + 1, side="right"))
        lat = {}
        for c in mv[max(0, j - 80): j]:
            lat[c["n"]] = c["args"]
        best = None
        for k_, a in lat.items():
            if k_ == n or k_ == 0 and False:
                continue
            if not on[i, k_]:
                continue
            tx, ty = a["x"], a["y"]
            fwd = (tx - p0[0]) * d[0] + (ty - p0[1]) * d[1]
            lat_ = abs(-(tx - p0[0]) * d[1] + (ty - p0[1]) * d[0])
            if fwd > 0.8 and lat_ < 0.6 and (best is None or lat_ < best[1]):
                best = (k_, lat_, (tx, ty))
        if best is None:
            continue
        k_, _, tgt = best
        i_end = min(K, i + 400, (nxt + 1) if nxt is not None else K)
        seg = ball[i + 1:i_end, :2]
        if not len(seg):
            continue
        dd = np.hypot(seg[:, 0] - tgt[0], seg[:, 1] - tgt[1])
        jn = int(np.argmin(dd))
        bq = ball[i + 1 + jn]
        lane = min((_seg_point((R[i, o, 0], R[i, o, 1]), p0, tgt)[0] for o in range(NT, 2 * NT) if on[i, o]),
                   default=3.0)
        # the choice against the alternatives: every on-field teammate's lane (to where it truly is at the kick);
        # rank 1 = the chosen receiver had the most open lane of all
        lanes = {}
        for t_ in range(NT):
            if t_ == n or not on[i, t_]:
                continue
            q_ = (float(R[i, t_, 0]), float(R[i, t_, 1]))
            lanes[t_] = min((_seg_point((R[i, o, 0], R[i, o, 1]), p0, q_)[0] for o in range(NT, 2 * NT) if on[i, o]),
                            default=3.0)
        others = [v for t_, v in lanes.items() if t_ != k_]
        rank = (sum(1 for v in others if v <= lanes.get(k_, 0.0)) / len(others)) if others else None
        # the receiver set up for it: its target faces the kick point
        th_r = lat[k_].get("theta")
        rface = None if th_r is None else abs(math.atan2(math.sin(th_r - math.atan2(p0[1] - tgt[1], p0[0] - tgt[0])),
                                                         math.cos(th_r - math.atan2(p0[1] - tgt[1], p0[0] - tgt[0]))))
        claims.append(dict(unit=u["id"], seat=seat, k_cmd=u["k0"], k_obs=None, act_id=None, quantity="pass",
                           implied=[round(tgt[0], 3), round(tgt[1], 3)], truth=[round(float(bq[0]), 3), round(float(bq[1]), 3)],
                           err_space=round(float(dd[jn]), 3), err_time=round(jn * DT, 3),
                           speed=round(float(math.hypot(bq[3], bq[4])), 3), kick_speed=round(sp, 3),
                           lane=round(float(lane), 3), outcome=_who(who, k_), receiver=int(k_), robot=n,
                           reach=round(_roll_distance(sp) / max(0.3, math.hypot(tgt[0] - p0[0], tgt[1] - p0[1])), 3),
                           lane_rank=None if rank is None else round(rank, 3),
                           lanes={str(t_): round(float(v), 3) for t_, v in lanes.items()},
                           receiver_facing=None if rface is None else round(rface, 3)))
    return claims, us


SLIDE_DEC, ROLL_DEC, ROLL_RATIO = 3.4, 0.45, 5.0 / 7.0    # the platform's ball model (sport.toml S8, sim/ball.py)


def _roll_distance(v0):
    """how far a flat-kicked ball launched at v0 travels on the carpet before it stops (the true model)."""
    v1 = ROLL_RATIO * v0
    return (v0 * v0 - v1 * v1) / (2 * SLIDE_DEC) + v1 * v1 / (2 * ROLL_DEC)


def _who(who, recv=None):
    if who is None:
        return "out"
    if who >= NT:
        return "intercepted"
    return "complete" if recv is None or who == recv else "teammate"


def _reach_time(p, v, q, vmax=3.0, amax=3.0):
    """the platform's limits (bodies/ssl_robot: 3 m/s, 3 m/s^2): bang-bang time from (p, v) to stop at q (upper bound
    of arriving: braking included), a property of the robot, not of the player."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return 0.0
    u = (v[0] * dx + v[1] * dy) / d
    t0 = 0.0
    if u < 0:
        t0 = -u / amax
        d += u * u / (2 * amax)
        u = 0.0
    u = min(u, vmax)
    # accelerate from u to the peak and brake to 0 within d
    vp2 = (2 * amax * d + u * u) / 2
    vp = min(vmax, math.sqrt(max(vp2, 0.0)))
    da = (vp * vp - u * u) / (2 * amax)
    db = vp * vp / (2 * amax)
    cruise = max(0.0, d - da - db) / vp if vp > 0 else 0.0
    return t0 + (vp - u) / amax + vp / amax + cruise


# ------------------------------------------------------------------------------------------------------------ metrics
def _med(x):
    x = [v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(np.median(x)) if x else float("nan")


def metric_values(us, claims, seat="A", match_minutes=None) -> dict:
    """the raw per-match value of every candidate metric (NaN when undefined, e.g. no passes)."""
    C = [c for c in claims if c["seat"] == seat]
    meet = [c for c in C if c["quantity"] == "meet"]
    passes = [c for c in C if c["quantity"] == "pass"]
    out = {}
    # A1: command-to-command jitter of the implied meeting point within one approach (successive claims <= 0.25 s apart)
    by = {}
    for c in meet:
        by.setdefault(c["unit"], []).append(c)
    dif, dif_static, jit2, bias2 = [], [], [], []
    for u, cs in by.items():
        cs.sort(key=lambda c: c["k_cmd"])
        # the offset across the robot's target heading: perception error moves it, a carrot target on the way to the
        # ball (a speed cap) or a mode switch along the approach line does not
        e = np.array([c["lat"] for c in cs])
        for a, b in zip(cs[:-1], cs[1:]):
            if 0 < b["k_cmd"] - a["k_cmd"] <= 25:
                dd = abs(b["lat"] - a["lat"])
                dif.append(dd)
                if a["speed"] < 0.1 and b["speed"] < 0.1:
                    dif_static.append(dd)
        if len(cs) >= 3:
            mu = float(e.mean())
            jit2.append(float(((e - mu) ** 2).mean()))
            bias2.append(mu * mu)
    out["a1_jitter"] = _med(dif) * 100.0 if dif else float("nan")                    # cm
    out["a1_jitter_static"] = _med(dif_static) * 100.0 if dif_static else float("nan")
    # a still ball driven into (the target's dribbler point within 8 cm along the heading of the ball: not a carrot or
    # a lining-up spot): how far across the heading the commands put it, i.e. where the player believes the ball is
    stat = [abs(c["lat"]) for c in meet if c["speed"] < 0.1 and abs(c.get("along", 1.0)) < 0.08]
    out["a1_static_bias"] = _med(stat) * 100.0 if len(stat) >= 5 else float("nan")             # cm across the heading
    out["a1_jitter_share"] = (math.sqrt(np.mean(jit2)) / math.sqrt(np.mean(jit2) + np.mean(bias2))) if jit2 else float("nan")
    # A4: when the true ball is nearest to the implied point of a close drive-in (robot within 0.6 m, ball 0.3-3 m/s)
    close = [c["err_time"] for c in meet if c["dist"] < 0.6 and 0.3 < c["speed"] < 3.0]
    out["a4_time_offset"] = _med(close) * 1000.0 if close else float("nan")           # ms
    bear = [c for c in C if c["quantity"] == "bearing"]
    out["a4_bearing_lag"] = _med([c["err_time"] for c in bear]) * 1000.0 if len(bear) >= 20 else float("nan")   # ms
    # the same with a constant angular bias allowed (eps = tau * omega + b, least squares): a calibration bias then
    # goes into b, not into the time offset
    if len(bear) >= 20:
        om_ = np.array([c["omega"] for c in bear]); ep_ = np.array([c["err_space"] for c in bear])
        vo = float(((om_ - om_.mean()) ** 2).mean())
        out["a4_bearing_slope"] = (float(((om_ - om_.mean()) * (ep_ - ep_.mean())).mean()) / vo * 1000.0
                                   if vo > 1e-9 else float("nan"))                                    # ms
    else:
        out["a4_bearing_slope"] = float("nan")
    out["a1_bearing_jitter"] = (float(np.percentile([c["err_space"] for c in bear], 75) -
                                      np.percentile([c["err_space"] for c in bear], 25)) * 1000.0
                                if len(bear) >= 20 else float("nan"))                                   # mrad IQR
    # A2: the pass's true speed at the receiver's target; the feasibility margin of meeting a moving ball
    out["a2_pass_pace"] = _med([c["speed"] for c in passes]) if passes else float("nan")
    out["a2_pass_reach"] = _med([c["reach"] for c in passes]) if passes else float("nan")
    mv = [c["margin"] for c in meet if c["speed"] > 0.8 and c["dist"] > 0.6]
    out["a2_feasible_margin"] = _med(mv) if mv else float("nan")
    # A4 / B3: the pass's miss at the receiver's target
    out["b3_pass_miss"] = _med([c["err_space"] for c in passes]) * 100.0 if passes else float("nan")
    out["a4_aim_error"] = out["b3_pass_miss"]
    shots = [c for c in C if c["quantity"] == "shot"]
    out["a4_shot_miss"] = _med([c["err_space"] for c in shots]) * 100.0 if shots else float("nan")   # cm off centre
    # B2
    ph = [u for u in us if u["kind"] == "phase"]
    mn = sum(u["mark_n"] for u in ph)
    out["b2_marking"] = sum(u["marked"] for u in ph) / mn if mn else float("nan")
    out["b2_pass_lane"] = _med([c["lane"] for c in passes]) if passes else float("nan")
    out["b2_intercepted"] = (sum(1 for c in passes if c["outcome"] == "intercepted") / len(passes)) if passes else float("nan")
    # B3
    mins = match_minutes or max(1e-9, sum(u["n"] for u in ph) * 0.1 / 60.0)
    out["b3_passes"] = len(passes) / mins
    out["b3_pass_completion"] = (sum(1 for c in passes if c["outcome"] == "complete") / len(passes)) if passes else float("nan")
    n = sum(u["n"] for u in ph)
    out["b3_swarm"] = sum(u["swarm"] for u in ph) / n if n else float("nan")
    out["b3_getters"] = sum(u["getters"] for u in ph) / n if n else float("nan")
    out["b3_spread"] = sum(u["spread"] for u in ph) / n if n else float("nan")
    nt = sum(u["n"] for u in ph if u["possession"] == "them")
    out["b3_behind_ball"] = sum(u["behind"] for u in ph if u["possession"] == "them") / nt if nt else float("nan")
    rk = [c["lane_rank"] for c in passes if c.get("lane_rank") is not None]
    out["b2_lane_rank"] = float(np.mean(rk)) if rk else float("nan")
    co = [c for c in passes if c.get("receiver_facing") is not None and c["receiver_facing"] < 0.5]
    # deliberate passes only (the receiver set up facing the kick): the choice among teammates against the opponents
    rkc = [c["lane_rank"] for c in co if c.get("lane_rank") is not None]
    out["b2_lane_rank_set"] = float(np.mean(rkc)) if rkc else float("nan")
    out["b2_intercepted_set"] = (sum(1 for c in co if c["outcome"] == "intercepted") / len(co)) if co else float("nan")
    out["b3_coord_passes"] = len(co) / mins
    out["b3_coord_share"] = len(co) / len(passes) if passes else float("nan")
    out["b3_pairs"] = len({(c["robot"], c["receiver"]) for c in passes if c["outcome"] == "complete"})
    out["_n_meet"], out["_n_pass"], out["_n_units_appr"] = len(meet), len(passes), len(by)
    return out


def _plain(x):
    """numpy scalars -> python numbers (JSON)."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def team_seats(rep) -> list:
    """the seats that command a whole team (formats match, duel); the team format (one robot per seat) is not
    covered (out of scope of DIAG: frozen formats only)."""
    return [x for x in rep["seats"] if len(x) == 1 and x in TEAM_OF_SEAT]


def _analyse(rep):
    """units and claims of every team seat, computed once per rep (one replay)."""
    if "_ssl_diag" not in rep:
        tr = trace(rep, cache=bool(rep.get("_ssl_cache")))
        us_all, cl_all = [], []
        for seat in team_seats(rep):
            us = _units_seat(rep, seat, tr)
            claims, us = _implied_seat(rep, us, seat, tr)
            us_all += us
            cl_all += claims
        rep["_ssl_diag"] = (_plain(sorted(us_all, key=lambda u: (u["k0"], u["seat"]))), _plain(cl_all))
    return rep["_ssl_diag"]


def units(rep) -> list:
    """the shared interface: decision units (approach, kick, phase) of every team seat."""
    return list(_analyse(rep)[0])


def implied(rep, units) -> list:
    """the shared interface: the claims read from the commands (meet, pass, shot)."""
    return list(_analyse(rep)[1])


def metrics(units, claims) -> dict:
    """the shared interface: per seat {metric_id: {"value", "capability", "status"}}; `raw` keeps the counts."""
    out = {}
    for seat in sorted({u["seat"] for u in units} | {c["seat"] for c in claims}):
        vals = metric_values([u for u in units if u["seat"] == seat], claims, seat)
        out[seat] = {k: {"value": (None if isinstance(v, float) and math.isnan(v) else v), "capability": CAPABILITY[k],
                         "status": STATUS.get(k, "unvalidated")}
                     for k, v in vals.items() if k in CAPABILITY}
    return out


def run(run_dir, out_dir=None, cache=False) -> dict:
    """units, claims and metrics of one run -> OUT/units.jsonl.gz, claims.jsonl.gz, metrics.json (+ raw values)."""
    rep = load(run_dir)
    rep["_ssl_cache"] = cache
    us, claims = units(rep), implied(rep, None)
    raw = {seat: metric_values([u for u in us if u["seat"] == seat], claims, seat) for seat in team_seats(rep)}
    od = Path(out_dir or run_dir)
    od.mkdir(parents=True, exist_ok=True)
    with gzip.open(od / "claims.jsonl.gz", "wt") as f:
        for c in claims:
            f.write(json.dumps(c) + "\n")
    with gzip.open(od / "units.jsonl.gz", "wt") as f:
        for u in us:
            f.write(json.dumps(u, default=float) + "\n")
    (od / "metrics.json").write_text(json.dumps({"metrics": metrics(us, claims), "raw": raw}, default=float))
    return raw


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out")
    ap.add_argument("--cache", action="store_true")
    a = ap.parse_args()
    print(json.dumps(run(a.run_dir, a.out, a.cache), default=float))
