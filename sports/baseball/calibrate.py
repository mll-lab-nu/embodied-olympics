"""Calibrating the platform's skills in the world (a developer's tool; the match never runs it).

    python3 calibrate.py swing HEIGHT Y [GENERATIONS] [WORKERS] [START.json]  # a swing into swings.json
    python3 calibrate.py swing-legs H Y GENERATIONS WORKERS OUT.json [SEED] [MAX_S]  # swings.json's swing searched
                                                                   # again with the legs moving (Swing.legs) -> OUT
    python3 calibrate.py swings-merge [--fresh] OUT.json ...       # those into swings.json (each kept: ok; --fresh:
                                                                   # its entry made anew, any taken)
    python3 calibrate.py throw-base hand [GENERATIONS] [WORKERS]   # the throw's base motion (throws.json)
    python3 calibrate.py throws hand|fielder [WORKERS]             # its grid (the pitcher's, a fielder's)
    python3 calibrate.py throws-grid hand PART PARTS WORKERS OUT   # a part of its grid (an array's job)
    python3 calibrate.py grid-merge hand OUT ...                   # the parts as its table's cells
    python3 calibrate.py throws-part hand PART PARTS WORKERS OUT   # a part of its refined grid (REFINE: an array job)
    python3 calibrate.py throws-merge hand OUT ...                 # the parts into its table
    python3 calibrate.py throws-zone hand PART PARTS WORKERS OUT   # a part of its grid refined about the zone
                                                                   # (zone_grid: an array job; merged by throws-merge)
    python3 calibrate.py throws-update hand MODE CHECK.json ...    # its cells replaced by throws-check's runs (MODE:
                                                                   # its seeds, e.g. 1+2+3+4: their mean)
    python3 calibrate.py swings-check [WORKERS] [MODES]            # swings.json's swings run again in today's world
                                                                   # (MODES: platform,exact,SEED...: the batter's)
    python3 calibrate.py swings-valid [WORKERS]                    # the blends' validity map (swings.json "valid")
    python3 calibrate.py throws-check hand PART PARTS WORKERS OUT [MODES] [CELLS.json]  # a part of throws.json's
                                                                   # cells run again (an array; MODES: platform,
                                                                   # exact,SEED...; CELLS: their indices)
    python3 calibrate.py throws-stand hand PART PARTS WORKERS OUT MODE  # a part of its cells thrown for real (the
                                                                   # ball let go: STAND_AT of its releases; an array)
    python3 calibrate.py stand-drop hand MODE STAND.json ...       # the cells that fell or broke a limit so dropped
    python3 calibrate.py stand-aim hand MODE STAND.json ...        # its cells moved onto their real throws' crossings
                                                                   # (MODE: the table's world; after stand-drop)
    python3 calibrate.py reference [WORKERS] [--rebase] [--pitch]  # the open reference's tables (tables.json.gz;
                                                                   # --rebase: on throws.json's base motion;
                                                                   # --pitch: the pitch's cells only)
    python3 calibrate.py bail                                      # the batter's bail (bail.json; the open
                                                                   # reference's tables' "bail")
    python3 calibrate.py settled                                   # robots.SETTLED: the placed stances' state
                                                                   # (at 2 ms: the pitcher's, robots.SETTLED_2MS)
    python3 calibrate.py quick [WORKERS] [LEGS]                    # the quick throw's releases (throws_quick.json;
                                                                   # LEGS: runner,falcon)
    python3 calibrate.py quick-stand [WORKERS] [LEGS] [COUNT]      # the quick throw let go for real at COUNT of its
                                                                   # safe rows from every stance (falls, power)
    python3 calibrate.py hop [WORKERS]                             # the turf's bounce fitted (throws_quick.json)
    python3 calibrate.py catcher [WORKERS] [sweep|envelope|table]  # the scripted catcher's data (catcher.npz:
                                                                   # catching.py; the sweep after swings.json changes)
    python3 calibrate.py catcher-table PART PARTS WORKERS OUT      # a part of its IK table (an array's job)
    python3 calibrate.py catcher-merge OUT ...                     # the parts into catcher.npz

A swing: the batter alone in the world (World(1)) in the box, at its load (robots.READY), then rows of the waist and
the arms lowered exactly as the high level lowers them (Players.lower) and run by the arbiter. For the waist's yaw and
pitch and the left (knob) arm's 7 joints: from the load through the contact pose (poses.contact: the bat square at
HEIGHT, plus an offset) at a velocity to a follow-through at rest, two quintic segments; the right hand follows on the
handle (position IK on the planner's model, robots.arm_model_xml). Optimised by CMA-ES for the sweet spot's speed at
its contact (its fastest while a ball met there goes fair: the bat within SQUARE of square, at HEIGHT, over or in
front of the plate, at most CONTACT_MAX after the swing starts, its path rising CLIMB; a search from a stored swing
also keeps its contact's time), within the limits (penalised beyond): every self-collision pair below 20 N (10 ms
mean) and 2 cm deep, the robot standing to 2.5 s after (its legs handed back meanwhile; the pelvis above SWING_STAND,
turned at most SWING_TURN, still at the end: SETTLED_TURN), the hands on the bat within 2 cm, the joints within their
speed limits, the robot's power within the cap less a margin (POWER_CAL: the world's meter) as the
platform swings it and as the reference re-runs it (open control: _ref_run). The saved swing is slowed until it keeps
every limit (within_limits).

The legs may drive a swing too (swing-legs: LEG_BOX's 12 more parameters; without them the legs are held): the
pelvis turned towards the pitcher, shifted towards it and dropped (two quintic segments as the arms', reaching their
drive pose LEG_LEAD before the arms' contact pose; back square over the feet LEG_BACK_S after the
follow-through), and the front (left) foot's stride (lifted, set down towards the
pitcher), the legs' angles solved from them with the feet where they stand (LegIK: each leg's 6 joints for its
foot's position and orientation), as offsets from the stance as held (batting.commands: within the joints' ranges,
their speeds fed forward). The waist's yaw at the contact pose turns back as far as the pelvis has turned then (the
bat square as the arms alone swing it). Also within the limits then: the legs' joints within their speed limits,
no fall by the world's rule (World.fallen: the pelvis low or tilted, or weight on a part other than the feet and the
glove) to POST after the rows, both feet in the batter's box up to the contact (OBR 6.03(a)(1): a foot entirely
outside it is out; BOX_RECT, the lines' middles: a sole sphere inside).

A throw (the hand's: the pitch and a fielder's throw): see ThrowBase (its base motion) and calibrate_throws (its
grid).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import mujoco
import numpy as np

import batting
import field as F
import robots as R
import simplify
import throwing
from fielding import minjerk, quintic
from g1team import lead_in
from bodies.unitree_g1.body import quat_z
from world import DT, HOLD, SUB, World


def ksteps(seconds: float) -> int:
    """Control steps of `seconds` (RCB_BB_CTRL_MS: the constants below are times at the 10 ms step)."""
    return int(round(seconds / DT))



PJ = [0, 2, 3, 4, 5, 6, 7, 8, 9]                # the swing's own columns (of the 17): waist yaw, pitch, left arm
RJ = list(range(10, 17))                        # the right arm: on the handle
FORCE_N, DEPTH_M, GRIP_M = 20.0, 0.02, 0.02     # the hard limits
STAND_MIN = 0.55                                # m: the pelvis stays above this through a swing or a throw
CONTACT_MAX = 0.45                              # s: a swing's start to its contact at most (a pitch's flight is short)
SWING_Y_TOL = float(os.environ.get("SWING_Y_TOL") or 0.03)   # m: its sweet spot this near the target's y at the
                                                # contact unpenalised (0.01: the zone's edges re-searched at 20 ms, task 46)
CLIMB = (-5.0, 25.0)                            # deg: the sweet spot's path at the contact (level to an uppercut: a
                                                # bat coming down drives the ball into the ground)
SQUARE = 15.0                                   # deg: the bat's heading at the contact from square (the world's -y):
                                                # the ball leaves along the bat's normal, so up to this from centre
THROW_POST = ksteps(5.0)                         # control steps (5 s) standing after a throw's rows (its legs handed back:
                                                # a fall up to 3 s later counts)
POST = ksteps(2.5)                               # control steps (2.5 s) standing after the swing's rows (before them:
                                                # World.stand_ready)
SETTLE = ksteps(1.0)                             # control steps (1 s) a thrower stands after its walk
WALKED = ksteps(3.5)                             # control steps (3.5 s) for a thrower's turn in place and its stop (SIDES)
KEEP_SPREAD = (0.4, 4.0, 4.0)                   # m/s, deg, deg: a release's speed, elevation and azimuth agreeing
                                                # this well in every stance (Thrower)
SWING_STAND, SWING_TURN = 0.62, 60.0            # m, deg: through a swing and POST after, the pelvis above this and
                                                # turned at most this (a batter's hips turn through the swing)
SPEED_KEEP = 0.97                               # a swing's search keeps its joints this far within their speed
                                                # limits (an optimum grazing them, slowed to keep them, may turn
                                                # the batter over: the low inside swing)
POWER_KEEP = 0.95                               # and its power this far within the cap (power_pen): an optimum
                                                # grazing it, run again elsewhere, may go over
SETTLED_TURN, SETTLED = 5.0, ksteps(0.5)         # deg, steps (0.5 s): and turning at most this over POST's last steps: still
STAND = F.BATTER_SPOT                                # the batter's place in the box
LEG_BOX = np.array([                            # a swing's legs' parameters (Swing.legs): from, to
    (-0.3, 1.0),                                # rad: the pelvis turned towards the pitcher at the legs' drive pose
    (-2.0, 12.0),                               # rad/s: its turn's rate there
    (-0.3, 1.0),                                # rad: turned at the follow-through (at rest)
    (-0.10, 0.15),                              # m: the pelvis shifted towards the pitcher at the drive pose
    (-1.0, 1.5),                                # m/s: its shift's rate there
    (-0.10, 0.15),                              # m: shifted at the follow-through
    (-0.02, 0.06),                              # m: the pelvis dropped at the drive pose (at rest there)
    (-0.02, 0.06),                              # m: dropped at the follow-through
    (0.0, 0.15),                                # s: LEG_LEAD, the drive pose this long before the arms' contact pose
    (0.0, 0.20),                                # m: the front (left) foot's stride towards the pitcher
    (0.0, 0.05),                                # m: its lift on the way
    (0.05, 0.35),                               # s: the stride's time from the swing's start (minimum jerk)
])
LEG_ZERO = np.array([0.0] * 11 + [0.2])         # the legs held: no turn, shift, drop or stride
LEG_BACK_S = 0.5                                # s: after the follow-through the pelvis back square over the feet
                                                # (minimum jerk; the arms held) before the walker takes the legs
BOX_RECT = (F.BOX_X[0], F.BOX_X[1], F.BOX_IN, F.BOX_OUT)   # m: x from, to, y from, to (the batter's box's lines)
BAIL_BACK, BAIL_DOWN, BAIL_S = 0.05, 0.09, 0.3  # m, m, s: the batter's bail (bail): its pelvis back from the plate
                                                # and down over this (minimum jerk), the feet where they stand (0.07
                                                # back fell in 5 of 8 runs; rising instead of dropping fell in all 4)
BAIL_LEAN, BAIL_HOLD = 0.3, 0.8                 # rad, s: the waist pitched forward with it (the balance), then held
BAIL_M, BAIL_BY = 0.1, 0.4                      # m, s: the trunk at least this far from where it stood by then
BAIL_POST = ksteps(2.5)                          # control steps (2.5 s) watched from the bail's first row (a fall counts)
FALL_PEN, BOX_PEN = 20.0, 500.0                 # a fall's penalty; a foot outside the box's, per m


def metered(w: World, i: int, pw) -> list:
    """pw (robot i's power so far, W: the meter's peak 10 ms mean, its largest 1 s mean) with w's last control step."""
    return [max(pw[0], float(w.power[i])), max(pw[1], float(w.power_1s()[i]))]


POWER_CAL = (R.POWER_PEAK_W - 200.0, R.POWER_SUSTAINED_W - 100.0)   # W: a calibrated motion's power at most this
                                                # (the peak control step's, the largest 1 s mean): the cap less a
                                                # margin, over the cap a foul (g1-11; the coordinator, 2026-11-01)


def power_pen(pw, keep: float = 1.0) -> float:
    """Power pw (metered) beyond `keep` of the calibration's cap (POWER_CAL) as a limit's penalty: 0 within it."""
    return max(0.0, pw[0] - keep * POWER_CAL[0]) / 100.0 + max(0.0, pw[1] - keep * POWER_CAL[1]) / 50.0


def platform_world(n: int) -> World:
    """A world of n robots as the scripted team has them (the platform's skills' user): the plain arbiter with the
    platform's runner on the legs (scripted.runner_legs, level 3's caps; standing, every level's runner is the same)."""
    import scripted
    w = World(n)
    for i in range(n):
        w.set_control(i, False, scripted.runner_legs(scripted.TOOLS_RUNNER))
    return w


def peer_world(n: int, seed, robots=(R.PITCHER,)) -> World:
    """platform_world with `robots` as a peer level's in a match (scripted.PeerTeam, match.hand_over): on the
    OpenArbiter (capped gains, feed-forward) with the platform's runner on the legs, placed held as the platform's
    (plain_hold); their joint sensing (bodies/sensing.py, #416) seeded `seed` (a stream per robot), or "exact" (the
    sensing off: the simulator's state)."""
    import scripted
    w = platform_world(n)
    w.team.sense_seed = 0 if seed == "exact" else int(seed)
    for i in robots:
        w.set_control(i, True, scripted.runner_legs(scripted.TOOLS_RUNNER), plain_hold=True)
        if seed == "exact":
            w.team.arbs[i].sense = None
    return w


QUICK_STANCES = [dict(settle=ksteps(0.4 + 0.07 * k), at=(2.0 + 0.11 * (k % 4), 0.07 * (k % 3) - 0.07), yaw=0.1 * ((k % 5) - 2),
                      move=None if k % 4 == 0 else ((0.3, 0.6, 0.0, 0.45)[k % 4] * (1 if k % 3 else -0.5),
                                                    (0.0, 0.3, -0.3, 0.0)[(k // 4) % 4],
                                                    (0.0, 0.0, 0.8, -0.8)[(k + 1) % 4] * (k % 2),
                                                    ksteps(0.5 + 0.1 * (k % 4)), ksteps(0.4 + 0.1 * (k % 3))))
                 for k in range(16)]            # a fielder after moving to a ball (still, runs, shuffles, turns, then
                                                # stopped: the throw study's 16 unseen stances, final.py STANCES16_F)
QUICK_POST = ksteps(3.0)                         # control steps (3 s) standing after the quick throw's rows (a fall counts)
QUICK_LAST = 800                                # physics steps from the motion's row 0: past its last release
QUICK_TURN = ksteps(0.6)                         # control steps (0.6 s) of the body's turn recorded from the aim on (its
                                                # median: throwing.QuickThrow's tracking)


def _tn(n: int) -> int:
    """The world's physics steps as a table's (throwing.SUB per control step: 1 ms; RCB_BB_PHYS_MS, simplify.py: at
    2 ms every other one)."""
    return n if SUB == throwing.SUB else int(round(n * throwing.SUB / SUB))


def _wn(n: int) -> int:
    """A table's physics steps (throwing.SUB per control step) as the world's (b9.phys_steps)."""
    return n if SUB == throwing.SUB else int(round(n * SUB / throwing.SUB))


def quick_run(args) -> dict:
    """The quick throw (throwing.quick_command, its closed-loop aim as a match's: QuickThrow.step) by a fielder on
    `legs` ("runner": a peer level's, on the open-control arbiter placed held, level 3's caps; "falcon": an open
    robot with no runner, a player's, which has no walking policy since UPDATE v0.1: no match robot throws so) in
    stance k (QUICK_STANCES), the
    ball in its glove held through the motion: per physics step from the motion's row 0 the held ball's state (n,
    speed, elevation, azimuth from the heading at the command (deg), x, y, z from the pelvis then (its frame), the
    glove's load (its GLOVE_WINDOW mean, N), the spin (rad/s, that frame)), the step the hold was lost, a fall, power.
    args (legs, k, n): the ball let go at physics step n as a match's quick throw (QuickThrow's "open": quick-stand)."""
    import hands as H
    import scripted
    legs, k, *let_go = args
    s = QUICK_STANCES[k]
    w, i = World(2, looks=False), R.PITCHER
    w.set_control(i, True, scripted.runner_legs(scripted.TOOLS_RUNNER) if legs == "runner" else None,
                  plain_hold=legs == "runner")             # (a peer's robot: match.hand_over)
    w.place(R.BATTER, -8.0, 8.0, 0.0)
    w.place(i, s["at"][0], s["at"][1], s["yaw"], upper=R.READY[R.PITCHER], stand=False)
    w.settle()
    w.hands.give(i, "glove")
    for _ in range(s["settle"]):
        w.step()
    if s["move"] is not None:
        vx, vy, wz, steps, stop = s["move"]
        w.command(i, {"type": "joints", "walk": [vx, vy, wz]}, w.team.k)
        for _ in range(int(steps)):
            w.step()
        w.command(i, {"type": "joints", "walk": [0.0, 0.0, 0.0]}, w.team.k)
        for _ in range(int(stop)):
            w.step()
    team, d = w.team, w.data
    arb = team.arbs[i]
    cmd, lead = throwing.quick_command(arb, arb.target()[12:29])
    turn = ((throwing.QUICK or {}).get("releases") or {}).get(legs, {}).get("turn")
    qt = throwing.QuickThrow("pitcher", cmd, team.k, lead, let_go[0] if let_go else QUICK_LAST, team.heading(i), None,
                             None, None, turn,
                             throwing.TRACK)              # the aim as a match's (tracked with the last calibration's
    yaw0, p0 = team.heading(i), np.asarray(team.pos(i), float)   # turn) through the releases' window
    c, sn = math.cos(yaw0), math.sin(yaw0)
    first = {key: v for key, v in qt.first.items() if key != "open" or let_go}
    why = w.command(i, first, team.k)
    if why:
        return {"why": why}
    n0 = w.step_n + lead * SUB
    samples, lost, win, pw, fell = [], [None], [], [0.0, 0.0], False

    def probe(n):
        if w.hands.holder != (i, "glove"):
            if lost[0] is None:
                lost[0] = _tn(n - n0)
            return
        win.append(float(np.linalg.norm(w.hands._held_force())))
        v = w.ball_vel()
        sp = float(np.linalg.norm(v))
        if sp > 2.0 and w.hands.settle is None:
            b, sw = w.ball_pos(), w.ball_spin()
            fx, fy = b[0] - p0[0], b[1] - p0[1]
            samples.append([_tn(n - n0), sp, math.degrees(math.asin(np.clip(v[2] / sp, -1, 1))),
                            (math.degrees(math.atan2(v[1], v[0]) - yaw0) + 180) % 360 - 180, c * fx + sn * fy,
                            -sn * fx + c * fy, float(b[2]), sum(win[-H.GLOVE_WINDOW:]) / len(win[-H.GLOVE_WINDOW:]),
                            c * sw[0] + sn * sw[1], -sn * sw[0] + c * sw[1], float(sw[2])])
    turn = []
    for kk in range(len(cmd["q"]) + QUICK_POST):
        if team.k > qt.k:
            aim = qt.step(team.k, team.heading(i))
            if aim is not None:
                w.command(i, aim, team.k)
        if team.k >= qt.aim_k and len(turn) < QUICK_TURN:
            turn.append(math.degrees((team.heading(i) - qt.aimed[0] + math.pi) % (2 * math.pi) - math.pi))
        ev = w.step(probe)
        pw = metered(w, i, pw)
        fell = fell or any(e["ev"] == "fall" and e["robot"] == i for e in ev)
    return {"legs": legs, "stance": k, "samples": samples, "lost": lost[0], "fell": fell, "power_w": pw, "turn": turn,
            "turned": math.degrees((team.heading(i) - yaw0 + math.pi) % (2 * math.pi) - math.pi)}


def quick_table(runs: list) -> dict:
    """The quick throw's releases on one legs' runs (quick_run): per physics step n the share of the stances holding
    the ball safely then (the glove's load within hands.SLIP_N, HOLD_MARGIN before the hold was lost, the robot not
    fallen), the medians of their states and the spread (sigma) of elevation, azimuth and (relative) speed."""
    import hands as H
    per = []
    for r in runs:
        S = np.asarray(r["samples"], float).reshape(-1, 11)
        lost = r["lost"] if r["lost"] is not None else 10 ** 9
        ok = (S[:, 7] <= H.SLIP_N) & (S[:, 0] <= lost - throwing.HOLD_MARGIN) & (not r["fell"])
        per.append({int(x[0]): x for x in S[ok]})
    ns = sorted(set().union(*per))
    out = {k: [] for k in ("n", "share", "speed", "el", "az", "x", "y", "z", "spin", "sig_el", "sig_az", "sig_v")}
    for n in ns:
        A = np.array([p[n] for p in per if n in p])
        out["n"].append(n)
        out["share"].append(round(len(A) / len(per), 4))
        for key, col in (("speed", 1), ("el", 2), ("az", 3), ("x", 4), ("y", 5), ("z", 6)):
            out[key].append(round(float(np.median(A[:, col])), 5))
        out["spin"].append([round(float(v), 4) for v in np.median(A[:, 8:11], axis=0)])
        out["sig_el"].append(round(float(np.std(A[:, 2])), 4))
        out["sig_az"].append(round(float(np.std(A[:, 3])), 4))
        out["sig_v"].append(round(float(np.std(A[:, 1]) / np.mean(A[:, 1])), 5))
    T = np.array([r["turn"] for r in runs], float)
    out["turn"] = [round(float(x), 3) for x in np.median(T, axis=0)]      # deg from the aim on, per control step
    out["stances"] = {"n": len(runs), "falls": sum(bool(r["fell"]) for r in runs),
                      "peak_w": round(max(r["power_w"][0] for r in runs), 1),
                      "sustained_w": round(max(r["power_w"][1] for r in runs), 1)}
    return out


def quick_stand(workers: int, legs: str = "runner", count: int = 5):
    """The quick throw let go for real (quick_run's n) at `count` physics steps spread over legs' safe rows
    (throws_quick.json, share at least throwing.QUICK_SHARE), from every stance of QUICK_STANCES: per step the stances
    that fell or broke the power cap (the rows were measured with the ball held through)."""
    import multiprocessing as mp
    T = throwing.QUICK["releases"][legs]
    ns = [n for n, sh in zip(T["n"], T["share"]) if sh >= throwing.QUICK_SHARE]
    pick = sorted({ns[int(round(q * (len(ns) - 1)))] for q in np.linspace(0.0, 1.0, count)}) if ns else []
    jobs = [(legs, k, n) for n in pick for k in range(len(QUICK_STANCES))]
    with mp.get_context("fork").Pool(workers, maxtasksperchild=4) as pool:
        runs = pool.map(quick_run, jobs)
    for n in pick:
        got = [r for (_, _, m), r in zip(jobs, runs) if m == n]
        print(legs, "let go at", n, "stances", len(got), "let go there", sum(abs((r.get("lost") or -9) - n) <= 1
                                                                            for r in got),
              "fell", [r.get("stance") for r in got if r.get("fell")],
              "power over", [r.get("stance") for r in got if power_pen(r.get("power_w", [0, 0])) > 0],
              "refused", [r["why"] for r in got if "why" in r][:2], flush=True)
    return runs


def quick_releases(workers: int, legs=("runner", "falcon")):
    """throws_quick.json's "releases" (python3 calibrate.py quick [WORKERS]): the quick throw run from every stance of
    QUICK_STANCES on each legs (quick_run), tabled (quick_table)."""
    import multiprocessing as mp
    jobs = [(lg, k) for lg in legs for k in range(len(QUICK_STANCES))]
    with mp.get_context("fork").Pool(workers) as pool:
        runs = pool.map(quick_run, jobs)
    bad = [r for r in runs if "why" in r]
    if bad:
        raise SystemExit(f"refused: {bad[0]['why']}")
    with open(throwing.QUICK_PATH) as f:
        Q = json.load(f)
    Q.setdefault("releases", {}).update({lg: quick_table([r for r in runs if r["legs"] == lg]) for lg in legs})
    with open(throwing.QUICK_PATH, "w") as f:
        json.dump(Q, f, separators=(",", ":"))
    for lg in legs:
        T = Q["releases"][lg]
        best = max(range(len(T["n"])), key=lambda j: (T["share"][j] >= throwing.QUICK_SHARE, T["speed"][j]),
                   default=None)
        print(lg, T["stances"], "safe rows", sum(x >= throwing.QUICK_SHARE for x in T["share"]),
              None if best is None else {k: T[k][best] for k in ("n", "speed", "el", "az", "sig_el", "sig_az")})


def hop_flight(args) -> list | None:
    """A ball thrown along +x from 0.9 m high at (speed, elevation deg, backspin, side spin rad/s) in the world (two
    robots parked far away): its first bounce on the turf, (vh, vz, spin about the throw's left axis) 3 ms before its
    first ground contact and 3 ms after it leaves the ground, or None."""
    import ball as BL
    speed, el, back, side = args
    w = World(2, looks=False)
    w.place(R.BATTER, -20.0, 15.0, 0.0)
    w.place(R.PITCHER, -20.0, -15.0, 0.0)
    w.settle()
    e = math.radians(el)
    w.put_ball((0.0, 0.0, 0.9), (speed * math.cos(e), 0.0, speed * math.sin(e)), (0.0, -back, side))
    P, V, S = [], [], []
    for _ in range(300):
        w.step(lambda n: (P.append(w.ball_pos()[2]), V.append(w.ball_vel()), S.append(w.ball_spin())))
    on = np.asarray(P) <= BL.RADIUS + 0.002
    i = int(np.argmax(on))
    if not on[i] or i < 3:
        return None
    j = i + int(np.argmax(~on[i:]))
    if j + 3 >= len(P) or V[j + 3][2] <= 0.3:
        return None
    a, b = V[i - 3], V[j + 3]
    return [math.hypot(a[0], a[1]), a[2], S[i - 3][1], math.hypot(b[0], b[1]), b[2], S[j + 3][1]]


def hop_fit(workers: int):
    """throws_quick.json's "hop" (python3 calibrate.py hop [WORKERS]): the turf's bounce (hop_flight) at the quick
    throw's speeds, elevations and spins, fitted as a linear map (vh, vz, spin, 1) -> (vh', vz', spin')
    (throwing.HOP_FIT)."""
    import multiprocessing as mp
    grid = [(sp, el, back, side) for sp in (8.0, 9.5, 11.0) for el in (10.0, 20.0, 30.0, 40.0, 48.0)
            for back, side in ((0.0, 0.0), (18.0, 0.0), (18.0, -16.0))]
    with mp.get_context("fork").Pool(workers) as pool:
        rows = [r for r in pool.map(hop_flight, grid) if r is not None]
    A = np.asarray(rows)
    X = np.c_[A[:, :3], np.ones(len(A))]
    coef, *_ = np.linalg.lstsq(X, A[:, 3:], rcond=None)
    rms = np.sqrt(((A[:, 3:] - X @ coef) ** 2).mean(axis=0))
    with open(throwing.QUICK_PATH) as f:
        Q = json.load(f)
    Q["hop"] = {"coef": np.round(coef, 6).tolist(), "rms": np.round(rms, 4).tolist(), "n": len(A),
                "e_vz": round(float(np.median(-A[:, 4] / A[:, 1])), 4), "k_vh": round(float(np.median(A[:, 3] / A[:, 0])), 4)}
    with open(throwing.QUICK_PATH, "w") as f:
        json.dump(Q, f, separators=(",", ":"))
    print(Q["hop"])


SETTLED_HOLD_2MS = ksteps(9.0)                   # control steps (9 s) the placed robots stand for robots.SETTLED_2MS: at a
                                                # 2 ms physics step the pitcher held in its stance sways about 9 s (its
                                                # pelvis 16 mm at first, a period of about 1 s; after HOLD steps still
                                                # 1 mm/s); at 1 ms HOLD is enough (its sway then 0.06 mm)


def settled() -> dict:
    """robots.SETTLED (python3 calibrate.py settled): the batter (with its bat), the pitcher (the ball in its hand)
    and the catcher placed as at a pitch in a world of six, under open robot control and on the plain arbiter with
    the platform's runner (the scripted team's), held in their stances and standing HOLD steps in frozen time
    (World.stand_ready(settled=False)): each one's state then relative to its placement (World.state_of), rounded;
    written into robots.py. At a 2 ms physics step (RCB_BB_PHYS_MS=2): the pitcher's only, standing
    SETTLED_HOLD_2MS steps, into robots.SETTLED_2MS (the batter's and the catcher's stay the 1 ms ones: placed so,
    the batter moves 0.6 mm and is still within 0.6 s, the catcher not at all)."""
    import re
    import scripted
    two = simplify.PHYS_MS == 2
    out = {}
    for on in (True, False):
        w = World(6, looks=False)
        for i in range(6):
            w.set_control(i, on, None if on else scripted.runner_legs(scripted.TOOLS_RUNNER))
        for i in R.FIELDERS:
            w.place(i, 20.0, -8.0 + 3 * i, 0.0)
        w.place(R.BATTER, *F.BATTER_SPOT, bat=True)
        w.place(R.PITCHER, *F.MOUND)
        w.place(R.CATCHER, *F.CATCHER)
        w.settle()
        w.hands.give(R.PITCHER, "hand")
        w.stand_ready(settled=False)
        if two:
            w.stand_still(SETTLED_HOLD_2MS - HOLD)
        for i, name in ((R.BATTER, "batter"), (R.PITCHER, "pitcher"), (R.CATCHER, "catcher")):
            if not two or name == "pitcher":
                out[w.settled_key(i, name)] = {k: [round(float(x), 7) for x in v] for k, v in w.state_of(i).items()}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robots.py")
    src = open(path).read()
    body = "".join(f"    {k!r}: {v!r},\n" for k, v in out.items())
    lines = []
    for line in body.splitlines():                     # wrapped at 120
        while len(line) > 120:
            cut = line.rindex(", ", 0, 119) + 1
            lines.append(line[:cut])
            line = "        " + line[cut + 1:]
        lines.append(line)
    name = "SETTLED_2MS" if two else "SETTLED"
    new = f"{name}: dict = {{\n" + "\n".join(lines) + "\n}"
    src, n = re.subn(rf"\b{name}: dict = \{{.*?\n\}}|\b{name}: dict = \{{\}}", lambda _: new, src, count=1,
                     flags=re.S)
    assert n == 1, f"robots.py: no {name}"
    open(path, "w").write(src)
    print(f"robots.{name}:", {k: {f: (round(v["pos"][0], 4), round(v["pos"][1], 4), round(v["pos"][2], 4))
                                  for f in ("pos",)} for k, v in out.items()})
    return out


class Planner:
    """The planner's model of the batter (pelvis fixed upright, bat rigid in the left hand): forward kinematics of the
    17 upper joints, position IK of the right palm onto the handle."""

    def __init__(self):
        self.m = mujoco.MjModel.from_xml_string(R.arm_model_xml(R.BATTER))
        self.d = mujoco.MjData(self.m)
        names = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(self.m.njnt)]
        cols = R.JOINTS[12:29]
        self.qa = np.array([self.m.jnt_qposadr[names.index(n)] for n in cols])
        self.va = np.array([self.m.jnt_dofadr[names.index(n)] for n in cols])
        self.lo, self.hi = self.m.jnt_range[[names.index(n) for n in cols]].T
        self.palm, self.grip = self.m.site("right_palm").id, self.m.site("bat_rgrip").id
        self.jp = np.zeros((3, self.m.nv))

    def set(self, q):
        self.d.qpos[self.qa] = q
        mujoco.mj_kinematics(self.m, self.d)

    def right_on_handle(self, q, iters=6) -> np.ndarray:
        """q with its right arm moved (damped least squares from its own values) to put the right palm on the
        handle's grip point."""
        q = np.array(q, float)
        cols = np.asarray(RJ)
        for _ in range(iters):
            self.set(q)
            e = self.d.site_xpos[self.grip] - self.d.site_xpos[self.palm]
            if np.linalg.norm(e) < 1e-4:
                break
            mujoco.mj_jacSite(self.m, self.d, self.jp, None, self.palm)
            J = self.jp[:, self.va[cols]]
            q[cols] = np.clip(q[cols] + J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), e),
                              self.lo[cols], self.hi[cols])
        return q


class LegIK:
    """Robot i's legs' angles putting its pelvis at a pose with its feet at theirs (damped least squares on the world's
    model: each leg's 6 joints for its foot's position and orientation), from where it stands in world w."""

    def __init__(self, w: World, i: int):
        m, team = w.model, w.team
        self.m, self.d = m, mujoco.MjData(m)
        self.d.qpos[:] = w.data.qpos
        mujoco.mj_kinematics(m, self.d)
        arb, rig = team.arbs[i], team.rigs[i]
        self.fq, self.qa, self.va = rig.fqadr, arb.qadr[:12], arb.vadr[:12]
        self.lo, self.hi = arb.lo[:12], arb.hi[:12]
        self.feet = team.feet[i]                                      # left, right
        self.q0 = self.d.qpos[self.qa].copy()                         # the legs as they stand
        self.p0 = self.d.qpos[self.fq:self.fq + 3].copy()
        self.quat0 = self.d.qpos[self.fq + 3:self.fq + 7].copy()
        self.foot0 = [(self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()) for b in self.feet]
        h = team.heading(i)
        self.left = np.array([-math.sin(h), math.cos(h), 0.0])        # towards the pitcher (the batter's left)
        self.jp, self.jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

    def pelvis(self, turn: float, shift: float, drop: float) -> tuple[np.ndarray, np.ndarray]:
        """The pelvis's position and orientation turned (about the vertical), shifted towards the pitcher and dropped
        from where it stands."""
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, np.array(quat_z(turn)), self.quat0)
        return self.p0 + shift * self.left - np.array([0.0, 0.0, drop]), q

    def solve(self, pos, quat, feet, q, iters: int = 12, tol: float = 1e-5) -> np.ndarray:
        """The legs' angles (from q) with the pelvis at (pos, quat) and the feet at `feet` ((position, rotation)
        each: left, right), within the joints' ranges."""
        d = self.d
        d.qpos[self.fq:self.fq + 3], d.qpos[self.fq + 3:self.fq + 7] = pos, quat
        q = np.array(q, float)
        for _ in range(iters):
            d.qpos[self.qa] = q
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            errs = []
            for b, (p, Rt) in zip(self.feet, feet):
                Rc = d.xmat[b].reshape(3, 3)
                errs.append(np.r_[p - d.xpos[b], 0.5 * sum(np.cross(Rc[:, k], Rt[:, k]) for k in range(3))])
            if max(float(np.abs(e).max()) for e in errs) < tol:
                break
            for k, (b, e) in enumerate(zip(self.feet, errs)):
                mujoco.mj_jacBody(self.m, d, self.jp, self.jr, b)
                cols = self.va[6 * k:6 * k + 6]
                J = np.r_[self.jp[:, cols], self.jr[:, cols]]
                q[6 * k:6 * k + 6] += J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q = np.clip(q, self.lo, self.hi)
        return q


class Swing:
    """One worker's evaluator of a swing at a target contact (its height, and y: across the plate, + towards the
    batter): for the PJ joints, from the load (the batter's ready pose) through the contact pose (poses.contact
    there, plus an offset) at a velocity, to a follow-through
    at rest: two quintic segments. Parameters: the offset (9), the velocity (9), the follow-through (9), the two
    segments' durations; and optionally the legs' 12 (LEG_BOX: legs). With t: the contact also at t s from the start
    (within a control step)."""

    def __init__(self, height: float, y: float = 0.0, t: float | None = None, sense=None):
        """sense: None, the platform's batter (platform_world); else a peer level's (peer_world: its sensing's seed
        or "exact")."""
        import poses
        self.height, self.y, self.t = height, y, t
        self.P = Planner()
        self.load = np.array(R.READY[R.BATTER], float)
        self.contact = np.array(poses.contact(height, y)[0], float)
        w = self.base = platform_world(1) if sense is None else peer_world(1, sense, (R.BATTER,))
        w.place(R.BATTER, *STAND)
        w.settle()
        w.stand_ready()
        arb = w.team.arbs[R.BATTER]
        self.lo, self.hi, self.speed = arb.lo[12:29], arb.hi[12:29], arb.speed[12:29]
        self.speed29 = arb.speed[:29]
        self.ik = LegIK(w, R.BATTER)
        c, sp = self.contact[PJ], self.speed[PJ]
        self.box = (np.r_[[-0.5] * 9, -sp, np.maximum(c - 1.5, self.lo[PJ]), [0.1, 0.1]],
                    np.r_[[0.5] * 9, sp, np.minimum(c + 1.5, self.hi[PJ]), [CONTACT_MAX, 0.6]])

    def decode(self, u):
        lo, hi = self.box
        x = lo + np.clip(np.asarray(u, float)[:29], 0, 1) * (hi - lo)
        return x[0:9], x[9:18], x[18:27], x[27], x[28]

    def encode(self, dc, v, end, T1, T2):
        lo, hi = self.box
        return np.clip((np.r_[dc, v, end, T1, T2] - lo) / (hi - lo), 0, 1)

    @staticmethod
    def decode_legs(u) -> np.ndarray | None:
        """u's legs' parameters (LEG_BOX), None if it has none (the legs held)."""
        u = np.asarray(u, float)
        return None if len(u) <= 29 else LEG_BOX[:, 0] + np.clip(u[29:41], 0, 1) * (LEG_BOX[:, 1] - LEG_BOX[:, 0])

    @staticmethod
    def encode_legs(x) -> np.ndarray:
        return np.clip((np.asarray(x, float) - LEG_BOX[:, 0]) / (LEG_BOX[:, 1] - LEG_BOX[:, 0]), 0, 1)

    def times(self, u) -> np.ndarray:
        """The rows' times (s from the swing's start): to the follow-through (and the legs' LEG_BACK_S) and 10 rows
        more, at most 300 rows."""
        _, _, _, T1, T2 = self.decode(u)
        back = LEG_BACK_S if self.decode_legs(u) is not None else 0.0
        return (np.arange(1, int(math.ceil((T1 + T2 + back) / DT)) + 1 + ksteps(0.1)) * DT)[:ksteps(3.0)]

    def pelvis_path(self, u, t) -> np.ndarray:
        """The pelvis's turn, shift and drop (LEG_BOX) at times t: from the stance through the drive pose (LEG_LEAD
        before the arms' contact pose) to the follow-through at rest, two quintic segments, then back to none over
        LEG_BACK_S; zeros without legs."""
        x = self.decode_legs(u)
        if x is None:
            return np.zeros((len(t), 3))
        _, _, _, T1, T2 = self.decode(u)
        Tl, Te = max(T1 - x[8], 0.05), T1 + T2
        c, v, e = np.array([x[0], x[3], x[6]]), np.array([x[1], x[4], 0.0]), np.array([x[2], x[5], x[7]])
        first = t <= Tl
        P = np.empty((len(t), 3))
        P[first] = quintic(np.zeros(3), 0.0, c, v, Tl, t[first])
        P[~first] = quintic(c, v, e, 0.0, max(Te - Tl, 0.05), t[~first] - Tl)
        return P * (1.0 - minjerk((t - Te) / LEG_BACK_S))[:, None]

    def legs(self, u) -> np.ndarray | None:
        """The legs' angles' offsets from the stance per row (LegIK: the pelvis along pelvis_path, the back foot where
        it stands, the front foot's stride), None without legs."""
        x = self.decode_legs(u)
        if x is None:
            return None
        t, K = self.times(u), self.ik
        P = self.pelvis_path(u, t)
        stride, lift, Ts = x[9], x[10], x[11]
        q, out = K.q0.copy(), np.zeros((len(t), 12))
        for r in range(len(t)):
            s = float(minjerk(t[r] / Ts))
            front = (K.foot0[0][0] + stride * s * K.left + np.array([0.0, 0.0, lift * math.sin(math.pi * s)]),
                     K.foot0[0][1])
            q = K.solve(*K.pelvis(*P[r]), [front, K.foot0[1]], q)
            out[r] = q - K.q0
        return out

    def rows(self, u) -> np.ndarray:
        dc, v, end, T1, T2 = self.decode(u)
        c = np.clip(self.contact[PJ] + dc, self.lo[PJ], self.hi[PJ])
        if self.decode_legs(u) is not None:            # the waist turned back by the pelvis's turn there (bat square)
            c[0] = np.clip(c[0] - self.pelvis_path(u, np.array([T1]))[0, 0], self.lo[0], self.hi[0])
        t = self.times(u)
        Q = np.repeat(self.load[None], len(t), axis=0)
        first = t <= T1
        Q[np.ix_(first, PJ)] = quintic(self.load[PJ], 0.0, c, v, T1, t[first])
        Q[np.ix_(~first, PJ)] = quintic(c, v, end, 0.0, T2, t[~first] - T1)
        Q = np.clip(Q, self.lo, self.hi)
        for r in range(len(Q)):
            Q[r] = self.P.right_on_handle(np.r_[Q[r, :10], (Q[r - 1] if r else self.load)[10:]])
        return Q[:300]

    def outside(self, d) -> float:
        """How far the foot farther out of the batter's box (BOX_RECT) is outside it (m: its sole sphere nearest the
        box; 0 when each foot has one in it)."""
        x0, x1, y0, y1 = BOX_RECT
        out = 0.0
        for foot in (self.soles[:4], self.soles[4:]):
            p = d.geom_xpos[foot]
            dx, dy = np.maximum(np.maximum(x0 - p[:, 0], p[:, 0] - x1), 0), np.maximum(np.maximum(y0 - p[:, 1],
                                                                                          p[:, 1] - y1), 0)
            out = max(out, float(np.min(np.hypot(dx, dy))))
        return out

    def run(self, rows, record=False, w: World | None = None, legs=None) -> dict:
        """The swing in world w (default: the batter settled at its ready pose), its legs' offsets from the stance
        (legs: per row of rows; None, held): its contact (the control step at which the sweet spot is fastest while a
        ball met there would go fair, at about the height), its limits."""
        w = self.base.copy() if w is None else w
        team, d, m = w.team, w.data, w.model
        arb = team.arbs[R.BATTER]
        self.soles = team.soles[R.BATTER]
        Q, lead = lead_in(arb, arb.target()[12:29], rows)
        k0 = team.k + 2 + lead                          # the swing's first row
        plan = {"goal": None, "face": None, "wait": False, "rows": Q, "k0": k0 - lead}
        if legs is not None:
            plan["legs"] = np.vstack([np.zeros((lead, 12)), legs])
        why = next(filter(None, (team.command(R.BATTER, c) for c in batting.commands(team, R.BATTER, plan))), None)
        if why is not None:
            return {"f": 1e3, "why": why}
        sweet, knob, tip = (m.site(R.prefix(R.BATTER) + n).id for n in ("bat_sweet", "bat_knob", "bat_tip"))
        palm, grip = m.site(R.prefix(R.BATTER) + "right_palm").id, m.site(R.prefix(R.BATTER) + "bat_rgrip").id
        pelvis = team.rigs[R.BATTER].base_body
        vel = np.zeros(6)
        best, zmin, gap, over, turn, pw = (-1e9, None), 9.0, 0.0, 0.0, 0.0, [0.0, 0.0]
        yaw0, yaws = team.heading(R.BATTER), []
        log, fell, outs, at = [], False, [], 0
        for _ in range(len(Q) + POST + 2):
            w.step()
            pw = metered(w, R.BATTER, pw)
            zmin = min(zmin, float(d.xpos[pelvis][2]))
            fell |= w.fallen(R.BATTER)
            outs.append(self.outside(d))
            yaws.append(team.heading(R.BATTER))
            turn = max(turn, abs(math.degrees((yaws[-1] - yaw0 + math.pi) % (2 * math.pi) - math.pi)))
            gap = max(gap, float(np.linalg.norm(d.site_xpos[palm] - d.site_xpos[grip])))
            over = max(over, float(np.max(np.abs(d.qvel[arb.vadr[:29]]) / self.speed29)))
            a = d.site_xpos[tip] - d.site_xpos[knob]
            a /= np.linalg.norm(a)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, sweet, vel, 0)
            v, p = vel[3:].copy(), d.site_xpos[sweet].copy()
            vn = float(np.linalg.norm(v - (v @ a) * a))
            c = {"t": round((team.k - k0) * DT, 3), "x": round(float(p[0]), 4), "y": round(float(p[1]), 4),
                 "z": round(float(p[2]), 4), "speed": round(vn, 3),
                 "heading_deg": round(math.degrees(math.atan2(v[1], v[0])), 1),
                 "climb_deg": round(math.degrees(math.asin(np.clip(v[2] / max(float(np.linalg.norm(v)), 1e-9),
                                                                   -1, 1))), 1),
                 "bat_deg": round(math.degrees(math.asin(np.clip(a[2], -1, 1))), 1),
                 "square_deg": round(math.degrees(math.atan2(a[1], a[0])) + 90.0, 1)}
            viol = max(0.0, abs(c["z"] - self.height) - 0.02) / 0.02 + max(0.0, abs(c["square_deg"]) - SQUARE) / 5 + \
                max(0.0, -c["bat_deg"] - 45) / 10 + max(0.0, c["bat_deg"] - 25) / 10 + max(0.0, -c["x"]) / 0.05 + \
                max(0.0, abs(c["y"] - self.y) - SWING_Y_TOL) / 0.02 + max(0.0, c["t"] - CONTACT_MAX) / 0.02 + \
                max(0.0, CLIMB[0] - c["climb_deg"]) / 5 + max(0.0, c["climb_deg"] - CLIMB[1]) / 5 + \
                (max(0.0, abs(c["t"] - self.t) - DT) / DT if self.t is not None else 0.0)
            if record:
                log.append(c)
            if team.k - k0 > 0 and vn - 10.0 * viol > best[0]:
                best, at = (vn - 10.0 * viol, c), len(outs)
        settle = abs(math.degrees((yaws[-1] - yaws[-SETTLED] + math.pi) % (2 * math.pi) - math.pi))
        col = [team.rigs[R.BATTER].self_collisions(), team.tool_col[R.BATTER].summary()]
        force = max(s["peak_force_10ms_n"] for s in col)
        depth = max(s["max_depth_m"] for s in col)
        box = max(outs[:max(at, 1)])                    # a foot out of the box up to the contact
        pen = max(0.0, force - FORCE_N) / 25.0 + max(0.0, depth - DEPTH_M) * 200.0 + \
            max(0.0, SWING_STAND - zmin) * 50.0 + max(0.0, turn - SWING_TURN) / 2.0 + max(0.0, settle - SETTLED_TURN) + \
            max(0.0, gap - GRIP_M) * 200.0 + max(0.0, over - SPEED_KEEP) * 20.0 + power_pen(pw, POWER_KEEP) + \
            FALL_PEN * fell + BOX_PEN * box
        out = {"contact": best[1], "score": round(best[0], 3), "force_n": round(force, 1), "depth_m": round(depth, 4),
               "zmin": round(zmin, 3), "turn_deg": round(turn, 1), "settle_deg": round(settle, 1), "grip_m": round(gap, 4),
               "overspeed": round(over, 3), "power_w": [round(x, 1) for x in pw], "fell": fell,
               "box_m": round(box, 4), "rows": len(rows), "ok": pen == 0.0, "f": -best[0] + pen}
        if record:
            out["log"] = log
        return out


class CMA:
    """A compact (mu/mu_w, lambda)-CMA-ES (Hansen's purecma), minimising over [0, 1]^n (clipped)."""

    def __init__(self, x0, sigma, popsize=None, seed=0):
        n = len(x0)
        self.n, self.xmean, self.sigma = n, np.asarray(x0, float), float(sigma)
        self.lam = popsize or 4 + int(3 * math.log(n))
        self.mu = self.lam // 2
        w = math.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / (self.w ** 2).sum()
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.pc, self.ps, self.C = np.zeros(n), np.zeros(n), np.eye(n)
        self.B, self.D = np.eye(n), np.ones(n)
        self.chiN = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.rng = np.random.default_rng(seed)
        self.g = 0

    def ask(self):
        z = self.rng.standard_normal((self.lam, self.n))
        return np.clip(self.xmean + self.sigma * (z * self.D) @ self.B.T, 0.0, 1.0)

    def tell(self, X, f):
        n, idx, xold = self.n, np.argsort(f), self.xmean
        Xs = X[idx[:self.mu]]
        self.xmean = self.w @ Xs
        y = (self.xmean - xold) / self.sigma
        Cis = self.B @ np.diag(1 / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * Cis @ y
        self.g += 1
        hs = np.linalg.norm(self.ps) / math.sqrt(1 - (1 - self.cs) ** (2 * self.g)) / self.chiN < 1.4 + 2 / (n + 1)
        self.pc = (1 - self.cc) * self.pc + hs * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * y
        Y = (Xs - xold) / self.sigma
        self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * (np.outer(self.pc, self.pc) +
                  (1 - hs) * self.cc * (2 - self.cc) * self.C) + self.cmu * (Y.T * self.w) @ Y)
        self.sigma *= math.exp(min(1.0, (self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1)))
        self.C = (self.C + self.C.T) / 2
        D2, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(D2, 1e-20))


class Thrower:
    """A fielder (robot 1) alone (the batter parked far away) at its ready pose holding the ball in its throwing hand
    (`side`), for the throws' calibrations: rows of its waist and arms run with the ball held; per
    physics step from `from_row` on the ball's velocity (speed, elevation, azimuth from the facing), place (forward,
    left of the pelvis, height: the release point) and the hold's load while it still holds it (a faster motion makes
    it slip or spill: hands.py); the limits as the swing's. Placed and settled (as the pitcher on the rubber), or
    (SIDES walk: a fielder's throw) having turned in place first, once per turn: the walking policy stands differently
    after each walk, so the releases are their mean, kept where they agree within KEEP_SPREAD."""

    PARK = (-8.0, 8.0, 0.0)

    def __init__(self, side: str, seeds=None):
        """seeds: None, the platform's world (platform_world); else the peer's (peer_world), a stance per seed each."""
        self.side, self.seeds = side, seeds
        self.bases = [self._stance(turn, at, seed) for turn in SIDES[side]["walk"] or (None,)
                      for at in SIDES[side]["at"] for seed in (seeds if seeds is not None else (None,))]

    def _stance(self, turn, at, seed=None) -> World:
        w = platform_world(2) if seed is None else peer_world(2, seed)
        w.place(R.BATTER, *self.PARK)
        if SIDES[self.side].get("fielder"):           # a fielder standing ready, the ball in its glove
            w.place(R.PITCHER, *at, 0.0, upper=R.READY[R.PITCHER], stand=False)
            w.settle()
            w.hands.give(R.PITCHER, "glove")
            for _ in range(SETTLE):
                w.step()
            return w
        w.place(R.PITCHER, *at, 0.0)
        w.settle()
        if turn is not None:
            team = w.team
            team.command(R.PITCHER, team.lower(R.PITCHER, {"goal": [0.0, 0.0, 0.8], "face": turn, "wait": False,
                                                           "rows": None}))
            for _ in range(WALKED):
                w.step()
        w.hands.give(R.PITCHER, self.side)
        if turn is None:                # standing where placed: as a pitcher stands at a pitch
            w.stand_ready()
        else:
            for _ in range(SETTLE):
                w.step()
        return w

    @property
    def base(self) -> World:
        return self.bases[0]

    def run(self, rows, from_row: int, lead_s: float) -> dict:
        """The rows run in every stance: the releases at the same physics steps averaged where they agree, the
        limits the worst."""
        return self.merge([self._run(b, rows, from_row, lead_s) for b in self.bases])

    def merge(self, runs: list) -> dict:
        """The stances' runs (_run) as one: the releases at the same physics steps averaged where they agree, the
        limits the worst."""
        if any("why" in r for r in runs):
            return next(r for r in runs if "why" in r)
        by_n = [{s[0]: (s, t) for s, t in zip(r["samples"], r["turns"])} for r in runs]
        samples, turns, spreads = [], [], []
        for n in sorted(set.intersection(*(set(b) for b in by_n))):
            S = np.array([b[n][0] for b in by_n])
            spread = np.abs(S[:, 1:4] - S[:, 1:4].mean(axis=0)).max(axis=0)
            if np.all(spread <= KEEP_SPREAD):
                samples.append([n, *np.round(S[:, 1:7].mean(axis=0), 4).tolist(), float(S[:, 7].max()),
                                *np.round(S[:, 8:11].mean(axis=0), 2).tolist()])
                turns.append(round(float(np.mean([b[n][1] for b in by_n])), 2))
                spreads.append(spread)
        out = {k: max(r[k] for r in runs) for k in ("force_n", "depth_m", "overspeed")}
        out["power_w"] = np.max([r["power_w"] for r in runs], axis=0).tolist()
        lost = [r["lost"] for r in runs if r["lost"] is not None]
        out.update(zmin=min(r["zmin"] for r in runs), lost=min(lost) if lost else None, samples=samples, turns=turns)
        if self.seeds is not None and spreads:          # the releases' largest spread over the stances and seeds
            out["spread"] = np.round(np.max(spreads, axis=0), 3).tolist()   # (m/s, deg, deg)
        out["ok"] = all(r["ok"] for r in runs) and len(samples) > 0
        return out

    def _run(self, base: World, rows, from_row: int, lead_s: float, release: int | None = None) -> dict:
        """The rows run in stance `base` with the ball held through (its releases sampled), or (release) let go that
        many physics steps after the motion's first row (a sample's n) with the held legs back throwing.LEGS_BACK
        after, as a match's throw (throwing.plan): the recoil and the follow-through without the ball."""
        w = base.copy()
        team, d, i = w.team, w.data, R.PITCHER
        arb = team.arbs[i]
        hold = w.hands.finger_load
        setup, start, n_up = throwing.set_up(team, i)        # as skills.py lowers a throw
        Q, lead = lead_in(arb, start, rows, lead_s)
        k0 = team.k + n_up + throwing.STILL                 # as throwing.plan
        plan = {"goal": None, "face": None, "wait": False, "rows": Q, "k0": k0, "legs": SIDES[self.side]["legs"],
                "now": start if setup else None}
        if release is not None:
            release = _wn(release)                          # (the world's physics steps)
            plan["back"] = k0 + -(-(lead * SUB + release) // SUB) + throwing.LEGS_BACK
        for cmd in [*setup, *throwing.commands(team, i, plan)]:
            why = team.command(i, cmd)
            if why:
                return {"why": why, "samples": []}
        if release is not None:
            w.release_after(i, lead * SUB + release, k0)
        n0 = w.step_n + (n_up + throwing.STILL + lead) * SUB   # before the motion's first row's first physics step
        n_from = n0 + from_row * SUB
        yaw0, pelvis, p0 = team.heading(i), team.rigs[i].base_body, team.pos(i)
        c, s = math.cos(yaw0), math.sin(yaw0)
        samples, turns, zmin, over, lost, pw, fell = [], [], 9.0, 0.0, [], [0.0, 0.0], False
        flight: dict = {}                               # (release) the ball as let go, its path, its crossing

        def sample(n, v, sp) -> list:                   # the ball's own state (xpos, cvel lag a physics step)
            el = math.degrees(math.asin(np.clip(v[2] / sp, -1, 1)))
            az = (math.degrees(math.atan2(v[1], v[0]) - yaw0) + 180) % 360 - 180
            b, sw = w.ball_pos(), w.ball_spin()
            fx, fy = b[0] - p0[0], b[1] - p0[1]              # the ball from the pelvis, the robot's frame
            return [_tn(n - n0), round(sp, 3), round(el, 2), round(az, 2), round(c * fx + s * fy, 4),
                    round(-s * fx + c * fy, 4), round(float(b[2]), 4), round(hold(i), 1),
                    round(c * sw[0] + s * sw[1], 2), round(-s * sw[0] + c * sw[1], 2), round(sw[2], 2)]

        def probe(n):
            if w.hands.holder is None and not lost:
                lost.append(_tn(n - n0))
                if release is not None:                 # the hand opened after this step: the ball as held to it
                    v = w.ball_vel()
                    flight["let_go"] = sample(n, v, max(float(np.linalg.norm(v)), 1e-9))
            if n > n_from and w.hands.holder is not None:
                v = w.ball_vel()
                sp = float(np.linalg.norm(v))
                if sp > 2.0:
                    samples.append(sample(n, v, sp))
                    turns.append(round(math.degrees((team.heading(i) - yaw0 + math.pi) % (2 * math.pi) - math.pi), 2))
            elif "let_go" in flight and "cross" not in flight:
                _plate_cross(flight, w.ball_pos(), p0, yaw0)
        for _ in range(n_up + len(Q) + THROW_POST + 2):
            fell |= any(e["ev"] == "fall" and e.get("robot") == i for e in w.step(probe))     # (World.down)
            pw = metered(w, i, pw)
            zmin = min(zmin, float(d.xpos[pelvis][2]))
            over = max(over, float(np.max(np.abs(d.qvel[arb.vadr[12:29]]) / arb.speed[12:29])))
        col = [team.rigs[i].self_collisions(), team.tool_col[i].summary()]
        out = {"force_n": round(max(x["peak_force_10ms_n"] for x in col), 1),
               "depth_m": round(max(x["max_depth_m"] for x in col), 4), "zmin": round(zmin, 3),
               "overspeed": round(over, 3), "power_w": [round(x, 1) for x in pw], "lost": lost[0] if lost else None,
               "samples": samples, "turns": turns, "fell": fell}
        out["ok"] = (out["force_n"] <= FORCE_N and out["depth_m"] <= DEPTH_M and zmin >= STAND_MIN and not fell and
                     over <= 1.0 and power_pen(pw) == 0.0 and len(samples) > 0)
        if release is not None:
            out.update(let_go=flight.get("let_go"), cross=flight.get("cross"))
        return out


def _plate_cross(flight: dict, ball, p0, yaw0: float):
    """A thrown ball's path (Thrower._run, after the hand opened) moved onto the mound (its offset from the thrower's
    start, in the thrower's frame, from F.MOUND facing home, as _crossings moves a release): flight["cross"], its
    crossing of the zone's plane (y, z), or [0, -1] if it lands first."""
    fx, fy = ball[0] - p0[0], ball[1] - p0[1]
    fwd, left = math.cos(yaw0) * fx + math.sin(yaw0) * fy, -math.sin(yaw0) * fx + math.cos(yaw0) * fy
    cm, sm = math.cos(F.MOUND[2]), math.sin(F.MOUND[2])
    p = (F.MOUND[0] + fwd * cm - left * sm, F.MOUND[1] + fwd * sm + left * cm, float(ball[2]))
    q = flight.get("at")
    if q is not None and p[0] <= F.ZONE_X < q[0]:
        f = (q[0] - F.ZONE_X) / (q[0] - p[0])
        flight["cross"] = [round(q[1] + f * (p[1] - q[1]), 4), round(q[2] + f * (p[2] - q[2]), 4)]
    elif p[2] < throwing.BL.RADIUS:
        flight["cross"] = [0.0, -1.0]
    flight["at"] = p


TJ = [0, 2] + list(range(10, 17))               # the hand throw's own columns: waist yaw, pitch, the throwing arm
# the motion's columns; its base release's elevations (deg) and heights (m): a pitch's reaching the zone from the
# rubber; the thrower turned at most (deg, by then); the speed it is soonest at (m/s; None: the fastest); the rows
# held at the load; the s from the ready pose to it; the thrower's turns in place before, a stance each (rad; None:
# as placed);
# its grid (scales, tilts, yaws: dense about straight ahead, from the rubber to the zone, and leaning back to lift the
# slow ones and a fielder's long throws, about 25 deg up)
YAWS = np.linspace(-0.2, 0.2, 17)                # rad: the waist's turns about the facing; the pitcher's also
#                                                  0.25-1.0 rad to the right: its slow pitches leave early
SIDES = {"hand": {"cols": TJ, "el": (6.0, 20.0), "z": (0.6, 1.2), "turn": 60.0, "pause": ksteps(0.2),
                  "lead_s": 0.5, "legs": "hold", "walk": None, "scales": np.linspace(0.45, 1.0, 12),
                  "tilts": np.linspace(-0.6, 0.1, 15), "yaws": np.r_[np.linspace(-1.0, -0.25, 16), YAWS],
                  "at": ((0.0, 0.0), (0.37, 0.21))}}   # placed at both (their float sums differ): a motion that
#                                                      stands at one and falls at the other is kept by neither
REFINE = {"hand": {"scales": np.arange(0.625, 1.0001, 0.025), "tilts": np.arange(-0.425, -0.0249, 0.0125),
                   "yaws": np.arange(-0.975, 0.1251, 0.025)}}
# the pitch's grid refined for the 6.5 m rubber (baseball-g1-3): from it only about 190 of the table's 52 000 releases
# crossed near the zone, their nearest 8-12 cm from a corner's aim at 8 m/s; the cells about them (8-10.5 m/s, the
# waist pitched 0-0.43 rad back, turned 1 rad right to 0.13 left) at half or a quarter of the grid's steps
SIDES["fielder"] = {**SIDES["hand"], "fielder": True, "legs": None, "at": ((0.0, 0.0),),
                    "yaws": np.r_[np.linspace(-1.2, -0.3, 8), YAWS, np.linspace(0.3, 1.2, 8)],
                    "scales": np.linspace(0.4, 1.0, 13)}   # from a fielder's start, on the walking policy (it throws in
#                                                            whatever stance its fielding left it); slower too: its
#                                                            short throws (3-8 m) at 4-7 m/s; the waist turned up to
#                                                            1.2 rad either way (an infielder's throw across its body:
#                                                            the G1 turns in place at about 1.2 s a radian)


class ThrowBase:
    """A throw's base motion (throwing.py's, of `side`: SIDES): from the fielder's ready pose a load pose, held `pause`
    rows, then for the waist and the throwing arm a minimum-jerk move
    each to a follow-through with its own start and duration (36 parameters: `params`, the other joints held).
    Optimised by CMA-ES for the fastest release that heads forward (within 25 deg of the facing), rises `el`, leaves
    `z` above the ground and does not slip, within the limits."""

    WIDTH = np.array([1.2, 0.4] + [1.2] * 7)

    def __init__(self, side: str, params):
        self.side, self.spec = side, SIDES[side]
        self.T = Thrower(side)
        self.ready = np.array(R.SET, float)
        arb = self.T.base.team.arbs[R.PITCHER]
        self.lo, self.hi = arb.lo[12:29], arb.hi[12:29]
        lo, hi = self.lo[self.spec["cols"]], self.hi[self.spec["cols"]]
        self.start = np.asarray(params, float)          # the load, the follow-through, the starts, the durations
        c, e = self.start[:9], self.start[9:18]
        self.box = (np.r_[np.maximum(c - self.WIDTH, lo), np.maximum(e - self.WIDTH, lo), [0.0] * 9, [0.08] * 9],
                    np.r_[np.minimum(c + self.WIDTH, hi), np.minimum(e + self.WIDTH, hi), [0.35] * 9, [0.6] * 9])

    def params(self, u) -> np.ndarray:
        lo, hi = self.box
        return lo + np.clip(np.asarray(u, float), 0, 1) * (hi - lo)

    def rows(self, u) -> np.ndarray:
        x, cols, pause = self.params(u), self.spec["cols"], self.spec["pause"]
        load, end, t0, T = self.ready.copy(), x[9:18], x[18:27], x[27:36]
        load[cols] = x[:9]
        t = np.arange(1, int(math.ceil(float(np.max(t0 + T)) / DT)) + 1 + ksteps(0.3)) * DT
        Q = np.repeat(load[None], pause + len(t), axis=0)
        Q[pause:, cols] = load[cols] + (end - load[cols]) * minjerk((t[:, None] - t0) / T)
        return np.clip(Q, self.lo, self.hi)[:ksteps(2.5)]

    def x0(self) -> np.ndarray:
        lo, hi = self.box
        return np.clip((self.start - lo) / (hi - lo), 0, 1)

    def run(self, u) -> dict:
        return self.T.run(self.rows(u), self.spec["pause"], self.spec["lead_s"])

    def score(self, r: dict) -> float:
        """Lower is better (a soft miss for the search): -(the fastest valid release, m/s) plus the limits'
        penalties."""
        s, safe = self.spec, throwing.SAFE_LOAD[self.side]
        best = -1e9
        for (n, sp, el, az, _, _, z, load, *_), turn in zip(r["samples"], r["turns"]):
            viol = max(0.0, abs(az) - 25) / 10 + max(0.0, s["el"][0] - el) / 5 + max(0.0, el - s["el"][1]) / 5 + \
                max(0.0, load - safe) / 5 + max(0.0, s["z"][0] - z) / 0.1 + max(0.0, z - s["z"][1]) / 0.1 + \
                max(0.0, abs(turn) - s["turn"]) / 2
            best = max(best, sp - 10.0 * viol)
        pen = max(0.0, r.get("force_n", 0) - FORCE_N) / 25.0 + max(0.0, r.get("depth_m", 0) - DEPTH_M) * 200.0 + \
            max(0.0, STAND_MIN - r.get("zmin", 1)) * 50.0 + max(0.0, r.get("overspeed", 0) - 1.0) * 20.0
        return (-best if best > -1e9 else 100.0) + pen

_S = None


def _init(height, y, t):
    global _S
    _S = Swing(height, y, t)
    _ref_init("batter")                        # and the reference's re-run (_ref_run: its power)


def _eval(u):
    try:
        rows = _S.rows(u)
        r = _S.run(rows, legs=_S.legs(u))
        if "why" not in r:                     # the power as the reference re-runs it: a limit as the platform's
            pw = _ref_run(_RB, rows, _S.height, _S.y, _S.legs(u))["power_w"]
            pen = power_pen(pw, POWER_KEEP)
            r.update(ref_power_w=pw, f=r["f"] + pen, ok=r["ok"] and pen == 0.0)
    except Exception as e:                     # noqa: BLE001 (a parameter set that breaks the model: the worst)
        r = {"f": 1e3, "why": repr(e)}
    return r


def x0(S: Swing, start: str | None = None) -> np.ndarray:
    """A start: another swing's parameters (a swings.json entry's "u"), or through the contact pose at the swing's
    mean speed on to as far beyond it as the load is before it."""
    if start:
        with open(start) as f:
            return np.asarray(json.load(f)["u"], float)
    c = S.contact[PJ]
    end = np.clip(c + 0.5 * (c - S.load[PJ]), S.lo[PJ], S.hi[PJ])
    v = np.clip((end - S.load[PJ]) / 0.5, -S.speed[PJ], S.speed[PJ])
    return S.encode(np.zeros(9), v, end, 0.3, 0.3)


def optimise_swing(height: float, y: float, gens: int, workers: int, start: str | None = None, seed: int = 1,
                   u0=None, sigma: float | None = None, max_s: float | None = None, progress=None):
    """CMA-ES for the swing at (height, y) from start (a stored swing's file: its contact's time kept) or from u0 (its
    parameters: the legs' too if it has them; no time kept); stopped after max_s s or once its step is below 1e-3;
    progress(best, g) every 10 generations (a checkpoint)."""
    import multiprocessing as mp
    t = None
    if start:                                  # a stored swing's: its contact's time kept
        with open(start) as f:
            t = json.load(f).get("contact", {}).get("t")
    S = Swing(height, y, t)
    es = CMA(x0(S, start) if u0 is None else np.asarray(u0, float), sigma or (0.06 if start else 0.12), popsize=16,
             seed=seed)
    best, t0 = (1e9, None, None), time.time()
    with mp.get_context("fork").Pool(workers, initializer=_init, initargs=(height, y, t)) as pool:
        for g in range(gens):
            X = es.ask()
            res = pool.map(_eval, list(X))
            f = np.array([r["f"] for r in res])
            es.tell(X, f)
            i = int(np.argmin(f))
            if f[i] < best[0]:
                best = (float(f[i]), X[i].copy(), res[i])
            if g % 5 == 0 or g == gens - 1:
                print(f"h {height} y {y} g{g} {time.time() - t0:.0f}s f {best[0]:.3f} {best[2]} sigma {es.sigma:.3f}",
                      flush=True)
            if progress is not None and g % 10 == 0:
                progress(best, g)
            if (max_s is not None and time.time() - t0 > max_s) or es.sigma < 1e-3:
                print(f"stopped at g{g} {time.time() - t0:.0f}s sigma {es.sigma:.4f}", flush=True)
                break
    return best, S


def stretch(rows: np.ndarray, factor: float) -> np.ndarray:
    """Rows slowed by `factor` (resampled in time, joint by joint)."""
    n = int(round(len(rows) * factor))
    t = np.linspace(0.0, len(rows) - 1, n)
    return np.array([np.interp(t, np.arange(len(rows)), rows[:, j]) for j in range(rows.shape[1])]).T


def within_limits(S: Swing, rows: np.ndarray, legs: np.ndarray | None = None) -> tuple[np.ndarray, object, dict]:
    """The swing (and its legs) slowed in steps of 1 % until it keeps every limit (the optimum may graze one): its
    rows, legs and run."""
    for k in range(11):
        R_, L_ = (stretch(rows, 1.0 + 0.01 * k), None if legs is None else stretch(legs, 1.0 + 0.01 * k)) if k else \
            (rows, legs)
        r = S.run(R_, legs=L_)
        if r["ok"]:
            return R_, L_, r
    raise RuntimeError(f"the swing at {S.height}, {S.y} keeps no limit within 10 % slower: {r}")


def swing_entry(S: Swing, u) -> dict:
    """The swing u (slowed to keep every limit: within_limits) as a swings.json entry (its legs' offsets if it moves
    them)."""
    rows, legs, result = within_limits(S, S.rows(u), S.legs(u))
    out = {"height": S.height, "y": S.y, "contact": result["contact"], "limits": {
        k: result[k] for k in ("force_n", "depth_m", "zmin", "turn_deg", "settle_deg", "grip_m", "overspeed",
                               "power_w", "fell", "box_m")},
        "u": [round(float(x), 6) for x in u], "rows": np.round(rows, 4).tolist()}
    if legs is not None:
        out["legs"] = np.round(legs, 4).tolist()
    return out


def put_swings(entries: list):
    """Entries into swings.json, each replacing one at the same target."""
    data = {"swings": []}
    if os.path.exists(batting.PATH):
        with open(batting.PATH) as f:
            data = json.load(f)
    for e in entries:
        data["swings"] = [s for s in data["swings"] if abs(s["height"] - e["height"]) + abs(s["y"] - e["y"]) > 1e-6]
        data["swings"].append(e)
    data["swings"].sort(key=lambda s: (s["height"], s["y"]))
    data["stand"] = list(STAND)
    if data.pop("valid", None) is not None:
        print("the blends' validity map dropped (the swings changed): rebuild it, calibrate.py swings-valid")
    with open(batting.PATH, "w") as f:
        json.dump(data, f, separators=(",", ":"))


def save_swing(S: Swing, u, result: dict):
    """The swing (slowed to keep every limit: within_limits) into swings.json (replacing one at the same target)."""
    put_swings([swing_entry(S, u)])


def stored_swing(height: float, y: float) -> dict:
    """swings.json's swing at the target (height, y), else the one at the nearest target (a tie: the faster)."""
    with open(batting.PATH) as f:
        swings = json.load(f)["swings"]
    return min(swings, key=lambda s: (round(math.hypot(s["height"] - height, s["y"] - y), 6), -s["contact"]["speed"]))


def swing_legs(height: float, y: float, gens: int, workers: int, out: str, seed: int = 1, max_s: float | None = None):
    """swings.json's swing at (height, y) searched again with the legs moving (from it, or at a new target from the
    stored swing at the nearest one: stored_swing; its legs as stored, or held: LEG_ZERO; its contact's time free
    within CONTACT_MAX; at most max_s s): the best swing as an entry (swing_entry), its parameters and run, the stored
    one's contact (none at a new target), into `out` (an array's task; swings-merge puts them into swings.json); the
    best so far into out + ".part" every 10 generations."""
    old = stored_swing(height, y)
    u0 = np.asarray(old["u"], float)
    u0 = u0 if len(u0) > 29 else np.r_[u0, Swing.encode_legs(LEG_ZERO)]
    own = abs(old["height"] - height) + abs(old["y"] - y) < 1e-6
    rec = {"target": [height, y], "old": {"speed": old["contact"]["speed"] if own else None, "t": old["contact"]["t"],
                                          "from": [old["height"], old["y"]]}, "gens": gens, "seed": seed}

    def dump(best, g, path):
        f, u, res = best
        part = {**rec, "g": g, "f": f, "u": None if u is None else [round(float(x), 6) for x in u],
                "best": {k: v for k, v in (res or {}).items() if k != "log"}}
        with open(path, "w") as fh:
            json.dump(part, fh, separators=(",", ":"))
        return part
    (f, u, res), S = optimise_swing(height, y, gens, workers, seed=seed, u0=u0, sigma=0.08, max_s=max_s,
                                    progress=lambda best, g: dump(best, g, out + ".part"))
    final = dump((f, u, res), gens, out + ".part")
    try:
        final["entry"] = swing_entry(S, u)
    except RuntimeError as e:                  # keeps no limit within 10 % slower: not merged
        final["why"] = str(e)
    with open(out, "w") as fh:
        json.dump(final, fh, separators=(",", ":"))
    print("written", out, final.get("entry", {}).get("contact"), final.get("why"), flush=True)


def swings_merge(paths: list, fresh: bool = False):
    """swing_legs's results (OUT.json, or a task's OUT.json.part checkpoint: its entry made here) into swings.json:
    each whose entry keeps every limit and is faster at its contact than the stored swing there (any at a new
    target; fresh: any, its entry made here in today's world, the stored swings keeping no limit since the world
    changed). The blends' validity map is dropped (put_swings): rebuild it (swings-valid)."""
    keep = []
    for p in paths:
        with open(p) as f:
            rec = json.load(f)
        if fresh:
            rec.pop("entry", None), rec.pop("why", None)
            rec["old"]["speed"] = None
        if "entry" not in rec and "why" not in rec and rec.get("u"):
            try:
                rec["entry"] = swing_entry(Swing(*rec["target"]), rec["u"])
            except RuntimeError as e:
                rec["why"] = str(e)
        e, old = rec.get("entry"), rec["old"]["speed"]
        new = e["contact"]["speed"] if e else None
        take = e is not None and (old is None or new > old)
        print(rec["target"], "stored", old, "new", new, "taken" if take else "kept the stored", rec.get("why", ""))
        if take:
            keep.append(e)
    put_swings(keep)
    print(len(keep), "of", len(paths), "swings replaced in", batting.PATH)


SAMPLE_EVERY, KEEP_SPEED, KEEP_EL = 2, 4.5, (-10.0, 40.0)   # a cell's releases kept: every 2 ms, safe (no slip or
                                                            # spill), m/s and deg a throw asks for, the thrower turned
                                                            # at most its turn (SIDES: one spun on its feet throws
                                                            # wild)
EVERY = max(1, _wn(SAMPLE_EVERY))                           # the world's physics steps per kept release (2 ms: each)
_T = None


def _throw_init(side):
    global _T
    _T = Thrower(side)


def _throw_cell(args):
    scale, tilt, yaw, table = args
    r = _T.run(throwing.motion(table["base"], table["swing_row"], scale, tilt, yaw), table["swing_row"],
               table["lead_s"])
    return {"scale": round(scale, 4), "tilt": round(tilt, 4), "yaw": round(yaw, 4), **kept(r, table["side"])}


def kept(r: dict, side: str) -> dict:
    """A throw's run (Thrower.run) with the releases a table keeps (every SAMPLE_EVERY-th physics step's, safe, at
    KEEP_SPEED and KEEP_EL, the thrower turned at most its turn)."""
    safe, turned = throwing.SAFE_LOAD[side], SIDES[side]["turn"]
    r = dict(r)
    r["samples"] = [s for s, turn in list(zip(r["samples"], r.pop("turns")))[::EVERY] if s[7] <= safe and
                    s[1] >= KEEP_SPEED and KEEP_EL[0] <= s[2] <= KEEP_EL[1] and abs(turn) <= turned]
    return r


_B = None


def _base_init(side, params):
    global _B
    _B = ThrowBase(side, params)


def _base_eval(u):
    try:
        r = _B.run(u)
        return {**{k: v for k, v in r.items() if k not in ("samples", "turns")}, "f": _B.score(r)}
    except Exception as e:                     # noqa: BLE001
        return {"f": 1e3, "why": repr(e)}


def start_params(table: dict) -> np.ndarray:
    """Where a base motion's search starts: its table's parameters, or (none kept) its rows' load and end."""
    if "params" in table:
        return np.asarray(table["params"], float)
    B, cols = np.asarray(table["base"], float), SIDES[table["side"]]["cols"]
    return np.r_[B[table["swing_row"]][cols], B[-1][cols], [0.0, 0.0] + [0.05] * 7, [0.3] * 9]


def optimise_throw(side: str, gens: int, workers: int, seed: int = 1):
    """Side's base motion (ThrowBase) into its table (throwing.PATHS; its grid emptied: calibrate_throws next)."""
    import multiprocessing as mp
    with open(throwing.PATHS[side]) as f:
        table = json.load(f)
    start = start_params(table)
    S = ThrowBase(side, start)
    es = CMA(S.x0(), 0.1, popsize=16, seed=seed)
    best, t0 = (1e9, None, None), time.time()
    with mp.get_context("fork").Pool(workers, initializer=_base_init, initargs=(side, start)) as pool:
        for g in range(gens):
            X = es.ask()
            res = pool.map(_base_eval, list(X))
            f = np.array([r["f"] for r in res])
            es.tell(X, f)
            i = int(np.argmin(f))
            if f[i] < best[0]:
                best = (float(f[i]), X[i].copy(), res[i])
            if g % 5 == 0 or g == gens - 1:
                print(f"{side} g{g} {time.time() - t0:.0f}s f {best[0]:.3f} {best[2]} sigma {es.sigma:.3f}", flush=True)
    table.update(base=np.round(S.rows(best[1]), 4).tolist(), swing_row=S.spec["pause"], lead_s=S.spec["lead_s"],
                 legs=S.spec["legs"], params=np.round(S.params(best[1]), 6).tolist(), cells=[],
                 source=f"the base motion: calibrate.py throw-base {side} (CMA-ES over a load pose and minimum-jerk "
                        f"moves of the waist and the throwing arm; the fastest forward release that does not slip)")
    table.pop("rejected", None)
    with open(throwing.PATHS[side], "w") as f:
        json.dump(table, f, separators=(",", ":"))


ZONE_NEAR = (0.15, 0.1)                         # m: beside the zone, above or below it: a cell is the zone's
                                                # (zone_grid) if a safe release of it crosses within this


def zone_grid(side: str) -> list:
    """The pitch's grid refined about the zone (throws-zone): the half steps of REFINE (scale, tilt, yaw, each by
    -1/2, 0 or +1/2 of its step) about the zone's cells, those of side's table or the peers' (throwing.PEER_PATH)
    with a safe release that a pitcher on the rubber sends within ZONE_NEAR of the zone. At a 2 ms physics step a
    cell's releases a step apart cross the zone's plane about 0.36 m apart: the zone's middle had its nearest release
    0.05-0.10 m off at 8 and 8.75 m/s (11-02)."""
    steps = [float(np.diff(REFINE[side][k][:2])[0]) / 2 for k in ("scales", "tilts", "yaws")]
    zone = set()
    for path in dict.fromkeys((throwing.PATHS[side], throwing.PEER_PATH)):
        if not os.path.exists(path):
            continue
        with open(path) as f:
            T = {**json.load(f), "side": side}
        X = throwing._crossings(F.MOUND[:2], F.MOUND[2], T)
        y, z = X["cross"][:, 0], X["cross"][:, 1]
        near = (np.abs(y) <= F.ZONE_HALF + ZONE_NEAR[0]) & (z >= F.ZONE_LO - ZONE_NEAR[1]) & \
            (z <= F.ZONE_HI + ZONE_NEAR[1])
        for k in np.flatnonzero(near):
            c = T["cells"][X["ref"][k][0]]
            zone.add((c["scale"], c["tilt"], c["yaw"]))
    out = set()
    for c in zone:
        for d in np.ndindex(3, 3, 3):
            if d != (1, 1, 1):
                out.add(tuple(round(c[k] + (d[k] - 1) * steps[k], 5) for k in range(3)))
    return sorted(out - zone)


def throw_cells_part(side: str, part: int, parts: int, workers: int, out: str, zone: bool = False):
    """Part `part` of `parts` of side's REFINE grid (zone: zone_grid's) (the cells not in its table yet) measured into
    `out` (JSON: the kept cells and the rejected): a job of an array (calibrate.py throws-part, throws-zone; merged by
    throws-merge)."""
    import multiprocessing as mp
    with open(throwing.PATHS["hand"]) as f:
        table = {**json.load(f), "side": side, "legs": SIDES[side]["legs"]}
    have = {(c["scale"], c["tilt"], c["yaw"]) for c in table["cells"]}
    G = REFINE[side]
    grid = zone_grid(side) if zone else [(s, t, y) for s in G["scales"] for t in G["tilts"] for y in G["yaws"]]
    jobs = [(round(float(s), 4), round(float(t), 4), round(float(y), 4), table) for s, t, y in grid]
    jobs = [j for j in jobs if j[:3] not in have][part::parts]
    with mp.get_context("fork").Pool(workers, initializer=_throw_init, initargs=(side,)) as pool:
        cells = pool.map(_throw_cell, jobs)
    with open(out, "w") as f:
        json.dump({"cells": [c for c in cells if c.get("ok")],
                   "rejected": [{k: c.get(k) for k in ("scale", "tilt", "yaw", "force_n", "depth_m", "zmin",
                                                       "overspeed", "power_w", "why")}
                                for c in cells if not c.get("ok")]},
                  f, separators=(",", ":"))
    print(len(jobs), "cells measured into", out)


def merge_throw_cells(side: str, parts: list):
    """The cells measured by throws-part added to side's table (its base motion and its cells kept), each keeping
    only its safe releases that a pitcher on the rubber (field.MOUND) sends within NEAR_ZONE of the zone (the refined
    grid is for the pitch: the rest would only grow the file)."""
    with open(throwing.PATHS[side]) as f:
        table = json.load(f)
    have = {(c["scale"], c["tilt"], c["yaw"]) for c in table["cells"]}
    new = []
    for p in parts:
        with open(p) as f:
            got = json.load(f)
        for c in got["cells"]:
            if (c["scale"], c["tilt"], c["yaw"]) not in have:
                new.append(c)
                have.add((c["scale"], c["tilt"], c["yaw"]))
        table.setdefault("rejected", []).extend(got["rejected"])
    X = throwing._crossings(F.MOUND[:2], F.MOUND[2], {"cells": new, "side": side})
    y, z = X["cross"][:, 0], X["cross"][:, 1]
    near = (np.abs(y) <= NEAR_ZONE[0]) & (z >= NEAR_ZONE[1]) & (z <= NEAR_ZONE[2])
    keep: dict = {}
    for (ci, si), ok in zip(X["ref"], near):
        if ok:
            keep.setdefault(ci, []).append(si)
    added = 0
    for ci, sis in keep.items():
        c = new[ci]
        S = np.asarray(c["samples"], float).reshape(-1, throwing.COLUMNS[side])
        table["cells"].append({**c, "samples": S[sorted(sis)].tolist()})
        added += 1
    table["cells"].sort(key=lambda c: (c["scale"], c["tilt"], c["yaw"]))
    with open(throwing.PATHS[side], "w") as f:
        json.dump(table, f, separators=(",", ":"))
    print(added, "cells added (of", len(new), "measured):", len(table["cells"]), "in all")


NEAR_ZONE = (0.6, -0.2, 1.3)                    # m: |y| and z from, to where a kept release crosses the zone's plane


def _swing_check(args) -> dict:
    """One stored swing run again in today's world (Swing.run of its rows; sense: Swing's): its contact and limits
    then and now."""
    s, sense = args
    S = Swing(s["height"], s["y"], sense=sense)
    r = S.run(np.asarray(s["rows"], float), legs=np.asarray(s["legs"], float) if s.get("legs") else None)
    c0, c1 = s["contact"], r["contact"] or {}
    return {"target": [s["height"], s["y"]], "sense": sense, "ok": r["ok"], "keeps": keeps(r),
            "f": round(r["f"], 3),
            "speed": [c0["speed"], c1.get("speed")], "t": [c0["t"], c1.get("t")],
            "dz": round(c1.get("z", 9.0) - c0["z"], 4), "dy": round(c1.get("y", 9.0) - c0["y"], 4),
            **{k: r[k] for k in ("zmin", "turn_deg", "settle_deg", "force_n", "grip_m", "overspeed", "power_w", "fell",
                                 "box_m")}}


def swings_check(workers: int, senses=(None,)):
    """swings.json's swings run again (a developer's check after the world changed), the batter the platform's
    (sense None) or a peer level's (Swing: its sensing's seed or "exact"), each of senses: per swing whether it still
    keeps every limit and how its contact moved."""
    import multiprocessing as mp
    with open(batting.PATH) as f:
        swings = json.load(f)["swings"]
    jobs = [(s, sense) for sense in senses for s in swings]
    with mp.get_context("fork").Pool(min(workers, len(jobs))) as pool:
        for r in pool.imap(_swing_check, jobs):
            print(json.dumps(r), flush=True)


VALID_N = 13                                    # the validity map's nodes along the zone's height and width
_V = None


def keeps(r: dict) -> bool:
    """A swing's run (Swing.run) within every limit at its hard value (no search margin: SPEED_KEEP, POWER_KEEP):
    standing (no fall, the pelvis above SWING_STAND, turned at most SWING_TURN, still at the end), both feet in the
    box, the joints within their speeds, the power within the cap, the self-collisions and the grip within theirs."""
    return "why" not in r and not r["fell"] and r["box_m"] <= 0.0 and r["overspeed"] <= 1.0 and \
        power_pen(r["power_w"]) == 0.0 and r["force_n"] <= FORCE_N and r["depth_m"] <= DEPTH_M and \
        r["zmin"] >= SWING_STAND and r["turn_deg"] <= SWING_TURN and r["settle_deg"] <= SETTLED_TURN and \
        r["grip_m"] <= GRIP_M


def _valid_init():
    global _V
    _V = Swing(0.53, 0.0)


def _valid_node(target) -> dict:
    """The blend of the stored swings (no map: batting.blended of the grid as is) at a contact (height, y) run as a
    swing (Swing.run): whether it keeps every limit (keeps), its contact's speed, peak power and fall."""
    h, y = target
    rows, legs, _ = batting.blended(h, y, batting.GRID)
    _V.height, _V.y = h, y
    r = _V.run(rows, legs=legs)
    return {"ok": keeps(r), "speed": (r.get("contact") or {}).get("speed", 0.0), "peak_w": r.get("power_w", [0.0])[0],
            "fell": bool(r.get("fell", True))}


def swings_valid(workers: int):
    """The blends' validity map into swings.json ("valid"; batting.usable): the blend at each node of a VALID_N x
    VALID_N grid over the strike zone (its height ZONE_LO to ZONE_HI, across the plate +-ZONE_HALF; a contact beyond
    the stored ones blends as at their edge) run as a swing; per node whether it keeps every limit (keeps), its speed,
    peak power and fall. A blend whose cell of the map has a node that does not keep them is not used: the stored
    swing nearest to its contact is (batting._weights)."""
    import multiprocessing as mp
    zs = np.round(np.linspace(F.ZONE_LO, F.ZONE_HI, VALID_N), 4)
    ys = np.round(np.linspace(-F.ZONE_HALF, F.ZONE_HALF, VALID_N), 4)
    with mp.get_context("fork").Pool(workers, initializer=_valid_init) as pool:
        res = pool.map(_valid_node, [(float(z), float(y)) for z in zs for y in ys])
    grid = [res[i * VALID_N:(i + 1) * VALID_N] for i in range(VALID_N)]
    valid = {"z": zs.tolist(), "y": ys.tolist(), **{k: [[r[k] for r in row] for row in grid]
                                                     for k in ("ok", "speed", "peak_w", "fell")}}
    with open(batting.PATH) as f:
        data = json.load(f)
    data["valid"] = valid
    with open(batting.PATH, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    n = sum(r["ok"] for r in res)
    print(f"{n} of {len(res)} nodes keep every limit ({sum(r['fell'] for r in res)} fall); written", batting.PATH)
    for z, row in zip(zs, grid):
        print(f"z {z:.3f}", " ".join("." if r["ok"] else ("F" if r["fell"] else "x") for r in row))


def _check_seeds(mode: str):
    """A throws-check mode's Thrower seeds: "platform" (None: the platform's world), "exact" (the peer's arbiter, its
    sensing off) or ints joined by + (the peer's, its sensing seeded so: a stance per seed)."""
    return None if mode == "platform" else ("exact",) if mode == "exact" else tuple(int(x) for x in mode.split("+"))


def _check_init(side, modes):
    global _T
    _T = {m: Thrower(side, _check_seeds(m)) for m in modes}


def _zone_cross(samples, side: str) -> dict:
    """Release samples' (rows: throwing.COLUMNS) crossings of the zone's plane from the rubber (throwing._crossings:
    the safe ones) by their physics step: n -> (y, z)."""
    if not len(samples) or not throwing.safe({"samples": samples}, side).any():
        return {}
    X = throwing._crossings(F.MOUND[:2], F.MOUND[2], {"cells": [{"samples": samples}], "side": side})
    return {int(samples[si][0]): X["cross"][k].round(4).tolist() for k, (_, si) in enumerate(X["ref"])}


def _check_cell(args) -> dict:
    """A table's cell run again in each mode's world (_check_init), each stance alone: per mode and stance whether it
    keeps the limits, its seconds and its releases' crossings of the zone's plane at the table's physics steps."""
    c, table = args
    rows = throwing.motion(table["base"], table["swing_row"], c["scale"], c["tilt"], c["yaw"])
    side = table["side"]
    old = _zone_cross(c["samples"], side)
    res = {"cell": [c["scale"], c["tilt"], c["yaw"]], "old": [[n, *old[n]] for n in sorted(old)], "modes": {},
           "new": {}}
    for m, T in _T.items():
        runs, got = [], []
        for b in T.bases:
            t0 = time.time()
            r = T._run(b, rows, table["swing_row"], table["lead_s"])
            got.append(r)
            new = _zone_cross([x for x in r.get("samples", []) if int(x[0]) in old], side)
            runs.append({"ok": bool(r.get("ok")), "s": round(time.time() - t0, 2), "why": r.get("why"),
                         **{k: r.get(k) for k in ("power_w", "force_n", "depth_m", "zmin", "overspeed")},
                         "cross": [[n, *new[n]] for n in sorted(new)]})
        res["modes"][m] = runs
        if T.seeds is None or len(T.seeds) > 1:         # the stances' (and seeds') mean: the cell as kept
            res["new"][m] = {"scale": c["scale"], "tilt": c["tilt"], "yaw": c["yaw"], **kept(T.merge(got), side)}
    return res


def throws_check(side: str, part: int, parts: int, workers: int, out: str, modes=("platform",), only=None,
                 fn=None):
    """Part `part` of `parts` of side's table's cells run again in today's world, in each of `modes` (_check_seeds:
    the platform's world, the peer's with its sensing off or seeded): per cell, mode and stance whether it is still
    kept and its releases' crossings of the zone's plane from the rubber at the table's physics steps, with the
    table's own, written to `out` (JSON; a job of an array). only: the cells' indices to check (default all). fn: the
    cell's measure (default _check_cell; _stand_cell: throws-stand)."""
    import multiprocessing as mp
    with open(throwing.PATHS[side]) as f:
        table = {**json.load(f), "side": side, "legs": SIDES[side]["legs"]}
    cells = [table["cells"][k] for k in (only if only is not None else range(len(table["cells"])))][part::parts]
    with mp.get_context("fork").Pool(workers, initializer=_check_init, initargs=(side, tuple(modes)),
                                     maxtasksperchild=1) as pool:   # a worker per cell: each run's world copy
        res = pool.map(fn or _check_cell, [(c, table) for c in cells], chunksize=1)   # stays (~60 MB, gc or not)
    with open(out, "w") as f:
        json.dump(res, f, separators=(",", ":"))
    print(len(res), "cells checked into", out)


def update_throw_cells(side: str, mode: str, parts: list):
    """Side's table's cells replaced by their runs again in mode's world (throws-check's parts: "new", the stances'
    and seeds' mean, _check_cell), each kept if it keeps the limits (the power: every run's within POWER_CAL) with
    releases (else to "rejected"); the cells no part measured left as they were (counted). mode "SRC:ALSO" (e.g.
    platform:1+2+3+4): the releases of SRC's world, kept at the physics steps ALSO's world keeps too (its hold's load
    the larger), the cell only if it keeps the limits in both: a table the platform's robots throw as it says (the
    official opponents' and the reference's pitchers), the peers' robots too."""
    src, also = (mode.split(":") + [None])[:2]
    with open(throwing.PATHS[side]) as f:
        table = json.load(f)
    new = {}
    for p in parts:
        with open(p) as f:
            for c in json.load(f):
                if src in c["new"] and (also is None or also in c["new"]):
                    new[tuple(c["cell"])] = c["new"][src] if also is None else _both(c["new"][src], c["new"][also])
    cells, dropped, left = [], [], 0
    for c in table["cells"]:
        n = new.get((c["scale"], c["tilt"], c["yaw"]))
        if n is None:
            left += 1
            cells.append(c)
        elif n.get("ok") and n["samples"] and power_pen(n["power_w"]) == 0.0:   # (a part may predate POWER_CAL)
            cells.append(n)
        else:
            dropped.append({k: n.get(k) for k in ("scale", "tilt", "yaw", "force_n", "depth_m", "zmin", "overspeed",
                                                  "power_w", "why")})
    table["cells"] = cells
    table.setdefault("rejected", []).extend(dropped)
    table["sensing"] = (f"the peer's world (peer_world), its sensing seeds {mode}: each cell their stances' mean"
                        if also is None else
                        f"the releases of {_worlds(src)} (the official opponents' and the reference's robots), "
                        f"kept where {_worlds(also)} keeps them too, their stances' mean within {AGREE} (m/s, deg, "
                        "deg), the limits both's")
    with open(throwing.PATHS[side], "w") as f:
        json.dump(table, f, separators=(",", ":"))
    print(len(new), "cells measured:", len(cells) - left, "kept,", len(dropped), "dropped;", left, "left as they were")


AGREE = (0.2, 2.0, 2.0)                         # m/s, deg, deg: a platform's release kept where the peers' mean
                                                # agrees this well (_both; 1 deg is about 0.11 m at the plate). At
                                                # 2 ms the peers' mean is 0.6 deg off the platform's (sd 0.6-0.8):
                                                # at 0.5 deg the zone's near releases at 9 m/s were 8 of 107, at 2.0
                                                # 85, the worst (up to 8.5 deg) gone


def _both(a: dict, b: dict) -> dict:
    """Cell a's run (a throws-check "new") at the physics steps cell b's keeps too and agrees within AGREE (speed,
    elevation, azimuth), each release's load the larger; the limits the worse of both."""
    if not (a.get("ok") and b.get("ok")):
        return a if not a.get("ok") else b
    B = {int(x[0]): x for x in b["samples"]}
    out = dict(a)
    out["samples"] = [[*x[:7], max(x[7], B[int(x[0])][7]), *x[8:]] for x in a["samples"] if int(x[0]) in B and
                      all(abs(x[k] - B[int(x[0])][k]) <= t for k, t in zip((1, 2, 3), AGREE))]
    out["ok"] = bool(out["samples"])
    out.update({k: max(a[k], b[k]) for k in ("force_n", "depth_m", "overspeed")})
    out["power_w"] = np.max([a["power_w"], b["power_w"]], axis=0).tolist()
    out["zmin"] = min(a["zmin"], b["zmin"])
    return out


STAND_AT = (0.0, 0.5, 1.0)                      # a cell's safe releases thrown for real (throws-stand): the first,
                                                # the middle and the last of them
AIM_AT = (0.25, 0.75)                           # throws-stand's hand cells thrown for real here too: stand-aim's
                                                # check of its correction fitted at STAND_AT
AIM_TOL = 0.05                                  # m: a real throw's crossing this near the table's (stand-aim)
AIM_DEG = 0.2                                   # deg: stand-aim's step for the crossing's slope by elevation, azimuth


def _let_go_cross(row, side: str):
    """The crossing (_zone_cross: y, z) of a release row (Thrower._run's let_go: the ball as held to the step the
    hand opened) as the table flies a release, or None."""
    if row is None:
        return None
    x = _zone_cross([[*row[:7], 0.0, *row[8:]]], side)      # (its load: no matter to the flight)
    return x.get(int(row[0]))


def _stand_cell(args) -> dict:
    """A table's cell thrown for real (Thrower._run's release: the ball let go, the held legs back as a match's) at
    STAND_AT of its safe releases (a pitch's, side hand: AIM_AT too), in each stance of the one mode's world
    (_check_init): per release and stance whether it keeps the limits, standing to THROW_POST after the rows (the
    cells were kept with the ball held through, never let go: a throw whose recoil and follow-through tip the thrower
    over is found only so), and (hand) where the ball let go crosses the zone's plane from the rubber (cross: its
    flight in the world, _plate_cross) and where the table flies it from its state as held to that step (held:
    _let_go_cross; the same stance and noise, so their difference is the letting go's and the flight's alone)."""
    c, table = args
    side, ((mode, T),) = table["side"], _T.items()
    rows = throwing.motion(table["base"], table["swing_row"], c["scale"], c["tilt"], c["yaw"])
    ns = np.asarray(c["samples"], float).reshape(-1, throwing.COLUMNS[side])[throwing.safe(c, side), 0]
    at: dict = {}                                           # release -> its quantile (one both: STAND_AT's)
    for q in (STAND_AT + (AIM_AT if side == "hand" else ())) if len(ns) else ():
        at.setdefault(int(ns[int(round(q * (len(ns) - 1)))]), q)
    res = {"cell": [c["scale"], c["tilt"], c["yaw"]], "mode": mode, "runs": []}
    for n in sorted(at):
        for b in T.bases:
            r = T._run(b, rows, table["swing_row"], table["lead_s"], release=n)
            res["runs"].append({"n": n, "q": at[n], "ok": bool(r.get("ok")), "fell": r.get("fell"),
                                "why": r.get("why"),
                                **{k: r.get(k) for k in ("power_w", "force_n", "depth_m", "zmin", "overspeed")},
                                **({"cross": r.get("cross"), "held": _let_go_cross(r.get("let_go"), side)}
                                   if side == "hand" else {})})
    return res


def _fly(rows, side: str, d=None) -> np.ndarray:
    """Release rows' crossings of the zone's plane as the table flies them (_crossings, from the rubber), their
    elevation and azimuth moved by d (deg, a row each: elevation, azimuth)."""
    S = np.array(rows, float).reshape(-1, throwing.COLUMNS[side])
    S[:, 7] = 0.0                                           # (the load: no matter to the flight)
    if d is not None:
        S[:, 2:4] += d
    return throwing._crossings(F.MOUND[:2], F.MOUND[2], {"cells": [{"samples": S}], "side": side})["cross"]


def _aim_angles(rows, want, side: str) -> np.ndarray:
    """The elevation and azimuth offsets (deg) moving each release row's flight (_fly) to `want` (y, z): two Newton
    steps on AIM_DEG's slopes; NaN where a flight lands or the slopes are flat."""
    d = np.zeros((len(rows), 2))
    for _ in range(2):
        x0, xe, xa = (_fly(rows, side, d + s) for s in ([0.0, 0.0], [AIM_DEG, 0.0], [0.0, AIM_DEG]))
        Je, Ja = (xe - x0) / AIM_DEG, (xa - x0) / AIM_DEG       # (y, z) per degree of elevation, of azimuth
        det = Je[:, 0] * Ja[:, 1] - Ja[:, 0] * Je[:, 1]
        r = want - x0
        bad = (np.abs(det) < 1e-6) | (np.minimum.reduce([x0[:, 1], xe[:, 1], xa[:, 1]]) <= -1.0)
        det = np.where(bad, np.nan, det)
        d = d + np.c_[(Ja[:, 1] * r[:, 0] - Ja[:, 0] * r[:, 1]) / det, (Je[:, 0] * r[:, 1] - Je[:, 1] * r[:, 0]) / det]
    return d


def stand_aim(side: str, mode: str, parts: list):
    """Side's table moved onto its real throws (calibrate.py stand-aim, after stand-drop): throws-stand's runs in
    mode's world (the table's own: the peers' 1+2+3+4, the platform's platform), per release and stance the ball let
    go's crossing ("cross": its flight in the world) less the table's flight of its state as held to that step
    ("held"; at 2 ms the real ones crossed 0.015-0.023 m lower, beside within 1 mm: 11-02); per release the stances'
    mean offset (y, z), a stance whose throw and table flight disagree on reaching the plane in the air left out.
    The offset fitted at STAND_AT's releases (interpolated over the physics step, the nearest's beyond them) must hold
    at AIM_AT's within AIM_TOL (beside and in height): a cell it fails goes to "rejected" (why "let go: aim"). A
    cell that passes: its offset at every sample interpolated over all its thrown releases (a cell with none in the
    air: the table's median), each sample's elevation and azimuth moved so the table's flight moves by it
    (_aim_angles: the slope differs along a cell, a lob's height barely moving with the elevation); a sample whose
    flight lands is left as it was; a cell moved already (its "aim") too (a table's re-measured cells come anew)."""
    with open(throwing.PATHS[side]) as f:
        table = json.load(f)
    runs: dict = {}
    for p in parts:
        with open(p) as f:
            for c in json.load(f):
                if c.get("mode") == mode:
                    runs.setdefault(tuple(c["cell"]), []).extend(c["runs"])
    at, mixed = {}, 0                                       # cell -> [(n, q, offset)]
    done = {ci for ci, c in enumerate(table["cells"]) if "aim" in c}   # moved already: left as they are
    for ci, c in enumerate(table["cells"]):
        if ci in done:
            continue
        by_n: dict = {}
        for r in runs.get((c["scale"], c["tilt"], c["yaw"]), ()):
            by_n.setdefault(r["n"], (r["q"], []))[1].append((r.get("cross"), r.get("held")))
        for n, (q, pairs) in sorted(by_n.items()):
            air = [(a, b) for a, b in pairs if a and b and a[1] > -1.0 and b[1] > -1.0]
            mixed += sum(bool(a and b) and (a[1] > -1.0) != (b[1] > -1.0) for a, b in pairs)
            if air:
                at.setdefault(ci, []).append((n, q, np.mean([np.subtract(a, b) for a, b in air], axis=0)))
    every = np.array([o for got in at.values() for _, _, o in got]).reshape(-1, 2)
    med = np.median(every, axis=0) if len(every) else np.zeros(2)

    def interp(ns, got) -> np.ndarray:
        return np.c_[[np.interp(ns, [x[0] for x in got], [x[2][k] for x in got]) for k in (0, 1)]].T

    fails, checked = set(), 0
    for ci, got in at.items():
        fit, check = [x for x in got if x[1] in STAND_AT], [x for x in got if x[1] in AIM_AT]
        if fit and check:
            checked += len(check)
            if (np.abs(interp([x[0] for x in check], fit) - [x[2] for x in check]) > AIM_TOL).any():
                fails.add(ci)
    rows, want = [], []
    for ci, c in enumerate(table["cells"]):
        if ci not in fails and ci not in done:
            S = np.asarray(c["samples"], float).reshape(-1, throwing.COLUMNS[side])
            rows += S.tolist()
            want += (interp(S[:, 0], at[ci]) if ci in at else np.tile(med, (len(S), 1))).tolist()
    if not rows:
        print("no cell to move: every cell moved already or dropped")
        return
    x0 = _fly(rows, side)
    d = _aim_angles(rows, x0 + np.array(want), side)
    moved = np.isfinite(d).all(axis=1)
    d[~moved] = 0.0
    cells, dropped, k = [], [], 0
    for ci, c in enumerate(table["cells"]):
        if ci in fails:
            dropped.append({key: c.get(key) for key in ("scale", "tilt", "yaw")} | {"why": "let go: aim"})
            continue
        if ci in done:
            cells.append(c)
            continue
        S = np.asarray(c["samples"], float).reshape(-1, throwing.COLUMNS[side])
        S[:, 2:4] = np.round(S[:, 2:4] + d[k:k + len(S)], 2)
        k += len(S)
        got = at.get(ci, ())
        cells.append({**c, "samples": S.tolist(), "aim": {"n": [x[0] for x in got],
                                                           "offset": [np.round(x[2], 4).tolist() for x in got]}})
    table["cells"] = cells
    table.setdefault("rejected", []).extend(dropped)
    table["aimed"] = (f"each cell's samples moved onto its real throws in {_worlds(mode)} (stand-aim): the ball let go "
                      f"at {len(STAND_AT) + len(AIM_AT)} of its safe releases, its crossing less the table's flight of "
                      f"it as held; fitted at {len(STAND_AT)}, within {AIM_TOL} m at the others or dropped; cells "
                      f"with none in the air the median offset ({med[0]:+.4f}, {med[1]:+.4f}) m")
    with open(throwing.PATHS[side], "w") as f:
        json.dump(table, f, separators=(",", ":"))
    air = moved & (x0[:, 1] > -1.0)
    err = np.abs(_fly(rows, side, d) - x0 - np.array(want))[air]
    own = sum(ci in at for ci in range(len(table["cells"]) + len(dropped)) if ci not in fails) + len(done)
    print(f"{len(runs)} cells thrown, {len(at)} with releases in the air ({mixed} stances landing on one side "
          f"only): offset y {every[:, 0].mean():+.4f} sd {every[:, 0].std():.4f}, z {every[:, 1].mean():+.4f} sd "
          f"{every[:, 1].std():.4f} m; {len(cells)} kept ({len(cells) - own} by the median), {len(dropped)} "
          f"dropped (not within {AIM_TOL} m at {checked} checked releases); samples moved {int(air.sum())} of "
          f"{len(rows)} (left: landing), their flight off the offset by at most "
          f"{err.max() if len(err) else 0.0:.4f} m")


def _worlds(mode: str) -> str:
    """A mode's worlds in words: "1+2+3+4" the peer's (its sensing seeds so); "platform+1+2+3+4" the platform's too."""
    seeds = "+".join(x for x in mode.split("+") if x != "platform")
    peer = f"the peer's world (peer_world), its sensing seeds {seeds}" if seeds else ""
    return " and ".join(x for x in ("the platform's world (platform_world)" if "platform" in mode.split("+") else "",
                                     peer) if x)


def stand_drop(side: str, mode: str, parts: list):
    """Side's table's cells thrown for real (throws-stand's parts) in mode's world: a cell with a run that fell or broke
    a limit to "rejected" (why: "let go: ..."); the cells no part measured left as they were (counted)."""
    with open(throwing.PATHS[side]) as f:
        table = json.load(f)
    runs = {}
    for p in parts:
        with open(p) as f:
            for c in json.load(f):
                runs.setdefault(tuple(c["cell"]), []).extend(c["runs"])   # (parts of several modes: all their runs)
    cells, dropped, left, why = [], [], 0, {}
    for c in table["cells"]:
        rs = runs.get((c["scale"], c["tilt"], c["yaw"]))
        if rs is None:
            left += 1
        bad = [r for r in rs or () if not r["ok"]]
        if not bad:
            cells.append(c)
            continue
        w = "fell" if any(r["fell"] or (r["zmin"] or 9.0) < STAND_MIN for r in bad) else "limits"
        why[w] = why.get(w, 0) + 1
        dropped.append({k: c.get(k) for k in ("scale", "tilt", "yaw")} | {"why": f"let go: {w}"})
    table["cells"] = cells
    table.setdefault("rejected", []).extend(dropped)
    at = "first, middle, last" + (", a quarter and three quarters in" if side == "hand" else "")
    table["let_go"] = (f"each cell thrown for real at {len(STAND_AT) + (len(AIM_AT) if side == 'hand' else 0)} of its "
                       f"safe releases ({at}), the ball let go and the legs back as a match's, in " + _worlds(mode))
    with open(throwing.PATHS[side], "w") as f:
        json.dump(table, f, separators=(",", ":"))
    print(len(runs), "cells thrown:", len(cells), "kept,", len(dropped), "dropped", why, ";", left, "not measured")


def throw_grid_part(side: str, part: int, parts: int, workers: int, out: str):
    """Part `part` of `parts` of side's grid (its scales x tilts x yaws: SIDES) measured into `out` (JSON: the kept
    cells and the rejected): calibrate_throws as an array's job (calibrate.py throws-grid; merged by grid-merge)."""
    import multiprocessing as mp
    with open(throwing.PATHS["hand"]) as f:              # a fielder's: the pitcher's motion from its own start
        table = {**json.load(f), "side": side, "legs": SIDES[side]["legs"]}
    grid = [[round(float(x), 3) for x in SIDES[side][k]] for k in ("scales", "tilts", "yaws")]
    jobs = [(s, t, y, table) for s in grid[0] for t in grid[1] for y in grid[2]][part::parts]
    with mp.get_context("fork").Pool(workers, initializer=_throw_init, initargs=(side,)) as pool:
        cells = pool.map(_throw_cell, jobs, chunksize=1)
    with open(out, "w") as f:
        json.dump({"cells": [c for c in cells if c.get("ok")],
                   "rejected": [{k: c.get(k) for k in ("scale", "tilt", "yaw", "force_n", "depth_m", "zmin",
                                                       "overspeed", "power_w", "why")}
                                for c in cells if not c.get("ok")]}, f, separators=(",", ":"))
    print(len(jobs), "cells measured into", out)


def merge_grid_cells(side: str, parts: list):
    """throws-grid's parts as side's table's cells (the hand's base motion, as calibrate_throws: every kept cell)."""
    with open(throwing.PATHS["hand"]) as f:
        table = {**json.load(f), "side": side, "legs": SIDES[side]["legs"]}
    cells, rejected = [], []
    for p in parts:
        with open(p) as f:
            got = json.load(f)
        cells += got["cells"]
        rejected += got["rejected"]
    table["cells"] = sorted(cells, key=lambda c: (c["scale"], c["tilt"], c["yaw"]))
    table["rejected"] = rejected
    with open(throwing.PATHS[side], "w") as f:
        json.dump(table, f, separators=(",", ":"))
    print(len(cells), "cells kept,", len(rejected), "rejected")


def calibrate_throws(side: str, workers: int):
    """Side's grid (its scales x tilts x yaws: SIDES) into its table (its base motion kept); cells beyond a limit left
    out."""
    import multiprocessing as mp
    with open(throwing.PATHS["hand"]) as f:              # a fielder's: the pitcher's motion from its own start
        table = {**json.load(f), "side": side, "legs": SIDES[side]["legs"]}
    grid = [[round(float(x), 3) for x in SIDES[side][k]] for k in ("scales", "tilts", "yaws")]
    jobs = [(s, t, y, table) for s in grid[0] for t in grid[1] for y in grid[2]]
    with mp.get_context("fork").Pool(workers, initializer=_throw_init, initargs=(side,)) as pool:
        cells = pool.map(_throw_cell, jobs)
    table["cells"] = [c for c in cells if c.get("ok")]
    table["rejected"] = [{k: c.get(k) for k in ("scale", "tilt", "yaw", "force_n", "depth_m", "zmin", "overspeed",
                                                "power_w", "why")}
                         for c in cells if not c.get("ok")]
    with open(throwing.PATHS[side], "w") as f:
        json.dump(table, f, separators=(",", ":"))
    print(len(table["cells"]), "cells kept,", len(table["rejected"]), "rejected")


# ------------------------------------------------------------------ the open reference's tables
# lowlevel/reference/tables.json.gz: the low level's reference skills (lowlevel/reference/pitch.py, toolkit-only, open
# robot control) measured the way a low-level player would, on the match's world with its robot as a low-level
# player's is (lowlevel/practice_world.py open=True: the OpenArbiter, placed as at a pitch: the legs held at the
# stance with the caps' gains and its static torques, FALCON the walker), each
# motion lowered by the reference's own code: the pitches' grid (the cells of the hand's table that keep the ball,
# throws.json; every SAMPLE_EVERY-th physics step's release kept as calibrate_throws keeps one) and the nine swings
# (batting's, swings.json: their contacts measured as Swing.run measures one, a swing slowed until the batter stays up
# within the power cap); a pitch cell kept within the power cap too
REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lowlevel", "reference")
REF_STILL = {"pitcher": 150, "batter": 350}     # control steps a placed robot stands before the reference's call:
                                                # the match's (its pitch at the pitch clock's 13.5 s; the batter's
                                                # swing about when a pitch comes)
REF_POST = 300                                  # control steps watched after the rows (a fall counts)
REF_SEEDS = (1, 2, 3, 4)                        # the joint sensing's seeds a swing's handoff runs under (_ref_handoff;
                                                # a match's is its seed: match.py)
HANDOFF_ROLL, HANDOFF_Z = 60.0, 0.45            # deg, m: the trunk's roll at most, its height at least, through it
_RB, _RBS = None, {}


class RefBase:
    """A role's robot in the match's world under open robot control, placed as for a pitch, standing REF_STILL steps:
    the world each measurement copies; and the reference's module. seed: its joint sensing's seed (None: Practice's)."""

    def __init__(self, role: str, seed: int | None = None):
        import importlib.util
        sys.path.insert(0, os.path.dirname(REF))
        from practice_world import ROLE, Practice
        self.sim = Practice(role, open=True)
        if seed is not None:                    # the arbiters made anew with the seed (set_control), placed again
            w = self.sim.w
            w.team.sense_seed = int(seed)
            for i in ROLE.values():
                w.set_open(i, False)
                w.set_open(i, True)
            self.sim.place()
        self.sim.step(REF_STILL[role])
        spec = importlib.util.spec_from_file_location("ref_pitch", os.path.join(REF, "pitch.py"))
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)

    def world(self):
        w, i = self.sim.w.copy(), self.sim.you
        return w, i, w.robot_state(i) | {"t": round(w.team.k * DT, 3), "k": w.team.k}

    @staticmethod
    def send(w, i, cmd) -> str | None:
        for c in cmd["cmds"] if cmd["type"] == "batch" else [cmd]:
            why = w.command(i, c, w.team.k)
            if why:
                return why
        return None


def _ref_init(role):
    global _RB, _RBS
    _RB = RefBase(role)
    _RBS = {s: RefBase(role, s) for s in REF_SEEDS} if role == "batter" else {}


def _ref_pitch_cell(cell) -> dict:
    """One cell of the pitch grid: the reference's lowering of its motion (the hand holding the ball), every physics
    step's release from the motion's swing row on while the hand holds it (n: physics steps after the motion's first
    row), kept as calibrate_throws and throwing.safe keep one (the pitcher standing within the limits and the power
    cap); a kept cell then thrown for real at STAND_AT of its releases (the hand opening, the legs back LEGS_BACK after,
    as the reference's pitch: pitch.py), standing within the limits too (as throws-stand)."""
    out = {k: cell[k] for k in ("scale", "tilt", "yaw")}
    r = _ref_pitch_run(cell)
    if "why" in r:
        return {**out, "ok": False, "why": r["why"]}
    ok, keep = r["ok"] and bool(r["keep"]), r["keep"]
    if ok:
        ns = [x[0] for x in keep]
        for n in sorted({ns[int(round(q * (len(ns) - 1)))] for q in STAND_AT}):
            g = _ref_pitch_run(cell, release=n)
            if not g.get("ok"):
                ok, out["why"] = False, f"let go at {n}: " + ("fell" if g.get("fell") else "limits")
                break
    return {**out, "ok": ok, "releases": keep, "zmin": r["zmin"], "force_n": r["force_n"], "power_w": r["power_w"]}


def _ref_pitch_run(cell, release: int | None = None) -> dict:
    """The cell's motion lowered by the reference, the ball held through (its releases sampled: "keep"), or (release)
    let go that many physics steps after the motion's first row with the legs back LEGS_BACK after (pitch.pitch's
    plan); "ok": the pitcher standing within the limits and the power cap."""
    B = _RB
    w, i, st = B.world()
    T = B.mod.T
    Q, lead = B.mod.lead_in(np.asarray(st["targets"], float)[12:29], B.mod._motion(cell), T["pitch"]["lead_s"])
    k0 = st["k"] + T["still"]
    if release is None:
        cmd = B.mod._batch("pitcher", st, Q, k0)
    else:
        m = lead * SUB + _wn(release)
        cmd = B.mod._batch("pitcher", st, Q, k0, m * DT / SUB, k0 - (-m // SUB) + B.mod.LEGS_BACK)
    why = B.send(w, i, cmd)
    if why:
        return {"why": why}
    n0 = w.step_n + (k0 - w.team.k + lead) * SUB
    n_from = n0 + T["pitch"]["swing_row"] * SUB
    team, d = w.team, w.data
    yaw0, pelvis = team.heading(i), team.rigs[i].base_body
    samples, lost, zmin, pw = [], [], 9.0, [0.0, 0.0]

    def probe(n):
        if w.hands.holder is None and not lost:
            lost.append(_tn(n - n0))
        if n > n_from and w.hands.holder is not None:
            v = w.ball_vel()
            sp = float(np.linalg.norm(v))
            if sp > 2.0:
                el = math.degrees(math.asin(np.clip(v[2] / sp, -1, 1)))
                az = (math.degrees(math.atan2(v[1], v[0]) - yaw0) + 180) % 360 - 180
                turn = math.degrees((team.heading(i) - yaw0 + math.pi) % (2 * math.pi) - math.pi)
                samples.append((_tn(n - n0), round(sp, 3), round(el, 2), round(az, 2), w.hands.finger_load(i), turn))
    fell = False
    for _ in range(k0 - w.team.k + len(Q) + REF_POST):
        w.step(probe)
        pw = metered(w, i, pw)
        zmin = min(zmin, float(d.xpos[pelvis][2]))
        fell |= w.fallen(i)
    col = [team.rigs[i].self_collisions(), team.tool_col[i].summary()]
    force, depth = max(x["peak_force_10ms_n"] for x in col), max(x["max_depth_m"] for x in col)
    end = (lost[0] if lost else 10 ** 9) - throwing.HOLD_MARGIN
    keep = [list(x[:4]) for x in samples[::EVERY] if x[4] <= throwing.SAFE_LOAD["hand"] and x[0] <= end and
            x[1] >= KEEP_SPEED and KEEP_EL[0] <= x[2] <= KEEP_EL[1] and abs(x[5]) <= SIDES["hand"]["turn"]]
    ok = not fell and zmin >= STAND_MIN and force <= FORCE_N and depth <= DEPTH_M and power_pen(pw) == 0.0
    return {"ok": ok, "fell": fell or zmin < STAND_MIN, "keep": keep, "zmin": round(zmin, 3),
            "force_n": round(force, 1), "power_w": [round(x, 1) for x in pw]}


def _ref_run(B: RefBase, rows, height: float, y: float, legs=None) -> dict:
    """Swing rows (and its legs' offsets from the stance per row: legs; None, held) through the reference's lowering
    in B's world (open control): the contact measured as Swing.run measures one about its target (height, y), its
    lowest pelvis, the hands' gap on the bat, a fall, its power."""
    w, i, st = B.world()
    Q, lead = B.mod.lead_in(np.asarray(st["targets"], float)[12:29], rows)
    k0 = st["k"] + 2 + lead                              # the swing's first row
    off = None if legs is None else np.vstack([np.zeros((lead, 12)), legs])
    why = B.send(w, i, B.mod._batch("batter", st, Q, st["k"] + 2, legs=off))
    if why:
        return {"why": why}
    team, d, m = w.team, w.data, w.model
    sweet, knob, tip = (m.site(R.prefix(i) + n).id for n in ("bat_sweet", "bat_knob", "bat_tip"))
    palm, grip = m.site(R.prefix(i) + "right_palm").id, m.site(R.prefix(i) + "bat_rgrip").id
    pelvis = team.rigs[i].base_body
    vel, best, zmin, gap, fell, pw = np.zeros(6), (-1e9, None), 9.0, 0.0, False, [0.0, 0.0]
    for _ in range(len(Q) + REF_POST + 2):
        w.step()
        pw = metered(w, i, pw)
        zmin = min(zmin, float(d.xpos[pelvis][2]))
        fell |= w.fallen(i)
        gap = max(gap, float(np.linalg.norm(d.site_xpos[palm] - d.site_xpos[grip])))
        a = d.site_xpos[tip] - d.site_xpos[knob]
        a /= np.linalg.norm(a)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, sweet, vel, 0)
        v, p = vel[3:].copy(), d.site_xpos[sweet].copy()
        vn = float(np.linalg.norm(v - (v @ a) * a))
        c = {"t": round((team.k - k0) * DT, 3), "x": round(float(p[0]), 4), "y": round(float(p[1]), 4),
             "z": round(float(p[2]), 4)}
        sq = math.degrees(math.atan2(a[1], a[0])) + 90.0
        bat = math.degrees(math.asin(np.clip(a[2], -1, 1)))
        climb = math.degrees(math.asin(np.clip(v[2] / max(float(np.linalg.norm(v)), 1e-9), -1, 1)))
        viol = max(0.0, abs(c["z"] - height) - 0.02) / 0.02 + max(0.0, abs(sq) - SQUARE) / 5 + \
            max(0.0, -bat - 45) / 10 + max(0.0, bat - 25) / 10 + max(0.0, -c["x"]) / 0.05 + \
            max(0.0, abs(c["y"] - y) - 0.03) / 0.02 + max(0.0, c["t"] - CONTACT_MAX) / 0.02 + \
            max(0.0, CLIMB[0] - climb) / 5 + max(0.0, climb - CLIMB[1]) / 5
        if team.k - k0 > 0 and vn - 10.0 * viol > best[0]:
            best = (vn - 10.0 * viol, {**c, "speed": round(vn, 3)})
    return {"contact": best[1], "zmin": round(zmin, 3), "grip_m": round(gap, 4), "fell": fell,
            "power_w": [round(x, 1) for x in pw]}


def _ref_handoff(B: RefBase, rows, legs, t_contact: float) -> dict:
    """Swing rows (legs' offsets: legs) through the reference's lowering in B's world handed over as in a match: the
    legs released after the rows (no walking policy: the stance's hold), at its contact (t_contact s after its first
    row) the bat dropped and a walk_plan to first asked (refused with no walking policy), then REF_POST control steps:
    a fall, the trunk's largest roll (deg) and lowest height, the walk_plan's answer."""
    w, i, st = B.world()
    Q, lead = B.mod.lead_in(np.asarray(st["targets"], float)[12:29], rows)
    kc = st["k"] + 2 + lead + int(round(t_contact / DT))
    off = None if legs is None else np.vstack([np.zeros((lead, 12)), legs])
    why = B.send(w, i, B.mod._batch("batter", st, Q, st["k"] + 2, legs=off))
    if why:
        return {"why": why}
    d, torso = w.data, w.team.torso[i]
    roll, z, fell, walk = 0.0, 9.0, False, None
    for _ in range(len(Q) + REF_POST + 2):
        if w.team.k == kc:
            w.drop_bat()
            walk = w.command(i, {"type": "walk_plan", "goal": [*F.base_xy(1), 3.0]}, w.team.k) or "taken"
        w.step()
        T = d.xmat[torso].reshape(3, 3)
        roll, z = max(roll, abs(math.degrees(math.atan2(T[2, 1], T[2, 2])))), min(z, float(d.xpos[torso][2]))
        fell |= w.fallen(i)
    return {"fell": fell, "roll_deg": round(roll, 1), "trunk_z": round(z, 3), "walk_plan": walk}


def _handoff_ok(h: dict) -> bool:
    return "why" not in h and not h["fell"] and h["roll_deg"] <= HANDOFF_ROLL and h["trunk_z"] >= HANDOFF_Z


def _ref_swing(args) -> dict:
    """One of the grid's swings through the reference's lowering (_ref_run, its legs' offsets too), slowed (rows and
    legs alike) in steps of 5 % until the batter stays up, keeps the bat in both hands and keeps the power cap, and
    stays up handed over as in a match under every seed of REF_SEEDS (_ref_handoff): its rows, legs and contact,
    measured about its own target (height, y)."""
    s, (height, y) = args
    base = np.asarray(s["rows"], float)
    base_legs = np.asarray(s["legs"], float) if s.get("legs") else None
    for k in range(0, 31, 5):
        rows = stretch(base, 1.0 + 0.01 * k) if k else base
        legs = None if base_legs is None else stretch(base_legs, 1.0 + 0.01 * k) if k else base_legs
        r = _ref_run(_RB, rows, height, y, legs)
        if "why" in r:
            return {"ok": False, "why": r["why"]}
        best = r["contact"]
        ok = not r["fell"] and r["grip_m"] <= GRIP_M and best is not None and power_pen(r["power_w"]) == 0.0
        hand = [_ref_handoff(B, rows, legs, best["t"]) for B in _RBS.values()] if best else []
        ok = ok and all(_handoff_ok(h) for h in hand)
        if ok or k == 30:
            return {"ok": ok, "slowed": round(1.0 + 0.01 * k, 2), "rows": np.round(rows, 4).tolist(),
                    "legs": None if legs is None else np.round(legs, 4).tolist(),
                    "contact": {key: best[key] for key in ("t", "y", "z")} if best else None,
                    "speed": best["speed"] if best else None, "zmin": r["zmin"], "grip_m": r["grip_m"],
                    "power_w": r["power_w"], "handoff": {
                        "fell": sum(h.get("fell", True) for h in hand),
                        "roll_deg": max((h.get("roll_deg", 180.0) for h in hand), default=None),
                        "trunk_z": min((h.get("trunk_z", 0.0) for h in hand), default=None),
                        "walk_plan": sorted({str(h.get("walk_plan", h.get("why"))) for h in hand})}}


def _bail_watch(w: World, i: int) -> dict:
    """Robot i's trunk in world w over BAIL_POST steps: how far it moved from where it stood by BAIL_BY (back from the
    plate, down), and a fall."""
    torso, back = w.team.torso[i], -np.array([math.cos(w.team.heading(i)), math.sin(w.team.heading(i)), 0.0])
    p0, d, fell = w.data.xpos[torso].copy(), None, False
    for k in range(1, BAIL_POST + 1):
        w.step()
        fell |= w.fallen(i)
        if k == round(BAIL_BY / DT):
            d = w.data.xpos[torso] - p0
    return {"moved": round(float(np.linalg.norm(d)), 3), "back": round(float(d @ back), 3),
            "down": round(float(-d[2]), 3), "fell": fell}


def bail():
    """bail.json and the open reference's tables' "bail": the batter's bail (batting.bail_plan) by leg IK from its
    stance in the box (Swing's world: placed, at its load), its pelvis BAIL_BACK back from the plate and BAIL_DOWN
    down over BAIL_S, the waist leaning BAIL_LEAN forward; run as the platform lowers it and as the open reference
    does (open control), each standing with its trunk BAIL_M from where it stood by BAIL_BY, or nothing is written."""
    import gzip
    w = platform_world(1)
    w.place(R.BATTER, *STAND)
    w.settle()
    w.stand_ready()
    K, h, n = LegIK(w, R.BATTER), w.team.heading(R.BATTER), int(round(BAIL_S / DT))
    move = np.array([-BAIL_BACK * math.cos(h), -BAIL_BACK * math.sin(h), -BAIL_DOWN])
    q, legs, lean = K.q0.copy(), [], []
    for r in range(n):
        s = float(minjerk((r + 1) / n))
        q = K.solve(K.p0 + s * move, K.quat0, K.foot0, q)
        legs.append(np.round(q - K.q0, 4).tolist())
        lean.append(round(BAIL_LEAN * s, 4))
    data = {"legs": legs, "lean": lean, "hold": BAIL_HOLD,
            "pelvis": {"back": BAIL_BACK, "down": BAIL_DOWN, "s": BAIL_S, "lean": BAIL_LEAN}}
    team, arb = w.team, w.team.arbs[R.BATTER]
    plan = batting.bail_plan(arb, arb.target()[12:29], team.k + 2, data)
    why = next(filter(None, (team.command(R.BATTER, c) for c in batting.commands(team, R.BATTER, plan))), None)
    platform = {"why": why} if why else _bail_watch(w, R.BATTER)
    B = RefBase("batter")
    path = simplify.table(os.path.join(REF, "tables.json.gz"))   # RCB_BB_PHYS_MS: simplify.py
    with gzip.open(path, "rt") as f:
        T = json.load(f)
    T["bail"] = {"legs": legs, "lean": lean, "hold": BAIL_HOLD}
    B.mod.T = T
    w, i, st = B.world()
    why = B.send(w, i, B.mod.bail(state=st, spec=None))
    reference = {"why": why} if why else _bail_watch(w, i)
    print("platform", platform, "reference", reference)
    if any(r.get("why") or r["fell"] or r["moved"] < BAIL_M for r in (platform, reference)):
        raise RuntimeError("the bail falls or moves too little: nothing written")
    with open(batting.BAIL_PATH, "w") as f:
        json.dump({**data, "measured": {"platform": platform, "reference": reference}}, f, separators=(",", ":"))
    with gzip.open(path, "wt") as f:
        json.dump(T, f, separators=(",", ":"))
    print("written", batting.BAIL_PATH, path)


REF_GRID = (np.round(np.arange(0.45, 0.951, 0.05), 3), np.round(np.arange(-0.4, 0.051, 0.05), 3),
            np.round(np.r_[np.arange(-0.75, -0.199, 0.05), np.arange(-0.175, 0.201, 0.025)], 3))
#                                               the reference's pitch grid (scales, tilts, yaws: rebase)


def reference_tables(workers: int, rebase: bool = False, pitch_only: bool = False):
    """lowlevel/reference/tables.json.gz measured anew under open robot control (the section's comment): the pitch
    grid's cells kept where the pitcher stays up within the limits and the power cap with releases kept; the grid's
    swings slowed as needed. rebase: the pitch's base motion the hand table's (throws.json, after its throw-base), its grid all of REF_GRID.
    pitch_only: the pitch's cells only, the swings kept as they are (the pitcher's settled state changed alone).
    A swing that keeps no limit within 30 % (handed over too: _ref_swing) is the reference's own swing at its place if
    that one keeps them, else the nearest one that does (the blend's grid keeps its size)."""
    import gzip
    import multiprocessing as mp
    path = simplify.table(os.path.join(REF, "tables.json.gz"))   # RCB_BB_PHYS_MS: simplify.py
    with gzip.open(path, "rt") as f:
        T = json.load(f)
    if rebase:
        with open(throwing.PATHS["hand"]) as f:
            H = json.load(f)
        T["pitch"].update({k: H[k] for k in ("base", "swing_row", "lead_s")},
                          cells=[{"scale": float(a), "tilt": float(b), "yaw": float(c)} for a in REF_GRID[0]
                                 for b in REF_GRID[1] for c in REF_GRID[2]])
        with gzip.open(path, "wt") as f:          # the reference's module (its workers) reads the new base
            json.dump(T, f, separators=(",", ":"))
    t0 = time.time()
    with mp.get_context("fork").Pool(workers, initializer=_ref_init, initargs=("pitcher",)) as pool:
        cells = pool.map(_ref_pitch_cell, T["pitch"]["cells"], chunksize=4)
    kept = [{k: c[k] for k in ("scale", "tilt", "yaw", "releases")} for c in cells if c.get("ok")]
    print(f"pitch: {len(kept)} of {len(cells)} cells kept ({sum(len(c['releases']) for c in kept)} releases), "
          f"{time.time() - t0:.0f} s", flush=True)
    if pitch_only:
        T["pitch"]["cells"] = kept
        with gzip.open(path, "wt") as f:
            json.dump(T, f, separators=(",", ":"))
        print("written", path, "(the pitch only)")
        return
    jobs = [(s, (s["contact"]["z"], s["contact"]["y"])) for row in batting.GRID for s in row]   # swings.json's
    n = len(batting.GRID[0])
    old = [s for row in T["swing"] for s in row]            # the reference's swings so far (same grid)
    with mp.get_context("fork").Pool(min(workers, len(jobs)), initializer=_ref_init, initargs=("batter",)) as pool:
        swings = pool.map(_ref_swing, jobs)
        for (s, target), r in zip(jobs, swings):
            print("swing", target, {k: r.get(k) for k in ("ok", "slowed", "contact", "speed", "zmin", "grip_m",
                                                          "power_w", "handoff", "why")})
        bad = [k for k, r in enumerate(swings) if not r["ok"]]
        again = pool.map(_ref_swing, [(old[k], (old[k]["contact"]["z"], old[k]["contact"]["y"])) for k in bad])
    for k, r in zip(bad, again):                            # a swing keeping no limit: the reference's own there
        print("kept the reference's swing at", divmod(k, n) if r["ok"] else "none at", divmod(k, n),
              {key: r.get(key) for key in ("slowed", "contact", "speed", "handoff")})
        if r["ok"]:
            swings[k] = r
    good = [k for k, r in enumerate(swings) if r["ok"]]
    if not good:
        raise RuntimeError("no swing keeps every limit handed over: tables not written")
    for k in [k for k, r in enumerate(swings) if not r["ok"]]:    # else the nearest one that keeps them
        g = min(good, key=lambda j: (abs(j // n - k // n) + abs(j % n - k % n), j))
        print("the swing at", divmod(k, n), "replaced by the one at", divmod(g, n))
        swings[k] = swings[g]
    if any(r.get("contact") is None for r in swings):
        raise RuntimeError("a swing has no contact: tables not written")
    T["swing"] = [[{"rows": r["rows"], "contact": r["contact"], **({"legs": r["legs"]} if r["legs"] else {})}
                   for r in swings[k:k + n]]
                  for k in range(0, len(swings), n)]
    T["pitch"]["cells"] = kept
    T["control"] = ("open robot control (OpenArbiter: the waist and arms at the platform's gains, the legs held as placed at "
                    "the stance with the caps' gains and its static torques; FALCON the walker): calibrate.py reference")
    with gzip.open(path, "wt") as f:
        json.dump(T, f, separators=(",", ":"))
    print("written", path, f"{time.time() - t0:.0f} s")


def rows_ctrl(rows, hold: int = 0, k: int = 2) -> list:
    """Rows of one control step (row j held over step j) as rows of a
    control step k times as long, reached at the same times: the first `hold` rows (a constant hold) every k-th, then
    rows hold + k - 1, hold + 2k - 1, ... and the last row (the motion's end) if it falls between."""
    R = np.asarray(rows, float)
    if R.ndim == 0 or not len(R):
        return np.asarray(rows).tolist()
    out = [R[:hold][::k]] if hold else []
    tail = R[hold:]
    out.append(tail[k - 1::k])
    if len(tail) % k:
        out.append(tail[-1:])
    return np.round(np.concatenate(out), 6).tolist()


LEAD_20 = 1.2                                   # s: a table throw's lead-in at the 20 ms step (min-jerk from the set
                                                # position to the load pose; 0.5 s at 10 ms): each row's step of the
                                                # throwing arm jolts the held ball, at 0.5 s 44 N against the hold's
                                                # SLIP_N 30 (10 ms: 27 N), at 1.2 s 23 N (task 46)


def ctrl20():
    """The 2 ms, 10 ms tables as 2 ms, 20 ms ones (task 46; RCB_BB_CTRL_MS=20, simplify.table: NAME_20ms.EXT), their
    rows every other one at the same times (rows_ctrl), their step indices halved; the rest (cells, releases, samples,
    contacts in s or 1 ms steps) as they were, to be run again in the 20 ms world (throws-check, swings-check, quick,
    hop, catcher, reference, bail): python3 calibrate.py ctrl20."""
    import gzip
    import shutil
    assert simplify.CTRL_MS == 20 and simplify.PHYS_MS == 2, "RCB_BB_CTRL_MS=20 at 2 ms"
    here = os.path.dirname(os.path.abspath(__file__))
    src = lambda name: os.path.join(here, name.replace(".", "_2ms.", 1))
    dst = lambda name: simplify.table(os.path.join(here, name))
    for name in ("throws.json", "throws_peer.json", "throws_fielder.json"):
        T = json.load(open(src(name)))
        a = int(T["swing_row"])
        T["base"], T["swing_row"] = rows_ctrl(T["base"], a), -(-a // 2)
        T["ctrl_ms"], T["lead_s"] = 20, max(float(T["lead_s"]), LEAD_20)
        json.dump(T, open(dst(name), "w"), separators=(",", ":"))
    Q = json.load(open(src("throws_quick.json")))
    Q["base"], Q["drive_k"], Q["ctrl_ms"] = rows_ctrl(Q["base"]), (int(Q["drive_k"]) + 1) // 2 - 1, 20
    for r in Q["releases"].values():
        if r.get("turn") is not None:
            r["turn"] = r["turn"][1::2]
    json.dump(Q, open(dst("throws_quick.json"), "w"), separators=(",", ":"))
    S = json.load(open(src("swings.json")))
    for sw in S["swings"]:
        sw["rows"] = rows_ctrl(sw["rows"])
        if sw.get("legs") is not None:
            sw["legs"] = rows_ctrl(sw["legs"])
    S["ctrl_ms"] = 20
    json.dump(S, open(dst("swings.json"), "w"), separators=(",", ":"))
    shutil.copyfile(src("catcher.npz"), dst("catcher.npz"))
    B = json.load(open(os.path.join(here, "bail.json")))
    B["legs"], B["lean"] = rows_ctrl(B["legs"]), rows_ctrl(B["lean"])
    json.dump(B, open(dst("bail.json"), "w"), indent=None, separators=(",", ":"))
    ref = os.path.join(REF, "tables.json.gz")
    T = json.load(gzip.open(ref.replace(".json", "_2ms.json")))
    a = int(T["pitch"]["swing_row"])
    T["pitch"]["base"], T["pitch"]["swing_row"] = rows_ctrl(T["pitch"]["base"], a), -(-a // 2)
    T["pitch"]["lead_s"] = max(float(T["pitch"]["lead_s"]), LEAD_20)
    for sw in T["swing"]:
        for e in (sw if isinstance(sw, list) else [sw]):
            e["rows"] = rows_ctrl(e["rows"])
            if e.get("legs") is not None:
                e["legs"] = rows_ctrl(e["legs"])
    T["bail"]["legs"], T["bail"]["lean"] = rows_ctrl(T["bail"]["legs"]), rows_ctrl(T["bail"]["lean"])
    T["still"], T["sub"], T["ctrl_ms"] = int(round(T["still"] / 2)), int(T["sub"]) * 2, 20
    with gzip.open(simplify.table(ref), "wt") as f:
        json.dump(T, f, separators=(",", ":"))
    print("ctrl20: written", [os.path.basename(dst(n)) for n in ("throws.json", "throws_peer.json",
          "throws_fielder.json", "throws_quick.json", "swings.json", "catcher.npz", "bail.json")],
          os.path.basename(simplify.table(ref)))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    kind = sys.argv[1]
    if kind == "ctrl20":
        ctrl20()
        sys.exit()
    if kind == "reference":
        reference_tables(int(sys.argv[2]) if len(sys.argv) > 2 else 4, "--rebase" in sys.argv[3:],
                         "--pitch" in sys.argv[3:])
        sys.exit()
    if kind == "bail":
        bail()
        sys.exit()
    if kind == "swings-check":
        swings_check(int(sys.argv[2]) if len(sys.argv) > 2 else 4,       # [WORKERS] [platform,exact,SEED...]
                     [None if x == "platform" else x if x == "exact" else int(x) for x in sys.argv[3].split(",")]
                     if len(sys.argv) > 3 else (None,))
        sys.exit()
    if kind == "swings-valid":
        swings_valid(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
        sys.exit()
    if kind == "throws-check":                 # throws-check hand PART PARTS WORKERS OUT.json (an array's job)
        throws_check(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6],
                     sys.argv[7].split(",") if len(sys.argv) > 7 else ("platform",),
                     json.load(open(sys.argv[8])) if len(sys.argv) > 8 else None)
        sys.exit()
    if kind == "throws-stand":                 # throws-stand hand PART PARTS WORKERS OUT.json MODE (an array's job)
        throws_check(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], (sys.argv[7],),
                     fn=_stand_cell)
        sys.exit()
    if kind == "stand-aim":                    # stand-aim hand MODE STAND.json ... (after stand-drop)
        stand_aim(sys.argv[2], sys.argv[3], sys.argv[4:])
        sys.exit()
    if kind == "stand-drop":                   # stand-drop hand MODE STAND.json ...
        stand_drop(sys.argv[2], sys.argv[3], sys.argv[4:])
        sys.exit()
    if kind == "settled":
        settled()
        sys.exit()
    if kind == "hop":                          # hop [WORKERS]: throws_quick.json's bounce map (hop_fit)
        hop_fit(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
        sys.exit()
    if kind == "quick":                        # quick [WORKERS]: throws_quick.json's releases (quick_releases)
        quick_releases(int(sys.argv[2]) if len(sys.argv) > 2 else 4,       # [WORKERS] [runner,falcon]
                       tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ("runner", "falcon"))
        sys.exit()
    if kind == "quick-stand":                  # quick-stand [WORKERS] [LEGS] [COUNT]
        quick_stand(int(sys.argv[2]) if len(sys.argv) > 2 else 4, sys.argv[3] if len(sys.argv) > 3 else "runner",
                    int(sys.argv[4]) if len(sys.argv) > 4 else 5)
        sys.exit()
    if kind == "catcher":
        import catching
        catching.calibrate(int(sys.argv[2]) if len(sys.argv) > 2 else 4, sys.argv[3:] or tuple(catching.PARTS))
        sys.exit()
    if kind == "catcher-table":                # catcher-table PART PARTS WORKERS OUT.npz (an array's job)
        import catching
        np.savez_compressed(sys.argv[5], **catching.table(int(sys.argv[4]), int(sys.argv[2]), int(sys.argv[3])))
        sys.exit()
    if kind == "catcher-merge":                # catcher-merge OUT.npz ...: the parts' table into catcher.npz
        import catching
        with np.load(catching.PATH) as z:
            out = {k: z[k] for k in z.files}
        parts = []
        for f in sys.argv[2:]:
            with np.load(f) as z:
                parts.append({k: z[k] for k in z.files})
        catching.save({**out, **catching.table_arrays(parts)})
        sys.exit()
    if kind == "throws":
        calibrate_throws(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
        sys.exit()
    if kind == "throws-part":                  # throws-part hand PART PARTS WORKERS OUT.json (an array's job)
        throw_cells_part(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
        sys.exit()
    if kind == "throws-zone":                  # throws-zone hand PART PARTS WORKERS OUT.json (an array's job)
        throw_cells_part(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], zone=True)
        sys.exit()
    if kind == "throws-grid":                  # throws-grid hand PART PARTS WORKERS OUT (an array's job)
        throw_grid_part(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
        sys.exit()
    if kind == "grid-merge":                   # grid-merge hand OUT.json ...
        merge_grid_cells(sys.argv[2], sys.argv[3:])
        sys.exit()
    if kind == "throws-update":                # throws-update hand MODE CHECK.json ...
        update_throw_cells(sys.argv[2], sys.argv[3], sys.argv[4:])
        sys.exit()
    if kind == "throws-merge":                 # throws-merge hand OUT.json ...
        merge_throw_cells(sys.argv[2], sys.argv[3:])
        sys.exit()
    if kind == "throw-base":
        optimise_throw(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 100,
                       int(sys.argv[4]) if len(sys.argv) > 4 else 4)
        sys.exit()
    if kind == "swing-legs":                   # swing-legs HEIGHT Y GENS WORKERS OUT.json [SEED] (an array's task)
        swing_legs(float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6],
                   int(sys.argv[7]) if len(sys.argv) > 7 else 1, float(sys.argv[8]) if len(sys.argv) > 8 else None)
        sys.exit()
    if kind == "swings-merge":                 # swings-merge OUT.json ...
        fresh = sys.argv[2] == "--fresh"
        swings_merge(sys.argv[2 + fresh:], fresh)
        sys.exit()
    height, y = float(sys.argv[2]), float(sys.argv[3])
    gens = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    start = sys.argv[6] if len(sys.argv) > 6 else None
    if kind == "swing":
        (f, u, res), S = optimise_swing(height, y, gens, workers, start)
        save_swing(S, u, S.run(S.rows(u)))
        print("saved", height, y, res)
