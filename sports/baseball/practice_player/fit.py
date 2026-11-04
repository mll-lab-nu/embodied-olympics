"""The practice partner's motions, fitted offline in the public world (world.py, match.py, lowcmd.py: the files a
seat's practice sandbox holds; never imported by the partner itself): its pitch and its swings, each a joint plan of its own design driven through the low level's commands, as a player's.
Writes practice_player/motions.json (10 ms control steps) or motions_20ms.json (20 ms; the partner reads only that).

    python3 sports/baseball/practice_player/fit.py pitch|swing|catch|all [--out practice_player/motions.json]

Run from the repository root (the sport's directory and framework/ on the path; MuJoCo 3.3.7)."""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
REPO = SPORT.parents[1]
for p in (REPO / "framework", REPO, SPORT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

from world import DT  # noqa: E402  (the control step: s)
from partner import motions_file  # noqa: E402
PLAN_GAP = max(1, int(round(0.02 / DT)))         # control steps between a robot's plans (20 ms)
_BASE: dict = {}


def base(first="A"):
    """A duel at the low level placed for its first pitch (built once): side `first` bats, the other fields."""
    if first not in _BASE:
        from core.episode import load_plugin
        from core.sport import MatchConfig
        sport = load_plugin(str(SPORT / "plugin.py"))
        cfg = MatchConfig(sport="baseball", format="duel", seats=("A", "B"), seed=1, first=first, action_level="low")
        _BASE[first] = (sport, sport.build(cfg))
    sport, m = _BASE[first]
    memo = {id(mod): mod for mod in list(sys.modules.values()) if mod is not None}
    m2 = copy.deepcopy(m, memo)

    class Still:                                     # no release scatter (D9): the motion itself
        def normal(self, size=None):
            return 0.0 if size is None else np.zeros(size)
    m2.scatter = {s: Still() for s in m2.scatter}
    return sport, m2


def act(sport, m, seat, body):
    """A low-level command as the match takes a player's (parse, lower, apply): its reply."""
    from core.sport import parse_action
    layer = sport.action_layer("low")
    cmd = parse_action(layer, seat, body, m, {})
    low, _ = layer.lower(seat, cmd, None, m)
    return m.apply(seat, low)


def minjerk(q0, q1, sec):
    """Rows of a minimum-jerk move from q0 to q1 over `sec` s (any duration: the last row reaches q1)."""
    n = max(1, int(math.ceil(sec / DT - 1e-9)))
    s = np.minimum(1.0, np.arange(1, n + 1) * DT / sec)[:, None]
    f = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    return np.asarray(q0) + (np.asarray(q1) - np.asarray(q0)) * f


def rows(keys, start):
    """Joint rows from `start` through keyframes [(q, seconds), ...] (minimum jerk between them)."""
    out, q = [], np.asarray(start, float)
    for qk, sec in keys:
        out.append(minjerk(q, qk, sec))
        q = np.asarray(qk, float)
    return np.vstack(out)


# ------------------------------------------------------------------------------------------------- kinematics
class Body:
    """Forward kinematics of robot i of a match's world (its pelvis and legs as they are; the waist and arms set):
    the left palm's bat (as the match welds it: PALM, GRIP), the right palm, the glove's pocket."""

    def __init__(self, m, i):
        import mujoco
        import robots as R
        self.mj, self.R = mujoco, R
        self.W, self.i = m.W, i
        self.model = m.W.model
        self.data = copy.deepcopy(m.W.data)
        arb = m.W.team.arbs[i]
        self.qadr = np.asarray(arb.qadr)
        p = R.prefix(i)
        self.lw = self.model.body(p + "left_wrist_yaw_link").id
        self.rpalm = self.model.site(p + "right_palm").id
        self.pocket = self.model.site(p + "pocket").id if i in R.DEFENCE else None
        self.lo = self.model.jnt_range[self.model.dof_jntid[np.asarray(arb.vadr)]][:, 0]
        self.hi = self.model.jnt_range[self.model.dof_jntid[np.asarray(arb.vadr)]][:, 1]

    def set(self, q17, bat=False):
        self.data.qpos[self.qadr[12:]] = q17
        self.mj.mj_kinematics(self.model, self.data)
        if bat:                                      # the bat's free body where the left palm holds it
            d, R = self.data, self.R
            Rw = d.xmat[self.lw].reshape(3, 3)
            q = np.zeros(4)
            self.mj.mju_mulQuat(q, d.xquat[self.lw], np.array(R.GRIP))
            a = self.W.batq
            d.qpos[a:a + 3] = d.xpos[self.lw] + Rw @ np.array(R.PALM)
            d.qpos[a + 3:a + 7] = q
            self.mj.mj_kinematics(self.model, self.data)

    def geoms(self, *parts):
        """The robot's self-collision geoms whose names contain one of `parts` (the bat's: bat_)."""
        p = self.R.prefix(self.i)
        out = []
        for g in range(self.model.ngeom):
            n = self.mj.mj_id2name(self.model, self.mj.mjtObj.mjOBJ_GEOM, g) or ""
            if (n.startswith(p) and "_sc" in n and any(x in n for x in parts)) or \
                    ("bat_" in parts and n.startswith(self.R.BAT_P + "bat_")):
                out.append(g)
        return out

    def clearance(self, a, b, margin=0.03):
        """Penetration of the pairs (a x b) into `margin` (m, >= 0 each)."""
        out = []
        ft = np.zeros(6)
        for g1 in a:
            for g2 in b:
                dist = self.mj.mj_geomDistance(self.model, self.data, g1, g2, margin, ft)
                out.append(max(0.0, margin - dist))
        return np.asarray(out)

    def bat(self):
        """(knob, axis, sweet, right grip point) of the bat in the left palm."""
        d, R = self.data, self.R
        Rw = d.xmat[self.lw].reshape(3, 3)
        q = np.zeros(4)
        self.mj.mju_mulQuat(q, d.xquat[self.lw], np.array(R.GRIP))
        Rb = np.zeros(9)
        self.mj.mju_quat2Mat(Rb, q)
        Rb = Rb.reshape(3, 3)
        origin = d.xpos[self.lw] + Rw @ np.array(R.PALM)
        knob = origin + Rb @ np.array([0.0, 0.0, R.BAT["grip_left"]])
        axis = -Rb[:, 2]
        return knob, axis, knob + R.SWEET * axis, knob + R.BAT["grip_right"] * axis

    def rpalm_pos(self):
        return self.data.site_xpos[self.rpalm].copy()

    def pocket_pose(self):
        d = self.data
        return d.site_xpos[self.pocket].copy(), d.site_xmat[self.pocket].reshape(3, 3).copy()


def solve(body, q0, resid, free, iters=60, reg=0.02, step=0.5):
    """Damped Gauss-Newton on the joints `free` (indices into the 17) of q0: minimise |resid(q)|^2 + reg |q - q0|^2
    within the joint ranges."""
    q = np.array(q0, float)
    lo, hi = body.lo[12:], body.hi[12:]
    for _ in range(iters):
        r = np.concatenate([resid(q), reg * (q - q0)[free]])
        J = np.zeros((len(r), len(free)))
        for j, f in enumerate(free):
            dq = np.zeros(17)
            dq[f] = 1e-4
            J[:, j] = (np.concatenate([resid(q + dq), reg * (q + dq - q0)[free]]) - r) / 1e-4
        dx = np.linalg.lstsq(J.T @ J + 1e-4 * np.eye(len(free)), -J.T @ r, rcond=None)[0]
        q[free] = np.clip(q[free] + step * dx, lo[free] + 0.02, hi[free] - 0.02)
        if np.linalg.norm(dx) < 1e-5:
            break
    return q, float(np.linalg.norm(resid(q)))


# ------------------------------------------------------------------------------------------------- the pitch
PITCH_ARM = {"sr": -0.3, "sy": -0.5, "el": 1.5, "wr": 1.1}     # the throwing arm straight down, its palm facing the
PITCH_BACK, PITCH_FWD = 1.6, -1.2                               # swing (underhand): shoulder pitch back, then through
PITCH_T = (0.6, 0.25, 0.4)                                      # s: the back swing, the swing, the hold


def pitch_rows(waist: float = 0.0, start=None, swing_s: float | None = None):
    """The partner's underhand pitch from the set position: the throwing arm swung back (shoulder pitch PITCH_BACK),
    then forward through the bottom (PITCH_FWD) in PITCH_T[1] s, the waist turned by `waist` (the aim's heading)."""
    import robots as R
    S = np.asarray(R.SET if start is None else start, float)

    def arm(sp):
        q = S.copy()
        q[0] = waist
        q[10:17] = [sp, PITCH_ARM["sr"], PITCH_ARM["sy"], PITCH_ARM["el"], PITCH_ARM["wr"], 0.0, 0.0]
        return q
    return rows([(arm(PITCH_BACK), PITCH_T[0]), (arm(PITCH_FWD), swing_s or PITCH_T[1]), (arm(PITCH_FWD), PITCH_T[2])],
                S)


def pitch_trial(waist: float, t_open: float, swing_s: float | None = None) -> dict | None:
    """One pitch of the plan with its hand opening t_open s after row 0 (no scatter): the release and the crossing."""
    import robots as R
    sport, m = base("A")
    for _ in range(PLAN_GAP):                        # the placing's own plan: one plan per 20 ms
        m.step()
    q = pitch_rows(waist, swing_s=swing_s)
    act(sport, m, "B", {"type": "plan", "entity": "pitcher", "groups": ["waist", "arms"], "q": q.tolist(),
                        "open": round(t_open, 3)})
    rel = None
    for _ in range(len(q) + 120):
        m.step()
        if rel is None and m.W.hands.released is not None:
            v = m.W.hands.released[2]
            rel = {"speed": float(np.linalg.norm(v)), "el": math.degrees(math.asin(v[2] / np.linalg.norm(v))),
                   "az": math.degrees(math.atan2(v[1], -v[0]))}
        if m.ump.info.get("cross") is not None or m.ump.info.get("result") is not None:
            break
    if rel is None:
        return None
    st = m.W.team.state(R.PITCHER)
    return {"t_open": round(t_open, 3), "waist": waist, "swing_s": swing_s or PITCH_T[1], **{k: round(v, 3) for k, v in rel.items()},
            "cross": m.ump.info.get("cross"), "result": m.ump.info.get("result"), "fallen": m.W.fallen(R.PITCHER),
            "pelvis": [st["x"], st["y"], st["yaw"]]}


def pool_map(fn, args, procs=6):
    """fn(*a) for a in args, in `procs` forked processes (each builds its own base match once)."""
    import multiprocessing as mp
    with mp.get_context("fork").Pool(procs) as pool:
        return pool.starmap(fn, args)


WAISTS = tuple(round(0.02 * i, 2) for i in range(-5, 12))   # rad: the waist's turn (the heading: about 7 m of the
                                                     # crossing's y per rad; the release's own sideways drift with t_open)
SWINGS = (0.236, 0.240, 0.244, 0.248, 0.252)       # s: the arm's forward swing
T_OPEN = (0.782, 0.822)                              # s: the hand's opening after row 0 (2 ms, 11-02: the zone at 0.798-0.802)


def fit_pitch(procs=None) -> dict:
    """The pitch table: every (waist, swing_s, t_open) of a grid with its release (speed) and its crossing of the
    plate's middle plane (no scatter); the partner aims by the nearest entry."""
    from world import DT as CDT, SUB                 # the release happens on a physics step (2 ms: 0.2 m of height a step)
    h = CDT / SUB
    opens = [round(T_OPEN[0] + h * j, 4) for j in range(int(round((T_OPEN[1] - T_OPEN[0]) / h)) + 1)]
    grid = [(round(w, 3), t, s) for w in WAISTS for s in SWINGS for t in opens]
    procs = procs or int(os.environ.get("FIT_PROCS", 7))
    res = [r for r in pool_map(pitch_trial, grid, procs) if r and r.get("cross") and not r["fallen"]
           and abs(r["cross"][0]) < 0.8 and 0.0 < r["cross"][1] < 1.2]
    rows_ = [[r["waist"], r["swing_s"], r["t_open"], r["speed"], r["cross"][0], r["cross"][1]] for r in res]
    return {"arm": PITCH_ARM, "back": PITCH_BACK, "fwd": PITCH_FWD, "times": list(PITCH_T),
            "table": {"columns": ["waist", "swing_s", "t_open", "speed", "y", "z"], "rows": rows_}}


# ------------------------------------------------------------------------------------------------- the swings
SWING = {"back": 1.2, "follow": 1.2, "load_s": 0.25, "turn_s": 0.25, "hold_s": 0.3, "x": 0.3}
CLEAR = 0.06                                         # m: a swing keeps the bat this far from the placed catcher
                                                     # (touching it before the pitch arrives: catcher's interference)


def batter_plan(m, q):
    return {"type": "plan", "entity": m.entities("A")[m.game.batter], "groups": ["waist", "arms"],
            "q": np.asarray(q).tolist()}


def swing_pose(h: float, th: float, seeds) -> tuple[np.ndarray, float]:
    """The batter's contact pose (waist yaw th, waist roll and pitch 0: an upright trunk keeps the robot's balance
    whatever holds its legs): the sweet spot at (0.3, 0, h), the bat's heading along -y, the right palm on the handle,
    the arms and the bat clear of the body (IK on the world's model)."""
    sport, m = base("A")
    b = Body(m, m.batter_slot())
    arm, body, bat = b.geoms("shoulder_yaw", "elbow", "wrist"), b.geoms("pelvis", "torso", "hip", "knee"), b.geoms("bat_")
    tgt = np.array([SWING["x"], 0.0, h])

    def resid(q):
        q2 = q.copy()
        q2[0] = th
        b.set(q2, bat=True)
        kn, ax, sw, gr = b.bat()
        hor = ax[:2] / max(np.linalg.norm(ax[:2]), 1e-9)
        return np.concatenate([(sw - tgt) * 3, [hor[0] * 0.3, (hor[1] + 1) * 0.3], (b.rpalm_pos() - gr) * 6,
                               b.clearance(arm, body) * 20, b.clearance(bat, body) * 20])
    best = None
    for q0 in seeds:
        q0 = np.array(q0, float)
        q0[0], q0[1:3] = th, 0.0
        q, err = solve(b, q0, resid, list(range(3, 17)), iters=100, reg=0.01)
        q[0], q[1:3] = th, 0.0
        if best is None or err < best[1]:
            best = (q, err)
    return best


def hold_comp(P, start, its=3, entity_seat="A") -> tuple[np.ndarray, float]:
    """Targets T that hold the batter's waist and arms at P against gravity (no feed-forward: a target off the
    posture is how a player asks for torque): T += P - q, a few times."""
    T = np.array(P, float)
    err = None
    for _ in range(its):
        sport, m = base("A")
        for _ in range(PLAN_GAP):                    # one plan per 20 ms: the placing's comes first
            m.step()
        q = rows([(T, 0.6), (T, 0.8)], start)
        act(sport, m, "A", batter_plan(m, q))
        for _ in range(len(q)):
            m.step()
        qa = np.array(m.W.team.state(m.batter_slot())["joints"][12:])
        err = float(np.abs(qa - P).max())
        T = T + 0.8 * (np.asarray(P) - qa)
        T[1:3] = 0.0
    return T, err


def load_rows(S0):
    """The pre-load: from the ready pose to the slot S0, then held."""
    import robots as R
    return rows([(S0, SWING["load_s"] + 0.15), (S0, 1.0)], R.READY[R.BATTER])


def turn_rows(S0, T, th, turn_s, arms=1.0):
    """The turn: the waist through th to the follow-through over turn_s, the arms to T over arms * turn_s (an arms
    share below 1 drops the bat early: the barrel lower where it moves fastest), then held."""
    F = np.array(T, float)
    F[0] = th + SWING["follow"]
    q = rows([(F, turn_s), (F, SWING["hold_s"])], S0)
    if arms < 1.0:
        a = rows([(F, arms * turn_s)], S0)
        q[:len(a), 3:] = a[:, 3:]
        q[len(a):, 3:] = F[3:]
    return q


def swing_record(S0, T, th, turn_s, arms=1.0) -> dict:
    """A swing from the held slot S0: the turn (the waist through th to the follow-through, the arms to T) and the
    hold; the bat each control step from row 0 in the batter's frame at the turn's start (x forward, y left, z up
    from its pelvis on the ground)."""
    import mujoco
    import robots as R
    sport, m = base("A")
    i = m.batter_slot()
    W = m.W
    bat = [W.model.geom(f"{R.BAT_P}bat_{n}").id for n in R.BAT["s"]]
    them = list(W.body_geoms[R.CATCHER]) + [W.model.geom(R.prefix(R.CATCHER) + g).id for g in R.GLOVE_GEOMS]

    def clearance():                                 # the bat's distance from the placed catcher (its body, glove)
        return min(mujoco.mj_geomDistance(W.model, W.data, a, b, 0.5, None) for a in bat for b in them)
    for _ in range(PLAN_GAP):                        # one plan per 20 ms: the placing's comes first
        m.step()
    pre = load_rows(S0)
    act(sport, m, "A", batter_plan(m, pre))
    clear = 0.5
    for _ in range(len(pre)):
        m.step()
        clear = min(clear, clearance())
    st = m.W.team.state(i)
    x0, y0, yaw0 = st["x"], st["y"], st["yaw"]
    c, s = math.cos(yaw0), math.sin(yaw0)
    q = turn_rows(S0, T, th, turn_s, arms)
    reply = act(sport, m, "A", batter_plan(m, q))
    traj = []
    for _ in range(len(q)):
        m.step()
        clear = min(clear, clearance())
        kn, a = m.W.bat_axis()
        d = kn - (x0, y0, 0.0)
        traj.append([round(float(c * d[0] + s * d[1]), 4), round(float(-s * d[0] + c * d[1]), 4), round(float(d[2]), 4),
                     round(float(c * a[0] + s * a[1]), 4), round(float(-s * a[0] + c * a[1]), 4), round(float(a[2]), 4)])
    return {"rows": np.round(q, 4).tolist(), "traj": traj, "fallen": bool(m.W.fallen(i)),
            "taken": not (isinstance(reply, dict) and "rejected" in reply),
            "start": [x0, y0, yaw0], "catcher_clear": round(float(clear), 3)}


def swing_variant(h, th, turn_s, S0, arms=1.0):
    import robots as R
    P, e = swing_pose(h, th, [R.READY[R.BATTER]] + [np.r_[0, 0, 0, x] for x in SWING_SEEDS])
    T, err = hold_comp(P, R.READY[R.BATTER])
    rec = swing_record(np.asarray(S0), T, th, turn_s, arms)
    return {"h": h, "th": th, "turn_s": turn_s, "arms": arms, "ik_err": round(e, 4), "hold_err": round(err, 4), **rec}


SWING_SEEDS = [[-0.69, 0.77, -1.4, -0.79, -0.38, 0.87, 1.1, -0.32, -0.23, 0.68, 0.19, -0.91, -0.32, 0.02],
               [-0.71, 0.6, -1.38, -0.45, -0.41, 0.76, 1.0, -0.41, -0.24, 0.72, 0.41, -0.94, -0.23, 0.08]]


def fit_swings(procs=None, slot=None) -> dict:
    """The slot S0, then every variant's swing from it, recorded (procs: FIT_PROCS, else 6). slot (FIT_SLOT): "ready"
    (the default) the ready pose, the bat up over the back shoulder; "low" the contact pose of 0.52 m at waist 0.4 with
    the waist SWING back: its bat lies down behind the plate where a catcher sets its glove for the pitch, and touching
    that glove there is the batter's interference (6.03(a)(3)), the batter out."""
    import robots as R
    procs = procs or int(os.environ.get("FIT_PROCS", "6"))
    slot = slot or os.environ.get("FIT_SLOT", "ready")
    if slot == "low":
        P, _ = swing_pose(0.52, 0.4, [R.READY[R.BATTER]] + [np.r_[0, 0, 0, x] for x in SWING_SEEDS])
        T, _ = hold_comp(P, R.READY[R.BATTER])
        S0 = T.copy()
        S0[0] = 0.4 - SWING["back"]
    else:
        S0 = np.array(R.READY[R.BATTER], float)
    grid = [(h, th, ts, S0.tolist()) for h in (0.45, 0.52, 0.59, 0.66) for th in (0.2, 0.4, 0.6)
            for ts in (0.22, 0.28, 0.34)]
    grid += [(h, th, ts, S0.tolist(), arms) for h in (0.35, 0.38, 0.45) for th in (0.6, 0.8)   # the low pitches: the
             for ts in (0.22, 0.28, 0.34) for arms in (0.4, 0.5, 0.6)]                         # arms first
    out = [v for v in pool_map(swing_variant, grid, procs)
           if v.pop("taken") and not v["fallen"] and v["catcher_clear"] >= CLEAR]
    return {"times": SWING, "slot": np.round(S0, 4).tolist(), "load": np.round(load_rows(S0), 4).tolist(),
            "variants": out}


# ------------------------------------------------------------------------------------------------- the catcher
CATCH_Y = [round(-0.36 + 0.08 * j, 2) for j in range(9)]      # m: the glove's targets across (the plate's y) and up,
CATCH_Z = [round(0.15 + 0.08 * j, 2) for j in range(11)]      # behind the plate (x about CATCH_X)
CATCH_X = -0.2
CATCH_FREE = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]                    # the waist, the glove (left) arm
CATCH_S = 0.25                                                 # s: the glove's move (minimum jerk), then held


_CSEEDS: list = []


def catch_seeds(b, q0) -> list:
    """Starting poses for the catcher's IK: its pocket solved to the zone's middle, high, low, in and away (once)."""
    if not _CSEEDS:
        for ty, tz in ((0.0, 0.55), (-0.2, 0.75), (0.2, 0.75), (-0.2, 0.3), (0.2, 0.3)):
            tgt = np.array([CATCH_X, ty, tz])

            def resid(q, tgt=tgt):
                b.set(q)
                p, M = b.pocket_pose()
                return np.concatenate([(p - tgt) * np.array([1.0, 3.0, 3.0]), (M[:, 2] - (1.0, 0.0, 0.0)) * 0.3])
            seed = _CSEEDS[0] if _CSEEDS else q0
            _CSEEDS.append(solve(b, seed, resid, CATCH_FREE, iters=200, reg=0.005)[0])
    return list(_CSEEDS)


def catch_cell(y, z):
    """The crouched catcher's waist and glove arm with its pocket at (CATCH_X, y, z), the opening (the site's z)
    towards the pitcher: IK on the world's model, then targets that hold it there against gravity (a move of CATCH_S
    from the placing, held; the targets moved by the shortfall, twice). Its pocket where it settles."""
    import robots as R
    sport, m = base("A")
    for _ in range(2):
        m.step()
    i = R.CATCHER
    q0 = np.asarray(m.W.team.state(i)["joints"], float)[12:]
    b = Body(m, i)
    tgt = np.array([CATCH_X, y, z])

    def resid(q):
        b.set(q)
        p, M = b.pocket_pose()
        return np.concatenate([(p - tgt) * np.array([1.0, 3.0, 3.0]), (M[:, 2] - (1.0, 0.0, 0.0)) * 0.3])
    best = None
    for seed in [q0] + catch_seeds(b, q0):            # several starts: the solver stalls from the crouch's arm
        P, err = solve(b, seed, resid, CATCH_FREE, iters=150, reg=0.01)
        if best is None or err < best[1]:
            best = (P, err)
    P, err = best
    lo, hi = b.lo[12:] + 0.02, b.hi[12:] - 0.02
    T, best = P.copy(), None
    for _ in range(3):
        sport, m = base("A")
        for _ in range(2):
            m.step()
        q = rows([(T, CATCH_S), (T, 0.3)], q0)
        rep = act(sport, m, "B", {"type": "plan", "entity": "catcher", "groups": ["waist", "arms"],
                                  "q": np.round(q, 4).tolist()})
        if "rejected" in (rep or {}):
            break
        for _ in range(len(q)):
            m.step()
        st = m.W.team.state(i)
        qa = np.asarray(st["joints"], float)[12:]
        pocket = m.W.data.site_xpos[m.W.model.site(R.prefix(i) + "pocket").id].copy()
        miss = float(np.linalg.norm(pocket - tgt))
        if not m.W.fallen(i) and (best is None or miss < best[0]):
            best = (miss, T.copy(), pocket - (st["x"], st["y"], 0.0))
        T = np.clip(T + 0.8 * (P - qa), lo, hi)
    if best is None:
        return {"y": y, "z": z, "ik_err": round(err, 4), "fallen": True}
    return {"y": y, "z": z, "ik_err": round(err, 4), "miss": round(best[0], 4), "q": np.round(best[1], 4).tolist(),
            "fallen": False, "pocket": [round(float(v), 4) for v in best[2]]}


def fit_catch(procs=None) -> dict:
    """The catcher's table: every grid target's held targets and its pocket (relative to the catcher's pelvis on
    the ground plane, x and y; z above the ground), the cells where the robot stays up (the partner matches the ball
    to the pocket where it settles, not to the target)."""
    procs = procs or int(os.environ.get("FIT_PROCS", "6"))
    out = pool_map(catch_cell, [(y, z) for y in CATCH_Y for z in CATCH_Z], procs)
    ok = [c for c in out if not c["fallen"]]
    return {"move_s": CATCH_S, "cells": ok, "tried": len(out)}


def main(argv):
    out = HERE / motions_file(DT)
    if "--out" in argv:
        out = Path(argv[argv.index("--out") + 1])
    data = json.loads(out.read_text()) if out.is_file() else {}
    what = argv[0] if argv else "all"
    if what in ("pitch", "all"):
        data["pitch"] = fit_pitch()
        print("pitch:", len(data["pitch"]["table"]["rows"]), "entries", flush=True)
    if what in ("swing", "all"):
        data["swing"] = fit_swings()
        print("swings:", len(data["swing"]["variants"]), flush=True)
    if what in ("catch", "all"):
        data["catch"] = fit_catch()
        print("catch:", len(data["catch"]["cells"]), "of", data["catch"]["tried"], "cells", flush=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
