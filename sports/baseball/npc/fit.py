"""The practice partner's motions, fitted offline in the public world (world.py, match.py, lowcmd.py: the files a
seat's practice sandbox holds; never imported by the partner itself): its pitch, its swings and its catcher's glove, each a joint plan of its own design driven through the low level's commands, as a player's.
Writes npc/motions.json (the partner reads only that).

    python3 sports/baseball/npc/fit.py pitch|swing|catcher|all [--out npc/motions.json]

Run from the repository root (the sport's directory and framework/ on the path; MuJoCo 3.3.7)."""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
REPO = SPORT.parents[1]
for p in (REPO / "framework", REPO, SPORT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

DT = 0.01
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
        def normal(self, size=2):
            return np.zeros(size)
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


WAISTS = (0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10)   # rad: the waist's turn (the heading: about 7 m of the
                                                     # crossing's y per rad; a scan of -0.1 to 0.25 found the zone here)


def fit_pitch(procs=7) -> dict:
    """The pitch table: every (waist, swing_s, t_open) of a grid with its release (speed) and its crossing of the
    plate's middle plane (no scatter); the partner aims by the nearest entry."""
    grid = [(round(w, 3), t / 1000, round(s, 3)) for w in WAISTS for s in (0.240, 0.244, 0.248) for t in range(786, 803)]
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
    """The pre-load: from the ready pose to the slot S0 (the bat down behind, the waist back), then held."""
    import robots as R
    return rows([(S0, SWING["load_s"] + 0.15), (S0, 1.0)], R.READY[R.BATTER])


def turn_rows(S0, T, th, turn_s):
    F = np.array(T, float)
    F[0] = th + SWING["follow"]
    return rows([(F, turn_s), (F, SWING["hold_s"])], S0)


def swing_record(S0, T, th, turn_s) -> dict:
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
    pre = load_rows(S0)
    act(sport, m, "A", batter_plan(m, pre))
    clear = 0.5
    for _ in range(len(pre)):
        m.step()
        clear = min(clear, clearance())
    st = m.W.team.state(i)
    x0, y0, yaw0 = st["x"], st["y"], st["yaw"]
    c, s = math.cos(yaw0), math.sin(yaw0)
    q = turn_rows(S0, T, th, turn_s)
    act(sport, m, "A", batter_plan(m, q))
    traj = []
    for _ in range(len(q)):
        m.step()
        clear = min(clear, clearance())
        kn, a = m.W.bat_axis()
        d = kn - (x0, y0, 0.0)
        traj.append([round(float(c * d[0] + s * d[1]), 4), round(float(-s * d[0] + c * d[1]), 4), round(float(d[2]), 4),
                     round(float(c * a[0] + s * a[1]), 4), round(float(-s * a[0] + c * a[1]), 4), round(float(a[2]), 4)])
    return {"rows": np.round(q, 4).tolist(), "traj": traj, "fallen": bool(m.W.fallen(i)),
            "start": [x0, y0, yaw0], "catcher_clear": round(float(clear), 3)}


def swing_variant(h, th, turn_s, S0):
    import robots as R
    P, e = swing_pose(h, th, [R.READY[R.BATTER]] + [np.r_[0, 0, 0, x] for x in SWING_SEEDS])
    T, err = hold_comp(P, R.READY[R.BATTER])
    rec = swing_record(np.asarray(S0), T, th, turn_s)
    return {"h": h, "th": th, "turn_s": turn_s, "ik_err": round(e, 4), "hold_err": round(err, 4), **rec}


SWING_SEEDS = [[-0.69, 0.77, -1.4, -0.79, -0.38, 0.87, 1.1, -0.32, -0.23, 0.68, 0.19, -0.91, -0.32, 0.02],
               [-0.71, 0.6, -1.38, -0.45, -0.41, 0.76, 1.0, -0.41, -0.24, 0.72, 0.41, -0.94, -0.23, 0.08]]


def fit_swings(procs=6) -> dict:
    """The slot S0 (the contact pose of 0.52 m at waist 0.4, the waist SWING back), then every variant's swing from
    it, recorded."""
    import robots as R
    P, _ = swing_pose(0.52, 0.4, [R.READY[R.BATTER]] + [np.r_[0, 0, 0, x] for x in SWING_SEEDS])
    T, _ = hold_comp(P, R.READY[R.BATTER])
    S0 = T.copy()
    S0[0] = 0.4 - SWING["back"]
    grid = [(h, th, ts, S0.tolist()) for h in (0.45, 0.52, 0.59, 0.66) for th in (0.2, 0.4, 0.6) for ts in (0.22, 0.28)]
    out = [v for v in pool_map(swing_variant, grid, procs) if not v["fallen"] and v["catcher_clear"] >= CLEAR]
    return {"times": SWING, "slot": np.round(S0, 4).tolist(), "load": np.round(load_rows(S0), 4).tolist(),
            "variants": out}


# ------------------------------------------------------------------------------------------------- the catcher
CATCH_Y = (-0.2, 0.0, 0.15)                          # m: the glove's grid behind the plate (y, z of its pocket; x
CATCH_Z = (0.35, 0.5, 0.65)                          # CATCH_X), the opening towards the pitcher (the catcher placed
CATCH_X = -0.2                                       # crouched at x = -0.55, its legs held)


def catcher_entry(y, z, seed):
    """The catcher's waist and arms (standing, the legs on the walking policy) with its pocket at (CATCH_X, y, z)
    open towards +x: IK, then targets that hold it against gravity (as hold_comp, on the catcher)."""
    import robots as R
    sport, m = base("A")
    i = R.CATCHER
    b = Body(m, i)
    tgt = np.array([CATCH_X, y, z])

    def resid(q):
        b.set(q)
        pk, Rp = b.pocket_pose()
        return np.concatenate([(pk - tgt) * 3, (Rp[:, 2] - (1.0, 0.0, 0.0)) * 0.5])
    q0 = np.array(seed, float)
    q, err = solve(b, q0, resid, [0] + list(range(3, 10)), iters=100, reg=0.01)
    q[1:3] = 0.0
    T = q.copy()
    for _ in range(3):
        sport, m = base("A")
        start = np.array(m.W.team.state(i)["joints"][12:])
        act(sport, m, "B", {"type": "plan", "entity": "catcher", "groups": ["waist", "arms"],
                            "q": rows([(T, 0.6), (T, 0.6)], start).tolist()})
        for _ in range(120):
            m.step()
        qa = np.array(m.W.team.state(i)["joints"][12:])
        T = T + 0.8 * (q - qa)
        T[1:3] = 0.0
    pk = m.W.data.site_xpos[m.W.model.site(R.prefix(i) + "pocket").id]
    return {"y": y, "z": z, "upper": np.round(T, 4).tolist(), "ik_err": round(err / 3, 4),
            "held": np.round(pk, 3).tolist(), "fallen": bool(m.W.fallen(i))}


def fit_catcher() -> dict:
    import robots as R
    sport, m = base("A")
    seed = np.array(m.W.team.state(R.CATCHER)["joints"][12:])
    grid = pool_map(catcher_entry, [(y, z, seed.tolist()) for y in CATCH_Y for z in CATCH_Z], 6)
    return {"x": CATCH_X, "grid": grid}


def main(argv):
    out = HERE / "motions.json"
    if "--out" in argv:
        out = Path(argv[argv.index("--out") + 1])
    data = json.loads(out.read_text()) if out.is_file() else {}
    what = argv[0] if argv else "all"
    if what in ("pitch", "all"):
        data["pitch"] = fit_pitch()
        print("pitch:", len(data["pitch"]["table"]["rows"]), "entries", flush=True)
    if what in ("catcher", "all"):
        data["catcher"] = fit_catcher()
        print("catcher:", [(g["y"], g["z"], g["held"], g["fallen"]) for g in data["catcher"]["grid"]], flush=True)
    if what in ("swing", "all"):
        data["swing"] = fit_swings()
        print("swings:", len(data["swing"]["variants"]), flush=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
