"""Regenerates the stroke library of the platform's planner (strokes.py) in the match's own physics: one G1 alone
(world.World, n = 1: the match's robot, arbiter, FALCON standing, Unitree's motor curves; the effective mass of
impact.py). From the fit study (screen/fit of 2026-10-21; docs/screening/beachvolleyball.md).

  opt FAMILY   the fastest ball a family's stroke gives (strokes.rows: a windup posture, then per shoulder and elbow
               joint a ramp of its target from its windup angle to its end angle at a share of its speed limit from its
               own start; the wrists hold a posture): random samples in the family's box (or around its optimum in
               strokes_opt.json), then the cross-entropy method; the ball's speed is that of the best contact of the
               stroke's window (the palm's centre in the family's height band, its normal in its elevation band, the
               face moving away from the trunk; the finite law with a ball falling at 2 m/s); a rollout scores nothing
               when the robot falls (pelvis below 0.6 m or trunk past 30 deg until 1 s after), a joint passes its speed
               limit or the arms press into the body harder than plan.SELF_FORCE. Writes the family into strokes_opt.json.
  map          every family's optimum and its variants (each ramp slowed to a share ALPHA of its rate, its start later
               by 1 / ALPHA; the wrists' roll and pitch turned by WRIST) rehearsed on the high level's arbiter (an arm
               plan at the body's servo gains, rates fed forward) and under open robot control (the low level's
               OpenArbiter, FALCON on the legs only), from the arms at rest (a windup of N_WINDUP, a hold of N_HOLD);
               a variant breaking a limit is dropped (from the high level's at rest: from the library); every control
               step of a stroke whose palm face moves at least V_MIN along its normal is a contact -> strokes.npz (and
               the open control's tables -> lowlevel/reference/strokes.npz: the low level's oracle's own).

  serves       the scripted server's services (scripted.py): placed as for a service (a single match, the scripted pair
               serving, no wind), for each right-arm contact of the library in its SERVE_COLUMN its toss aimed there
               (Team.toss) and its stroke after the toss's rows timed to the ball (Team.serve_cmds); the delay along its
               palm's track (strokes.along) whose ball, turned to aim at the middle of the other half, would be a legal
               service, then previewed with the ball; a recipe of each that is -> serves.json.

    python3 strokefit.py opt FAMILY [ITERS] [POP] [JOBS] [SEED] [--fresh]
    python3 strokefit.py map [JOBS]
    python3 strokefit.py serves [JOBS]
(in the sport's directory, the repository and its framework on the path)
"""
from __future__ import annotations

import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

import impact
import plan
import plugin as PL
import strokes as S
import tactics
import world as W

HERE = Path(__file__).resolve().parent
OPT = HERE / "strokes_opt.json"
N_WINDUP, N_HOLD = 40, 10                     # control steps: the windup and hold the library is measured with
V_IN = np.array([0.0, 0.0, -2.0])             # the ball falling onto the palm (opt)
AWAY = (-8.0, 0.0)                            # where the robot stands (off the court and the net)
UPRIGHT_Z, UPRIGHT_TILT, AFTER_S = 0.6, math.radians(30), 1.0
V_MIN = 2.0                                   # m/s: a contact's face speed along its normal at least
BAND = (0.5, 1.9)                             # m: a contact's palm centre height
ALPHA = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
WRIST = ((0.0, 0.0), (-0.3, 0.0), (0.3, 0.0), (-0.6, 0.0), (0.6, 0.0), (-0.9, 0.0), (0.9, 0.0), (0.0, -0.35),
         (0.0, 0.35), (0.0, -0.7), (0.0, 0.7))   # rad: the wrist's roll and pitch turned
# a family: (palm height band, normal elevation band (deg), the boxes of the windup and end angles of the shoulder's
# pitch, roll, yaw and the elbow (rad)); every family's ramps start 0-0.3 s after the stroke's, at 0.2-1 of the speed
# limit; the wrists' roll, pitch, yaw within WRISTS
UNDER = ((-0.5, 2.6), (-2.5, 1.0)), ((-2.2, 0.3), (-2.2, 0.5)), ((-2.5, 2.5), (-2.5, 2.5)), ((-1.0, 2.0), (-1.0, 2.0))
OVER = ((-3.05, -0.3), (-3.05, 0.5)), ((-2.2, 0.3), (-2.2, 1.5)), ((-2.5, 2.5), (-2.5, 2.5)), ((-1.0, 2.0), (-1.0, 2.0))
MID = ((-3.05, 2.6), (-3.05, 1.0)), ((-2.2, 0.3), (-2.2, 1.5)), ((-2.5, 2.5), (-2.5, 2.5)), ((-1.0, 2.0), (-1.0, 2.0))
FAMILIES = {"underhand_20_45": ((0.6, 1.0), (20, 45), UNDER), "underhand_45_70": ((0.6, 1.0), (45, 70), UNDER),
            "overhand_0_25": ((1.2, 1.6), (0, 25), OVER), "overhand_25_50": ((1.2, 1.6), (25, 50), OVER),
            "mid_30_55": ((0.95, 1.25), (30, 55), MID), "mid_55_80": ((0.95, 1.25), (55, 80), MID)}
T0, RATE = (0.0, 0.3), (0.2, 1.0)
WRISTS = ((-1.9, 1.9), (-1.55, 1.55), (-1.55, 1.55))
_W: dict = {}


# ------------------------------------------------------------------------------------------------ one stroke
def box(family):
    """(lo, hi) of a family's parameter vector: per shoulder / elbow joint windup, end, start, rate; the wrists."""
    lo, hi = [], []
    for bw, bf in FAMILIES[family][2]:
        for b in (bw, bf, T0, RATE):
            lo.append(b[0])
            hi.append(b[1])
    for b in WRISTS:
        lo.append(b[0])
        hi.append(b[1])
    return np.array(lo), np.array(hi)


def decode(x) -> np.ndarray:
    """A parameter vector as strokes.rows params (4, 7)."""
    p = np.zeros((4, 7))
    for i in range(4):
        p[:, i] = x[4 * i:4 * i + 4]
    p[0, 4:] = p[1, 4:] = x[16:19]
    return p


def variant(p, alpha: float, wrist) -> np.ndarray:
    """A stroke's ramps slowed to alpha of their rates (started 1 / alpha later), its wrist's roll and pitch turned."""
    v = p.copy()
    ramp = v[3] > 0
    v[3, ramp] = np.minimum(1.0, v[3, ramp] * alpha)
    v[2, ramp] = v[2, ramp] / alpha
    v[0, 4:6] = v[1, 4:6] = np.clip(v[0, 4:6] + wrist, [w[0] for w in WRISTS[:2]], [w[1] for w in WRISTS[:2]])
    return v


def world(control: str):
    """This process's one-robot world of a control (built once)."""
    if control not in _W:
        _W[control] = W.World(PL.S, [0.0, 0.0, 0.0], [], looks=False, n=1,
                              open_robots=(0,) if control == "open" else ())
    return _W[control]


def rehearse(params, control: str) -> tuple[dict, list]:
    """One stroke, no ball, from the arms at rest: its
    limits (fell, the fastest joint as a share of its limit, the strongest self-contact) and its contacts (tactics.COLS
    without the variant: the robot's frame at the stroke's command)."""
    w = world(control)
    m, d = w.model, w.data
    mujoco.mj_resetData(m, d)
    w.place(0, *AWAY, 0.0)
    mujoco.mj_forward(m, d)
    for _ in range(20):
        w.step()
    a = w.arbs[0]
    n_w, n_h = N_WINDUP, N_HOLD
    Q, QD = S.rows(params, a.target()[W.ARM], "right", n_w, n_h, 0.0, a.speed[W.ARM])
    command(w, control, Q, QD)
    a.rig.selfcol.reset()
    st = w.robot_state(0)
    o, R = np.array([st["x"], st["y"], 0.0]), plan.rot_z(-st["yaw"])
    g = w.palms[0][1]
    body = int(m.geom_bodyid[g])
    out, fast, fell = [], 0.0, False
    for j in range(1, len(Q) + int(AFTER_S / S.DT)):
        w.step()
        fast = max(fast, w.over_speed(0))
        T = d.xmat[w.torso[0]].reshape(3, 3)
        if d.xpos[w.pelvis[0]][2] < UPRIGHT_Z or T[2, 2] < math.cos(UPRIGHT_TILT):
            fell = True
            break
        k = j - n_w - n_h
        if k < 0 or j > len(Q):
            continue
        c, n = d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3)[:, 1].copy()
        if impact.point_velocity(m, d, g, c) @ n < 0:
            n = -n                                            # the face moving forwards
        pt = c + n * S.FACE
        vs = impact.point_velocity(m, d, g, pt)
        if vs @ n < V_MIN or not BAND[0] <= c[2] <= BAND[1]:
            continue
        me, _ = impact.effective_mass(m, d, body, pt, n, w.dofs[0], w.stops[0])
        out.append([k, *(R @ (pt - o)), *(R @ n), *(R @ vs), me])
    lim = {"fell": fell, "over_speed": fast, "self_force": float(a.rig.selfcol.peak_force_10ms)}
    return lim, out


def command(w, control: str, Q, QD):
    """Arm rows for the robot: an arm plan at the body's servo gains (arbiter), or open control's joints (the waist
    held at 0)."""
    if control == "open":
        cmd = {"type": "joints", "q": np.c_[np.zeros((len(Q), 3)), Q], "qd": np.c_[np.zeros((len(Q), 3)), QD]}
    else:
        cmd = {"type": "plan", "groups": ["arms"], "q": Q, "qd": QD}
    why = w.command(0, cmd)
    if why:
        raise RuntimeError(why)


def ok(lim) -> bool:
    return not lim["fell"] and lim["over_speed"] <= plan.OVER_SPEED and lim["self_force"] <= plan.SELF_FORCE


# ------------------------------------------------------------------------------------------------ opt
def score(family, x) -> tuple[float, dict]:
    """A parameter vector's ball speed (the best contact of its window), or a penalty below 0 when it breaks a
    limit (graded, so that the search climbs back)."""
    band, elev, _ = FAMILIES[family]
    try:
        lim, cs = rehearse(decode(x), "arbiter")
    except RuntimeError as e:                                  # (the arbiter refused the rows)
        return -50.0, {"why": str(e)}
    best = 0.0
    for c in cs:
        pt, n = np.array(c[1:4]), np.array(c[4:7])
        el = math.degrees(math.asin(max(-1.0, min(1.0, n[2]))))
        if not (band[0] <= pt[2] - n[2] * S.FACE <= band[1] and elev[0] <= el <= elev[1]):
            continue
        if n[:2] @ pt[:2] < -0.02 and el < 60:                # (the ball would fly into the trunk)
            continue
        best = max(best, float(np.linalg.norm(tactics.ball_out(np.array([[0, *c]]), V_IN, 0.27, 0.6)[0])))
    if ok(lim):
        return best, lim
    pen = 30.0 * lim["fell"] + 20.0 * max(0.0, lim["over_speed"] - plan.OVER_SPEED)
    pen += 0.1 * max(0.0, lim["self_force"] - plan.SELF_FORCE)
    return 0.3 * best - pen - 1.0, lim


def _score(args):
    return score(*args)[0]


def opt(family: str, iters=30, pop=48, jobs=8, seed=0, fresh=False):
    lo, hi = box(family)
    g = np.random.default_rng(seed)
    have = json.loads(OPT.read_text()) if OPT.exists() else {}
    with Pool(jobs) as pool:
        if family in have and not fresh:                       # around the optimum so far
            p = np.array(have[family]["params"])
            x0 = (np.r_[[p[k, i] for i in range(4) for k in range(4)], p[0, 4:]] - lo) / (hi - lo)
            X = np.clip(x0 + 0.05 * g.standard_normal((pop, len(lo))), 0, 1)
            X[0] = np.clip(x0, 0, 1)
        else:
            X = g.uniform(0, 1, (4 * pop, len(lo)))
        F = np.array(pool.map(_score, [(family, lo + x * (hi - lo)) for x in X], chunksize=1))
        n_el = max(4, pop // 6)
        top = X[np.argsort(-F)[:n_el]]
        mu, sd = top.mean(0), np.maximum(top.std(0), 0.04)
        best = (F.max(), X[F.argmax()])
        for it in range(iters):
            X = np.clip(mu + sd * g.standard_normal((pop, len(lo))), 0, 1)
            X[0] = best[1]
            F = np.array(pool.map(_score, [(family, lo + x * (hi - lo)) for x in X], chunksize=1))
            if F.max() > best[0]:
                best = (F.max(), X[F.argmax()])
            top = X[np.argsort(-F)[:n_el]]
            mu, sd = 0.7 * top.mean(0) + 0.3 * mu, np.maximum(0.7 * top.std(0) + 0.3 * sd, 0.01)
            print(f"{family} it {it}: best {best[0]:.2f} pop {F.max():.2f} sd {sd.mean():.3f}", flush=True)
    f, lim = score(family, lo + best[1] * (hi - lo))
    have = json.loads(OPT.read_text()) if OPT.exists() else {}
    have[family] = {"ball_m_s": round(f, 3), "params": decode(lo + best[1] * (hi - lo)).round(4).tolist(),
                    "limits": {k: v if isinstance(v, bool) else round(float(v), 3) for k, v in lim.items()}}
    OPT.write_text("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in have.items()) + "\n}\n")
    print(family, "ball", round(f, 2), lim)


# ------------------------------------------------------------------------------------------------ map
def _variant(args):
    p, control = args
    try:
        lim, cs = rehearse(p, control)
    except RuntimeError:
        return False, []
    return ok(lim), cs


def build(jobs=8):
    have = json.loads(OPT.read_text())
    names = list(have)
    params, family = [], []
    for f, name in enumerate(names):
        for a in ALPHA:
            for wr in WRIST:
                params.append(variant(np.array(have[name]["params"]), a, wr))
                family.append(f)
    tables = {}
    with Pool(jobs) as pool:
        for key in S.TABLES:
            res = pool.map(_variant, [(p, key) for p in params], chunksize=1)
            tables[key] = res
            print(key, "variants within the limits", sum(r[0] for r in res), "of", len(res), flush=True)
    keep = [v for v in range(len(params)) if tables["arbiter"][v][0]]       # (the high level's: the library)
    new = {v: i for i, v in enumerate(keep)}
    out = {c: np.array([[new[v], *row] for v in keep if tables[c][v][0] for row in tables[c][v][1]], np.float32)
           for c in tables}
    common = {"params": np.array([params[v] for v in keep], np.float32), "names": np.array(names),
              "family": np.array([family[v] for v in keep], np.int16), "n_windup": N_WINDUP, "n_hold": N_HOLD}
    np.savez_compressed(S.FILE, **common, **out)
    np.savez_compressed(HERE / "lowlevel" / "reference" / S.FILE.name, **common,
                        open=out["open"])
    print(S.FILE.name, len(keep), "variants,", {c: len(t) for c, t in out.items()}, "contacts")


# ------------------------------------------------------------------------------------------------ serves
def _match():
    """A single match whose scripted pair serves (robot 2), settled, no wind; the pair's Team."""
    import scripted
    from core.episode import load_plugin
    from core.sport import MatchConfig
    sport = load_plugin(str(HERE / "plugin.py"))
    m = sport.build(MatchConfig(sport="beachvolleyball", format="single", seats=("A",), seed=1, first="A",
                                action_level="high", level=3))
    m.W.wind[:] = 0.0
    m.scripted.flight.wind[:] = 0.0
    m.serving, m.server = "scripted", 2
    m.setup()
    m.scripted.serving = {"step": "off"}                      # (it serves nothing of its own)
    for _ in range(scripted.SETTLE):
        m.step()
    return m


def _serve(row):
    """The recipe of the right-arm contact `row`, or None (serves)."""
    import scripted as SC
    if "m" not in _W:
        _W["m"] = _match()
    m = _W["m"]
    T_, w, lib, i, r = m.scripted, m.W, plan.library(), 2, m.scripted.flight.r
    st, tab = w.robot_state(i), lib.table("arbiter", "right")
    v, k = int(tab[row, tactics.COLS["variant"]]), int(tab[row, tactics.COLS["k"]])
    R, o = plan.rot_z(st["yaw"]), np.array([st["x"], st["y"], 0.0])
    point = tab[row, tactics.COLS["pt"]] + tab[row, tactics.COLS["n"]] * r
    toss, path = T_.toss(i, (o + R @ point)[:2], point[2])
    if path is None:
        return None
    t_b = float(T_.flight.at_height(path, np.array([point[2]]))[0][0])
    arms, after = np.asarray(toss["rows"][-1], float), len(toss["rows"])
    n_w = S.windup_steps(lib.params[v], arms, "right", w.arbs[i].speed[W.ARM], plan.STROKE_SHARE)
    hold = int(math.floor(t_b * plan.RATE)) - after - n_w - k if math.isfinite(t_b) else -1
    if hold < plan.HOLD_MIN - SC.DELAYS[0] * plan.RATE:
        return None
    K = after + n_w + hold + k
    Q, QD = S.rows(lib.params[v], arms, "right", n_w, hold, 0.0, w.arbs[i].speed[W.ARM])
    seen = w.preview(i, T_.serve_cmds(i, toss["rows"], Q, QD), K + 8, track=(1, K - 8, K + 8))
    if not plan.fits(seen):
        return None
    fine = [(q + path[0][0], p, u) for q, p, u in T_.flight.path(path[0][1], path[0][2], dt=0.001,
                                                                 t_max=K / plan.RATE + 0.1 - path[0][0])]
    tc, pc, vc = S.along(seen["track"], fine, r, T_.flight.e, T_.flight.m, SC.DELAYS)
    h, aim = 1, np.array([-4.5, 0.0])

    def legal(p, u):                                      # turned to aim at the middle of the other half
        u = np.atleast_2d(u)
        turn = np.arctan2(aim[1] - p[..., 1], aim[0] - p[..., 0]) - np.arctan2(u[:, 1], u[:, 0])
        u = np.einsum("nij,nj->ni", tactics.rotations(np.atleast_1d(turn)), u)
        return T_.legal(h, SC.SERVICE_APEX + SC.MARGIN[1])(*T_.flight.fly(p, u))
    good = np.isfinite(tc)
    good[good] = legal(pc[good], vc[good])
    if not good.any():
        return None
    runs = np.split(np.flatnonzero(good), np.flatnonzero(np.diff(np.flatnonzero(good)) > 1) + 1)
    d = SC.DELAYS[max(runs, key=len)][len(max(runs, key=len)) // 2]
    steps = int(math.floor(d * plan.RATE + 1e-9))
    Q, QD = S.rows(lib.params[v], arms, "right", n_w, hold + steps, d - steps / plan.RATE,
                   w.arbs[i].speed[W.ARM])
    touch = next((x for x in w.preview(i, T_.serve_cmds(i, toss["rows"], Q, QD), K + steps + 6,
                                       ball="held")["ball"] if x[1]["kind"] == "touch"), None)
    if touch is None or touch[1]["part"] != "palm" or not legal(touch[2], touch[3])[0]:
        return None
    return {"row": int(row), "variant": v, "point": point.round(4).tolist(), "toss": [toss["dx"], toss["dy"]],
            "t_ball": round(t_b, 4), "steps": int(after + n_w + hold + steps + k), "windup": int(n_w),
            "delay": round(float(d - steps / plan.RATE), 4), "hold": int(hold + steps),
            "v_out": (R.T @ touch[3]).round(3).tolist()}


def serves(jobs=8):
    import scripted as SC
    lib = plan.library()
    tab = lib.table("arbiter", "right")
    b = tab[:, tactics.COLS["pt"]] + tab[:, tactics.COLS["n"]] * 0.1065
    box = np.array(SC.SERVE_COLUMN)
    fast = np.einsum("ij,ij->i", tab[:, tactics.COLS["vs"]], tab[:, tactics.COLS["n"]]) > 8.0
    rows = np.flatnonzero(((b >= box[:, 0]) & (b <= box[:, 1])).all(axis=1) & fast)
    with Pool(jobs) as pool:
        got = [x for x in pool.map(_serve, rows.tolist(), chunksize=1) if x]
    (HERE / "serves.json").write_text("[\n" + ",\n".join(json.dumps(x) for x in got) + "\n]\n")
    print("serves.json", len(got), "recipes of", len(rows), "contacts")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "serves":
        serves(*(int(x) for x in a[1:]))
    elif a[0] == "opt":
        nums = [x for x in a[2:] if not x.startswith("--")]
        opt(a[1], *(int(x) for x in nums), fresh="--fresh" in a)
    else:
        build(*(int(x) for x in a[1:]))
